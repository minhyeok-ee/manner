"""Capture and waveform matching helpers from the original A/B experiment."""
import time

import numpy as np
from scipy import signal


MATCH_RATE = 8000


def read_take(port, mode, rate, seconds):
    frames_needed = round(rate * seconds)
    # Give USB and the probe a moment to settle before keeping samples.
    warmup = round(rate * 0.5)
    data = np.empty((frames_needed, 4), dtype="<i2")
    filled = 0
    previous = None
    partial = bytearray()
    renew_at = 0.0
    # The H7 can buffer a finite take in SDRAM while USB drains more slowly
    # than the acquisition clock. Frame sequence checks still cover the whole take.
    deadline = time.monotonic() + 1.7 * (seconds + 0.5) + 5
    while filled < frames_needed:
        now = time.monotonic()
        if now > deadline:
            raise RuntimeError("보드 스트림이 멈췄습니다. 포트와 ANC 펌웨어를 확인하세요.")
        if mode == "secondary" and now >= renew_at:
            port.write(b".\n")
            renew_at = now + 0.2
        partial.extend(port.read(8192))
        count = len(partial) // 12
        if not count:
            continue
        words = np.frombuffer(bytes(partial[:12 * count]), dtype="<u2").reshape(-1, 6)
        del partial[:12 * count]
        if not np.all(words[:, 0] == 0x5AA5):
            raise ValueError("불완전한 USB 프레임입니다. 같은 배치에서 다시 녹음하세요.")
        seq = words[:, 1]
        if ((previous is not None and int(seq[0]) != (previous + 1) % 65536)
                or np.any(np.diff(seq) != 1)):
            raise ValueError("수음 프레임이 누락됐습니다. 같은 배치에서 다시 녹음하세요.")
        previous = int(seq[-1])
        discard = min(warmup, count)
        warmup -= discard
        keep = min(count - discard, frames_needed - filled)
        data[filled:filled + keep] = words[discard:discard + keep, 2:].view("<i2")
        filled += keep
    return data


def matching_signal(samples, rate):
    divisor = int(np.gcd(int(rate), MATCH_RATE))
    resampled = signal.resample_poly(np.asarray(samples, dtype=np.float64),
                                     MATCH_RATE//divisor, int(rate)//divisor)
    sos = signal.butter(3, [250,3000], btype="bandpass", fs=MATCH_RATE, output="sos")
    return signal.sosfiltfilt(sos,resampled)


def correlation(recording, template):
    template = template-template.mean()
    length = len(template)
    if len(recording) < length or np.dot(template,template) <= 1.e-20:
        return np.empty(0)
    sums = np.r_[0.,np.cumsum(recording)]
    energy = np.r_[0.,np.cumsum(recording*recording)]
    variance = energy[length:]-energy[:-length]-(sums[length:]-sums[:-length])**2/length
    numerator = signal.correlate(recording,template,mode="valid",method="fft")
    denominator = np.sqrt(np.maximum(variance,0)*np.dot(template,template))
    return np.clip(np.divide(numerator,denominator,out=np.zeros_like(numerator),
                             where=denominator>1.e-15),-1,1)


def snippets(source, recording):
    length = round(.75*MATCH_RATE)
    candidates = []
    for start in [1.,4.,7.,10.,13.]:
        first = round(start*MATCH_RATE)
        scores = correlation(recording,source[first:first+length])
        peaks,_ = signal.find_peaks(np.r_[-1.,abs(scores),-1.],distance=round(.4*MATCH_RATE))
        peaks = peaks-1
        peaks = sorted(peaks,key=lambda p:abs(scores[p]),reverse=True)[:4]
        candidates.append([(p/MATCH_RATE+.375,float(scores[p])) for p in peaks if abs(scores[p])>=.075])
    return np.array([1.375,4.375,7.375,10.375,13.375]),candidates


def waveform_alignment(source, recording):
    anchors,candidates = snippets(source,recording)
    hypotheses = []
    for first in range(len(anchors)):
        for second in range(first+1,len(anchors)):
            for a,_ in candidates[first]:
                for b,_ in candidates[second]:
                    scale = (b-a)/(anchors[second]-anchors[first])
                    if abs(scale-1)>.003:
                        continue
                    offset = a-scale*anchors[first]
                    matches = []
                    for anchor,choices in zip(anchors,candidates):
                        near = [(time,score) for time,score in choices if abs(time-offset-scale*anchor)<=.025]
                        if near:
                            time,score = max(near,key=lambda pair:abs(pair[1]))
                            matches.append((anchor,time,score))
                    if len(matches)>=4:
                        rank = sum(abs(row[2]) for row in matches)
                        hypotheses.append((rank,matches))
    if not hypotheses:
        return None,{"waveform_reason":"fewer than four snippets share a clock-consistent alignment",
                     "best_snippet_correlations":[max([abs(score) for _,score in values],default=0.) for values in candidates]}
    hypotheses.sort(key=lambda item:item[0],reverse=True)
    matches = np.array(hypotheses[0][1])
    scale,offset = np.polyfit(matches[:,0],matches[:,1],1,w=abs(matches[:,2]))
    residual = matches[:,1]-offset-scale*matches[:,0]
    scores = abs(matches[:,2])
    # A room/phone transfer function can make the strongest cross-correlation
    # lobe change sign between snippets. Shared timing supplies the identity check.
    if (abs(scale-1)>.003 or max(abs(residual))>.012 or np.median(scores)<.12):
        return None,{"waveform_reason":"snippet strength or fitted clock consistency failed",
                     "median_snippet_correlation":float(np.median(scores))}
    for rank,alternative in hypotheses[1:]:
        alternative = np.array(alternative)
        alternate_offset = np.median(alternative[:,1]-alternative[:,0])
        if abs(alternate_offset-offset)>.5 and rank>=hypotheses[0][0]*.8:
            return None,{"waveform_reason":"multiple comparable source positions in the recording"}
    details = dict(method="waveform",offset_s=float(offset),clock_scale=float(scale),
                   clock_drift_ppm=float((scale-1)*1.e6),
                   fit_max_residual_ms=float(max(abs(residual))*1000),
                   snippet_correlations=scores.tolist(),timing_uncertainty_s=.02)
    return details,{}


def verify_snippets(source, recording, alignment, search_s=.025):
    offset,scale = alignment["offset_s"],alignment["clock_scale"]
    results = []
    for start in [2.5,5.5,8.5,11.5]:
        segment = source[round(start*MATCH_RATE):round((start+.75)*MATCH_RATE)]
        positions = np.arange(round(len(segment)*scale))/scale
        stretched = np.interp(positions,np.arange(len(segment)),segment)
        expected = (offset+scale*start)*MATCH_RATE
        first = max(0,int(np.floor(expected-search_s*MATCH_RATE)))
        last = min(len(recording),int(np.ceil(expected+len(stretched)+search_s*MATCH_RATE)))
        scores = correlation(recording[first:last],stretched)
        if not len(scores):
            continue
        best = int(np.argmax(abs(scores)))
        results.append(dict(source_start_s=start,correlation=float(scores[best]),
                            offset_from_prediction_ms=float((first+best-expected)/MATCH_RATE*1000)))
    return results


def supported_snippets(checks):
    return sum(abs(m["correlation"]) >= .15 and abs(m["offset_from_prediction_ms"]) <= 10
               for m in checks)


def check_body(recording, body):
    alignment, details = waveform_alignment(body, recording)
    if alignment is None:
        return dict(verified=False, **details)
    checks = verify_snippets(body, recording, alignment, search_s=.015)
    supported = supported_snippets(checks)
    return dict(verified=supported >= 3, alignment=alignment,
                supported_snippets=supported, checks=checks)
