"""Compare a physical J2 KB4 replay with a physically recorded, source-verified OFF replay."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile


TRACE = np.dtype([("reference", "<i2"), ("error", "<i2"), ("command", "<i2"),
                  ("gate", "<u2"), ("index", "<i4")])
B_SHA256 = "616f9475900f91d630d04c21d637a3b97a5b27b104c971bd7cd8ff6275a0ff65"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def true_runs(mask):
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return list(zip(bounds[::2], bounds[1::2]))


def source_phase(index_q8, rate):
    """Recover only a one-bit timestamp error between four on-clock, locked neighbors."""
    original = index_q8.astype(np.int64)
    corrected = original.copy()
    repairs = []
    minimum_jump = round(.004 * rate * 256)
    # Source time normally advances by ~256 Q8 units per trace row. Rounding
    # and the H7's clock-drift correction can vary a neighboring step by a unit.
    for row in np.flatnonzero(np.abs(np.diff(original) - 256) > minimum_jump) + 1:
        if row < 2 or row + 2 >= len(original):
            continue
        left2, left, value, right, right2 = map(int, original[row-2:row+3])
        if min(left2, left, value, right, right2) < 0:
            continue
        if (abs(left-left2-256) > 2 or abs(right2-right-256) > 2
                or abs(right-left-512) > 3):
            continue
        expected = (left + right + 1) // 2
        differing_bits = value ^ expected
        if differing_bits == 0 or differing_bits & (differing_bits-1):
            continue
        corrected[row] = expected
        repairs.append(dict(row=int(row), original_q8=value, interpolated_q8=expected))
    return corrected.astype(float) / 256, repairs


def read_trace(path):
    meta = json.loads(Path(str(path) + ".json").read_text(encoding="utf-8-sig"))
    data = np.fromfile(path, dtype=TRACE)
    if (meta["stride"] != 4 or meta["bytes"] != TRACE.itemsize or meta["count"] != len(data)
            or meta["native_fs"] != 52083 or meta["error"] != 2 or meta["ref"] != 4
            or sha(path) != meta["trace_sha256"] or np.any(data["gate"] > 4)):
        raise ValueError("Trace metadata, hash or ADC gate counts are inconsistent.")
    return meta, data


def read_off(verified):
    meta = json.loads(Path(str(verified) + ".json").read_text(encoding="utf-8-sig"))
    selection = meta["selection"]
    if (selection["reference_audio_sha256"] != B_SHA256 or meta["mode"] != "primary"
            or meta["dropped_frames"] or selection["alignment"]["method"] not in ("waveform", "multi_channel_waveform")):
        raise ValueError("Need a continuous physical OFF recording verified against the original B source.")
    # Preserve the capture sidecars byte-for-byte, including their historical
    # absolute paths. The archive keeps its reference take alongside the trial.
    raw_path = Path(verified).parent / "raw" / "primary_0001.wav"
    if Path(verified).name != "primary_B.wav":
        raw_path = Path(selection["source_capture"])
    raw_meta = json.loads(Path(str(raw_path) + ".json").read_text(encoding="utf-8-sig"))
    fs, data = wavfile.read(raw_path)
    if (fs != 52083 or raw_meta["dropped_frames"] or raw_meta["mode"] != "primary"
            or data.dtype != np.int16 or data.ndim != 2 or data.shape[1] != 4):
        raise ValueError("Original OFF capture is incompatible.")
    return selection, raw_path, data


def bandpass(data, fs):
    return signal.sosfilt(signal.butter(4, [150, 3000], btype="bandpass", fs=fs, output="sos"), data)


def clean_matches(kt, physical, source_index, fs, nominal_offset, scale):
    # Establish relative alignment via the two PHYSICAL J4 recordings in clean
    # windows. The known-file index supplies a coarse search location only.
    rate = fs / 4
    off = bandpass(physical[:len(physical)//4*4, 3].reshape(-1,4).astype(float).mean(axis=1), rate)
    trace = bandpass(kt["reference"].astype(float), rate)
    window, search = round(.15 * rate), round(.04 * rate)
    clean = (source_index >= 0) & (kt["gate"] == 0) & (kt["command"] == 0)
    matches = []
    for start, end in true_runs(clean):
        for index in range(start + round(.08*rate), end - window, window):
            source = source_index[index]
            # Off block 0 ends on native frame 3, just like KT block 0.
            guess = round(nominal_offset*rate + scale*source - .75)
            if guess < search or guess + window + search > len(off):
                continue
            template = trace[index:index+window]
            template = template - template.mean()
            energy = float(template @ template)
            if energy < window * 4**2:
                continue
            region = off[guess-search:guess+window+search]
            sums = np.r_[0, np.cumsum(region)]
            squares = np.r_[0, np.cumsum(region**2)]
            variance = squares[window:] - squares[:-window] - (sums[window:]-sums[:-window])**2/window
            scores = signal.correlate(region, template, mode="valid") / np.sqrt(np.maximum(variance*energy, 1e-20))
            peak = int(np.argmax(scores))
            if scores[peak] >= .21:
                observed = guess-search+peak
                adjustment = observed + .75 - nominal_offset*rate - scale*source
                matches.append((index, adjustment, float(scores[peak])))
    if len(matches) < 3:
        raise ValueError(f"상쇄를 켠 녹음과 기준 녹음에서 같은 시각으로 확인된 J4 구간이 {len(matches)}개입니다. "
                         "감쇠량 비교에는 최소 3개가 필요합니다.")
    delta = np.median([m[1] for m in matches])
    accepted = [m for m in matches if abs(m[1]-delta) <= rate*.006]
    if (len(accepted) < 3 or len(accepted) < .65*len(matches)
            or accepted[-1][0] - accepted[0][0] < rate*.4):
        raise ValueError("J4에서 찾은 구간들의 재생 시각이 일관되지 않아 감쇠량을 계산하지 않았습니다.")
    median = float(np.median([m[1] for m in accepted]))
    return median, dict(accepted=len(accepted), total=len(matches), adjustment_ms=1000*median/rate,
        median_corr=float(np.median([m[2] for m in accepted])),
        anchor_span_s=(accepted[-1][0]-accepted[0][0])/rate,
        max_anchor_deviation_ms=max(abs(m[1]-median) for m in accepted)*1000/rate)


def sinc_samples(samples, positions):
    # The OFF signal is sampled at native rate. Band-limited interpolation
    # preserves the level of the common audio band at fractional positions.
    output = np.empty(len(positions), dtype=float)
    offsets = np.arange(-11, 13)
    for start in range(0, len(output), 4096):
        pos = positions[start:start+4096]
        indices = np.floor(pos).astype(int)[:,None] + offsets
        distance = pos[:,None] - indices
        kernel = np.sinc(distance) * np.sinc(distance/12)
        kernel /= np.sum(kernel, axis=1)[:,None]
        output[start:start+len(pos)] = np.sum(samples[np.clip(indices, 0, len(samples)-1)]*kernel, axis=1)
    return output


def summarize(before, after, runs):
    if not runs:
        return None
    a = np.concatenate([before[s:e] for s,e in runs])
    b = np.concatenate([after[s:e] for s,e in runs])
    p = float(a @ a / len(a))
    q = float(b @ b / len(b))
    return dict(off_rms_pcm=float(np.sqrt(p)), on_rms_pcm=float(np.sqrt(q)),
                reduction_db=float(10*np.log10(max(p,1e-30)/max(q,1e-30))))


def evaluate(verified, capture, folder, profile, alternative_off=None):
    meta, rows = read_trace(capture)
    if profile:
        cfg = json.loads(profile.read_text(encoding="utf-8-sig"))
        if (cfg.get("reference_audio_sha256") != B_SHA256 or cfg.get("schema") != "declared-known-source-adaptive-v2"
                or sha(profile.with_suffix(".pcm")) != meta["asset_sha256"]):
            raise ValueError("Trace and B source bundle do not match.")
    selection, off_path, raw = read_off(verified)
    fs, rate = meta["native_fs"], meta["native_fs"]/4
    phase, phase_repairs = source_phase(rows["index"], rate)
    lock = rows["index"] >= 0
    if not lock.any():
        raise ValueError("No file-locked microphone samples to compare.")
    align = selection["alignment"]
    adjust, evidence = clean_matches(rows, raw, phase, fs, align["offset_s"], align["clock_scale"])
    indices = np.arange(len(rows))
    phase_filled = np.interp(indices, indices[lock], phase[lock])
    end_positions = fs*align["offset_s"] + 4*(align["clock_scale"]*phase_filled + adjust)
    # Causal four-native-sample box average at each OFF endpoint, then apply
    # the same PCM truncation used by the KT ISR. No gain matching across takes.
    off_native = signal.lfilter([.25]*4,[1],raw[:,1].astype(float))
    off = np.trunc(sinc_samples(off_native, end_positions))
    on = rows["error"].astype(float)
    lo, hi = selection["requested_reference_interval_s"]
    inside = lock & (phase >= (lo+.05)*rate) & (phase <= (hi-.05)*rate)
    # A file can remain audible through lock loss. Require independently locked
    # endpoints to agree with propagation of the H7 clock before filling gaps.
    live_indices = np.flatnonzero(lock)
    phase_jumps = np.diff(phase[live_indices]) - np.diff(live_indices)
    if not len(phase_jumps) or np.abs(phase_jumps).max() > rate*.004:
        raise ValueError("File phase disagrees across lock gaps by more than 4 ms.")
    armed = np.flatnonzero(lock & (rows["gate"] > 0) & (rows["command"] != 0))
    if not len(armed):
        raise ValueError("No physical speaker drive was captured.")
    experiment = ((indices >= armed[0]) & (indices <= live_indices[-1])
                  & (phase_filled >= (lo+.05)*rate) & (phase_filled <= (hi-.05)*rate))
    experiment_runs = true_runs(experiment)
    if len(experiment_runs) != 1 or experiment_runs[0][1]-experiment_runs[0][0] < rate:
        raise ValueError("No continuous, source-matched one-second acoustic trial.")
    # Report shorter gated bursts separately, after 100 ms for room settling.
    guard = round(.10*rate)
    tail = round(.025*rate)
    all_driven = true_runs(inside & (rows["gate"]==4))
    driven = [(s+guard,e-tail) for s,e in all_driven
              if e-s >= guard+tail+round(.04*rate) and np.any(rows["command"][s:e])]
    quiet = [(s+guard,e-guard) for s,e in true_runs(inside & (rows["gate"]==0) & (rows["command"]==0))
             if e-s >= 2*guard+round(.15*rate)]
    filtered_off, filtered_on = bandpass(off,rate), bandpass(on,rate)
    s,e = experiment_runs[0]
    clip_off, clip_on = off[s:e].copy(), on[s:e].copy()
    # A single scalar is applied to BOTH raw physical microphone files so the
    # field level difference survives playback. Do not separately normalize.
    maximum = max(np.max(np.abs(clip_off)), np.max(np.abs(clip_on)), 1.)
    gain = 0.80*32767/maximum
    audio_off = np.rint(clip_off*gain).astype(np.int16)
    audio_on = np.rint(clip_on*gain).astype(np.int16)
    folder.mkdir(parents=True,exist_ok=True)
    paths = [folder/x for x in ("J2_OFF.wav","J2_ON.wav","J2_OFF_then_ON.wav","field.json")]
    if any(path.exists() for path in paths):
        raise FileExistsError("Choose an unused output folder.")
    wavfile.write(paths[0], round(rate), audio_off)
    wavfile.write(paths[1], round(rate), audio_on)
    wavfile.write(paths[2], round(rate), np.r_[audio_off,np.zeros(round(rate*.65),dtype=np.int16),audio_on])
    report = dict(off=str(off_path.resolve()), on=str(capture.resolve()), off_sha256=sha(off_path),
        on_sha256=meta["trace_sha256"], reference_audio_sha256=B_SHA256, location="J2, fixed array corner",
        source_search="confirmed source-index plus pre-drive physical J4 cross-correlation", alignment=evidence,
        single_row_source_index_repairs=phase_repairs,
        treatment_150_3000_hz=summarize(filtered_off,filtered_on,experiment_runs),
        treatment_wide=summarize(off,on,experiment_runs), gate_bursts=len(all_driven),
        gate_seconds_within_audio=np.count_nonzero(rows["gate"][s:e]==4)/rate,
        longest_gate_seconds=max((b-a for a,b in all_driven),default=0)/rate,
        max_bracket_clock_mismatch_ms=float(np.max(np.abs(phase_jumps)))*1000/rate,
        driven_seconds=sum(e-s for s,e in driven)/rate, off_quiet_check_seconds=sum(e-s for s,e in quiet)/rate,
        reduction_150_3000_hz=summarize(filtered_off,filtered_on,driven),
        silent_150_3000_hz=summarize(filtered_off,filtered_on,quiet),
        whole_recorded_band=summarize(off,on,driven), paired_source_intervals_s=[[phase[s]/rate,phase[e-1]/rate] for s,e in driven],
        audio_interval_s=[phase_filled[s]/rate,phase_filled[e-1]/rate], audio_seconds=(e-s)/rate,
        audio_common_gain=gain, audio_header_fs=round(rate), effective_capture_fs=rate,
        listening_files=[str(path.resolve()) for path in paths[:3]],
        interpretation="Positive dB means lower measured pressure at J2. Each condition is a separate physical replay. The treatment and listening files include EVERY sample from first speaker engagement through the end of the verified interval, including loss of gate and reverberation. Short driven-only results omit the first 100 ms and last 25 ms of each burst. Listening files are 4-sample downsampled mono microphone recordings with identical gain. Playback matching verifies timing but does not control positioning, level, or room changes.")
    if alternative_off is not None:
        # Independent source-only replay versus the primary OFF baseline on
        # the same source times. This is a repeat-difference diagnostic.
        try:
            alt_selection, alt_path, alt_raw = read_off(alternative_off)
            alt_align = alt_selection["alignment"]
            alt_adjust, alt_evidence = clean_matches(rows, alt_raw, phase, fs, alt_align["offset_s"], alt_align["clock_scale"])
            alt_positions = fs*alt_align["offset_s"] + 4*(alt_align["clock_scale"]*phase_filled + alt_adjust)
            alt_native = signal.lfilter([.25]*4,[1],alt_raw[:,1].astype(float))
            alt = bandpass(np.trunc(sinc_samples(alt_native, alt_positions)),rate)
            report["second_off_diagnostic"] = dict(path=str(alt_path.resolve()), sha256=sha(alt_path), alignment=alt_evidence,
                off_levels_driven_interval=summarize(alt, filtered_off, driven),
                on_relative_to_second_off=summarize(alt,filtered_on,driven),
                off_levels_treatment_interval=summarize(alt,filtered_off,experiment_runs),
                treatment_relative_to_second_off=summarize(alt,filtered_on,experiment_runs),
                interpretation="off_levels_driven_interval.reduction_db compares the two speaker-silent replays in the same intervals; a positive value means the more recent OFF replay was quieter.")
        except (ValueError, KeyError, OSError) as exc:
            report["second_off_diagnostic"] = dict(unavailable=str(exc))
    paths[-1].write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verified-off", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--profile-json", type=Path)
    parser.add_argument("--second-verified-off", type=Path, help="Optional second physical source-only repeat for repeatability comparison.")
    args=parser.parse_args()
    result=evaluate(args.verified_off,args.trace,args.output_dir,args.profile_json,args.second_verified_off)
    print(json.dumps({k:v for k,v in result.items() if k in ("driven_seconds","reduction_150_3000_hz","silent_150_3000_hz","audio_seconds","alignment")},indent=2))
