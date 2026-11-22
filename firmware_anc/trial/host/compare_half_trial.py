"""Compare three physical J2 replays at the same time in the original B file."""
import json
import os
import tempfile
from pathlib import Path
from typing import NamedTuple

import numpy as np

from compare_known_capture import (
    bandpass, clean_matches, read_off, read_trace, sha, source_phase, true_runs,
)


RATE = 52083 / 4
START, END = 5.25, 14.45
CONTROLS = {
    "off": ("OFF_20261119_194938_582977/off.trace",
            "8596f49b785f685adccadab01378fe7519cef37b2eb20351e198271f3e669f50"),
    "full": ("ON_20261119_193358_859461/on.trace",
             "62848ed6c7d31f36cfda7098e28ceeb1a468e41bbdb53e8de778fc44a9d0d883"),
}
ASSET = "4af4d26a1275ef31caabc1658d65ac4d41917006f8bf67afc18ccd522d62f6bb"
RAW = "20592b799a4bf0b1ddffe77f4965f2e06e4c1de1438a0153918d6281f4bff088"


class Capture(NamedTuple):
    times: np.ndarray
    audio: np.ndarray
    quiet: np.ndarray
    locked: np.ndarray
    rows: np.ndarray


def _coverage(capture, selected):
    rows = capture.rows[selected]
    command = rows["command"].astype(float)
    return dict(seconds=float(len(rows)/RATE), locked_s=float(np.sum(selected & capture.locked)/RATE),
                gate_open_s=float(rows["gate"].astype(float).sum()/(4*RATE)),
                dac_nonzero_blocks_s=float(np.count_nonzero(command)/RATE),
                dac_rms=float(np.sqrt(np.mean(command**2))),
                selected_dac_peak=float(np.max(np.abs(command))))


def _check_j4_gaps(off, capture, anchor_difference_s):
    """Compare actual gap audio with the locked OFF J4 at true and wrong source times."""
    off_rows = np.flatnonzero(off.locked)
    off_times = off.times[off_rows]
    reference = bandpass(off.rows["reference"].astype(float), RATE)
    recorded = bandpass(capture.rows["reference"].astype(float), RATE)
    decoys = [-.70, -.63, -.51, .43, .51, .57, .71]
    lag = 7  # +/- 0.54 ms around the measured pre-drive relative J4 timing
    evidence = dict(passed=True, gaps=[], decoy_offsets_s=decoys, lag_samples=lag,
                    predrive_offset_ms=anchor_difference_s*1000,
                    min_correlation=.30, min_margin_over_wrong_time=.08)
    for a,b in true_runs(~capture.locked):
        if a == 0 or b == len(recorded) or capture.times[b] <= START or capture.times[a-1] >= END:
            continue
        gap = dict(source_interval_s=[capture.times[a],capture.times[b-1]], checks=[])
        evidence["gaps"].append(gap)
        # A continuing ANC waveform could itself match B. Only promote a gap
        # during which the DAC is silent after the initial output ramp-down.
        if b-a < round(.10*RATE) or np.any(capture.rows["command"][a+round(.025*RATE):b]):
            gap["reason"] = "Gap too short to check independently, or DAC still active after 25 ms."
            evidence["passed"] = False
            continue
        edges = list(range(a,b,round(.15*RATE)))+[b]
        if len(edges) >= 3 and edges[-1]-edges[-2] < round(.10*RATE):
            del edges[-2]
        for start,stop in zip(edges,edges[1:]):
            n = stop-start
            template = recorded[start:stop]-np.mean(recorded[start:stop])
            scores = []
            for shift in [0.,*decoys]:
                when = capture.times[start]+anchor_difference_s+shift
                center = off_rows[np.argmin(np.abs(off_times-when))]
                lo,hi = center-lag,center+n+lag
                if (abs(off.times[center]-when) > 2/RATE or lo<0 or hi>len(reference)
                        or not np.all(off.locked[lo:hi])):
                    break
                candidates = np.lib.stride_tricks.sliding_window_view(reference[lo:hi], n)
                candidates = candidates-candidates.mean(axis=1, keepdims=True)
                norm = np.linalg.norm(candidates,axis=1)*np.linalg.norm(template)
                if np.any(norm <= 0):
                    break
                scores.append(float(np.max(np.sum(candidates*template,axis=1)/norm)))
            passed = (len(scores)==len(decoys)+1 and scores[0]>=evidence["min_correlation"]
                      and scores[0]-max(scores[1:])>=evidence["min_margin_over_wrong_time"])
            gap["checks"].append(dict(source_s=capture.times[start], n=int(n), passed=passed,
                                      same_time_r=scores[0] if scores else None,
                                      wrong_time_r=scores[1:]))
            evidence["passed"] &= passed
    return evidence


def _trial(path, role, physical, alignment):
    meta, rows = read_trace(path)
    if meta["asset_sha256"] != ASSET or meta["delay"] != 96:
        raise ValueError(f"{role} 녹음의 B 음원 자산 또는 출력 지연 설정이 다릅니다.")
    if role in CONTROLS and meta["trace_sha256"] != CONTROLS[role][1]:
        raise ValueError(f"{role} 기준 녹음의 해시가 다릅니다.")
    if role == "half" and (meta.get("requested_output_percent"), meta.get("known_output_percent"),
                           meta.get("known_band_spill")) != (50, 50, 1):
        raise ValueError("50% 출력 요청과 H7의 실제 50% 설정 및 보정 모드를 확인할 수 없습니다.")

    command = rows["command"].astype(float)
    peak = np.max(np.abs(command), initial=0.)
    driven = rows["gate"] > 0
    # Quiet mode keeps counting eligible gate frames while zeroing every DAC word.
    # Active runs can also have a short DAC tail when the gate closes.
    if ((role == "off" and peak != 0)
            or (role == "full" and not (1950 < peak <= 3900))
            or (role == "half" and not (0 < peak <= 1950))):
        raise ValueError(f"{role} 녹음에 기록된 DAC 출력 또는 게이트 상태가 설정과 다릅니다.")

    phase, repairs = source_phase(rows["index"], RATE)
    locked = np.flatnonzero(phase >= 0)
    ticks = phase[locked] / RATE
    if len(ticks) < 2 or ticks[0] > START or ticks[-1] < END:
        raise ValueError(f"{role} 녹음의 동기 시각이 B {START}~{END}초 전체를 양쪽에서 확인하지 못했습니다.")
    # Interpolation only between actual locks. Check the elapsed ADC clock at both ends
    # of each gap in the comparison. A gap longer than the physical anchor window
    # would leave a full 150 ms waveform window unverified.
    elapsed = np.diff(locked) / RATE
    overlaps = (ticks[1:] >= START) & (ticks[:-1] < END)
    gap = float(np.max((np.diff(locked)[overlaps]-1)/RATE, initial=0.))
    mismatch = float(np.max(np.abs(np.diff(ticks)[overlaps]-elapsed[overlaps]), initial=0.))
    # Tracker clock corrections can step backward a few samples. Check total
    # clock consistency without treating such bounded corrections as a lost lock.
    expected = np.interp(locked, [locked[0], locked[-1]], [ticks[0], ticks[-1]])
    clock_error = float(np.max(np.abs(ticks-expected)))
    if mismatch > .004 or clock_error > .004:
        raise ValueError(f"{role} 녹음의 시계 오차 {max(clock_error,mismatch)*1000:.2f}ms가 큽니다.")
    timeline = np.interp(np.arange(len(rows)), locked, ticks, left=np.nan, right=np.nan)
    target = (timeline >= START) & (timeline < END)
    gate = rows["gate"][target]
    if role != "off" and not np.any((command[target] != 0) & (gate > 0)):
        raise ValueError(f"{role} 녹음에서 비교 구간에 실제 출력된 DAC 값이 없습니다.")

    active = driven | (command != 0)
    first_gate = int(np.flatnonzero(active)[0]) if active.any() else len(rows)
    stop = min(first_gate, int(np.flatnonzero(target)[0]))
    before = (phase[:stop] >= 0)
    if not before.any():
        raise ValueError(f"{role} 녹음에서 출력 전 J4 비교 구간을 찾지 못했습니다.")
    _, anchors = clean_matches(rows[:stop], physical, phase[:stop], 52083,
                               alignment["offset_s"], alignment["clock_scale"])
    if abs(anchors["adjustment_ms"]) > 4.:
        raise ValueError(f"{role} 녹음의 J4 파형과 B 시각 차이가 4ms를 넘습니다.")

    info = dict(path=str(path), sha256=meta["trace_sha256"], asset_sha256=ASSET,
                output_percent={"off": 0, "full": 100, "half": 50}[role],
                output_evidence=("pinned historical recording and actual DAC" if role in CONTROLS
                                 else "host requested 50, H7 reported 50, corrected spill and actual DAC"),
                j4_predrive=anchors, repaired_index_rows=len(repairs),
                dac_peak=float(peak),
                max_bracketed_gap_s=gap, max_bracket_clock_error_ms=mismatch*1000,
                max_locked_clock_error_ms=clock_error*1000)
    quiet = np.zeros(len(rows), dtype=bool)
    quiet[:stop] = before
    capture = Capture(timeline, bandpass(rows["error"].astype(float), RATE), quiet, phase >= 0, rows)
    info["nominal_bracketed_window"] = _coverage(capture, target)
    return capture, info


def _measure(folder, trace, report):
    selection, raw_path, physical = read_off(folder/"primary_B.wav")
    if sha(raw_path) != RAW:
        raise ValueError("J4 시각 확인용 원본 녹음의 해시가 다릅니다.")
    report["reference_audio_sha256"] = selection["reference_audio_sha256"]
    report["physical_j4_anchor"] = dict(path=str(raw_path), sha256=RAW)
    paths = {k: folder / v[0] for k, v in CONTROLS.items()}
    paths["half"] = trace
    results = {}
    for role, path in paths.items():
        capture, info = _trial(path, role, physical, selection["alignment"])
        report["recordings"][role] = info
        results[role] = capture

    # Find the longest common period with real locks and zero drive in all three.
    # A millisecond grid selects bounds only. RMS uses the native trace samples.
    grid = np.arange(0, round(START*1000))/1000
    common = np.ones(len(grid), dtype=bool)
    for capture in results.values():
        available = np.zeros(len(grid), dtype=bool)
        for a,b in true_runs(capture.quiet):
            available |= (grid >= capture.times[a]+.08) & (grid < capture.times[b-1]-.08)
        common &= available
    intervals = true_runs(common)
    if not intervals:
        raise ValueError("세 녹음에서 공통 출력 전 무음 구간을 찾지 못했습니다.")
    a,b = max(intervals, key=lambda pair: pair[1]-pair[0])
    if (b-a) < 400:
        raise ValueError("세 녹음에서 공통 출력 전 J2 기준 레벨을 확인할 구간이 0.4초 미만입니다.")

    predrive_bounds = [(a/1000,b/1000)]
    treatment_bounds = [(START, END)]
    subset = any(info["max_bracketed_gap_s"] > .15 for info in report["recordings"].values())
    if subset:
        # Intersect actual source-lock intervals. Never select by gate state, DAC or J2 level.
        # Stop at the last observed time instead of extending a run one sample into a gap.
        for capture in results.values():
            observed = [(capture.times[a], capture.times[b-1]) for a,b in true_runs(capture.locked)]
            treatment_bounds = [(max(lo, left), min(hi, right)) for lo,hi in treatment_bounds
                                for left,right in observed if max(lo, left) < min(hi, right)]
        if not treatment_bounds:
            raise ValueError("세 녹음에서 공통으로 동기가 확인된 B 구간이 없습니다.")

    common_bounds = treatment_bounds
    gap_checks = {}
    if subset:
        anchors = report["recordings"]
        for name,capture in results.items():
            if anchors[name]["nominal_bracketed_window"]["locked_s"] < anchors[name]["nominal_bracketed_window"]["seconds"]:
                if name == "off":
                    gap_checks[name] = dict(passed=False, reason="No independent local OFF for this gap.")
                else:
                    offset = (anchors[name]["j4_predrive"]["adjustment_ms"]
                              - anchors["off"]["j4_predrive"]["adjustment_ms"])/1000
                    gap_checks[name] = _check_j4_gaps(results["off"], capture, offset)
        report["j4_gap_verification"] = gap_checks
    corroborated = bool(gap_checks) and all(item["passed"] for item in gap_checks.values())
    if corroborated:
        treatment_bounds = [(START,END)]
    report["scope"] = ("full_window_with_j4_gap_checks" if corroborated else
                       "common_locked_subset" if subset else "full_window")
    report["full_window_verified"] = not subset or corroborated
    report["requested_source_interval_s"] = [START, END]
    sections = [("predrive", predrive_bounds), ("treatment", treatment_bounds)]
    if corroborated:
        sections.append(("treatment_common_locked", common_bounds))
    for key, spans in sections:
        levels = {}
        for name,capture in results.items():
            mask = np.zeros(len(capture.times), dtype=bool)
            for lo,hi in spans:
                mask |= (capture.times >= lo) & (capture.times < hi)
            if (key == "treatment" and subset and not corroborated) or key == "treatment_common_locked":
                mask &= capture.locked
            if not mask.any():
                raise ValueError(f"{name} 녹음에서 공통 측정 구간이 비었습니다.")
            if key == "treatment":
                info = report["recordings"][name]
                info.update(_coverage(capture, mask))
                if name != "off" and not np.any((capture.rows["gate"][mask] > 0)
                                                 & (capture.rows["command"][mask] != 0)):
                    raise ValueError(f"{name} 녹음에서 공통 측정 구간의 실제 DAC 출력을 확인할 수 없습니다.")
            clip = capture.audio[mask]
            levels[name] = float(np.sqrt(np.mean(clip**2)))
        if not all(v > 0 and np.isfinite(v) for v in levels.values()):
            raise ValueError(f"{key} J2 레벨을 확인할 수 없습니다.")
        duration = float(sum(hi-lo for lo,hi in spans))
        report[key] = dict(source_intervals_s=spans, compared_source_s=duration, j2_rms_pcm=levels,
                           off_to_full_db=float(20*np.log10(levels["off"]/levels["full"])),
                           off_to_half_db=float(20*np.log10(levels["off"]/levels["half"])),
                           full_to_half_db=float(20*np.log10(levels["full"]/levels["half"])))
        if len(spans) == 1:
            report[key]["source_interval_s"] = list(spans[0])
        if key.startswith("treatment"):
            report[key]["excluded_source_s"] = max(0., END-START-duration)


def compare_half_trial(folder, trace):
    """Save half_comparison.json alongside the 50% trace, including failure reason."""
    folder, trace = Path(folder), Path(trace)
    path = trace.parent/"half_comparison.json"
    report = dict(status="unavailable", band_hz=[150,3000], location="J2", recordings={},
                  convention="Positive dB means lower measured J2 RMS in the second replay. "
                             "Independent physical takes, no gain normalization. Predrive is speaker-silent. "
                             "Gate time counts eligible samples, including in muted OFF. DAC records output.")
    try:
        _measure(folder, trace, report)
        report["status"] = "ok"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report["reason"] = str(exc)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     prefix=".half_comparison_", suffix=".tmp", delete=False) as out:
        temporary = Path(out.name)
        try:
            json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write("\n")
        except BaseException:
            out.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    if report["status"] == "ok":
        trial, quiet = report["treatment"], report["predrive"]
        full, half = (report["recordings"][role] for role in ("full","half"))
        period = f"B {START}~{END}초"
        if report["scope"] == "common_locked_subset":
            print(f"B {START}~{END}초 중 공통 동기 {trial['compared_source_s']:.2f}초만 비교 · "
                  f"미확인 {trial['excluded_source_s']:.2f}초 제외 · 전체 구간 감쇠량 미확인")
            period = "공통 동기 구간"
        elif report["scope"] == "full_window_with_j4_gap_checks":
            direct = report["treatment_common_locked"]["compared_source_s"]
            print(f"공통 직접 동기 {direct:.2f}초 · 나머지 {END-START-direct:.2f}초는 "
                  "스피커 OFF 때의 같은 시각 J4 실측 파형과 일치해 전체 구간을 비교했습니다.")
        print(f"J2 · {period} · OFF 대비 100% {trial['off_to_full_db']:+.2f} dB, "
              f"50% {trial['off_to_half_db']:+.2f} dB · 100% 대비 50% "
              f"{trial['full_to_half_db']:+.2f} dB (양수는 감소)")
        print(f"출력 조건을 충족한 시간 · 100% {full['gate_open_s']:.2f}초, "
              f"50% {half['gate_open_s']:.2f}초 · DAC 값이 0이 아닌 블록의 합계 "
              f"{full['dac_nonzero_blocks_s']:.2f}초, {half['dac_nonzero_blocks_s']:.2f}초")
        print(f"스피커 출력 전 OFF 대비 차이 · 100% {quiet['off_to_full_db']:+.2f} dB, "
              f"50% {quiet['off_to_half_db']:+.2f} dB")
    else:
        print(f"J2 감쇠량 비교 보류 · {report['reason']}")
        print(f"원본 측정 기록 {trace}")
    return report
