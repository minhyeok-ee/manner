"""Compare two counterbalanced replays of B at J2, using the assigned treatment in every bin."""
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from compare_half_trial import ASSET, RAW, RATE, Capture, _coverage
from compare_known_capture import bandpass, clean_matches, read_off, read_trace, sha, source_phase, true_runs


GUARD = .15
BIN_STARTS = (6., 8., 10., 12.)


def _capture(path, ab, physical, alignment):
    meta, rows = read_trace(path)
    settings = (meta.get("requested_ab"), meta.get("known_ab"), meta.get("requested_output_percent"),
                meta.get("known_output_percent"), meta.get("known_band_spill"), meta.get("delay"))
    if (settings != (ab, ab, 50, 50, 1, 96) or meta.get("asset_sha256") != ASSET
            or meta.get("crossover_pair_id") != path.parent.name):
        raise ValueError(f"{path.name}의 교차 순서, 출력, B 자산 또는 시험 ID가 일치하지 않습니다.")
    command = rows["command"].astype(float)
    if np.max(np.abs(command), initial=0.) > 1950:
        raise ValueError(f"{path.name}에서 50% DAC 범위를 벗어난 샘플이 있습니다.")
    phase, repairs = source_phase(rows["index"], RATE)
    idx = np.flatnonzero(phase >= 0)
    if len(idx) < 2:
        raise ValueError(f"{path.name}에서 B 동기 구간을 찾지 못했습니다.")
    seconds = phase[idx] / RATE
    clock = np.polyfit(idx, seconds, 1)
    residual = float(np.max(np.abs(seconds-np.polyval(clock,idx))))
    bracket_error = float(np.max(np.abs(np.diff(seconds)-np.diff(idx)/RATE)))
    if max(residual,bracket_error) > .004:
        raise ValueError(f"{path.name}의 B 시각과 ADC 시계가 4ms 이상 어긋났습니다.")
    times = np.interp(np.arange(len(rows)), idx, seconds, left=np.nan, right=np.nan)
    before = np.flatnonzero((times >= 6.) | (command != 0))
    stop = int(before[0]) if len(before) else len(rows)
    _, evidence = clean_matches(rows[:stop], physical, phase[:stop], 52083,
                                alignment["offset_s"],alignment["clock_scale"])
    if abs(evidence["adjustment_ms"]) > 4.:
        raise ValueError(f"{path.name}의 출력 전 J4 시각이 실측 기준과 맞지 않습니다.")
    quiet = np.zeros(len(rows), dtype=bool)
    quiet[:stop] = (phase[:stop] >= 0) & (command[:stop] == 0)
    info = dict(path=str(path), trace_sha256=meta["trace_sha256"], asset_sha256=ASSET,
                requested_ab=ab, known_ab=meta["known_ab"], effective_output_percent=50,
                corrected_spill=meta["known_band_spill"], j4_predrive=evidence,
                max_clock_residual_ms=residual*1000, max_bracket_error_ms=bracket_error*1000,
                timestamp_repairs=repairs, recorded_dac_peak=float(np.max(np.abs(command))))
    return Capture(times,bandpass(rows["error"].astype(float), RATE),quiet,phase>=0,rows),info


def _common_bounds(captures, start, end, quiet=False):
    bounds = [(start,end)]
    for cap in captures.values():
        availability = []
        for a,b in true_runs(cap.quiet if quiet else cap.locked):
            margin = .08 if quiet else 0.
            lo,hi = cap.times[a]+margin, cap.times[b-1]-margin
            if hi > lo:
                availability.append((lo,hi))
        bounds = [(max(lo,left),min(hi,right)) for lo,hi in bounds for left,right in availability
                  if max(lo,left) < min(hi,right)]
    return bounds


def _selected(cap, bounds):
    mask = np.zeros(len(cap.rows),dtype=bool)
    for lo,hi in bounds:
        mask |= (cap.times>=lo) & (cap.times<hi)
    return mask & cap.locked


def _rms(cap, mask):
    return float(np.sqrt(np.mean(cap.audio[mask]**2)))


def _db(off,on):
    if min(off,on) <= 0:
        raise ValueError("J2의 비교 가능한 신호 레벨이 없습니다.")
    return float(20*np.log10(off/on))


def _measure(paths, report):
    a,b = paths.values()
    if a.parent.resolve() != b.parent.resolve() or a.resolve() == b.resolve():
        raise ValueError("같은 시험 폴더에 저장된 서로 다른 A·B 녹음이 필요합니다.")
    selection, raw, physical = read_off(a.parent.parent/"primary_B.wav")
    if sha(raw) != RAW:
        raise ValueError("출력 전 J4 동기 확인용 기준 녹음의 해시가 다릅니다.")
    report["reference"] = dict(mp3_sha256=selection["reference_audio_sha256"],
                               physical_j4_path=str(raw),physical_j4_sha256=RAW)
    captures = {}
    for order,(label,path) in enumerate(paths.items(),start=1):
        captures[label],report["recordings"][label] = _capture(path,order,physical,selection["alignment"])
    if report["recordings"]["A"]["trace_sha256"] == report["recordings"]["B"]["trace_sha256"]:
        raise ValueError("두 패스가 같은 측정 데이터입니다.")

    quiet_bounds = _common_bounds(captures,1.5,6.-GUARD,quiet=True)
    if not quiet_bounds:
        raise ValueError("A·B 공통 출력 전 기준 구간을 확인할 수 없습니다.")
    quiet = max(quiet_bounds,key=lambda x:x[1]-x[0])
    if quiet[1]-quiet[0]<.40:
        raise ValueError("출력 전 공통 기준 구간이 0.4초 미만입니다.")
    baseline = {k:_rms(cap,_selected(cap,[quiet])) for k,cap in captures.items()}
    report["predrive"] = dict(source_interval_s=quiet,j2_rms_pcm=baseline,
                              b_relative_to_a_db=_db(baseline["B"],baseline["A"]))

    energy = {"on":0., "off":0.}
    compared = 0.
    drive_by_pass = {"A": 0., "B": 0.}
    for i,start in enumerate(BIN_STARTS):
        lo,hi = start+GUARD,start+2.-GUARD
        on,off = ("A","B") if i%2==0 else ("B","A")
        spans = _common_bounds(captures,lo,hi)
        duration = float(sum(y-x for x,y in spans))
        entry = dict(bin=i+1,assigned_on=on,assigned_off=off,
                     source_bin_s=[start,start+2],requested_source_s=[lo,hi],
                     common_locked_spans_s=spans,used_s=duration,excluded_s=max(0.,hi-lo-duration),
                     recordings={})
        report["bins"].append(entry)
        rms = {}
        for label,cap in captures.items():
            nominal = (cap.times>=lo)&(cap.times<hi)
            # Check even bracketed unlocks for nonzero output in the assigned OFF
            # pass; stripping those rows from the energy result must not hide leakage.
            if label==off and np.any(cap.rows["command"][nominal]):
                raise ValueError(f"{i+1}번 구간의 OFF 패스 {label}에서 실제 DAC 출력이 기록됐습니다.")
            mask = _selected(cap,spans)
            e = entry["recordings"][label] = {}
            if nominal.any():
                e["recorded_bracketed"] = _coverage(cap,nominal)
            if mask.any():
                e["used"] = _coverage(cap,mask)
                e["used"]["gated_nonzero_dac_blocks_s"] = float(np.count_nonzero(
                    (cap.rows["gate"][mask] > 0) & (cap.rows["command"][mask] != 0))/RATE)
                rms[label] = e["j2_rms_pcm"] = _rms(cap,mask)
        if not duration or len(rms) < 2:
            entry["status"]="no_common_source_time"
            continue
        entry["status"] = "full" if duration >= hi-lo-1.e-9 else "partial"
        on_use = entry["recordings"][on]["used"]
        entry["assigned_on_had_output"] = on_use["gated_nonzero_dac_blocks_s"] > 0
        entry["off_to_on_db"] = _db(rms[off],rms[on])
        energy["on"] += duration*rms[on]**2
        energy["off"] += duration*rms[off]**2
        drive_by_pass[on] += on_use["dac_nonzero_blocks_s"]
        compared += duration
    driven = sum(drive_by_pass.values())
    if not compared or not driven:
        raise ValueError("같은 B 구간에서 확인할 수 있는 A·B 측정 또는 실제 ON 출력이 없습니다.")
    report["scope"] = "all_guarded_bins" if all(x["status"]=="full" for x in report["bins"]) else "common_locked_subset"
    levels = {k:float(np.sqrt(v/compared)) for k,v in energy.items()}
    report["pooled"] = dict(requested_s=4*(2-2*GUARD), compared_s=compared,
                            excluded_s=max(0.,4*(2-2*GUARD)-compared),
                            on_nonzero_dac_blocks_s_by_pass=drive_by_pass,
                            all_four_on_bins_delivered=all(x.get("assigned_on_had_output",False)
                                                           for x in report["bins"]),
                            on_nonzero_dac_blocks_s=driven,j2_rms_pcm=levels,
                            off_to_on_db=_db(levels["off"],levels["on"]))


def compare_crossover(trace_a, trace_b):
    """Save crossover_comparison.json beside the pair and return ok/unavailable."""
    paths = {"A":Path(trace_a),"B":Path(trace_b)}
    folder = paths["A"].parent
    report = dict(status="unavailable",pair_id=folder.name,location="J2",band_hz=[150,3000],
                  guard_each_edge_s=GUARD,recordings={},bins=[],
                  interpretation="Positive off_to_on_db means lower J2 RMS with the assigned output on. "
                                 "Two independent replays. Identical directly locked source spans per bin, "
                                 "selected without reference to J2 or on-time. No level normalization. "
                                 "Pooled energies are weighted by common source duration.")
    try:
        _measure(paths,report)
        report["status"]="ok"
    except (OSError,KeyError,TypeError,ValueError) as exc:
        report["reason"]=str(exc)
    with tempfile.NamedTemporaryFile("w",dir=folder,encoding="utf-8",delete=False) as out:
        temporary = Path(out.name)
    try:
        temporary.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        os.replace(temporary,folder/"crossover_comparison.json")
    finally:
        temporary.unlink(missing_ok=True)
    if report["status"]=="ok":
        result=report["pooled"]
        if report["scope"]=="common_locked_subset":
            print(f"부분 비교 · 공통 동기가 확인되지 않은 {result['excluded_s']:.2f}초 제외")
        if not result["all_four_on_bins_delivered"]:
            print("ON으로 배정된 네 구간 중 실제 출력을 확인하지 못한 구간이 있습니다.")
        print(f"J2 교차 시험 · {result['compared_s']:.2f}/{result['requested_s']:.2f}초 · "
              f"OFF 대비 ON {result['off_to_on_db']:+.2f} dB (양수는 감소)")
        print("구간별 dB · "+" / ".join(f"{w['off_to_on_db']:+.2f}" if "off_to_on_db" in w else "미확인"
                                     for w in report["bins"]))
        print(f"공통 구간에서 ON 패스의 DAC 출력 {result['on_nonzero_dac_blocks_s']:.2f}초 · "
              f"출력 전 B 패스의 J2 레벨은 A 대비 {report['predrive']['b_relative_to_a_db']:+.2f} dB")
    else:
        print(f"J2 교차 비교 보류 · {report['reason']}")
    return report
