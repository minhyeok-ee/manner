"""하이브리드 시험 비교: 같은 B 를 두 번 재생한 기록(A / B)에서 상쇄를 켠 구간과 끈 구간의 J2 레벨을 대역별로 견준다
=========================================================================================================
[시험 모양] 보드는 B 의 6~14초를 2초씩 네 구간으로 나눠 상쇄 출력을 번갈아 켠다 (KNHA: 1, 3번 구간 / KNHB: 2, 4번 구간).
     마스킹 잡음은 두 재생 모두 6~14초 내내 같은 크기로 나간다. 그래서 같은 구간의 A 와 B 는 상쇄만 다르다.
     기록(KT)의 dac 열에는 상쇄 출력만 남고, 마스킹이 나간 행은 gate 열의 256 자리로 표시된다.
     두 재생 모두 동기가 잡히고 마스킹이 나가고 있던 음원 시각끼리만 견준다 (보드가 재생마다 필터를 맞추는 데
     2.5초가 걸려, 동기가 늦게 잡힌 재생은 마스킹과 상쇄가 그만큼 늦게 시작한다).

[읽는 법] '줄어든 dB' 가 양수면 상쇄를 켰을 때 J2 가 조용해진 것이다. 상쇄가 맡는 대역(표의 저역 통과 아래)에서만
     양수가 나오고 그 위 대역은 0 근처여야 한다 (그 위는 스피커가 상쇄 신호를 내지 않는다).
     '재생 사이 차이' 는 출력 전(1.5~5.85초) 두 재생의 J2 레벨 차이다: 이 값보다 작은 dB 는 재생이 달라서 생긴 것일 수 있다.
     '마스킹으로 커진 dB' 는 6~14초의 끈 구간 레벨을 출력 전 레벨과 견준 것이다 (같은 재생 안에서, 음원의 다른 대목).
     마스킹 없이 잰 기록(--no-mask)에서는 이 값이 음원의 대목 차이일 뿐이다.
     '상쇄' 열은 그 대역이 표의 저역 통과(프로필의 hybrid.lowpass_hz) 아래에 드는지를 적는다: 다 들면 '맡음', 걸치면 '일부'.

실행:
    python compare_hybrid.py HYBRID_20261123_170000_000000        # 폴더 안의 a.trace, b.trace
    python compare_hybrid.py TAKES_20261124_083000 --takes        # 160~350, 350~500, 500~700, 700~1300, 1300~3000, 160~3000 Hz
    python compare_hybrid.py TAKES_20261124_083000 --bands 160-350,350-700
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy import signal

from compare_known_capture import TRACE, sha, source_phase, true_runs

RATE = 52083 / 4
GUARD = 0.15
BIN_STARTS = (6.0, 8.0, 10.0, 12.0)
QUIET = (1.5, 6.0 - GUARD)
BANDS = ((150, 350), (350, 700), (700, 1300), (1300, 3000), (150, 3000))
# run_takes_anc.py 가 보는 대역 (700 Hz 까지를 셋으로 나눠 본다)
# 160~250 Hz 를 따로 본다: B 는 이 대역에 되풀이되는 성분이 거의 없어 (J2 평균 파형 RMS 3 대 250~350 Hz 의 25) 줄지 않는다.
# 250~350 Hz 와 묶어 보면 '낮은 대역도 줄었다' 로 잘못 읽힌다.
TAKES_BANDS = ((160, 250), (250, 350), (350, 500), (500, 700), (700, 1300), (1300, 3000), (160, 3000))


def band_key(b):
    return f"{b[0]:g}-{b[1]:g}"


def parse_bands(text):
    """'160-350,350-500' -> ((160.0, 350.0), (350.0, 500.0))"""
    out = []
    for piece in text.split(","):
        lo, _, hi = piece.strip().partition("-")
        try:
            lo, hi = float(lo), float(hi)
        except ValueError:
            lo = hi = 0.0
        if not 20 <= lo < hi <= 6000:
            raise ValueError(f"대역 '{piece}' 은 '낮은 Hz-높은 Hz' 로 적습니다 (20~6000 Hz)")
        out.append((lo, hi))
    return tuple(out)


def band(x, lo, hi):
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=RATE, output="sos")
    return signal.sosfiltfilt(sos, x.astype(np.float64))


def repair_gate(rows):
    """gate 열에서 한 행만 '될 수 없는 값'(아래 8비트가 4 초과, 또는 256 자리보다 위의 비트)인 것을 이웃 값으로 고친다.
    기록에는 드물게 한 행의 한 비트가 뒤집혀 있다 (index 열에서도 본다: compare_known_capture.source_phase.
    2026-11-24 의 b.trace 는 0x104 사이에 0x144 가 한 행 있었다). 앞뒤 행의 값이 서로 같고 그 값과 한 비트만 다를 때만
    고친다: 그 밖의 것은 그대로 두어 아래의 검사에 걸리게 한다. 반환: 고친 행의 수."""
    gate = rows["gate"]
    fixed = 0
    for r in np.flatnonzero(((gate & 0xFF) > 4) | ((gate & 0xFE00) != 0)):
        if 0 < r < len(gate) - 1 and gate[r - 1] == gate[r + 1]:
            differing = int(gate[r]) ^ int(gate[r - 1])
            if differing and not differing & (differing - 1):
                gate[r] = gate[r - 1]
                fixed += 1
    return fixed


def read_hybrid_trace(path):
    """기록 + 곁 파일. gate 열의 256 자리(마스킹이 나간 행)를 떼어 내 따로 돌려준다."""
    meta = json.loads(Path(str(path) + ".json").read_text(encoding="utf-8-sig"))
    rows = np.fromfile(path, dtype=TRACE)
    meta["gate_repairs"] = repair_gate(rows)
    masked = (rows["gate"] & 0x100) != 0
    rows["gate"] &= 0xFF
    if (meta["stride"] != 4 or meta["bytes"] != TRACE.itemsize or meta["count"] != len(rows)
            or meta["native_fs"] != 52083 or meta["error"] not in (1, 2, 3) or meta["ref"] != 4
            or sha(Path(path)) != meta["trace_sha256"] or np.any(rows["gate"] > 4)):
        raise ValueError(f"{Path(path).name}: 기록과 곁 파일(.json)이 맞지 않습니다.")
    return meta, rows, masked


def load(path, ab):
    meta, rows, masked = read_hybrid_trace(path)
    if meta.get("requested_ab") != ab or meta.get("known_ab") != ab or meta.get("known_band_spill") != 1:
        raise ValueError(f"{path.name}: 교차 순서 또는 추적 설정이 맞지 않습니다.")
    phase, repairs = source_phase(rows["index"], RATE)
    idx = np.flatnonzero(phase >= 0)
    if len(idx) < 2:
        raise ValueError(f"{path.name}: B 동기 구간이 없습니다.")
    seconds = phase[idx] / RATE
    clock = np.polyfit(idx, seconds, 1)
    residual = float(np.max(np.abs(seconds - np.polyval(clock, idx))))
    times = np.interp(np.arange(len(rows)), idx, seconds, left=np.nan, right=np.nan)
    hybrid = meta.get("hybrid_mask_hp_hz") is not None
    return dict(path=path, meta=meta, rows=rows, times=times, locked=phase >= 0, residual_ms=1000 * residual,
                repairs=len(repairs), error=rows["error"].astype(np.float64),
                command=rows["command"].astype(np.float64), masked=masked, hybrid=hybrid,
                # 견줄 수 있는 행: 동기가 잡혀 있고, 하이브리드 기록이면 마스킹도 나가고 있어야 한다
                usable=(phase >= 0) & (masked if hybrid else True))


def locked_spans(cap, lo, hi, key="usable"):
    """[lo, hi) 안에서 견줄 수 있는 행(key)이 이어진 음원 시각 구간들."""
    out = []
    for a, b in true_runs(cap[key]):
        x, y = max(lo, cap["times"][a]), min(hi, cap["times"][b - 1])
        if y > x:
            out.append((x, y))
    return out


def common(spans_a, spans_b):
    return [(max(a, c), min(b, d)) for a, b in spans_a for c, d in spans_b if max(a, c) < min(b, d)]


def pick(cap, spans, key="usable"):
    mask = np.zeros(len(cap["rows"]), dtype=bool)
    for lo, hi in spans:
        mask |= (cap["times"] >= lo) & (cap["times"] < hi)
    return mask & cap[key]


def db(off, on):
    return float(20 * np.log10(off / on)) if off > 0 and on > 0 else float("nan")


def compare_hybrid(trace_a, trace_b, say=print, bands=None):
    """bands: 견줄 대역들 ((낮은 Hz, 높은 Hz), ...). 기본은 BANDS. 첫 대역은 구간별 값으로도 찍는다."""
    BANDS = tuple(tuple(b) for b in (bands or globals()["BANDS"]))
    caps = {"A": load(Path(trace_a), 1), "B": load(Path(trace_b), 2)}
    folder = Path(trace_a).parent
    if caps["A"]["meta"]["error"] != caps["B"]["meta"]["error"]:
        raise ValueError("두 재생의 대상 마이크가 다릅니다.")
    mic = f"J{caps['A']['meta']['error']}"
    filtered = {k: {b: band(c["error"], *b) for b in BANDS} for k, c in caps.items()}
    report = dict(status="unavailable", folder=folder.name, location=mic, guard_s=GUARD, bins=[], bands={},
                  recordings={k: dict(file=c["path"].name, clock_residual_ms=c["residual_ms"],
                                      timestamp_repairs=c["repairs"],
                                      locked_s=float(np.count_nonzero(c["locked"]) / RATE),
                                      mask_s=float(np.count_nonzero(c["masked"]) / RATE),
                                      anc_peak=float(np.max(np.abs(c["command"]))),
                                      **{key: c["meta"].get(key) for key in (
                                          "asset_sha256", "known_output_percent", "hybrid_mask_hp_hz",
                                          "hybrid_mask_db", "hybrid_anc_lowpass_hz")},
                                      # 자연음 클립으로 마스킹한 기록에만 있는 키 (없는 기록의 json 은 전과 같다)
                                      **{key: c["meta"][key] for key in ("hybrid_mask_clip", "hybrid_mask_clip_crc")
                                         if key in c["meta"]})
                              for k, c in caps.items()})
    if caps["A"]["meta"].get("asset_sha256") != caps["B"]["meta"].get("asset_sha256"):
        raise ValueError("두 재생의 파형 표가 다릅니다.")
    for key in ("hybrid_mask_hp_hz", "hybrid_mask_db", "hybrid_mask_clip_crc"):
        if caps["A"]["meta"].get(key) != caps["B"]["meta"].get(key):
            raise ValueError("두 재생의 마스킹 설정이 다릅니다.")

    # 출력 전 (두 재생이 얼마나 같은가)
    quiet = common(locked_spans(caps["A"], *QUIET, key="locked"), locked_spans(caps["B"], *QUIET, key="locked"))
    for k, c in caps.items():
        early = (c["times"] < QUIET[1]) & ((c["command"] != 0) | c["masked"])
        if np.any(early):
            raise ValueError(f"{k}: 6초 전에 스피커 출력(상쇄 또는 마스킹)이 기록됐습니다.")
    quiet_s = float(sum(y - x for x, y in quiet))
    pre = {}
    if quiet_s >= 0.4:
        for b in BANDS:
            level = {k: float(np.sqrt(np.mean(filtered[k][b][pick(caps[k], quiet, "locked")] ** 2))) for k in caps}
            pre[b] = level
    report["predrive"] = dict(common_s=quiet_s, levels={band_key(b): v for b, v in pre.items()})

    energy = {b: dict(on=0.0, off=0.0) for b in BANDS}
    compared = 0.0
    for i, start in enumerate(BIN_STARTS):
        lo, hi = start + GUARD, start + 2.0 - GUARD
        on, off = ("A", "B") if i % 2 == 0 else ("B", "A")
        spans = common(locked_spans(caps["A"], lo, hi), locked_spans(caps["B"], lo, hi))
        used = float(sum(y - x for x, y in spans))
        entry = dict(bin=i + 1, source_s=[start, start + 2.0], anc_on=on, used_s=used)
        report["bins"].append(entry)
        nominal_off = (caps[off]["times"] >= lo) & (caps[off]["times"] < hi)
        if np.any(caps[off]["command"][nominal_off]):
            raise ValueError(f"{i + 1}번 구간: 끈 재생({off})에 상쇄 출력이 기록됐습니다.")
        if used < 0.3:
            entry["status"] = "동기 또는 마스킹 부족"
            continue
        m_on, m_off = pick(caps[on], spans), pick(caps[off], spans)
        entry["anc_on_nonzero_s"] = float(np.count_nonzero(caps[on]["command"][m_on]) / RATE)
        entry["anc_rms"] = float(np.sqrt(np.mean(caps[on]["command"][m_on] ** 2)))
        if entry["anc_on_nonzero_s"] < 0.5 * used:
            entry["status"] = "상쇄 출력 없음"
            continue
        entry["status"] = "ok"
        entry["reduction_db"] = {}
        for b in BANDS:
            r_on = float(np.sqrt(np.mean(filtered[on][b][m_on] ** 2)))
            r_off = float(np.sqrt(np.mean(filtered[off][b][m_off] ** 2)))
            entry["reduction_db"][band_key(b)] = db(r_off, r_on)
            energy[b]["on"] += used * r_on ** 2
            energy[b]["off"] += used * r_off ** 2
        compared += used
    if not compared:
        raise ValueError("같은 B 구간에서 상쇄를 켠 재생과 끈 재생을 견줄 수 없습니다 (동기 또는 출력이 없다).")

    meta = caps["A"]["meta"]
    lowpass = meta.get("hybrid_anc_lowpass_hz")

    def covered(b):
        """이 대역을 상쇄가 맡는가 (표의 저역 통과 아래인가)."""
        if lowpass is None:
            return ""
        return "맡음" if b[1] <= lowpass else ("일부" if b[0] < lowpass else "-")

    for b in BANDS:
        key = band_key(b)
        on, off = np.sqrt(energy[b]["on"] / compared), np.sqrt(energy[b]["off"] / compared)
        row = dict(off_rms=float(off), on_rms=float(on), reduction_db=db(off, on), anc_band=covered(b))
        if b in pre:
            row["replay_difference_db"] = db(pre[b]["A"], pre[b]["B"])
            row["mask_added_db"] = float(20 * np.log10(off / np.sqrt((pre[b]["A"] ** 2 + pre[b]["B"] ** 2) / 2)))
        report["bands"][key] = row
    report["compared_s"] = compared
    report["status"] = "ok"
    (folder / "hybrid_comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=True) + "\n", encoding="utf-8")

    mask_db = meta.get("hybrid_mask_db")
    masking = "없음" if mask_db is not None and mask_db <= -99 else f"{meta.get('hybrid_mask_hp_hz')} Hz 위, {mask_db} dB"
    if meta.get("hybrid_mask_clip"):
        masking = f"자연음 클립 {meta['hybrid_mask_clip']} ({meta.get('hybrid_mask_hp_hz')} Hz 위), {mask_db} dB"
    say(f"하이브리드 비교 · {mic} · 견준 시간 {compared:.2f}초 (네 구간 최대 {4 * (2 - 2 * GUARD):.2f}초)")
    say(f"  상쇄: 표의 저역 통과 {lowpass} Hz, 출력 {meta.get('known_output_percent')}% · 마스킹: {masking}")
    say("  대역 (Hz)      끈 구간 RMS   켠 구간 RMS   줄어든 dB   재생 사이 차이   마스킹으로 커진 dB   상쇄")
    for b in BANDS:
        r = report["bands"][band_key(b)]
        say("  %5g~%-5g   %10.1f   %10.1f   %+8.2f   %+12.2f   %+14.2f   %s" % (
            b[0], b[1], r["off_rms"], r["on_rms"], r["reduction_db"],
            r.get("replay_difference_db", float("nan")), r.get("mask_added_db", float("nan")), r["anc_band"]))
    # 구간별 값은 상쇄가 맡는 대역 가운데 음원이 가장 큰 대역으로 찍는다 (끈 구간 RMS 기준. 맡는 대역이 없으면 첫 대역)
    owned = [b for b in BANDS[:-1] if report["bands"][band_key(b)]["anc_band"] == "맡음"] or [BANDS[0]]
    first = band_key(max(owned, key=lambda b: report["bands"][band_key(b)]["off_rms"]))
    say(f"  구간별 {first.replace('-', '~')} Hz: " + " / ".join(
        f"{e['reduction_db'][first]:+.2f}" if e.get("status") == "ok" else e.get("status", "?") for e in report["bins"]))
    for k, c in caps.items():
        first = np.flatnonzero(c["locked"])
        say(f"  {k}: 동기 {report['recordings'][k]['locked_s']:.1f}초 (B {c['times'][first[0]]:.1f}초부터),"
            f" 마스킹 {report['recordings'][k]['mask_s']:.1f}초, 시계 어긋남 최대 {c['residual_ms']:.2f} ms,"
            f" 상쇄 출력 최대 {report['recordings'][k]['anc_peak']:.0f}"
            + (f", 기록에서 고친 행 {c['meta']['gate_repairs']}" if c["meta"].get("gate_repairs") else ""))
    return report


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    bands = None
    try:
        if "--takes" in args:
            args.remove("--takes")
            bands = TAKES_BANDS
        if "--bands" in args:
            at = args.index("--bands")
            bands = parse_bands(args[at + 1])
            del args[at:at + 2]
    except (IndexError, ValueError) as exc:
        print(f"--bands 를 확인하세요 (예: --bands 160-350,350-700). {exc}")
        return 2
    if len(args) != 1:
        print(__doc__)
        return 2
    folder = Path(args[0])
    try:
        compare_hybrid(folder / "a.trace", folder / "b.trace", bands=bands)
    except (OSError, KeyError, ValueError) as exc:
        print(f"하이브리드 비교 보류 · {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
