"""자연음 마스킹을 재는 도구: 마스킹만 따로 틀어 받고 (solo), B 와 대역별로 견주고 (report), 판정 -> 마스킹을 본다 (lv)
=====================================================================================================
[왜] 마스킹은 B 를 묻을 만큼 커야 한다: 1/3 옥타브 대역마다 마이크에서 B 보다 6 dB 쯤 커야 묻힌다 (2026-11-24 에 귀로 확인).
     잡음 마스킹은 +5 dB 에서 1~3 kHz 가 B 보다 14~16 dB 큰데 4 kHz 는 3 dB 뿐이었다 (스피커가 4 kHz 를 잘 못 낸다).
     자연음 클립(host/make_nature_mask.py)은 대역마다 B + 같은 여유가 되게 모양을 잡은 것이다. 정말 그런지 여기서 잰다.

[solo]   B 도 상쇄도 없이 마스킹만 스피커로 내면서 마이크 넷을 52083 Hz 로 받는다 (보드의 KMP 명령).
         takes/mask_<시각>.wav + .json. 휴대폰 재생은 끄고 조용히 한다. 레벨의 기본은 +5 dB (귀로 정한 값).
[report] 그 기록과 받아 둔 B 녹음(takes/B_*.wav)을 1/3 옥타브 대역(200 Hz ~ 10 kHz)으로 견준다:
         '마스킹 - B' (dB) 를 마이크마다 적고, 대역마다의 여유, 추적 대역(J4, 150~900 Hz)에 얹히는 크기,
         700~5000 Hz 의 크기를 'BandMask +5 dB' 로 잰 값(320)과 견줘 적는다. 클립으로 받은 기록이면 스피커 응답도 나온다:
         --write-eq 로 적어 두면 make_nature_mask.py --eq 가 그 측정으로 클립을 다시 만든다.
         --trace / --base: 마스킹만 받은 기록이 없을 때, A/B 기록 두 쌍(마스킹 있는 것, 없는 것)의 차이로 어림한다.
[lv]     보드가 소변을 판정하면 마스킹을 정해진 시간 동안 내는 모드(LV)를 클립으로 켜고 (LVC), 보드가 보내는 글줄만 본다.

실행 (firmware_anc/trial 에서):
    python run_nature_mask.py solo --mask-clip nature_mask.json          # 클립만 +5 dB 로 -> takes/mask_<시각>.wav
    python run_nature_mask.py solo --mask-hp 1000                        # BandMask 잡음만 +5 dB 로 (기준값 320 을 다시 볼 때)
    python run_nature_mask.py solo --mask-hp 1000 --mask-db 0            # 다른 레벨
    python run_nature_mask.py report takes/mask_<시각>.wav --write-eq takes/nature_mask_eq.json
    python run_nature_mask.py report --trace TAKES_<마스킹 있는 쌍> --base TAKES_<없는 쌍>
    python run_nature_mask.py lv --mask-clip nature_mask.json --seconds 10
"""
import argparse
from datetime import datetime
import glob
import json
from pathlib import Path
import sys
import time
import wave

import numpy as np

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER / "host"))

import nature_clip                               # noqa: E402

FS = 52083                                       # 보드의 샘플레이트 (마이크, DAC)
NPERSEG, HOP = 8192, 4096                        # 스펙트럼의 창 (157 ms) 과 간격
BAND_N = tuple(range(-7, 11))                    # 1/3 옥타브: 200 Hz ... 10 kHz (n = 0 이 1 kHz)
NOMINAL = (200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000)
SKIPPED = 0.5                                    # anc_measure.read_take 가 처음에 버리는 시간 (초)
FADE_OUT = 0.315                                 # 클립이 잦아드는 시간 (초). 그 끝이 '마스킹 시간' 의 끝이다
REFERENCE = 320.0                                # BandMask (1000 Hz 위) +5 dB 의 700~5000 Hz, J2, 기록 단위 (TAKES_20261124_143140)
REFERENCE_MIC = 2
TRACE_FOLD = 6500.0                              # 기록(KT)은 네 프레임 평균이다: 이 위의 성분은 접혀서 낮은 대역에 섞인다
# 보드가 J4 에서 재생 위치를 찾을 때 쓰는 대역 통과 (150~900 Hz, 행 속도 13020.75 Hz). firmware_anc/src/J4Calibration.h 의 sos
J4_SOS = np.array([[2.5904135779e-02, 5.1808271557e-02, 2.5904135779e-02, 1.0, -1.5321362019e+00, 6.5546131134e-01],
                   [1.0, -2.0, 1.0, 1.0, -1.9083744287e+00, 9.1468000412e-01]])
NO_KMP = "이 펌웨어에는 마스킹만 내는 명령(KMP)이 없습니다. 새 firmware_anc 를 올리세요."
NO_LVC = "이 펌웨어에는 자연음 클립으로 마스킹하는 판정 모드(LVC)가 없습니다. 새 firmware_anc 를 올리세요."


def third(n):
    """n 번째 1/3 옥타브 대역: (중심, 아래 끝, 위 끝). 대역은 [아래 끝, 위 끝)."""
    centre = 1000.0 * 10 ** (n / 10)
    return centre, centre * 10 ** (-1 / 20), centre * 10 ** (1 / 20)


def box(freq):
    """네 프레임 평균(기록 KT 의 한 행)이 그 주파수의 크기에 곱하는 값."""
    x = np.pi * np.asarray(freq, dtype=float) / FS
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.abs(np.sin(4 * x) / (4 * np.sin(x)))
    return np.where(x == 0, 1.0, value)


def db20(ratio):
    return float(20 * np.log10(ratio)) if ratio > 0 else float("-inf")


def db10(ratio):
    return float(10 * np.log10(ratio)) if ratio > 0 else float("-inf")


# ====================================================================================================== solo
def start_stream(board, text):
    """원시 스트림을 여는 명령을 보내고 답 한 줄을 읽는다 (답 바로 뒤부터는 프레임이다: 줄바꿈까지만 읽는다)."""
    board.write((text + "\n").encode("ascii"))
    deadline = time.monotonic() + 3.0
    line = bytearray()
    while time.monotonic() < deadline:
        line.extend(board.readline())
        if line.endswith(b"\n"):
            reply = bytes(line).strip().decode("ascii", "replace")
            if reply:
                return reply
            line.clear()
    raise TimeoutError(f"H7이 {text.split()[0]} 명령을 확인하지 않았습니다.")


def open_clip(a):
    """--mask-clip 을 찾아 읽는다. 반환: (클립 또는 None, 보드에 보낼 hp)."""
    if not a.mask_clip:
        return None, float(1000.0 if a.mask_hp is None else a.mask_hp)
    clip = nature_clip.load_clip(nature_clip.find_clip(a.mask_clip, FOLDER))
    return clip, float(clip["mask_hp_hz"])


def masker_lines(clip, hp, db):
    if clip:
        return nature_clip.level_lines(clip, db)
    return [f"마스킹: BandMask 잡음 ({hp:g} Hz 위) · 레벨 {db:+.1f} dB"]


def solo(a):
    import serial
    from anc_link import identify, stop_stream
    from anc_measure import read_take
    from mcu_sound import command

    try:
        clip, hp = open_clip(a)
    except ValueError as exc:
        print(exc)
        return 1
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(a.out) if a.out else FOLDER / "takes" / f"mask_{stamp}.wav"
    side = Path(str(out) + ".json")
    if out.exists() or side.exists():
        print(f"{out.name} (또는 그 .json) 이 이미 있습니다. 새 파일 이름을 --out 으로 주세요.")
        return 1
    if not out.parent.is_dir():
        print(f"{out.parent} 폴더가 없습니다.")
        return 1
    for line in masker_lines(clip, hp, a.mask_db):
        print(line, flush=True)
    if not a.no_prompt:
        input(f"휴대폰 재생을 끄고 조용히 한 뒤 Enter (스피커에서 {a.seconds}초 동안 마스킹 소리가 난다) ")
    keep = a.seconds - SKIPPED + a.tail
    with serial.Serial(a.port, 2000000, timeout=0.1, write_timeout=12) as board:
        info = identify(board)
        rate = info["sample_rate_hz"]
        if rate != FS:
            raise ValueError(f"보드의 샘플레이트가 {rate} Hz 입니다 ({FS} Hz 여야 한다).")
        try:
            if clip:
                nature_clip.select(board, clip, hp, a.mask_db, lambda line: print(line, flush=True))
            else:
                command(board, f"KM {hp:.0f} {a.mask_db:.1f}", "OK KM")
            reply = start_stream(board, f"KMP {a.seconds}")
            if reply in ("ERR K", "ERR CMD"):
                raise ValueError(NO_KMP)
            if reply != "OK KMP":
                raise ValueError(f"보드가 마스킹만 내는 재생을 시작하지 않았습니다 ({reply}).")
            print(f"마스킹 {a.seconds}초 + 조용한 구간 {a.tail:g}초를 받는 중", flush=True)
            samples = read_take(board, "primary", rate, keep)
        finally:
            try:
                stop_stream(board)
            except (OSError, ValueError, RuntimeError, TimeoutError):
                pass                                # 다음에 포트를 열 때도 X 부터 보낸다
    with wave.open(str(out), "wb") as handle:
        handle.setparams((4, 2, rate, 0, "NONE", "PCM"))
        handle.writeframes(samples.tobytes())
    meta = dict(mode="mask_solo", sample_rate_hz=rate, frames=len(samples), play_seconds=a.seconds,
                skipped_seconds=SKIPPED, tail_seconds=a.tail, mask_db=float(a.mask_db), mask_hp_hz=hp,
                mask_clip=clip["name"] if clip else None, mask_clip_crc=clip["crc32"] if clip else None,
                mask_clip_file=str(Path(clip["json_path"]).resolve()) if clip else None,
                clip_seconds=clip["seconds"] if clip else None, stamp=stamp)
    side.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"저장 · {out}  ({rate} Hz, {len(samples)}프레임. 마스킹은 0~{a.seconds - SKIPPED - FADE_OUT:.1f}초, "
          f"{a.seconds - SKIPPED:.1f}초부터는 조용한 구간)")
    print(f"  B 와 견주려면: python run_nature_mask.py report {out}")
    return 0


# ====================================================================================================== report
def read_wav(path):
    """4채널 16비트 52083 Hz 녹음 -> (프레임, 4) int16."""
    with wave.open(str(path), "rb") as handle:
        if handle.getnchannels() != 4 or handle.getsampwidth() != 2 or handle.getframerate() != FS:
            raise ValueError(f"{Path(path).name}: 4채널 16비트 {FS} Hz 녹음이 아닙니다.")
        data = handle.readframes(handle.getnframes())
    return np.frombuffer(data, dtype="<i2").reshape(-1, 4)


def spectrogram(x, rate=FS, nperseg=NPERSEG, hop=HOP):
    """(프레임, 채널) -> 주파수, 창의 가운데 시각, 힘 밀도 (채널, 주파수, 창). Hann 창, 평균을 빼지 않는다."""
    from scipy import signal
    f, t, s = signal.spectrogram(np.asarray(x, dtype=np.float64).T, fs=rate, window="hann", nperseg=nperseg,
                                 noverlap=nperseg - hop, detrend=False, scaling="density", mode="psd")
    return f, t, s


def band_sum(f, psd, lo, hi, weight=None):
    """[lo, hi) 안의 힘 (값^2). psd: (..., 주파수). weight: 주파수마다 곱할 값."""
    inside = (f >= lo) & (f < hi)
    part = psd[..., inside] if weight is None else psd[..., inside] * weight[inside]
    return part.sum(axis=-1) * (f[1] - f[0])


def third_bands(f, psd):
    """1/3 옥타브 대역의 힘 (..., 대역)."""
    return np.stack([band_sum(f, psd, *third(n)[1:]) for n in BAND_N], axis=-1)


def tracker_rows(j4):
    """J4 한 채널 -> 보드의 추적기가 보는 신호 (네 프레임 평균 -> 150~900 Hz 대역 통과). 행 속도 13020.75 Hz."""
    from scipy import signal
    rows = np.asarray(j4[:len(j4) // 4 * 4], dtype=np.float64).reshape(-1, 4).mean(axis=1)
    return signal.sosfilt(J4_SOS, rows)


def mean_square(rows, start, end):
    """행 신호의 [start, end) 초 구간의 평균 힘."""
    a, b = max(0, int(np.ceil(start * FS / 4))), min(len(rows), int(end * FS / 4))
    return float(np.mean(rows[a:b] ** 2)) if b > a else float("nan")


def longest_run(mask):
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    runs = list(zip(bounds[::2], bounds[1::2]))
    return max(runs, key=lambda r: r[1] - r[0]) if runs else None


def analyse_b(path):
    """B 녹음 하나: B 가 나는 구간을 찾아 (네 마이크의 300~5000 Hz 힘이 큰 쪽 절반의 중앙값의 0.35배를 넘는 가장 긴 구간,
    양 끝 0.3초는 버린다) 그 구간의 힘 밀도 평균과 추적 대역의 힘을 돌려준다."""
    x = read_wav(path)
    f, t, s = spectrogram(x)
    total = band_sum(f, np.moveaxis(s, 1, -1), 300.0, 5000.0).sum(axis=0)          # 창마다, 네 마이크의 합
    level = np.median(total[total >= np.median(total)])
    run = longest_run(total > 0.35 ** 2 * level)
    half = NPERSEG / 2 / FS
    if run is None:
        raise ValueError(f"{Path(path).name}: B 가 나는 구간을 찾지 못했습니다.")
    t0, t1 = float(t[run[0]] - half), float(t[run[1] - 1] + half)
    inside = (t - half >= t0 + 0.3) & (t + half <= t1 - 0.3)
    if inside.sum() < 8:
        raise ValueError(f"{Path(path).name}: B 가 나는 구간이 너무 짧습니다 ({t1 - t0:.1f}초).")
    psd = s[:, :, inside].mean(axis=2)                                              # (4, 주파수)
    track = mean_square(tracker_rows(x[:, 3]), t0 + 0.3, t1 - 0.3)
    return dict(file=Path(path).name, start_s=round(t0, 3), end_s=round(t1, 3), f=f, psd=psd, track=track)


def find_b(pattern):
    """견줄 B 녹음들. pattern 이 없으면 B_template.npz 에 적힌 녹음(평균 파형에 쓴 것), 그것도 없으면 takes/B_*.wav."""
    if pattern:
        found = sorted(glob.glob(pattern)) or sorted(glob.glob(str(FOLDER / pattern)))
        return [Path(p) for p in found if not p.endswith(".json")]
    template = FOLDER / "B_template.npz"
    if template.is_file():
        try:
            with np.load(template, allow_pickle=False) as z:
                used = [FOLDER / "takes" / str(name) for name in z["used"]] if "used" in z.files else []
        except (OSError, ValueError):
            used = []
        used = [p for p in used if p.is_file()]
        if used:
            return used
    return sorted((FOLDER / "takes").glob("B_*.wav"))


def clip_of(meta, wav):
    """기록의 곁 파일이 말하는 클립의 json 을 찾아 읽는다 (받은 뒤에 클립을 다시 만들었으면 CRC 가 다르다: 쓰지 않는다).
    반환: (클립 json 의 dict 또는 None, 알릴 글 또는 None)."""
    if not meta.get("mask_clip"):
        return None, None
    name = str(meta["mask_clip"]) + ".json"
    places = [Path(meta["mask_clip_file"])] if meta.get("mask_clip_file") else []
    places += [Path(wav).parent / name, FOLDER / name]
    for place in places:
        try:
            info = json.loads(place.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if isinstance(info, dict) and info.get("crc32") == meta.get("mask_clip_crc"):
            return info, None
    return None, (f"경고: 이 기록을 받을 때의 클립({meta['mask_clip']}, crc {meta.get('mask_clip_crc')})의 json 을 찾지 못했다. "
                  "아래쪽 끝은 곁 파일의 mask_hp_hz 로 보고, 스피커 응답(EQ)은 셈하지 않는다.")


def table_lines(title, centre, required, b_rms, masker_rms, usable, floor_rms, mic):
    """대역 x 마이크의 표. b_rms / masker_rms / usable: (4, 대역). floor_rms: (대역) = mic 의 바닥."""
    lines = [title,
             "  대역 Hz  |" + "|".join(f"  J{m + 1}: B   마스킹   차이  " for m in range(4)) + f"| J{mic} 바닥"]
    for k, hz in enumerate(centre):
        cells = []
        for m in range(4):
            if usable[m][k] and masker_rms[m][k] > 0 and b_rms[m][k] > 0:
                gap = f"{db20(masker_rms[m][k] / b_rms[m][k]):+6.1f}"
            else:
                gap = "  바닥"
            cells.append(f" {b_rms[m][k]:7.1f} {masker_rms[m][k]:7.1f} {gap}  ")
        lines.append(f"  {'*' if required[k] else ' '}{hz:6d}  |" + "|".join(cells) + f"| {floor_rms[k]:6.1f}")
    return lines


def report(a):
    if a.trace:
        return report_trace(a)
    wav = Path(a.wav)
    try:
        meta = json.loads(Path(str(wav) + ".json").read_text(encoding="utf-8-sig"))
        x = read_wav(wav)
    except (OSError, ValueError) as exc:
        print(f"{wav.name} 또는 그 .json 을 읽지 못했습니다. {exc}")
        return 1
    if (not isinstance(meta, dict) or meta.get("mode") != "mask_solo" or meta.get("frames") != len(x)
            or any(type(meta.get(key)) not in (int, float) for key in ("mask_db", "play_seconds", "mask_hp_hz"))):
        print(f"{wav.name}: run_nature_mask.py solo 가 쓴 기록이 아닙니다 (곁 파일의 mode / frames / mask_db 가 맞지 않는다).")
        return 1
    mask_db, play, skipped = float(meta["mask_db"]), float(meta["play_seconds"]), float(meta.get("skipped_seconds", SKIPPED))
    info, warning = clip_of(meta, wav)
    lower = float(info["band_hz"][0]) if info else float(meta["mask_hp_hz"])
    upper = float(info["band_hz"][1]) if info else 5000.0
    shift = a.at_db - mask_db
    moved = abs(shift) > 1e-9
    mic = a.mic - 1
    centre = list(NOMINAL)
    required = [lower <= hz <= a.top for hz in centre]
    if not any(required):
        print(f"여유를 볼 대역이 없습니다 (아래쪽 끝 {lower:g} Hz, --top {a.top:g} Hz).")
        return 1

    # ---- 마스킹: 다 올라와 있는 구간과 그 뒤의 조용한 구간
    f, t, s = spectrogram(x)
    half = NPERSEG / 2 / FS
    span = play - skipped - 0.4
    period = float(meta["clip_seconds"]) if meta.get("clip_seconds") else None
    if period and span >= period:
        span = int(span / period) * period          # 클립의 온 바퀴만 (한 바퀴 안에서 크기가 천천히 달라진다)
    quiet_from, end = play - skipped + 0.6, len(x) / FS
    on = (t - half >= 0) & (t + half <= span)
    off = (t - half >= quiet_from) & (t + half <= end)
    if on.sum() < 4:
        print(f"마스킹 구간이 너무 짧습니다 ({span:.1f}초). solo 의 --seconds 를 늘려 다시 받으세요.")
        return 1
    notes = [warning] if warning else []
    have_floor = end - quiet_from >= 1.0 and off.sum() >= 2
    if not have_floor:
        notes.append("경고: 마스킹 뒤의 조용한 구간이 1초가 안 된다. 바닥을 빼지 못하고 그대로 적는다 (solo 의 --tail 을 늘린다).")
    p_on = s[:, :, on].mean(axis=2)
    p_off = s[:, :, off].mean(axis=2) if have_floor else np.zeros_like(p_on)
    band_on, band_off = third_bands(f, p_on), third_bands(f, p_off)                 # (4, 대역)
    masker = np.maximum(band_on - band_off, 0.0)                                    # 받은 레벨에서의 힘
    usable = band_on >= 2.0 * band_off
    if have_floor:
        reach = db10(band_sum(f, p_on[mic], lower, a.top) / max(band_sum(f, p_off[mic], lower, a.top), 1e-30))
        if reach < 10.0:
            print(f"스피커 소리가 마이크에 닿지 않았다: J{a.mic} 의 {lower:g}~{a.top:g} Hz 가 조용한 구간보다 {reach:+.1f} dB 뿐이다 "
                  "(10 dB 는 넘어야 한다).")
            print("앰프가 켜져 있는지, 스피커가 연결됐는지, 받는 동안 조용했는지 확인하고 solo 부터 다시 하세요.")
            return 1

    # ---- B: 녹음마다 재고 녹음 사이의 중앙값
    files = find_b(a.b)
    takes, skipped_files = [], []
    for path in files:
        try:
            takes.append(analyse_b(path))
        except (OSError, ValueError) as exc:
            skipped_files.append(f"{exc}")
    if not takes:
        print("견줄 B 녹음이 없습니다 (takes/B_*.wav). python record_takes.py 로 받거나 --b 로 알려 주세요.")
        for text in skipped_files:
            print("  " + text)
        return 1
    b_band = np.median(np.array([third_bands(take["f"], take["psd"]) for take in takes]), axis=0)        # (4, 대역) 힘
    weight = box(f) ** 2
    b_trace = float(np.median([np.sqrt(band_sum(take["f"], take["psd"][mic], 700.0, 5000.0, weight)) for take in takes]))
    b_wide = float(np.median([band_sum(take["f"], take["psd"][mic], lower, 10000.0) for take in takes]))
    b_track = float(np.sqrt(np.median([take["track"] for take in takes])))

    def margins(extra):
        """대역마다 마스킹 - B (dB), 레벨을 extra dB 옮겨서. 잴 수 없는 칸은 nan."""
        with np.errstate(divide="ignore", invalid="ignore"):
            value = 10 * np.log10(masker / b_band) + extra
        return np.where(usable & (masker > 0) & (b_band > 0), value, np.nan)

    captured, at = margins(0.0), margins(shift)
    picked = [k for k in range(len(centre)) if required[k] and np.isfinite(captured[mic][k])]
    unmeasured = [centre[k] for k in range(len(centre)) if required[k] and not np.isfinite(captured[mic][k])]

    # ---- 화면
    source = (f"자연음 클립 {meta['mask_clip']} ({lower:g}~{upper:g} Hz)" if meta.get("mask_clip")
              else f"BandMask 잡음 ({lower:g} Hz 위)")
    print(f"기록 {wav.name} · {source} · 받은 레벨 {mask_db:+.1f} dB · 마스킹 구간 {span:.1f}초 · B 녹음 {len(takes)}개")
    if moved:
        print(f"({mask_db:+.1f} dB 로 받은 기록을 {a.at_db:+.1f} dB 로 옮겨 적었다)")
    for text in notes:
        print(text)
    if skipped_files:
        print(f"  쓰지 못한 B 녹음 {len(skipped_files)}개: " + " / ".join(skipped_files[:3]))
    print(f"  값은 마이크의 ADC 값 RMS (52083 Hz). * = 여유를 보는 대역 ({lower:g}~{a.top:g} Hz). "
          "'바닥' = 마스킹이 조용할 때의 2배가 안 돼 잴 수 없다.")
    floor_rms = np.sqrt(band_off[mic])

    def show(level, extra, table):
        scale = 10 ** (extra / 20)
        for line in table_lines(f"마스킹 - B (dB), {level:+.1f} dB 에서 · 1/3 옥타브", centre, required, np.sqrt(b_band),
                                np.sqrt(masker) * scale, usable, floor_rms, a.mic):
            print(line)
        if picked:
            worst = min(picked, key=lambda k: table[mic][k])
            below = sum(1 for k in picked if table[mic][k] < a.margin)
            print(f"J{a.mic}: 가장 작은 여유 {table[mic][worst]:+.1f} dB ({centre[worst]} Hz) · "
                  f"{a.margin:g} dB 에 못 미치는 대역 {below}개"
                  + (f" · 바닥에 묻혀 재지 못한 대역 {len(unmeasured)}개 ({', '.join(map(str, unmeasured))} Hz)" if unmeasured else ""))
            return dict(db=float(table[mic][worst]), hz=centre[worst], below=below)
        print(f"J{a.mic}: 여유를 볼 대역이 모두 바닥에 묻혔다.")
        return None

    smallest_at = show(a.at_db, shift, at)
    smallest_captured = show(mask_db, 0.0, captured) if moved else smallest_at

    out = dict(schema="nature-mask-report-v1", source=wav.name, mask_db=mask_db, at_db=float(a.at_db), moved_db=float(shift),
               mask_clip=meta.get("mask_clip"), mask_clip_crc=meta.get("mask_clip_crc"), lower_hz=lower, top_hz=float(a.top),
               mic=f"J{a.mic}", margin_db=float(a.margin), centre_hz=centre, required=required, span_s=float(span),
               floor_used=bool(have_floor), b_files=[take["file"] for take in takes],
               b_rms={f"J{m + 1}": [float(v) for v in np.sqrt(b_band[m])] for m in range(4)},
               floor_rms={f"J{m + 1}": [float(v) for v in np.sqrt(band_off[m])] for m in range(4)},
               masker_rms_captured={f"J{m + 1}": [float(v) for v in np.sqrt(masker[m])] for m in range(4)},
               usable={f"J{m + 1}": [bool(v) for v in usable[m]] for m in range(4)},
               margin_db_at={f"J{m + 1}": [None if not np.isfinite(v) else float(v) for v in at[m]] for m in range(4)},
               margin_db_captured={f"J{m + 1}": [None if not np.isfinite(v) else float(v) for v in captured[m]]
                                   for m in range(4)},
               smallest_at=smallest_at, smallest_captured=smallest_captured, unmeasured_hz=unmeasured)

    # ---- 참고: 모든 대역이 --margin 을 채우는 레벨
    max_db = float(info["max_db_no_limit"]) if info and type(info.get("max_db_no_limit")) in (int, float) else None
    if picked:
        need_band = max(picked, key=lambda k: a.margin - captured[mic][k])
        need_db = mask_db + a.margin - float(captured[mic][need_band])
        print(f"참고: 모든 대역이 B 보다 {a.margin:g} dB 이상이 되는 레벨은 {need_db:+.1f} dB ({centre[need_band]} Hz 가 정한다).")
        if need_db > a.at_db:
            print(f"  {a.at_db:+.1f} dB 에서는 그 대역이 {need_db - a.at_db:.1f} dB 모자란다.")
            if meta.get("mask_clip"):
                print("  레벨을 올리기보다 이 측정으로 클립을 다시 만든다 (--write-eq, make_nature_mask.py --eq).")
        if need_db > 12:
            print("  경고: 그 레벨은 보드가 받는 범위(-18~12 dB) 밖이다.")
        elif max_db is not None and need_db > max_db:
            print(f"  경고: 그 레벨에서는 클립의 봉우리가 한계 8000 에 닿는다 (잘리지 않는 최대 {max_db:+.1f} dB).")
        out.update(need_db=float(need_db), need_band_hz=centre[need_band])
    else:
        out.update(need_db=None, need_band_hz=None)

    # ---- 전체 크기: 아래쪽 끝 ~ 10 kHz, 그리고 700~5000 Hz 를 기록 단위로 (BandMask +5 dB 의 320 과 견준다)
    wide = max(float(band_sum(f, p_on[mic], lower, 10000.0) - band_sum(f, p_off[mic], lower, 10000.0)), 0.0)
    trace = float(np.sqrt(max(float(band_sum(f, p_on[mic], 700.0, 5000.0, weight)
                                    - band_sum(f, p_off[mic], 700.0, 5000.0, weight)), 0.0)))
    rows = tracker_rows(x[:, 3])
    track = float(np.sqrt(max(mean_square(rows, 0.0, span) - (mean_square(rows, quiet_from, end) if have_floor else 0.0), 0.0)))
    out.update(overall={}, trace_700_5000={}, tracker={})
    for label, level, extra in ([("at", a.at_db, shift)] + ([("captured", mask_db, 0.0)] if moved else [])):
        scale = 10 ** (extra / 20)
        wide_db = db10(wide / b_wide) + extra if wide > 0 and b_wide > 0 else float("nan")
        value = trace * scale
        print(f"{level:+.1f} dB 에서, J{a.mic}:")
        print(f"  {lower:g}~10000 Hz: 마스킹이 B 보다 {wide_db:+.1f} dB")
        tail = "" if a.mic == REFERENCE_MIC else f" · {REFERENCE:g} 은 J{REFERENCE_MIC} 에서 잰 값이다"
        print(f"  700~5000 Hz (기록 단위): 마스킹 {value:.0f} · B 대비 {db20(value / b_trace):+.1f} dB · "
              f"'BandMask +5 dB'({REFERENCE:g}) 대비 {db20(value / REFERENCE):+.1f} dB{tail} (같은 소리도 재생마다 2~3 dB 다르게 읽힌다)")
        load = track * scale
        factor = 1 / np.sqrt(1 + (load / b_track) ** 2) if b_track > 0 else float("nan")
        print(f"  추적 대역 (J4, 150~900 Hz, 기록 단위): 마스킹 {load:.1f} · B {b_track:.1f} · 마스킹 - B {db20(load / b_track):+.1f} dB · "
              f"스피커 몫을 하나도 빼지 못할 때 상관이 이 배가 된다: {factor:.2f}")
        out["overall"][label] = dict(level_db=float(level), masker_minus_b_db=float(wide_db), band_hz=[lower, 10000.0])
        out["trace_700_5000"][label] = dict(level_db=float(level), masker=float(value), b=b_trace,
                                            re_b_db=db20(value / b_trace), re_reference_db=db20(value / REFERENCE))
        out["tracker"][label] = dict(level_db=float(level), masker=float(load), b=b_track,
                                     masker_minus_b_db=db20(load / b_track), correlation_factor=float(factor))
    out["trace_700_5000"]["reference"] = REFERENCE
    out["trace_700_5000"]["reference_note"] = "BandMask hp 1000, +5 dB, J2, TAKES_20261124_143140"

    # ---- 스피커 응답 (클립으로 받은 기록만): 마이크의 대역 크기 / 클립이 DAC 에 낸 대역 크기
    code = 0
    design = info.get("design") if info else None
    if design and isinstance(design.get("dac_band_rms_at_0db"), list) and len(design["dac_band_rms_at_0db"]) == len(design.get("centre_hz", [])):
        index = [centre.index(hz) if hz in centre else None for hz in design["centre_hz"]]
        dac = [v * 10 ** (mask_db / 20) for v in design["dac_band_rms_at_0db"]]
        old = design.get("speaker_gain") if isinstance(design.get("speaker_gain"), list) else [None] * len(index)
        design_mic = str(design.get("mic", "J2"))
        gain, bad = {}, {}
        for m in range(4):
            name = f"J{m + 1}"
            gain[name], bad[name] = [], []
            for i, k in enumerate(index):
                fine = k is not None and bool(usable[m][k]) and masker[m][k] > 0 and dac[i] > 0
                if fine:
                    gain[name].append(float(np.sqrt(masker[m][k]) / dac[i]))
                else:
                    # 잴 수 없는 대역: 클립을 만든 마이크는 만들 때의 값을 그대로 둔다. 다른 마이크는 그런 값이 없으므로 비워 둔다
                    # (null: make_nature_mask.py 가 제 표의 값을 쓴다)
                    gain[name].append(float(old[i]) if name == design_mic and old[i] is not None else None)
                    bad[name].append(i)
        eq = dict(schema="nature-mask-eq-v1", stamp=datetime.now().strftime("%Y%m%d_%H%M%S"), source=wav.name,
                  clip=meta["mask_clip"], clip_crc=meta["mask_clip_crc"], mask_db=mask_db,
                  centre_hz=list(design["centre_hz"]), speaker_gain=gain,
                  b_rms={f"J{m + 1}": [float(np.sqrt(b_band[m][k])) if k is not None else None for k in index] for m in range(4)},
                  unusable=bad)
        out["eq"] = eq
        print(f"스피커 응답 (마이크 값 / DAC 값, 이 측정) · 클립을 만들 때 쓴 값({design_mic})과의 차이:")
        print("  대역 Hz      J1       J2       J3       J4     만들 때    차이 dB")
        for i, hz in enumerate(design["centre_hz"]):
            now = gain.get(design_mic, [None] * len(index))[i]
            gap = (f"{db20(now / old[i]):+6.1f}" if now and old[i] and i not in bad.get(design_mic, []) else "     -")
            cells = " ".join(f"{gain[f'J{m + 1}'][i]:8.4f}" if gain[f"J{m + 1}"][i] is not None else "       -" for m in range(4))
            print(f"  {hz:6d}  {cells}  {old[i] if old[i] is not None else float('nan'):8.4f}  {gap}"
                  + ("  (바닥)" if i in bad.get(design_mic, []) else ""))
        if a.write_eq:
            target = Path(a.write_eq)
            target.write_text(json.dumps(eq, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            print(f"EQ 저장 · {target}  (python host/make_nature_mask.py --eq {target} 로 클립을 다시 만든다)")
    else:
        out["eq"] = None
        if a.write_eq:
            print("EQ 를 쓰지 못했다: 스피커 응답은 클립으로 받은 기록에서만 셈한다 (잡음은 대역마다 DAC 에 낸 크기를 모른다). "
                  "solo --mask-clip 으로 받은 기록을 주세요.")
            code = 1
        elif not meta.get("mask_clip"):
            print("스피커 응답(EQ)은 셈하지 않았다: 클립으로 받은 기록에서만 나온다 (잡음은 대역마다 DAC 에 낸 크기를 모른다).")
    target = Path(str(wav) + ".report.json")
    target.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"적어 둠 · {target}")
    return code


# ---------------------------------------------------------------- 기록 쌍으로 어림하기 (--trace / --base)
def off_spectrum(folder):
    """A/B 기록 한 쌍에서 '상쇄를 끈 구간' (A 는 2, 4번, B 는 1, 3번 구간. 양 끝 0.15초는 버린다) 의 힘 밀도.
    반환: 주파수, (2, 주파수) = J4(reference), 대상 마이크(error), A 의 곁 파일, 쓴 시간(초)."""
    import compare_hybrid as C
    from compare_known_capture import true_runs
    folder = Path(folder)
    caps = {"A": C.load(folder / "a.trace", 1), "B": C.load(folder / "b.trace", 2)}
    total, count, f = None, 0, None
    for i, start in enumerate(C.BIN_STARTS):
        cap = caps["B" if i % 2 == 0 else "A"]
        rows = C.pick(cap, [(start + C.GUARD, start + 2.0 - C.GUARD)])
        if np.any(cap["command"][rows] != 0):
            continue
        for first, end in true_runs(rows):
            if end - first < 2048:
                continue
            data = np.stack([cap["rows"]["reference"][first:end], cap["rows"]["error"][first:end]], axis=1)
            f, _, s = spectrogram(data, rate=C.RATE, nperseg=2048, hop=1024)
            total = s.sum(axis=2) if total is None else total + s.sum(axis=2)
            count += s.shape[2]
    if not count:
        raise ValueError(f"{folder.name}: 상쇄를 끈 구간의 기록이 없습니다.")
    return f, total / count, caps["A"]["meta"], count * 1024 / C.RATE


def report_trace(a):
    try:
        f, both, meta, seconds = off_spectrum(a.trace)
        _, base, base_meta, _ = off_spectrum(a.base)
    except (OSError, KeyError, ValueError) as exc:
        print(f"기록 쌍을 읽지 못했습니다. {exc}")
        return 1
    mask_db, base_db = meta.get("hybrid_mask_db"), base_meta.get("hybrid_mask_db")
    if mask_db is None or mask_db <= -99:
        print(f"{Path(a.trace).name}: 마스킹을 켜고 받은 기록이 아닙니다 (--trace 에는 마스킹이 있는 쌍을 준다).")
        return 1
    if base_db is not None and base_db > -99:
        print(f"{Path(a.base).name}: 마스킹 없이 받은 기록이 아닙니다 (--base 에는 --no-mask 로 받은 쌍을 준다).")
        return 1
    if meta.get("error") != base_meta.get("error"):
        print("두 쌍의 대상 마이크가 다릅니다.")
        return 1
    lower = float(meta.get("hybrid_mask_hp_hz") or 1000.0)
    upper = 5000.0                                   # BandMask 잡음의 위쪽 끝
    name = meta.get("hybrid_mask_clip")
    if name:
        upper = 10000.0
        try:
            info = json.loads((FOLDER / f"{name}.json").read_text(encoding="utf-8-sig"))
            if info.get("crc32") == meta.get("hybrid_mask_clip_crc"):
                lower, upper = float(info["band_hz"][0]), float(info["band_hz"][1])
        except (OSError, ValueError, KeyError, TypeError):
            pass
    folded = upper > TRACE_FOLD
    shift = a.at_db - float(mask_db)
    top = 2500 if folded else 5000
    shown = [k for k, hz in enumerate(NOMINAL) if 500 <= hz <= top]
    target = f"J{meta['error']}"
    source = f"자연음 클립 {name} ({lower:g}~{upper:g} Hz)" if name else f"BandMask 잡음 ({lower:g} Hz 위)"
    print(f"기록 쌍 {Path(a.trace).name} (마스킹 {float(mask_db):+.1f} dB) - {Path(a.base).name} (마스킹 없음) · {source} · "
          f"상쇄를 끈 구간 {seconds:.1f}초")
    print("경고: 두 재생의 차이(±1.5 dB)가 그대로 들어간다. 마스킹만 따로 받은 기록(solo)이 정확하다.")
    if folded:
        print(f"  이 마스킹은 {upper:g} Hz 까지 낸다: 기록(네 프레임 평균)에는 {TRACE_FOLD:g} Hz 위가 접혀 들어오므로 2500 Hz 위의 대역은 적지 않는다.")
    if abs(shift) > 1e-9:
        print(f"({float(mask_db):+.1f} dB 로 받은 기록을 {a.at_db:+.1f} dB 로 옮겨 적었다)")
    print(f"마스킹 - B (dB), {a.at_db:+.1f} dB 에서 · 1/3 옥타브 · 값은 52083 Hz 의 ADC 값으로 고친 RMS (* = 여유를 보는 대역, ? = B+마스킹이 B 보다 3 dB 도 크지 않아 잴 수 없다)")
    scale = 10 ** (shift / 20)
    for row, mic in ((1, target), (0, "J4")):
        print(f"  {mic}:  대역 Hz      B    B+마스킹   커진 dB    마스킹   마스킹 - B")
        measured = []                                # (마스킹 - B, 대역) : 잴 수 있었던 여유 대역
        for k in shown:
            centre, lo, hi = third(BAND_N[k])
            fix = float(box(centre))
            b = float(np.sqrt(band_sum(f, base[row], lo, hi))) / fix
            total = float(np.sqrt(band_sum(f, both[row], lo, hi))) / fix
            grew = db20(total / b)
            fine = grew >= 3.0
            only = float(np.sqrt(max(total ** 2 - b ** 2, 0.0))) * scale
            mark = "*" if lower <= NOMINAL[k] <= a.top else " "
            print(f"       {mark}{NOMINAL[k]:6d}  {b:7.1f}  {total:7.1f}   {grew:+6.1f}  "
                  + (f"{only:7.1f}     {db20(only / b):+6.1f}" if fine else "      ?          ?"))
            if fine and lower <= NOMINAL[k] <= a.top:
                measured.append((db20(only / b), NOMINAL[k]))
        if measured and mic == target:
            worst = min(measured)
            print(f"  {mic}: 보이는 대역 안에서 가장 작은 여유 {worst[0]:+.1f} dB ({worst[1]} Hz) · "
                  f"{a.margin:g} dB 에 못 미치는 대역 {sum(1 for v, _ in measured if v < a.margin)}개")
    if not folded:
        value = float(np.sqrt(max(float(band_sum(f, both[1], 700.0, 5000.0) - band_sum(f, base[1], 700.0, 5000.0)), 0.0))) * scale
        b_trace = float(np.sqrt(band_sum(f, base[1], 700.0, 5000.0)))
        tail = "" if target == f"J{REFERENCE_MIC}" else f" · {REFERENCE:g} 은 J{REFERENCE_MIC} 에서 잰 값이다"
        print(f"  {target}, {a.at_db:+.1f} dB 에서 700~5000 Hz (기록 단위): 마스킹 {value:.0f} · B 대비 {db20(value / b_trace):+.1f} dB · "
              f"'BandMask +5 dB'({REFERENCE:g}) 대비 {db20(value / REFERENCE):+.1f} dB{tail} (같은 소리도 재생마다 2~3 dB 다르게 읽힌다)")
    return 0


# ====================================================================================================== lv
def split_stream(buf):
    """LV 의 통로: 12바이트 프레임(A5 5A ...) 묶음 사이에만 글줄이 낀다. buf 의 앞에서 온전한 것만 떼어 낸다.
    경계의 첫 바이트가 A5 면 프레임, 아니면 줄바꿈까지 글줄이다. 반환: (글줄들, 프레임 수, 버린 바이트 수)."""
    lines, frames, lost = [], 0, 0

    def resync():
        """경계를 놓쳤다: 12바이트 떨어진 프레임 머리 둘이 보이는 자리까지 버린다. 못 찾으면 더 올 때까지 둔다 (거짓)."""
        nonlocal lost
        for at in range(1, len(buf) - 13):
            if buf[at] == 0xA5 and buf[at + 1] == 0x5A and buf[at + 12] == 0xA5 and buf[at + 13] == 0x5A:
                del buf[:at]
                lost += at
                return True
        if len(buf) > 4096:                         # 프레임이 아예 없다: 끝의 조금만 남기고 버린다
            lost += len(buf) - 24
            del buf[:len(buf) - 24]
        return False

    while len(buf) >= 2:
        if buf[0] == 0xA5:
            count = len(buf) // 12
            if not count:
                break
            block = np.frombuffer(bytes(buf[:12 * count]), dtype=np.uint8).reshape(-1, 12)
            good = (block[:, 0] == 0xA5) & (block[:, 1] == 0x5A)
            run = count if good.all() else int(np.argmin(good))
            if run:
                del buf[:12 * run]
                frames += run
            elif not resync():                      # A5 로 시작했지만 프레임이 아니다
                break
            continue
        end = buf.find(b"\n")
        if end < 0:
            if len(buf) > 2048 and resync():        # 줄바꿈 없는 긴 덩어리
                continue
            break
        text = bytes(buf[:end]).decode("ascii", "replace").strip()
        if not text or (text.isascii() and text.isprintable()):
            del buf[:end + 1]
            if text:
                lines.append(text)
        elif not resync():                          # 글자가 아닌 것이 섞였다
            break
    return lines, frames, lost


def short_line(line):
    """SD1 / DET / ACT 줄에서 볼 것만: action, mask_count, mask_left_s, mask_clip, urine."""
    from mcu_sound import fields
    values = fields(line)
    keep = [f"{key}={values[key]}" for key in ("urine", "action", "mask_count", "mask_left_s", "mask_clip") if key in values]
    return line.split()[0] + " " + " ".join(keep)


def lv(a):
    import serial
    from anc_link import identify, stop_stream
    from mcu_sound import fields

    try:
        clip, hp = open_clip(a)
    except ValueError as exc:
        print(exc)
        return 1
    for line in masker_lines(clip, hp, a.mask_db):
        print(line, flush=True)
    frames = lost = bursts = 0
    fell_back = False
    with serial.Serial(a.port, 2000000, timeout=0.1, write_timeout=12) as board:
        identify(board)
        try:
            if clip:
                nature_clip.select(board, clip, hp, a.mask_db, lambda line: print(line, flush=True))
                text, ack = f"LVC {hp:.0f} {a.mask_db:.1f} {a.seconds:g} {clip['crc32']}", "OK LVC"
            else:
                text, ack = f"LV {hp:.0f} {a.mask_db:.1f} {a.seconds:g}", "OK LV"
            board.write((text + "\n").encode("ascii"))
            started = False
            began = time.monotonic()
            until = began + 60.0 * a.minutes if a.minutes else None
            buf, last_det = bytearray(), None
            print(f"보드가 소변을 판정하면 마스킹을 {a.seconds:g}초 동안 낸다. 끝내려면 Ctrl-C.", flush=True)
            try:
                while until is None or time.monotonic() < until:
                    buf.extend(board.read(8192))
                    lines, count, dropped = split_stream(buf)
                    frames += count
                    lost += dropped
                    for line in lines:
                        if not started:
                            if line == ack:
                                started = True
                                continue
                            if line in ("ERR CMD", "ERR K") and clip:
                                raise ValueError(NO_LVC)
                            if line.startswith("ERR"):
                                raise ValueError(f"보드가 {text.split()[0]} 를 받지 않았습니다 ({line}). 값이 범위 밖이거나, "
                                                 "보드가 앞의 모드에서 나오지 않았거나, 저장된 클립이 달라졌다.")
                            continue
                        if line.startswith(("SD1 ", "DET ", "ACT ")):
                            values = fields(line)
                            if "mask_count" in values:
                                bursts = max(bursts, int(values["mask_count"]))
                            if clip and line.startswith("SD1 ") and values.get("mask_clip") == "0" and not fell_back:
                                fell_back = True
                                print("경고: 보드가 클립 대신 잡음으로 돌아갔다 (mask_clip=0: 저장된 클립이 달라졌다). 언제였는지 적어 둔다.")
                            brief = short_line(line)
                            if line.startswith("DET ") and not a.all:
                                if brief == last_det:       # 같은 판정이 이어지면 다시 적지 않는다 (--all 이면 다 적는다)
                                    continue
                                last_det = brief
                            print(f"{time.monotonic() - began:6.1f}초  {brief}", flush=True)
                        else:
                            print(f"{time.monotonic() - began:6.1f}초  {line}", flush=True)
                    if not started and time.monotonic() - began > 3.0:
                        raise TimeoutError(f"H7이 {text.split()[0]} 명령을 확인하지 않았습니다.")
            except KeyboardInterrupt:
                print("끝낸다.", flush=True)
        finally:
            try:
                stop_stream(board)
            except (OSError, ValueError, RuntimeError, TimeoutError):
                pass
    print(f"받은 프레임 {frames}개 · 마스킹을 낸 횟수 {bursts}" + (f" · 버린 바이트 {lost}" if lost else "")
          + (" · 클립이 잡음으로 바뀜" if fell_back else ""))
    return 0


# ====================================================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser(description="자연음 마스킹을 재는 도구: 마스킹만 틀어 받기 (solo), B 와 견주기 (report), 판정 -> 마스킹 (lv)")
    sub = ap.add_subparsers(dest="command", required=True, metavar="{solo,report,lv}")

    def masker_options(p, seconds_help):
        p.add_argument("--port", default="COM6")
        p.add_argument("--mask-clip", metavar="json", help="자연음 클립 (host/make_nature_mask.py 가 만든 nature_mask.json)")
        p.add_argument("--mask-hp", type=float, help="클립 없이 BandMask 잡음을 낼 때의 아래쪽 끝 (Hz, 300~3000. 기본 1000)")
        p.add_argument("--mask-db", type=float, default=nature_clip.DEFAULT_DB,
                       help=f"마스킹 레벨 (dB, -18~12. 0 dB = DAC RMS 1000). 기본 {nature_clip.DEFAULT_DB:g}")
        p.add_argument("--seconds", help=seconds_help)

    p = sub.add_parser("solo", help="마스킹만 스피커로 내면서 마이크 넷을 받는다", description="B 도 상쇄도 없이 마스킹만 내면서 마이크 넷을 52083 Hz 로 받는다")
    masker_options(p, "마스킹을 내는 시간 (초, 정수 3~40. 기본 21 = 클립 한 바퀴 20초 + 처음에 버리는 0.5초 + 여유)")
    p.add_argument("--tail", type=float, default=3.0, help="마스킹이 끝난 뒤 더 받는 조용한 구간 (초, 1~10. 기본 3: 바닥을 잰다)")
    p.add_argument("--out", help="쓸 wav (기본 takes/mask_<시각>.wav)")
    p.add_argument("--no-prompt", action="store_true", help="Enter 를 기다리지 않는다")

    p = sub.add_parser("report", help="받은 기록을 B 와 대역별로 견준다", description="마스킹만 받은 기록을 B 녹음과 1/3 옥타브 대역으로 견준다")
    p.add_argument("wav", nargs="?", help="solo 가 쓴 wav")
    p.add_argument("--b", metavar="glob", help="견줄 B 녹음 (기본: B_template.npz 에 적힌 takes/B_*.wav)")
    p.add_argument("--mic", type=int, default=2, help="여유를 보는 마이크 (1~4. 기본 2)")
    p.add_argument("--at-db", type=float, default=nature_clip.DEFAULT_DB,
                   help=f"표를 적을 마스킹 레벨 (dB. 기본 {nature_clip.DEFAULT_DB:g}: 쓰기로 한 레벨)")
    p.add_argument("--margin", type=float, default=6.0, help="대역마다 B 보다 커야 하는 크기 (dB. 기본 6)")
    p.add_argument("--top", type=float, default=8000.0, help="여유를 보는 대역의 위쪽 끝 (Hz. 기본 8000)")
    p.add_argument("--write-eq", metavar="json", help="이 측정의 스피커 응답을 적는다 (make_nature_mask.py --eq 에 준다)")
    p.add_argument("--trace", metavar="폴더", help="마스킹을 켜고 받은 A/B 기록 쌍 (TAKES_ / HYBRID_ 폴더)")
    p.add_argument("--base", metavar="폴더", help="마스킹 없이 받은 A/B 기록 쌍")

    p = sub.add_parser("lv", help="보드가 소변을 판정하면 마스킹을 낸다 (글줄만 본다)", description="판정 -> 마스킹 모드를 켜고 보드가 보내는 글줄을 본다")
    masker_options(p, "판정했을 때 마스킹을 내는 시간 (초, 2~60. 기본 10)")
    p.add_argument("--minutes", type=float, help="이만큼 지나면 끝낸다 (기본: Ctrl-C 까지)")
    p.add_argument("--all", action="store_true", help="판정 글줄(DET)을 되풀이되는 것까지 다 적는다")

    a = ap.parse_args(argv)
    if a.command in ("solo", "lv"):
        if a.mask_clip and a.mask_hp is not None:
            ap.error("--mask-clip 과 --mask-hp 는 같이 쓰지 않습니다 (클립은 제 아래쪽 끝을 쓴다)")
        if not -18 <= a.mask_db <= 12 or (a.mask_hp is not None and not 300 <= a.mask_hp <= 3000):
            ap.error("--mask-hp 는 300~3000 Hz, --mask-db 는 -18~12 dB")
    if a.command == "solo":
        try:
            a.seconds = 21 if a.seconds is None else int(a.seconds)
        except ValueError:
            a.seconds = 0
        if not 3 <= a.seconds <= 40 or not 1 <= a.tail <= 10:
            ap.error("--seconds 는 3~40 의 정수, --tail 은 1~10 초")
        return solo(a)
    if a.command == "lv":
        try:
            a.seconds = 10.0 if a.seconds is None else float(a.seconds)
        except ValueError:
            a.seconds = 0.0
        if not 2 <= a.seconds <= 60 or (a.minutes is not None and not a.minutes > 0):
            ap.error("--seconds 는 2~60 초, --minutes 는 0 보다 크게")
        return lv(a)
    if not 1 <= a.mic <= 4 or not -18 <= a.at_db <= 12 or not 0 <= a.margin <= 30 or not 1000 <= a.top <= 10000:
        ap.error("--mic 는 1~4, --at-db 는 -18~12 dB, --margin 은 0~30 dB, --top 은 1000~10000 Hz")
    if (a.trace or a.base) and (not (a.trace and a.base) or a.wav):
        ap.error("기록 쌍으로 어림하려면 --trace <마스킹 있는 쌍의 폴더> --base <마스킹 없는 쌍의 폴더> 를 같이 줍니다 (wav 없이)")
    if not a.wav and not a.trace:
        ap.error("마스킹만 받은 기록(solo 가 쓴 wav)을 주세요. 없으면 --trace / --base")
    return report(a)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("중단했습니다.", file=sys.stderr)
        raise SystemExit(130)
    except (EOFError, OSError, RuntimeError, ValueError, KeyError, TimeoutError) as exc:
        print(f"끝내지 못했습니다. {exc}", file=sys.stderr)
        raise SystemExit(1)
