"""B 전용 상쇄 표 만들기: 여러 번 받은 녹음의 평균(B_template.npz) + 방금 잰 스피커 경로(speaker_path.npz)
=========================================================================================
[왜] 옛 표(B_tracking150_900)는 mp3 파일에서 출발한다: 보드가 재생마다 257 탭 필터로 'mp3 -> J2' 를 맞추는데,
     방의 울림은 그 필터보다 길어서 다 담기지 않는다. 같은 자리에서 여러 번 받은 녹음을 맞춰 평균하면
     (host/make_b_template.py) J4 와 대상 마이크에 실제로 닿는 파형이 울림째로 나온다. 그 파형으로 표를 만든다:
       ref_off          = J4 의 평균 파형 (보드가 재생 위치를 찾는 기준. 보드와 같은 150~900 Hz 필터를 거친 것)
       dac              = 스피커에 줄 값: 대상 마이크 평균 파형의 낮은 대역을 뒤집어 스피커 경로를 거꾸로 푼 것
       error_correction = 스피커가 대상 마이크에 만드는 소리 (q. 아래 [q 열])
       ref_correction   = 그 dac 가 대상 마이크에 실제로 만드는 소리 (프로필의 takes.ref_correction = "drive_at_error").
                          보드가 B 를 찾자마자 표의 dac 를 그대로 낼 때만 쓴다: 재생별 맞춤이 대상 마이크 표본에서 이 값을 뺀다.
                          (2026-11-24 저녁까지는 'dac 가 J4 에 새는 몫' 을 적었다. 올린 탭을 쓰는 표에서는 아무도 읽지 않던 열이다.)
     보드의 동작은 그대로다: 재생 앞부분 2초를 듣고 q 를 마이크 소리에 맞추는 필터 w 를 구한 뒤, 같은 w 를 dac 에 걸어 낸다.

[스피커 경로] 표를 만들기 직전에 잰다 (host/speaker_path.py: 낮은 대역이 센 다중 사인 14초). 스피커, 마이크, 앰프 볼륨이
     그 측정 때와 같아야 맞는다. 측정이 들뜨지 않은 대역이나 SNR 이 10 dB 에 못 미치는 주파수로는 소리를 내지 않는다.
     J4 로 새는 몫의 탭(744개)도 같은 측정에서 뽑아 프로필에 넣는다: known_source.py 가 보드에 올린다 (KW / KWU).

[스피커 한계] DAC 는 ±3900 까지다. 역위상을 다 내는 데 그보다 큰 값이 필요하면
     (1) 경로가 약한 주파수부터 덜 낸다: 경로를 거꾸로 풀 때의 바닥(--regular)을 0.1 에서 0.5 까지 올려 본다.
         같은 출력으로 가장 많이 줄이는 길이다 (경로가 약한 주파수는 출력만 많이 먹는다).
     (2) 그래도 넘으면 전체를 같은 비율(scale)로 줄인다: 99.5 백분위가 3900 의 0.9 배가 되게.
     (3) 그 뒤에도 3900 을 넘는 꼭대기가 있으면 3900*tanh(x/3900) 으로 부드럽게 누른다.

[q 열] 보드는 q 로 w 를 맞추고 그 w 를 dac 에 건다. 그래서 q 에 무엇을 적느냐가 보드의 출력 크기를 정한다.
     - 스피커가 역위상을 다 낼 수 있을 때 (바닥 0.1, 줄이지도 누르지도 않음): q = 그 dac 가 대상 마이크에 실제로 만드는 소리
       (apply(T_error, dac)). 보드의 w 는 이번 재생과 평균 파형의 차이만 맞춘다.
     - 스피커가 모자랄 때 (위의 (1)~(3) 가운데 하나라도 썼을 때): q = 뜻한 역위상 (스피커가 다 낼 수 있다면 생길 소리).
       여기에 '실제 소리' 를 적으면 보드의 w 가 덜 낸 만큼을 되돌리려 하고 (이득이 2~5 배), 보드는 w 를 건 dac 를
       ±3900 에서 그냥 자른다. 2026-11-19 경로에 앰프 2배를 친 시뮬레이션에서 프레임의 3~30 % 가 잘렸고
       700~1300 Hz 가 1~6 dB 커졌다 (배음). '뜻한 역위상' 을 적으면 w 의 이득이 1 근처에 머물러 잘리지 않고,
       줄어드는 양은 표가 낸 만큼이다.
     --q actual / --q target 으로 직접 고를 수 있다.

[한계] 이 배치, 이 음원, 이 휴대폰 자리와 볼륨에만 맞는다 (일부러 그렇게 만든 표다).
     --check 의 값은 '평균 파형 자체에 표를 더하면' 이다: 표가 계산대로 만들어졌는지만 본다.
     실제 재생에서 보드가 무엇을 할지는 host/sim_board.py (--loo), 실제로 몇 dB 줄어드는지는 run_takes_anc.py 로 잰다.

실행 (firmware_anc/trial 에서):
    python host/make_takes_asset.py                       # B_template.npz + speaker_path.npz -> B_takes700.pcm / .json
    python host/make_takes_asset.py --cutoff 500 --check
    python host/make_takes_asset.py --speaker takes/speaker_path_20261124_083000.npz
    python host/make_takes_asset.py --regular 0.1 --q actual   # 바닥을 고정하고 q 에 실제 소리를 (명세의 처음 꼴)
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zlib

import numpy as np
from scipy import signal

FOLDER = Path(__file__).resolve().parent.parent
BASE = "B_tracking150_900"            # 음원의 이름과 sha256 을 가져올 옛 프로필
N = 4096                              # 주파수 응답의 격자 (13 kHz 에서 3.2 Hz 간격). speaker_path.py 와 같다
ROWS = 208332                         # 표의 길이 (16초)
LOW_EDGE = (120.0, 160.0)             # 이 아래는 맡지 않는다: 120 Hz 에서 0, 160 Hz 에서 1 (B 는 150 Hz 아래에 거의 없다)
# 경로를 거꾸로 풀 때의 바닥: 상쇄 대역 |T_error| (RMS) 의 이 배수. 0 으로 나누지 않게 하고, 경로가 약한 주파수의 출력을 줄인다.
# 기본은 앞에서부터 차례로 써 보고 '줄이지 않고 낼 수 있는' 첫 값을 고른다 (끝까지 안 되면 마지막 값 + scale).
REGULAR_STEPS = (0.1, 0.14, 0.2, 0.28, 0.4, 0.5)
DRIVE_LIMIT = 3900                    # DAC 값의 한계 (보드도 재생별 맞춤 뒤에 이 값에서 자른다)
PERCENTILE = 99.5                     # 이 백분위의 |dac| 가 한계의 HEADROOM 배가 되게 줄인다
HEADROOM = 0.9
MIN_SNR_DB = 10.0                     # 스피커 경로 측정의 SNR 이 이보다 낮은 주파수로는 내지 않는다
TRACK_BAND = (150.0, 900.0)           # 보드의 J4 추적 필터
ROW_SHIFT = 0.375                     # 기록의 command 행 -> 표의 drive 행 (1.5 프레임. speaker_path.table_path 와 같다)
CHECK_BANDS = ((160.0, 350.0), (350.0, 500.0), (500.0, 700.0), (700.0, 1300.0))
SCHEMA = "declared-known-source-adaptive-v2"
COLUMNS = ["ref_off", "ref_correction", "dac", "error_correction"]
TAP_FIRST, TAP_END, TAP_SCALE_LOG2 = 24, 768, 24      # J4 탭: 지연 24~767행, 보드에는 값 * 2^24 를 정수로 보낸다
Q_CHOICE = {"auto": None, "actual": False, "target": True}     # --q 의 값 -> build_table 의 q_target


def apply_response(x, spec):
    """주파수 응답을 지연 없이 곱한다 (가운데에 놓인 충격 응답과의 합성곱)."""
    ir = np.fft.fftshift(np.fft.irfft(spec, N))
    return signal.oaconvolve(x, ir)[N // 2:N // 2 + len(x)]


def low_shape(f, cutoff):
    """상쇄가 맡는 대역: LOW_EDGE 위, cutoff 아래 (위상을 건드리지 않는 4차 버터워스를 두 번 건 것과 같은 크기)."""
    rise = np.clip((f - LOW_EDGE[0]) / (LOW_EDGE[1] - LOW_EDGE[0]), 0.0, 1.0)
    return rise / (1.0 + (f / cutoff) ** 8)


def plain(value):
    """numpy 값(0차원 배열 포함)을 JSON 에 넣을 수 있는 파이썬 값으로."""
    value = np.asarray(value)
    return value.item() if value.ndim == 0 else value.tolist()


def load_speaker(path):
    """speaker_path.load() 에 파일 이름과 sha256 을 덧붙인다 (프로필에 어느 측정으로 만든 표인지 적으려고)."""
    import speaker_path
    path = Path(path)
    speaker = dict(speaker_path.load(path))
    speaker.setdefault("file", path.name)
    speaker.setdefault("sha256", hashlib.sha256(path.read_bytes()).hexdigest())
    return speaker


def usable_bins(speaker):
    """스피커 경로를 믿을 수 있는 격자점: 시험음이 들뜬 곳이고, 대상 마이크의 SNR 이 MIN_SNR_DB 이상."""
    g = np.asarray(speaker["g_error"])
    bins = np.asarray(speaker["bins"]).astype(int)
    excited = np.zeros(len(g), dtype=bool)
    excited[bins] = True
    snr = np.asarray(speaker["snr_error"], dtype=np.float64)
    if len(snr) != len(g):                      # 들뜬 격자점만의 값으로 온 경우
        if len(snr) != len(bins):
            raise ValueError("스피커 경로의 SNR 배열 길이가 맞지 않습니다")
        full = np.full(len(g), -np.inf)
        full[bins] = snr
        snr = full
    with np.errstate(invalid="ignore"):
        return excited & (np.abs(g) > 0) & (snr >= MIN_SNR_DB)


def check_table(template, rows, native_fs, error_ch, bands=CHECK_BANDS):
    """표의 q 열을 평균 파형(대상 마이크)에 더하면 대역별로 몇 dB 줄어드는가. 표가 계산대로 만들어졌는지 보는 값이다."""
    rate = native_fs / 4
    mic = np.asarray(template, dtype=np.float64)[error_ch - 1, :len(rows)]
    mic = mic - mic.mean()
    total = mic + rows[:, 3].astype(np.float64)
    inside = slice(int(0.6 * rate), len(rows) - int(0.6 * rate))
    out = {}
    for lo, hi in bands:
        sos = signal.butter(4, [lo, hi], btype="bandpass", fs=rate, output="sos")
        before, after = signal.sosfiltfilt(sos, mic)[inside], signal.sosfiltfilt(sos, total)[inside]
        out[f"{lo:g}-{hi:g}"] = round(float(10 * np.log10(np.mean(before ** 2) / np.mean(after ** 2))), 2)
    return out


def build_table(template, native_fs, cutoff, speaker, *, error_ch, percentile=PERCENTILE, drive_scale=None,
                regular=None, q_target=None):
    """template: (4, n) 13 kHz 평균 파형 (ADC 값), speaker: speaker_path.load() 가 돌려준 측정.
    regular: 경로를 거꾸로 풀 때의 바닥 (None 이면 REGULAR_STEPS 에서 고른다).
    q_target: q 열에 True = 뜻한 역위상, False = 실제 소리 apply(T_error, dac), None = 스피커가 모자랄 때만 뜻한 역위상.
    반환 (표 (ROWS, 4) int16 [ref_off, ref_correction, dac, error_correction], 요약 dict)."""
    import speaker_path
    rate = native_fs / 4
    template = np.asarray(template, dtype=np.float64)
    if template.ndim != 2 or template.shape[0] != 4 or template.shape[1] < ROWS:
        raise ValueError(f"평균 파형이 짧거나 4채널이 아닙니다 ({template.shape}, {ROWS}행이 필요)")
    if error_ch not in (1, 2, 3):
        raise ValueError("대상 마이크는 J1~J3 가운데 하나입니다 (J4 는 재생 위치를 찾는 기준 마이크)")
    if int(plain(speaker["error_channel"])) != error_ch or int(plain(speaker.get("ref_channel", 4))) != 4:
        raise ValueError(f"스피커 경로는 J{plain(speaker.get('ref_channel', 4))} / J{plain(speaker['error_channel'])} 로 "
                         f"잰 것입니다. 대상 마이크 J{error_ch} 로 다시 재야 합니다")
    if not 200 <= cutoff <= 900:
        raise ValueError("상쇄의 위쪽 끝은 200~900 Hz")
    f = np.fft.rfftfreq(N, 1.0 / rate)
    g_ref = np.asarray(speaker["g_ref"])
    if (len(g_ref) != len(f) or abs(float(plain(speaker["rate"])) - rate) > 0.01
            or not np.allclose(np.asarray(speaker["freq"], dtype=np.float64), f, atol=1e-3)):
        raise ValueError("스피커 경로의 주파수 격자가 표와 다릅니다 (13020.75 Hz, 4096 점)")
    t_error = np.asarray(speaker_path.table_path(speaker), dtype=np.complex128)
    # 상쇄 대역: 믿을 수 없는 격자점에서는 내지 않는다
    usable = usable_bins(speaker)
    wanted = low_shape(f, cutoff)
    shape = np.where(usable, wanted, 0.0)
    masked = float(wanted[~usable].sum() / wanted.sum())
    power = np.abs(t_error) ** 2
    if not shape.sum() > 0 or not np.sum(shape * power) > 0:
        raise ValueError("상쇄 대역에서 쓸 수 있는 스피커 경로가 없습니다 (측정을 확인하세요)")
    level = float(np.sqrt(np.sum(shape * power) / shape.sum()))

    mic = template[error_ch - 1, :ROWS]
    j4 = template[3, :ROWS]
    target = -(mic - mic.mean())
    t = np.arange(ROWS) / rate
    ramp = np.minimum(1.0, np.minimum(t, t[-1] - t) / 0.025)        # 양 끝은 정확히 0 에서 시작하고 끝난다
    # 역위상을 내려면 스피커에 줘야 하는 값. 바닥(regular)이 클수록 경로가 약한 주파수의 출력이 준다.
    first_top = None                    # 바닥을 올리기 전(가장 작은 바닥)에 필요한 출력: 앰프가 얼마나 모자라는지 알리는 데 쓴다
    for value in (REGULAR_STEPS if regular is None else (float(regular),)):
        eps = value * level
        command = apply_response(target, shape * np.conj(t_error) / (power + eps ** 2)) * ramp
        wanted_peak = float(np.max(np.abs(command)))
        top = float(np.percentile(np.abs(command), percentile))
        if first_top is None:
            first_top = top
        fits = wanted_peak <= DRIVE_LIMIT or top <= HEADROOM * DRIVE_LIMIT
        if fits:
            break
    # 그래도 넘으면 전체를 같은 비율로 줄이고, 남은 꼭대기는 부드럽게 누른다.
    # 그냥 자르면 (클리핑) 배음이 생겨 J4 추적 대역(150~900 Hz)과 그 위를 더럽힌다.
    if drive_scale is not None:
        scale = float(drive_scale)
    else:
        scale = 1.0 if fits else HEADROOM * DRIVE_LIMIT / top
    if not 0 < scale <= 1:
        raise ValueError("스피커로 내는 비율(scale)은 0 보다 크고 1 이하")
    linear = scale * command
    if not np.any(linear):
        raise ValueError("만든 스피커 출력이 0 입니다 (평균 파형 또는 스피커 경로를 확인하세요)")
    squeezed = bool(np.max(np.abs(linear)) > DRIVE_LIMIT)
    pressed = DRIVE_LIMIT * np.tanh(linear / DRIVE_LIMIT) if squeezed else linear
    dac = np.rint(pressed)
    # 스피커가 모자라 덜 낸 표인가: 그렇다면 q 에 실제 소리를 적지 않는다 (보드가 되돌리다 ±3900 에 자른다. 머리말 [q 열])
    short = squeezed or scale < 1 or value > REGULAR_STEPS[0]
    q_auto = q_target is None
    if q_auto:
        q_target = short
    at_error = apply_response(dac, t_error)          # 누른 뒤의 dac 가 대상 마이크에 실제로 만드는 소리
    if q_target:
        q = apply_response(target, shape) * ramp     # 뜻한 역위상 (스피커가 다 낼 수 있다면 대상 마이크에 생길 소리)
    else:
        q = at_error
    # 둘째 열 (2026-11-24 저녁부터): 그 dac 가 대상 마이크에 실제로 만드는 소리. 보드가 B 를 찾자마자 표의 dac 를 그대로 낼 때
    # (KO 의 flags bit 0), 재생별 맞춤이 모으는 대상 마이크 표본에서 이 값을 뺀다 (자기가 낸 소리를 B 로 잘못 배우지 않게).
    # 그 전에는 'dac 가 J4 에 새는 몫' 을 적었다: 올린 탭을 쓰는 표(j4_band_spill_v2)에서는 보드도 시뮬레이터도 그 열을 읽지 않았다.
    sos = signal.butter(2, TRACK_BAND, btype="bandpass", fs=rate, output="sos").astype("float32")
    reference = signal.sosfilt(sos, (j4 - j4.mean()).astype("float32"))
    columns = [reference, at_error, dac, q]
    if max(float(np.max(np.abs(c))) for c in columns) >= 32767:
        raise ValueError("표의 값이 16비트를 넘습니다")
    rows = np.column_stack([np.rint(c) for c in columns]).astype("<i2")
    loud = np.abs(linear) > 0
    actual = rows if not q_target else np.column_stack([rows[:, :3], np.rint(at_error)])
    summary = dict(
        lowpass_hz=float(cutoff), error_channel=int(error_ch), native_fs=int(round(native_fs)),
        # 둘째 열에 적은 것 (known_source.py / known_link.py 가 '찾자마자 상쇄' 를 고를 수 있는 표인지 이 값으로 본다)
        ref_correction="drive_at_error",
        q_column="target" if q_target else "actual", q_auto=q_auto, speaker_short=bool(short),
        wanted_peak_drive=round(wanted_peak, 1),
        wanted_drive_rms=round(float(np.sqrt(np.mean(command ** 2))), 1),
        percentile=float(percentile), percentile_drive=round(top, 1),
        drive_scale=round(scale, 4), amp_gain_for_full=round(1.0 / scale, 2),
        # 바닥을 올리지 않고(경로가 약한 주파수까지) 다 내려면 앰프를 지금의 몇 배로 해야 하는가
        amp_gain_no_floor=round(max(1.0, first_top / (HEADROOM * DRIVE_LIMIT)), 2),
        pressed_fraction=round(float(np.mean(np.abs(pressed[loud]) < 10 ** (-1 / 20) * np.abs(linear[loud]))), 5),
        peak_drive_counts=int(np.max(np.abs(rows[:, 2].astype(np.int32)))),
        drive_rms=round(float(np.sqrt(np.mean(rows[:, 2].astype(np.float64) ** 2))), 1),
        q_rms=round(float(np.sqrt(np.mean(rows[:, 3].astype(np.float64) ** 2))), 1),
        target_rms=round(float(np.std(mic)), 1),
        regular=float(value), regular_auto=regular is None, regular_abs=float(eps), path_level=level,
        min_snr_db=MIN_SNR_DB, band_bins=int(np.count_nonzero(wanted > 0.05)),
        masked_bins=int(np.count_nonzero((wanted > 0.05) & ~usable)), masked_fraction=round(masked, 4),
        # 스피커가 실제로 낼 소리를 평균 파형에 더한 값 (q_target 이어도 실제 소리로 계산한다)
        average_waveform_reduction_db=check_table(template, actual, native_fs, error_ch))
    return rows, summary


def tap_values(taps):
    """J4 탭(float) -> 보드에 보낼 정수 값(2^24 배)과 KWU 의 합: (Σ uint32(v_i) * (i+1)) mod 2^32."""
    taps = np.asarray(taps, dtype=np.float64)
    if taps.shape != (TAP_END - TAP_FIRST,) or not np.all(np.isfinite(taps)):
        raise ValueError(f"J4 탭은 {TAP_END - TAP_FIRST}개여야 합니다")
    values = [int(v) for v in np.clip(np.rint(taps * 2.0 ** TAP_SCALE_LOG2), -2 ** 31, 2 ** 31 - 1)]
    total = sum((v & 0xFFFFFFFF) * (i + 1) for i, v in enumerate(values)) & 0xFFFFFFFF
    return values, total


def write_profile(name, rows, summary, speaker, template_path=None, base_profile=None):
    """표(.pcm)와 프로필(.json)을 쓴다. name 에 폴더가 없으면 firmware_anc/trial 아래.
    base_profile: 음원의 이름과 sha256 을 가져올 옛 프로필 (dict 또는 경로, 기본 B_tracking150_900.json).
    반환 (pcm 경로, json 경로)."""
    import speaker_path
    if base_profile is None:
        base_profile = FOLDER / (BASE + ".json")
    if not isinstance(base_profile, dict):
        base_profile = json.loads(Path(base_profile).read_text(encoding="utf-8-sig"))
    dest = Path(name)
    if dest.suffix in (".json", ".pcm"):
        dest = dest.with_suffix("")
    if not dest.is_absolute() and dest.parent == Path("."):
        dest = FOLDER / dest
    taps, truncation = speaker_path.j4_taps(speaker)
    values, total = tap_values(taps)
    rows = np.ascontiguousarray(rows, dtype="<i2")
    blob = rows.tobytes()
    crc = zlib.crc32(blob) & 0xFFFFFFFF
    takes = dict(summary)
    if template_path is not None:
        template_path = Path(template_path)
        with np.load(template_path, allow_pickle=False) as z:
            used = [str(s) for s in z["used"]] if "used" in z.files else []
        takes = dict(template=template_path.name,
                     template_sha256=hashlib.sha256(template_path.read_bytes()).hexdigest(), used=used, **summary)
    takes["note"] = ("Valid only for this layout, this phone position/volume, this amplifier volume and this audio "
                     "file. Speaker path and J4 taps come from the measurement named in speaker_path.")
    meta = dict(
        schema=SCHEMA, known_file=base_profile["known_file"],
        reference_audio_sha256=base_profile["reference_audio_sha256"],
        native_fs=int(summary["native_fs"]), divisor=4, columns=COLUMNS,
        digital_delay_frames=int(base_profile["digital_delay_frames"]),
        reference_channel=4, target_channel=int(summary["error_channel"]),
        frames=len(rows), sha256=hashlib.sha256(blob).hexdigest(), crc32=f"{crc:08x}",
        peak_drive_counts=int(summary["peak_drive_counts"]),
        tracking_mode="j4_band_spill_v2", fit_rule=1,
        # run_hybrid.py / compare_hybrid.py 가 읽는 자리 (상쇄가 맡는 대역)
        hybrid=dict(lowpass_hz=float(summary["lowpass_hz"]), source="takes average + measured speaker path"),
        speaker_path=dict(file=speaker.get("file"), sha256=speaker.get("sha256"),
                          stamp=None if speaker.get("stamp") is None else str(plain(speaker["stamp"]))),
        takes=takes,
        j4_taps=dict(first=TAP_FIRST, end=TAP_END, scale_log2=TAP_SCALE_LOG2, sum=total,
                     truncation_error=float(truncation), values=values))
    text = json.dumps(meta, ensure_ascii=False, indent=2)
    # 탭 744개는 한 줄에 하나씩 쓰지 않는다 (파일을 열어 볼 수 있게)
    head, _, tail = text.rpartition('"values": [')
    body, _, rest = tail.partition("]")
    text = head + '"values": [' + " ".join(body.split()) + "]" + rest
    dest.with_suffix(".pcm").write_bytes(blob)
    dest.with_suffix(".json").write_text(text + "\n", encoding="utf-8")
    return dest.with_suffix(".pcm"), dest.with_suffix(".json")


def describe(summary):
    """요약을 화면에 찍을 글줄로."""
    s = summary
    lines = [f"  역위상을 내려면 스피커 출력이 최대 {s['wanted_peak_drive']:.0f}, RMS {s['wanted_drive_rms']:.0f} 이어야 한다 "
             f"(한계 {DRIVE_LIMIT}, {s['percentile']:g} 백분위 {s['percentile_drive']:.0f}, 바닥 {s['regular']:g}"
             f"{' 자동' if s['regular_auto'] else ''})"]
    if s["regular_auto"] and s["regular"] > REGULAR_STEPS[0]:
        lines.append(f"  스피커가 모자라 경로가 약한 주파수는 덜 낸다 (바닥을 {REGULAR_STEPS[0]:g} 에서 {s['regular']:g} 로 올렸다)")
        if s.get("amp_gain_no_floor", 1.0) > 1.0:
            lines.append(f"  앰프를 지금의 {s['amp_gain_no_floor']:.1f} 배 ({20 * np.log10(s['amp_gain_no_floor']):+.1f} dB) 로 올리고 "
                         "스피커 경로를 다시 재면 약한 주파수(250~350 Hz 쪽)까지 다 낼 수 있다")
    made = f"최대 {s['peak_drive_counts']}, RMS {s['drive_rms']:.0f}"
    if s["drive_scale"] < 1:
        lines.append(f"  그래도 넘어서 전체를 {s['drive_scale']:.2f} 배로 줄여 낸다: {made}, "
                     f"1 dB 넘게 눌린 행 {100 * s['pressed_fraction']:.2f}%")
        lines.append(f"  앰프를 지금의 {s['amp_gain_for_full']:.1f} 배 "
                     f"({20 * np.log10(s['amp_gain_for_full']):+.1f} dB) 로 올리고 스피커 경로를 다시 재면 줄이지 않고 낼 수 있다")
    elif s["peak_drive_counts"] < s["wanted_peak_drive"] - 1:
        lines.append(f"  전체는 줄이지 않고 {DRIVE_LIMIT} 을 넘는 꼭대기만 누른다: {made}, "
                     f"1 dB 넘게 눌린 행 {100 * s['pressed_fraction']:.2f}%")
    else:
        lines.append(f"  줄이지 않고 낸다: {made}")
    if s["q_column"] == "target":
        lines.append("  q 열에는 뜻한 역위상을 적었다" + (" (스피커가 모자라서)" if s["q_auto"] else " (--q target)")
                     + ": 보드가 덜 낸 만큼을 되돌리다 ±3900 에 잘리는 일이 없다. 줄어드는 양은 표가 낸 만큼이다")
    elif s["speaker_short"]:
        lines.append("  주의: 스피커가 모자란데 q 열에 실제 소리를 적었다 (--q actual): 보드가 덜 낸 만큼을 되돌리다 "
                     "±3900 에 자를 수 있다 (700 Hz 위에 배음)")
    if s["masked_fraction"] > 0.05:
        lines.append(f"  경고: 상쇄 대역의 {100 * s['masked_fraction']:.0f}% ({s['masked_bins']}/{s['band_bins']} 격자점)는 "
                     f"스피커 경로 측정이 약해 (SNR < {s['min_snr_db']:g} dB 또는 시험음 대역 밖) 소리를 내지 않는다")
    elif s["masked_bins"]:
        lines.append(f"  스피커 경로 측정이 약한 격자점 {s['masked_bins']}/{s['band_bins']} 개로는 내지 않는다")
    return lines


def describe_check(summary):
    s = summary
    lines = ["  평균 파형 자체에 표의 소리를 더하면 (표가 계산대로 만들어졌는지 보는 값이다. 실제 재생의 예상값이 아니다):"]
    lines += [f"    {band.replace('-', '~'):>9} Hz  {value:+6.2f} dB" for band, value in
              s["average_waveform_reduction_db"].items()]
    if s["drive_scale"] < 1:
        lines.append(f"    (출력을 {s['drive_scale']:.2f} 배로 줄였으므로 상쇄 대역은 "
                     f"{20 * np.log10(1 / (1 - s['drive_scale'])):.1f} dB 를 넘지 못한다)")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description="B 전용 상쇄 표 만들기 (여러 번 받은 녹음의 평균 + 방금 잰 스피커 경로)")
    ap.add_argument("--template", default=str(FOLDER / "B_template.npz"), help="make_b_template.py 가 만든 평균 파형")
    ap.add_argument("--speaker", default=str(FOLDER / "speaker_path.npz"), help="speaker_path.py 가 잰 스피커 경로")
    ap.add_argument("--cutoff", type=float, default=700.0, help="상쇄가 맡는 위쪽 끝 (Hz)")
    ap.add_argument("--error", type=int, help="대상 마이크 (기본: 스피커 경로를 잰 마이크)")
    ap.add_argument("--name", help="만들 이름 (기본 B_takes<cutoff>)")
    ap.add_argument("--percentile", type=float, default=PERCENTILE,
                    help="스피커 출력을 줄일 때 한계의 0.9 배에 맞출 |dac| 의 백분위")
    ap.add_argument("--drive-scale", type=float, help="스피커로 내는 비율을 직접 준다 (기본: DAC 한계에 맞춰 자동)")
    ap.add_argument("--regular", type=float,
                    help="경로를 거꾸로 풀 때의 바닥 (상쇄 대역 경로 크기의 배수). 기본: 0.1 부터 0.5 까지, 줄이지 않고 낼 수 있는 첫 값")
    ap.add_argument("--q", choices=("auto", "actual", "target"), default="auto",
                    help="q 열에 적을 것: actual = dac 가 실제로 만드는 소리, target = 뜻한 역위상, "
                         "auto = 스피커가 모자랄 때만 target (기본. 머리말 [q 열])")
    ap.add_argument("--check", action="store_true", help="만든 표를 평균 파형에 더했을 때의 대역별 감소를 찍는다")
    a = ap.parse_args(argv)
    if not 200 <= a.cutoff <= 900:
        ap.error("--cutoff 는 200~900 Hz")
    if not 50 <= a.percentile <= 100 or (a.regular is not None and not 0 < a.regular <= 1):
        ap.error("--percentile 은 50~100, --regular 는 0~1")
    if a.drive_scale is not None and not 0 < a.drive_scale <= 1:
        ap.error("--drive-scale 은 0 보다 크고 1 이하")
    for path, how in ((a.template, "python host/make_b_template.py"), (a.speaker, "python host/speaker_path.py")):
        if not Path(path).is_file():
            print(f"{path} 가 없습니다. 먼저 {how} 를 실행하세요.")
            return 1
    try:
        speaker = load_speaker(a.speaker)
        error = a.error if a.error is not None else int(plain(speaker["error_channel"]))
        with np.load(a.template, allow_pickle=False) as z:
            template, native_fs = np.asarray(z["template"], dtype=np.float64), float(z["native_fs"])
        if abs(native_fs - float(plain(speaker["native_fs"]))) > 1:
            print("평균 파형과 스피커 경로의 샘플레이트가 다릅니다.")
            return 1
        rows, summary = build_table(template, native_fs, a.cutoff, speaker, error_ch=error, percentile=a.percentile,
                                    drive_scale=a.drive_scale, regular=a.regular, q_target=Q_CHOICE[a.q])
        pcm, profile = write_profile(a.name or f"B_takes{a.cutoff:g}", rows, summary, speaker, a.template)
    except (OSError, KeyError, ValueError) as exc:
        print(f"표를 만들지 못했습니다. {exc}")
        return 1
    print(f"저장 {pcm.name} / {profile.name}  ({len(rows)}행, J{error} 를 {LOW_EDGE[1]:g}~{a.cutoff:g} Hz 에서 상쇄, "
          f"스피커 경로 {speaker['file']})")
    for line in describe(summary):
        print(line)
    if a.check:
        for line in describe_check(summary):
            print(line)
    print(f"  틀어서 재려면: python run_hybrid.py --profile {profile.stem} --no-mask   (또는 python run_takes_anc.py)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
