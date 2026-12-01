"""스피커 경로 재기: 낮은 대역이 센 시험음을 스피커로 내고, 보드의 기록(KT)에서 '스피커 -> 마이크' 를 구한다
=====================================================================================
[왜] 상쇄 표는 '스피커에 준 값이 대상 마이크(J2)와 기준 마이크(J4)에 어떤 소리로 닿는가' 를 알아야 만든다.
     2026-11-19 에 잰 경로는 지금 배치와 맞지 않는다 (2026-11-23 에 다시 재 보니 모든 대역에서 모양이 다르다).
     기존 프로브(±1024 백색 잡음, C 1 2)는 700 Hz 아래에서 잡음에 묻힌다 (결맞음 0.04~0.27).
     그래서 100~1500 Hz 에만 힘을 모은 시험음을 표로 올려 보드가 그대로 재생하게 하고 (KNP), 그 기록으로 다시 잰다.

[하는 일] make_probe  시험음 표를 만든다: 4096행(0.31초)마다 되풀이되는 사인 440개의 합. 크기는 모두 같다.
          measure     보드에 올려 열린 고리로 재생하며 기록한다: KB4 -> 표 -> KJ -> KNP -> (재생) -> KT.
          fit         기록을 주기끼리 평균해 주파수 응답을 구한다: G = FFT(마이크) / FFT(command).
                      주기 사이의 흩어짐으로 격자점마다 얼마나 믿을 수 있는지(SNR)도 구한다.
          save / load speaker_path.npz 와 .json (요약). make_takes_asset.py 와 sim_board.py 가 읽는다.
          j4_taps     J4 로 새는 몫의 탭 744개 (보드의 J4Feedback 이 쓰는 것. KW 로 올린다).
          table_path  표의 q 열을 만들 때 쓰는 경로 T_error.

[시간의 약속] native 프레임 f (52083 Hz), 행 = 4프레임 (13020.75 Hz).
     기록의 한 행 k 는 프레임 [4k .. 4k+3] 의 평균이고 (ref, error, command 모두), index 는 그 행 마지막 프레임의
     위치 x 256 이다. 열린 고리(KNP)에서는 위치 p(f) = (f - f0)/4 이므로 행 k 의 index/256 = k + 0.75,
     command = D(k + 0.375) 이다 (D = 표의 drive 를 직선으로 이은 것: 네 프레임 k, k+.25, k+.5, k+.75 의 평균).
     command 와 마이크가 같은 네 프레임의 평균이므로 둘의 비 G 는 native 경로의 주파수 응답 그대로다
     (합성 기록으로 확인: 100~1500 Hz 에서 오차 -52 dB 아래).
     보드의 추적기와 재생별 맞춤(Adapt)은 프레임 4k 에서 [4k-3 .. 4k] 의 평균을 위치 p(4k) 와 짝짓는다.
     그 상자의 가운데는 프레임 4k 보다 1.5프레임(0.375행) 앞이다. 그래서 표의 q 는
     T_error(f) = G_error(f) * exp(-2j*pi*f*0.375/13020.75) 로 만든다 (table_path).
     이 식은 시간(위상)을 맞춘다. 크기는 표의 값 기준으로 높은 쪽이 조금 작게 닿는데 (행 사이를 직선으로 잇고
     네 프레임을 평균하기 때문: 700 Hz 에서 1.4 %) 그만큼은 넣지 않는다: 보드가 q 열을 행 사이에서 읽을 때도
     직선으로 이어 읽어 비슷하게 작아지므로, 700 Hz 아래에서 남는 차이는 -40 dB 아래다.

[조건] 재는 동안 조용히 한다 (휴대폰 재생을 끈다). 스피커에서 14초 동안 시험음이 난다.
     마이크, 스피커, 앰프 볼륨은 상쇄할 때와 같아야 한다. 하나라도 바꾸면 다시 잰다.

실행 (firmware_anc/trial 에서):
    python host/speaker_path.py                        # 재고, 맞추고, speaker_path.npz 로 저장하고, 요약을 찍는다
    python host/speaker_path.py --compare 이전.npz     # 앞선 측정과 견준다 (앰프 볼륨이 얼마나 바뀌었나, 자리가 바뀌었나)
    python host/speaker_path.py --show speaker_path.npz   # 저장한 측정의 요약만 다시 찍는다 (보드 없이)
    python host/speaker_path.py --selftest             # 보드 없이: 합성 기록으로 계산과 시간 약속이 맞는지 본다
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zlib

import numpy as np
from scipy import signal

HOST = Path(__file__).resolve().parent
FOLDER = HOST.parent
if str(HOST) not in sys.path:
    sys.path.insert(0, str(HOST))

from compare_known_capture import TRACE      # noqa: E402  (KT 기록의 한 행: reference, error, command, gate, index)

NATIVE_FS = 52083                     # 보드의 ADC / DAC 속도
RATE = NATIVE_FS / 4                  # 표와 기록의 행 속도 (13020.75 Hz)
DELAY = 96                            # 보드의 출력 지연 (프레임). 경로 안에 들어 있다
N_FFT = 4096                          # 주파수 응답의 격자 = 시험음의 주기 (3.18 Hz 간격)
RECORD_OFFSET = 0.75                  # 기록 행 k 의 index/256 = k + 0.75 (그 행 마지막 프레임의 위치)
COMMAND_OFFSET = 0.375                # 기록 행 k 의 command = D(k + 0.375)
TABLE_OFFSET = 0.375                  # 표의 q 를 만들 때 더 늦추는 양 (행). 보드 상자의 가운데가 그만큼 앞이다
TAP_FIRST, TAP_END = 24, 768          # J4Feedback 의 탭 범위 (J4Calibration.h 의 firstTap, tapEnd)
SETTLE_PERIODS = 3                    # 앞의 3주기(0.94초)는 버린다: 방의 울림이 자리 잡을 때까지
RAMP_SECONDS = 0.025                  # 시험음 양 끝의 램프
DRIVE_LIMIT = 3900                    # DAC 값의 한계
CAPTURE_SECONDS = 18.0                # 보드가 한 번에 담는 기록의 길이 (KnownSourceCapture)
TAIL_SECONDS = 0.6                    # 재생이 끝난 뒤 더 기다리는 시간
BANDS = [(100, 160), (160, 250), (250, 350), (350, 500), (500, 700), (700, 1000), (1000, 1500)]
J4_BAND = (150.0, 900.0)              # 보드의 J4 추적 필터 대역. 탭의 자름 오차를 이 대역에서 잰다
CANCEL_BAND = (160.0, 700.0)          # 상쇄가 맡는 대역. 측정을 믿을 수 있는지 이 대역의 SNR 로 본다
MIN_SNR_DB = 15.0                     # 상쇄 대역 SNR 의 중앙값이 이보다 낮으면 측정을 쓰지 않는다
MAX_DISTORTION_DB = -25.0             # 들뜨지 않은 대역(시험음 위쪽 끝 ~ 그 3배)에 생긴 배음이 이보다 크면 경고한다


def _rms(x):
    return float(np.sqrt(np.mean(np.square(np.abs(x)))))


def _db(x):
    return float(20 * np.log10(max(float(x), 1e-12)))


def _multisine(bins, period, rounds=400):
    """크기가 같은 사인들의 한 주기. 위상은 Schroeder 에서 출발해, 꼭대기를 깎고 다시 맞추기를 되풀이해
    파고율(최대 / RMS)을 낮춘다 (1.89 -> 1.5 쯤). 같은 인자에는 늘 같은 파형이 나온다."""
    n = len(bins)
    k = np.arange(n)
    phase = -np.pi * k * (k + 1) / n
    spec = np.zeros(period // 2 + 1, dtype=complex)
    best, best_crest = None, np.inf
    for _ in range(rounds + 1):
        spec[bins] = np.exp(1j * phase)
        wave = np.fft.irfft(spec, period)
        top = float(np.max(np.abs(wave)))
        crest = top / _rms(wave)
        if crest < best_crest:
            best, best_crest = wave.copy(), crest
        phase = np.angle(np.fft.rfft(np.clip(wave, -0.9 * top, 0.9 * top))[bins])
    return best


def make_probe(peak=3000, lo=100.0, hi=1500.0, seconds=14.0, period=N_FFT):
    """시험음 표를 만든다. 반환 (표 (rows, 4) int16 [0, 0, dac, 0], 정보 dict).
    lo..hi 안의 모든 격자점(3.18 Hz 간격)에 같은 크기의 사인을 놓고, 최댓값이 peak 가 되게 맞춘다.
    길이 = 램프(25 ms) + 주기의 정수 배 + 램프. 램프 안에서도 같은 주기가 이어진다."""
    peak, period = int(peak), int(period)
    if period != N_FFT:
        raise ValueError(f"시험음의 주기는 {N_FFT}행만 씁니다 (표를 만드는 쪽의 주파수 격자와 같아야 합니다).")
    if not 0 < peak <= DRIVE_LIMIT:
        raise ValueError(f"시험음의 최댓값은 1~{DRIVE_LIMIT} 입니다.")
    if not 20 <= lo < hi <= 0.45 * RATE:
        raise ValueError("시험음의 대역을 확인하세요 (20 Hz 이상, 5859 Hz 이하).")
    bins = np.arange(int(np.ceil(lo * period / RATE - 1e-9)), int(np.floor(hi * period / RATE + 1e-9)) + 1)
    ramp = int(round(RAMP_SECONDS * RATE))
    periods = int((seconds * RATE - 2 * ramp) // period)
    rows = 2 * ramp + periods * period
    if len(bins) < 8 or periods < SETTLE_PERIODS + 4:
        raise ValueError("시험음이 너무 짧거나 대역이 너무 좁습니다.")
    if rows / RATE + TAIL_SECONDS + 0.4 > CAPTURE_SECONDS:
        raise ValueError("시험음이 너무 깁니다 (보드의 기록은 18초까지입니다).")
    wave = _multisine(bins, period)
    wave *= peak / np.max(np.abs(wave))
    edge = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)          # 0 에서 시작해 1 로
    window = np.ones(rows)
    window[:ramp] = edge
    window[rows - ramp:] = edge[::-1]                                  # 마지막 행은 0
    drive = np.rint(window * wave[(np.arange(rows) - ramp) % period])
    table = np.zeros((rows, 4), dtype="<i2")
    table[:, 2] = drive
    one = drive[ramp:ramp + period]
    info = dict(bins=[int(b) for b in bins], period=period, peak=int(np.max(np.abs(one))), rms=round(_rms(one), 2),
                crest=round(float(np.max(np.abs(one))) / _rms(one), 4), seconds=round(rows / RATE, 4),
                rows=int(rows), start=int(ramp), periods=int(periods), lo=float(lo), hi=float(hi),
                rate=RATE, native_fs=NATIVE_FS,
                requested=dict(peak=peak, lo=float(lo), hi=float(hi), seconds=float(seconds), period=period))
    return table, info


# ---------------------------------------------------------------- 보드와 주고받기

def _read_line(board, until):
    """한 줄을 끝(\\n)까지 읽는다. 시간 안에 줄이 끝나지 않으면 받은 데까지 돌려준다."""
    line = bytearray()
    while time.monotonic() < until:
        line.extend(board.readline())
        if line.endswith(b"\n"):
            break
    return line.decode("ascii", "replace").strip()


def _wait_reply(board, prefix, wait=8.0):
    until = time.monotonic() + wait
    while time.monotonic() < until:
        line = _read_line(board, until)
        if line == prefix:
            return
        if line.startswith("ERR"):
            raise ValueError(line)
    raise TimeoutError(f"H7 응답 시간 초과 ({prefix})")


def download_trace_memory(board):
    """KT: 보드의 기록을 메모리로 받는다 (known_source.download_trace 와 같은 순서. 파일로 쓰지 않는다).
    반환 (TRACE 배열, 헤더 dict)."""
    from mcu_sound import fields
    board.write(b"KT\n")
    header = None
    until = time.monotonic() + 5
    while time.monotonic() < until:
        line = _read_line(board, until)
        if line.startswith("OK KT "):
            header = {k: int(v) for k, v in fields(line).items()}
            break
        if line.startswith("ERR"):
            raise ValueError(line)
    if (header is None or header.get("stride") != 4 or header.get("bytes") != TRACE.itemsize
            or not 0 < header.get("count", 0) <= 400000 or header.get("delay") != DELAY):
        raise ValueError(f"측정 파형 헤더를 확인할 수 없습니다 ({header}).")
    length = header["count"] * header["bytes"]
    data = bytearray()
    until = time.monotonic() + 45
    while len(data) < length and time.monotonic() < until:
        data.extend(board.read(min(length - len(data), 32768)))
    if len(data) != length:
        raise TimeoutError("기록 다운로드가 중단됐습니다.")
    _wait_reply(board, "OK END")
    return np.frombuffer(bytes(data), dtype=TRACE).copy(), header


def measure(port, table, info, ref=4, error=2, show=print):
    """시험음 표를 보드에 올려 열린 고리로 재생하고 (KNP) 기록을 받는다. 스피커에서 소리가 난다.
    반환 (기록: TRACE 배열, 곁 정보 dict: stamp, ref, error, rows, crc32, kt 헤더, 상태 줄 ...).
    실패하면 예외. 어느 경우든 끝에 X 로 스피커를 멈춘다."""
    import serial
    from anc_link import identify, stop_stream
    from mcu_sound import command, fields

    table = np.ascontiguousarray(table, dtype="<i2")
    if table.ndim != 2 or table.shape[1] != 4 or not 8192 <= len(table) <= 262144:
        raise ValueError("시험음 표는 (8192~262144행, 4열) 이어야 합니다.")
    if int(np.max(np.abs(table[:, 2].astype(np.int32)))) > 4096 or not table[:, 2].any():
        raise ValueError("시험음 표의 스피커 출력 범위가 잘못됐습니다.")
    if ref == error or ref not in range(1, 5) or error not in range(1, 5):
        raise ValueError("마이크 채널을 확인하세요.")
    play = len(table) / RATE
    if play + TAIL_SECONDS + 0.4 > CAPTURE_SECONDS:
        raise ValueError("시험음이 보드의 기록 길이(18초)보다 깁니다.")
    asset = table.tobytes()
    crc = zlib.crc32(asset) & 0xffffffff
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with serial.Serial(port, 2000000, timeout=.1, write_timeout=12) as board:
        bulk, failed = False, True
        try:
            try:
                identity = identify(board)
            except TimeoutError:
                # 앞선 실행이 표를 올리다 멈췄으면 보드가 아직 표를 기다린다: 글줄 모드로 돌아온 뒤에 한 번 더 묻는다.
                time.sleep(3.3)
                identity = identify(board)
            if identity["sample_rate_hz"] != NATIVE_FS or identity["digital_delay_frames"] != DELAY:
                raise ValueError(f"보드의 샘플레이트 또는 출력 지연이 다릅니다 ({identity}).")
            command(board, f"KB4 {ref} {error} {len(table)} {crc:08x} 0", "OK KB4")
            bulk = True
            for start in range(0, len(asset), 8192):
                chunk = asset[start:start + 8192]
                if board.write(chunk) != len(chunk):
                    raise OSError("시험음 표 전송이 중단됐습니다.")
            _wait_reply(board, "OK DATA", 15.0)
            bulk = False
            command(board, "KJ", "OK KJ")
            try:
                command(board, "KNP", "OK KNP")
            except ValueError as exc:
                if "ERR CMD" in str(exc):
                    raise ValueError("이 펌웨어에는 KNP 명령이 없습니다. firmware_anc (sound_detect) 를 새로 올리세요.") from exc
                raise
            began = time.monotonic()
            state = None
            until = began + 5
            while time.monotonic() < until:
                line = _read_line(board, until)
                if line.startswith("ERR"):
                    raise ValueError(line)
                if line.startswith("SD1 "):
                    state = fields(line)
                    break
            expected = dict(ready="1", fault="0", known_open="1", known_ref=str(ref), known_error=str(error),
                            known_frames=str(len(table)), known_quiet="0")
            if state is None or any(state.get(k) != v for k, v in expected.items()):
                wrong = {k: (state or {}).get(k) for k, v in expected.items() if (state or {}).get(k) != v}
                raise RuntimeError(f"H7 에서 열린 고리 재생 설정을 확인하지 못했습니다 ({wrong}).")
            show(f"시험음 재생 중 · {play:.1f}초 · J{ref} / J{error} 기록 (조용히 해 주세요)")
            until = began + play + TAIL_SECONDS
            while time.monotonic() < until:
                line = _read_line(board, min(until, time.monotonic() + 1.0))
                if line.startswith(("ERR", "AUDIO_FAULT")):
                    raise RuntimeError(line)
                if line.startswith("SD1 "):
                    now = fields(line)
                    if now.get("fault") == "1" or now.get("known_open", "1") != "1":
                        raise RuntimeError(line)
            trace, header = download_trace_memory(board)
            failed = False
        finally:
            if bulk and board.is_open:
                # 표를 올리다 멈췄다: 보드가 글줄 모드로 돌아온 뒤에 X 를 보낸다.
                time.sleep(3.3)
            if board.is_open:
                try:
                    stop_stream(board)
                except (OSError, ValueError):
                    if not failed:
                        raise
                    show("H7 의 정지 응답(OK X)을 확인하지 못했습니다.")
    playing = int(np.count_nonzero(trace["index"] >= 0))
    if playing < len(table) - 2 or not trace["command"].any():
        raise RuntimeError(f"기록에 시험음이 다 들어 있지 않습니다 (재생 {playing}행 / 표 {len(table)}행).")
    show(f"기록 {len(trace)}행 ({len(trace) / RATE:.1f}초) · 재생 {playing}행")
    side = dict(stamp=stamp, port=str(port), ref=int(ref), error=int(error), native_fs=NATIVE_FS, delay=DELAY,
                rows=len(table), crc32=f"{crc:08x}", play_seconds=round(play, 3), kt=header, status=state,
                trace_sha256=hashlib.sha256(trace.tobytes()).hexdigest())
    return trace, side


# ---------------------------------------------------------------- 기록 -> 경로

def fit(trace, info, settle=SETTLE_PERIODS):
    """열린 고리 기록에서 스피커 경로를 구한다.
    위치(index)가 있는 행만 쓴다: 행 k 의 표 위치 = index/256 - 0.75. 앞의 settle 주기와 양 끝의 램프는 버리고
    나머지 주기를 평균한다. 들뜬 격자점에서 G = FFT(마이크 평균) / FFT(command 평균), 그 밖은 0.
    SNR 은 '평균으로 구한 값' 의 것이다: 주기 사이의 흩어짐(분산)을 주기 수로 나눈 것이 잡음이다.
    G 의 오차는 대략 10^(-SNR/20) 배다 (SNR 20 dB = 10 %). 들뜨지 않은 격자점의 SNR 은 -inf."""
    period = int(info["period"])
    if period != N_FFT:
        raise ValueError(f"주기 {N_FFT}행의 시험음으로 받은 기록이 필요합니다.")
    bins = np.asarray(info["bins"], dtype=int)
    trace = np.asarray(trace)
    if trace.dtype != TRACE:
        raise ValueError("KT 기록(TRACE) 이 아닙니다.")
    index = trace["index"].astype(np.int64)
    live = np.flatnonzero(index >= 0)
    if not len(live):
        raise ValueError("기록에 재생 위치가 없습니다 (KNP 로 받은 기록이 아닙니다).")
    # index 에 한 비트가 뒤집힌 행이 드물게 있다 (2026-11-19 와 11-23 의 기록에서 한 행씩 봤다. 까닭은 모른다).
    # 열린 고리는 한 행에 256 씩 가므로, 대부분이 맞으면 어긋난 몇 행은 세어서 고친다.
    span = np.arange(live[0], live[-1] + 1)
    step = 256 * np.arange(len(span), dtype=np.int64)
    expect = int(np.median(index[span] - step)) + step
    wrong = np.flatnonzero(index[span] != expect)
    if 0 < len(wrong) <= 8:
        index = index.copy()
        index[span[wrong]] = expect[wrong]
        live = span
    # 표의 짜임 (make_probe 가 적어 준다. 없으면 기록의 길이에서 셈한다: 재생된 행 = 표의 행 - 1)
    start = int(info.get("start", round(RAMP_SECONDS * RATE)))
    periods = int(info.get("periods", (len(live) + 1 - 2 * start) // period))
    if np.any(np.diff(live) != 1) or np.any(np.diff(index[live]) != 256):
        raise ValueError("기록의 위치가 한 행에 한 칸씩 가지 않습니다 (열린 고리 기록이 아닙니다).")
    first = index[live[0]] / 256.0 - RECORD_OFFSET
    row0 = int(np.rint(first))                    # 기록의 첫 행이 표의 몇 번째 행인가 (KNP 에서는 0)
    base = int(live[0]) - row0                    # 표의 행 t = 기록의 base + t 번째 행
    last = int(live[-1]) - base                   # 기록에 든 표의 마지막 행
    use = [m for m in range(settle, periods)
           if start + m * period >= row0 and start + (m + 1) * period - 1 <= last]
    if len(use) < 4:
        raise ValueError(f"평균할 주기가 모자랍니다 ({len(use)}개). 기록이 재생 도중에 끊겼습니다.")
    t0, t1 = start + use[0] * period, start + (use[-1] + 1) * period
    block = trace[base + t0:base + t1]
    shape = (len(use), period)
    command = block["command"].astype(np.float64).reshape(shape)
    spec_c = np.fft.rfft(command.mean(axis=0))
    floor = np.max(np.abs(spec_c[bins]))
    if not floor > 0 or np.min(np.abs(spec_c[bins])) < 1e-3 * floor:
        raise ValueError("기록의 command 열에 시험음이 없습니다 (보드가 스피커로 내지 않았습니다).")
    m = len(use)
    # 들뜬 대역의 배음이 떨어지는 자리 (들뜨지 않은 격자점): 되풀이되는 성분이 있으면 스피커가 찌그러진 것이다
    idle = np.arange(bins[-1] + 1, min(3 * bins[-1], period // 2 - 1) + 1)

    def respond(name):
        mic = block[name].astype(np.float64).reshape(shape)
        mean = mic.mean(axis=0)
        each = np.fft.rfft(mic, axis=1)
        total = each.mean(axis=0)
        scatter = np.sum(np.abs(each - total) ** 2, axis=0) / (m - 1)       # 주기 하나의 잡음 분산
        g = np.zeros(period // 2 + 1, dtype=complex)
        g[bins] = total[bins] / spec_c[bins]
        snr = np.full(period // 2 + 1, -np.inf)
        snr[bins] = 10 * np.log10(np.maximum(np.abs(total[bins]) ** 2, 1e-30)
                                  / np.maximum(scatter[bins] / m, 1e-30))
        excited = float(np.sum(np.abs(total[bins]) ** 2))
        repeated = float(np.sum(np.abs(total[idle]) ** 2 - scatter[idle] / m)) if len(idle) else 0.0
        distortion = float(10 * np.log10(max(repeated, 1e-12 * excited) / max(excited, 1e-30)))
        noise = float(np.sqrt(np.sum((mic - mean) ** 2) / ((m - 1) * period)))
        return g, snr, _rms(mean - mean.mean()), noise, distortion, int(np.max(np.abs(block[name].astype(np.int32))))

    g_error, snr_error, error_rms, noise_error, distortion_error, error_peak = respond("error")
    g_ref, snr_ref, ref_rms, noise_ref, distortion_ref, ref_peak = respond("reference")
    # 기록의 command 가 약속대로인가: 표를 다시 만들어 D(k + 0.375) 와 견준다
    check = float("nan")
    try:
        table, again = make_probe(**info["requested"])
        if again["start"] == start and again["periods"] == periods:
            drive = table[:, 2].astype(np.float64)
            t = np.arange(t0, t1)
            expected = drive[t] + COMMAND_OFFSET * (drive[t + 1] - drive[t])
            check = _db(_rms(command.reshape(-1) - expected) / _rms(expected))
    except (KeyError, TypeError, ValueError):
        pass
    return dict(freq=np.fft.rfftfreq(period, 1 / RATE), bins=bins, g_error=g_error, g_ref=g_ref,
                snr_error=snr_error, snr_ref=snr_ref, periods_used=m,
                command_rms=_rms(command.mean(axis=0)), error_rms=error_rms, ref_rms=ref_rms,
                noise_error_rms=noise_error, noise_ref_rms=noise_ref,
                # 아래는 명세에 없는 곁 값 (확인용)
                rate=RATE, command_peak=int(np.max(np.abs(block["command"].astype(np.int32)))),
                error_peak=error_peak, ref_peak=ref_peak,
                distortion_error_db=distortion_error, distortion_ref_db=distortion_ref,
                command_check_db=check, index_fraction=float(first - row0), first_row=row0)


def table_path(fit, exact=False):
    """표의 q 열(errorCorrection)을 만들 때 쓰는 경로 T_error (복소 2049개).
    drive 행 -> '위치 r 에서 보드의 맞춤(Adapt)이 볼 스피커 몫'. 기록에서 구한 G_error 보다 0.375행 늦다:
    T_error = G_error * exp(-2j*pi*f*0.375/rate).
    exact=True 는 확인용이다 (표를 만들 때는 쓰지 않는다). 보드는 표의 행 사이를 직선으로 이어 내고 마이크는
    네 프레임을 평균하므로, 표의 값 기준으로는 높은 쪽이 조금 작게 닿는다: sinc(f/rate)^2 * |네 프레임 평균의 응답|
    (350 Hz 에서 0.4 %, 700 Hz 에서 1.4 %, 1500 Hz 에서 6 % 작다. 위상은 같다). 위치가 정확히 행 위에 있을 때는
    이 식이 맞고, 행 사이에 있을 때는 보드가 q 를 직선으로 이어 읽으면서 같은 만큼 작아지므로 기본 식이 더 맞다."""
    freq = np.asarray(fit["freq"], dtype=float)
    rate = float(fit.get("rate", RATE))
    path = np.asarray(fit["g_error"]) * np.exp(-2j * np.pi * freq * TABLE_OFFSET / rate)
    if exact:
        x = np.pi * freq / (4 * rate)                                  # native 한 프레임의 위상의 절반
        box = np.where(x > 0, np.sin(4 * x) / (4 * np.sin(np.where(x > 0, x, 1.0))), 1.0)
        path = path * np.sinc(freq / rate) ** 2 * np.abs(box)
    return path


def j4_taps(fit):
    """J4 로 새는 몫의 탭 (보드의 J4Feedback 이 쓰는 것): irfft(g_ref, 4096)[24:768].
    반환 (744개 float32, 자름 오차 비율). 오차 = |FFT(자른 것) - g_ref| / |g_ref| (150~900 Hz 의 들뜬 격자점에서, 벡터의 크기)."""
    g_ref = np.asarray(fit["g_ref"])
    impulse = np.fft.irfft(g_ref, N_FFT)
    taps = impulse[TAP_FIRST:TAP_END].astype(np.float32)
    kept = np.zeros(N_FFT)
    kept[TAP_FIRST:TAP_END] = taps
    freq = np.asarray(fit["freq"], dtype=float)
    bins = np.asarray(fit["bins"], dtype=int)
    inside = bins[(freq[bins] >= J4_BAND[0]) & (freq[bins] <= J4_BAND[1])]
    if not len(inside):
        raise ValueError("150~900 Hz 에 들뜬 격자점이 없습니다.")
    error = np.linalg.norm(np.fft.rfft(kept)[inside] - g_ref[inside]) / max(np.linalg.norm(g_ref[inside]), 1e-30)
    return taps, float(error)


def band_table(fit, bands=BANDS):
    """대역별 |G_error|, |G_ref| (들뜬 격자점의 RMS) 와 SNR (중앙값, dB)."""
    freq = np.asarray(fit["freq"], dtype=float)
    bins = np.asarray(fit["bins"], dtype=int)
    rows = []
    for lo, hi in bands:
        k = bins[(freq[bins] >= lo) & (freq[bins] < hi)]
        if not len(k):
            rows.append(dict(lo=lo, hi=hi, bins=0))
            continue
        ge, gr = _rms(fit["g_error"][k]), _rms(fit["g_ref"][k])
        rows.append(dict(lo=lo, hi=hi, bins=int(len(k)), g_error=float(f"{ge:.6g}"), g_error_db=round(_db(ge), 2),
                         g_ref=float(f"{gr:.6g}"), g_ref_db=round(_db(gr), 2),
                         snr_error_db=round(float(np.median(fit["snr_error"][k])), 2),
                         snr_ref_db=round(float(np.median(fit["snr_ref"][k])), 2)))
    return rows


def cancel_snr(fit, band=CANCEL_BAND):
    """상쇄 대역(160~700 Hz)의 SNR 중앙값 (dB): (대상 마이크, 기준 마이크)."""
    freq = np.asarray(fit["freq"], dtype=float)
    bins = np.asarray(fit["bins"], dtype=int)
    k = bins[(freq[bins] >= band[0]) & (freq[bins] <= band[1])]
    if not len(k):
        return float("-inf"), float("-inf")
    return float(np.median(fit["snr_error"][k])), float(np.median(fit["snr_ref"][k]))


def problems(fit):
    """측정을 그대로 쓰면 안 되는 까닭들 (없으면 빈 목록)."""
    out = []
    snr_error, snr_ref = cancel_snr(fit)
    if not snr_error >= MIN_SNR_DB:
        out.append(f"SNR 이 낮다 ({CANCEL_BAND[0]:g}~{CANCEL_BAND[1]:g} Hz 중앙값: 대상 {snr_error:.1f} dB, 기준 {snr_ref:.1f} dB, "
                   f"대상이 {MIN_SNR_DB:g} dB 는 넘어야 한다). 앰프가 켜져 있나, 스피커가 연결됐나, 주변이 조용했나 확인한다.")
    if max(int(fit.get("error_peak", 0)), int(fit.get("ref_peak", 0))) >= 30000:
        out.append("마이크 입력이 한계(32767)에 닿았다. 앰프 볼륨이나 --peak 을 낮추고 다시 잰다.")
    check = float(fit.get("command_check_db", float("nan")))
    if np.isfinite(check) and check > -40:
        out.append(f"기록의 command 가 표와 다르다 ({check:.1f} dB). 열린 고리의 시간 약속(0.375행)이 펌웨어와 다르다.")
    if abs(float(fit.get("index_fraction", 0.0))) > 1e-6 or int(fit.get("first_row", 0)) != 0:
        out.append(f"기록의 첫 위치가 약속(0.75행)과 다르다 (첫 행 {int(fit.get('first_row', 0))}, 차이 {float(fit.get('index_fraction', 0.0)):.3f}행).")
    worst = max(float(fit.get("distortion_error_db", -120)), float(fit.get("distortion_ref_db", -120)))
    if worst > MAX_DISTORTION_DB:
        out.append(f"스피커 소리가 찌그러진다 (배음 {worst:.1f} dB, {MAX_DISTORTION_DB:g} dB 아래여야 한다). "
                   "앰프 볼륨이나 --peak 을 낮추고 다시 잰다.")
    return out


def summary(fit):
    """요약 글줄들: 대역별 |G_error|, |G_ref|, SNR 과 확인 값."""
    error = f"J{fit['error_channel']}" if "error_channel" in fit else "대상 마이크"
    ref = f"J{fit['ref_channel']}" if "ref_channel" in fit else "기준 마이크"
    lines = [f"스피커 경로 · 주기 {int(fit['periods_used'])}개 평균 · 시험음 RMS {float(fit['command_rms']):.0f}",
             f"  {error} (대상) 에 닿은 시험음 RMS {float(fit['error_rms']):.1f}, 그 밖의 소리 RMS {float(fit['noise_error_rms']):.1f}"
             f" · {ref} (기준) 시험음 RMS {float(fit['ref_rms']):.1f}, 그 밖 {float(fit['noise_ref_rms']):.1f}  (ADC 값)",
             f"  {'대역':>12}   {'|G| ' + error:>20}   {'|G| ' + ref:>20}   SNR {error} / {ref}"]
    for row in band_table(fit):
        if not row["bins"]:
            lines.append(f"  {row['lo']:5g}~{row['hi']:<5g}Hz   (재지 않은 대역)")
            continue
        lines.append(f"  {row['lo']:5g}~{row['hi']:<5g}Hz   {row['g_error']:9.5f} ({row['g_error_db']:+6.1f} dB)   "
                     f"{row['g_ref']:9.5f} ({row['g_ref_db']:+6.1f} dB)   {row['snr_error_db']:5.1f} / {row['snr_ref_db']:5.1f} dB")
    try:
        _, cut = j4_taps(fit)
        lines.append(f"  J4 탭 {TAP_END - TAP_FIRST}개로 자른 오차 ({J4_BAND[0]:g}~{J4_BAND[1]:g} Hz) {100 * cut:.1f} %")
    except ValueError:
        pass
    check = float(fit.get("command_check_db", float("nan")))
    if np.isfinite(check):
        lines.append(f"  기록의 command 와 표 D(k+0.375) 의 차이 {check:.1f} dB (열린 고리 시간 약속 확인. -40 dB 아래면 맞다)")
    if "distortion_error_db" in fit:
        lines.append(f"  들뜨지 않은 대역의 배음: {error} {float(fit['distortion_error_db']):.1f} dB, "
                     f"{ref} {float(fit['distortion_ref_db']):.1f} dB (시험음 대비. 스피커가 찌그러지는 정도)")
    snr_error, snr_ref = cancel_snr(fit)
    if snr_error >= MIN_SNR_DB > snr_ref:
        lines.append(f"  [참고] 기준 마이크 쪽 SNR 이 낮다 ({CANCEL_BAND[0]:g}~{CANCEL_BAND[1]:g} Hz 중앙값 {snr_ref:.1f} dB). "
                     "스피커 소리가 거기에 약하게 닿는다는 뜻이면 괜찮다 (J4 로 새는 몫이 작다).")
    lines.extend("  [경고] " + text for text in problems(fit))
    return lines


def compare(new, old, bands=BANDS):
    """두 측정을 견준다 (new 가 지금, old 가 앞선 것). 반환 (글줄들, 값 dict).
    대역마다: 크기 비 (dB), 위상 차 (도), 모양 차이 (%: 복소수 하나를 곱해 맞춘 뒤에 남는 차이. 0 = 같은 모양),
    그리고 두 측정의 잡음만으로 생기는 모양 차이 (SNR 에서 셈한 값). 두 측정 모두 SNR 10 dB 이상인 격자점만 쓴다.
    볼륨만 바뀌었으면 크기 비가 대역마다 같고 모양 차이가 잡음 수준이다. 자리가 바뀌었으면 모양이 달라진다."""
    freq = np.asarray(new["freq"], dtype=float)
    common = np.intersect1d(np.asarray(new["bins"], dtype=int), np.asarray(old["bins"], dtype=int))
    lines, values = [], {}
    for key, snr, label in (("g_error", "snr_error", "대상"), ("g_ref", "snr_ref", "기준")):
        name = label
        channel = "error_channel" if key == "g_error" else "ref_channel"
        if channel in new:
            name = f"J{new[channel]} ({label})"
            if channel in old and old[channel] != new[channel]:
                name += f" · 앞선 측정은 J{old[channel]} 이다"
        good = common[(np.asarray(new[snr])[common] >= 10) & (np.asarray(old[snr])[common] >= 10)]
        lines.append(f"앞선 측정과 견줌 · {name}")
        lines.append(f"  {'대역':>12}   크기 비     위상 차   모양 차이 (잡음만으로)")
        rows = []
        for lo, hi in bands:
            k = good[(freq[good] >= lo) & (freq[good] < hi)]
            if len(k) < 3:
                lines.append(f"  {lo:5g}~{hi:<5g}Hz   (견줄 격자점이 모자란다)")
                continue
            a, b = np.asarray(new[key])[k], np.asarray(old[key])[k]
            inner = np.vdot(b, a)                                   # Σ conj(old) * new
            ratio = _db(np.linalg.norm(a) / max(np.linalg.norm(b), 1e-30))
            shape = float(np.sqrt(max(0.0, 1 - abs(inner) ** 2 / max(np.vdot(a, a).real * np.vdot(b, b).real, 1e-60))))
            noise = float(np.sqrt(np.sum(np.abs(a) ** 2 / 10 ** (np.asarray(new[snr])[k] / 10)) / np.vdot(a, a).real
                                  + np.sum(np.abs(b) ** 2 / 10 ** (np.asarray(old[snr])[k] / 10)) / np.vdot(b, b).real))
            rows.append(dict(lo=lo, hi=hi, ratio_db=round(ratio, 2), phase_deg=round(float(np.degrees(np.angle(inner))), 1),
                             shape=round(shape, 4), noise_shape=round(noise, 4)))
            lines.append(f"  {lo:5g}~{hi:<5g}Hz   {ratio:+6.1f} dB   {int(round(rows[-1]['phase_deg'])):+5d}°   {100 * shape:5.0f} %   "
                         f"({100 * noise:.0f} %)")
        values[key] = rows
        if rows:
            ratios = np.array([r["ratio_db"] for r in rows])
            shapes = np.array([r["shape"] for r in rows])
            middle = float(np.median(ratios))
            if np.median(shapes) < max(0.3, 2 * float(np.median([r["noise_shape"] for r in rows]))):
                if abs(middle) < 0.5:
                    verdict = "앞선 측정과 같다: 자리도 볼륨도 그대로다"
                else:
                    verdict = "모양은 거의 같다: 자리는 그대로이고 볼륨만 바뀌었다"
            else:
                verdict = "모양이 다르다: 스피커나 마이크의 자리(또는 둘레의 물건)가 바뀌었다"
            lines.append(f"  => 크기 {10 ** (middle / 20):.2f} 배 ({middle:+.1f} dB, 대역별 {ratios.min():+.1f} ~ {ratios.max():+.1f} dB) · "
                         f"모양 차이 중앙값 {100 * float(np.median(shapes)):.0f} % · {verdict}")
    return lines, values


# ---------------------------------------------------------------- 저장 / 읽기

def _npz(path):
    path = Path(path)
    return path if path.suffix == ".npz" else path.with_name(path.name + ".npz")


def save(path, fit, info, meta, trace=None):
    """측정을 저장한다: <path>.npz (배열과 값) 와 같은 이름의 .json (요약).
    meta 는 measure 가 돌려준 곁 정보다: ref, error (마이크 채널 1~4. ref_channel, error_channel 이라는 이름도 받는다)
    와 stamp (없으면 지금 시각) 를 쓴다. trace 를 주면 원본 기록도 <path>.trace 로 남긴다
    (KT 와 같은 12바이트 행. 나중에 다시 맞춰 볼 수 있다). 반환: npz 경로."""
    path = _npz(path)
    stamp = str(meta.get("stamp") or datetime.now().strftime("%Y%m%d_%H%M%S"))
    channels = {}
    for short in ("ref", "error"):
        value = meta.get(short + "_channel", meta.get(short))
        if value is None or int(value) not in range(1, 5):
            raise ValueError(f"곁 정보에 마이크 채널이 없습니다 ({short}).")
        channels[short] = int(value)
    arrays = dict(freq=np.asarray(fit["freq"], dtype=np.float64), bins=np.asarray(fit["bins"], dtype=np.int32),
                  g_error=np.asarray(fit["g_error"], dtype=np.complex128), g_ref=np.asarray(fit["g_ref"], dtype=np.complex128),
                  snr_error=np.asarray(fit["snr_error"], dtype=np.float64), snr_ref=np.asarray(fit["snr_ref"], dtype=np.float64),
                  periods_used=int(fit["periods_used"]), command_rms=float(fit["command_rms"]),
                  error_rms=float(fit["error_rms"]), ref_rms=float(fit["ref_rms"]),
                  noise_error_rms=float(fit["noise_error_rms"]), noise_ref_rms=float(fit["noise_ref_rms"]),
                  rate=RATE, native_fs=NATIVE_FS, n_fft=N_FFT,
                  ref_channel=channels["ref"], error_channel=channels["error"],
                  probe_peak=int(info["peak"]), probe_lo=float(info["lo"]), probe_hi=float(info["hi"]), stamp=stamp,
                  probe_rms=float(info["rms"]), probe_crest=float(info["crest"]), probe_seconds=float(info["seconds"]),
                  probe_periods=int(info["periods"]))
    for key in ("command_peak", "error_peak", "ref_peak", "first_row"):
        if key in fit:
            arrays[key] = int(fit[key])
    for key in ("distortion_error_db", "distortion_ref_db", "command_check_db", "index_fraction"):
        if key in fit:
            arrays[key] = float(fit[key])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
    os.replace(temporary, path)
    report = dict(stamp=stamp, file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  native_fs=NATIVE_FS, rate=RATE, n_fft=N_FFT,
                  ref_channel=channels["ref"], error_channel=channels["error"],
                  probe=dict(peak=int(info["peak"]), lo=float(info["lo"]), hi=float(info["hi"]), bins=len(info["bins"]),
                             rms=float(info["rms"]), crest=float(info["crest"]), seconds=float(info["seconds"]),
                             periods=int(info["periods"])),
                  periods_used=int(fit["periods_used"]),
                  rms=dict(command=round(float(fit["command_rms"]), 2), error=round(float(fit["error_rms"]), 2),
                           ref=round(float(fit["ref_rms"]), 2), noise_error=round(float(fit["noise_error_rms"]), 2),
                           noise_ref=round(float(fit["noise_ref_rms"]), 2)),
                  bands=band_table(fit),
                  cancel_band_snr_db=dict(zip(("error", "ref"), (round(v, 2) for v in cancel_snr(fit)))),
                  j4_taps=dict(first=TAP_FIRST, end=TAP_END, truncation_error=round(j4_taps(fit)[1], 5)),
                  checks={key: (round(float(fit[key]), 3) if np.isfinite(float(fit[key])) else None)
                          for key in ("command_check_db", "index_fraction", "distortion_error_db", "distortion_ref_db",
                                      "command_peak", "error_peak", "ref_peak") if key in fit},
                  warnings=problems(fit),
                  board={key: meta[key] for key in ("port", "rows", "crc32", "play_seconds", "kt", "trace_sha256")
                         if key in meta},
                  note="Speaker path measured with an open-loop multisine (KNP). g_error / g_ref: command row -> mic row "
                       "(both averaged over native frames 4k..4k+3). Valid only for this layout and this amplifier volume.")
    if trace is not None:
        raw = np.asarray(trace, dtype=TRACE).tobytes()
        path.with_suffix(".trace").write_bytes(raw)
        report["trace"] = dict(file=path.with_suffix(".trace").name, rows=len(trace), sha256=hashlib.sha256(raw).hexdigest())
    path.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def load(path):
    """저장한 측정을 읽는다. 반환 dict: fit 의 배열과 값 + rate, native_fs, n_fft, ref_channel, error_channel,
    probe_peak, probe_lo, probe_hi, stamp + 파일 정보 (path, file, sha256). table_path / j4_taps / summary 에 그대로 준다."""
    path = Path(path)
    raw = path.read_bytes()
    with np.load(path, allow_pickle=False) as z:
        out = {key: (z[key].item() if z[key].ndim == 0 else z[key]) for key in z.files}
    needed = ("freq", "bins", "g_error", "g_ref", "snr_error", "snr_ref", "rate", "native_fs", "n_fft",
              "ref_channel", "error_channel", "stamp")
    missing = [key for key in needed if key not in out]
    if missing:
        raise ValueError(f"{path.name} 은 스피커 경로 측정 파일이 아닙니다 (없는 값: {', '.join(missing)}).")
    size = N_FFT // 2 + 1
    if (out["n_fft"] != N_FFT or abs(out["rate"] - RATE) > 1e-6
            or any(len(out[key]) != size for key in ("freq", "g_error", "g_ref", "snr_error", "snr_ref"))):
        raise ValueError(f"{path.name} 의 주파수 격자가 다릅니다 ({N_FFT}행, {RATE} Hz 가 아닙니다).")
    out.update(path=str(path.resolve()), file=path.name, sha256=hashlib.sha256(raw).hexdigest())
    return out


# ---------------------------------------------------------------- 보드 없이 하는 확인

def _apply_response(x, spec):
    """주파수 응답을 지연 없이 곱한다 (make_takes_asset.apply_response 와 같은 계산)."""
    impulse = np.fft.fftshift(np.fft.irfft(spec, N_FFT))
    return signal.oaconvolve(x, impulse)[N_FFT // 2:N_FFT // 2 + len(x)]


def simulate_trace(table, h_error, h_ref, noise_error=0.0, noise_ref=0.0, seed=1, tail_seconds=TAIL_SECONDS,
                   detail=False):
    """보드 없이 KNP 기록을 만든다. native 속도(52 kHz)로 보드의 순서를 그대로 따른다:
    프레임 f 의 출력 = lrint(D(f/4) * 램프) 를 ±4096 에서 자른 것, 마이크 = 출력에 h (native 충격 응답)를 건 것 + 잡음,
    기록의 한 행 = 프레임 [4k .. 4k+3] 의 합을 4 로 나눈 정수 (0 쪽으로 버림), index = 256k + 192.
    h_error / h_ref: 스피커 출력 -> 그 마이크 (프레임 단위. 보드의 출력 지연 96프레임도 이 안에 넣는다).
    noise_*: 숫자면 그 표준편차의 백색 잡음, 배열이면 그 값을 그대로 더한다 (녹음에서 떼어 낸 잡음. 모자라면 되풀이한다).
    detail 이면 native 배열도 돌려준다 (출력, 잡음 없는 스피커 몫)."""
    drive = np.asarray(table)[:, 2].astype(np.float32)
    count = len(drive)
    play = 4 * (count - 1)                                    # 위치 p = f/4 가 count-1 보다 작은 프레임 수
    tail = int(tail_seconds * NATIVE_FS) // 4 * 4
    f = np.arange(play)
    i = f >> 2
    value = drive[i] + (f & 3).astype(np.float32) * np.float32(0.25) * (drive[i + 1] - drive[i])
    gain = np.minimum(32768, 256 * (f + 1)).astype(np.float32)             # 프레임마다 256 씩 오른다
    out = np.zeros(play + tail)
    out[:play] = np.clip(np.rint(value * (gain * np.float32(1 / 32768))), -4096, 4096)
    fade = np.maximum(0, 32768 - 256 * (np.arange(tail) + 1)).astype(np.float32)
    out[play:] = np.clip(np.rint(value[-1] * (fade * np.float32(1 / 32768))), -4096, 4096)
    rng = np.random.default_rng(seed)
    clean, mics = [], []
    for h, sigma in ((h_ref, noise_ref), (h_error, noise_error)):
        speaker = signal.oaconvolve(out, np.asarray(h, dtype=np.float64))[:len(out)]
        if np.ndim(sigma):
            noisy = speaker + np.resize(np.asarray(sigma, dtype=np.float64), len(out))
        else:
            noisy = speaker + rng.normal(0.0, sigma, len(out)) if sigma else speaker
        clean.append(speaker)
        mics.append(np.clip(np.rint(noisy), -32768, 32767))

    def box(x):                                               # C 의 정수 나눗셈: 0 쪽으로 버린다
        return np.fix(x.reshape(-1, 4).sum(axis=1) / 4)

    rows = np.zeros(len(out) // 4, dtype=TRACE)
    rows["reference"], rows["error"], rows["command"] = box(mics[0]), box(mics[1]), box(out)
    k = np.arange(len(rows))
    rows["gate"] = np.clip(play - 4 * k, 0, 4)
    rows["index"] = np.where(4 * k + 3 < play, 256 * k + 192, -1)
    if detail:
        return rows, dict(out=out, speaker_ref=clean[0], speaker_error=clean[1])
    return rows


def _test_path(seed, delay, length, level):
    """시험용 native 충격 응답: delay 프레임 뒤에 시작해 length 프레임 동안 잦아드는 울림 (스피커처럼 낮은 쪽이 약하다)."""
    rng = np.random.default_rng(seed)
    n = np.arange(length)
    body = rng.normal(0, 1, length) * np.exp(-n / (length / 5.0))
    body[0] += 6.0                                            # 곧바로 닿는 소리
    body = signal.sosfilt(signal.butter(2, [200, 5000], btype="bandpass", fs=NATIVE_FS, output="sos"), body)
    body *= np.minimum(1.0, (length - n) / (0.1 * length))    # 끝을 0 으로 내린다
    h = np.zeros(delay + length)
    h[delay:] = body
    return h * level / np.max(np.abs(np.fft.rfft(h, 32768)))


def _truth(h, freq):
    """native 충격 응답의 주파수 응답을 freq (Hz) 에서 구한다."""
    n = np.arange(len(h))
    return np.exp(-2j * np.pi * np.outer(freq, n) / NATIVE_FS) @ h


def selftest(show=print):
    """보드 없이 하는 확인. 알고 있는 경로(지연 24행 이상, 길이 600행쯤)로 native 속도의 가짜 기록을 만들어
    fit 이 그 경로를 되찾는지, 시간 약속(0.375행)과 SNR 이 맞는지 본다. 모두 맞으면 True."""
    table, info = make_probe()
    bins = np.asarray(info["bins"])
    freq = np.fft.rfftfreq(N_FFT, 1 / RATE)
    h_error = _test_path(11, DELAY + 40, 2400, 0.9)
    h_ref = _test_path(12, DELAY + 12, 2400, 2.0)
    truth_error, truth_ref = _truth(h_error, freq[bins]), _truth(h_ref, freq[bins])
    ok = True

    def judge(text, value, limit):
        nonlocal ok
        good = value <= limit
        ok = ok and good
        show(f"  {'맞음' if good else '틀림'}  {text} {value:.1f} dB (기준 {limit:g} dB 아래)")

    show(f"시험음 {info['rows']}행 ({info['seconds']:.2f}초), 사인 {len(bins)}개 {freq[bins[0]]:.1f}~{freq[bins[-1]]:.1f} Hz, "
         f"최대 {info['peak']}, RMS {info['rms']:.0f}, 파고율 {info['crest']:.2f}")
    trace, native = simulate_trace(table, h_error, h_ref, detail=True)
    result = fit(trace, info)
    show("1. 잡음 없는 기록 (native 52 kHz 로 만든 것)")
    judge("fit 이 되찾은 대상 경로의 오차", _db(np.linalg.norm(result["g_error"][bins] - truth_error) / np.linalg.norm(truth_error)), -40)
    judge("fit 이 되찾은 기준 경로의 오차", _db(np.linalg.norm(result["g_ref"][bins] - truth_ref) / np.linalg.norm(truth_ref)), -40)
    judge("기록의 command 와 D(k+0.375) 의 차이", result["command_check_db"], -40)
    # 보드 상자: 프레임 4k 에서 [4k-3 .. 4k] 의 평균. 표의 q = apply(T_error, drive) 가 그것과 같아야 한다.
    used = np.arange(info["start"] + SETTLE_PERIODS * N_FFT, info["start"] + info["periods"] * N_FFT)
    drive = table[:, 2].astype(np.float64)

    def board_box(x):
        return np.r_[0.0, x[1:4 * (len(x) // 4 - 1) + 1].reshape(-1, 4).mean(axis=1)]

    seen = board_box(native["speaker_error"])[:len(drive)]
    low = signal.butter(6, CANCEL_BAND[1], btype="lowpass", fs=RATE, output="sos")

    def gap(spec, sos=None):                                  # 표로 계산한 q 와 보드 상자가 본 것의 차이 (dB)
        q = _apply_response(drive, spec)
        if sos is None:
            return _db(_rms((q - seen)[used]) / _rms(seen[used]))
        return _db(_rms(signal.sosfiltfilt(sos, q - seen)[used]) / _rms(signal.sosfiltfilt(sos, seen)[used]))

    judge(f"표의 q (T_error = G·exp(-j2πf·0.375/rate)) 와 보드 상자가 본 스피커 몫의 차이, {CANCEL_BAND[1]:g} Hz 아래",
          gap(table_path(result), low), -35)
    show(f"        (0.375행을 넣지 않으면 {gap(result['g_error'], low):.1f} dB, 0.75행을 넣으면 "
         f"{gap(result['g_error'] * np.exp(-2j * np.pi * freq * 0.75 / RATE), low):.1f} dB)")
    show(f"        (시험음 전 대역 100~1500 Hz 로는 {gap(table_path(result)):.1f} dB: 높은 쪽에서 크기가 6 % 까지 다르다)")
    judge("크기까지 맞춘 식 (table_path(exact=True)) 의 차이, 전 대역", gap(table_path(result, exact=True)), -40)
    taps, cut = j4_taps(result)
    held = board_box(native["out"])                           # J4Feedback 이 쌓는 출력 (보드 상자)
    spill = board_box(native["speaker_ref"])
    predicted = signal.oaconvolve(held, np.r_[np.zeros(TAP_FIRST), taps])[:len(held)]
    band = signal.butter(4, J4_BAND, btype="bandpass", fs=RATE, output="sos")
    left = signal.sosfiltfilt(band, spill - predicted)[used]
    whole = signal.sosfiltfilt(band, spill)[used]
    judge(f"J4 탭 744개가 지우고 남긴 몫 (150~900 Hz. 자름 오차 {100 * cut:.1f} %)", _db(_rms(left) / _rms(whole)), -20)
    show("2. 잡음을 넣은 기록 (프레임마다 백색 잡음)")
    sigma = 400.0
    noisy = fit(simulate_trace(table, h_error, h_ref, noise_error=sigma, noise_ref=sigma, seed=5), info)
    # 행의 잡음 분산 = sigma^2 / 4, 주기 FFT 의 격자점마다 4096 배, 평균한 주기 수로 나눈다
    spec_c = np.abs(np.fft.rfft(trace["command"][used[:N_FFT]].astype(float)))[bins]
    expected = 10 * np.log10((np.abs(truth_error) * spec_c) ** 2 / (N_FFT * sigma ** 2 / 4 / noisy["periods_used"]))
    offset = float(np.median(noisy["snr_error"][bins] - expected))
    good = abs(offset) < 1.0
    ok = ok and good
    show(f"  {'맞음' if good else '틀림'}  SNR: fit {np.median(noisy['snr_error'][bins]):.1f} dB, 계산 {np.median(expected):.1f} dB "
         f"(차이 {offset:+.2f} dB, 기준 ±1 dB)")
    actual = _db(np.linalg.norm(noisy["g_error"][bins] - truth_error) / np.linalg.norm(truth_error))
    told = -10 * np.log10(np.sum(np.abs(truth_error) ** 2) / np.sum(np.abs(truth_error) ** 2 / 10 ** (noisy["snr_error"][bins] / 10)))
    good = abs(actual - told) < 1.5
    ok = ok and good
    show(f"  {'맞음' if good else '틀림'}  경로의 실제 오차 {actual:.1f} dB, SNR 이 말하는 오차 {told:.1f} dB (기준 ±1.5 dB)")
    show("모두 맞다." if ok else "맞지 않는 항목이 있다.")
    return ok


# ---------------------------------------------------------------- 명령

def main(argv=None):
    ap = argparse.ArgumentParser(description="스피커 경로 재기 (낮은 대역이 센 시험음 + 보드의 열린 고리 기록)")
    ap.add_argument("--port", default="COM6")
    ap.add_argument("--ref", type=int, default=4, help="기준 마이크 (보드가 재생 위치를 찾는 채널)")
    ap.add_argument("--error", type=int, default=2, help="대상 마이크 (줄이려는 자리)")
    ap.add_argument("--peak", type=int, default=3000, help=f"시험음의 최댓값 (DAC 값, {DRIVE_LIMIT} 까지)")
    ap.add_argument("--lo", type=float, default=100.0, help="시험음의 아래쪽 끝 (Hz)")
    ap.add_argument("--hi", type=float, default=1500.0, help="시험음의 위쪽 끝 (Hz)")
    ap.add_argument("--seconds", type=float, default=14.0, help="시험음의 길이 (초, 17 까지)")
    ap.add_argument("--out", default=str(FOLDER / "speaker_path.npz"), help="저장할 이름 (.npz, 같은 이름의 .json / .trace)")
    ap.add_argument("--compare", metavar="이전.npz", help="앞선 측정과 견준다 (주지 않으면 --out 에 있던 것과 견준다)")
    ap.add_argument("--show", metavar="npz", help="저장한 측정의 요약만 다시 찍는다 (보드를 쓰지 않는다)")
    ap.add_argument("--selftest", action="store_true", help="보드 없이 합성 기록으로 계산을 확인한다")
    ap.add_argument("--no-prompt", action="store_true", help="Enter 를 기다리지 않는다")
    a = ap.parse_args(argv)
    if a.selftest:
        return 0 if selftest() else 1
    if a.show:
        current = load(a.show)
        print(f"{current['file']} · {current['stamp']}")
        print("\n".join(summary(current)))
        if a.compare:
            print("\n".join(compare(current, load(a.compare))[0]))
        return 0
    table, info = make_probe(a.peak, a.lo, a.hi, a.seconds)
    out = _npz(a.out)
    before = None
    earlier = Path(a.compare) if a.compare else (out if out.is_file() else None)
    if earlier is not None:
        try:
            before = load(earlier)          # 덮어쓰기 전에 읽어 둔다
        except (OSError, ValueError, KeyError) as exc:
            if a.compare:
                raise
            print(f"앞선 측정 {earlier.name} 을 읽지 못했다 ({exc}). 견주지 않는다.")
    print(f"시험음: {info['lo']:g}~{info['hi']:g} Hz 사인 {len(info['bins'])}개, 최대 {info['peak']}, RMS {info['rms']:.0f}, "
          f"{info['seconds']:.1f}초", flush=True)
    if not a.no_prompt:
        input(f"휴대폰 재생을 끄고 조용히 한 뒤 Enter (스피커에서 {info['seconds']:.0f}초 동안 시험음이 난다) ")
    trace, side = measure(a.port, table, info, a.ref, a.error)
    result = fit(trace, info)
    bad = problems(result)
    target = out
    if bad and out.is_file():
        # 쓸 수 없는 측정이 앞선 측정을 덮어쓰지 않게 다른 이름으로 남긴다
        target = out.with_name(f"{out.stem}_failed_{side['stamp']}.npz")
    path = save(target, result, info, side, trace)
    current = load(path)
    print(f"저장 {path.name} / .json / .trace  ({path.parent})")
    print("\n".join(summary(current)))
    if before is not None:
        print("\n".join(compare(current, before)[0]))
    if target != out:
        print(f"경고가 있어 앞선 측정 {out.name} 은 그대로 두었다. 이번 것은 {path.name} 에 있다.")
    return 2 if bad else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("측정을 중단했습니다.", file=sys.stderr)
        raise SystemExit(130)
    except (EOFError, OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"스피커 경로를 재지 못했습니다. {exc}", file=sys.stderr)
        raise SystemExit(1)
