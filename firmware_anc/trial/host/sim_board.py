"""보드의 알려진 음원 처리를 PC 에서 그대로 따라 하는 시뮬레이터
=====================================================================
[왜] 표(B_takes*.pcm)를 바꿀 때마다 보드에 올려 틀어 볼 수는 없다. 녹음(4채널 52 kHz)을 넣으면 보드가 그 재생에서
     무엇을 했을지 (위치를 언제 찾았나, 재생별 맞춤이 통과했나, 스피커로 무엇을 냈나) 와 대상 마이크에서
     얼마나 줄었을지를 낸다. 스피커가 낸 소리는 스피커 경로로 계산해 J4 와 대상 마이크에 더한다 (닫힌 고리):
     스피커 소리가 J4 로 새서 위치 찾기를 흔드는 것, 스피커가 낼 수 있는 한계(±3900)까지 같이 본다.

[옮긴 것] firmware_anc/src 의 C++ 을 한 줄씩 따라 옮겼다. 상수, 조건, 계산 순서가 같고 float 인 곳은 float32 로 계산한다.
       KnownSourceSync.h    push / update / coarseSearch / fineSearch / fitClock / health · muted
       J4Feedback.h         record / extract (필터 sos 는 J4Calibration.h 의 값을 읽는다)
       KnownSourceAdapt.h   observe / advance / solve / render, 규칙 0 (감소 0.6 dB) · 규칙 1 (투영 g 0.6)
       KnownSourcePlayer.h  push / update / sample (게인 램프, A/B 포락선, 절반 출력), sampleOpen (KNP)
       KnownSourceCapture.h record (KT 로 내려받는 기록과 같은 행)
       SoundTransport.inc   soundPublishFrame(마이크) 다음에 soundAudioStep(출력), 전경 루프의 update()
     마스킹 잡음(BandMask)은 옮기지 않았다: 스피커로는 상쇄 출력만 나간다 (KM <hp> -99 와 같다. hybrid=True 를 주면
     소리 없는 마스킹의 포락선만 돌려 기록의 256 자리를 찍는다).
     보드와 비트까지 같지는 않다: 보드의 컴파일러는 곱셈과 덧셈을 한 번에 계산(FMA)하기도 하고, update() 가 도는
     시각도 다르다 (아래 update_every).
     2026-11-24 저녁에 더한 것 (simulate 의 provisional / mask_early / tail_frames. 주지 않으면 그 전과 같은 결과다):
       KnownSourcePlayer.h  찾자마자 상쇄 (setProvisional: 여는 조건, 표의 drive -> 맞춘 drive 로 넘어가기, fitMode),
                            마스킹 먼저 (setMaskEarly), 꼬리 (setMaskTail)
       KnownSourceAdapt.h   observe 의 mode (표의 둘째 열을 빼고 모으기 / 모으지 않기), rejected
     2026-11-25 에 더한 것 (simulate 의 search_stagger. 주지 않으면 그 전과 같은 결과다):
       KnownSourceSync.h    엇갈려 찾기 (setSearchStagger: update() 가 표 전체를 훑는 시도를 한 번 걸러 4행 옮겨 뜬다)

[시간 약속] 프레임 f (52083 Hz), 행 k (네 프레임). 보드가 쓰는 마이크 표본은 [4k-3 .. 4k] 네 프레임의 평균이다 (보드 상자).
     스피커의 몫은 행 단위로 계산한다: Dg[k] = 프레임 [4k-3 .. 4k] 에 나간 출력의 평균,
       spill[k] = Σ_L h[L] * Dg[k-L]   (h = irfft(G, 4096). L >= 1 에서만 값이 있어야 한다)
     이고 그 값을 [4k-3 .. 4k] 네 프레임의 마이크 표본에 똑같이 더한다 (네 프레임의 합이 round(4 * spill) 이 되게 정수로 나눈다).
     G 는 speaker_path.npz 의 g_error / g_ref (기록 상자끼리의 응답. 보드 상자끼리도 같다) 이다.
     기록(trace)의 마이크 열만은 스피커 몫을 기록 상자 [4k .. 4k+3] 의 자리(0.75행 뒤)로 옮겨 다시 적는다
     (_record_box_mics): 그래야 command 열과 마이크 열 사이가 넣은 경로 그대로 나온다 (speaker_path.fit 으로 확인).

[전경 루프] 보드의 update() (위치 찾기 + 재생별 맞춤 계산) 는 전경 루프가 부른다. 여기서는 32프레임(한 블록)마다
     한 번 부른다고 친다 (update_every). 실제 보드는 맞춤을 계산하는 동안 한 번에 4 ms 쯤 걸린다: 2026-11-19 / 20 의
     기록 넷에서 표본을 다 모은 뒤 출력이 나오기까지 1.41~1.42초였다 (update_every=32 로는 0.19초, 224 로는 1.37초).
     출력이 언제 시작하는지까지 맞춰 보려면 update_every=224 를 준다. 줄어드는 dB 는 거의 같다.

[한계] 줄어드는 dB 는 '잰 스피커 경로가 정확하고, 스피커가 찌그러지지 않고, 방이 잴 때와 같다' 고 친 값이다.
     2026-11-19 의 표와 녹음으로 견줘 보면 위치를 찾는 시각, 맞춤의 확인 값(4.8 dB 대 실측 5.1 / 6.1 dB),
     스피커 출력(RMS 1525 대 1514)은 그날과 맞는다. J2 의 감소는 실측 두 번 가운데 한 번과는 맞고
     (음원 12.5~14.5초: 실측 +2.7 dB, 시뮬레이터 +2.2 dB), 다른 한 번은 700 Hz 위에서 실측이 5 dB 쯤 나빴다
     (그 가운데 1.2~1.7 dB 는 두 재생의 크기 차이다). 예상은 위쪽 한계로 읽는다.

실행 (firmware_anc/trial 에서):
    python host/sim_board.py --profile B_takes700.json --speaker speaker_path.npz --wav takes/B_20261123_191539_01.wav
    python host/sim_board.py --profile B_takes700.json --speaker speaker_path.npz --takes "takes/B_*.wav" --rule 1
    python host/sim_board.py --speaker speaker_path.npz --loo --cutoff 700     # 한 재생을 빼고 만든 표로 그 재생에 (정직한 예상)
함수로:
    import sim_board
    table, config = sim_board.load_profile("B_takes700.json")
    result = sim_board.simulate(x, table, taps=taps, h_ref=h_ref, h_err=h_err, rule=1)
    sim_board.reduction(result, 52083 / 4, [(160, 350), (350, 500), (500, 700)])
"""
import argparse
import glob
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
from numba import njit

HOST = Path(__file__).resolve().parent
FOLDER = HOST.parent
SOURCE = FOLDER.parent / "src"
NATIVE_FS = 52083
N_FFT = 4096                              # 경로의 격자 (13 kHz 에서 3.2 Hz 간격). 충격 응답의 길이도 같다
BANDS = [(160.0, 250.0), (250.0, 350.0), (350.0, 500.0), (500.0, 700.0), (700.0, 1300.0), (1300.0, 3000.0)]
# KT 로 내려받는 기록의 한 행 (compare_known_capture.TRACE 와 같다)
TRACE = np.dtype([("reference", "<i2"), ("error", "<i2"), ("command", "<i2"), ("gate", "<u2"), ("index", "<i4")])

# ---- C++ 의 상수 ---------------------------------------------------------------------------------------------
FIRST_TAP, TAP_END = 24, 768              # J4Calibration.h (default_taps() 가 파일의 값과 같은지 본다)
J4_TAPS = TAP_END - FIRST_TAP
COARSE_STEP, RING, MAX_OBS = 8, 4096, 12  # KnownSourceSync
TAP_COUNT, TRAINING, VALIDATION = 257, 26042, 5860      # KnownSourceAdapt
COLLECT, FIT, VALIDATE, RENDER, DONE, REJECTED = 0, 1, 2, 3, 4, 5
STAGES = ("collect", "fit", "validate", "render", "done", "rejected")
MASK_HOLD = NATIVE_FS * 3 // 10           # KnownSourcePlayer::maskHoldFrames
# 찾자마자 상쇄 (KO 의 flags bit 0, KnownSourcePlayer::setProvisional): 잠긴 채로 ARM_FRAMES (0.15초) 가 지나고 추적기의 상관이
# 0.85 이상이면 표의 drive 를 그대로 내기 시작한다. 맞춤이 준비되면 BLEND_STEP 씩 512프레임(9.8 ms)에 걸쳐 맞춘 drive 로 넘어간다.
# 맞춤 표본은 스피커가 SETTLE_FRAMES (0.2초) 동안 조용했거나 표의 drive 가 그만큼 그대로 나간 뒤의 것만 모은다.
ARM_FRAMES, SETTLE_FRAMES, BLEND_STEP = 7812, 10416, 64
RAW, SUBTRACT, SKIP = 0, 1, 2             # KnownSourceAdapt::observe 의 mode: 그대로 / 표의 둘째 열을 빼고 / 모으지 않는다
CAPTURE_SECONDS = 18                      # KnownSourceCapture::start
EVENT_LOCK, EVENT_UNLOCK, EVENT_COLLECTED, EVENT_STAGE, EVENT_RESTART, EVENT_MUTED = 1, 2, 3, 4, 5, 6
EVENT_NAMES = {EVENT_LOCK: "lock", EVENT_UNLOCK: "unlock", EVENT_COLLECTED: "collected", EVENT_STAGE: "stage",
               EVENT_RESTART: "restart", EVENT_MUTED: "muted"}

f4, f8, i8, u1 = np.float32, np.float64, np.int64, np.uint8
# float 상수 (C++ 의 .25f 같은 것). numba 는 파이썬 실수를 double 로 보므로 float32 로 따로 둔다.
F0, F1, F2, F3, F8, F10, F16 = f4(0), f4(1), f4(2), f4(3), f4(8), f4(10), f4(16)
FM1, FM2 = f4(-1), f4(-2)
F025, F0125, F012 = f4(.25), f4(.125), f4(.12)
F035, F28, F029 = f4(.35), f4(2.8), f4(.29)
F049, F062, F048, F008, F004 = f4(.49), f4(.62), f4(.48), f4(.08), f4(.04)
F24, F31, F07, F0001 = f4(2.4), f4(3.1), f4(.7), f4(.001)
F12, F06, F100 = f4(1.2), f4(.6), f4(100)
F64, F132, F512, F256, F32768 = f4(64), f4(132), f4(512), f4(256), f4(32768)
F_INV_32768 = f4(1) / f4(32768)
AB_RATE = f4(52083) / f4(4)               # crossoverEnvelope 의 rate (이 값은 보드에서도 상수다)
F6, F14, F001 = f4(6), f4(14), f4(.010)
F085 = f4(.85)                            # KnownSourcePlayer::armConfidence
F4 = f4(4)                                # KnownSourceSync::setHold 의 widen_ (확인이 끊긴 1초마다 넓히는 행 수)

SYNC = np.dtype([("band_spill", u1), ("active", i8), ("ready_samples", i8), ("rolling_n", i8), ("rolling_sum", i8),
                 ("ring_end", i8), ("last_attempt", i8), ("muted", u1), ("coarse_ready", i8), ("pending", u1),
                 ("observation_count", i8), ("bad_blocks", i8), ("health_n", i8),
                 ("h_sx", f4), ("h_sy", f4), ("h_xx", f4), ("h_yy", f4), ("h_xy", f4), ("h_n", f4),
                 ("previous_stamp", i8), ("previous_position", f4), ("count", i8), ("rate", i8),
                 # 2026-11-25: 엇갈려 찾기 (stagger_, searches_). scans: 시뮬레이터만 센다 (표 전체를 끝까지 훑은 횟수)
                 ("stagger", u1), ("searches", i8), ("scans", i8),
                 # 2026-11-30: 이어 가기 (hold_, badLimit_, widen_. setHold 가 정한다. 0 / 2 / 0 이면 지금까지와 같다)
                 ("hold", i8), ("bad_limit", i8), ("widen", f4)], align=True)
STATE = np.dtype([("valid", u1), ("stamp", i8), ("index", f4), ("speed", f4), ("quality", f4)], align=True)
FEED = np.dtype([("head", i8), ("sum", i8), ("count", i8)], align=True)
ADAPT = np.dtype([("state", i8), ("used", i8), ("cursor", i8), ("rendered", i8), ("render_start", i8), ("restart", u1),
                  ("last_position", f4), ("previous_frame", i8), ("box_sum", i8), ("box_count", i8),
                  ("q_sum", f8), ("mic_sum", f8), ("q_mean", f4), ("mic_mean", f4),
                  ("before", f8), ("correction_power", f8), ("cross", f8), ("val_mic_sum", f8), ("val_pred_sum", f8),
                  ("quality", f4), ("projection", f4), ("peak", i8), ("rule", i8), ("count", i8),
                  ("resets", i8)], align=True)                       # resets: 시뮬레이터만 센다 (다시 시작한 횟수)
PLAYER = np.dtype([("quiet", u1), ("adaptive", u1), ("half_output", u1), ("ab_pass", i8), ("open", u1),
                   ("open_started", u1), ("open_done", u1), ("open_start", i8),
                   ("last_value", f4), ("last_sample", i8), ("gain", i8), ("peak", i8), ("peak_max", i8),
                   ("block_peak", i8), ("gate", u1), ("locked", u1), ("index", f4), ("driven_frames", i8),
                   ("mask_hold", i8), ("count", i8),
                   # 2026-11-24 저녁: 꼬리 (maskTail_), 마스킹 먼저 (maskEarly_), 찾자마자 상쇄 (provisional_ 와 그 셈들)
                   ("mask_tail", i8), ("mask_early", u1), ("provisional", u1), ("armed", u1), ("blend", i8),
                   ("lock_run", i8), ("quiet_run", i8), ("steady_run", i8), ("fit_mode", u1),
                   ("prov_frames", i8),                              # prov_frames: 시뮬레이터만 센다 (표의 drive 로 연 프레임 수)
                   # 2026-11-30: 이어 가기 (cancelHold_. 0 = 보지 않는다)
                   ("cancel_hold", i8),
                   # 2026-11-30: 스피커 끄기 (muted_, KS 0)
                   ("muted", u1)], align=True)
CAPTURE = np.dtype([("capacity", i8), ("count", i8), ("first", i8), ("started", u1), ("ref_sum", i8),
                    ("error_sum", i8), ("command_sum", i8), ("gates", i8), ("masked", u1)], align=True)


# ---- C++ 의 정수 / 반올림 규칙 ---------------------------------------------------------------------------------
@njit(cache=True)
def _lround(x):
    """std::lround / std::round: 가장 가까운 정수, 딱 절반은 0 에서 먼 쪽."""
    v = np.float64(x)
    if v >= 0.0:
        return int(np.floor(v + 0.5))
    return -int(np.floor(-v + 0.5))


@njit(cache=True)
def _lrint(x):
    """lrintf / std::lrint: 가장 가까운 정수, 딱 절반은 짝수 쪽."""
    return int(np.rint(x))


@njit(cache=True)
def _tdiv(a, b):
    """C++ 의 정수 나눗셈 (0 쪽으로 버린다)."""
    if a >= 0:
        return a // b
    return -((-a) // b)


@njit(cache=True)
def _u32(x):
    return x & 0xFFFFFFFF


@njit(cache=True)
def _i32(x):
    x = x & 0xFFFFFFFF
    if x >= 0x80000000:
        return x - 0x100000000
    return x


# ---- J4Feedback.h ---------------------------------------------------------------------------------------------
@njit(cache=True)
def _feedback_reset(FB):
    feed, history, fstate = FB[0][0], FB[1], FB[2]
    for i in range(2 * TAP_END):
        history[i] = F0
    for i in range(2):
        fstate[i, 0] = F0
        fstate[i, 1] = F0
    feed.head = 0
    feed.sum = 0
    feed.count = 0


@njit(cache=True)
def _feedback_record(FB, drive, frame):
    feed, history = FB[0][0], FB[1]
    feed.sum += drive
    feed.count += 1
    if frame & 3:
        return
    feed.head = TAP_END - 1 if feed.head == 0 else feed.head - 1
    value = f4(feed.sum) / f4(feed.count)
    history[feed.head] = value
    history[feed.head + TAP_END] = value
    feed.sum = 0
    feed.count = 0


@njit(cache=True)
def _feedback_extract(FB, observed):
    feed, history, fstate, taps, sos = FB[0][0], FB[1], FB[2], FB[3], FB[4]
    past = feed.head + FIRST_TAP - 1
    a = F0
    b = F0
    c = F0
    d = F0
    for i in range(0, J4_TAPS, 4):
        a += history[past + i] * taps[i]
        b += history[past + i + 1] * taps[i + 1]
        c += history[past + i + 2] * taps[i + 2]
        d += history[past + i + 3] * taps[i + 3]
    x = observed - ((a + b) + (c + d))
    for i in range(2):
        y = sos[i, 0] * x + fstate[i, 0]
        fstate[i, 0] = sos[i, 1] * x + fstate[i, 1] - sos[i, 3] * y
        fstate[i, 1] = sos[i, 2] * x - sos[i, 4] * y
        x = y
    return x


# ---- KnownSourceSync.h ----------------------------------------------------------------------------------------
@njit(cache=True)
def _score(sx, sy, xx, yy, xy, n, min_level, max_level):
    """Moments::score"""
    if n < F2:
        return FM2
    vx = xx - sx * sx / n
    vy = yy - sy * sy / n
    if vx < F3 * n or vy < F3 * n:
        return FM2
    if vy < vx * min_level * min_level or vy > vx * max_level * max_level:
        return FM2
    return (xy - sx * sy / n) / np.sqrt(vx * vy)


@njit(cache=True)
def _project(index, speed, stamp, frame):
    return index + f4(_i32(frame - stamp)) * (F025 * speed)


@njit(cache=True)
def _hold_frames(sync):
    """KnownSourceSync::holdFrames. 마지막 확인을 믿는 프레임 수: 0.25초, 이어 가기를 켜면 그 값."""
    return sync.hold if sync.hold != 0 else sync.rate // 4


@njit(cache=True)
def _position(SY, frame, index):
    """KnownSourceSync::position. 돌려주는 것 (찾았나, 위치). C++ 처럼 범위를 벗어난 위치도 그대로 돌려준다."""
    sync = SY[0][0]
    s = SY[1][sync.active]
    if s.valid == 0 or sync.muted != 0 or _u32(frame - s.stamp) > _hold_frames(sync):
        return False, index
    index = _project(s.index, s.speed, s.stamp, frame)
    return (index >= F0) and (index < f4(sync.count - 1)), index


@njit(cache=True)
def _health_clear(sync):
    sync.h_sx = F0
    sync.h_sy = F0
    sync.h_xx = F0
    sync.h_yy = F0
    sync.h_xy = F0
    sync.h_n = F0


@njit(cache=True)
def _sync_reset(SY, FB, band_spill):
    sync, st = SY[0][0], SY[1]
    sync.band_spill = 1 if band_spill else 0
    if band_spill:
        _feedback_reset(FB)
    for slot in range(2):
        st[slot].valid = 0
        st[slot].stamp = 0
        st[slot].index = F0
        st[slot].speed = F1
        st[slot].quality = F0
    sync.active = 0
    sync.ready_samples = 0
    sync.rolling_n = 0
    sync.rolling_sum = 0
    sync.ring_end = 0
    sync.last_attempt = 0
    sync.muted = 0
    sync.coarse_ready = 0
    sync.pending = 0
    sync.observation_count = 0
    sync.bad_blocks = 0
    sync.health_n = 0
    _health_clear(sync)
    sync.stagger = 0                          # reset() 이 끈다. 켜려면 reset 뒤에 따로 정한다 (setSearchStagger)
    sync.searches = 0
    sync.scans = 0
    sync.hold = 0                             # 이어 가기도 reset() 이 끈다 (_sync_set_hold 가 켠다)
    sync.bad_limit = 2
    sync.widen = F0


@njit(cache=True)
def _sync_set_hold(SY, hold_frames):
    """KnownSourceSync::setHold. reset 뒤에 부른다 (sync.rate 가 정해진 뒤)."""
    sync = SY[0][0]
    sync.hold = hold_frames if hold_frames > sync.rate // 4 else 0
    sync.bad_limit = sync.hold // (384 * 4) if sync.hold != 0 else 2
    if sync.bad_limit < 2:
        sync.bad_limit = 2
    sync.widen = F4 if sync.hold != 0 else F0


@njit(cache=True)
def _sync_push(SY, FB, table, mic, frame, gain_q15, override_spill, spill_interpolated):
    sync, ring = SY[0][0], SY[2]
    sync.rolling_sum += mic
    sync.rolling_n += 1
    if frame & 3:
        return
    observed = f4(sync.rolling_sum) / f4(sync.rolling_n)
    sync.rolling_n = 0
    sync.rolling_sum = 0
    cleaned = observed
    if sync.band_spill != 0:
        cleaned = _feedback_extract(FB, observed)
    found, index = _position(SY, frame, F0)
    if found:
        i = int(index)
        frac = index - f4(i)
        a_ref = table[i, 0]
        b_ref = table[i + 1, 0]
        reference = f4(a_ref) + frac * f4(b_ref - a_ref)
        if sync.band_spill == 0:
            if override_spill:
                spill = spill_interpolated
            else:
                a_cor = table[i, 1]
                b_cor = table[i + 1, 1]
                spill = f4(a_cor) + frac * f4(b_cor - a_cor)
            cleaned -= spill * (f4(gain_q15) / F32768)
        sync.h_sx += reference
        sync.h_sy += cleaned
        sync.h_xx += reference * reference
        sync.h_yy += cleaned * cleaned
        sync.h_xy += reference * cleaned
        sync.h_n += F1
        sync.health_n += 1
        if sync.health_n == 384:
            # 예측한 스피커 몫을 뺀 뒤에도 실제 음원이 남아 있어야 한다
            healthy = _score(sync.h_sx, sync.h_sy, sync.h_xx, sync.h_yy, sync.h_xy, sync.h_n, F035, F28) >= F029
            sync.bad_blocks = 0 if healthy else sync.bad_blocks + 1
            if sync.bad_blocks >= sync.bad_limit:
                sync.muted = 1
            _health_clear(sync)
            sync.health_n = 0
    else:
        _health_clear(sync)
        sync.health_n = 0
        sync.bad_blocks = 0
    if cleaned < f4(-32768):
        cleaned = f4(-32768)
    if cleaned > f4(32767):
        cleaned = f4(32767)
    ring[(frame >> 2) & (RING - 1)] = _lround(cleaned)
    sync.ring_end = frame
    if sync.ready_samples < RING:
        sync.ready_samples += 1


@njit(cache=True)
def _publish(SY, valid, stamp, index, speed, quality):
    sync, st = SY[0][0], SY[1]
    slot = sync.active ^ 1
    st[slot].valid = 1 if valid else 0
    st[slot].stamp = stamp
    st[slot].index = index
    st[slot].speed = speed
    st[slot].quality = quality
    sync.active = slot


@njit(cache=True)
def _coarse_search(SY, stamp):
    """낮은 속도의 표본 96개(약 176 ms)로 표 전체에서 자리를 찾는다. 돌려주는 것 (믿을 만한가, base)."""
    sync, ring, coarse = SY[0][0], SY[2], SY[3]
    pts = 96
    skip = 3
    span = (pts - 1) * skip + 1
    first = _u32((stamp >> 2) + 1 - span * COARSE_STEP)
    samples = np.empty(pts, np.float32)
    sum_y = F0
    sum_yy = F0
    for i in range(pts):
        acc = 0
        for k in range(COARSE_STEP):
            acc += ring[(first + i * skip * COARSE_STEP + k) & (RING - 1)]
        samples[i] = f4(acc) / f4(COARSE_STEP)
        sum_y += samples[i]
        sum_yy += samples[i] * samples[i]
    fpts = f4(pts)
    variance_y = sum_yy - sum_y * sum_y / fpts
    if variance_y < F3 * fpts:
        return False, F0
    sync.scans += 1                           # 시뮬레이터만 센다: 여기서부터 표 전체를 훑는다 (보드에서 0.1초쯤 걸리는 부분)
    best_index = F0
    best_score = FM2
    runner = FM2
    j = 0
    while j + span <= sync.coarse_ready:
        sum_x = F0
        sum_xx = F0
        sum_xy = F0
        for i in range(pts):
            x = f4(coarse[j + i * skip])
            sum_x += x
            sum_xx += x * x
            sum_xy += x * samples[i]
        variance_x = sum_xx - sum_x * sum_x / fpts
        if not (variance_x < F3 * fpts or variance_y < F004 * variance_x or variance_y > F16 * variance_x):
            score = (sum_xy - sum_x * sum_y / fpts) / np.sqrt(variance_x * variance_y)
            if score > best_score:
                if f4(j) - best_index > F10:
                    runner = max(runner, best_score)
                best_index = f4(j)
                best_score = score
            elif f4(j) - best_index > F10:
                runner = max(runner, score)
        j += 1
    base = (best_index + f4(span)) * f4(COARSE_STEP) - F1
    return (best_score >= F048) and (best_score - runner >= F008), base


@njit(cache=True)
def _fine_score(SY, table, stamp, end, speed):
    sync, ring = SY[0][0], SY[2]
    span = 1024
    if end - f4(span - 1) * speed < F0 or end >= f4(sync.count - 1):
        return FM2
    sx = F0
    sy = F0
    xx = F0
    yy = F0
    xy = F0
    n = F0
    row = stamp >> 2
    for ago in range(0, span, 3):
        t = end - f4(ago) * speed
        i = int(t)
        a = table[i, 0]
        b = table[i + 1, 0]
        v = f4(a) + (t - f4(i)) * f4(b - a)
        y = f4(ring[(row - ago) & (RING - 1)])
        sx += v
        sy += y
        xx += v * v
        yy += y * y
        xy += v * y
        n += F1
    return _score(sx, sy, xx, yy, xy, n, F035, F28)


@njit(cache=True)
def _fine_search(SY, table, stamp, base, radius, speed):
    best_index = F0
    best_score = FM2
    center = f4(_lround(base))
    for lag in range(-radius, radius + 1):
        pos = center + f4(lag)
        quality = _fine_score(SY, table, stamp, pos, speed)
        if quality > best_score:
            best_index = pos
            best_score = quality
    coarse = best_index
    for sub in range(-7, 8):
        pos = coarse + f4(sub) * F0125
        quality = _fine_score(SY, table, stamp, pos, speed)
        if quality > best_score:
            best_index = pos
            best_score = quality
    return best_index, best_score


@njit(cache=True)
def _add_observation(SY, frame, index):
    sync, obs_stamp, obs_index = SY[0][0], SY[4], SY[5]
    if sync.observation_count == MAX_OBS:
        for i in range(1, MAX_OBS):
            obs_stamp[i - 1] = obs_stamp[i]
            obs_index[i - 1] = obs_index[i]
        sync.observation_count -= 1
    obs_stamp[sync.observation_count] = frame
    obs_index[sync.observation_count] = index
    sync.observation_count += 1


@njit(cache=True)
def _fit_clock(SY, stamp, index, speed):
    """재생 속도 차이를 최근 관측들의 직선 맞춤으로 구한다. 돌려주는 것 (index, speed)."""
    sync, obs_stamp, obs_index = SY[0][0], SY[4], SY[5]
    sx = F0
    sy = F0
    xx = F0
    xy = F0
    for i in range(sync.observation_count):
        x = f4(_i32(obs_stamp[i] - stamp)) * F025
        y = obs_index[i] - index - x
        sx += x
        sy += y
        xx += x * x
        xy += x * y
    n = f4(sync.observation_count)
    variance = xx - sx * sx / n
    if variance < F1:
        return index, speed
    drift = (xy - sx * sy / n) / variance
    if drift < -F0001:
        drift = -F0001
    if drift > F0001:
        drift = F0001
    speed = F1 + drift
    adjustment = (sy - drift * sx) / n
    if abs(adjustment) < F07:
        index += adjustment
    return index, speed


@njit(cache=True)
def _sync_update(SY, table, newest):
    sync, st, coarse = SY[0][0], SY[1], SY[3]
    if sync.ready_samples < 2400:
        return
    # 낮은 속도의 기준 파형은 조금씩 만든다 (보드에서는 시작할 때 인터럽트가 밀리지 않게)
    total = sync.count // COARSE_STEP
    if sync.coarse_ready < total:
        limit = sync.coarse_ready + 2048 if total - sync.coarse_ready > 2048 else total
        while sync.coarse_ready < limit:
            acc = 0
            for k in range(COARSE_STEP):
                acc += table[sync.coarse_ready * COARSE_STEP + k, 0]
            coarse[sync.coarse_ready] = _tdiv(acc, COARSE_STEP)
            sync.coarse_ready += 1
        return
    stamp = sync.ring_end
    if _u32(newest - stamp) > sync.rate // 10 or _u32(stamp - sync.last_attempt) < sync.rate // 16:
        return
    sync.last_attempt = stamp
    prior = st[sync.active]
    prior_valid = prior.valid != 0
    prior_stamp = prior.stamp
    prior_index = prior.index
    prior_speed = prior.speed
    tracking = prior_valid and sync.muted == 0 and _u32(stamp - prior_stamp) <= _hold_frames(sync)
    if prior_valid and not tracking:
        _publish(SY, False, 0, F0, F1, F0)
        sync.pending = 0
        sync.observation_count = 0
    elapsed = f4(_i32(stamp - sync.previous_stamp)) * F025
    speed = prior_speed if tracking else F1
    base = F0
    if tracking:
        base = _project(prior_index, prior_speed, prior_stamp, stamp)
    elif sync.pending != 0 and elapsed > F0 and elapsed < f4(sync.rate) * F012:
        base = sync.previous_position + elapsed
    else:
        sync.pending = 0
        # 엇갈려 찾기 (setSearchStagger, KO 의 flags 4): 홀수 번째 시도는 4행(16프레임) 앞에서 끝나는 고리로 훑고, 찾은 자리를
        # 지금(stamp)의 자리로 옮긴다. 꺼져 있으면 back 은 늘 0 이고 셈은 지금까지와 같다 (searches 도 세지 않는다).
        back = 0
        if sync.stagger != 0:
            if sync.searches & 1:
                back = 4
            sync.searches = (sync.searches + 1) & 255     # uint8_t searches_ (홀짝만 본다)
        found, base = _coarse_search(SY, _u32(stamp - 4 * back))
        if not found:
            return
        base += f4(back)
    radius = 4 if tracking else (8 if sync.pending != 0 else 18)
    # 이어 가기: 확인이 끊긴 시간만큼 살피는 범위를 넓힌다 (꺼져 있으면 widen 이 0 이라 extra 는 늘 0 이다)
    extra = 0
    if tracking and sync.widen > F0:
        extra = int(sync.widen * f4(_u32(stamp - prior_stamp)) / f4(sync.rate))
        radius += extra
    fit_index, fit_score = _fine_search(SY, table, stamp, base, radius, speed)
    if fit_score < (F049 if tracking else F062):
        if not tracking:
            sync.pending = 0
        return
    if not tracking:
        if sync.pending == 0:
            sync.previous_stamp = stamp
            sync.previous_position = fit_index
            sync.pending = 1
            return
        if abs(fit_index - base) > F24:
            sync.pending = 0
            return
        sync.observation_count = 0
        _add_observation(SY, sync.previous_stamp, sync.previous_position)
    elif abs(fit_index - base) > F31 + f4(extra):
        return
    _add_observation(SY, stamp, fit_index)
    next_index = fit_index
    next_speed = speed
    if sync.observation_count >= 3:
        next_index, next_speed = _fit_clock(SY, stamp, next_index, next_speed)
    # 따로 통과한 두 번의 관측이 있어야 다시 켠다
    if not tracking:
        sync.muted = 0
    _publish(SY, True, stamp, next_index, next_speed, fit_score)
    sync.pending = 0


# ---- KnownSourceAdapt.h ---------------------------------------------------------------------------------------
@njit(cache=True)
def _interp_q(table, i, f):
    a = table[i, 3]
    return f4(a) + f * f4(table[i + 1, 3] - a)


@njit(cache=True)
def _adapt_reset(AD):
    adapt, autocorr, rhs = AD[0][0], AD[5], AD[6]
    adapt.state = COLLECT
    adapt.used = 0
    adapt.cursor = 0
    adapt.rendered = 0
    adapt.render_start = 0
    adapt.restart = 0
    adapt.last_position = FM1
    adapt.previous_frame = 0
    adapt.box_sum = 0
    adapt.box_count = 0
    adapt.q_sum = 0.0
    adapt.mic_sum = 0.0
    adapt.q_mean = F0
    adapt.mic_mean = F0
    adapt.before = 0.0
    adapt.correction_power = 0.0
    adapt.cross = 0.0
    adapt.val_mic_sum = 0.0
    adapt.val_pred_sum = 0.0
    adapt.quality = f4(-100)
    adapt.projection = F0
    adapt.peak = 0
    for i in range(TAP_COUNT):
        autocorr[i] = F0
        rhs[i] = F0


@njit(cache=True)
def _adapt_observe(AD, table, frame, lock, position, error, mode):
    """오디오 인터럽트가 프레임마다 부른다. 깨끗한 동안의 표본만 모은다.
    mode (찾자마자 상쇄일 때만 0 이 아니다): RAW = 지금까지와 같다, SUBTRACT = 표의 둘째 열 (표의 drive 가 대상 마이크에
    만드는 소리) 을 그 자리에서 이어 읽어 뺀 값을 모은다, SKIP = 이 표본은 모으지 않는다 (위치와 다시 시작은 그대로 본다)."""
    adapt, s_index, s_mic = AD[0][0], AD[1], AD[2]
    adapt.box_sum += error
    adapt.box_count += 1
    if frame & 3:
        return
    total = adapt.box_sum
    n = adapt.box_count
    adapt.box_sum = 0
    adapt.box_count = 0
    if (not lock) or (not np.isfinite(position)) or position < F512 or position + F132 >= f4(adapt.count):
        return
    if adapt.last_position >= F0 and (position < adapt.last_position - F64
                                      or _u32(frame - adapt.previous_frame) > 2 * 52083):
        adapt.restart = 1
    adapt.last_position = position
    adapt.previous_frame = frame
    if adapt.restart != 0 or adapt.state != COLLECT or n != 4 or adapt.used >= TRAINING + VALIDATION:
        return
    if mode == SKIP:
        return
    i = adapt.used
    s_index[i] = position
    mic = f4(total) * F025
    if mode == SUBTRACT:
        base = int(position)
        frac = position - f4(base)
        c0 = f4(table[base, 1])
        c1 = f4(table[base + 1, 1])
        mic = mic - (c0 + frac * (c1 - c0))
    s_mic[i] = mic
    if i < TRAINING:
        base = int(position)
        adapt.q_sum += _interp_q(table, base, position - f4(base))
        adapt.mic_sum += s_mic[i]
    adapt.used = i + 1


@njit(cache=True)
def _adapt_solve(AD):
    """대칭 Toeplitz 연립방정식을 Levinson 재귀로 푼다. 대각선에 20% 를 더한다."""
    autocorr, rhs, weights, predictor, work = AD[5], AD[6], AD[7], AD[8], AD[9]
    if not (autocorr[0] > f4(TRAINING)):
        return False
    energy = autocorr[0] * F12
    predictor[0] = F1
    weights[0] = rhs[0] / energy
    for m in range(1, TAP_COUNT):
        yz = autocorr[m]
        residual = rhs[m]
        for j in range(1, m):
            yz += predictor[j] * autocorr[m - j]
        for j in range(m):
            residual -= weights[j] * autocorr[m - j]
        reflection = -yz / energy
        if (not np.isfinite(reflection)) or abs(reflection) >= F1:
            return False
        for j in range(1, m):
            work[j] = predictor[j] + reflection * predictor[m - j]
        for j in range(1, m):
            predictor[j] = work[j]
        predictor[m] = reflection
        energy *= F1 - reflection * reflection
        last = residual / energy
        if not np.isfinite(last):
            return False
        for j in range(m):
            weights[j] += last * predictor[m - j]
        weights[m] = last
    norm = F0
    for k in range(TAP_COUNT):
        norm += abs(weights[k])
    return norm > F0 and norm <= F100


@njit(cache=True)
def _bounded(v, limit):
    if v > f4(limit):
        return limit
    if v < f4(-limit):
        return -limit
    return _lrint(v)


@njit(cache=True)
def _adapt_advance(AD, table):
    """전경 루프가 조금씩 한다 (추적기가 밀리지 않게)."""
    adapt, s_index, s_mic, drives, pickups = AD[0][0], AD[1], AD[2], AD[3], AD[4]
    autocorr, rhs, weights = AD[5], AD[6], AD[7]
    if adapt.restart != 0:
        _adapt_reset(AD)
        adapt.resets += 1
        return
    if adapt.state == COLLECT:
        if adapt.used != TRAINING + VALIDATION:
            return
        adapt.q_mean = f4(adapt.q_sum / TRAINING)
        adapt.mic_mean = f4(adapt.mic_sum / TRAINING)
        adapt.cursor = 0
        adapt.state = FIT
    if adapt.state == FIT:
        work = 0
        while work < 96 and adapt.cursor < TRAINING:
            index = s_index[adapt.cursor]
            mic = s_mic[adapt.cursor]
            base = int(index)
            frac = index - f4(base)
            center = _interp_q(table, base, frac) - adapt.q_mean
            negative_mic = adapt.mic_mean - mic
            for k in range(TAP_COUNT):
                lag = k * 2
                autocorr[k] += center * (_interp_q(table, base - lag, frac) - adapt.q_mean)
                rhs[k] += negative_mic * (_interp_q(table, base + 128 - lag, frac) - adapt.q_mean)
            work += 1
            adapt.cursor += 1
        if adapt.cursor == TRAINING:
            adapt.state = VALIDATE if _adapt_solve(AD) else REJECTED
        return
    if adapt.state == VALIDATE:
        work = 0
        while work < 128 and adapt.cursor < TRAINING + VALIDATION:
            index = s_index[adapt.cursor]
            mic = s_mic[adapt.cursor]
            base = int(index)
            frac = index - f4(base)
            p = F0
            for k in range(TAP_COUNT):
                p += weights[k] * _interp_q(table, base + 128 - 2 * k, frac)
            adapt.before += mic * mic
            adapt.cross += mic * p
            adapt.correction_power += p * p
            adapt.val_mic_sum += mic
            adapt.val_pred_sum += p
            work += 1
            adapt.cursor += 1
        if adapt.cursor == TRAINING + VALIDATION:
            adapt.before -= adapt.val_mic_sum * adapt.val_mic_sum / VALIDATION
            adapt.cross -= adapt.val_mic_sum * adapt.val_pred_sum / VALIDATION
            adapt.correction_power -= adapt.val_pred_sum * adapt.val_pred_sum / VALIDATION
            after = adapt.before + 2.0 * adapt.cross + adapt.correction_power
            if adapt.before > 4.0 * VALIDATION and after > 0:
                adapt.quality = f4(10.0 * np.log10(adapt.before / after))
            # 투영 g = -cross / correctionPower (평균을 뺀 값). 알릴 때는 +-999 로 묶는다.
            g = 0.0
            if adapt.correction_power > 0:
                g = -adapt.cross / adapt.correction_power
            if not np.isfinite(g):
                g = 0.0
            adapt.projection = f4(999.0 if g > 999.0 else (-999.0 if g < -999.0 else g))
            # 규칙 0: 확인 구간의 전대역 감소 0.6 dB 이상. 규칙 1: 투영 g 0.6 이상.
            if adapt.rule == 1:
                accepted = adapt.before > 4.0 * VALIDATION and adapt.correction_power > 0 and g >= 0.6
            else:
                accepted = adapt.quality >= F06
            if not accepted:
                adapt.state = REJECTED
                return
            position = int(adapt.last_position)
            adapt.render_start = position - 3000 if position > 3000 else 0
            adapt.rendered = adapt.render_start
            adapt.state = RENDER
        return
    if adapt.state == RENDER:
        end = adapt.rendered + 128
        if end > adapt.count:
            end = adapt.count
        for i in range(adapt.rendered, end):
            drive = F0
            pickup = F0
            for k in range(TAP_COUNT):
                j = i + 128 - 2 * k
                if j < 0 or j >= adapt.count:
                    continue
                drive += weights[k] * f4(table[j, 2])
                pickup += weights[k] * f4(table[j, 1])
            value = _bounded(drive, 3900)
            drives[i] = value
            pickups[i] = _bounded(pickup, 32767)
            magnitude = -value if value < 0 else value
            if magnitude > adapt.peak:
                adapt.peak = magnitude
        adapt.rendered = end
        if end == adapt.count:
            adapt.state = DONE


@njit(cache=True)
def _adapt_ready(AD):
    adapt = AD[0][0]
    if adapt.restart != 0 or (adapt.state != RENDER and adapt.state != DONE):
        return False
    return adapt.last_position >= f4(adapt.render_start) and adapt.last_position + F8 < f4(adapt.rendered)


@njit(cache=True)
def _adapt_rejected(AD):
    adapt = AD[0][0]
    return adapt.restart == 0 and adapt.state == REJECTED


@njit(cache=True)
def _drive_at(AD, i):
    adapt = AD[0][0]
    if i < adapt.rendered and i >= adapt.render_start:
        return AD[3][i]
    return 0


@njit(cache=True)
def _correction_at(AD, i):
    adapt = AD[0][0]
    if i < adapt.rendered and i >= adapt.render_start:
        return AD[4][i]
    return 0


# ---- KnownSourcePlayer.h --------------------------------------------------------------------------------------
@njit(cache=True)
def _in_crossover_span(index):
    return index >= F6 * AB_RATE and index < F14 * AB_RATE


@njit(cache=True)
def _crossover_envelope(index, ab_pass):
    width = F2 * AB_RATE
    if index < F6 * AB_RATE or index >= F14 * AB_RATE:
        return F0
    elapsed = index - F6 * AB_RATE
    which = int(elapsed / width)
    if (which & 1) != ab_pass - 1:
        return F0
    within = elapsed - f4(which) * width
    edge = min(within, width - within)
    return min(F1, edge / (F001 * AB_RATE))


@njit(cache=True)
def _player_push(PL, SY, FB, AD, table, mic, error, frame):
    player, sync = PL[0], SY[0][0]
    if player.open != 0:
        return
    locked, position = _position(SY, frame, FM1)
    adjusted = player.adaptive != 0 and _adapt_ready(AD)
    spill = F0
    if sync.band_spill == 0 and adjusted and locked and (frame & 3) == 0:
        i = int(position)
        a = f4(_correction_at(AD, i))
        spill = a + (position - f4(i)) * (f4(_correction_at(AD, i + 1)) - a)
    _sync_push(SY, FB, table, mic, frame, 0 if player.quiet != 0 else player.gain, adjusted, spill)
    # 맞춤 표본을 어떻게 모을까 (fitMode): 직전 프레임의 sample() 이 남긴 셈으로 정한다. 찾자마자 상쇄가 아니면 늘 RAW.
    mode = RAW
    if player.provisional != 0 and player.quiet_run < SETTLE_FRAMES:
        mode = SUBTRACT if player.steady_run >= SETTLE_FRAMES else SKIP
    player.fit_mode = mode
    if player.adaptive != 0:
        _adapt_observe(AD, table, frame, locked, position, error, mode)


@njit(cache=True)
def _player_update(PL, SY, AD, table, newest):
    player = PL[0]
    if player.open != 0:
        return
    _sync_update(SY, table, newest)
    if player.adaptive != 0:
        _adapt_advance(AD, table)


@njit(cache=True)
def _player_meter(player, output, frame):
    magnitude = -output if output < 0 else output
    if magnitude > player.block_peak:
        player.block_peak = magnitude
    if magnitude > player.peak_max:
        player.peak_max = magnitude
    if output != 0:
        player.driven_frames += 1
    if (frame & 31) == 31:
        player.peak = player.block_peak
        player.block_peak = 0


@njit(cache=True)
def _player_sample_open(PL, table, frame):
    """열린 고리 (KNP): 위치를 프레임 수로 센다. p(f) = (f - f0) / 4."""
    player = PL[0]
    if player.open_started == 0 and (frame & 3) == 0:
        player.open_started = 1
        player.open_start = frame
    elapsed = _u32(frame - player.open_start)
    i = elapsed >> 2
    if player.open_started != 0 and i >= player.count - 1:
        player.open_done = 1
    playing = player.open_started != 0 and player.open_done == 0
    player.locked = 1 if playing else 0
    player.gate = 1 if playing else 0
    if playing:
        frac = f4(elapsed & 3) * F025
        a = f4(table[i, 2])
        b = f4(table[i + 1, 2])
        player.index = f4(i) + frac
        player.last_value = a + frac * (b - a)
        if player.gain < 32768:
            player.gain += 256
    else:
        player.index = FM1
        if player.gain != 0:
            player.gain -= 256
    output = 0
    if player.quiet == 0:
        output = _lrint(player.last_value * (f4(player.gain) * F_INV_32768))
    if output > 4096:
        output = 4096
    if output < -4096:
        output = -4096
    player.last_sample = output
    _player_meter(player, output, frame)
    return output


@njit(cache=True)
def _player_sample(PL, SY, FB, AD, table, frame, extra):
    """extra = 같은 스피커로 같이 나가는 마스킹 샘플. 돌려주는 값은 상쇄 출력만이다."""
    player, sync = PL[0], SY[0][0]
    if player.open != 0:
        return _player_sample_open(PL, table, frame)
    found, position = _position(SY, frame, F0)
    locked = found and np.isfinite(position) and position >= F0 and position < f4(player.count - 1)
    player.locked = 1 if locked else 0
    player.index = position if locked else FM1
    envelope = F1
    if player.ab_pass != 0:
        envelope = _crossover_envelope(player.index, player.ab_pass)
    ready = player.adaptive == 0 or _adapt_ready(AD)
    # 찾자마자 상쇄 (setProvisional): 맞춤이 준비되기 전에도 표의 drive 로 연다. 꺼져 있으면 prov 는 늘 거짓이고
    # 아래의 셈은 지금까지와 같다.
    provisional = player.provisional != 0 and player.adaptive != 0
    prov = False
    if provisional:
        # 여는 조건: 잠긴 채로 0.15초가 지났고 추적기의 상관이 0.85 이상이다. 한 번 열리면 풀릴 때까지 간다.
        if locked:
            if player.lock_run < ARM_FRAMES:
                player.lock_run += 1
            if player.armed == 0 and player.lock_run >= ARM_FRAMES and SY[1][sync.active].quality >= F085:
                player.armed = 1
        else:
            player.lock_run = 0
            player.armed = 0
        prov = locked and (not ready) and player.armed != 0 and (not _adapt_rejected(AD))
    # 이어 가기: 확인이 끊긴 지 cancel_hold 를 넘으면 상쇄만 쉰다 (꺼져 있으면 0 이라 fresh 는 늘 참이다)
    fresh = player.cancel_hold == 0 or _u32(frame - SY[1][sync.active].stamp) <= player.cancel_hold
    gate = locked and fresh and player.muted == 0 and (ready or prov) and envelope > F0
    player.gate = 1 if gate else 0
    if gate:
        i = int(position)
        frac = position - f4(i)
        if not provisional:
            if player.adaptive != 0:
                a = f4(_drive_at(AD, i))
                b = f4(_drive_at(AD, i + 1))
            else:
                a = f4(table[i, 2])
                b = f4(table[i + 1, 2])
            player.last_value = a + frac * (b - a)
        else:
            # stored = 표의 drive, fitted = 이번 재생에 맞춘 drive (맞춤이 없으면 0). blend 가 0 이면 stored 만,
            # 32768 이면 fitted 만 나간다.
            sa = f4(table[i, 2])
            sb = f4(table[i + 1, 2])
            fa = f4(_drive_at(AD, i))
            fb = f4(_drive_at(AD, i + 1))
            stored = sa + frac * (sb - sa)
            fitted = fa + frac * (fb - fa)
            if player.gain == 0:
                player.blend = 32768 if ready else 0          # 새로 여는 프레임: 넘어갈 앞 소리가 없다
            elif ready:
                if player.blend < 32768:
                    player.blend += BLEND_STEP
            elif player.blend != 0:
                player.blend -= BLEND_STEP
            player.last_value = stored + (f4(player.blend) * F_INV_32768) * (fitted - stored)
        if player.gain < 32768:
            player.gain += 256
    else:
        # 동기를 놓친 동안에는 표를 진행하지 않는다. 마지막 값을 2.5 ms 안에 줄이고 조용히 기다린다.
        if player.gain != 0:
            player.gain -= 256
    if provisional:
        # 다음 프레임의 push 가 보는 두 셈: 상쇄 출력이 조용했던 프레임 수와, 표의 drive 가 다 올라온 채 그대로 나간 프레임 수
        if player.gain == 0:
            if player.quiet_run < SETTLE_FRAMES:
                player.quiet_run += 1
        else:
            player.quiet_run = 0
        if prov and gate and player.gain == 32768 and player.blend == 0:
            if player.steady_run < SETTLE_FRAMES:
                player.steady_run += 1
        else:
            player.steady_run = 0
        if prov and gate:
            player.prov_frames += 1
    output = 0
    if player.quiet == 0:
        output = _lrint(player.last_value * (f4(player.gain) * F_INV_32768))
    if output > 4096:
        output = 4096
    if output < -4096:
        output = -4096
    if player.half_output != 0:
        output = _tdiv(output, 2)
    if player.ab_pass != 0:
        output = _lrint(f4(output) * envelope)
    player.last_sample = output
    # J4 로 되돌아오는 몫은 스피커로 나가는 전부(상쇄 + 마스킹)에서 생긴다
    if sync.band_spill != 0:
        _feedback_record(FB, output + extra, frame)
    # 마스킹을 낼 구간: 맞춤이 준비된 뒤 (mask_early 면 잠기자마자). 풀린 뒤에도 mask_tail 프레임은 이어 낸다 (기본 0.3초)
    clean = player.quiet == 0 and player.muted == 0 and (player.mask_early != 0 or ready)      # 스피커를 끄면 마스킹도 내지 않는다
    if not clean:
        player.mask_hold = 0
    elif locked:
        player.mask_hold = player.mask_tail if (player.ab_pass == 0 or _in_crossover_span(player.index)) else 0
    elif player.mask_hold != 0:
        player.mask_hold -= 1
    _player_meter(player, output, frame)
    return output


# ---- KnownSourceCapture.h -------------------------------------------------------------------------------------
@njit(cache=True)
def _capture_record(CP, trace, frame, ref, error, command, gate, phase, mask):
    cap = CP[0]
    if cap.count >= cap.capacity:
        return
    sub = frame & 3
    if cap.started == 0:
        if phase < F0 or sub != 0:
            return
        cap.started = 1
        cap.first = frame
    if sub == 0:
        cap.ref_sum = 0
        cap.error_sum = 0
        cap.command_sum = 0
        cap.gates = 0
        cap.masked = 0
    cap.ref_sum += ref
    cap.error_sum += error
    cap.command_sum += command
    cap.gates += 1 if gate else 0
    if mask:
        cap.masked = 1
    if sub == 3:
        row = trace[cap.count]
        row.reference = _tdiv(cap.ref_sum, 4)
        row.error = _tdiv(cap.error_sum, 4)
        row.command = _tdiv(cap.command_sum, 4)
        row.gate = cap.gates | (0x100 if cap.masked != 0 else 0)
        row.index = _lrint(phase * F256) if phase >= F0 else -1
        cap.count += 1


# ---- 인터럽트와 전경 루프를 프레임 순서대로 ---------------------------------------------------------------------
@njit(cache=True)
def _run(x_ref, x_err, table, SY, FB, AD, PL, CP, trace, h_ref, h_err, update_every, hybrid,
         position_out, drive_out, gate_out, box, dg, events, attempts, mode_out):
    """box: (행, 6) = ref_off, ref_on, err_off, err_on, spill_ref, spill_err (보드 상자 [4k-3 .. 4k]).
    dg: 보드 상자 평균 출력. events: (n, 3) = 프레임, 종류, 값. attempts: (n, 4) = 맞춤의 확인이 끝난 프레임,
    받아들였나, 확인 dB, 투영. mode_out: 프레임마다 맞춤 표본을 모은 방식 (RAW / SUBTRACT / SKIP).
    돌려주는 것: (적은 사건의 수, 적은 맞춤의 수)."""
    player, sync, adapt = PL[0], SY[0][0], AD[0][0]
    mask_envelope = 0                                   # BandMask::envelope_ (소리 없는 마스킹: 포락선만 돈다)
    mask_step = (32768 + sync.rate // 100 - 1) // (sync.rate // 100)
    frames = len(x_ref)
    taps = len(h_ref)
    first_drive_row = -1
    out_sum = 0
    q_ref = 0
    r_ref = 0
    q_err = 0
    r_err = 0
    s_ref = 0.0
    s_err = 0.0
    sum_ref_off = 0
    sum_ref_on = 0
    sum_err_off = 0
    sum_err_on = 0
    box_n = 0
    n_events = 0
    n_attempts = 0
    max_events = len(events)
    was_locked = False
    was_muted = False
    was_collected = False
    last_stage = adapt.state
    last_resets = adapt.resets
    since_update = 0
    for f in range(frames):
        sub = f & 3
        k = (f + 3) >> 2                      # 이 프레임이 드는 보드 상자: 프레임 [4k-3 .. 4k]
        if sub == 1:
            # 상자의 첫 프레임: 이 행에 스피커가 만드는 몫을 구한다 (Dg[k-1] 까지는 이미 나갔다)
            s_ref = 0.0
            s_err = 0.0
            if first_drive_row >= 0:
                lmax = k - first_drive_row
                if lmax > taps - 1:
                    lmax = taps - 1
                for lag in range(1, lmax + 1):
                    d = dg[k - lag]
                    s_ref += h_ref[lag] * d
                    s_err += h_err[lag] * d
            total = _lround(4.0 * s_ref)
            q_ref = total // 4
            r_ref = total - 4 * q_ref
            total = _lround(4.0 * s_err)
            q_err = total // 4
            r_err = total - 4 * q_err
            box[k, 4] = s_ref
            box[k, 5] = s_err
        j = (f - 1) & 3
        m_ref = x_ref[f] + q_ref + (1 if j < r_ref else 0)
        m_err = x_err[f] + q_err + (1 if j < r_err else 0)
        if m_ref > 32767:
            m_ref = 32767
        if m_ref < -32768:
            m_ref = -32768
        if m_err > 32767:
            m_err = 32767
        if m_err < -32768:
            m_err = -32768
        # soundPublishFrame: 마이크
        _player_push(PL, SY, FB, AD, table, m_ref, m_err, f)
        mode_out[f] = player.fit_mode
        # soundAudioStep: 출력. 마스킹은 소리 없는 것(KM <hp> -99)만 흉내 낸다: 직전 프레임의 상태로 포락선을
        # 올리고 내리며, 포락선이 0 이 아닌 동안 기록의 256 자리를 찍는다. 스피커로 나가는 값은 0 이다.
        masked = False
        if hybrid:
            if player.mask_hold != 0:
                mask_envelope = min(mask_envelope + mask_step, 32768)
            else:
                mask_envelope = mask_envelope - mask_step if mask_envelope > mask_step else 0
            masked = mask_envelope != 0
        out = _player_sample(PL, SY, FB, AD, table, f, 0)
        _capture_record(CP, trace, f, m_ref, m_err, out, player.gate != 0, player.index, masked)
        position_out[f] = player.index
        drive_out[f] = out
        gate_out[f] = player.gate
        out_sum += out
        sum_ref_off += x_ref[f]
        sum_ref_on += m_ref
        sum_err_off += x_err[f]
        sum_err_on += m_err
        box_n += 1
        if sub == 0:
            dg[k] = out_sum / 4.0
            if first_drive_row < 0 and out_sum != 0:
                first_drive_row = k
            out_sum = 0
            box[k, 0] = sum_ref_off / box_n
            box[k, 1] = sum_ref_on / box_n
            box[k, 2] = sum_err_off / box_n
            box[k, 3] = sum_err_on / box_n
            sum_ref_off = 0
            sum_ref_on = 0
            sum_err_off = 0
            sum_err_on = 0
            box_n = 0
        locked = player.locked != 0
        if locked != was_locked and n_events < max_events:
            events[n_events, 0] = f
            events[n_events, 1] = EVENT_LOCK if locked else EVENT_UNLOCK
            events[n_events, 2] = _lrint(player.index) if locked else -1
            n_events += 1
        was_locked = locked
        muted = sync.muted != 0
        if muted and not was_muted and n_events < max_events:
            events[n_events, 0] = f
            events[n_events, 1] = EVENT_MUTED
            events[n_events, 2] = 0
            n_events += 1
        was_muted = muted
        collected = adapt.used == TRAINING + VALIDATION
        if collected and not was_collected and n_events < max_events:
            events[n_events, 0] = f
            events[n_events, 1] = EVENT_COLLECTED
            events[n_events, 2] = _lrint(adapt.last_position)
            n_events += 1
        was_collected = collected
        # 전경 루프: 블록(32프레임)이 끝난 뒤에 update() 를 부른다. newest = ancFrame (다음 블록의 첫 프레임)
        if (f & 31) == 31:
            since_update += 32
            calls = 0
            if update_every < 32:
                calls = 32 // update_every
            elif since_update >= update_every:
                calls = 1
            if calls > 0:
                since_update = 0
            for call in range(calls):
                _player_update(PL, SY, AD, table, f + 1)
                if adapt.resets != last_resets:
                    last_resets = adapt.resets
                    was_collected = False
                    if n_events < max_events:
                        events[n_events, 0] = f + 1
                        events[n_events, 1] = EVENT_RESTART
                        events[n_events, 2] = adapt.resets
                        n_events += 1
                if adapt.state != last_stage:
                    ended = last_stage == VALIDATE or (last_stage == FIT and adapt.state == REJECTED)
                    if ended and n_attempts < len(attempts):
                        attempts[n_attempts, 0] = f + 1
                        attempts[n_attempts, 1] = 1.0 if adapt.state == RENDER else 0.0
                        attempts[n_attempts, 2] = adapt.quality
                        attempts[n_attempts, 3] = adapt.projection
                        n_attempts += 1
                    last_stage = adapt.state
                    if n_events < max_events:
                        events[n_events, 0] = f + 1
                        events[n_events, 1] = EVENT_STAGE
                        events[n_events, 2] = adapt.state
                        n_events += 1
    return n_events, n_attempts


# ---- 파이썬 쪽 -------------------------------------------------------------------------------------------------
_calibration = None


def default_taps():
    """J4Calibration.h 에서 (탭 744개 float32, sos (2, 5) float32) 를 읽는다."""
    global _calibration
    if _calibration is None:
        text = (SOURCE / "J4Calibration.h").read_text(encoding="utf-8", errors="replace")
        number = r"[-+]?\d+\.\d+e[-+]?\d+"
        first = int(re.search(r"firstTap\s*=\s*(\d+)", text).group(1))
        end = int(re.search(r"tapEnd\s*=\s*(\d+)", text).group(1))
        if (first, end) != (FIRST_TAP, TAP_END):
            raise ValueError(f"J4Calibration.h 의 탭 범위 {first}..{end} 가 시뮬레이터({FIRST_TAP}..{TAP_END})와 다릅니다")
        sos = np.array(re.findall(number, re.search(r"sos\[2\]\[5\]\s*=\s*\{(.*?)\};", text, re.S).group(1)),
                       dtype=np.float32).reshape(2, 5)
        taps = np.array(re.findall(number, re.search(r"\btaps\[[^\]]*\]\s*=\s*\{(.*?)\};", text, re.S).group(1)),
                        dtype=np.float32)
        if len(taps) != J4_TAPS:
            raise ValueError(f"J4Calibration.h 의 탭이 {len(taps)}개입니다 ({J4_TAPS}개여야 한다)")
        _calibration = (taps, sos)
    return _calibration[0].copy(), _calibration[1].copy()


def path_impulse(response, tolerance=0.01):
    """경로의 주파수 응답 G (2049개, 격자 4096) -> 충격 응답 4096행 (스피커의 몫을 계산할 때 쓰는 '진짜' 경로.
    탭 744개로 자르지 않는다). L = 0 의 값이 있으면 닫힌 고리를 프레임 순서대로 풀 수 없다: 그 에너지가 전체의
    tolerance 배를 넘으면 오류, 아니면 (측정 잡음, 대역 끝의 번짐) 0 으로 둔다."""
    response = np.asarray(response)
    if response.shape != (N_FFT // 2 + 1,):
        raise ValueError(f"경로의 주파수 응답은 {N_FFT // 2 + 1}개여야 합니다 ({response.shape})")
    h = np.fft.irfft(response, N_FFT)
    total = float(np.sum(h ** 2))
    if total > 0 and h[0] ** 2 > tolerance * total:
        raise ValueError(f"경로의 지연이 한 행보다 짧습니다 (L=0 의 에너지가 전체의 {h[0] ** 2 / total:.1%})")
    h[0] = 0.0
    return h


def taps_from_impulse(h):
    """충격 응답에서 J4Feedback 이 쓸 탭 744개를 자른다: h[24:768] (speaker_path.j4_taps 와 같다).
    보드에 올리는 것과 같게 2^-24 단위로 맞춘다 (KW 는 값 * 2^24 를 정수로 보낸다)."""
    taps = np.asarray(h)[FIRST_TAP:TAP_END].astype(np.float32).astype(np.float64)
    return (np.rint(taps * 16777216.0) / 16777216.0).astype(np.float32)


def load_profile(json_path):
    """프로필(.json)과 표(.pcm)를 읽는다. 돌려주는 것 (표 (rows, 4) int16, 설정 dict)."""
    json_path = Path(json_path)
    config = json.loads(json_path.read_text(encoding="utf-8-sig"))
    raw = json_path.with_suffix(".pcm").read_bytes()
    if hashlib.sha256(raw).hexdigest() != config["sha256"]:
        raise ValueError(f"{json_path.with_suffix('.pcm').name} 이 {json_path.name} 과 맞지 않습니다")
    table = np.frombuffer(raw, dtype="<i2").reshape(-1, 4).copy()
    if len(table) != config["frames"]:
        raise ValueError(f"{json_path.name}: 표의 길이가 다릅니다 ({len(table)} != {config['frames']})")
    return table, config


def profile_settings(config):
    """프로필에서 simulate() 에 넘길 값을 뽑는다: ref_ch, err_ch, taps (없으면 None = 컴파일된 탭), rule, band_spill."""
    taps = None
    spec = config.get("j4_taps")
    if spec:
        if spec.get("first") != FIRST_TAP or spec.get("end") != TAP_END or len(spec["values"]) != J4_TAPS:
            raise ValueError("프로필의 j4_taps 가 보드의 탭 범위(24..768)와 다릅니다")
        taps = (np.asarray(spec["values"], dtype=np.float64) / float(1 << int(spec.get("scale_log2", 24)))).astype(np.float32)
    return dict(ref_ch=int(config["reference_channel"]) - 1, err_ch=int(config["target_channel"]) - 1, taps=taps,
                rule=int(config.get("fit_rule", 0)),
                band_spill=str(config.get("tracking_mode", "standard")).startswith("j4_band_spill"),
                cutoff=(config.get("hybrid") or {}).get("lowpass_hz"))


def load_speaker(path):
    """스피커 경로(.npz)를 읽는다. speaker_path.py 가 있으면 그 load() 를 쓰고, 없으면 배열만 읽는다."""
    try:
        if str(HOST) not in sys.path:
            sys.path.insert(0, str(HOST))
        import speaker_path
        return speaker_path.load(path)
    except ImportError:
        z = np.load(path, allow_pickle=False)
        return {key: z[key] for key in z.files}


def speaker_impulses(speaker):
    """speaker_path 의 측정 -> (h_ref, h_err): 스피커 -> J4 / 대상 마이크의 충격 응답 (4096행)."""
    return path_impulse(speaker["g_ref"]), path_impulse(speaker["g_error"])


def _shift_rows(values, advance):
    """행 단위 수열을 advance 행만큼 앞당긴다 (대역이 제한된 보간, FFT)."""
    n = len(values)
    size = 1 << int(np.ceil(np.log2(n + 512)))
    spectrum = np.fft.rfft(values, size)
    return np.fft.irfft(spectrum * np.exp(2j * np.pi * np.fft.rfftfreq(size) * advance), size)[:n]


def _record_box_mics(trace, first, x_ref, x_err, box):
    """기록의 마이크 열을 다시 적는다. 닫힌 고리는 스피커 몫을 보드 상자 [4k-3 .. 4k] 에 똑같이 더하므로, 3프레임 늦은
    기록 상자 [4k .. 4k+3] 에는 이웃한 두 행을 직선으로 이은 값이 들어간다 (700 Hz 에서 1%, 1500 Hz 에서 5% 작다).
    기록에는 스피커 몫을 기록 상자의 자리(0.75행 뒤)로 옮긴 값을 넣는다: command 열과 마이크 열 사이가 넣은 경로 그대로가 된다."""
    n = len(trace)
    if not n:
        return
    k0 = first // 4
    for name, x, column in (("reference", x_ref, 4), ("error", x_err, 5)):
        moved = _shift_rows(box[:, column], 0.75)[k0:k0 + n]
        sums = x[first:first + 4 * n].astype(np.int64).reshape(n, 4).sum(axis=1)
        total = sums + np.where(moved >= 0, np.floor(4.0 * moved + 0.5), -np.floor(-4.0 * moved + 0.5)).astype(np.int64)
        trace[name] = np.clip(np.fix(total / 4.0), -32768, 32767)


def simulate(x, table, *, ref_ch=3, err_ch=1, taps=None, h_ref=None, h_err=None, band_spill=True, adaptive=True,
             rule=0, half_output=False, ab_pass=0, quiet=False, update_every=32, open_loop=False, hybrid=False,
             fs=NATIVE_FS, provisional=False, mask_early=False, tail_frames=MASK_HOLD, search_stagger=False,
             hold_frames=0, cancel_frames=0, muted=False):
    """녹음 x 를 보드에 들려준 것처럼 돌린다.
    muted: 스피커 끄기 (KS 0, KnownSourcePlayer::setMuted). 상쇄 출력과 마스킹을 내지 않고 추적과 맞춤만 돈다.
    보드에서는 재생 도중에 바꿀 수 있지만 여기서는 처음부터 끝까지 같은 값이다. 주지 않으면 지금까지와 같은 결과다.
    hold_frames / cancel_frames: 이어 가기 (KH <이어 가기 ms> <상쇄 ms>, KnownSourcePlayer::setHold. 2026-11-30). 한 번 찾은 뒤에는
    확인이 끊겨도 hold_frames 동안 자리를 이어 가고 (그동안 마스킹이 끊기지 않는다), 상쇄는 마지막 확인에서 cancel_frames 안일 때만
    낸다. hold_frames 를 주지 않으면(0) 지금까지와 같은 결과다.
    search_stagger: 엇갈려 찾기 (KO 의 flags 4, KnownSourceSync::setSearchStagger. 2026-11-25). 못 찾은 동안 표 전체를 훑는 시도를
    한 번 걸러 4행 앞에서 끝나는 고리로 뜬다. 주지 않으면 지금까지와 같은 결과다. 이 시뮬레이터는 훑는 데 걸리는 시간(보드에서
    0.1초쯤)을 흉내 내지 않으므로 '몇 초에 찾나' 는 보드와 다르다 (머리말의 [전경 루프]).
    provisional: 찾자마자 상쇄 (KO 의 flags bit 0). 맞춤이 준비되기 전에도, 잠긴 지 0.15초가 지나고 추적기의 상관이 0.85 이상이면
    표의 drive 를 그대로 낸다. 맞춤은 그동안의 대상 마이크 표본에서 표의 둘째 열을 빼고 배운다: 둘째 열이 'drive 가 대상 마이크에
    만드는 소리' 인 표 (프로필의 takes.ref_correction = drive_at_error) 로만 맞다. 재생별 맞춤이 켜진 닫힌 고리에서만 뜻이 있다.
    mask_early / tail_frames: 마스킹을 잠기자마자 (KNHE) / 풀린 뒤에도 이만큼 (프레임. KO 의 꼬리). hybrid=True 일 때 기록의
    256 자리에만 보인다 (시뮬레이터는 마스킹 소리를 내지 않는다). 셋 다 주지 않으면 지금까지와 같은 결과다.
    x: (frames, 4) int16 녹음 (52 kHz). table: (rows, 4) int16 = reference, correction, drive, errorCorrection.
    taps: J4Feedback 이 쓸 744개 (None 이면 J4Calibration.h 의 값). h_ref / h_err: 스피커 -> J4 / 대상 마이크의
    충격 응답 (path_impulse). None 이면 스피커 소리가 마이크에 닿지 않는다고 친다.
    band_spill: KNL / KNH 의 J4 추적 (False 면 KN). rule: 맞춤을 받아들이는 규칙 (KF). ab_pass: 0, 1(A), 2(B).
    update_every: 전경 루프의 update() 를 몇 프레임마다 부르나. open_loop: KNP (표의 drive 를 처음부터 그대로 낸다).
    hybrid: KNH / KNHA / KNHB 에 소리 없는 마스킹(KM <hp> -99)을 건 것처럼 기록의 gate 열에 256 자리를 찍는다.
    돌려주는 것은 dict: position, drive, gate (프레임마다), err_off, err_on, ref_off, ref_on, spill_err, spill_ref
    (보드 상자 행: k 번째는 프레임 [4k-3 .. 4k] 의 평균), fit, events, locked_seconds, driven_seconds, peak, trace,
    fit_mode (프레임마다: 맞춤 표본을 모은 방식 0 그대로 / 1 둘째 열을 빼고 / 2 모으지 않음),
    provisional_seconds (맞춤이 준비되기 전에 표의 drive 로 열려 있던 시간)."""
    x = np.asarray(x)
    if x.ndim != 2 or x.dtype != np.int16:
        raise ValueError("녹음은 (frames, 채널) int16 이어야 합니다")
    table = np.ascontiguousarray(table, dtype=np.int16)
    count = len(table)
    if table.ndim != 2 or table.shape[1] != 4 or not 8192 <= count <= 262144:
        raise ValueError("표는 (8192~262144행, 4열) int16 이어야 합니다")
    if not 50000 <= fs <= 54000:
        raise ValueError("샘플레이트가 보드의 범위(50000~54000)를 벗어납니다")
    peak_drive = int(np.max(np.abs(table[:, 2].astype(np.int32))))
    if peak_drive > 4096 or peak_drive == 0:                          # soundCommitKnown
        raise ValueError(f"표의 drive 열이 보드가 받는 범위가 아닙니다 (최대 {peak_drive})")
    if ab_pass not in (0, 1, 2) or rule not in (0, 1) or update_every < 1:
        raise ValueError("ab_pass 는 0/1/2, rule 은 0/1, update_every 는 1 이상")
    if not 1 <= int(tail_frames) <= 5 * NATIVE_FS:
        raise ValueError("tail_frames 는 1 프레임 ~ 5초")
    default, sos = default_taps()
    taps = default if taps is None else np.ascontiguousarray(taps, dtype=np.float32)
    if taps.shape != (J4_TAPS,):
        raise ValueError(f"J4 탭은 {J4_TAPS}개여야 합니다")
    paths = []
    for h in (h_ref, h_err):
        h = np.zeros(N_FFT) if h is None else np.ascontiguousarray(h, dtype=np.float64)
        if h.ndim != 1 or len(h) < 2 or len(h) > N_FFT:
            raise ValueError("경로의 충격 응답은 2~4096행이어야 합니다")
        if h[0] != 0.0:
            raise ValueError("경로의 충격 응답은 L >= 1 에서만 값이 있어야 합니다 (path_impulse 를 쓰세요)")
        paths.append(h)
    if len(paths[0]) != len(paths[1]):
        raise ValueError("두 경로의 충격 응답은 길이가 같아야 합니다")
    frames = len(x)
    rows = frames // 4 + 2
    x_ref = np.ascontiguousarray(x[:, ref_ch])
    x_err = np.ascontiguousarray(x[:, err_ch])

    sync_a, adapt_a, player_a, cap_a = (np.zeros(1, SYNC), np.zeros(1, ADAPT), np.zeros(1, PLAYER), np.zeros(1, CAPTURE))
    SY = (sync_a, np.zeros(2, STATE), np.zeros(RING, np.int16), np.zeros(262144 // COARSE_STEP, np.int16),
          np.zeros(MAX_OBS, np.int64), np.zeros(MAX_OBS, np.float32))
    FB = (np.zeros(1, FEED), np.zeros(2 * TAP_END, np.float32), np.zeros((2, 2), np.float32), taps, sos)
    AD = (adapt_a, np.zeros(TRAINING + VALIDATION, np.float32), np.zeros(TRAINING + VALIDATION, np.float32),
          np.zeros(count, np.int16), np.zeros(count, np.int16), np.zeros(TAP_COUNT, np.float32),
          np.zeros(TAP_COUNT, np.float32), np.zeros(TAP_COUNT, np.float32), np.zeros(TAP_COUNT, np.float32),
          np.zeros(TAP_COUNT, np.float32))
    # KnownSourcePlayer::prepare / KnownSourceSync::configure / KnownSourceAdapt::setup / reset
    sync_a["count"][0], sync_a["rate"][0] = count, fs
    adapt_a["count"][0], adapt_a["rule"][0] = count, rule
    player_a["count"][0], player_a["quiet"][0], player_a["adaptive"][0] = count, bool(quiet), bool(adaptive)
    player_a["half_output"][0], player_a["ab_pass"][0], player_a["open"][0] = bool(half_output), ab_pass, bool(open_loop)
    player_a["index"][0] = -1.0
    # KnownSourcePlayer::reset 의 값 (maskTail_ = maskHoldFrames, quietRun_ = settleFrames) 과 그 뒤의 setMaskTail /
    # setMaskEarly / setProvisional. 보드는 provisional 을 하이브리드이고 A/B 가 아닐 때만 켠다.
    player_a["mask_tail"][0], player_a["mask_early"][0] = int(tail_frames), bool(mask_early)
    player_a["provisional"][0] = bool(provisional) and bool(adaptive) and not open_loop and ab_pass == 0
    player_a["quiet_run"][0] = SETTLE_FRAMES
    _sync_reset(SY, FB, bool(band_spill) and not open_loop)
    sync_a["stagger"][0] = bool(search_stagger)                      # reset() 뒤의 setSearchStagger (reset 이 끈다)
    player_a["muted"][0] = bool(muted)                               # reset() 뒤의 setMuted (KS 0)
    if hold_frames:                                                  # reset() 뒤의 setHold (KH. reset 이 끈다)
        _sync_set_hold(SY, int(hold_frames))
        player_a["cancel_hold"][0] = int(cancel_frames)
    _adapt_reset(AD)
    cap_a["capacity"][0] = fs * CAPTURE_SECONDS // 4                 # KnownSourceCapture::start
    trace = np.zeros(int(cap_a["capacity"][0]), TRACE)
    position = np.full(frames, -1.0, np.float32)
    drive = np.zeros(frames, np.int16)
    gate = np.zeros(frames, np.uint8)
    box = np.zeros((rows, 6))
    dg = np.zeros(rows)
    events = np.zeros((512, 3), np.int64)
    attempts = np.zeros((32, 4))
    fit_mode = np.zeros(frames, np.uint8)
    n_events, n_attempts = _run(x_ref, x_err, table, SY, FB, AD, player_a, cap_a, trace, paths[0], paths[1],
                                int(update_every), bool(hybrid) and not open_loop, position, drive, gate, box, dg,
                                events, attempts, fit_mode)

    used_rows = (frames - 1) // 4 + 1 if frames else 0
    adapt, player = adapt_a[0], player_a[0]
    trace = trace[:int(cap_a[0]["count"])].copy()
    if paths[0].any() or paths[1].any():
        _record_box_mics(trace, int(cap_a[0]["first"]), x_ref, x_err, box)
    log = [dict(frame=int(f), seconds=round(float(f) / fs, 4), kind=EVENT_NAMES[int(kind)], value=int(value))
           for f, kind, value in events[:n_events]]
    collected = [e["frame"] for e in log if e["kind"] == "collected"]
    locks = [e["frame"] for e in log if e["kind"] == "lock"]
    driven = drive != 0
    # 맞춤의 확인이 끝날 때마다 한 줄 (동기를 놓쳐 처음부터 다시 맞추면 여러 줄이 된다)
    tried = [dict(frame=int(f), accepted=bool(ok), quality_db=float(q), projection=float(g))
             for f, ok, q, g in attempts[:n_attempts]]
    fit = dict(stage=int(adapt["state"]), stage_name=STAGES[int(adapt["state"])], quality_db=float(adapt["quality"]),
               projection=float(adapt["projection"]), weights=AD[7].copy(), rule=int(rule),
               frame=tried[-1]["frame"] if tried else -1, collected=int(adapt["used"]),
               collect_frame=collected[-1] if collected else -1, peak=int(adapt["peak"]),
               restarts=int(adapt["resets"]), ready=bool(not adaptive or _adapt_ready(AD)), attempts=tried,
               enabled=bool(adaptive) and not open_loop)
    return dict(position=position, drive=drive, gate=gate,
                ref_off=box[:used_rows, 0], ref_on=box[:used_rows, 1], err_off=box[:used_rows, 2],
                err_on=box[:used_rows, 3], spill_ref=box[:used_rows, 4], spill_err=box[:used_rows, 5],
                drive_rows=dg[:used_rows], fit=fit, events=log,
                first_lock_frame=locks[0] if locks else -1,
                locked_seconds=float(np.count_nonzero(position >= 0)) / fs,
                driven_seconds=float(player["driven_frames"]) / fs, peak=int(player["peak_max"]),
                drive_rms=float(np.sqrt(np.mean(drive[driven].astype(np.float64) ** 2))) if driven.any() else 0.0,
                trace=trace, trace_first=int(cap_a[0]["first"]), fit_mode=fit_mode,
                provisional_seconds=float(player["prov_frames"]) / fs,
                confidence=float(SY[1][int(sync_a[0]["active"])]["quality"]), fs=fs, update_every=int(update_every))


def driven_rows(result, rate, settle=0.10, tail=0.025, shortest=0.04):
    """출력이 나간 구간의 행 번호 (상쇄 게이트가 네 프레임 모두 열린 행. 구간마다 앞 0.1초와 끝 0.025초는 뺀다)."""
    gate = result["gate"]
    rows = len(result["err_off"])
    full = np.zeros(rows, bool)
    n = (len(gate) - 1) // 4
    if n > 0:
        full[1:n + 1] = gate[1:4 * n + 1].reshape(n, 4).sum(axis=1) == 4
    edges = np.flatnonzero(np.diff(np.r_[False, full, False].astype(np.int8)))
    keep = []
    for start, end in zip(edges[::2], edges[1::2]):
        start, end = start + int(round(settle * rate)), end - int(round(tail * rate))
        if end - start >= int(round(shortest * rate)):
            keep.append(np.arange(start, end))
    return np.concatenate(keep) if keep else np.zeros(0, np.int64)


def reduction(result, rate, bands):
    """대역별 감소 dB: 출력이 나간 구간에서 err_off (스피커 몫을 뺀 것) 대 err_on (더한 것). 양수 = 줄었다.
    출력이 0.5초도 나가지 않았으면 nan."""
    from scipy import signal
    rows = driven_rows(result, rate)
    if len(rows) < int(0.5 * rate):
        return [float("nan")] * len(bands)
    off, on = result["err_off"], result["err_on"]
    out = []
    for lo, hi in bands:
        sos = signal.butter(4, [lo, hi], btype="bandpass", fs=rate, output="sos")
        before = signal.sosfiltfilt(sos, off)[rows]
        after = signal.sosfiltfilt(sos, on)[rows]
        out.append(float(10 * np.log10(np.mean(before ** 2) / max(np.mean(after ** 2), 1e-30))))
    return out


def read_wav(path):
    """4채널 녹음을 int16 으로 읽는다. 돌려주는 것 ((frames, 4) int16, 샘플레이트)."""
    import soundfile as sf
    x, fs = sf.read(str(path), dtype="int16", always_2d=True)
    if x.shape[1] != 4:
        raise ValueError(f"{path}: 4채널 녹음이 아닙니다")
    return x, fs


def describe(result, bands, name=""):
    """한 재생의 결과를 한 줄로."""
    fs, fit = result["fs"], result["fit"]
    rate = fs / 4
    lock = "위치 못 찾음" if result["first_lock_frame"] < 0 else f"위치 {result['first_lock_frame'] / fs:4.1f}초"
    if not fit["enabled"]:
        state = "맞춤 없음 (표의 drive 그대로)"
    elif not fit["attempts"]:
        state = f"맞춤 {fit['stage_name']} (표본 {fit['collected']})"
    else:
        last = fit["attempts"][-1]                         # 다시 시작했으면 보드의 값은 지워져 있다: 마지막 확인의 값을 쓴다
        state = (f"맞춤 {'통과' if last['accepted'] else '탈락'} {last['frame'] / fs:4.1f}초 · "
                 f"확인 {last['quality_db']:+5.1f} dB · 투영 {last['projection']:5.2f}")
        if fit["restarts"]:
            state += f" · 다시 시작 {fit['restarts']}번 (지금 {fit['stage_name']})"
    text = (f"{name}{lock} · 유지 {result['locked_seconds']:4.1f}초 · {state} · 출력 {result['driven_seconds']:4.1f}초 "
            f"최대 {result['peak']} RMS {result['drive_rms']:.0f}")
    if result["spill_err"].any():
        values = reduction(result, rate, bands)
    else:
        values = [float("nan")] * len(bands)              # 스피커 경로가 없으면 감소를 말할 수 없다
    if not np.all(np.isnan(values)):
        text += " · " + " · ".join(f"{lo:.0f}~{hi:.0f} {v:+5.1f}" for (lo, hi), v in zip(bands, values))
    return text, values


def brief(result, values, name):
    """한 재생의 결과에서 표로 남길 값만 (JSON 에 쓸 수 있는 값). 없는 값은 None."""
    fs, fit = result["fs"], result["fit"]
    last = fit["attempts"][-1] if fit["attempts"] else None
    return dict(file=name, first_lock_s=result["first_lock_frame"] / fs if result["first_lock_frame"] >= 0 else None,
                locked_s=result["locked_seconds"], driven_s=result["driven_seconds"], peak=result["peak"],
                drive_rms=result["drive_rms"], stage=fit["stage_name"], restarts=fit["restarts"],
                accepted=last["accepted"] if last else None, quality_db=last["quality_db"] if last else None,
                projection=last["projection"] if last else None, fit_s=last["frame"] / fs if last else None,
                reduction_db=[None if np.isnan(v) else v for v in values])


def run_files(files, table, bands, say=print, **options):
    """녹음 여러 개를 같은 표로 돌려 표로 낸다. 돌려주는 것: 재생별 (결과 요약 dict)."""
    out = []
    for path in files:
        x, fs = read_wav(path)
        began = time.perf_counter()
        result = simulate(x, table, fs=int(fs), **options)
        text, values = describe(result, bands, f"  {Path(path).name}  ")
        say(text + f"  ({time.perf_counter() - began:.1f}초)")
        out.append(brief(result, values, Path(path).name))
    summarize(out, bands, say)
    return out


def summarize(out, bands, say=print):
    good = np.array([r["reduction_db"] for r in out if None not in r["reduction_db"]], dtype=np.float64)
    driven = sum(1 for r in out if r["driven_s"] > 0.5)
    if len(good):
        say(f"  중앙값 ({len(good)}/{len(out)} 재생에서 출력이 나갔다): "
            + " · ".join(f"{lo:.0f}~{hi:.0f} Hz {v:+.1f} dB" for (lo, hi), v in zip(bands, np.median(good, axis=0))))
    else:
        say(f"  출력이 나간 재생 {driven}/{len(out)}개 (감소는 스피커 경로를 줘야 나온다)" if driven
            else f"  출력이 나간 재생이 없다 ({len(out)}개)")


def loo(files, speaker, cutoff, bands, say=print, percentile=99.5, drive_scale=None, error_ch=None, **options):
    """한 재생을 빼고 만든 평균으로 표를 만들어 그 재생에 돌린다 (정직한 예상값).
    make_b_template 의 맞춤과 make_takes_asset.build_table 을 쓴다."""
    if str(HOST) not in sys.path:
        sys.path.insert(0, str(HOST))
    import make_b_template as M
    import make_takes_asset as T
    rows_wanted = getattr(T, "ROWS", 208332)
    error_ch = int(speaker["error_channel"]) if error_ch is None else int(error_ch)      # 1..4
    ref_ch = int(speaker["ref_channel"]) if "ref_channel" in speaker else 4
    loaded = [M.load(p) for p in files]
    fs = loaded[0][1]
    rate = fs / 4
    n = min(d.shape[1] for d, _ in loaded)
    aligned, _, _, have = M.align([d[:, :n] for d, _ in loaded], rate, say=lambda *_: None)
    a0, a1 = M.b_span(aligned, have, rate)
    judge = M.bandpass(aligned[:, 3, a0:a1], *M.JUDGE_BAND, rate)[:, 300:-300]
    corr = np.corrcoef(judge)
    typical = np.array([np.median(np.delete(corr[k], k)) for k in range(len(files))])
    used = [k for k in range(len(files)) if typical[k] >= 0.5]
    lo = max(0, a0 - int(0.5 * rate))
    h_ref, h_err = speaker_impulses(speaker)
    taps = taps_from_impulse(np.fft.irfft(np.asarray(speaker["g_ref"]), N_FFT))
    out = []
    for k, path in enumerate(files):
        others = [g for g in used if g != k]
        template = aligned[others][:, :, lo:lo + rows_wanted + 8].mean(axis=0)
        table, info = T.build_table(template, fs, cutoff, speaker, error_ch=error_ch, percentile=percentile,
                                    drive_scale=drive_scale)
        x, _ = read_wav(path)
        began = time.perf_counter()
        result = simulate(x, table, ref_ch=ref_ch - 1, err_ch=error_ch - 1, taps=taps, h_ref=h_ref, h_err=h_err,
                          fs=int(fs), **options)
        mark = "" if k in used else "  (평균에 넣지 않은 재생)"
        text, values = describe(result, bands, f"  {k + 1:2d}  ")
        say(text + f"  ({time.perf_counter() - began:.1f}초)" + mark)
        out.append(dict(brief(result, values, Path(path).name), in_average=k in used,
                        drive_scale=info.get("drive_scale"), table_peak=int(np.max(np.abs(table[:, 2].astype(np.int32))))))
    summarize(out, bands, say)
    return out


def parse_bands(text):
    """ "160-350,350-500" -> [(160.0, 350.0), (350.0, 500.0)]"""
    bands = []
    for part in text.split(","):
        lo, hi = part.split("-")
        bands.append((float(lo), float(hi)))
    return bands


def main(argv=None):
    ap = argparse.ArgumentParser(description="보드의 알려진 음원 처리를 PC 에서 그대로 돌려 본다 (닫힌 고리)")
    ap.add_argument("--profile", help="표의 프로필 (.json, 같은 이름의 .pcm 이 옆에 있어야 한다)")
    ap.add_argument("--speaker", help="스피커 경로 (speaker_path.py 가 만든 .npz). 없으면 스피커 소리가 마이크에 닿지 않는다고 친다")
    ap.add_argument("--wav", help="녹음 하나 (4채널 52 kHz)")
    ap.add_argument("--takes", help='녹음 여러 개 (예: "takes/B_*.wav")')
    ap.add_argument("--loo", action="store_true", help="한 재생을 빼고 만든 표로 그 재생에 돌린다 (--speaker 필요, --profile 은 쓰지 않는다)")
    ap.add_argument("--cutoff", type=float, default=700.0, help="--loo 에서 상쇄가 맡는 위쪽 끝 (Hz)")
    ap.add_argument("--drive-scale", type=float, help="--loo 에서 스피커로 내는 비율을 직접 준다")
    ap.add_argument("--rule", type=int, choices=(0, 1), help="맞춤을 받아들이는 규칙 (기본: 프로필의 fit_rule, --loo 는 1)")
    ap.add_argument("--ab", type=int, choices=(0, 1, 2), default=0, help="A/B 교차 (1 = KNHA, 2 = KNHB)")
    ap.add_argument("--half", action="store_true", help="출력 50%% (KNL50)")
    ap.add_argument("--quiet", action="store_true", help="스피커를 끈다 (KB4 의 quiet)")
    ap.add_argument("--update-every", type=int, default=32, help="전경 루프의 update() 를 몇 프레임마다 부르나 (기본 32)")
    ap.add_argument("--bands", default=",".join(f"{lo:.0f}-{hi:.0f}" for lo, hi in BANDS), help="감소를 볼 대역")
    ap.add_argument("--json", help="결과 요약을 이 파일에 쓴다")
    a = ap.parse_args(argv)
    bands = parse_bands(a.bands)

    def find(pattern):
        """녹음을 찾는다: 지금 폴더 기준, 없으면 firmware_anc/trial 기준."""
        found = sorted(glob.glob(pattern))
        if not found and not Path(pattern).is_absolute():
            found = sorted(glob.glob(str(FOLDER / pattern)))
        return found

    speaker = load_speaker(a.speaker) if a.speaker else None
    options = dict(half_output=a.half, ab_pass=a.ab, quiet=a.quiet, update_every=a.update_every)
    if a.loo:
        if speaker is None:
            ap.error("--loo 에는 --speaker 가 필요합니다")
        files = find(a.takes or str(FOLDER / "takes" / "B_*.wav"))
        if len(files) < 4:
            ap.error("녹음이 네 개 이상 필요합니다")
        rule = 1 if a.rule is None else a.rule
        print(f"하나씩 빼고 본 예상 ({a.cutoff:g} Hz 아래를 상쇄, 규칙 {rule}, 녹음 {len(files)}개):")
        out = loo(files, speaker, a.cutoff, bands, drive_scale=a.drive_scale, rule=rule, **options)
    else:
        if not a.profile or not (a.wav or a.takes):
            ap.error("--profile 과 --wav (또는 --takes) 가 필요합니다")
        path = Path(a.profile)
        if not path.exists() and (FOLDER / path).exists():
            path = FOLDER / path
        table, config = load_profile(path)
        settings = profile_settings(config)
        cutoff = settings.pop("cutoff")
        if a.rule is not None:
            settings["rule"] = a.rule
        if speaker is not None:
            settings["h_ref"], settings["h_err"] = speaker_impulses(speaker)
        files = find(a.wav or a.takes)
        if not files:
            ap.error("녹음을 찾지 못했습니다")
        print(f"{path.name}: {len(table)}행, 기준 J{settings['ref_ch'] + 1}, 대상 J{settings['err_ch'] + 1}, "
              f"규칙 {settings['rule']}, J4 탭 {'프로필' if settings['taps'] is not None else 'J4Calibration.h'}"
              + (f", 상쇄 {cutoff:g} Hz 아래" if cutoff else "")
              + ("" if speaker is not None else "  (스피커 경로 없음: 감소는 나오지 않는다)"))
        out = run_files(files, table, bands, **settings, **options)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(bands=bands, results=out), ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
