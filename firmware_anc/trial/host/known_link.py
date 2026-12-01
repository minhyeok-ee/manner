"""통합 모드(detector/demo_scope.py)가 보드를 준비시키는 길: 파일 확인 -> 보드 확인 -> 설정 전송 -> 시작 명령
=====================================================================================
[하는 일]
  load_plan          : 파일만 읽는다. 표(B_takes700.json / .pcm)가 화면이 쓰는 평균 파형, 마이크, 대역, 가장 최근에 잰 스피커
                       경로로 만든 것인지 보고, 보드에 보낼 것을 한데 모은다 (Plan). 맞지 않으면 PlanError: 그 글이 콘솔에 적을 말이다.
  upload             : 열려 있는 포트로 X, ? (보드 확인) -> KO (꼬리 / 찾자마자 상쇄 / 엇갈려 찾기) -> KW 24줄, KWU, KF -> KB4 + 표 + KJ
                       -> KMC (보드에 물소리가 없으면 KC + 바이트 + KCJ + KMC) 또는 KM. known_source.run 이 보내던 순서 그대로다.
                       엇갈려 찾기(load_plan 의 search_stagger, 기본은 꺼짐)를 청했는데 보드의 펌웨어가 그 값을 모르면 (ERR KO)
                       그 값만 빼고 KO 를 다시 보낸 뒤 그대로 이어 간다: 돌려주는 dict 의 search_stagger 가 거짓이고 lines 에 한 줄이 든다.
  start              : KNVE (B 를 찾자마자 물소리) 또는 KNV (상쇄가 시작될 때 물소리) 를 쓴다. 답은 부른 쪽이 읽는다.
  check_first_status : 시작 뒤의 첫 SD1 이 요청한 설정과 같은지 본다.
  select_clip / lv_command : 판정 모드(--h7-mask)에서 물소리를 고르고 LVC / LV 줄을 만든다.
[약속]
  - 포트를 열지 않는다 (열려 있는 serial.Serial 을 받아 쓴다). 스레드를 만들지 않는다. 화면에 아무것도 찍지 않는다.
  - upload / select_clip 이 내는 예외는 BoardRefused (한국어 글, .fatal), Stopped, 포트의 OSError 뿐이다.
    BoardRefused 의 글(str)은 화면에 적는 말이다. 화면에 내지 않을 자세한 글은 .detail 에 둔다 (부른 쪽이 콘솔에 적는다).
  - X 는 보드 확인에서 한 번만 보낸다. U 는 보내지 않는다. 끝낼 때의 X 는 부른 쪽(읽는 스레드)이 보낸다.
  - anc_link / known_source / mcu_sound 를 불러 쓰지 않는다: 화면은 detector 폴더를 경로의 맨 앞에 두고 도는데, 그 폴더에
    같은 이름의 다른 파일이 있다. nature_clip 은 이 파일 옆의 것을 경로로 읽는다. sys.path 는 건드리지 않는다.
  - '통로 / 글줄 / 보드 상태' 부분은 기준 모델(protocol.py)을 그대로 옮긴 것이다. demo_scope.py 와 시험의 가짜 보드가 같이 쓴다.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import time
import zlib

import numpy as np

_spec = importlib.util.spec_from_file_location("known_link_nature_clip", Path(__file__).with_name("nature_clip.py"))
nature_clip = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nature_clip)

# ==== 기준 모델(protocol.py) 그대로: 여기부터 ====
# ---------------------------------------------------------------------------------------------------- 상수
NATIVE_FS = 52083                 # 보드의 오디오 속도 (프레임/초). rx / frame 필드의 단위
VIEW_FS = NATIVE_FS / 2.0         # 화면용 스트림 (두 프레임 평균)
ROW_RATE = NATIVE_FS / 4.0        # 표의 행 (known_index 의 단위)
FRAME_BYTES = 12                  # A5 5A, seq u16 LE, int16 LE x 4 (J1..J4)
BATCH_FRAMES = 128                # 한 묶음 = 8블록 x 16프레임 = 1536바이트. 글줄은 묶음과 묶음 사이에만 온다
BATCH_BYTES = BATCH_FRAMES * FRAME_BYTES
LINE_MAX = 1023                   # 글줄 하나의 최대 바이트 (줄바꿈 포함). 넘는 줄은 보드가 버린다 (log_drops)
RING_BLOCKS = 8192                # 통합 모드에서 스트림이 쓰는 SDRAM 블록 수 (5.03초). 나머지 8192블록은 재생별 맞춤의 자리
TAGS = ("SD1", "DET", "ACT", "AUDIO_FAULT", "METER", "OK", "ERR")      # 통로에 올 수 있는 글줄의 첫 낱말 (새 것은 없다)

START_EARLY, START_LATE = "KNVE", "KNV"       # 마스킹을 B 를 찾자마자 / 상쇄가 시작될 때
FLAG_CANCEL_AT_LOCK = 1           # KO 의 flags bit 0: 찾자마자 상쇄 (표의 둘째 열이 drive_at_error 일 때만 보낸다)
FLAG_LONG_FADE = 2                # KO 의 flags bit 1: 클립을 629 ms 에 걸쳐 내린다 (기본 315 ms)
FLAG_SEARCH_STAGGER = 4           # KO 의 flags bit 2: 엇갈려 찾기 (못 찾은 동안 표를 훑는 시도를 한 번 걸러 4행 옮겨 뜬다).
                                  # 2026-11-25 의 펌웨어 소스부터 있다. 그 전의 펌웨어(flags 0~3)는 이 값에 ERR KO 로 답하고 아무것도 바꾸지 않는다
FLAGS_MAX = 7                     # KO 의 flags 의 위쪽 끝 (세 비트)
TAIL_MS_MIN, TAIL_MS_MAX, TAIL_MS_OLD, TAIL_MS_DEFAULT = 300, 5000, 300, 1500
FIT_SAMPLES = 31902               # known_n 의 끝값 (26042 + 5860)
STAGE_NAMES = ("collect", "fit", "validate", "render", "done", "rejected")          # known_stage 0..5
STAGE_KO = ("듣는 중", "준비 중", "준비 중", "상쇄", "상쇄", "이번 소리는 상쇄하지 않는다")       # 화면에 써도 되는 말만

# 보드가 시작 명령을 거절할 때의 답 -> 화면 / 콘솔에 적을 말 (D 장 5절). 고칠 수 없는 것(fatal)은 다시 시도하지 않는다
REFUSALS = {
    "ERR K": ("이 펌웨어에는 통합 모드가 없다 (firmware_anc 를 새로 올린다)", True),
    "ERR CMD": ("이 펌웨어에는 통합 모드가 없다 (firmware_anc 를 새로 올린다)", True),
    "ERR KO": ("보드가 꼬리 / 상쇄 설정을 받지 않았다 (값이 범위 밖이다)", True),
    "ERR IDLE": ("보드가 앞의 모드에서 나오지 않았다 (RESET 을 한 번 누른다)", False),
    "ERR AUDIO": ("보드 오디오 오류 (RESET 을 한 번 누른다)", True),
    "ERR KB": ("보드가 올린 자료를 둘 메모리를 잡지 못했다 (RESET 을 한 번 누른다)", True),
    "ERR KJ": ("올린 자료가 전송 중에 달라졌다 (다시 시도한다)", False),
    "ERR DATA_TIMEOUT": ("자료 전송이 도중에 끊겼다 (다시 시도한다)", False),
    "ERR KN_PROFILE": ("보드가 이 자료를 받지 않는다 (설정을 다시 돌린다)", True),
    "ERR KM": ("마스킹이 정해지지 않았다", True),
    "ERR KN": ("보드에 올린 자료가 없다 (다시 시도한다)", False),
    "ERR KN_RAM": ("보드의 메모리가 모자란다 (RESET 을 한 번 누른다)", True),
    "ERR LVC": ("보드에 물소리가 없거나 달라졌다 (다시 시도한다)", False),
    "ERR MODE": ("보드가 다른 모드에 있다 (RESET 을 한 번 누른다)", False),
}
# 보드를 확인하는 첫 단계(X, ?)에서 생기는 일 -> (화면에 적을 말, fatal). 영어로 된 예외 글이 화면에 나가지 않게 여기서 정한다
NO_STOP_ACK = ("보드가 X 에 답하지 않는다 (포트가 맞는지 보고, 보드의 RESET 을 한 번 누른다)", False)
NOT_ANC = ("이 보드에는 firmware_anc 가 올라가 있지 않다 (다른 펌웨어일 수 있다). firmware_anc 를 올린 뒤 다시 시작한다", True)
WRONG_RATE = ("보드의 샘플레이트 또는 출력 지연이 다르다 (firmware_anc 를 새로 올린다)", True)
# 시작 뒤 첫 SD1 의 필드 이름 -> 화면에 적을 말 (필드 이름을 그대로 화면에 내지 않는다)
STATUS_KO = {
    "ready": "오디오 준비", "fault": "오디오 오류", "mode": "모드", "controller": "제어 방식", "known_ref": "기준 마이크",
    "known_error": "대상 마이크", "known_frames": "자료 길이", "known_quiet": "무음 기준", "known_adaptive": "재생별 맞춤",
    "known_band_spill": "J4 보정", "known_taps": "J4 탭", "known_fit_rule": "맞춤 규칙", "known_output_percent": "출력 %",
    "known_ab": "교차 시험", "known_mask": "마스킹", "mask_hp": "마스킹 아래 끝 Hz", "mask_db": "마스킹 레벨 dB",
    "mask_clip": "물소리",
}


# ---------------------------------------------------------------------------------------------------- 명령
def ko_command(tail_ms, flags=0):
    """'KO <tail_ms> <flags>'. Idle 에서만. 다음 시작 명령(KN*) 한 번에만 쓰이고, 그 시작과 X 가 지운다.
    flags 는 0~7 (FLAG_CANCEL_AT_LOCK | FLAG_LONG_FADE | FLAG_SEARCH_STAGGER)."""
    tail_ms, flags = int(tail_ms), int(flags)
    if not TAIL_MS_MIN <= tail_ms <= TAIL_MS_MAX or not 0 <= flags <= FLAGS_MAX:
        raise ValueError("KO: tail_ms 는 300~5000, flags 는 0~7")
    return f"KO {tail_ms} {flags}"


def ko_reply(tail_ms, flags=0):
    return "OK " + ko_command(tail_ms, flags)


# 스피커 끄기 / 켜기 (KS 0 / KS 1, 2026-11-30 의 펌웨어 소스부터). 통합 모드가 도는 동안에 보낸다: 보드는 상쇄 출력과 물소리를
# 내지 않고 (추적과 화면용 스트림은 그대로), 답 'OK KS 0' / 'OK KS 1' 을 글줄 통로로 보낸다. 그 전의 펌웨어는 통합 모드에서
# 이 줄에 'ERR MODE' 로 답하고 아무것도 바꾸지 않는다.
KS_OFF, KS_ON = "OK KS 0", "OK KS 1"
KS_UNKNOWN = ("ERR MODE", "ERR KS")
NO_SPEAKER_SWITCH = "보드의 펌웨어에 스피커 끄기가 아직 없다 (KS 를 받지 않는다): 스피커는 켜진 채로 돈다"


def ks_command(on):
    """'KS 1' (스피커 켜기) / 'KS 0' (끄기). 통합 모드(KNV / KNVE)가 도는 동안에만 보낸다."""
    return f"KS {1 if on else 0}"


def kh_command(hold_ms, cancel_ms):
    """'KH <hold_ms> <cancel_ms>'. Idle 에서만. KO 처럼 다음 시작 명령(KN*) 한 번에만 쓰이고, 그 시작과 X 가 지운다."""
    hold_ms, cancel_ms = int(hold_ms), int(cancel_ms)
    if not HOLD_MS_MIN <= cancel_ms <= hold_ms <= HOLD_MS_MAX:
        raise ValueError("KH: 250 <= 상쇄 ms <= 이어 가기 ms <= 5000")
    return f"KH {hold_ms} {cancel_ms}"


def kh_reply(hold_ms, cancel_ms):
    return "OK " + kh_command(hold_ms, cancel_ms)


def tail_frames(tail_ms):
    """보드가 꼬리를 세는 프레임 수 (정수 나눗셈). 300 -> 15624 = 지금의 maskHoldFrames (52083 * 3 / 10)."""
    return int(tail_ms) * NATIVE_FS // 1000


def start_command(early=True):
    return START_EARLY if early else START_LATE


# ---------------------------------------------------------------------------------------------------- 프레임
def pack_frames(first_seq, pcm):
    """pcm: (n, 4) int16 (절반 속도). seq = (first_seq + i) & 0xFFFF. 반환: 12 * n 바이트."""
    pcm = np.asarray(pcm, dtype="<i2").reshape(-1, 4)
    out = np.zeros((len(pcm), FRAME_BYTES), dtype=np.uint8)
    out[:, 0], out[:, 1] = 0xA5, 0x5A
    seq = (int(first_seq) + np.arange(len(pcm))) & 0xFFFF
    out[:, 2], out[:, 3] = seq & 0xFF, seq >> 8
    out[:, 4:] = pcm.view(np.uint8).reshape(-1, 8)
    return out.tobytes()


def half_rate(native):
    """보드가 화면용으로 줄이는 셈: 이웃한 두 프레임의 (a + b) >> 1 (음수도 아래로 내림). native: (2n, 4) int16."""
    x = np.asarray(native, dtype=np.int32).reshape(-1, 2, 4)
    return ((x[:, 0] + x[:, 1]) >> 1).astype("<i2")


def seq_of_frame(frame):
    """보드의 프레임 번호(rx, ACT 의 frame) -> 그 프레임이 든 스트림 샘플의 seq."""
    return (int(frame) >> 1) & 0xFFFF


def demux(data):
    """기준 가르기 (시험용. 손상된 통로를 되살리는 일은 하지 않는다).
    경계에서 첫 바이트가 A5 면 12바이트 프레임, 아니면 줄바꿈까지 글줄. 반환: (항목들, 남은 바이트).
    항목: ("frame", seq, (j1, j2, j3, j4)) 또는 ("line", 글). 어긋나면 ValueError."""
    items, i, n = [], 0, len(data)
    while i < n:
        if data[i] == 0xA5:
            if n - i < FRAME_BYTES:
                break
            if data[i + 1] != 0x5A:
                raise ValueError(f"{i}: A5 뒤가 5A 가 아니다")
            seq = data[i + 2] | (data[i + 3] << 8)
            items.append(("frame", seq, tuple(int(v) for v in np.frombuffer(bytes(data[i + 4:i + 12]), dtype="<i2"))))
            i += FRAME_BYTES
            continue
        j = data.find(b"\n", i)
        if j < 0:
            if n - i > LINE_MAX:
                raise ValueError(f"{i}: 줄바꿈 없는 글이 {LINE_MAX} 바이트를 넘는다")
            break
        if j - i + 1 > LINE_MAX:
            raise ValueError(f"{i}: 글줄이 {LINE_MAX} 바이트를 넘는다")
        text = bytes(data[i:j]).decode("ascii").rstrip("\r")
        if text and text.split(" ", 1)[0] not in TAGS:
            raise ValueError(f"{i}: 모르는 글줄 {text[:40]!r}")
        items.append(("line", text))
        i = j + 1
    return items, bytes(data[i:])


def check_interleave(items):
    """글줄이 묶음(128프레임) 사이에만 있는가. 처음의 답 / 상태 줄 다음부터 본다. 어긋난 자리의 목록을 돌려준다."""
    bad, run = [], 0
    for k, item in enumerate(items):
        if item[0] == "frame":
            run += 1
        else:
            if run % BATCH_FRAMES:
                bad.append(k)
            run = 0
    return bad


# ---------------------------------------------------------------------------------------------------- 글줄
# 알려진 음원 모드(mode=known_B)의 SD1 줄: 필드의 이름과 순서 (2026-11-24 의 펌웨어 그대로. 이 작업은 바꾸지 않는다).
# mask_frames / mask_peak_max 는 두 번 나온다: 뒤의 것이 이번에 고른 마스킹(잡음 또는 클립)의 값이다 (읽을 때 뒤의 값이 남는다).
SD1_KNOWN_FIELDS = (
    "fs ready fault mode calibrated output action ref gain_db mask_gain_db mask_peak mask_peak_max mask_frames tone_frames "
    "mask_armed zone_veto zone_target delay rx drops irq_max_us infer_max_us log_drops profile urine_min fart_min "
    "anc_gain_db anc_gain_target_db anc_peak anc_peak_max "
    "controller known_ref known_error known_frames known_quiet known_lock known_index known_conf known_ppm known_peak "
    "known_peak_max known_driven known_adaptive known_fit known_gate known_stage known_n known_quality known_band_spill "
    "known_output_percent known_ab "
    "known_mask mask_on mask_hp mask_db mask_frames mask_peak_max "
    "known_open known_taps known_fit_rule known_proj mask_clip").split()
LINE_RE = re.compile(r"(SD1|DET|ACT|AUDIO_FAULT|METER|OK|ERR)(?: ([ -~]*))?")


def pairs(line):
    """'TAG a=1 b=2' -> [(a, 1), (b, 2)] (순서대로, 겹치는 이름도 그대로)."""
    return [tuple(piece.split("=", 1)) for piece in line.split()[1:] if "=" in piece]


def fields(line):
    """mcu_sound.fields 와 같다: 겹치는 이름은 뒤의 값."""
    return dict(pairs(line))


def parse(line):
    """글줄 하나 -> dict 또는 None (모르는 줄 / 깨진 줄).
      SD1 (mode=known_B) : tag, known=True, rx, fault, lock, index(행, 못 찾았으면 -1), conf, stage(0..5), n, fit, gate,
                           proj, quality, mask(마스킹을 쓰는 재생인가), mask_on(포락선이 0 이 아님 = 소리가 나는 중),
                           mask_clip, driven, peak_max, log_drops, irq_max_us, raw(모든 필드)
      SD1 (그 밖의 모드)  : tag, known=False, rx, fault, mode, mask_clip(있을 때), raw
      ACT                : tag, frame, action ("anc" = 상쇄 출력이 열렸다, "mask", "none", ...)
      OK / ERR           : tag, text (줄 전체. 예: "OK KNVE", "ERR KN_PROFILE")
      DET / METER / AUDIO_FAULT : tag, raw"""
    line = line.strip()
    m = LINE_RE.fullmatch(line)
    if not m:
        return None
    tag = m.group(1)
    if tag in ("OK", "ERR"):
        return dict(tag=tag, text=line)
    raw = fields(line)
    try:
        if tag == "ACT":
            return dict(tag=tag, frame=int(raw["frame"]) & 0xFFFFFFFF, action=raw["action"], raw=raw)
        if tag != "SD1":
            return dict(tag=tag, raw=raw)
        out = dict(tag=tag, known=raw.get("mode") == "known_B", mode=raw.get("mode", ""), rx=int(raw["rx"]) & 0xFFFFFFFF,
                   fault=raw.get("fault") == "1", raw=raw)
        if "mask_clip" in raw:
            out["mask_clip"] = raw["mask_clip"] == "1"
        if out["known"]:
            out.update(lock=raw["known_lock"] == "1", index=float(raw["known_index"]), conf=float(raw["known_conf"]),
                       stage=int(raw["known_stage"]), n=int(raw["known_n"]), fit=raw["known_fit"] == "1",
                       gate=raw["known_gate"] == "1", proj=float(raw["known_proj"]), quality=float(raw["known_quality"]),
                       mask=raw["known_mask"] == "1", mask_on=raw["mask_on"] == "1", driven=int(raw["known_driven"]),
                       peak_max=int(raw["known_peak_max"]), log_drops=int(raw["log_drops"]),
                       irq_max_us=int(raw["irq_max_us"]))
            if not 0 <= out["stage"] <= 5:
                return None
        return out
    except (KeyError, ValueError):
        return None


def event_key(lock, gate, mask_on, stage):
    """보드가 '바뀌면 바로 SD1 을 보내는' 네 값의 묶음. 이 값이 마지막으로 보낸 줄의 것과 다르면 (50 ms 간격을 두고) 보낸다."""
    return int(bool(lock)) | (int(bool(gate)) << 1) | (int(bool(mask_on)) << 2) | (int(stage) << 3)


SD1_DEFAULTS = dict(
    fs=52083, ready=1, fault=0, mode="known_B", calibrated=0, output=0, action="none", ref=4, gain_db="3.0",
    mask_gain_db="3.0", mask_peak=0, mask_peak_max=0, mask_frames=0, tone_frames=0, mask_armed=1, zone_veto=0,
    zone_target="center", delay=96, rx=0, drops=0, irq_max_us=202, infer_max_us=369040, log_drops=0, profile="playback",
    urine_min="-0.400000", fart_min="2.751535", anc_gain_db="0.00", anc_gain_target_db="0.00", anc_peak=0, anc_peak_max=0,
    controller="preview", known_ref=4, known_error=2, known_frames=208332, known_quiet=0, known_lock=0,
    known_index="-1.000", known_conf="0.0000", known_ppm="0.000", known_peak=0, known_peak_max=0, known_driven=0,
    known_adaptive=1, known_fit=0, known_gate=0, known_stage=0, known_n=0, known_quality="-100.000", known_band_spill=1,
    known_output_percent=100, known_ab=0, known_mask=1, mask_on=0, mask_hp=800, mask_db="2.0",
    known_open=0, known_taps=1, known_fit_rule=1, known_proj="0.000", mask_clip=1)


def sd1_known(rx, lock=False, index=-1.0, conf=0.0, stage=0, n=0, gate=False, proj=0.0, mask_on=False, fault=False,
              quality=-100.0, driven=0, peak_max=0, mask_frames2=0, mask_peak_max2=0, **other):
    """가짜 보드가 쓸 known 모드의 SD1 줄 (줄바꿈 없이). 필드 순서와 소수 자릿수는 펌웨어와 같다.
    other: SD1_DEFAULTS 의 값을 바꿀 것 (예: known_frames=..., mask_db="2.0", mask_clip=0, known_mask=1)."""
    v = dict(SD1_DEFAULTS)
    v.update(other)
    fit = stage in (3, 4) and lock or other.get("known_fit") in (1, "1")
    v.update(rx=int(rx) & 0xFFFFFFFF, fault=int(bool(fault)), output=int(bool(gate)), action="anc" if gate else "none",
             known_lock=int(bool(lock)), known_index=f"{float(index):.3f}", known_conf=f"{float(conf):.4f}",
             known_stage=int(stage), known_n=int(n), known_gate=int(bool(gate)), known_fit=int(bool(fit)),
             known_proj=f"{float(proj):.3f}", known_quality=f"{float(quality):.3f}", mask_on=int(bool(mask_on)),
             known_driven=int(driven), known_peak_max=int(peak_max))
    parts, seen = ["SD1"], set()
    for name in SD1_KNOWN_FIELDS:
        second = name in seen
        seen.add(name)
        if second:
            value = mask_frames2 if name == "mask_frames" else mask_peak_max2
        else:
            value = v[name]
        parts.append(f"{name}={value}")
    return " ".join(parts)


def act_line(frame, action):
    return (f"ACT frame={int(frame) & 0xFFFFFFFF} action={action} calibrated=0 mask_gain_db=3.0 mask_peak=0 "
            "mask_peak_max=0 mask_frames=0 tone_frames=0")


def expected_status(frames, ref=4, error=2, fit_rule=1, mask_hp=800.0, mask_db=2.0, clip=True):
    """시작 뒤의 첫 SD1 이 지녀야 할 필드 (known_source.run 이 확인하던 것과 같다)."""
    return dict(ready="1", fault="0", mode="known_B", controller="preview", known_ref=str(ref), known_error=str(error),
                known_frames=str(frames), known_quiet="0", known_adaptive="1", known_band_spill="1", known_taps="1",
                known_fit_rule=str(fit_rule), known_output_percent="100", known_ab="0", known_mask="1",
                mask_hp=f"{float(mask_hp):.0f}", mask_db=f"{float(mask_db):.1f}", mask_clip="1" if clip else "0")


def status_mismatch(raw, expected):
    """첫 SD1 의 필드 가운데 요청과 다른 것: [(이름, 받은 값, 바란 값)]."""
    return [(k, raw.get(k), v) for k, v in expected.items() if raw.get(k) != v]


def mismatch_text(wrong):
    """status_mismatch 의 결과 -> 화면에 적을 말. 예: '물소리 0 (요청 1)'. 필드 이름은 STATUS_KO 의 말로 바꾼다."""
    return ", ".join(f"{STATUS_KO.get(name, '설정')} {'없음' if got is None else got} (요청 {want})"
                     for name, got, want in wrong)


# ---------------------------------------------------------------------------------------------------- 프레임 번호 <-> 받은 샘플
MAP_BACK = int(0.3 * VIEW_FS)     # 7812. 글줄의 프레임은 마지막으로 받은 프레임보다 이만큼까지만 앞선 것일 수 있다 (보드는 글줄을
                                  # 프레임 묶음보다 먼저 보낸다: 실제로는 한 묶음 = 128샘플을 넘지 않는다)
SEQ_SPAN = 0x10000                # seq 가 한 바퀴 도는 샘플 수 (2.52초)
NO_SPAN = 1 << 31                 # rx >> 1 이 한 바퀴 도는 샘플 수 (22.9시간)
PRELOCK_QUIET_S = 0.5             # 찾기 직전의 0.35초로 자리를 재려면 스피커가 이만큼은 조용했어야 한다 (0.35초 + 울림의 여유)


def ring_index_of_frame(frame, ring_total, last_seq):
    """보드의 프레임 번호가 '받은 스트림 샘플의 번호'로는 몇 번인가 (seq 16비트만으로 셈하는 간단한 꼴: 시험과 가짜 보드용).
    ring_total: 지금까지 받은 스트림 샘플 수 (마지막으로 받은 샘플의 번호 = ring_total - 1), last_seq: 그 샘플의 seq.
    ±1.25초 안에서만 맞다. 화면(KnownState)은 이것을 쓰지 않는다: 보드에 밀린 프레임이 1.25초를 넘으면 2.52초 어긋나기 때문이다."""
    d = (seq_of_frame(frame) - int(last_seq)) & 0xFFFF
    if d >= 0x8000:
        d -= 0x10000
    return int(ring_total) - 1 + d


def advance_no(no, prev_seq, seq):
    """받는 쪽(MuxReader)이 이어 붙이는 스트림 샘플 번호. no: 직전에 받은 프레임의 번호 (None = 이 세션의 첫 프레임),
    prev_seq / seq: 직전 / 이번 프레임의 seq. 첫 프레임은 그 seq 가 번호이고, 그 뒤로는 seq 의 차이(16비트)만큼 는다
    (놓친 프레임도 센다). 파이썬 정수라 넘치지 않는다. 한 번에 65536샘플 이상을 놓치면 그만큼 모자라게 된다 (KnownState 가 알아챈다)."""
    if no is None or prev_seq is None:
        return int(seq) & 0xFFFF
    return int(no) + ((int(seq) - int(prev_seq)) & 0xFFFF)


class KnownState:
    """보드가 보낸 글줄로 따라가는 통합 모드의 상태 (Qt 를 쓰지 않는다. 한 스레드에서만 부른다. 세션마다 새로 만든다).
    feed(parsed, wall, ring_total, last_no) 는 그 줄로 생긴 사건의 이름들을 돌려준다:
      "lock" "unlock" "gate_on" "gate_off" "mask_on" "mask_off" "stage" "play" "fault"
      ring_total = 그 줄을 받을 때까지 받은 스트림 샘플 수, last_no = 마지막으로 받은 프레임의 이어 붙인 번호
      (advance_no 의 규칙. 그 세션에서 프레임을 아직 받지 못했으면 None).
    읽는 값: seen(known SD1 을 받았다) lock gate mask_on stage n conf proj fault mask mask_clip index rx wall
             ring_rx(그 줄의 rx 가 받은 샘플로는 몇 번인가. 아직 받지 않은 샘플이면 ring_total 보다 크다)
             lock_ring gate_ring unlock_ring mask_off_ring plays rejected(이번 재생의 맞춤이 탈락) lines(받은 known SD1 수)
             quiet_ring(스피커가 마지막으로 조용해진 줄의 샘플 번호. 이 세션에서 낸 적이 없으면 None)
             lock_quiet(가장 최근의 찾음: 그 직전 PRELOCK_QUIET_S 동안 스피커가 조용했다 = 그 구간으로 자리를 재도 된다)
             anchors(프레임 번호와 받은 샘플을 다시 맞춘 횟수. 1 이 정상)"""
    STALE_S = 2.5                 # 이 시간 동안 SD1 이 없으면 상태를 믿지 않는다 (보드는 1초마다 보낸다)

    def __init__(self):
        self.seen = False
        self.lock = self.gate = self.mask_on = self.fault = self.mask = self.mask_clip = False
        self.stage, self.n, self.conf, self.proj, self.index = 0, 0, 0.0, 0.0, -1.0
        self.rx = self.ring_rx = None
        self.wall = None
        self.lock_ring = self.gate_ring = self.unlock_ring = self.mask_off_ring = self.quiet_ring = None
        self.plays = self.lines = self.anchors = 0
        self.rejected = self.lock_quiet = False
        self.log_drops = 0
        self._base = None             # (rx >> 1) - (이어 붙인 번호) 를 NO_SPAN 으로 나눈 나머지. 한 번 맞추면 그대로 쓴다

    def fresh(self, wall):
        return self.seen and self.wall is not None and wall - self.wall <= self.STALE_S

    def ring_of(self, frame, ring_total, last_no):
        """보드의 프레임 번호 -> 받은 스트림 샘플의 번호. 프레임을 아직 받지 못했으면 None.
        처음에는 '글줄의 프레임은 마지막으로 받은 프레임의 -0.3초 ~ +2.2초 안' 으로 보고 맞춘다 (보드에 밀린 프레임이 2.2초
        아래면 맞다). 맞춘 뒤로는 이어 붙인 번호로 그대로 셈하므로 밀린 양과 상관없이 맞다. 셈한 값이 그 범위를 벗어나면
        (밀린 채로 맞췄거나, 한 번에 65536샘플 넘게 놓쳤다) 다시 맞춘다: 밀린 것이 2.2초 아래로 줄면 저절로 바로잡힌다."""
        if last_no is None:
            return None
        want, last_no, d = (int(frame) & 0xFFFFFFFF) >> 1, int(last_no), None
        if self._base is not None:
            d = (want - self._base - last_no) % NO_SPAN
            if d >= NO_SPAN // 2:
                d -= NO_SPAN
            if not -MAP_BACK <= d < SEQ_SPAN - MAP_BACK:
                d = None
        if d is None:
            d = ((want - last_no + MAP_BACK) & 0xFFFF) - MAP_BACK
            self._base = (want - d - last_no) % NO_SPAN
            self.anchors += 1
        return int(ring_total) - 1 + d

    def feed(self, parsed, wall, ring_total, last_no):
        if not parsed or parsed.get("tag") != "SD1":
            return []
        events = []
        if parsed.get("fault") and not self.fault:
            self.fault = True
            events.append("fault")
        if not parsed.get("known"):
            return events
        ring = self.ring_of(parsed["rx"], ring_total, last_no)
        was = (self.lock, self.gate, self.mask_on, self.stage)
        self.seen, self.wall, self.lines = True, wall, self.lines + 1
        self.rx, self.ring_rx = parsed["rx"], ring
        self.lock, self.gate, self.mask_on, self.stage = parsed["lock"], parsed["gate"], parsed["mask_on"], parsed["stage"]
        self.n, self.conf, self.proj, self.index = parsed["n"], parsed["conf"], parsed["proj"], parsed["index"]
        self.mask, self.mask_clip, self.log_drops = parsed["mask"], parsed.get("mask_clip", False), parsed["log_drops"]
        if (was[1] or was[2]) and not (self.gate or self.mask_on):
            self.quiet_ring = ring            # 스피커가 조용해졌다 (줄이 늦게 오는 만큼 실제보다 늦은 번호다: 안전한 쪽)
        if self.lock and not was[0]:
            self.lock_ring, self.plays, self.rejected = ring, self.plays + 1, False
            # 찾기 직전의 구간에 스피커 소리가 없는가: 직전 줄까지 스피커가 꺼져 있었고, 꺼진 지 PRELOCK_QUIET_S 가 지났다.
            # (다시 찾은 것이 마스킹 꼬리 안이거나 재생 도중이면 거짓: 그 구간으로 자리를 재면 스피커가 잡힌다)
            self.lock_quiet = (ring is not None and not (was[1] or was[2])
                               and (self.quiet_ring is None or ring - self.quiet_ring >= int(PRELOCK_QUIET_S * VIEW_FS)))
            events += ["lock", "play"]
        if was[0] and not self.lock:
            self.unlock_ring = ring
            events.append("unlock")
        if self.gate and not was[1]:
            self.gate_ring = ring
            events.append("gate_on")
        if was[1] and not self.gate:
            events.append("gate_off")
        if self.mask_on and not was[2]:
            events.append("mask_on")
        if was[2] and not self.mask_on:
            self.mask_off_ring = ring
            events.append("mask_off")
        if self.stage != was[3]:
            events.append("stage")
        self.rejected = self.lock and self.stage == 5
        return events

    def pos_at(self, ring_index):
        """받은 샘플 번호 ring_index 에서 보드가 본 표의 자리 (행). 잠겨 있지 않으면 None.
        마지막 SD1 의 (rx, known_index) 에서 한 샘플에 0.5행씩 간다 (시계 차이 수십 ppm 은 무시한다)."""
        if not self.lock or self.ring_rx is None or self.index < 0:
            return None
        return self.index + 0.5 * (ring_index - self.ring_rx)

    def phase(self):
        """화면의 상태 낱말: search(못 찾음) tail(못 찾음 + 마스킹이 아직 남) found(찾음, 듣는 중) fitting(계산 / 확인)
        cancel(상쇄 중) rejected(찾았지만 이번 재생은 상쇄하지 않음)."""
        if not self.lock:
            return "tail" if self.mask_on else "search"
        if self.gate:
            return "cancel"
        if self.stage == 5:
            return "rejected"
        return "fitting" if self.stage in (1, 2) else "found"
# ==== 기준 모델(protocol.py) 그대로: 여기까지 ====


# ---------------------------------------------------------------------------------------------------- 기본값
TRIAL = Path(__file__).resolve().parent.parent
DEFAULT_PROFILE = TRIAL / "B_takes700.json"           # run_takes_anc.py 가 가장 최근에 만든 표
DEFAULT_TEMPLATE = TRIAL / "B_template_spk.npz"       # 시연용 음원 스피커로 받은 평균 파형
DEFAULT_CLIP = TRIAL / "nature_mask_spk.json"         # 그 B 에 맞춘 물소리 (시냇물 + 새소리)
SPEAKER_PATH = TRIAL / "speaker_path.npz"             # 가장 최근에 잰 스피커 경로
DEFAULT_MASK_DB = nature_clip.DEFAULT_DB              # +2 dB (2026-11-24 저녁에 사용자가 정했다)
DEFAULT_NOISE_HP = 1000.0
DEFAULT_CUTOFF = 700.0
DEFAULT_MIC = 2
DEFAULT_TAIL_S = 1.5              # B 가 끝난 뒤에도 물소리를 이만큼 더 낸다 (그 뒤에 0.3초에 걸쳐 내린다)
CANCEL_AT_LOCK_DEFAULT = False    # 찾자마자 상쇄: 보드에서 한 번 확인하기 전에는 켜지 않는다
SEARCH_STAGGER_DEFAULT = False    # 엇갈려 찾기: 2026-11-25 의 펌웨어 소스에만 있고 보드에서 돌려 본 적이 없다. 청할 때만 보낸다
# 엇갈려 찾기를 청했는데 보드의 펌웨어가 그 값을 모를 때 (KO 의 flags 4 에 ERR KO) 콘솔에 적는 한 줄. 화면에는 내지 않는다
NO_STAGGER = "보드의 펌웨어에 엇갈려 찾기가 아직 없다 (KO 의 flags 4 를 받지 않는다): 이 선택 없이 그대로 돈다"
# 이어 가기 (KH <이어 가기 ms> <상쇄 ms>, 2026-11-30 의 펌웨어 소스부터): 추적기가 확인이 끊겨도 그 시간 동안 자리를 이어 간다
# (주변 소리에 잠깐 덮여도 물소리가 끊기지 않는다). 상쇄는 마지막 확인에서 '상쇄 ms' 안일 때만 낸다. 청할 때만 보낸다.
HOLD_MS_MIN, HOLD_MS_MAX = 250, 5000          # 250 = 지금까지의 값 (보내지 않은 것과 같다)
CANCEL_HOLD_DEFAULT_S = 0.75                  # --hold 만 줬을 때 상쇄를 이어 내는 시간 (이어 가기가 더 짧으면 그 값)
# 이어 가기를 청했는데 보드의 펌웨어가 KH 를 모를 때 (ERR K) 콘솔에 적는 한 줄. 화면에는 내지 않는다
NO_HOLD = "보드의 펌웨어에 이어 가기가 아직 없다 (KH 를 받지 않는다): 이 선택 없이 그대로 돈다"
SETUP_HINT = "firmware_anc\\trial 에서 python run_takes_anc.py --listen 을 먼저 돌린다"
STAGES = ("board", "taps", "table", "clip", "masker")
# 화면에 적는 말 (미리 만든 것이 있다는 뜻의 낱말을 쓰지 않는다)
STAGE_LABEL = {"board": "보드 확인 중", "taps": "보드에 설정을 보내는 중", "table": "보드에 설정을 보내는 중",
               "clip": "물소리를 보내는 중", "masker": "물소리를 고르는 중"}
# 물소리를 보낸 뒤의 확인(KCJ)이 틀렸을 때 화면에 적는 말. nature_clip.select 의 그 글(_CLIP_NOT_SAME_HEAD 로 시작한다)은
# 화면에 내지 않는다 (2026-11-25): BoardRefused.detail 에 두고, 부른 쪽이 콘솔에 적는다
CLIP_NOT_SAME = "보드가 받은 물소리가 보낸 것과 다르다 (다시 시도한다)"
_CLIP_NOT_SAME_HEAD = "보드에 저장된 클립이 파일과 다릅니다"
SOURCE_SHA256 = "616f9475900f91d630d04c21d637a3b97a5b27b104c971bd7cd8ff6275a0ff65"      # 원본 02_urine_B.mp3
COLUMNS = ["ref_off", "ref_correction", "dac", "error_correction"]
ROWS = (8192, 262144)             # 보드가 받는 표의 행 수 (KB4)
CHUNK = 8192                      # 표를 이만큼씩 쓴다
DATA_WAIT_S = 15.0                # 표를 다 쓴 뒤 OK DATA 를 기다리는 시간
RAW_WAIT_S = 3.3                  # 원시 바이트를 쓰다 만 뒤: 보드가 글줄로 돌아올 때까지 기다린다 (보드는 3초 뒤에 돌아온다)


class PlanError(ValueError):
    """파일이 없거나 서로 맞지 않는다. str() 이 화면 / 콘솔에 적을 말이다."""


class BoardRefused(RuntimeError):
    """보드가 거절했다. str() 이 화면에 적을 말이다. reply = 보드의 답 ("ERR K" 등, 없으면 ""),
    fatal = 다시 해도 같은 답이 온다, detail = 화면에는 내지 않고 콘솔에만 적을 자세한 글 (없으면 "")."""

    def __init__(self, text, reply="", fatal=True, detail=""):
        super().__init__(text)
        self.reply, self.fatal, self.detail = reply, fatal, detail


class Stopped(Exception):
    """stop() 이 참을 돌려줬다 (프로그램을 닫는 중)."""


class Plan:
    """보드에 보낼 것과 화면이 알아야 할 것. load_plan 이 만든다. 부른 쪽은 읽기만 한다."""

    def __init__(self, **values):
        self.__dict__.update(values)


# ---------------------------------------------------------------------------------------------------- 파일 확인
def j4_tap_commands(taps):
    """프로필의 j4_taps (make_takes_asset.py 가 쓴 것) 를 검사하고 보드에 보낼 명령을 만든다 (known_source.py 의 것과 같다).
    반환 ([(KW 줄, 그 답)], KWU 의 합). 값은 탭 * 2^24 의 정수 744개 (지연 24~767행), 한 줄에 32개씩 보낸다."""
    values = taps.get("values") if isinstance(taps, dict) else None
    if (values is None or taps.get("first") != 24 or taps.get("end") != 768 or taps.get("scale_log2") != 24
            or not isinstance(values, list) or len(values) != 744
            or any(type(v) is not int or not -2**31 <= v < 2**31 for v in values)):
        raise ValueError("프로필의 J4 탭(j4_taps)이 잘못됐습니다.")
    total = sum((v & 0xffffffff) * (i + 1) for i, v in enumerate(values)) & 0xffffffff
    if taps.get("sum") != total:
        raise ValueError("프로필의 J4 탭 합(sum)이 값과 맞지 않습니다.")
    lines = []
    for first in range(0, len(values), 32):
        part = values[first:first + 32]
        lines.append((f"KW {first} " + " ".join(map(str, part)), f"OK KW {first} {len(part)}"))
    return lines, total


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _number(value):
    return type(value) in (int, float)


def _in_trial(path):
    """이름만 적은 파일이 지금 폴더에 없으면 trial 폴더의 것으로 본다 (화면은 detector 폴더에서 돈다)."""
    path = Path(path)
    if not path.is_absolute() and not path.is_file() and (TRIAL / path).is_file():
        return TRIAL / path
    return path


def load_clip(path=None):
    """물소리 클립의 .json / .pcm 을 읽고 검사한다 (nature_clip.load_clip). 이름만 적으면 지금 폴더, 그다음 trial 폴더에서
    찾는다. 맞지 않으면 PlanError."""
    where = nature_clip.find_clip(str(path), TRIAL) if path else DEFAULT_CLIP
    try:
        return nature_clip.load_clip(where)
    except ValueError as exc:
        raise PlanError(f"{exc} (잡음으로 내려면 --mask-noise)") from None


def load_plan(profile=None, template=None, clip=None, *, noise=False, mask_db=None, mask_hp=DEFAULT_NOISE_HP,
              cutoff=DEFAULT_CUTOFF, mic=DEFAULT_MIC, early=True, tail_s=DEFAULT_TAIL_S, long_fade=False,
              cancel_at_lock=None, search_stagger=SEARCH_STAGGER_DEFAULT, hold_s=None, cancel_hold_s=None):
    """파일만 읽어 통합 모드에 보낼 것을 모은다. 포트를 쓰지 않는다. 맞지 않는 것이 있으면 PlanError (첫 번째 것만 말한다).
    profile: 표의 .json (기본 B_takes700.json), template: 화면이 쓰는 평균 파형 (.npz), clip: 물소리 클립의 .json,
    noise: 물소리 대신 잡음(mask_hp 위), early: 물소리를 B 를 찾자마자 (거짓이면 상쇄가 시작될 때),
    tail_s: B 가 끝난 뒤 물소리를 더 내는 시간, long_fade: 물소리를 0.6초에 걸쳐 내린다,
    cancel_at_lock: 찾자마자 상쇄 (None = 기본값을 따르되 표가 그렇게 만들어진 것일 때만),
    search_stagger: 엇갈려 찾기 (KO 의 flags 4. 기본은 꺼짐. 보드의 펌웨어가 모르면 upload 가 이 값만 빼고 이어 간다),
    hold_s / cancel_hold_s: 이어 가기 (KH. 기본은 꺼짐 = None). 소변음을 놓쳐도 hold_s 초 동안 자리를 이어 가고, 상쇄는 마지막
    확인에서 cancel_hold_s 초 안일 때만 낸다 (주지 않으면 0.75초 또는 hold_s). 보드의 펌웨어가 모르면 upload 가 빼고 이어 간다."""
    profile = _in_trial(profile or DEFAULT_PROFILE)
    template = _in_trial(template or DEFAULT_TEMPLATE)
    pcm_path = profile.with_suffix(".pcm")
    hint = SETUP_HINT
    if not profile.is_file() or not pcm_path.is_file():
        raise PlanError(f"상쇄에 쓸 자료({profile.name} / .pcm)가 없다. {hint}")

    def shape(what):
        return PlanError(f"{profile.name} 이 통합 모드에 쓸 수 있는 꼴이 아니다 ({what}). {hint}")

    try:
        config = json.loads(profile.read_bytes().decode("utf-8-sig"))
    except (OSError, ValueError):
        raise shape("json 을 읽지 못했다") from None
    if not isinstance(config, dict):
        raise shape("json 을 읽지 못했다")
    if config.get("schema") != "declared-known-source-adaptive-v2" or config.get("columns") != COLUMNS:
        raise shape("네 열짜리 표의 프로필이 아니다")
    if config.get("tracking_mode") != "j4_band_spill_v2":
        raise shape("make_takes_asset.py 로 만든 표가 아니다")
    fit_rule = config.get("fit_rule")
    if type(fit_rule) is not int or fit_rule not in (0, 1):
        raise shape("맞춤 규칙이 0 또는 1 이 아니다")
    if early and fit_rule != 1:
        raise shape("소변음을 찾자마자 물소리를 내려면 맞춤 규칙 1 의 표여야 한다")
    try:
        tap_commands, tap_sum = j4_tap_commands(config.get("j4_taps"))
    except ValueError:
        raise shape("J4 탭이 잘못됐다") from None
    ref, error = config.get("reference_channel"), config.get("target_channel")
    if ref != 4 or type(error) is not int or error not in (1, 2, 3):
        raise shape("기준 마이크가 J4, 대상 마이크가 J1~J3 이어야 한다")
    if config.get("native_fs") != NATIVE_FS or config.get("digital_delay_frames") != 96:
        raise shape("52083 Hz, 출력 지연 96 프레임의 표가 아니다")
    if config.get("divisor") != 4:
        raise shape("네 프레임에 한 행인 표가 아니다")
    if config.get("reference_audio_sha256") != SOURCE_SHA256:
        raise shape("원본 02_urine_B.mp3 의 표가 아니다")
    lowpass = config["hybrid"].get("lowpass_hz") if isinstance(config.get("hybrid"), dict) else None
    if not _number(lowpass):
        raise shape("상쇄 대역이 적혀 있지 않다")
    takes = config.get("takes")
    if not isinstance(takes, dict) or type(config.get("frames")) is not int or not isinstance(config.get("sha256"), str):
        raise shape("행 수, SHA-256 또는 만든 기록이 없다")

    try:
        asset = pcm_path.read_bytes()
    except OSError:
        asset = b""
    table = np.frombuffer(asset, dtype="<i2").reshape(-1, 4) if asset and len(asset) % 8 == 0 else None
    if (table is None or hashlib.sha256(asset).hexdigest() != config["sha256"] or len(table) != config["frames"]
            or not ROWS[0] <= len(table) <= ROWS[1] or int(np.max(np.abs(table[:, 2].astype(np.int32)))) > 4096):
        raise PlanError(f"{pcm_path.name} 이 {profile.name} 과 맞지 않는다 (만들다 만 파일일 수 있다). {hint}")
    rows = len(table)

    if not template.is_file():
        raise PlanError(f"{template.name} 이 없다. python record_takes.py 와 python host/make_b_template.py 로 만든 뒤 {hint}")
    if takes.get("template") != template.name or takes.get("template_sha256") != _sha256(template):
        raise PlanError(f"{profile.name} 은 {takes.get('template') or '다른 평균 파형'} 으로 만든 것이다. "
                        f"화면이 쓰는 것은 {template.name} 이다 (또는 그 파일이 그 뒤에 바뀌었다). {hint}")
    if error != int(mic) or float(lowpass) != float(cutoff):
        raise PlanError(f"{profile.name} 은 J{error} · {float(lowpass):g} Hz 아래로 만든 것이다 "
                        f"(화면은 J{int(mic)} · {float(cutoff):g} Hz). --mic / --cutoff 를 맞추거나 {hint}")
    speaker = config.get("speaker_path") if isinstance(config.get("speaker_path"), dict) else {}
    if (SPEAKER_PATH.is_file() and profile.resolve() == Path(DEFAULT_PROFILE).resolve()
            and speaker.get("sha256") != _sha256(SPEAKER_PATH)):
        raise PlanError(f"{profile.name} 은 가장 최근에 잰 스피커 경로로 만든 것이 아니다. {hint}")

    mask_db = DEFAULT_MASK_DB if mask_db is None else float(mask_db)
    clip_info = None
    if noise:
        mask_hp = float(mask_hp)
        if not 300 <= mask_hp <= 3000 or not -18 <= mask_db <= 12:
            raise PlanError("--mask-hp 는 300~3000 Hz, --mask-db 는 -18~12 dB")
    else:
        clip_info = load_clip(clip)
        if not -18 <= mask_db <= 12:
            raise PlanError("--mask-db 는 -18~12 dB")
        mask_hp = float(clip_info["mask_hp_hz"])
    tail_ms = int(round(float(tail_s) * 1000))
    if not TAIL_MS_MIN <= tail_ms <= TAIL_MS_MAX:
        raise PlanError("--mask-tail 은 0.3~5초")
    able = takes.get("ref_correction") == "drive_at_error"
    if cancel_at_lock is None:
        cancel_at_lock = CANCEL_AT_LOCK_DEFAULT and able
    if cancel_at_lock and not able:
        raise PlanError(f"{profile.name} 로는 찾자마자 상쇄할 수 없다 (설정을 새로 돌려 만든 것이어야 한다). {hint}")
    flags = ((FLAG_CANCEL_AT_LOCK if cancel_at_lock else 0) | (FLAG_LONG_FADE if long_fade else 0)
             | (FLAG_SEARCH_STAGGER if search_stagger else 0))

    hold_ms = cancel_ms = 0
    if hold_s is not None:
        hold_ms = int(round(float(hold_s) * 1000))
        cancel_ms = int(round(float(min(CANCEL_HOLD_DEFAULT_S, float(hold_s)) if cancel_hold_s is None else cancel_hold_s) * 1000))
        if not HOLD_MS_MIN <= cancel_ms <= hold_ms <= HOLD_MS_MAX:
            raise PlanError("--hold 는 0.25~5초, --cancel-hold 는 0.25초 ~ --hold")
    elif cancel_hold_s is not None:
        raise PlanError("--cancel-hold 는 --hold 와 같이 쓴다")

    made = time.strftime("%m-%d %H:%M", time.localtime(pcm_path.stat().st_mtime))
    info = [f"보드에 보낼 자료: {profile.name} ({made} 에 만든 것, {rows}행) · 평균 파형 {template.name} · "
            f"스피커 경로 {speaker.get('stamp')} · J{error} 를 {float(lowpass):g} Hz 아래에서 상쇄"]
    # 콘솔에 적는 말에도 'B' 를 쓰지 않는다 (2026-11-24 21:15 사용자 결정: 소리가 정해져 있다는 내색을 하지 않는다)
    if clip_info is None:
        info.append(f"마스킹: 잡음 ({mask_hp:g} Hz 위) · 레벨 {mask_db:+.1f} dB")
    else:
        # nature_clip.level_lines 의 마지막 줄 (설계표로 본 여유) 은 'B 보다 ...' 로 적혀 있다: 그 줄만 같은 값으로 여기서 다시 적는다
        # (nature_clip.py 는 run_takes_anc.py 등이 같이 쓰므로 그대로 둔다)
        level = nature_clip.level_lines(clip_info, mask_db)
        margin = nature_clip.design_margin(clip_info, mask_db)
        if margin is not None:
            level[-1] = f"  설계표로 보면 이 레벨에서 대역마다 소변음보다 {margin:+.1f} dB 이상 크다"
        info.extend(level)
    info.append(f"물소리의 꼬리: 소변음이 끝난 뒤 {tail_ms / 1000:g}초 더 내고 {'0.6' if long_fade else '0.3'}초에 걸쳐 내린다")
    info.append("시작: " + ("소변음을 찾자마자 물소리" if early else "상쇄가 시작될 때 물소리")
                + (" · 찾자마자 상쇄 (0.2초쯤 뒤)" if cancel_at_lock else " · 상쇄는 소변음을 찾고 3.5초쯤 뒤부터"))
    if search_stagger:                                  # 청했을 때만 한 줄 (청하지 않으면 콘솔의 글이 지금까지와 같다)
        info.append("찾기: 엇갈려 찾기를 청한다 (못 찾은 동안 훑는 자리를 한 번 걸러 4행 옮긴다. "
                    "보드의 펌웨어에 이 선택이 없으면 빼고 돈다)")
    if hold_ms:                                         # 청했을 때만 한 줄 (청하지 않으면 콘솔의 글이 지금까지와 같다)
        info.append(f"이어 가기: 소변음을 놓쳐도 {hold_ms / 1000:g}초 동안 자리를 이어 간다 (물소리는 끊기지 않는다. 상쇄는 "
                    f"{cancel_ms / 1000:g}초까지. 보드의 펌웨어에 이 선택이 없으면 빼고 돈다)")
    return Plan(hold_ms=hold_ms, cancel_ms=cancel_ms,
                profile_path=profile, template_path=template, config=config, asset=asset,
                crc=zlib.crc32(asset) & 0xffffffff, rows=rows, ref=int(ref), error=int(error),
                tap_commands=tap_commands, tap_sum=tap_sum, fit_rule=fit_rule, clip=clip_info,
                clip_name=None if clip_info is None else clip_info["name"], mask_hp=float(mask_hp), mask_db=mask_db,
                early=bool(early), tail_ms=tail_ms, flags=flags, cancel_at_lock=bool(cancel_at_lock),
                search_stagger=bool(search_stagger), cutoff=float(cutoff), mic=int(mic), start_command=start_command(early),
                expected=expected_status(rows, ref=int(ref), error=int(error), fit_rule=fit_rule, mask_hp=mask_hp,
                                         mask_db=mask_db, clip=clip_info is not None),
                info=info)


# ---------------------------------------------------------------------------------------------------- 보드와 주고받기
def describe_refusal(reply):
    """보드의 답 ("ERR ...") -> (화면에 적을 말, fatal)."""
    return REFUSALS.get(reply, ("보드의 RESET 을 한 번 누른다", False))


def _ask(board, text, wait, ack=None):
    """한 줄을 보내고 답을 기다린다. ack 가 있으면 그 줄이나 ERR 로 시작하는 줄을, 없으면 OK / ERR / ANC1 로 시작하는
    첫 줄을 돌려준다 (그 밖의 줄은 넘긴다). wait 초 안에 오지 않으면 None."""
    board.write((text + "\n").encode("ascii"))
    return _wait(board, ack, wait)


def _wait(board, ack, wait):
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        line = board.readline().decode("ascii", "replace").strip()
        if line.startswith("ERR") or (line == ack if ack is not None else line.startswith(("OK", "ANC1"))):
            return line
    return None


def _refused(reply):
    text, fatal = describe_refusal(reply)
    return BoardRefused(text, reply, fatal)


def _silent(text):
    return BoardRefused(f"보드가 {text.split()[0]} 에 답하지 않는다 (RESET 을 한 번 누른다)", "", False)


def _command(board, text, ack, halt, wait=5.0):
    """명령 하나: 보내기 전에 멈춤을 보고, 답이 ack 가 아니면 BoardRefused."""
    if halt():
        raise Stopped()
    reply = _ask(board, text, wait, ack)
    if reply is None:
        raise _silent(text)
    if reply != ack:
        raise _refused(reply)


def _identify(board, halt=lambda: False):
    """보드 확인: X 로 앞의 모드를 끝내고 (스피커가 꺼진다), ? 로 firmware_anc 인지 본다. 이 뒤로 보드는 Idle 이다.
    X 의 답은 원시 바이트로 읽는다 (앞의 모드가 보내던 스트림이 아직 흘러들고 있을 수 있다)."""
    if halt():
        raise Stopped()
    board.reset_input_buffer()
    board.write(b"X\n")
    deadline, tail = time.monotonic() + 2.0, b""
    while True:
        data = tail + board.read(4096)
        if b"OK X" in data:
            break
        if time.monotonic() > deadline:
            raise BoardRefused(NO_STOP_ACK[0], "", NO_STOP_ACK[1])
        tail = data[-8:]
    if halt():
        raise Stopped()
    reply = _ask(board, "?", 2.0)
    if reply is None:
        raise BoardRefused(NOT_ANC[0], "", NOT_ANC[1])
    if reply in REFUSALS:
        raise _refused(reply)
    if not reply.startswith("ANC1 fs="):
        raise BoardRefused(NOT_ANC[0], reply, NOT_ANC[1])
    if not reply.startswith(f"ANC1 fs={NATIVE_FS} delay=96 "):
        raise BoardRefused(WRONG_RATE[0], reply, WRONG_RATE[1])


class _Port:
    """nature_clip.select 에 건네는 포트의 겉: 모든 것을 진짜 포트로 넘긴다. 쓰기 전마다 멈춤을 보고, 큰 쓰기(클립의 바이트)만
    세어 진행을 알린다 (nature_clip.py 를 고치지 않고 진행을 보려는 것이다)."""

    def __init__(self, board, total, say, halt):
        self.__dict__.update(_board=board, _total=total, _say=say, _halt=halt, sent=0)

    def __getattr__(self, name):
        return getattr(self._board, name)

    def __setattr__(self, name, value):
        setattr(self._board, name, value)

    def write(self, data):
        if self._halt():
            raise Stopped()
        count = self._board.write(data)
        if len(data) >= 4096:
            self.__dict__["sent"] = min(self._total, self.sent + len(data))
            self._say("clip", self.sent, self._total)
        return count


def _clip_refused(exc):
    """nature_clip.select 의 ValueError / TimeoutError -> BoardRefused (fatal 은 KMC 를 모르는 펌웨어일 때만).
    그 글은 이미 한국어라 그대로 넘긴다. 다만 보드가 받은 클립을 다시 읽어 견준 값(KCJ)이 다를 때의 글은 화면에 낼 수 없는
    낱말과 필드 이름(n= crc= rms= peak=)을 담고 있다: 화면에는 CLIP_NOT_SAME 을 내고 그 글은 detail 에 둔다."""
    text = str(exc)
    if text.startswith(_CLIP_NOT_SAME_HEAD):
        return BoardRefused(CLIP_NOT_SAME, "", False, text)
    return BoardRefused(text, "", text == nature_clip.NO_COMMAND)


def _choose_masker(board, clip, hp, db, say, halt, lines):
    """마스킹을 정한다. 클립: KMC 로 고르고, 보드에 없으면 올린다 (nature_clip.select). 잡음: KM.
    반환: nature_clip.select 의 결과 (잡음이면 None)."""
    if clip is None:
        say("masker", 0, 1)
        _command(board, f"KM {float(hp):.0f} {float(db):.1f}", "OK KM", halt)
        say("masker", 1, 1)
        return None
    total = len(clip["pcm"])
    try:
        result = nature_clip.select(_Port(board, total, say, halt), clip, clip["mask_hp_hz"], db, lines.append)
    except (ValueError, TimeoutError) as exc:
        raise _clip_refused(exc) from None
    if result["uploaded"]:
        say("clip", total, total)
    say("masker", 0, 1)
    say("masker", 1, 1)
    return result


def _send_table(board, plan, say, halt):
    """KB4 + 표의 바이트 + KJ. 바이트를 쓰다 말았으면 보드가 글줄로 돌아올 때까지 기다린 뒤에 예외를 낸다
    (그 사이에 보낸 X 는 표의 바이트로 삼켜진다)."""
    total = len(plan.asset)
    say("table", 0, total)
    _command(board, f"KB4 {plan.ref} {plan.error} {plan.rows} {plan.crc:08x} 0", "OK KB4", halt)
    done = False
    try:
        for first in range(0, total, CHUNK):
            if halt():
                raise Stopped()
            chunk = plan.asset[first:first + CHUNK]
            if board.write(chunk) != len(chunk):
                raise OSError("보드로 보내던 자료가 도중에 끊겼다")
            say("table", first + len(chunk), total)
        reply = _wait(board, "OK DATA", DATA_WAIT_S)
        if reply is None:
            raise BoardRefused(REFUSALS["ERR DATA_TIMEOUT"][0], "", REFUSALS["ERR DATA_TIMEOUT"][1])
        if reply != "OK DATA":
            raise _refused(reply)
        done = True
    finally:
        if not done:
            time.sleep(RAW_WAIT_S)
    _command(board, "KJ", "OK KJ", halt)


def _send_options(board, plan, halt, lines):
    """KO <꼬리 ms> <flags>. 옛 펌웨어(KO 를 모른다: ERR K)는 13초짜리 전송을 하기 전에 여기서 걸린다.
    엇갈려 찾기(flags 4)를 청했는데 보드가 ERR KO 로 답하면 (flags 0~3 만 아는 펌웨어. 그 펌웨어는 거절한 줄로 아무것도
    바꾸지 않는다) 그 값만 뺀 KO 를 다시 보내고 lines 에 NO_STAGGER 한 줄을 남긴다. 그 밖의 답은 지금까지와 같이 거절로 본다.
    반환: 엇갈려 찾기가 정말 켜졌는가. 청하지 않았으면 지금까지와 같은 한 줄만 오간다."""
    flags = plan.flags
    if not flags & FLAG_SEARCH_STAGGER:
        _command(board, ko_command(plan.tail_ms, flags), ko_reply(plan.tail_ms, flags), halt)
        return False
    if halt():
        raise Stopped()
    text, ack = ko_command(plan.tail_ms, flags), ko_reply(plan.tail_ms, flags)
    reply = _ask(board, text, 5.0, ack)
    if reply == ack:
        return True
    if reply is None:
        raise _silent(text)
    if reply != "ERR KO":
        raise _refused(reply)
    flags &= ~FLAG_SEARCH_STAGGER
    lines.append(NO_STAGGER)
    _command(board, ko_command(plan.tail_ms, flags), ko_reply(plan.tail_ms, flags), halt)
    return False


def _send_hold(board, plan, halt, lines):
    """KH <이어 가기 ms> <상쇄 ms>. 청했을 때만 보낸다 (청하지 않으면 한 바이트도 오가지 않는다).
    보드의 펌웨어가 KH 를 모르면 (ERR K: 그 펌웨어는 그 줄로 아무것도 바꾸지 않는다) lines 에 NO_HOLD 한 줄을 남기고 이어 간다.
    반환: 이어 가기가 정말 켜졌는가."""
    hold_ms = getattr(plan, "hold_ms", 0)
    if not hold_ms:
        return False
    if halt():
        raise Stopped()
    text, ack = kh_command(hold_ms, plan.cancel_ms), kh_reply(hold_ms, plan.cancel_ms)
    reply = _ask(board, text, 5.0, ack)
    if reply == ack:
        return True
    if reply is None:
        raise _silent(text)
    if reply != "ERR K":
        raise _refused(reply)
    lines.append(NO_HOLD)
    return False


def _timeouts(board, values):
    """포트의 timeout / write_timeout 을 바꾸고 앞의 값을 돌려준다 (그 속성이 없는 가짜 포트도 받는다)."""
    old = (getattr(board, "timeout", None), getattr(board, "write_timeout", None))
    try:
        board.timeout, board.write_timeout = values
    except OSError:
        pass                                            # 포트가 이미 죽었다: 본래의 예외가 나가게 둔다
    return old


def upload(board, plan, progress=None, stop=None):
    """보드를 통합 모드의 시작 직전까지 준비시킨다 (15초쯤. 물소리를 처음 보낼 때는 25초쯤).
    board: 열려 있는 포트. progress(stage, done, total): 진행 (stage 는 STAGES 의 순서, "clip" 은 정말 올릴 때만).
    stop(): 명령마다, 8192바이트마다 묻는다. 참이면 Stopped. 반환: dict(clip_uploaded, seconds, lines = 콘솔에 적을 말,
    search_stagger = 엇갈려 찾기가 보드에서 정말 켜졌는가: 청하지 않았거나 보드의 펌웨어가 그 값을 몰라 빼고 보냈으면 거짓).
    내는 예외: BoardRefused, Stopped, 포트의 OSError."""
    say = progress or (lambda stage, done, total: None)
    halt = stop or (lambda: False)
    began, lines = time.monotonic(), []
    old = _timeouts(board, (0.1, 12))
    try:
        say("board", 0, 1)
        _identify(board, halt)
        # 옛 펌웨어(KO 를 모른다: ERR K)는 13초짜리 전송을 하기 전에 여기서 걸린다
        stagger = _send_options(board, plan, halt, lines)
        hold = _send_hold(board, plan, halt, lines)
        say("board", 1, 1)
        total = len(plan.tap_commands) + 2
        say("taps", 0, total)
        steps = list(plan.tap_commands) + [(f"KWU {plan.tap_sum}", "OK KWU"),
                                           (f"KF {plan.fit_rule}", f"OK KF {plan.fit_rule}")]
        for k, (text, ack) in enumerate(steps):
            _command(board, text, ack, halt)
            say("taps", k + 1, total)
        _send_table(board, plan, say, halt)
        result = _choose_masker(board, plan.clip, plan.mask_hp, plan.mask_db, say, halt, lines)
    finally:
        _timeouts(board, old)
    return dict(clip_uploaded=bool(result and result["uploaded"]), seconds=time.monotonic() - began, lines=lines,
                search_stagger=stagger, hold=hold)


def start(board, plan):
    """시작 명령을 쓴다 (KNVE / KNV). 아무것도 읽지 않는다: 답(OK KNVE 또는 ERR ...)과 첫 SD1 은 부른 쪽이 읽는다."""
    board.write((plan.start_command + "\n").encode("ascii"))


def check_first_status(line, plan):
    """시작 뒤의 첫 SD1 (글줄, parse 의 결과, 또는 필드의 dict) 이 요청과 같은가. 다르면 BoardRefused (fatal)."""
    if isinstance(line, str):
        raw = fields(line)
    elif not isinstance(line, dict):
        raw = {}                                        # 줄을 받지 못했다: 모든 필드가 '없음' 으로 나온다
    elif isinstance(line.get("raw"), dict):
        raw = line["raw"]
    else:
        raw = dict(line)
    wrong = status_mismatch(raw, plan.expected)
    if wrong:
        raise BoardRefused("보드의 설정이 요청과 다르다: " + mismatch_text(wrong), "", True)


def select_clip(board, clip, db, progress=None, stop=None):
    """판정 모드(--h7-mask)용: 보드를 확인하고 (X, ?) 물소리를 마스킹으로 고른다. 보드에 없으면 올린다 (8초쯤).
    반환: nature_clip.select 의 결과 (uploaded, ...) + lines. 내는 예외: BoardRefused, Stopped, 포트의 OSError."""
    say = progress or (lambda stage, done, total: None)
    halt = stop or (lambda: False)
    lines = []
    old = _timeouts(board, (0.1, 12))
    try:
        say("board", 0, 1)
        _identify(board, halt)
        say("board", 1, 1)
        result = _choose_masker(board, clip, clip["mask_hp_hz"], db, say, halt, lines)
    finally:
        _timeouts(board, old)
    return dict(result, lines=lines)


def lv_command(clip, db, seconds, hp=DEFAULT_NOISE_HP):
    """판정 모드의 시작 줄: 클립이면 LVC <클립의 아래 끝> <dB> <초> <crc>, 클립이 없으면(None) LV <hp> <dB> <초>."""
    if clip is None:
        return b"LV %d %.1f %d\n" % (round(hp), db, round(seconds))
    return b"LVC %d %.1f %d %s\n" % (round(float(clip["mask_hp_hz"])), db, round(seconds), clip["crc32"].encode("ascii"))
