"""
시연 화면: 보드(H7)가 내린 판정과 TDOA 위치를 노트북에서 본다 (받기 전용)
========================================================================
[왜] 시연 펌웨어(firmware/, 모드 urine_garden)는 소리 판정, TDOA 위치 계산, 정원음 재생을 전부 보드 안에서 한다.
     그래서 보는 사람은 스피커에서 소리가 나는 것 말고는 보드가 무엇을 했는지 알 수 없다.
     이 프로그램은 보드가 USB 로 내보내는 글줄(SD1 / DET / ACT)을 받아 한 화면에 그린다.
       위 왼쪽   위에서 본 부스. 보드가 위치를 확정하면 점으로 찍고, 그 창에서 가장 크게 들린 마이크를 밝게 칠한다
       위 오른쪽 지금 상태(듣는 중 / 소변 확인 중 / 소변 감지 → 마스킹 재생 중 / 방귀 감지)와 소변 / 방귀 확률, 소리 크기
       아래      최근 60초: 소리 크기, 소변 / 방귀 판정, 마스킹 출력, 위치 확정
     판정, 모델 점수, 위치, 스피커 출력은 보드가 낸 값 그대로다. PC 가 하는 것은 점수를 확률(%)로 바꾸는 것,
     '확인 중 n/3' 세기, 정원음의 남은 시간 세기뿐이다 (보드는 이 셋을 보내지 않아 받은 줄에서 센다).

[받기 전용] 보드로는 한 글자도 보내지 않는다. 이 펌웨어는 X / L / H / U / M 같은 명령을 받으면 시연 모드에서
     빠져나오고, 줄바꿈 없는 제어 문자(TAB, ESC 등)나 ASCII 밖의 바이트 하나만 받아도 다음 줄바꿈에서 멈춘다
     (ERR LENGTH. firmware/src/AncTransport.inc 의 명령 읽는 곳).
     그래서 mcu_sound.py 같은 예전 도구를 시연 보드에 돌리면 안 된다 (X 와 L 을 보낸다).
     포트를 열고 닫는 것은 괜찮다: 보드는 그대로 돌고, 열려 있는 동안만 글줄을 보낸다.

[보드가 보내는 줄] (firmware/src/SoundTransport.inc)
     SD1  1초마다. 모드, 오류, 임계값(urine_min / fart_min), 놓친 입력(drops), 정원음 진행(garden_frames)
     DET  0.5초마다 (1초 창). 소변 / 방귀 판정, 모델 점수(logit), 소리 크기, 가장 큰 채널, TDOA x / y / loc / zone / conf
     ACT  스피커 출력이 바뀔 때 (정원음 시작 / 끝)
     소변은 세 창이 이어서 넘어야 감지다 (그래서 '확인 중 1/3, 2/3'이 먼저 보인다). 보드는 정원음이 나가는 20초와
     그 뒤 0.25초의 마이크 입력을 버리고 새 1초 창을 다시 채운다. 그래서 정원음이 끝나고 약 1.5초 뒤에야 DET 줄이
     다시 온다 (재생 중에는 화면에 남은 시간이 나온다).

[TDOA 위치] 보드는 네 마이크 여섯 쌍이 모두 기준을 넘을 때만 위치(x, y)를 낸다 (firmware/lib/MannerSound/src/
     MannerTdoa.cpp). 2026-11-18 부스 기록 두 개(812창)에서는 한 번도 확정하지 못했다. 그래서 '위치 미확정'이
     보통이고, 그때는 가장 크게 들린 마이크만 표시한다 (그것은 분류기에 들어간 채널이지 위치가 아니다).
     좌표: 부스 가운데가 (0, 0), x+ 는 입구에서 의자를 볼 때 오른쪽, y+ 는 의자 쪽. 화면은 의자 쪽이 위다.

[기록] --name 을 주면 받은 글줄을 data/rim/<이름>.txt 에 그대로 남긴다 (같은 이름이 있으면 _2, _3).
       그 파일은 --replay 로 다시 볼 수 있다. mcu_sound.py 가 남긴 예전 기록도 --replay 로 볼 수 있다.

실행 (detector 폴더에서):
    python demo_view.py                          # 보드를 찾아서 연결 (Arduino 장치가 없으면 COM6)
    python demo_view.py --port COM6 --full       # 전체 화면 (F11 로 바꾼다)
    python demo_view.py --port COM6 --name demo1 # 보면서 글줄을 data/rim/demo1.txt 에 남긴다
    python demo_view.py --replay data/rim/demo1.txt --speed 4   # 기록을 4배로 다시 본다
    python demo_view.py --sim                    # 보드 없이 화면 연습 (모의 신호. 측정이 아니다)
    python demo_view.py --port COM6 --text       # 그래프 없이 글로만
주의: 화면에 아무것도 오지 않으면 보드가 시연 모드가 아닌 것이다. 보드의 RESET 을 '한 번' 누르면 시연 모드로 다시
      시작한다 (두 번 빠르게 누르면 부트로더로 들어간다). 다른 프로그램(시리얼 모니터 등)이 포트를 잡고 있어도 안 열린다.
"""
import argparse
import datetime
import heapq
import math
import os
import random
import sys
import threading
import time
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))

BAUD = 2000000                # USB CDC 라 속도는 뜻이 없다. 1200 만은 안 된다: 포트를 닫을 때 보드가 부트로더로 넘어간다
ARDUINO_VID = 0x2341
DEFAULT_PORT = "COM6"
FS_DEFAULT = 52083            # 보드가 잰 샘플레이트 (SD1 의 fs 로 바꾼다)
GARDEN_FRAMES = 1041660       # 정원음 길이 (DAC 프레임. 20.0초, firmware/src/GardenPlayer.h)
GARDEN_S = GARDEN_FRAMES / FS_DEFAULT
GARDEN_TAIL_S = 0.25          # 정원음이 끝난 뒤 보드가 입력을 더 버리는 시간
HOP_S = 0.5                   # DET 줄 간격 (1초 창을 0.5초씩 옮긴다)
STREAK_NEED = 3               # 소변은 세 창이 이어서 넘어야 감지 (SoundDetect.cpp)
MICS = [(-0.5, 0.5), (-0.5, -0.5), (0.5, -0.5), (0.5, 0.5)]   # J1..J4 (m). MannerTdoa.cpp 의 값과 같다
ZONE_TARGETS = {"center": (0.0, 0.0), "cover": (0.0, 0.2)}    # 보드의 목표 영역 중심 (SD1 의 zone_target)
ZONE_HALF_M = 0.15            # 목표 영역은 한 변 30cm 정사각형
SEAT_XY = (0.0, 0.2)          # 변기 커버 자리 (array_config.json 의 zone.center_m 이 있으면 그 값)
SPAN_S = 60.0                 # 시간 그래프에 보이는 길이
STALE_S = 2.5                 # 이 시간 동안 줄이 안 오면 '보드 응답 없음'
FRESH_S = 1.6                 # 마지막 DET 가 이보다 오래되면 막대를 비운다
FART_HOLD_S = 2.5             # 방귀는 한 창짜리라 화면에 이만큼 붙잡아 둔다
LOC_HOLD_S = 6.0              # 확정된 위치 점을 이만큼 두었다가 흐리게 한다
TRAIL_S = 30.0                # 지나간 위치를 남기는 시간
EVENT_LINES = 4               # 화면에 보이는 기록 줄 수
JUMP_BACK_S = 3.0             # 프레임 번호가 이만큼 뒤로 가면 보드가 다시 시작한 것으로 본다
JUMP_FWD_S = 30.0             # 이만큼 건너뛰어도 이어진 기록이 아닌 것으로 본다
REOPEN_LATE_S = 1.0           # 포트를 다시 연 뒤 첫 줄이 PC 시계보다 이만큼 뒤처지면 보드가 다시 시작한 것으로 본다
LINK_MARK = "LINK open"       # 받는 스레드가 포트를 열 때마다 줄 사이에 끼워 넣는 표시 (보드 줄이 아니다)
MAX_XY_M = 5.0                # 보드는 위치를 ±1.95 m 안에서만 낸다. 이보다 크면 깨진 줄이다
DRIFT = 1e-4                  # 보드 시계와 PC 시계의 차이를 따라가는 속도 (초당)
TAGS = ("SD1", "DET", "ACT", "AUDIO_FAULT")
ACTIONS = {"garden": "정원음", "mask": "마스킹 음", "tone": "시험음", "anc": "역위상", "monitor": "원음"}
PIP_HINT = "pip install pyserial pyqtgraph PyQt5"


# ------------------------------------------------------------------ 보드 글줄 읽기
def parse_line(line):
    """보드 한 줄 -> (태그, {키: 값 글자}). 모르는 줄은 (None, {})."""
    parts = line.split()
    if not parts or parts[0] not in TAGS:
        return None, {}
    kv = {}
    for piece in parts[1:]:
        key, sep, value = piece.partition("=")
        if sep and key:
            kv[key] = value
    return parts[0], kv


def num(kv, key, default=math.nan):
    try:
        return float(kv[key])
    except (KeyError, ValueError):
        return default


def whole(kv, key, default=None):
    try:
        value = int(kv[key])
    except (KeyError, ValueError):
        return default
    return value if abs(value) < 1 << 63 else default          # 보드의 수는 32비트다. 자릿수가 터무니없으면 깨진 줄


def prob(logit):
    """모델 점수(logit) -> 확률. 창이 무효면 보드가 -inf 를 보낸다."""
    if logit != logit:
        return None
    if logit <= -40:
        return 0.0
    if logit >= 40:
        return 1.0
    return 1.0 / (1.0 + math.exp(-logit))


class Det:
    """DET 한 줄 (창 하나의 판정)."""
    __slots__ = ("t", "valid", "urine", "fart", "au", "af", "ul", "fl", "level", "ch",
                 "x", "y", "loc", "zone", "conf", "action")


class BoardState:
    """받은 줄을 모아 화면이 그릴 상태로 만든다. Qt 를 쓰지 않는다 (글 화면과 시험이 같이 쓴다)."""

    def __init__(self, span=SPAN_S, stamp=None, live=True):
        self.span = float(span)
        self.live = live                    # 보드에서 바로 받는 중인가 (기록 / 모의가 아니라)
        self.stamp = stamp or (lambda t: f"{t:7.1f}초")
        self.fs = FS_DEFAULT
        self.ref_frame = None               # 가장 최근 프레임 번호 (uint32)
        self.ref_t = 0.0                    # 그 프레임의 시각 (초, 이어 붙인 값)
        self.offset = None                  # 보드 시각 - PC 시각
        self.offset_wall = 0.0
        self.last_wall = None               # 마지막으로 보드 줄을 받은 PC 시각
        self.sd = {}                        # 마지막 SD1
        self.mode = None
        self.fault = False
        self.fault_text = ""
        self.urine_min = None               # 임계값 (logit). SD1 이 알려 줄 때까지 모른다
        self.fart_min = None
        self.zone_target = "center"
        self.zone_veto = False
        self.drops = None
        self.log_drops = None
        self.garden_count = None
        self.dets = deque()                 # 최근 span 초의 DET
        self.last_det = None
        self.prev_end = None
        self.streak = 0                     # 이어진 소변 창 수 (0..3). 보드가 보내지 않아서 여기서 센다
        self.fart_t = None
        self.action = "none"
        self.action_t = 0.0
        self.masks = []                     # [시작, 끝 또는 None, 이름]
        self.events = deque(maxlen=200)     # (시각 글, 내용)
        self.event_count = 0                # 지금까지 생긴 기록 수 (events 는 최근 200개만 남긴다)
        self.pending = None                 # 다음 줄 뒤에 적을 기록 (출력 시작)
        self.n = dict(SD1=0, DET=0, ACT=0, AUDIO_FAULT=0, other=0, bad=0)
        self.urine_events = 0
        self.fart_events = 0
        self.mask_events = 0
        self.valid_windows = 0
        self.tried_windows = 0              # TDOA 가 값을 낸 창 (conf > 0)
        self.loc_windows = 0                # 위치를 확정한 창 (loc = 1)
        self.restarts = 0
        self.breaks = 0                     # 프레임 번호가 이어지지 않은 횟수 (재시작 + 줄이 끊긴 것)
        self.reopened = False               # 포트를 다시 열었다 (다음 줄에서 보드가 다시 시작했는지 본다)

    # ---- 시각
    def _time(self, frame, wall):
        """프레임 번호(uint32, 22.9시간마다 넘친다) -> 이어지는 초."""
        reopened, self.reopened = self.reopened, False
        if self.ref_frame is None:
            self.ref_frame, self.ref_t = frame, 0.0
            self._anchor(0.0, wall, True)
            return 0.0
        delta = ((frame - self.ref_frame + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)
        skipped = delta / self.fs if delta > JUMP_FWD_S * self.fs else None
        jump = skipped is not None or delta < -JUMP_BACK_S * self.fs
        if not jump and self.live and self.offset is not None:
            # 켠 지 몇 초 안 된 보드를 다시 리셋하면 프레임 번호가 거의 뒤로 가지 않는다: PC 시계와도 견준다
            late = self.now(wall) - (self.ref_t + delta / self.fs)
            jump = late > JUMP_BACK_S or (reopened and (delta <= 0 or late > REOPEN_LATE_S))
        if jump:
            # 보드가 다시 시작했거나 줄이 한동안 끊겼다: 시각은 이어 가고 상태만 새로 잡는다
            t = self.now(wall) if self.offset is not None else self.ref_t
            t = max(t, self.ref_t + 0.001)
            self.ref_frame, self.ref_t = frame, t
            self._restart(t, skipped)
            self._anchor(t, wall, True)
            return t
        t = self.ref_t + delta / self.fs
        if delta > 0:
            self.ref_frame, self.ref_t = frame, t
        self._anchor(t, wall, False)
        return t

    def _anchor(self, t, wall, reset):
        """줄은 늦게 올 수는 있어도 일찍 올 수는 없다: (보드 시각 - PC 시각)이 가장 큰 줄이 가장 덜 늦은 줄이다."""
        off = t - wall
        if reset or self.offset is None:
            self.offset, self.offset_wall = off, wall
            return
        leak = DRIFT * max(0.0, wall - self.offset_wall)
        if off >= self.offset - leak:
            self.offset, self.offset_wall = off, wall

    def now(self, wall):
        """지금의 보드 시각 (줄이 안 오는 동안에도 PC 시계로 이어 간다)."""
        return 0.0 if self.offset is None else wall + self.offset

    def _restart(self, t, skipped=None):
        """프레임 번호가 이어지지 않는다. skipped = 앞으로 건너뛴 초 (뒤로 갔으면 None = 보드가 다시 시작했다).
        앞으로 뛴 것은 줄이 끊긴 것인지, 12시간 넘게 돌던 보드가 다시 시작한 것인지 PC 로는 알 수 없다."""
        self._flush_pending()
        self.breaks += 1
        self.prev_end = None
        self.streak = 0
        self.last_det = None
        self.fart_t = None
        if self.masks and self.masks[-1][1] is None:
            start, _, playing = self.masks[-1]
            self.masks[-1][1] = max(start, min(t, start + GARDEN_S) if playing == "garden" else t)
        self.action, self.action_t = "none", t
        if skipped is None:
            self.restarts += 1
            self._event(t, "보드가 다시 시작했다 (프레임 번호가 처음으로 돌아갔다)")
        else:
            self._event(t, f"줄이 끊겼다가 다시 왔다 (프레임 번호가 {skipped:.0f}초 건너뛰었다)")

    def _flush_pending(self):
        if self.pending:
            self._event(*self.pending)
            self.pending = None

    def _event(self, t, text):
        self.events.append((self.stamp(t), text))
        self.event_count += 1

    # ---- 줄 하나
    def feed(self, wall, line):
        if line == LINK_MARK:
            self.reopened = self.ref_frame is not None
            return None
        tag, kv = parse_line(line)
        if tag is None:
            self.n["other"] += 1
            return None
        if tag == "SD1":
            ok = self._sd1(kv, wall)
        elif tag == "DET":
            ok = self._det(kv, wall)
        elif tag == "ACT":
            ok = self._act(kv, wall)
        else:
            ok = self._fault_line(kv)
        if tag != "ACT":
            self._flush_pending()
        if not ok:
            self.n["bad"] += 1
            return None
        self.n[tag] += 1
        self.last_wall = wall
        return tag

    def _sd1(self, kv, wall):
        rx = whole(kv, "rx")
        if rx is None or "mode" not in kv:
            return False
        fs = whole(kv, "fs")
        if fs is not None and 40000 < fs < 60000:
            self.fs = fs
        t = self._time(rx & 0xFFFFFFFF, wall)
        self.sd = kv
        mode = kv["mode"]
        if mode != self.mode:
            if self.mode is not None:
                self._event(t, f"보드 모드가 바뀌었다: {self.mode} → {mode}")
            self.mode = mode
        fault = kv.get("fault") == "1" or kv.get("ready") == "0"
        if fault and not self.fault:
            self._event(t, "보드 오디오 오류 (ready=%s fault=%s)" % (kv.get("ready", "?"), kv.get("fault", "?")))
        self.fault = fault
        if "urine_min" in kv:
            self.urine_min = num(kv, "urine_min", None)
        if "fart_min" in kv:
            self.fart_min = num(kv, "fart_min", None)
        self.zone_target = kv.get("zone_target", self.zone_target)
        self.zone_veto = kv.get("zone_veto") == "1"
        for key in ("drops", "log_drops"):
            new, old = whole(kv, key), getattr(self, key)
            if new is not None and old is not None and new > old:
                what = "마이크 입력" if key == "drops" else "글줄"
                self._event(t, f"[주의] 보드가 {what}을 놓쳤다 ({key} {old} → {new})")
            if new is not None:
                setattr(self, key, new)
        self._garden_fields(kv)
        self._set_action(kv.get("action"), t)
        frames = whole(kv, "garden_frames")
        if self.action == "garden" and frames and self.masks and self.masks[-1][1] is None:
            # 재생 도중에 연결하면 시작 줄(ACT)을 못 봤다: 진행 프레임으로 시작 시각을 되짚는다
            start = t - frames / self.fs
            if abs(start - self.masks[-1][0]) > 0.5:
                self.masks[-1][0] = start
                self.action_t = start
                if self.pending:        # 방금 '재생 시작'으로 적으려던 것: 시작은 이미 지났다
                    left = max(0.0, GARDEN_S - frames / self.fs)
                    self.pending = (t, f"정원음 재생 중 (시작은 못 봤다. 남은 {left:.0f}초)")
        return True

    def _garden_fields(self, kv):
        count = whole(kv, "garden_count")
        if count is not None:
            self.garden_count = count

    def _set_action(self, name, t):
        if not name or name == self.action:
            return
        self._flush_pending()               # 미뤄 둔 '재생 시작'이 '재생 끝' 뒤에 적히지 않게
        if self.masks and self.masks[-1][1] is None:
            start, _, playing = self.masks[-1]
            end = min(t, start + GARDEN_S + 0.5) if playing == "garden" else t   # 정원음은 20초를 넘지 않는다
            self.masks[-1][1] = max(end, start)
            self._event(t, "%s 재생 끝" % ACTIONS.get(self.action, self.action))
        if name != "none":
            self.masks.append([t, None, name])
            self.mask_events += 1
            tail = " (20초)" if name == "garden" else ""
            # 보드는 출력 시작(ACT)을 그 원인인 판정 줄(DET)보다 먼저 보낸다: 기록에는 판정이 앞에 오게 다음 줄까지 미룬다
            self.pending = (t, "%s 재생 시작%s" % (ACTIONS.get(name, name), tail))
        self.action, self.action_t = name, t

    def _act(self, kv, wall):
        frame = whole(kv, "frame")
        if frame is None or "action" not in kv:
            return False
        self._set_action(kv["action"], self._time(frame & 0xFFFFFFFF, wall))
        return True

    def _fault_line(self, kv):
        text = " ".join(f"{k}={v}" for k, v in kv.items())
        if text and text != self.fault_text:
            self.fault_text = text
        return bool(kv)

    def _det(self, kv, wall):
        end = whole(kv, "end")
        flags = [whole(kv, key) for key in ("valid", "urine", "fart")]
        if end is None or None in flags:
            return False
        end &= 0xFFFFFFFF
        before = self.breaks
        t = self._time(end, wall)
        d = Det()
        d.t = t
        d.valid, d.urine, d.fart = (bool(v) for v in flags)
        d.au = whole(kv, "audio_u", int(d.urine)) == 1
        d.af = whole(kv, "audio_f", int(d.fart)) == 1
        d.ul = num(kv, "urine_logit")
        d.fl = num(kv, "fart_logit")
        d.level = num(kv, "level_db")
        d.ch = whole(kv, "channel", 0)
        d.loc = whole(kv, "loc", 0) == 1
        d.x, d.y = num(kv, "x"), num(kv, "y")
        if not (d.loc and abs(d.x) <= MAX_XY_M and abs(d.y) <= MAX_XY_M):      # nan 도 여기서 걸린다
            d.loc, d.x, d.y = False, math.nan, math.nan          # 보드는 확정했을 때만 좌표를 낸다
        d.zone = whole(kv, "zone", -1)
        conf = num(kv, "conf", 0.0)
        d.conf = conf if math.isfinite(conf) else 0.0
        d.action = kv.get("action", "none")
        # 이어진 창인가 (프레임 간격이 반 창). 줄을 놓쳤거나 보드가 판정을 새로 시작했으면 처음부터 센다
        step = None if self.prev_end is None or self.breaks != before else (end - self.prev_end) & 0xFFFFFFFF
        joined = step is not None and abs(step - self.fs / 2) <= 2
        prev = self.last_det if joined else None
        self.prev_end = end
        if d.urine:
            self.streak = STREAK_NEED
        elif d.valid and d.au:
            self.streak = min(STREAK_NEED - 1, (self.streak if joined else 0) + 1)
        else:
            self.streak = 0
        if d.valid:
            self.valid_windows += 1
        if d.conf > 0:
            self.tried_windows += 1
        if d.loc:
            self.loc_windows += 1
            if prev is None or not prev.loc:
                self._event(t, f"위치 확정 x {100 * d.x:+.0f} cm, y {100 * d.y:+.0f} cm "
                               f"(신뢰도 {d.conf:.2f}{self._zone_word(d)})")
        if d.urine and (prev is None or not prev.urine):
            self.urine_events += 1
            self._event(t, "소변 감지 (세 창 연속)")
        if d.fart:
            self.fart_t = t
            if prev is None or not prev.fart:
                self.fart_events += 1
                self._event(t, "방귀 감지")
        self._garden_fields(kv)
        # 출력 상태는 ACT 줄이 정확한 시각을 준다. DET 의 action 은 ACT 를 놓쳤을 때만 쓰인다 (같으면 아무 일도 없다)
        infer = num(kv, "infer_us", 0.0)
        self._set_action(d.action, t + (infer / 1e6 if 0 <= infer < 5e6 else 0.0))
        self.last_det = d
        self.dets.append(d)
        return True

    def trim(self, now):
        """시간 그래프 밖으로 나간 것을 버린다."""
        if self.pending and now - self.pending[0] > 1.0:
            self._flush_pending()           # 뒤따라올 판정 줄이 오지 않았다: 미뤄 둔 기록을 그냥 적는다
        edge = now - self.span - 2.0
        while self.dets and self.dets[0].t < edge:
            self.dets.popleft()
        while len(self.masks) > 1 and self.masks[0][1] is not None and self.masks[0][1] < edge:
            self.masks.pop(0)

    # ---- 화면에 쓸 말
    def threshold(self, which):
        value = self.urine_min if which == "urine" else self.fart_min
        return None if value is None else prob(value)

    def garden_left(self, now):
        return max(0.0, GARDEN_S - (now - self.action_t))

    def banner(self, now, wall, link_ok, link_note, waited=0.0):
        """맨 위 큰 글: (종류, 큰 글, 작은 글). waited = 연결된 뒤 줄 없이 지난 시간."""
        got = self.n["SD1"] + self.n["DET"] + self.n["ACT"]
        reset = "보드가 시연 모드가 아닐 수 있다. 보드의 RESET 을 한 번 누른다"
        if not got:
            if self.n["other"] > 20 or (link_ok and waited > 4.0):
                return "lost", "판정 줄이 오지 않는다", reset
            return "wait", "보드를 기다리는 중", link_note
        age = wall - self.last_wall
        if not link_ok or age > STALE_S:
            tail = reset if link_ok and age > 5.0 else link_note
            return "lost", "보드 응답 없음", f"마지막 줄을 받은 지 {age:.0f}초 · {tail}"
        if self.fault:
            return "lost", "보드 오디오 오류", ("보드의 RESET 을 한 번 눌러 다시 시작한다  " + self.fault_text).strip()
        warn = ""
        if self.live and self.mode and self.mode != "urine_garden":
            warn = f"[주의] 보드 모드가 {self.mode} 이다 (시연 모드는 urine_garden. RESET 을 한 번 누른다)"
        if self.action == "garden":
            left = max(0, math.ceil(self.garden_left(now) - 0.05))
            return "mask", "마스킹 재생 중", f"소변을 감지해 정원음을 튼다 · 남은 {left}초"
        if self.action != "none":
            return "mask", "%s 출력 중" % ACTIONS.get(self.action, self.action), warn
        d = self.last_det
        fresh = d is not None and now - d.t < FRESH_S
        if self.fart_t is not None and now - self.fart_t < FART_HOLD_S:
            return "fart", "방귀 감지", warn
        if fresh and d.urine:
            return "urine", "소변 감지", warn
        if fresh and 0 < self.streak < STREAK_NEED and not self.zone_veto:
            return "check", f"소변 확인 중 ({self.streak}/{STREAK_NEED})", warn or "세 창이 이어지면 감지로 본다"
        if not fresh:
            return "idle", "다시 듣는 중", warn or "새 창을 채우는 중"
        return "idle", "듣는 중", warn

    def _zone_word(self, d):
        """보드의 목표 영역 안 / 밖. 영역 거름(zone_veto)이 꺼져 있으면 판정에 쓰이지 않으므로 적지 않는다."""
        if not self.zone_veto:
            return ""
        return {1: ", 목표 영역 안", 0: ", 목표 영역 밖"}.get(d.zone, "")

    def where_text(self, now):
        d = self.last_det
        if d is None or now - d.t >= FRESH_S:
            return "소리 위치(TDOA)  –"
        if d.loc:
            return (f"소리 위치(TDOA)  x {100 * d.x:+.0f} cm · y {100 * d.y:+.0f} cm"
                    f" (신뢰도 {d.conf:.2f}{self._zone_word(d)})")
        text = "소리 위치(TDOA)  미확정"
        if d.conf > 0:
            text += f" (신뢰도 {d.conf:.2f}, 기준 미달)"
        if d.valid and 1 <= d.ch <= 4:
            text += f" · 가장 크게 들린 마이크 J{d.ch}"
        return text

    def count_text(self):
        text = f"소변 감지 {self.urine_events}번 · 방귀 감지 {self.fart_events}번 · 스피커 출력 {self.mask_events}번"
        text += f" · 위치 확정 {self.loc_windows} / {self.valid_windows} 창"
        if self.tried_windows > self.loc_windows:
            text += f" (기준 미달 {self.tried_windows - self.loc_windows})"
        return text

    def status_text(self, link_note):
        parts = [link_note, "받기 전용"]
        if self.mode:
            parts.append(f"모드 {self.mode}")
        parts.append(f"{self.fs} Hz")
        if self.sd.get("profile"):
            parts.append(f"임계값 묶음 {self.sd['profile']}")
        tu, tf = self.threshold("urine"), self.threshold("fart")
        if tu is not None and tf is not None:
            parts.append(f"임계 소변 {100 * tu:.0f}% 방귀 {100 * tf:.0f}%")
        if self.zone_veto:
            parts.append(f"영역 거름 켜짐({self.zone_target})")
        infer = whole(self.sd, "infer_max_us")
        if infer:
            parts.append(f"판정 최대 {infer / 1000:.0f} ms")
        if self.drops:
            parts.append(f"놓친 입력 {self.drops}")
        if self.log_drops:
            parts.append(f"놓친 글줄 {self.log_drops}")
        parts.append(f"받은 줄 {self.n['SD1'] + self.n['DET'] + self.n['ACT']}")
        if self.n["bad"]:
            parts.append(f"못 읽은 줄 {self.n['bad']}")
        if self.restarts:
            parts.append(f"보드 재시작 {self.restarts}")
        return " · ".join(p for p in parts if p)

    def verdict(self, d):
        if d.urine:
            return "소변"
        if d.fart:
            return "방귀"
        if not d.valid:
            return "입력 없음"
        if d.au and not self.zone_veto:
            return f"소변 확인 {self.streak}/{STREAK_NEED}"
        return "미검출"


# ------------------------------------------------------------------ 줄이 오는 곳 (보드 / 기록 / 모의)
class Feed:
    """줄을 모으는 곳. 읽는 스레드가 넣고 화면이 꺼낸다 (deque 의 append / popleft 는 스레드에 안전하다)."""
    live = False

    def __init__(self):
        self.q = deque()
        self.ok = False                 # 지금 줄이 올 수 있는 상태인가
        self.ok_since = None            # 그 상태가 된 때 (clock 값)
        self.note = ""                  # 화면 아래에 보일 연결 상태
        self.done = False               # 더 올 줄이 없다 (기록 재생 끝)
        self.stop = threading.Event()
        self.thread = None

    def clock(self):
        return time.monotonic()

    def put(self, line):
        self.q.append((self.clock(), line))

    def drain(self):
        out = []
        while True:
            try:
                out.append(self.q.popleft())
            except IndexError:
                return out

    def start(self):
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)

    def run(self):
        raise NotImplementedError


def free_text_path(name):
    rec_dir = os.path.join(HERE, "data", "rim")
    os.makedirs(rec_dir, exist_ok=True)
    first = base = os.path.join(rec_dir, os.path.basename(name))
    k = 1
    while os.path.exists(base + ".txt"):
        k += 1
        base = f"{first}_{k}"
    return base + ".txt"


def find_port():
    """Arduino 장치(VID 2341)를 찾는다. -> (포트, 설명)"""
    try:
        from serial.tools import list_ports
        found = [p.device for p in list_ports.comports() if p.vid == ARDUINO_VID]
    except Exception:
        found = []
    if len(found) == 1:
        return found[0], f"Arduino 장치를 찾았다: {found[0]}"
    if found:
        return found[0], "Arduino 장치가 여러 개다 (%s). %s 를 쓴다. 다르면 --port 로 고른다" % (", ".join(found), found[0])
    return DEFAULT_PORT, f"Arduino 장치를 찾지 못해 {DEFAULT_PORT} 를 쓴다 (다르면 --port)"


class SerialFeed(Feed):
    """보드에서 받는다. 쓰기는 하지 않는다. 끊기면 1초마다 다시 연다 (보드를 리셋해도 화면은 그대로 둔다)."""
    live = True

    def __init__(self, port, save_path=None):
        super().__init__()
        self.port = port
        self.save_path = save_path
        self.note = f"{port} 여는 중"

    def run(self):
        import serial
        save = None
        if self.save_path:
            try:
                save = open(self.save_path, "w", encoding="utf-8", newline="\n")
                save.write("# demo_view %s %s\n" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), self.port))
            except OSError as e:
                print(f"[주의] 기록 파일을 만들지 못했습니다 (화면은 그대로 봅니다): {e}")
                save = None
        try:
            while not self.stop.is_set():
                try:
                    # pyserial 은 열 때 DTR 을 올린다. 보드는 DTR 이 올라가 있는 동안만 글줄을 보낸다
                    ser = serial.Serial(self.port, BAUD, timeout=0.1)
                except Exception as e:
                    self.ok = False
                    text = str(e)
                    if "PermissionError" in text or "액세스" in text or "Access is denied" in text:
                        self.note = f"{self.port} 를 다른 프로그램이 쓰고 있다 (시리얼 모니터 등을 닫는다)"
                    elif "FileNotFoundError" in text or "찾을 수 없" in text:
                        self.note = f"{self.port} 가 없다 (보드 USB 를 확인한다. 다른 포트면 --port)"
                    else:
                        self.note = f"{self.port} 를 열지 못했다: {text[:80]}"
                    self.stop.wait(1.0)
                    continue
                self.ok, self.ok_since, self.note = True, self.clock(), f"{self.port} 연결됨"
                self.put(LINK_MARK)
                buf, first = b"", True
                try:
                    try:
                        ser.set_buffer_size(rx_size=1 << 20)
                    except Exception:
                        pass
                    while not self.stop.is_set():
                        data = ser.read(ser.in_waiting or 1)
                        if not data:
                            continue
                        buf += data
                        *lines, buf = buf.split(b"\n")
                        for raw in lines:
                            if first:               # 연 순간에 중간부터 들어온 줄은 버린다
                                first = False
                                continue
                            text = raw.decode("ascii", "replace").strip()
                            if text:
                                self.put(text)
                                # 글줄만 남긴다 (다른 펌웨어의 원본 스트림이 오면 깨진 글자가 파일에 쌓인다)
                                if save and text.isascii() and text.isprintable():
                                    save.write(text + "\n")
                        if len(buf) > 8192:         # 줄바꿈이 없는 바이트 (다른 펌웨어의 원본 스트림): 쌓지 않는다
                            buf = b""
                            self.put("?")
                        if save and lines:
                            save.flush()
                except Exception as e:
                    self.note = f"{self.port} 연결이 끊겼다. 다시 여는 중 ({str(e)[:60]})"
                finally:
                    self.ok = False
                    try:
                        ser.close()
                    except Exception:
                        pass
                self.stop.wait(1.0)
        finally:
            if save:
                save.close()


def line_frame(line):
    """줄의 프레임 번호 (DET end / SD1 rx / ACT frame). 없으면 None."""
    tag, kv = parse_line(line)
    key = {"DET": "end", "SD1": "rx", "ACT": "frame"}.get(tag)
    return whole(kv, key) if key else None


class ReplayFeed(Feed):
    """저장해 둔 글줄을 보드 시각에 맞춰 다시 흘린다."""

    def __init__(self, path, speed=1.0):
        super().__init__()
        self.path = path
        self.speed = max(0.05, float(speed))
        self.t0 = None                  # 받기 시작한 때 (창을 만드는 동안에는 시계가 가지 않는다)
        self.t_done = None              # 마지막 줄을 넘긴 때 (그 뒤로는 시계를 세워 마지막 장면이 남게 한다)
        self.sent = 0
        self.note = f"기록 재생 {os.path.basename(path)}" + (f" ×{self.speed:g}" if self.speed != 1 else "")

    def clock(self):
        if self.t0 is None:
            return 0.0
        t = (time.monotonic() - self.t0) * self.speed
        return t if self.t_done is None else min(t, self.t_done + 1.5)

    def run(self):
        self.t0 = time.monotonic()
        self.ok = True
        fs, ref, at = FS_DEFAULT, None, 0.0
        try:
            with open(self.path, encoding="utf-8", errors="replace") as f:
                for raw in f:
                    if self.stop.is_set():
                        return
                    line = raw.strip()
                    frame = line_frame(line)
                    if frame is None:
                        if line.startswith("AUDIO_FAULT "):   # 프레임 번호가 없는 보드 줄: 기다리지 않고 넘긴다
                            self.put(line)
                        continue
                    if ref is not None:
                        delta = ((frame - ref + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)
                        if 0 < delta < 3.0 * fs:
                            at += delta / fs
                        elif delta >= 3.0 * fs or delta < -JUMP_BACK_S * fs:
                            at += 0.5                         # 이어지지 않는 곳은 기다리지 않는다
                    if ref is None or delta > 0 or delta < -JUMP_BACK_S * fs:
                        ref = frame
                    while self.clock() < at and not self.stop.is_set():
                        time.sleep(min(0.05, max(0.001, (at - self.clock()) / self.speed)))
                    self.put(line)
                    self.sent += 1
            if self.sent:
                self.note += " · 끝"
            else:
                self.note = f"{os.path.basename(self.path)}: 이 파일에는 보드 줄(SD1 / DET / ACT)이 없다"
        except OSError as e:
            self.note = f"기록을 읽지 못했다: {e}"
        finally:
            self.t_done = self.clock()
            self.ok = False
            self.done = True


def sim_lines(seed=1, fs=FS_DEFAULT, start=100.0):
    """모의 신호: (보드 시각 초, 줄)을 끝없이 낸다. 시연 펌웨어(2026-11-20)의 줄 모양과 정원음 시간을 흉내 낸다.
    화면 연습과 시험용이다. 측정이 아니다."""
    rng = random.Random(seed)
    urine_min, fart_min = -0.4, 2.751535
    count, last_frames = 0, 0
    t0 = start

    def suffix(output, frames, listening, played=None):
        played = count if played is None else played
        return (f" controller=garden garden_count={played} garden_frames={frames} garden_peak={6200 if frames else 0}"
                f" garden_listening={int(listening)} garden_asset_db=3")

    def sd1(t, output, frames, listening, played):
        action = "garden" if output else "none"
        return (f"SD1 fs={fs} ready=1 fault=0 mode=urine_garden calibrated=0 output={int(output)} action={action} ref=1"
                f" gain_db=3.0 mask_gain_db=3.0 mask_peak=0 mask_peak_max=0 mask_frames=0 tone_frames=0 mask_armed=1"
                f" zone_veto=0 zone_target=center delay=96 rx={int(t * fs)} drops=0 irq_max_us=24 infer_max_us=332199"
                f" log_drops=0 profile=playback urine_min={urine_min:.6f} fart_min={fart_min:.6f} anc_gain_db=0.00"
                f" anc_gain_target_db=0.00 anc_peak=0 anc_peak_max=0" + suffix(output, frames, listening, played))

    def det(end, kind, streak, output, frames, listening):
        ul, fl = min(-1.0, rng.gauss(-9.2, 1.8)), min(2.0, rng.gauss(-2.8, 2.0))
        level, ch = rng.gauss(-65, 2.5), rng.choices([1, 2, 3, 4], [30, 5, 15, 50])[0]
        x = y = math.nan
        loc, zone, conf = 0, -1, 0.0
        if kind == "other":                                     # 판정 대상이 아닌 큰 소리 (문 쪽 왼쪽)
            ul, fl, level, ch = rng.gauss(-6.5, 1.0), rng.gauss(-1.5, 1.0), rng.gauss(-48, 2), 2
            if rng.random() < 0.6:
                loc, x, y, conf = 1, rng.gauss(-0.30, 0.03), rng.gauss(-0.26, 0.03), rng.uniform(0.45, 0.8)
        elif kind == "urine":
            ul, fl, level, ch = rng.uniform(1.0, 3.8), rng.gauss(-7.5, 1.0), rng.gauss(-51, 1.5), rng.choice([1, 4])
            if rng.random() < 0.5:
                loc, x, y, conf = 1, rng.gauss(0.18, 0.02), rng.gauss(0.24, 0.02), rng.uniform(0.4, 0.7)
            elif rng.random() < 0.5:
                conf = rng.uniform(0.1, 0.35)                   # 값은 나왔지만 기준 미달
        elif kind == "fart":
            ul, fl, level, ch = rng.gauss(-9.8, 1.0), rng.uniform(3.5, 5.0), rng.gauss(-45, 3), 4
        if loc:
            x, y = round(x, 2), round(y, 2)
            zone = int(abs(x) <= ZONE_HALF_M and abs(y) <= ZONE_HALF_M)
        au, af = int(ul >= urine_min), int(fl >= fart_min)
        urine = int(au and streak >= STREAK_NEED)
        action = "garden" if output else "none"
        infer = rng.randint(282000, 333000)
        return (f"DET end={int(end * fs)} valid=1 urine={urine} fart={af} audio_u={au} audio_f={af}"
                f" urine_logit={ul:.6f} fart_logit={fl:.6f} level_db={level:.2f} channel={ch} output={int(output)}"
                f" action={action} calibrated=0 gain_db=3.0 mask_gain_db=3.0 x={x:.3f} y={y:.3f} loc={loc} zone={zone}"
                f" conf={conf:.3f} infer_us={infer} prep_us=86650 feat_us=180780 anc_gain_db=0.00"
                f" anc_gain_target_db=0.00 anc_peak=0 anc_peak_max=0" + suffix(output, frames, listening))

    def act(t, action):
        return (f"ACT frame={int(t * fs)} action={action} calibrated=0 mask_gain_db=3.0 mask_peak=0 mask_peak_max=0"
                f" mask_frames=0 tone_frames=0")

    script = ["quiet"] * 8 + ["other"] * 4 + ["quiet"] * 6 + ["urine"] * 3 + ["quiet"] * 10 + ["fart"] + ["quiet"] * 8
    next_sd = t0 + 0.2
    while True:
        out, end, streak, garden, before = [], t0, 0, None, last_frames
        for kind in script:
            end += HOP_S
            streak = streak + 1 if kind == "urine" else 0
            emit = end + 0.3                                    # 판정에 걸리는 시간만큼 늦게 나온다
            if kind == "urine" and streak >= STREAK_NEED:
                count += 1
                garden = emit
                heapq.heappush(out, (emit, 0, act(emit, "garden")))
                heapq.heappush(out, (emit, 1, det(end, kind, streak, True, 96, False)))
                heapq.heappush(out, (garden + GARDEN_S, 0, act(garden + GARDEN_S, "none")))
                last_frames = GARDEN_FRAMES
                end = garden + GARDEN_S + GARDEN_TAIL_S + 1.0 - HOP_S   # 입력을 버린 뒤 새 창을 다 채워야 다음 판정
                streak = 0
                continue
            heapq.heappush(out, (emit, 1, det(end, kind, streak, False, last_frames, True)))
        while next_sd <= end + 0.3:                             # 이 주기의 마지막 DET 가 나오는 때까지
            t = next_sd
            playing = garden is not None and garden <= t < garden + GARDEN_S
            listening = garden is None or not (garden <= t < garden + GARDEN_S + GARDEN_TAIL_S)
            frames = before if garden is None or t < garden else min(GARDEN_FRAMES, int((t - garden) * fs))
            played = count - 1 if garden is not None and t < garden else count   # 이 줄이 나갈 때까지의 재생 횟수
            heapq.heappush(out, (t, 2, sd1(t, playing, frames, listening, played)))
            next_sd += 1.0
        while out:
            t, _, line = heapq.heappop(out)
            yield t, line
        t0 = end


class SimFeed(Feed):
    """보드 없이 화면을 연습할 때 쓰는 모의 신호."""

    def __init__(self):
        super().__init__()
        self.note = "모의 신호 (보드 데이터가 아니다)"

    def run(self):
        self.ok = True
        gen = sim_lines()
        base = None
        t0 = time.monotonic()
        for t, line in gen:
            if base is None:
                base = t
            while time.monotonic() - t0 < t - base:
                if self.stop.wait(min(0.05, max(0.001, t - base - (time.monotonic() - t0)))):
                    return
            if self.stop.is_set():
                return
            self.put(line)


# ------------------------------------------------------------------ 글 화면 (--text)
def run_text(a, feed, st):
    print("    시각       판정            입력            소변     방귀    스피커    위치")
    shown = 0
    t_end = time.monotonic() + a.seconds if a.seconds > 0 else None
    note = None
    try:
        while True:
            for wall, line in feed.drain():
                if st.feed(wall, line) == "DET":
                    d = st.last_det
                    pu, pf = prob(d.ul), prob(d.fl)
                    pos = f"x {100 * d.x:+.0f}, y {100 * d.y:+.0f} cm (신뢰도 {d.conf:.2f})" if d.loc else (
                        f"미확정 (신뢰도 {d.conf:.2f})" if d.conf > 0 else "미확정")
                    print("%s  %-12s  J%d %7.2f dBFS  %5s  %5s   %-6s  %s" % (
                        st.stamp(d.t), st.verdict(d), d.ch, d.level,
                        "-" if not d.valid or pu is None else f"{100 * pu:.0f}%",
                        "-" if not d.valid or pf is None else f"{100 * pf:.0f}%",
                        ACTIONS.get(st.action, "-"), pos))
                shown = max(shown, st.event_count - len(st.events))
                while shown < st.event_count:
                    print("    [기록] %s  %s" % st.events[shown - st.event_count])
                    shown += 1
            st.trim(st.now(feed.clock()))
            if feed.note != note:
                note = feed.note
                print(f"    [알림] {note}")
            if feed.done and not feed.q:
                break
            if t_end is not None and time.monotonic() >= t_end:
                break
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    print()
    print("  " + st.count_text())
    print("  " + st.status_text(feed.note))
    return 0


# ------------------------------------------------------------------ 그래프 화면
COLORS = dict(bg="#14171c", panel="#1d2129", line="#5c6470", text="#e8eaed", dim="#9aa3ad",
              urine="#4da3ff", urine_dim="#2b527a", fart="#ffa64d", fart_dim="#7a5330",
              mask="#4cd97b", loc="#f2e05c", loc_dim="#6e6836", level="#c9ced6",
              wait="#3a4049", idle="#2e3540", check="#2b527a", lost="#b23b3b", mic="#7d8794", mic_hot="#ffffff")


def run_gui(a, feed, st, hidden=False):
    """그래프 화면. 돌려주는 값: 0 정상, 2 화면을 띄우지 못했다. hidden 은 시험용 (창을 화면에 내놓지 않는다)."""
    try:
        import numpy as np
        import pyqtgraph as pg
        from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
    except ImportError as e:
        print(f"그래프 화면에 필요한 패키지가 없습니다 ({e}).  {PIP_HINT}\n글로만 보려면 --text 를 붙인다.")
        return 2

    pg.setConfigOptions(antialias=True, background=COLORS["bg"], foreground=COLORS["dim"])
    app = pg.mkQApp("매너 변기 시연")
    scr = app.primaryScreen().availableGeometry() if app.primaryScreen() else None
    sw, sh = (scr.width(), scr.height()) if scr else (1280, 720)
    W, H = min(1500, int(0.96 * sw)), min(900, int(0.92 * sh))
    if a.window:
        W, H = a.window
    pt = max(9, min(15, round(min(H / 62, W / 100))))         # 창 크기에 맞춘 글자 크기 (멀리서도 읽히게)
    family = "Malgun Gothic" if sys.platform == "win32" else app.font().family()

    def font(scale=1.0, bold=False):
        f = QtGui.QFont(family)
        f.setPointSizeF(pt * scale)
        f.setBold(bold)
        return f

    app.setFont(font())

    class Gauge(QtWidgets.QWidget):
        """가로 막대: 값(0..1), 임계 표시, 넘었으면 밝게."""

        def __init__(self, color, dim):
            super().__init__()
            self.color, self.dim = QtGui.QColor(color), QtGui.QColor(dim)
            self.value = (None, None, False)
            self.setMinimumHeight(int(pt * 2.6))

        def set(self, frac, mark=None, lit=False):
            value = (None if frac is None else round(frac, 3), None if mark is None else round(mark, 3), bool(lit))
            if value != self.value:
                self.value = value
                self.update()

        def paintEvent(self, _event):
            frac, mark, lit = self.value
            p = QtGui.QPainter(self)
            p.setRenderHint(QtGui.QPainter.Antialiasing)
            r = QtCore.QRectF(self.rect()).adjusted(1, 4, -1, -4)
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor(COLORS["panel"]))
            p.drawRoundedRect(r, 5, 5)
            if frac is not None and frac > 0:
                p.setBrush(self.color if lit else self.dim)
                p.drawRoundedRect(QtCore.QRectF(r.x(), r.y(), max(4.0, r.width() * min(1.0, frac)), r.height()), 5, 5)
            if mark is not None:
                x = r.x() + r.width() * min(1.0, max(0.0, mark))
                p.setPen(QtGui.QPen(QtGui.QColor(COLORS["text"]), 2))
                p.drawLine(QtCore.QPointF(x, r.y() - 3), QtCore.QPointF(x, r.bottom() + 3))
            p.end()

    def label(text="", scale=1.0, bold=False, color="text", wrap=False):
        w = QtWidgets.QLabel(text)
        w.setTextFormat(QtCore.Qt.PlainText)        # 깨진 보드 줄의 글자를 HTML 로 읽지 않게
        w.setFont(font(scale, bold))
        w.setStyleSheet(f"color:{COLORS[color]};")
        w.setWordWrap(wrap)
        return w

    root = QtWidgets.QWidget()
    root.setWindowTitle("매너 변기 · 보드(H7) 판정 화면" + (" [모의 신호]" if isinstance(feed, SimFeed) else ""))
    root.setStyleSheet(f"background:{COLORS['bg']}; color:{COLORS['text']};")
    grid = QtWidgets.QGridLayout(root)
    grid.setContentsMargins(14, 10, 14, 10)
    grid.setHorizontalSpacing(16)
    grid.setVerticalSpacing(8)

    title = label("매너 변기 · 실시간 판정", 1.3, True)
    about = label("판정과 위치 계산은 보드(H7)가 한다. 노트북은 받은 값을 그린다", 0.9, False, "dim")
    link = label("", 1.0, True)
    link.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
    top = QtWidgets.QHBoxLayout()
    top.setSpacing(14)
    top.addWidget(title)
    top.addWidget(about)
    top.addStretch(1)
    top.addWidget(link)
    for w in (about, link):             # 긴 글이 창을 넓히지 않게 (좁으면 잘린다)
        w.setMinimumWidth(10)
    grid.addLayout(top, 0, 0, 1, 2)

    # ---- 부스 평면도
    V = 0.88
    pm = pg.PlotWidget()
    pm.setAspectLocked(True)
    pm.setMouseEnabled(False, False)
    pm.setMenuEnabled(False)
    pm.hideButtons()
    pm.hideAxis("left")
    pm.hideAxis("bottom")
    pm.setXRange(-V, V, padding=0)
    pm.setYRange(-V, V, padding=0)
    pm.addItem(pg.PlotCurveItem([-.5, .5, .5, -.5, -.5], [.5, .5, -.5, -.5, .5], pen=pg.mkPen(COLORS["line"], width=2)))
    seat = QtWidgets.QGraphicsEllipseItem(a.seat[0] - 0.17, a.seat[1] - 0.21, 0.34, 0.42)
    seat.setPen(pg.mkPen(COLORS["line"], width=1, style=QtCore.Qt.DotLine))
    pm.addItem(seat)
    zone_curve = pg.PlotCurveItem(pen=pg.mkPen(COLORS["loc_dim"], width=1.5, style=QtCore.Qt.DashLine))
    pm.addItem(zone_curve)

    def map_text(text, x, y, color="dim", scale=0.9, anchor=(0.5, 0.5)):
        item = pg.TextItem(text, color=COLORS[color], anchor=anchor)
        item.setFont(font(scale))
        item.setPos(x, y)
        pm.addItem(item)
        return item

    map_text("의자 쪽 (뒤)", 0, 0.76)
    map_text("출입문 쪽", 0, -0.76)
    map_text("변기 커버", a.seat[0] - 0.19, a.seat[1], "line", 0.8, (1.0, 0.5))    # 타원 왼쪽 바깥 (점이 찍히는 자리를 비운다)
    zone_text = map_text("목표 영역", 0, 0, "loc_dim", 0.75, (0.5, 0.0))            # 사각형 아래 바깥
    for i, (x, y) in enumerate(MICS):
        map_text(f"J{i + 1}", x + (0.13 if x > 0 else -0.13), y + (0.11 if y > 0 else -0.11), "text", 1.0)
    mic_item = pg.ScatterPlotItem(pxMode=True)
    trail_item = pg.ScatterPlotItem(pxMode=True)
    dot_item = pg.ScatterPlotItem(pxMode=True)
    for item in (mic_item, trail_item, dot_item):
        pm.addItem(item)
    dot_text = map_text("", 0, 0, "loc", 0.9, (0.5, 1.6))
    grid.addWidget(pm, 1, 0)

    # ---- 오른쪽: 상태, 막대
    side = QtWidgets.QVBoxLayout()
    side.setSpacing(8)
    big = label("", 3.0, True)
    big.setAlignment(QtCore.Qt.AlignCenter)
    big.setFixedHeight(int(pt * 7.5))
    small = label("", 1.2, False, "text", True)
    small.setAlignment(QtCore.Qt.AlignCenter)
    small.setMinimumHeight(int(pt * 2.6))
    side.addWidget(big)
    side.addWidget(small)
    bars = QtWidgets.QGridLayout()
    bars.setHorizontalSpacing(10)
    rows = {}
    for r, (key, name, color, dim) in enumerate([("urine", "소변", COLORS["urine"], COLORS["urine_dim"]),
                                                 ("fart", "방귀", COLORS["fart"], COLORS["fart_dim"]),
                                                 ("level", "소리 크기", COLORS["level"], COLORS["line"])]):
        g, v = Gauge(color, dim), label("", 1.1, True)
        v.setMinimumWidth(int(pt * 11))
        v.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        bars.addWidget(label(name, 1.1, True), r, 0)
        bars.addWidget(g, r, 1)
        bars.addWidget(v, r, 2)
        rows[key] = (g, v)
    bars.setColumnStretch(1, 1)
    side.addLayout(bars)
    hint = label("흰 선 = 보드의 임계값. 소변은 세 창이 이어서 넘어야 감지다", 0.85, False, "dim", True)
    where = label("", 1.05, False, "text", True)
    counts = label("", 0.95, False, "dim", True)
    side.addWidget(hint)
    side.addSpacing(6)
    side.addWidget(where)
    side.addWidget(counts)
    side.addStretch(1)
    side_box = QtWidgets.QWidget()
    side_box.setLayout(side)
    side_box.setMinimumWidth(int(W * 0.5))
    pm.setMinimumSize(int(H * 0.36), int(H * 0.36))
    grid.addWidget(side_box, 1, 1)

    # ---- 시간 그래프
    tl = pg.GraphicsLayoutWidget()
    tl.ci.layout.setContentsMargins(0, 0, 0, 0)
    tl.ci.layout.setSpacing(2)
    p_level = tl.addPlot(row=0, col=0)
    p_rows = tl.addPlot(row=1, col=0)
    tl.ci.layout.setRowStretchFactor(0, 2)
    tl.ci.layout.setRowStretchFactor(1, 3)
    span = st.span
    for p in (p_level, p_rows):
        p.setMouseEnabled(False, False)
        p.setMenuEnabled(False)
        p.hideButtons()
        p.disableAutoRange()
        p.setXRange(-span, 0, padding=0)
        p.showGrid(x=True, y=False, alpha=0.15)
        p.getAxis("left").setWidth(int(pt * 6.5))
        for ax in ("left", "bottom"):
            p.getAxis(ax).setStyle(tickFont=font(0.8))
            p.getAxis(ax).setTextPen(COLORS["dim"])
    p_level.setYRange(-84, -16, padding=0)
    p_level.getAxis("left").setTicks([[(-80, "-80"), (-60, "-60"), (-40, "-40"), (-20, "dBFS -20")]])
    p_level.getAxis("bottom").setStyle(showValues=False)
    p_rows.setYRange(-0.15, 4.0, padding=0)
    p_rows.getAxis("left").setTicks([[(3.4, "소변"), (2.4, "방귀"), (1.4, "스피커"), (0.4, "위치")]])
    p_rows.setLabel("bottom", "초 (오른쪽 끝이 지금)")
    p_rows.getAxis("bottom").label.setFont(font(0.8))
    level_curve = pg.PlotCurveItem(pen=pg.mkPen(COLORS["level"], width=1.5), connect="finite")
    if hasattr(level_curve, "setSegmentedLineMode"):
        level_curve.setSegmentedLineMode("on")      # 굵은 선을 한 덩어리로 그리면 --span 600 에서 한 번에 30 ms 가 든다
    p_level.addItem(level_curve)
    no_pen = pg.mkPen(None)

    def bar_item(y0):
        item = pg.BarGraphItem(x0=[0.0], x1=[0.0], y0=y0, height=0.8, pen=no_pen, brush=COLORS["line"])
        item.setVisible(False)
        p_rows.addItem(item)
        return item

    bar = dict(urine=bar_item(3.0), fart=bar_item(2.0), mask=bar_item(1.0), loc=bar_item(0.0))
    brush = {k: pg.mkBrush(COLORS[k]) for k in ("urine", "urine_dim", "fart", "fart_dim", "mask", "loc", "loc_dim")}
    grid.addWidget(tl, 2, 0, 1, 2)

    tl.setMinimumHeight(int(H * 0.27))
    events = label("", 0.9, False, "text")
    events.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
    events.setFixedHeight(int(pt * 0.9 * 1.75 * EVENT_LINES))
    events.setMinimumWidth(10)                      # 긴 글이 창을 넓히지 않게
    status = label("", 0.8, False, "dim", True)
    grid.addWidget(events, 3, 0, 1, 2)
    grid.addWidget(status, 4, 0, 1, 2)
    grid.setRowStretch(1, 5)
    grid.setRowStretch(2, 3)
    grid.setColumnStretch(0, 4)
    grid.setColumnStretch(1, 5)

    shown = {}

    def put(widget, text):
        """글이 바뀌었을 때만 다시 그린다."""
        if shown.get(widget) != text:
            shown[widget] = text
            widget.setText(text)

    def paint_banner(kind, head, sub):
        key = (kind, head)
        if shown.get(big) != key:
            shown[big] = key
            color = {"mask": COLORS["mask"], "fart": COLORS["fart"], "urine": COLORS["urine"]}.get(kind, COLORS[kind])
            ink = "#101317" if kind in ("mask", "fart", "urine") else COLORS["text"]
            big.setStyleSheet(f"background:{color}; color:{ink}; border-radius:10px; padding:6px;")
            big.setText(head)
        put(small, sub)

    def set_bars(item, x0, x1, brushes):
        if not x0:
            item.setVisible(False)
            return
        item.setOpts(x0=np.asarray(x0, float), x1=np.asarray(x1, float), brushes=brushes)
        item.setVisible(True)

    def draw_zone():
        """보드의 목표 영역. 영역 거름이 켜져 있을 때만 그린다 (꺼져 있으면 판정에 쓰이지 않는다)."""
        key = (st.zone_veto, st.zone_target)
        if shown.get(zone_curve) == key:
            return
        shown[zone_curve] = key
        zone_curve.setVisible(st.zone_veto)
        zone_text.setVisible(st.zone_veto)
        cx, cy = ZONE_TARGETS.get(st.zone_target, ZONE_TARGETS["center"])
        h = ZONE_HALF_M
        zone_curve.setData([cx - h, cx + h, cx + h, cx - h, cx - h], [cy + h, cy + h, cy - h, cy - h, cy + h])
        zone_text.setPos(cx, cy - h)

    def edge(q, x, y):
        """그림 밖이라 가장자리에 붙여 그린 점은 벗어난 쪽을 가리키는 세모로 한다."""
        dx, dy = q.x - x, q.y - y
        if not dx and not dy:
            return "o"
        if abs(dx) >= abs(dy):
            return "t2" if dx > 0 else "t3"
        return "t1" if dy > 0 else "t"

    def draw_map(now):
        draw_zone()
        d = st.last_det
        fresh = d is not None and now - d.t < FRESH_S
        hot = d.ch - 1 if fresh and d.valid and 1 <= d.ch <= 4 else -1
        loud = 0.0 if not fresh or not math.isfinite(d.level) else min(1.0, max(0.0, (d.level + 75) / 35))
        mic_item.setData(spots=[dict(pos=MICS[i], size=(22 + 16 * loud) if i == hot else 16,
                                     brush=pg.mkBrush(COLORS["mic_hot" if i == hot else "mic"]),
                                     pen=pg.mkPen(COLORS["bg"], width=2)) for i in range(4)])
        pts = [q for q in st.dets if q.loc and now - q.t < TRAIL_S]
        lim = V - 0.05
        trail, head = [], None
        for q in pts:
            age = now - q.t
            x, y = max(-lim, min(lim, q.x)), max(-lim, min(lim, q.y))
            if q is pts[-1] and age < LOC_HOLD_S:
                head = (q, x, y, age)
            else:
                c = QtGui.QColor(COLORS["loc"])
                c.setAlphaF(max(0.12, 0.6 * (1 - age / TRAIL_S)))
                trail.append(dict(pos=(x, y), size=10, symbol=edge(q, x, y), brush=pg.mkBrush(c), pen=pg.mkPen(None)))
        trail_item.setData(spots=trail) if trail else trail_item.clear()
        if head is None:
            dot_item.clear()
            if shown.get(dot_text) != "":
                shown[dot_text] = ""
                dot_text.setText("")
            return
        q, x, y, age = head
        c = QtGui.QColor(COLORS["loc"])
        c.setAlphaF(1.0 if age < 1.0 else max(0.35, 1.0 - (age - 1.0) / LOC_HOLD_S))
        dot_item.setData(spots=[dict(pos=(x, y), size=26, symbol=edge(q, x, y), brush=pg.mkBrush(c),
                                     pen=pg.mkPen(COLORS["text"], width=2))])
        text = f"x {100 * q.x:+.0f}, y {100 * q.y:+.0f} cm"
        if shown.get(dot_text) != (text, x, y):
            shown[dot_text] = (text, x, y)
            dot_text.setText(text)
            dot_text.setPos(x, y)

    def draw_gauges(now):
        d = st.last_det
        if d is None or now - d.t >= FRESH_S:
            for g, v in rows.values():
                g.set(None, None)
                put(v, "–")
            rows["urine"][0].set(None, st.threshold("urine"))
            rows["fart"][0].set(None, st.threshold("fart"))
            return
        pu, pf = (prob(d.ul), prob(d.fl)) if d.valid else (None, None)
        dots = ""
        if not st.zone_veto:
            dots = "  " + "●" * st.streak + "○" * (STREAK_NEED - st.streak)
        rows["urine"][0].set(pu, st.threshold("urine"), d.au)
        put(rows["urine"][1], "–" if pu is None else f"{100 * pu:.0f}%{dots}")
        rows["fart"][0].set(pf, st.threshold("fart"), d.af)
        put(rows["fart"][1], "–" if pf is None else f"{100 * pf:.0f}%")
        if math.isfinite(d.level):
            rows["level"][0].set(min(1.0, max(0.0, (d.level + 80) / 60)), None, True)
            put(rows["level"][1], f"{d.level:.0f} dBFS")
        else:
            rows["level"][0].set(None)
            put(rows["level"][1], "–")

    def draw_timeline(now):
        xs, ys, prev = [], [], None
        cols = dict(urine=([], [], []), fart=([], [], []), loc=([], [], []))
        for d in st.dets:
            x1 = d.t - now
            if x1 < -span - HOP_S:
                continue
            if prev is not None and d.t - prev > 2 * HOP_S + 0.1:
                xs.append(x1 - HOP_S)
                ys.append(math.nan)                       # 보드가 듣지 않은 구간은 선을 끊는다
            prev = d.t
            xs.append(x1)
            ys.append(d.level if math.isfinite(d.level) else math.nan)
            for key, on, strong in (("urine", d.au or d.urine, d.urine), ("fart", d.af or d.fart, d.fart),
                                    ("loc", d.loc or d.conf > 0, d.loc)):
                if on:
                    cols[key][0].append(x1 - HOP_S)
                    cols[key][1].append(x1)
                    cols[key][2].append(brush[key if strong else key + "_dim"])
        level_curve.setData(np.asarray(xs, float), np.asarray(ys, float))
        for key, (x0, x1, b) in cols.items():
            set_bars(bar[key], x0, x1, b)
        m0, m1 = [], []
        for start, end, _name in st.masks:
            b = (now if end is None else end) - now
            if b > -span:
                m0.append(max(-span, start - now))
                m1.append(min(0.0, b))
        set_bars(bar["mask"], m0, m1, [brush["mask"]] * len(m0))

    errors = [0]
    t_end = time.monotonic() + a.seconds if a.seconds > 0 else None

    def tick():
        try:
            wall = feed.clock()
            for w, line in feed.drain():
                st.feed(w, line)
            now = st.now(wall)
            st.trim(now)
            waited = wall - feed.ok_since if feed.ok and feed.ok_since is not None else 0.0
            kind, head, sub = st.banner(now, wall, feed.ok or feed.done, feed.note, waited)
            if feed.done and not feed.q and st.last_wall is None:
                kind, head, sub = "lost", "보드 줄이 없는 기록", feed.note
            elif feed.done and not feed.q and wall - st.last_wall > 1.0:
                kind, head, sub = "wait", "기록 재생 끝", feed.note
            paint_banner(kind, head, sub)
            link_text = "● " + feed.note if feed.ok else "○ " + feed.note
            if shown.get(link) != (link_text, feed.ok):
                shown[link] = (link_text, feed.ok)
                tone = COLORS["mask"] if feed.ok and feed.live else (COLORS["fart"] if feed.ok else COLORS["lost"])
                if feed.done:
                    tone = COLORS["dim"]                # 기록을 끝까지 본 것은 오류가 아니다
                link.setStyleSheet(f"color:{tone};")
                link.setText(link_text)
            draw_map(now)
            draw_gauges(now)
            draw_timeline(now)
            put(where, st.where_text(now))
            put(counts, st.count_text())
            put(events, "\n".join(f"{when}   {what}" for when, what in list(st.events)[-EVENT_LINES:]))
            put(status, st.status_text(feed.note))
            if t_end is not None and time.monotonic() >= t_end:
                app.quit()
        except Exception as e:          # Qt 슬롯 밖으로 예외가 나가면 프로그램이 그냥 죽는다
            errors[0] += 1
            status.setText(f"[오류 {errors[0]}번] {type(e).__name__}: {e}")
            if errors[0] >= 20:
                import traceback
                traceback.print_exc()
                app.quit()

    def toggle_full():
        root.showNormal() if root.isFullScreen() else root.showFullScreen()

    shortcut = getattr(QtWidgets, "QShortcut", None) or QtGui.QShortcut
    keys = [shortcut(QtGui.QKeySequence("F11"), root, toggle_full),
            shortcut(QtGui.QKeySequence("Esc"), root, lambda: root.showNormal() if root.isFullScreen() else None)]
    root.resize(W, H)
    if scr and not a.window:
        root.move(scr.x() + (sw - W) // 2, scr.y() + (sh - H) // 2)
    if hidden:
        root.setAttribute(QtCore.Qt.WA_DontShowOnScreen, True)
    if a.full and not hidden:
        root.showFullScreen()
    else:
        root.show()
        if scr and not a.window and not hidden:
            app.processEvents()             # 배치가 창을 키웠거나 창 틀 때문에 작업 표시줄에 걸리면 그만큼 올린다
            frame = root.frameGeometry()
            over = frame.bottom() - scr.bottom()
            if over > 0:
                root.move(frame.x(), max(scr.y(), frame.y() - over))
    timer = QtCore.QTimer()
    timer.timeout.connect(tick)
    timer.start(100)
    feed.start()                         # 창을 다 만든 뒤에 받기 시작한다
    try:
        import signal
        signal.signal(signal.SIGINT, lambda *_: app.quit())
    except Exception:
        pass
    exec_ = getattr(app, "exec", None) or app.exec_
    exec_()
    timer.stop()
    if a.shot:
        tick()
        ok = root.grab().save(a.shot)
        print(f"[기록] 화면 그림 {a.shot}" if ok else f"[주의] 화면 그림을 저장하지 못했습니다: {a.shot}")
    del keys
    return 0


# ------------------------------------------------------------------ 실행
def seat_from_config():
    """변기 커버 자리 (그림에만 쓴다). array_config.json 을 못 읽으면 기본값."""
    try:
        import json
        with open(os.path.join(HERE, "array_config.json"), encoding="utf-8") as f:
            c = json.load(f)["zone"]["center_m"]
        return float(c[0]), float(c[1])
    except Exception:
        return SEAT_XY


def main(argv=None):
    ap = argparse.ArgumentParser(description="시연 화면: 보드(H7)가 내린 판정과 TDOA 위치를 본다 (받기 전용)")
    ap.add_argument("--port", help=f"보드 포트 (예: {DEFAULT_PORT}). 안 주면 Arduino 장치를 찾는다")
    ap.add_argument("--replay", metavar="파일", help="저장해 둔 보드 글줄을 다시 본다 (보드 없이)")
    ap.add_argument("--speed", type=float, default=1.0, help="--replay 빠르기 (배)")
    ap.add_argument("--sim", action="store_true", help="보드 없이 모의 신호로 화면을 연습한다 (측정이 아니다)")
    ap.add_argument("--name", help="받은 글줄을 data/rim/<이름>.txt 에 남긴다 (--replay 로 다시 볼 수 있다)")
    ap.add_argument("--text", action="store_true", help="그래프 화면 없이 글로만 본다")
    ap.add_argument("--seconds", type=float, default=0.0, help="이 시간이 지나면 끝낸다 (0 = 끌 때까지)")
    ap.add_argument("--span", type=float, default=SPAN_S, help="시간 그래프에 보이는 길이 (초)")
    ap.add_argument("--window", metavar="가로x세로", help="창 크기 (예: 1280x720). 안 주면 화면에 맞춘다")
    ap.add_argument("--full", action="store_true", help="전체 화면으로 시작 (F11 로 바꾼다)")
    ap.add_argument("--shot", metavar="PNG", help="끝낼 때 화면을 그림 파일로 남긴다")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):     # 출력을 파일 / 파이프로 돌리면 cp949 가 되어 못 찍는 글자에서 죽는다
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    if sum(bool(v) for v in (a.replay, a.sim, a.port)) > 1:
        ap.error("--port, --replay, --sim 은 하나만 고른다")
    if a.name and (a.replay or a.sim):
        ap.error("--name 은 보드에서 받을 때만 쓴다")
    if a.name:
        if a.name.lower().endswith(".txt"):
            a.name = a.name[:-4]
        if not a.name.strip(" .") or any(c in a.name for c in '<>:"/\\|?*') or not a.name.isprintable():
            ap.error('--name 은 파일 이름으로 쓸 수 있는 글자만 (< > : " / \\ | ? * 는 안 된다. 폴더는 data/rim 으로 정해져 있다)')
    if not 5 <= a.span <= 600:
        ap.error("--span 은 5 ~ 600 초")
    if a.speed <= 0:
        ap.error("--speed 는 0 보다 커야 한다")
    if a.window:
        try:
            w, h = a.window.lower().split("x")
            a.window = (int(w), int(h))
            if a.window[0] < 1024 or a.window[1] < 640:
                raise ValueError
        except ValueError:
            ap.error("--window 는 가로x세로 (예: 1280x720). 1024x640 보다 작으면 글이 들어가지 않는다")
    a.seat = seat_from_config()

    clock_stamp = lambda _t: datetime.datetime.now().strftime("%H:%M:%S")
    if a.replay:
        if not os.path.isfile(a.replay):
            print(f"기록 파일이 없습니다: {a.replay}")
            return 2
        feed, st = ReplayFeed(a.replay, a.speed), BoardState(a.span, live=False)
    elif a.sim:
        feed, st = SimFeed(), BoardState(a.span, clock_stamp, live=False)
        print("[알림] 모의 신호다. 보드에서 온 값이 아니다 (화면 연습용).")
    else:
        try:
            import serial  # noqa: F401
        except ImportError:
            print(f"pyserial 이 없습니다.  {PIP_HINT}")
            return 2
        port, found = (a.port, "") if a.port else find_port()
        if found:
            print(f"[알림] {found}")
        save = free_text_path(a.name) if a.name else None
        if save:
            print(f"[기록] 받은 글줄을 {save} 에 남긴다")
        feed, st = SerialFeed(port, save), BoardState(a.span, clock_stamp, live=True)
    try:
        if a.text:
            feed.start()
            return run_text(a, feed, st)
        return run_gui(a, feed, st)
    finally:
        feed.close()


if __name__ == "__main__":
    sys.exit(main())
