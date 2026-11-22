"""
실시간 통합 데모: 어레이 평면도 + 음원 위치 표시 + 소변/방귀 탐지 + 마스킹
==========================================================================
  입력 (시리얼 4ch 또는 WAV 파일)
    -> 링버퍼
    -> [화면]  GCC-PHAT(200~8000Hz) + SRP-PHAT -> 음원 위치 점 (~15Hz). 보여 주기만 하고 판정에는 쓰지 않는다
    -> [판정]  0.5초마다 runtime.DecisionEngine.step_audio
               (채널 1개 고르기 -> 16kHz 창 -> 특징 -> 검출기별 로짓 -> 세션 게이트)
    -> [출력]  게이트가 켜져 있는 동안 마스킹 음 (masking.MaskingEngine.drive)

판정은 전부 runtime.py 가 한다. 평가(stream_eval.py)와 글자 그대로 같은 코드이고,
설정도 같은 파일(product_gate.json)이다. 이 파일이 맡는 것은 입력/시계/화면/안전장치뿐이다.

화면:
  왼쪽   평면도. 마이크 4개와 추정 음원 위치(잔상 포함)
  오른쪽 상태(대기 중 / 소변 탐지 / 방귀 탐지 / 마스킹 중 Ns), 검출기별 확률,
         존 지표(ratio), 수신 상태, 채널 레벨, 검출기별 확률 곡선(점선 = 임계값)

안전장치 (마스킹 음이 켜진 채로 남지 않게):
  - 수신율 확인: 처음 2초 동안 초당 프레임 수를 잰다. 설정값(52,082Hz)과 2% 안이면 설정값,
    설정값의 1/3 과 2% 안이면(펌웨어 RAW_DECIMATION=3) 크게 경고하고 그 값으로 전부 처리,
    둘 다 아니면 판정을 하지 않는다(레벨만 보여 준다).
    WAV 파일은 도착 시각으로 샘플레이트를 잴 수 없으므로 헤더(또는 --rate) 값을 그대로 믿는다.
  - 입력 끊김: 지난 hop 동안 들어온 샘플이 기대의 80% 미만이면 그 hop 은 '입력 없음'으로 넘긴다.
    (링버퍼는 스트림이 멈춰도 마지막 1초를 계속 돌려준다. 그대로 넣으면 마스킹이 꺼지지 않는다.)
    다시 들어오기 시작하면 새 샘플만으로 1초가 찰 때까지 기다린다.
    판정할 입력이 NO_INPUT_CLOSE_S(3초) 넘게 없으면 열려 있던 세션을 닫는다. 최소 세션(15초)은 '마스킹 음이
    검출기를 가리는 동안'을 위한 것이지 '입력이 죽은 동안'을 위한 것이 아니다. (파일이 끝난 것은 고장이
    아니므로 닫지 않는다: 세션이 언제 끝나는지 보여 주려고 유지 시간이 다할 때까지 돈다.)
  - 판정 루프는 어떤 경로로 가든 hop 마다 게이트를 한 번 부른다. 예외가 MAX_ERR 번 이어지면
    마스킹을 강제로 끄고, 한 세션의 마스킹이 --max-mask-s 를 넘으면 그 세션이 끝날 때까지 끈다.
    판정 루프가 WATCHDOG_S 넘게 멈추면 따로 도는 감시 스레드가 끈다.
  - 콘솔 출력이 판정을 멈추지 않게 한다. Windows 콘솔은 글자를 드래그해 선택하는 동안 print 가 돌아오지
    않는다. 판정/감시/수신 스레드는 print 를 직접 부르지 않고 say() 로 큐에 넣기만 하며(출력 전용 스레드가
    찍는다), 끄는 명령은 언제나 메시지보다 먼저 내린다.

주의:
  - 위치추정은 방향(x,y)만 신뢰한다. z(거리)는 원리적으로 관측이 어렵다.
  - 분류기 입력은 빔이 아니라 채널 1개(기본: 가장 큰 채널)다. 빔은 조준이 2cm 만 틀려도
    소변 재현율이 76% -> 50% 로 떨어졌다(자유음장 시뮬레이션). --cls-input beam 은 중심 고정 조준이다.
  - 파일 입력: hop 격자(창 끝 1.0초, 1.5초, ...)에 온전히 들어가는 창만 판정한다. 1초보다 짧은 파일은 앞을
    0 으로 채운 창 하나로 판정한다 (stream_eval.py --wav-dir, replay_array.py 와 같은 규칙: runtime.hop_windows).
  - 2026-10-06 에 판정 경로를 runtime.py 로 옮기며 다시 썼다. 이 판은 실제 보드 / 화면 / 스피커로는 아직 한 번도
    돌려 보지 못했다 (가짜 시리얼, 가짜 화면, 가짜 출력 장치와 WAV 입력으로만 확인). 아래 '처음 돌릴 때'를 볼 것.
    예전 데모는  git show 8a9c195:detector/live_demo.py > live_demo_old.py  로 꺼낼 수 있다.
  - 없어진 옵션: --thr / --on-thr / --off-thr / --model. 임계값과 모델은 product_gate.json 에서 정한다
    (detectors.*.prob_threshold 또는 op, detectors.*.model). 유지 시간은 --hangover / --min-session.

실행:
    python live_demo.py --port COM8                    # 보드 연결 (평소 쓰는 방법)
    python live_demo.py --port COM8 --no-mask          # 마스킹 음 없이 화면만
    python live_demo.py --wav rec.wav                  # 녹음 파일을 실시간 속도로 재생
    python live_demo.py --wav rec.wav --headless --fast --no-mask    # 화면 없이 최대 속도로 (시험용)
    python live_demo.py --port COM8 --hangover 4 --min-session 10    # 게이트 값만 바꿔 보기

보드가 있는 PC 에서 처음 돌릴 때 (순서대로):
    1. python -m pip install pyserial pyqtgraph PyQt5 sounddevice   그리고   python selfcheck.py
         ('pip install ...' 만 치면 다른 파이썬에 깔릴 수 있다. 이 스크립트를 돌리는 그 python 으로 설치할 것)
    2. python live_demo.py --port COMx --headless --no-mask --seconds 30
         '수신율 52,082 프레임/초 ... 로 처리' 줄이 나오는가 (1/3 경고가 나오면 펌웨어 RAW_DECIMATION 확인),
         hop 줄이 0.5초마다 찍히는가, 요약의 '밀려서 건너뛴 hop' 과 '판정 오류' 가 0 인가
    3. python live_demo.py --port COMx      물을 부으면 세션이 열리고 마스킹 음이 0.3초쯤에 걸쳐 커지는가
    4. USB 를 뽑는다 -> 3초쯤 뒤에 마스킹이 꺼지는가. 다시 꽂는다 -> 수신율을 다시 재고 돌아오는가
    5. Ctrl+C 또는 창 닫기로 끝나고 요약이 찍히는가
"""

import os
# 판정 스레드와 화면 스레드가 같이 돈다. BLAS 가 코어 수만큼 스레드를 또 띄우면 서로 코어를 뺏어
# 한 스텝이 오히려 느려진다. numpy 를 임포트하기 전에 1로 고정한다 (robustness.py 와 같은 처리).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
import math
import time
import queue
import argparse
import threading
import traceback
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

import runtime as R
import masking
from array_processing import gcc_phat, PAIRS, C

# serial / pyqtgraph / sounddevice 는 쓰는 곳에서 임포트한다.
# (화면 없는 모드와 WAV 입력은 그 패키지들이 없어도 돌아가야 한다.)

MAGIC0, MAGIC1 = 0xA5, 0x5A
FRAME = 12
NCH = 4


def pip_hint(*pkgs):
    """빠진 패키지를 '지금 이 스크립트를 돌리는 파이썬'에 설치하는 명령.
    그냥 pip install 이라고 안내하면 PATH 의 다른 파이썬에 깔려서 계속 '없다'고 나온다 (실제로 그랬다)."""
    return f'"{sys.executable}" -m pip install ' + " ".join(pkgs)

# ---- 처리 파라미터 ------------------------------------------------------
# 샘플 수는 전부 '실효 샘플레이트'(수신율 확인을 거친 값)에서 계산한다. 상수로 박아 두지 않는다.
LOC_WIN_S = 4096 / 52082.0   # 위치추정 창 길이(초). 52,082Hz 에서 4096 샘플(약 79ms). 짧을수록 반응이 빠르다
LOC_TAU_MARGIN = 1.1         # GCC 를 보는 최대 지연 = 가장 먼 마이크 쌍의 지연 x 이 값
                             # (1m 부스: 대각선 4.12ms -> 4.5ms. 예전 45cm 림: 1.86ms -> 2.0ms)
LOC_BAND = (200.0, 8000.0)   # PHAT 대역(Hz). 펌웨어 tdoa.c / runtime.zone_metrics 와 같은 대역
LOC_INTERP = 2               # GCC 시간축 보간 배수
LOC_GATE_DB = -60.0          # 이보다 조용하면 위치추정을 건너뛴다 (점이 튀는 것 방지)
RING_S = 3.0                 # 링버퍼 길이(초)

# [위치추정의 대역 제한에 대해]
#   예전에 '위치추정 전에 200Hz 고역통과'를 넣었다가 효과가 없어 뺐다. PHAT 가중이 R /= |R| 로
#   스펙트럼을 백색화하므로, 시간 영역에서 미리 걸러 봐야 그 대역의 빈이 다시 크기 1 로 돌아온다.
#   지금 넣은 것은 그것과 다르다: PHAT 가중을 한 '뒤에' 대역 밖의 빈을 0 으로 만든다(gcc_phat 의 band).
#   신호가 없는 빈(8kHz 위의 잡음, 200Hz 아래의 험)이 신호 대역과 같은 무게로 상관에 섞이지 않는다.
#   상관 조회도 반올림 대신 선형 보간으로 바꿨다. (시간 영역 고역통과는 다시 넣지 말 것.)
#   합성 신호로만 확인했다(자유음장 + 욕실 이미지 소스, 32개 조건, 79ms 창): 쉬운 조건은 예전과 같고(0~1cm),
#   소변 녹음을 음원으로 쓴 조건에서 중앙 오차 3cm -> 1cm, 잔향이 강한 한 조건의 90% 오차 36cm -> 1cm.

# [탐색 격자] 마이크 배치에서 정한다 (SrpMap). 마이크가 놓인 정사각 안쪽 전체를 GRID_STEP 간격으로 훑고,
#   높이(z)는 존 중심의 z (array_config.json 의 zone.center_m[2]) 로 고정한다.
#   1m 부스: ±0.5m 를 1cm 간격 (101 x 101점). 마이크가 가벽 모서리에 있으므로 부스 안이 곧 탐색 범위다.
#   부스 밖에서 온 소리는 가장자리의 어느 점으로 나온다.
# [알려진 편향] 실제 음원의 높이가 격자의 z 와 다르면 추정 (x,y) 가 체계적으로 '중심 쪽'으로 끌려온다.
#   정중앙의 음원은 높이가 얼마든 네 마이크까지 거리가 같아 편향이 없다. 중앙에서 벗어난 음원일수록,
#   높이 차가 클수록 커진다 (예전 45cm 림 배치에서 높이 차 15cm 에 4cm, 35cm 에 9cm 였다).
#   이 추정은 화면 표시용이고 판정에는 쓰지 않는다.
GRID_SPAN = 1.0              # 탐색 격자 반폭 = 마이크 좌표의 최대 절댓값 x 이 값
GRID_STEP = 0.01             # 탐색 격자 간격 (m)
GRID_MAX_SIDE = 121          # 한 변의 격자점 수 상한. 넘으면 간격을 넓힌다
TRAIL = 25                   # 잔상 개수

# ---- 수신율 확인 / 안전장치 ---------------------------------------------
RATE_TOL = 0.02              # 설정값(또는 그 1/3)과 이 비율 안이면 맞는 것으로 본다
RATE_SETTLE_S = 0.3          # 포트를 연 직후 밀려 있던 분량은 재지 않는다
RATE_SPAN_S = 2.0            # 수신율을 재는 시간
DECIM = 3                    # 펌웨어 RAW_DECIMATION 이 켜져 있을 때의 배수
RX_BUFFER_BYTES = 4 << 20    # 드라이버 수신 버퍼 요청 크기. pyserial 의 Windows 기본값은 4096바이트 = 6.5ms 분량이라,
                             # 화면을 그리느라 수신 스레드가 그보다 오래 못 돌면 보드가 블록을 통째로 잃는다
                             # (2026-11-17 booth_cal_part1: 4채널 그래프 화면으로 받는 동안 프레임의 25% 손실). 4MB = 6.7초 분량
READ_MIN_BYTES = 65536       # 한 번에 읽는 최소 요청 크기. 드라이버 버퍼에 더 쌓여 있으면 쌓인 만큼 한 번에 읽는다
READ_TIMEOUT_S = 0.02        # 시리얼 read 대기. 0.1초로 두면 hop(0.5초)마다 들어오는 양이 0.1초 단위로
                             # 흔들릴 수 있어 끊김 판정(80% = 0.4초)의 경계에 걸린다
REOPEN_S = 2.0               # 시리얼이 끊기면 이 간격으로 다시 연다. 이 시간 동안 한 바이트도 안 와도 다시 연다
NO_FRAME_S = 3.0             # 바이트는 오는데 이 시간 동안 프레임(0xA5 0x5A ...)을 못 찾으면 오류로 본다
STALL_FRAC = 0.8             # 지난 hop 에 들어온 샘플이 기대의 이 비율 미만이면 '입력 끊김'
NO_INPUT_CLOSE_S = 3.0       # 판정할 입력이 이 시간 넘게 없으면 열려 있던 세션을 닫는다 (파일 끝은 빼고)
MAX_ERR = 3                  # 판정 예외가 이만큼 이어지면 마스킹을 강제로 끈다
WATCHDOG_S = 3.0             # 판정 루프가 이 시간 넘게 멈추면 감시 스레드가 마스킹을 끈다
HIT_SHOW_S = 1.5             # 화면에서 '탐지!' 표시를 유지하는 시간
SAY_QUEUE = 2000             # 찍히기를 기다리는 줄의 최대 개수. 넘으면 버리고 센다 (콘솔이 멈춘 동안)
WIN_S = R.WIN / R.SR         # 판정 창 길이 (1.000초)

# 한 hop 의 상태 (화면/출력에 그대로 찍는다)
ST_OK = ""
ST_MEAS = "수신율 측정 중"
ST_RATE = "수신율 오류"
ST_STALL = "입력 끊김"
ST_FILL = "입력 채우는 중"
ST_END = "입력 끝"
ST_ERR = "판정 오류"

KO = {"urine": "소변", "fart": "방귀"}
COLORS = [(110, 170, 255), (120, 220, 140), (255, 190, 90), (230, 130, 230)]


def ko(name):
    """검출기 이름의 한글 표시 (모르는 이름은 그대로)."""
    return KO.get(name, str(name)) if name is not None else "-"


def html(text, limit=90):
    """화면 라벨(HTML)에 그대로 넣어도 되게 바꾼다."""
    t = str(text)
    t = t if len(t) <= limit else t[:limit - 1] + "…"
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def prob_of(z):
    """로짓 -> 확률. 입력이 없었으면 None."""
    if z is None or not math.isfinite(z):
        return None
    return 0.5 * (1.0 + math.tanh(0.5 * float(z)))


# ====================================================================== 출력
class Console:
    """출력 전용 스레드. 판정 / 감시 / 수신 스레드는 say() 로 줄을 큐에 넣기만 한다.

    print 는 막힐 수 있다 (Windows 콘솔에서 글자를 드래그해 선택한 동안, 파이프가 찬 동안). 판정 루프가
    hop 줄을 찍다가 막히면 게이트가 멈추고, 감시 스레드가 '끕니다' 를 먼저 찍다가 막히면 끄는 명령을
    내리지 못한다 (가짜 장치로 재현: 콘솔이 멈춘 14초 동안 마스킹이 켜진 채로 남았다).
    그래서 다른 스레드는 큐에만 넣고, 큐가 차면 버리고 센다 (판정이 출력보다 먼저다).
    lossless=True 면 버리지 않고 기다린다: --fast (실제 시간이 아니고 마스킹도 없다)에서는 줄을 잃을 이유가 없다."""

    def __init__(self, maxsize=SAY_QUEUE):
        self.q = queue.Queue(maxsize)
        self.dropped = 0
        self.lossless = False
        self._thread = None
        self._lock = threading.Lock()

    def say(self, text):
        """한 줄(또는 여러 줄)을 찍어 달라고 맡긴다. 기다리지 않는다."""
        if self._thread is None or not self._thread.is_alive():
            with self._lock:
                if self._thread is None or not self._thread.is_alive():
                    self._thread = threading.Thread(target=self._run, daemon=True, name="console")
                    self._thread.start()
        if self.lossless:
            self.q.put(str(text))
            return
        try:
            self.q.put_nowait(str(text))
        except queue.Full:
            self.dropped += 1

    def _run(self):
        while True:
            text = self.q.get()
            try:
                if self.dropped:
                    n, self.dropped = self.dropped, 0
                    print(f"[출력이 밀려 {n}줄을 버렸습니다]", flush=True)
                print(text, flush=True)
            except Exception:                # 출력이 닫혔어도 판정은 계속된다
                pass
            finally:
                self.q.task_done()

    def drain(self, timeout=2.0):
        """맡긴 줄이 다 찍힐 때까지 기다린다 (최대 timeout 초). 다 찍혔으면 True."""
        end = time.monotonic() + timeout
        while self.q.unfinished_tasks and time.monotonic() < end:
            time.sleep(0.01)
        return not self.q.unfinished_tasks


OUT = Console()


def say(text):
    """스레드에서 쓰는 print. 막히지 않는다 (Console 참고)."""
    OUT.say(text)


class Ring:
    """스레드 안전 링버퍼 (채널 x 샘플)."""

    def __init__(self, nch, n):
        self.buf = np.zeros((nch, n), dtype=np.float32)
        self.n = n
        self.w = 0
        self.total = 0
        self.lock = threading.Lock()

    def push(self, x):                       # x: (샘플, 채널)
        m = len(x)
        if m == 0:
            return
        if m >= self.n:
            x = x[-self.n:]
            m = self.n
        with self.lock:
            e = self.w + m
            if e <= self.n:
                self.buf[:, self.w:e] = x.T
            else:
                k = self.n - self.w
                self.buf[:, self.w:] = x[:k].T
                self.buf[:, :e - self.n] = x[k:].T
            self.w = e % self.n
            self.total += m

    def latest_total(self, m):
        """(가장 최근 m 샘플 또는 None, 그 창의 끝까지 들어온 샘플 수). 둘을 같은 순간에 읽는다."""
        with self.lock:
            total = self.total
        while True:
            w = self.latest(m)
            with self.lock:
                if self.total == total:
                    return w, total
                total = self.total

    def latest(self, m):
        """가장 최근 m 샘플을 시간순으로 반환. 아직 m 개가 안 들어왔으면 None.
        (스트림이 멈춰도 같은 샘플을 계속 돌려준다. 새 샘플인지는 total 로 확인해야 한다.)"""
        return self.ending_at(None, m)

    def ending_at(self, end, m):
        """Return a fixed sample window, or None if it has not arrived or was overwritten."""
        with self.lock:
            end = self.total if end is None else end
            age = self.total - end
            if age < 0 or end < m or age + m > self.n:
                return None
            idx = (self.w - age - m) % self.n
            if idx + m <= self.n:
                return self.buf[:, idx:idx + m].copy()
            k = self.n - idx
            return np.hstack([self.buf[:, idx:], self.buf[:, :m - k]]).copy()


# ====================================================================== 수신율
class RateMeter:
    """도착 시각으로 수신율(프레임/초)을 잰다.
    처음 RATE_SETTLE_S 는 버리고(포트를 열 때 밀려 있던 분량) 그 뒤 RATE_SPAN_S 동안 센다.
    한 번 잰 뒤에도 같은 길이로 계속 다시 잰다 (화면 표시용: latest)."""

    def __init__(self, settle_s=RATE_SETTLE_S, span_s=RATE_SPAN_S):
        self.settle_s, self.span_s = settle_s, span_s
        self.t_first = None
        self.t0 = None
        self.count = 0
        self.first = None            # 처음 잰 값 (판정에 쓴다)
        self.latest = None           # 가장 최근에 잰 값

    def add(self, now, n_frames):
        """now 시각에 n_frames 프레임이 새로 도착했다. 새 측정값이 나오면 그 값을, 아니면 None 을 돌려준다."""
        if self.t_first is None:
            self.t_first = now
            return None
        if self.t0 is None:
            if now - self.t_first >= self.settle_s:
                self.t0, self.count = now, 0
            return None
        self.count += n_frames
        if now - self.t0 >= self.span_s:
            r = self.count / (now - self.t0)
            self.t0, self.count = now, 0
            self.latest = r
            if self.first is None:
                self.first = r
            return r
        return None


def judge_rate(measured, nominal, tol=RATE_TOL):
    """잰 수신율 -> (상태, 처리에 쓸 샘플레이트).
      "ok"    설정값과 tol 안            -> 설정값 (2초 측정보다 1kHz 톤으로 잰 설정값이 정확하다)
      "decim" 설정값의 1/3 과 tol 안     -> 설정값 / 3 (펌웨어가 정확히 3개씩 묶으므로 이 값이 참값이다)
      "bad"   둘 다 아님                 -> None (판정하지 않는다)"""
    if measured is None or not math.isfinite(measured) or measured <= 0:
        return "bad", None
    if abs(measured / nominal - 1.0) <= tol:
        return "ok", float(nominal)
    third = float(nominal) / DECIM
    if abs(measured / third - 1.0) <= tol:
        return "decim", third
    return "bad", None


def rate_message(status, measured, fs_eff, nominal):
    """수신율 판정 결과를 사람이 읽는 글로. decim / bad 는 눈에 띄게."""
    if status == "ok":
        return (f"수신율 {measured:,.0f} 프레임/초: 설정값 {nominal:,.0f}Hz 와 "
                f"{abs(measured / nominal - 1) * 100:.1f}% 차이 -> {fs_eff:,.0f}Hz 로 처리")
    bar = "!" * 78
    if status == "decim":
        return "\n".join([
            bar,
            f"[경고] 수신율 {measured:,.0f} 프레임/초 = 설정값 {nominal:,.0f}Hz 의 1/{DECIM}",
            f"       펌웨어 main.cpp 의 RAW_DECIMATION = {DECIM} 으로 보입니다.",
            f"       모든 처리를 {fs_eff:,.1f}Hz 기준으로 합니다 (판정 창 1초, 리샘플, 위치추정 지연).",
            "       설정값으로 그대로 처리하면 화장실 소리 오작동이 2.8% -> 23.6% 로 는다는 측정이 있습니다.",
            f"       {fs_eff / 2000:.1f}kHz 위 대역이 없는 입력이라 학습 조건과 다릅니다. RAW_DECIMATION = 1 을 권합니다.",
            "       보고한 수치(stream_eval.py)는 이 스트림에 그대로 해당하지 않습니다: 같은 소변 녹음을 3개씩 평균해",
            "       넣으면 소변 로짓이 평균 0.26 낮아지고(창 306개, |차| 중앙 0.42) 판정이 5개 뒤집혔습니다.",
            bar])
    return "\n".join([
        bar,
        f"[오류] 수신율 {measured:,.0f} 프레임/초: 설정값 {nominal:,.0f}Hz 와도, 그 1/{DECIM}"
        f"({nominal / DECIM:,.0f}Hz) 과도 {RATE_TOL * 100:.0f}% 넘게 다릅니다.",
        "       샘플레이트를 알 수 없어 판정하지 않습니다 (레벨만 표시).",
        "       array_config.json 의 sample_rate_hz, 펌웨어 설정, USB 링크(프레임 손실)를 확인하세요.",
        bar])


# ====================================================================== 기록 (--record)
class Recorder:
    """보드에서 받은 4채널 원본(int16, 이득 보정 전)을 WAV 로 저장한다.

    실험에서 '안 잡힌다 / 너무 잡힌다'를 임계값 탓으로 돌리기 전에, 마이크가 실제로 들은 소리를
    replay_array.py 로 다시 돌려 봐야 한다 (레벨, 험, 마스킹 음이 얼마나 섞였는지).
    쓰기는 따로 스레드에서 한다: 수신 스레드가 디스크에 막혀 프레임을 잃으면 안 된다.
    헤더의 샘플레이트는 수신율 확인이 끝난 뒤의 실효값을 쓴다 (그 전에 온 샘플은 모아 둔다)."""

    def __init__(self, path):
        self.path = path
        self.n_frames = 0                    # 지금까지 넘겨받은 프레임 수 (hop 기록의 wav_s 계산용)
        self.fs = None
        self.error = None
        self._q = queue.Queue()
        self._sf = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def write(self, pcm):
        self.n_frames += len(pcm)
        self._q.put(pcm)

    def set_rate(self, fs):
        if self.fs is None and fs:
            self.fs = float(fs)

    def _run(self):
        import soundfile as sf
        pending = []
        while True:
            item = self._q.get()
            if item is None:
                break
            try:
                if self._sf is None:
                    pending.append(item)
                    if self.fs is None:
                        continue
                    self._sf = sf.SoundFile(self.path, "w", samplerate=int(round(self.fs)),
                                            channels=NCH, subtype="PCM_16")
                    for blk in pending:
                        self._sf.write(blk)
                    pending = []
                else:
                    self._sf.write(item)
            except Exception as e:           # 디스크 오류로 데모가 죽으면 안 된다
                self.error = f"{type(e).__name__}: {e}"
                break
        if self._sf is not None:
            self._sf.close()

    def close(self):
        self._q.put(None)
        self._thread.join(timeout=5.0)


class HopLog:
    """hop 마다 한 줄씩 CSV 로 남긴다 (화면이 있는 모드에서도). wav_s 는 같은 --record 의 WAV 에서의 시각."""

    def __init__(self, path, names, recorder=None):
        import csv
        self.names = list(names)
        self.recorder = recorder
        self._fh = open(path, "w", newline="", encoding="utf-8-sig")
        self._w = csv.writer(self._fh)
        head = ["t", "wav_s", "status", "level_db", "channel"]
        for n in self.names:
            head += [f"{n}_prob", f"{n}_hit", f"{n}_trigger"]
        head += ["gate_on", "mask_on", "opened_by", "elapsed_s", "remaining_s", "zone_ratio", "zone_pass",
                 "period_s", "proc_ms", "note"]
        self._w.writerow(head)

    def __call__(self, h):
        rec = self.recorder
        wav_s = "" if rec is None or not rec.fs else f"{rec.n_frames / rec.fs:.2f}"
        row = [f"{h.t:.2f}", wav_s, h.status or "ok",
               "" if h.level_db is None else f"{h.level_db:.1f}",
               "" if h.channel is None else h.channel]
        for n in self.names:
            p = h.probs.get(n)
            row += ["" if p is None else f"{p:.4f}", int(bool(h.hits.get(n))), int(bool(h.triggers.get(n)))]
        z = h.zone if (h.zone and h.zone.get("n_frames")) else None
        row += [int(h.on), int(h.mask), h.opened_by or "", f"{h.elapsed_s:.1f}", f"{h.remaining_s:.1f}",
                "" if z is None else f"{z['median_ratio']:.3f}", "" if z is None else f"{z['pass_frac']:.2f}",
                f"{h.period_s:.3f}", f"{h.proc_ms:.0f}", h.note]
        self._w.writerow(row)

    def close(self):
        self._fh.close()


# ====================================================================== 입력원
class Source:
    """입력원 공통 모양. 받은 샘플을 self.ring 에 (샘플, 채널) 블록으로 밀어 넣는다.

      rate      : (상태, 실효 샘플레이트 또는 None, 잰 값 또는 None).
                  상태 = "measuring" / "ok" / "decim" / "bad" / "file"
      connected : 지금 샘플이 들어올 수 있는 상태인가
      ended     : 더 들어올 샘플이 없다 (파일 끝)
      error     : 마지막 오류 설명 (없으면 None)
    """
    kind = "?"

    def __init__(self, nch, ring_fs, nominal_fs):
        self.nch = int(nch)
        self.nominal_fs = float(nominal_fs)
        self.ring = Ring(self.nch, int(ring_fs * RING_S))
        self.stop = threading.Event()
        self.rx = 0
        self.lost = 0
        self.connected = False
        self.ended = False
        self.error = None
        self.rate = ("measuring", None, None)
        self.rate_latest = None              # 가장 최근에 잰 수신율 (표시용)
        self._thread = None

    def describe(self):
        return self.kind

    def start(self):
        self._thread = threading.Thread(target=self.run, daemon=True)
        self._thread.start()

    def close(self):
        self.stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)

    def run(self):
        raise NotImplementedError

    def feed_until(self, t):
        """(--fast 전용) 스트림 시각 t 까지의 샘플을 지금 밀어 넣는다."""


SYNC_WORD = 0x5AA5                   # 23205: 프레임 머리 A5 5A 를 int16 (little endian) 으로 읽은 값


def fix_sync_frames(x, prev=None, scale=1.0):
    """(샘플, 채널) 기록에서 '끝이 잘린 프레임'을 앞 프레임 값으로 바꾼다 (x 를 그 자리에서 고친다).
    2026-11-16 에 고치기 전의 Reader 는 보드가 블록 끝을 덜 보냈을 때 잘린 프레임을 그대로 받았다. 그런 프레임은
    한 채널이 0x5AA5(다음 프레임의 머리), 그다음 채널이 seq 조각이라 그 녹음에 한 샘플짜리 큰 뾰족이로 남아 있다.
    scale: 값의 배율 (int16 이면 1, -1~1 실수면 1/32768). prev: x 바로 앞의 프레임 (블록으로 나눠 읽을 때).
    반환 바꾼 프레임 수. 진짜 소리가 우연히 정확히 23205 인 샘플도 바뀌지만 앞 프레임 값이라 영향이 없다."""
    if x.ndim != 2 or x.shape[1] != NCH or len(x) == 0:
        return 0
    target = np.asarray(SYNC_WORD * scale, dtype=x.dtype)
    rows = np.flatnonzero((x == target).any(axis=1))
    for i in rows:
        x[i] = x[i - 1] if i > 0 else (prev if prev is not None else 0)
    return int(len(rows))


class Reader(Source):
    """시리얼에서 12바이트 프레임을 읽어 링버퍼에 넣는다.
    읽다가 오류가 나거나, REOPEN_S 동안 한 바이트도 안 오거나, 바이트는 오는데 프레임을 못 찾으면
    포트를 닫고 REOPEN_S 뒤에 다시 연다 (앱은 죽지 않는다. 상태는 connected / error 로 보인다).
    다시 열 때마다 수신율을 새로 잰다."""
    kind = "serial"

    def __init__(self, port, baud, gains, nominal_fs):
        super().__init__(NCH, nominal_fs, nominal_fs)
        self.port, self.baud = port, baud
        self.gains = np.asarray(gains, dtype=np.float32)
        self.n_open = 0                      # 포트를 연 횟수
        self.corrupt = 0                     # 끝이 잘려 버린 프레임 수 (보드가 블록을 덜 보낸 횟수)
        self.backlog_bytes = 0               # 읽으러 갔을 때 드라이버 버퍼에 쌓여 있던 양 (화면이 실제보다 늦는 정도)
        self._last_msg = None
        self.recorder = None                 # --record: 받은 원본을 WAV 로 남긴다
        self._tx = queue.Queue()             # 보드로 보낼 명령 (send). 수신 스레드가 읽기 사이에 쓴다
        self.anc = None

    def describe(self):
        return f"시리얼 {self.port}"

    def send(self, data):
        """보드로 보낼 바이트를 줄에 넣는다 (마스킹 명령 등). 포트는 수신 스레드만 만진다:
        다음 읽기가 끝난 뒤(최대 READ_TIMEOUT_S 뒤)에 나간다. 연결이 끊겨 있으면 다시 연결된 뒤에 나간다."""
        self._tx.put(bytes(data))

    def _say(self, msg):
        if msg != self._last_msg:            # 같은 오류를 2초마다 되풀이해 찍지 않는다
            say(msg)
            self._last_msg = msg

    def run(self):
        import serial
        # 다른 스레드(화면, 판정)가 파이썬 코드를 도는 동안 이 스레드가 차례를 받는 간격. 기본 5ms 는 드라이버 버퍼에
        # 쌓이는 속도(4KB = 6.5ms)에 비해 길다: 1ms 로 줄여 수신이 덜 밀리게 한다
        sys.setswitchinterval(min(sys.getswitchinterval(), 0.001))
        while not self.stop.is_set():
            try:
                self._session(serial)
            except Exception as e:           # 포트 없음 / 뽑힘 / 읽기 오류: 표시만 하고 다시 시도한다
                self.error = f"{type(e).__name__}: {e}"
                self._say(f"[시리얼] {self.port} 오류: {self.error}  -> {REOPEN_S:g}초마다 다시 엽니다")
            self.connected = False
            if self.stop.wait(REOPEN_S):
                break

    def _session(self, serial):
        ser = serial.Serial(self.port, self.baud, timeout=READ_TIMEOUT_S)
        try:
            try:                                 # 드라이버가 무시할 수도 있다 (그래서 손실 수를 늘 화면에 보인다)
                ser.set_buffer_size(rx_size=RX_BUFFER_BYTES)
            except Exception:
                pass
            time.sleep(0.3)
            ser.reset_input_buffer()
            if self.anc is not None:
                ser.write_timeout = 0.15
                self.anc.open(ser, self.ring.total)
            self.n_open += 1
            self.connected = True
            self.rate = ("measuring", None, None)
            if self.n_open > 1:
                self._say(f"[시리얼] {self.port} 다시 열림 ({self.n_open}번째). 수신율을 다시 잽니다")
            meter = RateMeter()
            buf = bytearray()
            prev = None
            synced = False
            t_data = t_frame = time.monotonic()
            while not self.stop.is_set():
                # 밀린 분량이 있으면 한 번에 다 읽는다. 64KB 씩만 읽으면, 화면이 파이썬을 오래 붙잡는 PC 에서는 읽는 속도가
                # 들어오는 속도(625KB/초)를 못 따라가 드라이버 버퍼에 쌓이고 화면이 그만큼 늦게 따라온다
                try:
                    waiting = int(ser.in_waiting)
                except Exception:
                    waiting = 0
                self.backlog_bytes = waiting
                if self.anc is not None:
                    self.anc.check_input(ser, waiting, self.ring.total)
                c = ser.read(max(READ_MIN_BYTES, min(waiting, RX_BUFFER_BYTES)))
                now = time.monotonic()       # 이 read 가 돌려준 바이트의 도착 시각
                while True:                  # 보드로 보낼 명령이 있으면 지금 쓴다 (한두 바이트)
                    try:
                        out = self._tx.get_nowait()
                    except queue.Empty:
                        break
                    ser.write(out)
                if c:
                    buf.extend(c)
                    t_data = now
                elif now - t_data > REOPEN_S:
                    raise IOError(f"{REOPEN_S:g}초 동안 데이터가 오지 않았습니다")
                if now - t_frame > NO_FRAME_S:
                    raise IOError(f"데이터는 오는데 {NO_FRAME_S:g}초 동안 프레임을 찾지 못했습니다 "
                                  "(펌웨어의 STREAM_BINARY 가 켜져 있는지, 포트가 맞는지 확인)")
                if not synced:
                    i = self._sync(buf)
                    if i < 0:
                        if len(buf) > (1 << 20):
                            del buf[:len(buf) - FRAME * 4]
                        continue
                    del buf[:i]
                    synced = True
                # 프레임은 '다음 프레임의 머리(A5 5A)까지 보일 때'만 받는다. 보드가 256 프레임 블록의 끝을 덜 보내면
                # (USB 쓰기가 다 나가지 못한 경우) 잘린 프레임의 뒷부분에 다음 블록의 머리와 seq 가 들어와, 그 프레임은
                # 자기 머리가 멀쩡해서 통과하고 한 채널이 0x5AA5(23205), 다음 채널이 seq 조각이 된다
                # (2026-11-16 녹음: J3/J1 에 분당 40번 넘게). 그래서 뒤 프레임의 머리로 앞 프레임이 온전한지 확인한다
                n = ((len(buf) - 2) // FRAME) * FRAME
                if n <= 0:
                    continue
                b = np.frombuffer(bytes(buf[:n + 2]), dtype=np.uint8)
                head = (b[0:n + 1:FRAME] == MAGIC0) & (b[1:n + 2:FRAME] == MAGIC1)    # 프레임 수 + 1 개
                ok = head[:-1] & head[1:]
                a = b[:n].reshape(-1, FRAME)
                if not ok.all():
                    bad = int(np.argmax(~ok))
                    a = a[:bad]                              # 잘린 프레임(bad)은 버린다
                    synced = False
                    used = bad * FRAME + 2                   # 그 머리까지만 버리고, 그 안에 든 다음 머리부터 다시 찾는다
                    if head[bad]:
                        self.corrupt += 1
                else:
                    used = n
                gone = 0
                if len(a):
                    t_frame = now
                    seq = a[:, 2].astype(np.uint16) | (a[:, 3].astype(np.uint16) << 8)
                    pcm = a[:, 4:].copy().view(np.int16).reshape(-1, NCH)
                    s = seq.astype(np.int32)
                    if prev is not None or self.anc is not None:
                        sequence = np.r_[prev, s] if prev is not None else s
                        d = (np.diff(sequence) - 1) & 0xFFFF
                        gone = int(d[d != 0].sum())
                        self.lost += gone
                    prev = int(seq[-1])
                    if self.recorder is not None:
                        self.recorder.write(pcm)
                    x = pcm.astype(np.float32) / 32768.0 * self.gains
                    self.ring.push(x)
                    self.rx += len(x)
                    # 보드가 내보낸 프레임 수 = 받은 것 + 중간에 잃은 것
                    r = meter.add(now, len(x) + gone)
                    if r is not None:
                        self.rate_latest = r
                        was = self.rate[0]
                        if was in ("measuring", "bad"):
                            # 처음 잰 값으로 정한다. '알 수 없음'이었으면 2초마다 다시 재서 맞는 값이 나오면 받아들인다
                            # (처음 2초에 PC 가 바빠 잘못 잰 경우). 한 번 맞게 정해진 뒤에는 바꾸지 않는다.
                            status, fs_eff = judge_rate(r, self.nominal_fs)
                            if was == "measuring" or status != "bad":
                                self.rate = (status, fs_eff, r)
                                say(rate_message(status, r, fs_eff, self.nominal_fs))
                            if self.recorder is not None:
                                self.recorder.set_rate(fs_eff or r)
                            self.error = None
                            self._last_msg = None
                if self.anc is not None:
                    self.anc.frames(ser, self.ring.total, now, bool(len(a)), not synced or bool(gone))
                del buf[:used]
        finally:
            self.connected = False
            if self.anc is not None:
                self.anc.close(ser)
            try:
                ser.close()
            except Exception:
                pass

    @staticmethod
    def _sync(b):
        for i in range(0, max(0, len(b) - FRAME * 3)):
            if (b[i] == MAGIC0 and b[i + 1] == MAGIC1
                    and b[i + FRAME] == MAGIC0 and b[i + FRAME + 1] == MAGIC1
                    and b[i + 2 * FRAME] == MAGIC0 and b[i + 2 * FRAME + 1] == MAGIC1):
                return i
        return -1


class WavSource(Source):
    """WAV 파일(모노 또는 4채널)을 스트림처럼 링버퍼에 넣는다.

    realtime=True  : 스레드가 벽시계에 맞춰 실제 속도로 넣는다.
    realtime=False : (--fast) 스레드를 쓰지 않는다. 판정 루프가 feed_until(t) 로 그 시각까지를 직접 넣는다.
    stall=(T, D)   : 시험용. 스트림 시각 T 초부터 D 초 동안 샘플을 넣지 않는다(시리얼이 멈춘 상황 흉내).
                     파일 내용은 건너뛰지 않고 D 초 뒤에 이어서 나온다.
    샘플레이트는 헤더(또는 rate) 값을 그대로 믿는다. 파일은 도착 시각으로 잴 수 없다."""
    kind = "wav"
    BLOCK = 8192

    def __init__(self, path, gains=None, rate=None, realtime=True, stall=None):
        import soundfile as sf
        self.path = path
        self.f = sf.SoundFile(path)
        nch = self.f.channels
        if nch not in (1, NCH):
            self.f.close()
            raise ValueError(f"{path}: 채널이 {nch}개입니다. 모노(1채널) 또는 어레이 녹음({NCH}채널)만 됩니다")
        self.header_fs = float(self.f.samplerate)
        fs = float(rate) if rate else self.header_fs
        if not fs > 0:
            self.f.close()
            raise ValueError(f"샘플레이트가 이상합니다: {fs}")
        super().__init__(nch, fs, fs)
        self.fs = fs
        self.frames = int(self.f.frames)
        self.realtime = bool(realtime)
        self.stall = stall
        self.pos = 0
        self.tail_cut = False                # 파일이 hop 중간에서 끝났다 (요청받은 시각까지 못 채웠다)
        self._int16 = nch == NCH and self.f.subtype == "PCM_16"   # 보드에서 받은 4채널 원본 형식
        self.fixed = 0                       # fix_sync_frames 로 바꾼 프레임 수
        self._last_row = None
        # 이득 보정은 어레이(4채널) 녹음에만 건다. 모노 파일은 어레이 마이크가 아니다
        g = np.ones(nch, dtype=np.float32)
        if gains is not None and nch == NCH:
            g = np.asarray(gains, dtype=np.float32)
        self.gains = g
        self.rate = ("file", fs, None)
        self.connected = True
        self._lock = threading.Lock()

    def describe(self):
        return (f"WAV {os.path.basename(self.path)} ({self.nch}채널, {self.fs:,.0f}Hz, "
                f"{self.frames / self.fs:.1f}초{'' if self.realtime else ', 최대 속도'})")

    def _file_pos(self, t):
        if self.stall is not None:
            t0, dur = self.stall
            if t >= t0:
                t = max(t0, t - dur)
        return int(round(t * self.fs))

    def feed_until(self, t):
        with self._lock:
            if self.ended:
                return
            want = self._file_pos(t)
            n = min(want, self.frames) - self.pos
            try:
                while n > 0:
                    blk = self.f.read(min(n, self.BLOCK), dtype="float32", always_2d=True)
                    if len(blk) == 0:                     # 헤더보다 짧은 파일 (녹음이 중간에 끊긴 경우)
                        self.frames = self.pos
                        break
                    if self._int16:                       # 예전 Reader 로 받은 4채널 녹음의 잘린 프레임
                        self.fixed += fix_sync_frames(blk, self._last_row, 1.0 / 32768.0)
                        self._last_row = blk[-1].copy()
                    self.ring.push(blk * self.gains)
                    self.pos += len(blk)
                    self.rx += len(blk)
                    n -= len(blk)
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
                say(f"[WAV] 읽기 오류: {self.error}  -> 여기서 입력을 끝냅니다")
                self.frames = self.pos
            if self.pos >= self.frames:
                self.tail_cut = want > self.frames
                self.ended = True
                self.connected = False

    def start(self):
        if self.realtime:
            super().start()

    def run(self):
        t0 = time.monotonic()
        while not self.stop.is_set() and not self.ended:
            self.feed_until(time.monotonic() - t0)
            self.stop.wait(0.02)

    def close(self):
        super().close()
        try:
            self.f.close()
        except Exception:
            pass


def file_rate_notes(fs, header_fs, nominal, nch):
    """파일 입력의 샘플레이트에 대해 찍어 둘 안내 줄 목록."""
    src = "헤더" if abs(fs - header_fs) < 1e-9 else f"--rate, 헤더는 {header_fs:,.0f}Hz"
    out = [f"파일 샘플레이트 {fs:,.1f}Hz ({src}). 파일은 도착 시각으로 샘플레이트를 잴 수 없어 "
           "이 값을 그대로 믿습니다 (수신율 확인은 시리얼 입력에만 합니다)."]
    if nch != NCH:
        return out
    if abs(fs / nominal - 1.0) <= 0.001:
        return out
    if abs(fs / (nominal / DECIM) - 1.0) <= 0.001:
        out.append(f"  참고: 어레이 설정값 {nominal:,.0f}Hz 의 1/{DECIM} 입니다 (RAW_DECIMATION={DECIM} 녹음).")
    else:
        out.append(f"  [주의] 어레이 설정값 {nominal:,.0f}Hz (또는 그 1/{DECIM} = {nominal / DECIM:,.0f}Hz) 와 다릅니다. "
                   "firmware/tools/capture.py 는 --rate 로 준 값(기본 48000)을 헤더에 그대로 적습니다. "
                   f"이 보드로 받은 녹음이면 --rate {nominal:.0f} (데시메이션 {DECIM} 이면 --rate {nominal / DECIM:.1f}) 를 붙이세요.")
    return out


# ====================================================================== 시계
class WallClock:
    """실시간. 스트림이 멈춰도 계속 흐른다 (게이트가 제때 꺼지려면 그래야 한다)."""

    def __init__(self):
        self.t0 = time.monotonic()

    def now(self):
        return time.monotonic() - self.t0

    def wait_until(self, t, stop):
        dt = t - self.now()
        if dt > 0:
            stop.wait(dt)


class FileClock:
    """--fast: 벽시계 대신 파일 위치가 시계다. 기다리는 대신 그 시각까지의 샘플을 밀어 넣는다.
    hop 이 정확히 0.5초 간격이라 stream_eval 과 같은 창(0~1초, 0.5~1.5초, ...)을 본다."""

    def __init__(self, source):
        self.source = source
        self.t = 0.0

    def now(self):
        return self.t

    def wait_until(self, t, stop):
        self.source.feed_until(t)
        self.t = float(t)


# ====================================================================== 화면용 위치추정
class SrpMap:
    """화면에 점을 찍기 위한 2차원 SRP-PHAT. 높이(z)를 고정하고 (x,y) 만 훑는다.
    판정에는 쓰지 않는다. 샘플 수(창 길이, 최대 지연)는 넘겨받은 샘플레이트에서, 탐색 격자와 최대 지연은
    마이크 배치에서 계산한다. z: 격자의 높이 (m, 마이크 높이 기준). 보통 존 중심의 z 를 넘긴다."""

    def __init__(self, mics, fs, z=0.0):
        self.mics = np.asarray(mics, dtype=float)
        self.fs = float(fs)
        self.z = float(z)
        self.n = max(256, int(round(LOC_WIN_S * self.fs)))          # 창 길이 (샘플)
        dmax = max(float(np.linalg.norm(self.mics[i] - self.mics[j])) for i, j in PAIRS)
        self.max_tau = dmax / C * LOC_TAU_MARGIN                     # 최대 지연 (초)
        self.ms = int(self.max_tau * self.fs) + 2                    # 최대 지연 (샘플)
        self.half = float(np.max(np.abs(self.mics[:, :2]))) * GRID_SPAN
        self.step = max(GRID_STEP, 2.0 * self.half / (GRID_MAX_SIDE - 1))
        k = int(round(self.half / self.step))
        gx = np.arange(-k, k + 1) * self.step
        pts = np.stack(np.meshgrid(gx, gx, indexing="ij"), -1).reshape(-1, 2)
        self.grid = np.hstack([pts, np.full((len(pts), 1), self.z)])
        d = np.linalg.norm(self.grid[:, None, :] - self.mics[None, :, :], axis=2) / C
        # gcc_phat 이 돌려주는 상관의 지연축은 -ms..+ms 를 1/(fs*LOC_INTERP) 간격으로 나눈 것이다.
        # 격자점마다 기대 지연의 '분수' 인덱스를 구해 두고, 조회할 때 양옆 두 값을 선형 보간한다.
        top = 2 * self.ms * LOC_INTERP
        self.i0, self.fr = [], []
        for i, j in PAIRS:
            k = np.clip((d[:, i] - d[:, j]) * self.fs * LOC_INTERP + self.ms * LOC_INTERP, 0.0, top - 1e-6)
            i0 = np.floor(k).astype(int)
            self.i0.append(i0)
            self.fr.append(k - i0)

    def locate(self, sig):
        """sig (4, 샘플) -> (추정 위치 (x, y, z), 쌍 평균 점수)."""
        score = np.zeros(len(self.grid))
        for k, (i, j) in enumerate(PAIRS):
            cc, _ = gcc_phat(sig[i], sig[j], self.fs, self.ms, interp=LOC_INTERP, band=LOC_BAND)
            i0, fr = self.i0[k], self.fr[k]
            score += cc[i0] * (1.0 - fr) + cc[i0 + 1] * fr
        b = int(np.argmax(score))
        return self.grid[b], float(score[b] / len(PAIRS))


# ====================================================================== 판정 루프
@dataclass
class Hop:
    """한 hop 의 결과. 화면과 출력이 이것만 본다."""
    t: float
    status: str                          # ST_OK(빈 문자열)이면 정상적으로 판정한 hop
    on: bool                             # 게이트(세션)가 켜져 있는가
    mask: bool                           # 마스킹을 켜라고 했는가 (시간 제한/오류로 꺼지면 on 과 다르다)
    opened_now: bool
    opened_by: Optional[str]
    elapsed_s: float
    remaining_s: float
    probs: dict                          # {이름: 확률 또는 None}
    hits: dict
    triggers: dict
    level_db: Optional[float]            # 분류기에 넣은 채널의 레벨 (dBFS)
    channel: Optional[int]               # 고른 채널 (mean/beam 은 -1)
    valid: Optional[bool]                # 무음이 아니었는가
    zone: Optional[dict]                 # {median_ratio, pass_frac, n_frames}
    zone_blocked: bool
    fs: Optional[float]
    period_s: float                      # 앞 hop 과의 간격
    proc_ms: float                       # 이 hop 의 처리 시간
    note: str = ""


class Pipeline:
    """링버퍼 -> runtime.DecisionEngine -> 마스킹. 화면이 있든 없든 같은 루프를 쓴다.

    run() 을 스레드 하나에서 돌린다. 화면 쪽은 view(마지막 Hop)와 history() 만 읽는다."""

    def __init__(self, engine, source, mics, masker=None, clock=None, max_mask_s=180.0, zone=None):
        self.engine = engine
        self.cfg = engine.cfg
        self.source = source
        self.ring = source.ring
        self.nch = source.nch
        self.mics = np.asarray(mics, dtype=float)
        self.zone = zone                     # 존 (runtime.make_zone). None 이면 예전 림 배치의 값
        self.masker = masker
        self.clock = clock or WallClock()
        self.hop_s = float(self.cfg.hop_s)
        self.max_mask_s = float(max_mask_s)
        self.names = [d.name for d in engine.detectors]
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.fs = None                       # 지금 처리에 쓰는 실효 샘플레이트 (정해지기 전에는 None)
        self.view = None                     # 마지막 Hop
        self.dead = False                    # 루프가 예외로 끝났는가
        self.mask_on = False                 # 마지막으로 내린 마스킹 명령
        self.hop_log = None                  # --record: hop 마다 부르는 기록 함수
        # 안쪽 상태
        self._t_prev = None
        self._total_prev = 0
        self._fresh = 0                      # 끊김 없이 이어서 들어온 샘플 수
        self._err_run = 0
        self._err_last = None
        self._mask_t0 = None                 # 마스킹 명령이 켜진 시각
        self._mask_block = False             # 시간 제한에 걸려 이번 세션 동안 끄는 중
        self._mask_err = False
        self._zone_err = False
        self._judged = False                 # 판정한 창이 하나라도 있었는가 (1초 미만 파일 처리용)
        self._t_input = None                 # 마지막으로 판정할 입력이 있던 시각 (파일 끝도 '있던 것'으로 친다)
        self._wall_last = time.monotonic()
        self._hist = {n: deque(maxlen=120) for n in self.names}
        self._hist_t = deque(maxlen=120)
        # 집계 (요약용)
        self.n_hop = 0
        self.n_status = {}
        self.n_silent = 0
        self.n_hit = {n: 0 for n in self.names}
        self.n_trig = {n: 0 for n in self.names}
        self.n_zone_blocked = 0
        self.n_overrun = 0
        self.n_err = 0
        self.n_err_off = 0
        self.n_limit_off = 0
        self.n_input_off = 0
        self.n_watchdog = 0
        self.on_time = 0.0
        self.mask_time = 0.0
        self.sessions = []                   # [{t_on, t_off, by, level_db}]
        self.periods = []
        self.procs = []
        self.zone_med = []
        self.zone_pass = []

    # ------------------------------------------------------------ 입력 창
    def _set_rate(self, fs):
        if fs is not None and self.fs is not None and abs(fs - self.fs) > 1e-6:
            say(f"실효 샘플레이트가 바뀌었습니다: {self.fs:,.1f} -> {fs:,.1f}Hz")
        self.fs = fs
        self._fresh = 0                      # 샘플레이트가 정해진 뒤의 샘플만으로 창을 채운다

    def _window(self, t, period):
        """이번 hop 에 판정할 1.000초 창 (채널, round(fs)) 또는 None, 그리고 상태.
        (1초보다 짧은 파일은 있는 샘플만 돌려준다. 앞을 0 으로 채우는 것은 runtime 이 한다.)"""
        src = self.source
        total = self.ring.total
        new = total - self._total_prev
        self._total_prev = total
        status, fs, _ = src.rate
        if fs != self.fs:
            self._set_rate(fs)
        if status == "measuring":
            return None, ST_MEAS
        if fs is None:
            return None, ST_RATE
        n = int(round(fs))
        if src.ended:
            # 1초보다 짧은 파일: 앞을 0 으로 채운 창 하나로 판정한다 (runtime.hop_windows 와 같은 규칙. 시각은 1.0초)
            if not self._judged and 0 < total < n:
                if t < WIN_S - 1e-9:
                    return None, ST_FILL
                self._judged = True
                return self.ring.latest(total), ST_OK
            # 파일이 hop 중간에서 끝났다: 그 자투리는 판정하지 않는다 (hop 격자에 온전히 들어가는 창만 본다)
            if getattr(src, "tail_cut", False):
                self._fresh = 0
                return None, ST_END
        # 지난 hop 동안 들어온 샘플이 기대의 80% 미만이면 끊긴 것이다.
        # (기대량은 실제로 흐른 시간으로 센다. 루프가 늦게 돌았으면 그만큼 더 들어와 있어야 한다.)
        if new < STALL_FRAC * period * fs:
            self._fresh = 0
            return None, (ST_END if src.ended else ST_STALL)
        self._fresh += new
        if self._fresh < n:                  # 끊긴 구간을 걸친 창은 넣지 않는다 (옛 소리 + 새 소리)
            return None, ST_FILL
        sig = self.ring.latest(n)
        if sig is None:
            return None, ST_FILL
        self._judged = True
        return sig, ST_OK

    # ------------------------------------------------------------ 마스킹
    def _drive(self, on, level_db=None):
        self.mask_on = bool(on)
        m = self.masker
        if m is None:
            return
        try:
            m.drive(bool(on), level_db)
        except Exception as e:
            if not on:                       # 끄라는 명령이 실패했으면 출력 장치를 닫아 버린다
                try:
                    m.stop()
                except Exception:
                    pass
            if not self._mask_err:
                self._mask_err = True
                say(f"마스킹 출력 오류: {type(e).__name__}: {e}")

    def _error(self, e, msgs):
        """판정 예외를 세고, 찍을 글을 msgs 에 담는다 (찍는 것은 마스킹 명령을 내린 뒤다)."""
        self.n_err += 1
        msg = f"{type(e).__name__}: {e}"
        if msg != self._err_last or self.n_err % 20 == 0:        # 같은 오류로 화면을 덮지 않는다
            msgs.append(f"[판정 오류] {msg}")
            self._err_last = msg

    def _watch(self):
        """판정 루프가 멈췄는데 마스킹이 켜져 있으면 끈다 (예외가 아니라 '멈춤'에 대한 대비).
        끄는 명령이 먼저고 메시지는 그 뒤다. 이 스레드는 어떤 예외에도 죽지 않는다."""
        while not self.stop.wait(0.5):
            try:
                if self.mask_on and time.monotonic() - self._wall_last > WATCHDOG_S:
                    self._drive(False)
                    self.n_watchdog += 1
                    say(f"[감시] 판정 루프가 {WATCHDOG_S:g}초 넘게 멈춰 마스킹을 껐습니다")
            except Exception:
                pass

    # ------------------------------------------------------------ 한 hop
    def step(self, t):
        """한 hop. 어떤 경로로 가든 게이트를 한 번 부르고, 마스킹 출력을 그 결과에 맞춘다."""
        c0 = time.perf_counter()
        period = self.hop_s if self._t_prev is None else max(t - self._t_prev, 0.0)
        self._t_prev = t
        d, sig, status, failed = None, None, ST_OK, False
        msgs = []                            # 이 hop 에 찍을 글. 마스킹 명령을 내린 뒤에 내보낸다
        try:
            sig, status = self._window(t, period)
            if sig is not None:
                x = sig if self.nch > 1 else sig[0]
                d = self.engine.step_audio(x, self.fs, t, mics=self.mics)
        except Exception as e:
            failed, status = True, ST_ERR
            self._error(e, msgs)
        if d is None:
            # 입력이 없거나 판정이 실패한 hop: 그래도 게이트의 시간은 흘러야 한다 (그래야 제때 꺼진다).
            # step_audio 가 예외로 끝났다면 게이트는 아직 이 hop 을 보지 않았다 (게이트 호출이 맨 끝이다).
            try:
                d = self.engine.step_audio(None, self.fs or self.source.nominal_fs, t)
            except Exception as e:
                failed, status = True, ST_ERR
                self._error(e, msgs)
        self._err_run = self._err_run + 1 if failed else 0

        # 존 지표 (표시용). 판정에 쓴 것과 같은 1초 창으로 hop 마다 한 번만 계산한다.
        # 설정에서 켜져 있으면 엔진이 이미 계산해 게이트에 넘겼으므로 그 값을 쓴다.
        # 무음 창의 ratio 는 마이크 잡음의 방향일 뿐이라 보여 주지 않는다.
        zone = None
        if sig is not None and self.nch == NCH and d is not None and d.valid:
            zone = d.zone
            if zone is None:
                try:
                    zone = R.zone_summary(R.zone_metrics(sig, self.fs, self.mics, self.zone),
                                          self.cfg.zone.ratio_thr)
                except Exception as e:
                    if not self._zone_err:
                        msgs.append(f"[존 지표 오류] {type(e).__name__}: {e}")
                        self._zone_err = True

        # 마스킹 명령
        on = bool(d is not None and d.on)
        note = ""
        want = on
        if not on:
            self._mask_block = False         # 세션이 끝났다: 다음 세션은 다시 마스킹할 수 있다
        if self._err_run >= MAX_ERR:
            if self._err_run == MAX_ERR:
                self.n_err_off += 1
                msgs.append(f"[안전] 판정 오류가 {MAX_ERR}번 이어져 마스킹을 강제로 껐습니다")
                try:
                    self.engine.reset()
                except Exception:
                    pass
            want, on, note = False, False, "오류로 끔"
        # 판정할 입력이 오래 없으면 세션을 닫는다. 최소 세션은 '마스킹 음이 검출기를 가리는 동안'을 위한 것이고,
        # 입력이 죽은 동안까지 소리를 내라는 뜻이 아니다. 파일이 끝난 것(ST_END)은 고장이 아니라서 닫지 않는다.
        if status in (ST_OK, ST_END):
            self._t_input = t
        elif on and self._t_input is not None and t - self._t_input > NO_INPUT_CLOSE_S + 1e-9:
            self.n_input_off += 1
            msgs.append(f"[안전] 판정할 입력이 {NO_INPUT_CLOSE_S:g}초 넘게 없어 세션을 닫았습니다 ({status})")
            try:
                self.engine.reset()
            except Exception:
                pass
            want, on, note = False, False, "입력 없음으로 닫음"
        if want and self._mask_block:
            want, note = False, "시간 제한"
        if want:
            if self._mask_t0 is None:
                self._mask_t0 = t
            elif t - self._mask_t0 >= self.max_mask_s:
                self.n_limit_off += 1
                self._mask_block = True
                want, note = False, "시간 제한"
                msgs.append(f"[안전] 마스킹이 {self.max_mask_s:g}초 이어졌습니다. 이 세션이 끝날 때까지 끕니다 "
                            "(계속 나는 소리에 반응하고 있을 수 있습니다)")
        if not want:
            self._mask_t0 = None
        # 끄고 켜는 명령이 먼저다. 메시지는 그 뒤에, 막히지 않는 say 로 내보낸다
        self._drive(want, d.session_level_db if (d is not None and want) else None)
        for m in msgs:
            say(m)

        logits = (d.logits or {}) if d is not None else {}
        h = Hop(t=float(t), status=status, on=on, mask=want,
                opened_now=bool(d is not None and d.opened_now and on),
                opened_by=d.opened_by if (d is not None and on) else None,
                elapsed_s=d.session_elapsed_s if (d is not None and on) else 0.0,
                remaining_s=d.remaining_s if (d is not None and on) else 0.0,
                probs={n: prob_of(logits.get(n)) for n in self.names},
                hits=dict(d.hits) if d is not None else {n: False for n in self.names},
                triggers=dict(d.triggers) if d is not None else {n: False for n in self.names},
                level_db=d.level_db if d is not None else None,
                channel=d.channel if d is not None else None,
                valid=d.valid if (d is not None and sig is not None) else None,
                zone=zone, zone_blocked=bool(d is not None and d.zone_blocked),
                fs=self.fs, period_s=period, proc_ms=(time.perf_counter() - c0) * 1000.0, note=note)
        self._account(h, d)
        self._wall_last = time.monotonic()
        return h

    def _account(self, h, d):
        self.n_hop += 1
        self.n_status[h.status] = self.n_status.get(h.status, 0) + 1
        if h.status == ST_OK and h.valid is False:
            self.n_silent += 1
        for n in self.names:
            self.n_hit[n] += bool(h.hits.get(n))
            self.n_trig[n] += bool(h.triggers.get(n))
        self.n_zone_blocked += h.zone_blocked
        prev_on = self.view.on if self.view is not None else False
        if h.on:
            self.on_time += h.period_s
            if not prev_on or h.opened_now:
                if prev_on and self.sessions and self.sessions[-1]["t_off"] is None:
                    self.sessions[-1]["t_off"] = h.t          # 끝난 그 hop 에 다시 열린 세션
                self.sessions.append({"t_on": h.t, "t_off": None, "by": h.opened_by,
                                      "level_db": d.session_level_db if d is not None else None})
        elif prev_on and self.sessions and self.sessions[-1]["t_off"] is None:
            self.sessions[-1]["t_off"] = h.t
        if h.mask:
            self.mask_time += h.period_s
        self.periods.append(h.period_s)
        if h.status == ST_OK:
            self.procs.append(h.proc_ms)
        if h.zone is not None and h.zone.get("n_frames", 0) > 0:
            self.zone_med.append(h.zone["median_ratio"])
            self.zone_pass.append(h.zone["pass_frac"])
        with self.lock:
            self._hist_t.append(h.t)
            for n in self.names:
                p = h.probs.get(n)
                self._hist[n].append(0.0 if p is None else p)
            self.view = h

    def history(self):
        """(시각 목록, {이름: 확률 목록}). 최근 120 hop. 입력이 없던 hop 은 0."""
        with self.lock:
            return list(self._hist_t), {n: list(v) for n, v in self._hist.items()}

    # ------------------------------------------------------------ 루프
    def run(self, on_hop=None, max_s=None):
        """hop 마다 step 을 부른다. 주기는 고정(next_t += hop)이고 처리 시간이 주기에 더해지지 않는다.
        한 hop 넘게 밀리면 밀린 만큼 건너뛰고 센다. 입력이 끝나면(파일) 세션이 닫힐 때까지만 더 돈다."""
        hop, clock = self.hop_s, self.clock
        tail_max = max(self.cfg.hangover_s, self.cfg.min_session_s) + 2 * hop
        t_ended = None
        if self.masker is not None:
            threading.Thread(target=self._watch, daemon=True).start()
        next_t = clock.now() + hop
        try:
            while not self.stop.is_set():
                clock.wait_until(next_t, self.stop)
                if self.stop.is_set():
                    break
                now = clock.now()
                h = self.step(now)
                if self.hop_log is not None:
                    try:
                        self.hop_log(h)
                    except Exception as e:   # 기록이 실패해도 판정은 계속한다
                        say(f"[기록] hop 기록을 쓰지 못해 끕니다: {type(e).__name__}: {e}")
                        self.hop_log = None
                if on_hop is not None:
                    on_hop(h)
                if max_s is not None and now >= max_s - 1e-9:
                    break
                if self.source.ended:
                    if t_ended is None:
                        t_ended = now
                    # (ST_FILL: 1초 미만 파일을 판정할 hop 이 아직 오지 않았다)
                    if (not h.on and h.status != ST_FILL) or now - t_ended > tail_max:
                        break
                next_t += hop
                late = clock.now() - next_t
                if late > hop:               # 한 hop 넘게 밀렸다: 따라잡으려 하지 말고 건너뛴다
                    k = int(late // hop)
                    self.n_overrun += k
                    next_t += k * hop
        except Exception:
            self.dead = True
            self._drive(False)               # 끄는 것이 먼저다
            say("[판정 루프가 예외로 끝났습니다]\n" + traceback.format_exc())
        finally:
            self._drive(False)               # 루프가 어떻게 끝나든 마스킹은 끈다
            self.stop.set()

    # ------------------------------------------------------------ 요약
    def summary(self):
        src = self.source
        L = ["=" * 78, "요약", "=" * 78, f"입력            : {src.describe()}"]
        status, fs, meas = src.rate
        what = {"file": "파일 헤더/--rate", "ok": "설정값", "decim": f"설정값의 1/{DECIM}, 펌웨어 RAW_DECIMATION",
                "bad": "판정 불가", "measuring": "측정이 끝나지 않음"}[status]
        L.append(f"실효 샘플레이트 : {'-' if fs is None else format(fs, ',.1f') + 'Hz'} ({what}"
                 + (f", 잰 값 {meas:,.0f} 프레임/초" if meas else "") + ")"
                 + f"   받은 샘플 {src.rx:,}   손실 프레임 {src.lost:,}")
        n = max(self.n_hop, 1)
        dur = float(sum(self.periods))
        parts = [f"{k} {v}" for k, v in self.n_status.items() if k != ST_OK]
        L.append(f"판정            : {self.n_hop} hop ({dur:.1f}초), 정상 {self.n_status.get(ST_OK, 0)}"
                 f" (그중 무음 {self.n_silent})" + (", " + ", ".join(parts) if parts else ""))
        for name in self.names:
            L.append(f"  [{ko(name)}] 검출 {self.n_hit[name]} hop ({self.n_hit[name] / n * 100:.1f}%), "
                     f"트리거 {self.n_trig[name]} hop")
        by = {}
        for s in self.sessions:
            by[s["by"]] = by.get(s["by"], 0) + 1
        L.append(f"게이트          : 켜짐 {len(self.sessions)}회, 켜져 있던 시간 {self.on_time:.1f}초 "
                 f"({self.on_time / max(dur, 1e-9) * 100:.1f}%)"
                 + (", 연 검출기 " + " ".join(f"{ko(k)} {v}" for k, v in by.items()) if by else "")
                 + (f", 존 게이트가 막은 hop {self.n_zone_blocked}" if self.cfg.zone.enabled else ""))
        for i, s in enumerate(self.sessions):
            end = "끝까지" if s["t_off"] is None else f"{s['t_off']:.1f}초"
            length = "" if s["t_off"] is None else f" ({s['t_off'] - s['t_on']:.1f}초)"
            lv = "" if s["level_db"] is None else f", 연 창의 입력 레벨 {s['level_db']:.1f}dBFS"
            L.append(f"  세션 {i + 1}: {s['t_on']:.1f}초 ~ {end}{length}, 연 검출기 {ko(s['by'])}{lv}")
        L.append(f"마스킹 명령     : 켜짐 {self.mask_time:.1f}초, 시간 제한으로 끔 {self.n_limit_off}회, "
                 f"오류로 끔 {self.n_err_off}회, 입력 없음으로 닫음 {self.n_input_off}회, 감시가 끔 {self.n_watchdog}회"
                 + ("" if self.masker is not None else "  (출력 장치 없음: 명령만 집계)"))
        if self.zone_med:
            q = np.quantile(self.zone_med, [0.05, 0.5, 0.95])
            L.append(f"존 ratio        : hop 중앙값의 5/50/95% = {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f}, "
                     f"통과(>= {self.cfg.zone.ratio_thr:g}) 비율 중앙 {np.median(self.zone_pass) * 100:.0f}% "
                     f"(hop {len(self.zone_med)}개, 게이트 반영 {'켬' if self.cfg.zone.enabled else '끔'})")
        if self.periods:
            pr = f"처리 중앙 {np.median(self.procs):.0f}ms 최대 {np.max(self.procs):.0f}ms, " if self.procs else ""
            L.append(f"루프            : 주기 중앙 {np.median(self.periods):.3f}초 최대 {np.max(self.periods):.3f}초, "
                     f"{pr}밀려서 건너뛴 hop {self.n_overrun}, 판정 오류 {self.n_err}회")
        return "\n".join(L)


# ====================================================================== 화면 없는 모드
def hop_header(names):
    cols = "".join(f"{ko(n):>7s}  " for n in names)
    return (f"{'t(초)':>7s} {'레벨dB':>6s} {'ch':>2s} {cols}  게이트 / 존(ratio 통과) / 비고"
            "      (* 검출, ! 트리거)")


def hop_line(h, names):
    cells = []
    for n in names:
        p = h.probs.get(n)
        mark = ("*" if h.hits.get(n) else " ") + ("!" if h.triggers.get(n) else " ")
        cells.append(f"{'--':>7s}{mark}" if p is None else f"{p:7.3f}{mark}")
    lvl = f"{'--':>6s}" if h.level_db is None else f"{h.level_db:6.1f}"
    ch = " -" if h.channel is None else ("  " if h.channel < 0 else f"{h.channel:2d}")
    if h.on:
        gate = f"켜짐 {h.elapsed_s:5.1f}s 남음 {h.remaining_s:4.1f}s ({ko(h.opened_by)})"
    else:
        gate = "꺼짐"
    z = h.zone
    zone = f"존 {z['median_ratio']:.2f} {z['pass_frac'] * 100:3.0f}%" if z and z.get("n_frames") else "존 --"
    notes = [s for s in (h.status, "무음" if (h.status == ST_OK and h.valid is False) else "",
                         "존이 막음" if h.zone_blocked else "",
                         f"마스킹 {h.note}" if h.note else "") if s]
    return f"{h.t:7.2f} {lvl} {ch} {''.join(cells)}  {gate} / {zone}" + (" / " + ", ".join(notes) if notes else "")


def run_headless(pipe, a):
    names = pipe.names
    state = {"n": 0, "last": None}

    def on_hop(h):
        if a.quiet:                          # 상태가 바뀐 hop 만 찍는다
            key = (h.on, h.status, h.mask)
            if key == state["last"]:
                return
            state["last"] = key
        if state["n"] % 40 == 0:
            say(hop_header(names))
        state["n"] += 1
        say(hop_line(h, names))              # print 가 아니다: 콘솔이 멈춰도 판정 루프는 돌아야 한다

    pipe.source.start()
    try:
        pipe.run(on_hop=on_hop, max_s=a.seconds)
    except KeyboardInterrupt:
        pipe.stop.set()
        pipe._drive(False)
        say("\n중단 (Ctrl+C)")
    OUT.drain()
    if OUT.dropped:
        print(f"[출력이 밀려 {OUT.dropped}줄을 버렸습니다]")
    print(pipe.summary())
    return 1 if pipe.dead else 0


# ====================================================================== 화면
def run_gui(pipe, a):
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore

    engine, source, ring, mics, nch = pipe.engine, pipe.source, pipe.ring, pipe.mics, pipe.nch
    names = pipe.names
    dash = getattr(QtCore.Qt, "DashLine", None)            # PyQt6 는 이름이 한 단계 더 들어가 있다
    if dash is None:
        dash = QtCore.Qt.PenStyle.DashLine

    app = pg.mkQApp("매너 변기 - 실시간 데모")
    win = pg.GraphicsLayoutWidget(show=True, title="매너 변기 실시간 데모")
    win.resize(1150, 700)

    zone = pipe.zone if pipe.zone is not None else R.RIM_ZONE
    zc, zh = zone["center"], zone["half"]
    lim = float(np.max(np.abs(mics[:, :2]))) * GRID_SPAN + 0.08
    pv = win.addPlot(row=0, col=0, title="평면도 (위에서 본 모습) · 점선 네모 = 소리가 나야 하는 자리(존)")
    pv.setAspectLocked(True)
    pv.setXRange(-lim, lim)
    pv.setYRange(-lim, lim)
    pv.showGrid(x=True, y=True, alpha=0.3)
    ring_xy = np.vstack([mics[:, :2], mics[:1, :2]])       # 마이크를 잇는 네모 (부스 가벽)
    pv.plot(ring_xy[:, 0], ring_xy[:, 1], pen=pg.mkPen((70, 90, 130), width=1))
    pv.plot([zc[0] - zh, zc[0] + zh, zc[0] + zh, zc[0] - zh, zc[0] - zh],
            [zc[1] - zh, zc[1] - zh, zc[1] + zh, zc[1] + zh, zc[1] - zh],
            pen=pg.mkPen((120, 220, 140), width=1, style=dash))
    pv.addItem(pg.ScatterPlotItem(x=mics[:, 0], y=mics[:, 1], size=18,
                                  symbol="s", brush=pg.mkBrush(80, 140, 255),
                                  pen=pg.mkPen("w", width=1)))
    for i, m in enumerate(mics):
        # 글자는 네모 안쪽으로 (모서리 마이크의 이름이 화면 밖으로 나가지 않게)
        t = pg.TextItem(f"ch{i} (J{i + 1})", color=(180, 200, 255),
                        anchor=(0.0 if m[0] < 0 else 1.0, 1.0 if m[1] < 0 else 0.0))
        t.setPos(m[0], m[1])
        pv.addItem(t)
    trail = pg.ScatterPlotItem(size=12, pen=None)
    pv.addItem(trail)
    cur = pg.ScatterPlotItem(size=26, symbol="o",
                             brush=pg.mkBrush(255, 80, 80, 220),
                             pen=pg.mkPen("w", width=2))
    pv.addItem(cur)

    side = win.addLayout(row=0, col=1)
    lab_state = side.addLabel("대기 중", row=0, col=0, size="26pt", bold=True)
    lab_prob = side.addLabel("확률 --", row=1, col=0, size="16pt")
    lab_pos = side.addLabel("위치 --", row=2, col=0, size="12pt")
    lab_zone = side.addLabel("존 --", row=3, col=0, size="12pt")
    lab_rx = side.addLabel("", row=4, col=0, size="10pt")

    lvl = side.addPlot(row=5, col=0, title="채널 레벨 (dBFS)")
    lvl.setYRange(-100, 0)
    lvl.showGrid(y=True, alpha=0.3)
    bars = pg.BarGraphItem(x=np.arange(nch), height=[-100] * nch, width=0.6,
                           brush=pg.mkBrush(90, 180, 120))
    lvl.addItem(bars)
    lvl.getAxis("bottom").setTicks([[(i, f"ch{i}") for i in range(nch)]])

    span = 120 * pipe.hop_s
    prob_plot = side.addPlot(row=6, col=0, title=f"검출기 확률 (최근 {span:.0f}초, 점선 = 임계값)")
    prob_plot.setYRange(0, 1)
    prob_plot.setXRange(-span, 0)
    prob_plot.showGrid(y=True, alpha=0.3)
    prob_plot.addLegend(offset=(10, 10))
    curves = {}
    for i, det in enumerate(engine.detectors):
        col = COLORS[i % len(COLORS)]
        curves[det.name] = prob_plot.plot(pen=pg.mkPen(col, width=2), name=ko(det.name))
        prob_plot.addItem(pg.InfiniteLine(pos=prob_of(det.thr_logit), angle=0,
                                          pen=pg.mkPen(col, width=1, style=dash)))

    hist = deque(maxlen=TRAIL)
    ui = {"srp": None, "hit_until": 0.0, "hit_name": None, "seen_t": None, "err": False}

    def paint(bg, color, text):
        win.setBackground(bg)
        lab_state.setText(f'<span style="color:{color}">{text}</span>')

    def refresh():
        v = pipe.view
        status, fs_eff, meas = source.rate
        st = v.status if v is not None else ST_MEAS
        # 링버퍼는 스트림이 멈추면 옛 샘플을 계속 돌려준다. 끊긴 동안에는 레벨/위치를 그리지 않는다
        live = source.connected and st not in (ST_STALL, ST_END)
        fs_show = pipe.fs or meas or source.nominal_fs
        sig = ring.latest(max(256, int(round(LOC_WIN_S * fs_show)))) if live else None
        if sig is None:
            bars.setOpts(height=[-100] * nch)
        else:
            rms = np.sqrt(np.mean(sig ** 2, axis=1)) + 1e-12
            db = 20 * np.log10(rms)
            bars.setOpts(height=np.maximum(db, -100))
            if pipe.fs and nch == NCH and db.max() > LOC_GATE_DB:
                if ui["srp"] is None or ui["srp"].fs != pipe.fs:
                    ui["srp"] = SrpMap(mics, pipe.fs, z=zc[2])  # 샘플레이트가 정해지면(바뀌면) 지연 표를 새로 만든다
                pos, _ = ui["srp"].locate(sig)
                hist.append((pos[0], pos[1]))
                cur.setData(x=[pos[0]], y=[pos[1]])
                off = math.hypot(pos[0] - zc[0], pos[1] - zc[1])
                inside = abs(pos[0] - zc[0]) <= zh + 1e-9 and abs(pos[1] - zc[1]) <= zh + 1e-9
                lab_pos.setText(f"위치  x {pos[0]*100:+5.1f} cm   y {pos[1]*100:+5.1f} cm   "
                                f"(존 중심에서 {off * 100:.0f} cm, 존 {'안' if inside else '밖'})")
                hx = [h[0] for h in hist]
                hy = [h[1] for h in hist]
                br = [pg.mkBrush(255, 120, 120, int(30 + 150 * i / len(hist)))
                      for i in range(len(hist))]
                trail.setData(x=hx, y=hy, brush=br)

        ts, hs = pipe.history()
        if ts:
            x = np.asarray(ts) - ts[-1]
            for name, c in curves.items():
                c.setData(x, hs[name])

        now = time.monotonic()
        if v is not None and v.t != ui["seen_t"]:               # 새 hop 이 나왔을 때만
            ui["seen_t"] = v.t
            trig = [n for n in names if v.triggers.get(n)]
            if trig:
                ui["hit_until"], ui["hit_name"] = now + HIT_SHOW_S, trig[0]
        recent = now < ui["hit_until"]

        if v is None:
            lab_prob.setText("확률 --")
            lab_zone.setText("존 --")
        else:
            cells = []
            for n in names:
                p = v.probs.get(n)
                mark = " ●" if v.hits.get(n) else ""
                cells.append(f"{ko(n)} {'--' if p is None else format(p, '.3f')}{mark}")
            lab_prob.setText("   ".join(cells))
            z = v.zone
            if z and z.get("n_frames"):
                lab_zone.setText(f"존 ratio {z['median_ratio']:.2f}   통과 {z['pass_frac'] * 100:.0f}%"
                                 f"   (기준 {pipe.cfg.zone.ratio_thr:g}, 게이트 반영 "
                                 f"{'켬' if pipe.cfg.zone.enabled else '끔'})")
            else:
                lab_zone.setText("존 --")

        warn = ""
        if source.kind == "serial" and not source.connected:
            # 아직 한 번도 못 열었고 오류도 없으면 여는 중이다 (포트를 열고 0.3초 기다린다)
            warn = "연결 끊김" if (source.error or source.n_open) else "보드 연결 중"
        elif st in (ST_STALL, ST_END, ST_ERR):
            warn = st
        if pipe.dead:
            paint("#5a1010", "#ffb0b0", "판정 루프 중단")
        elif status == "bad":
            paint("#5a1010", "#ffb0b0", ST_RATE)
        elif v is not None and v.on:
            # 어느 검출기가 울렸는지(방금 트리거가 있었을 때) + 세션이 열린 지 몇 초인지
            if pipe.masker is None:
                body = f"세션 {v.elapsed_s:.0f}s (마스킹 출력 꺼짐)"
            elif v.mask:
                body = f"마스킹 중 {v.elapsed_s:.0f}s"
            else:
                body = f"세션 {v.elapsed_s:.0f}s (마스킹 {v.note or '꺼짐'})"
            head = f"{ko(ui['hit_name'])} 탐지 · " if recent else ""
            if warn:
                paint("#4a3a08", "#ffe08a", f"{body} · {warn}")
            else:
                paint("#0f6b24" if recent else "#0b4a19", "#b6ffc4", head + body)
        elif warn:
            paint("#4a3a08", "#ffe08a", warn + (" - 다시 여는 중" if warn == "연결 끊김" else ""))
        elif recent:
            blocked = " (존 밖: 무시)" if v is not None and v.zone_blocked else ""
            paint("#0f6b24", "#b6ffc4", f"{ko(ui['hit_name'])} 탐지{blocked}")
        elif status == "measuring":
            paint("#111318", "#8a90a0", ST_MEAS)
        else:
            paint("#111318", "#8a90a0", "대기 중")

        fs_txt = "측정 중" if status == "measuring" else ("알 수 없음" if pipe.fs is None else f"{pipe.fs:,.0f}Hz")
        if status == "decim":
            fs_txt += f" (설정의 1/{DECIM}!)"
        meas_now = source.rate_latest
        per = "--" if v is None else f"{v.period_s:.2f}s"
        proc = "--" if v is None else f"{v.proc_ms:.0f}ms"
        lv = "--" if (v is None or v.level_db is None) else f"{v.level_db:.0f}dBFS"
        left = f"남은 유지 {v.remaining_s:.1f}s" if (v is not None and v.on) else "게이트 꺼짐"
        lab_rx.setText(
            f"실효 {fs_txt}" + (f" · 잰 값 {meas_now:,.0f}/s" if meas_now else "")
            + f" · 수신 {source.rx / 1000:.0f}k · 손실 {source.lost}<br>"
            f"루프 주기 {per} · 처리 {proc} · 밀림 {pipe.n_overrun}"
            f" · 끊김 {pipe.n_status.get(ST_STALL, 0)}{' (지금 끊김)' if st == ST_STALL else ''}"
            f" · 오류 {pipe.n_err}<br>"
            f"입력 레벨 {lv} · {left}"
            + (f" · 마스킹 {v.note}" if (v is not None and v.note) else "")
            + (f"<br>입력 오류: {html(source.error)}" if source.error else ""))

    def update():
        try:
            refresh()
        except KeyboardInterrupt:            # Ctrl+C: 창을 닫은 것처럼 끝낸다
            app.quit()
        except Exception:                    # 화면 갱신 오류로 앱이 죽지 않게 (Qt 는 슬롯의 예외에 앱을 끝낸다)
            if not ui["err"]:
                ui["err"] = True
                say("[화면 갱신 오류]\n" + traceback.format_exc())

    timer = QtCore.QTimer()
    timer.timeout.connect(update)
    timer.start(66)          # ~15Hz

    # 입력은 화면을 다 만든 뒤에 연다. 창을 만드는 동안에는 수신 스레드가 밀려서
    # 처음 2초의 수신율 측정(도착 시각 기준)이 틀어질 수 있다.
    source.start()
    worker = threading.Thread(target=pipe.run, daemon=True)
    worker.start()

    def on_quit():
        pipe.stop.set()
        source.close()
        if pipe.masker is not None:
            pipe.masker.stop()
    app.aboutToQuit.connect(on_quit)

    say("창을 닫거나 Ctrl+C 로 종료")
    pg.exec()
    pipe.stop.set()
    worker.join(timeout=2.0)
    OUT.drain()
    print(pipe.summary())
    return 0


# ====================================================================== 시작
class H7Masker:
    """마스킹 음을 PC 스피커가 아니라 보드(Portenta H7 + I2S DAC)가 낸다. PC 는 켜고 끄는 명령만 보낸다.
    펌웨어(firmware/src/main.cpp)의 명령: 'M' 켜기 (3초 안에 다시 보내야 유지된다: 매 hop 마다 보낸다),
    'm' 끄기, '0'~'9' 음량. 음량과 페이드는 보드가 정한다 (level_db 는 쓰지 않는다)."""

    def __init__(self, source, volume=None):
        self.source = source
        self.on = False
        if volume is not None:
            source.send(str(int(volume)).encode("ascii"))

    def drive(self, active, level_db=None):
        self.on = bool(active)
        self.source.send(b"M" if active else b"m")

    def stop(self):
        self.on = False
        self.source.send(b"m")


def make_masker(a, source=None):
    if a.no_mask:
        print("마스킹 출력 꺼짐 (--no-mask)")
        return None
    if a.mask_out == "h7":
        if not hasattr(source, "send"):
            print("마스킹 출력 비활성: --mask-out h7 은 보드(--port)에 연결했을 때만 됩니다.")
            return None
        print("마스킹 출력: 보드(H7 I2S)가 냅니다. PC 는 켜기 / 끄기 명령만 보냅니다"
              + ("" if a.h7_volume is None else f" (음량 {a.h7_volume})") + f", 연속 최대 {a.max_mask_s:g}초")
        return H7Masker(source, a.h7_volume)
    try:
        import sounddevice as sd
        osr = int(sd.query_devices(kind="output")["default_samplerate"])
        eng = masking.MaskingEngine(sr=osr, base_db=a.volume)
        eng.start()
        print(f"마스킹 출력 켜짐: {osr}Hz, 기본 {a.volume:.0f}dBFS, 연속 최대 {a.max_mask_s:g}초")
        return eng
    except ImportError as e:
        print(f"마스킹 출력 비활성: sounddevice 가 없습니다 ({e}). 판정과 화면은 그대로 동작합니다.\n"
              f"  소리를 내려면: {pip_hint('sounddevice')}")
    except Exception as e:
        print("마스킹 출력 비활성:", e)
    return None


def parse_stall(s):
    try:
        t0, dur = (float(v) for v in s.split(","))
        if t0 < 0 or dur <= 0:
            raise ValueError
        return t0, dur
    except ValueError:
        raise argparse.ArgumentTypeError("'시작초,길이초' 꼴이어야 합니다 (예: 12,20)")


def build_parser():
    ap = argparse.ArgumentParser(
        description="매너 변기 실시간 데모 (판정은 runtime.py, 설정은 product_gate.json)")
    g = ap.add_argument_group("입력")
    g.add_argument("--port", default="COM8", help="보드 시리얼 포트 (기본 COM8)")
    g.add_argument("--baud", type=int, default=2000000)
    g.add_argument("--wav", default=None, metavar="FILE",
                   help="시리얼 대신 WAV 파일(모노 또는 4채널)을 입력으로 쓴다")
    g.add_argument("--rate", type=float, default=None,
                   help="WAV 헤더의 샘플레이트 대신 쓸 값 (Hz). capture.py 녹음은 헤더가 실제와 다를 수 있다")
    g.add_argument("--fast", action="store_true",
                   help="WAV 를 실제 속도가 아니라 최대 속도로 돌린다 (--headless 와 함께)")
    g.add_argument("--wav-stall", type=parse_stall, default=None, metavar="T,D",
                   help="시험용: 스트림 T초부터 D초 동안 샘플을 넣지 않는다 (입력 끊김 흉내)")
    g.add_argument("--no-gain-cal", action="store_true", help="이득 보정 끄기")
    g.add_argument("--record", nargs="?", const="", default=None, metavar="NAME",
                   help="실험 기록을 남긴다: data/rim/NAME.wav (보드에서 받은 4채널 원본) + NAME.csv (hop 별 판정). "
                        "NAME 을 안 주면 날짜_시각. 나중에 replay_array.py 로 분석한다")
    g = ap.add_argument_group("판정")
    g.add_argument("--config", default=None, metavar="PATH",
                   help="게이트 설정 파일 (기본 product_gate.json)")
    g.add_argument("--hangover", type=float, default=None,
                   help="마지막 검출 뒤 유지 시간(초). 설정 파일 값을 덮어쓴다")
    g.add_argument("--min-session", type=float, default=None,
                   help="한 번 켜지면 최소 유지 시간(초). 설정 파일 값을 덮어쓴다")
    g.add_argument("--cls-input", default=None, metavar="MODE",
                   help="분류기 입력: loudest | ch0..ch3 | mean | beam. 설정 파일 값을 덮어쓴다")
    g = ap.add_argument_group("마스킹")
    g.add_argument("--no-mask", action="store_true", help="마스킹 출력 끄기")
    g.add_argument("--mask-out", choices=("pc", "h7", "anc"), default="pc",
                   help="pc = PC 스피커, h7 = 보드 마스킹, anc = 보정된 H7 역위상 실험 (콘솔)")
    g.add_argument("--anc-filter", metavar="PATH", help="anc 모드의 현장 보정 JSON 파일")
    g.add_argument("--h7-volume", type=int, choices=range(10), default=None, metavar="0-9",
                   help="--mask-out h7 일 때 보드의 음량 (9 가 가장 큼, 한 칸에 3dB. 기본: 보드의 기본값 6)")
    g.add_argument("--volume", type=float, default=-24.0,
                   help="마스킹 기본 음량 dBFS (기본 -24)")
    g.add_argument("--max-mask-s", type=float, default=180.0,
                   help="마스킹이 이어질 수 있는 최대 시간(초, 기본 180). 넘으면 그 세션이 끝날 때까지 끈다")
    g = ap.add_argument_group("화면 없는 모드")
    g.add_argument("--headless", action="store_true",
                   help="화면 없이 hop 마다 한 줄씩 찍고 끝에 요약을 낸다 (pyqtgraph 불필요)")
    g.add_argument("--quiet", action="store_true", help="--headless 에서 상태가 바뀐 hop 만 찍는다")
    g.add_argument("--seconds", type=float, default=None, help="--headless 에서 이 시간 뒤에 끝낸다")
    # 예전 데모(2026-10-02 판)의 옵션. 받기만 하고, 들어오면 어디로 옮겨 갔는지 알려 주고 끝낸다
    for opt in REMOVED_OPTS:
        ap.add_argument(opt, dest="removed", action=_Removed, nargs="?", default=None, help=argparse.SUPPRESS)
    return ap


REMOVED_OPTS = ("--thr", "--on-thr", "--off-thr", "--model")
REMOVED_MSG = ("{opts} 옵션은 없어졌습니다 (판정을 runtime.py 한 곳으로 옮기면서).\n"
               "  임계값 / 모델 : product_gate.json 의 detectors.<이름>.prob_threshold (또는 op), detectors.<이름>.model\n"
               "                  다른 설정 파일로 시험하려면 --config PATH\n"
               "  유지 시간     : --hangover 초, --min-session 초\n"
               "  예전 데모     : git show 8a9c195:detector/live_demo.py > live_demo_old.py")


class _Removed(argparse.Action):
    """없어진 옵션을 쓴 것을 모아 둔다 (값이 있든 없든 받는다)."""

    def __call__(self, parser, namespace, values, option_string=None):
        namespace.removed = (getattr(namespace, "removed", None) or []) + [option_string]


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)

    if a.removed:
        print(REMOVED_MSG.format(opts=" / ".join(dict.fromkeys(a.removed))))
        return 2
    if a.fast and (a.wav is None or not a.headless):
        ap.error("--fast 는 --wav FILE --headless 와 함께만 씁니다")
    if a.wav is None and (a.rate is not None or a.wav_stall is not None):
        ap.error("--rate / --wav-stall 은 --wav 와 함께만 씁니다 (시리얼 입력의 샘플레이트는 수신율로 확인합니다)")
    if a.max_mask_s <= 0:
        ap.error("--max-mask-s 는 0 보다 커야 합니다")
    if a.mask_out == "anc":
        if not a.anc_filter or a.wav or a.no_mask or a.record is not None:
            ap.error("anc 모드는 --port PORT --anc-filter FILE 로 실시간 수음합니다")
        if a.cls_input is not None or a.hangover is not None or a.min_session is not None:
            ap.error("anc 모드는 보정 파일의 기준 채널과 1초 연속 양성 조건을 사용합니다")
        from anc_control import run
        return run(a, Reader, R)
    if a.anc_filter is not None:
        ap.error("--anc-filter 는 --mask-out anc 와 함께 씁니다")

    # 필요한 패키지가 없으면 장치를 열기 전에 알려 준다
    if not a.headless:
        try:
            import pyqtgraph  # noqa: F401
        except ImportError as e:
            print(f"화면에 필요한 패키지가 없습니다 ({e}).\n"
                  f"  설치: {pip_hint('pyqtgraph', 'PyQt5')}\n"
                  "  (그냥 'pip install ...' 은 다른 파이썬에 깔릴 수 있습니다. 위 줄을 그대로 실행하세요.)\n"
                  "  화면 없이 돌리려면 --headless 를 붙이세요.")
            return 2
    if a.wav is None:
        try:
            import serial  # noqa: F401
        except ImportError as e:
            print(f"보드 연결에 필요한 pyserial 이 없습니다 ({e}).\n"
                  f"  설치: {pip_hint('pyserial')}\n"
                  "  녹음 파일로 돌리려면 --wav FILE 을 쓰세요.")
            return 2

    # 설정
    try:
        cfg = R.load_config(a.config)
        if a.hangover is not None:
            cfg = cfg.replace(hangover_s=a.hangover)
        if a.min_session is not None:
            cfg = cfg.replace(min_session_s=a.min_session)
        if a.cls_input is not None:
            cfg = cfg.replace(classifier_input=a.cls_input)
        arr = R.load_array_config()
    except (R.ConfigError, OSError, KeyError, ValueError) as e:
        print(f"설정 오류: {e}")
        return 2
    nominal, mics, zone = arr["fs"], arr["mics"], arr["zone"]
    # --no-gain-cal 은 감도 보정만 끈다. 극성(뒤집힌 채널)은 위치추정에 꼭 필요하므로 그대로 건다
    gains = arr["polarity"].astype(np.float32) if a.no_gain_cal else arr["gains"]
    side = float(np.linalg.norm(mics[1] - mics[0])) if len(mics) > 1 else 0.0
    print(f"배치: 마이크 {len(mics)}개, 한 변 {side:.2f}m (array_config.json). "
          f"존 중심 ({zone['center'][0] * 100:+.0f}, {zone['center'][1] * 100:+.0f})cm ±{zone['half'] * 100:.0f}cm")

    # 입력원
    if a.wav is not None:
        try:
            source = WavSource(a.wav, gains=gains, rate=a.rate, realtime=not a.fast, stall=a.wav_stall)
        except Exception as e:
            print(f"WAV 파일을 열 수 없습니다: {e}")
            return 2
        print(f"입력: {source.describe()}")
        for line in file_rate_notes(source.fs, source.header_fs, nominal, source.nch):
            print(line)
        if source.nch == 1:
            print("  모노 입력: 위치 표시와 존 지표는 없고, 이득 보정은 걸지 않습니다.")
            if cfg.classifier_input not in ("loudest", "ch0"):
                print(f"  분류기 입력 '{cfg.classifier_input}' 는 모노에서 쓸 수 없어 ch0 으로 바꿉니다.")
                cfg = cfg.replace(classifier_input="ch0")
            if cfg.zone.enabled:
                print("  [주의] 설정의 존 게이트가 켜져 있지만 모노 입력에는 적용할 수 없습니다.")
        elif not a.no_gain_cal:
            print("  이득 보정 켬 (array_config.json 의 gain_calibration_db)")
    else:
        source = None
    # 분류기 입력이 이 입력의 채널 수에 맞는가. 여기서 거르지 않으면 모든 hop 이 '판정 오류'가 된다
    try:
        R.check_channel_mode(cfg.classifier_input, NCH if source is None else source.nch)
    except R.ConfigError as e:
        print(f"설정 오류: {e}")
        if source is not None:
            source.close()
        return 2
    if source is None:
        source = Reader(a.port, a.baud, gains, nominal)
        print(f"입력: {source.describe()}  설정 샘플레이트 {nominal:,.0f}Hz  "
              f"이득보정 {'끔' if a.no_gain_cal else '켬'}")
        print(f"  처음 {RATE_SETTLE_S + RATE_SPAN_S:.1f}초 동안 수신율을 잽니다 (그동안은 판정하지 않습니다).")

    # 판정 엔진
    try:
        engine = R.DecisionEngine(cfg, mics=mics, zone=zone)
    except (R.ConfigError, OSError) as e:
        print(f"모델/설정 오류: {e}")
        source.close()
        return 2
    print(engine.describe())
    engine.warmup()                          # 첫 판정이 2초쯤 걸리는 것을 시작 전에 치른다

    if a.fast and not a.no_mask:
        print("--fast: 실제 시간이 아니므로 마스킹 출력은 켜지 않습니다.")
        a.no_mask = True
    OUT.lossless = bool(a.fast)              # 최대 속도 재생에서는 hop 줄을 버리지 않는다
    masker = make_masker(a, source)

    pipe = Pipeline(engine, source, mics, masker=masker,
                    clock=FileClock(source) if a.fast else WallClock(), max_mask_s=a.max_mask_s, zone=zone)

    # 실험 기록 (--record)
    recorder = hop_log = None
    if a.record is not None:
        import paths
        rec_dir = os.path.join(paths.DATA, "rim")
        os.makedirs(rec_dir, exist_ok=True)
        base = os.path.join(rec_dir, a.record or time.strftime("%Y%m%d_%H%M%S"))
        # 같은 이름으로 다시 돌려도 앞의 기록을 덮어쓰지 않는다 (실제로 한 번 덮어써서 잃었다): _2, _3 ... 을 붙인다
        first, k = base, 1
        while os.path.exists(base + ".wav") or os.path.exists(base + ".csv"):
            k += 1
            base = f"{first}_{k}"
        if k > 1:
            print(f"기록: '{os.path.basename(first)}' 가 이미 있어 '{os.path.basename(base)}' 로 저장합니다.")
        if a.wav is None:
            recorder = Recorder(base + ".wav")
            source.recorder = recorder
        hop_log = HopLog(base + ".csv", pipe.names, recorder)
        pipe.hop_log = hop_log
        print(f"기록: {base}.csv (hop 별 판정)" + (f", {base}.wav (4채널 원본)" if recorder else ""))
    try:
        if a.headless:
            return run_headless(pipe, a)
        return run_gui(pipe, a)
    finally:
        pipe.stop.set()
        source.close()
        if masker is not None:
            masker.stop()
        if hop_log is not None:
            hop_log.close()
        if recorder is not None:
            recorder.close()
            if recorder.error:
                print(f"[기록] WAV 저장 오류: {recorder.error}")
            elif recorder.fs:
                print(f"기록 저장: {recorder.path}  ({recorder.n_frames / recorder.fs:.1f}초, {recorder.fs:,.0f}Hz)\n"
                      f"  분석: python replay_array.py \"{recorder.path}\"")
            else:
                print("[기록] 수신율이 정해지기 전에 끝나 WAV 를 저장하지 못했습니다.")


if __name__ == "__main__":
    sys.exit(main())
