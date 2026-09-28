"""
실시간 통합 데모: 어레이 평면도 + TDOA 위치추정 + 방귀 탐지
==============================================================
지금까지 만든 것을 하나로 합친다.

  시리얼(4ch @52082Hz)
    -> 링버퍼
    -> [빠른 경로] GCC-PHAT + SRP-PHAT -> 화면에 음원 위치 점 (~15Hz)
    -> [느린 경로] 추정 위치로 빔포밍 -> 16kHz -> v7 분류기 -> 방귀 확률 (~2Hz)

화면:
  왼쪽  평면도. 마이크 4개와 추정 음원 위치(잔상 포함)
  오른쪽 채널 레벨 + 방귀 확률 막대
  방귀 탐지 시 배경이 초록으로 바뀜

주의:
  - 분류기는 학습 전처리와 동일하게 '피크 정규화'를 거쳐야 한다. 빠뜨리면
    재현율이 78% -> 44%로 떨어진다 (실측).
  - 위치추정은 방향(x,y)만 신뢰한다. z(거리)는 원리적으로 관측이 어렵고,
    빔포밍에는 영향이 없다.

실행:
    python live_demo.py --port COM8
    python live_demo.py --port COM8 --thr 0.7      # 임계값 직접 지정
"""

import sys
import json
import time
import argparse
import threading
from collections import deque

import numpy as np
import joblib
import serial
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui
from scipy.signal import resample_poly

import paths
from array_processing import gcc_phat, delay_and_sum, PAIRS, C
from finalize_model import base_features_from_y, MODE
from train_modulation import modulation_features
import masking

MAGIC0, MAGIC1 = 0xA5, 0x5A
FRAME = 12
NCH = 4

# ---- 처리 파라미터 ------------------------------------------------------
LOC_WIN = 4096          # 위치추정 창 (~79ms @52kHz). 짧을수록 반응이 빠르다
# 52082Hz -> 16000Hz 리샘플.
# scipy.signal.resample(FFT 기반)은 52082 = 2 x 26041 처럼 큰 소인수를 가지면
# FFT가 퇴화해 5초 넘게 걸린다(실측). 대신 창을 52000 샘플로 잡으면
# 16000/52000 = 4/13 이라는 깔끔한 유리수가 되어 resample_poly 로 즉시 처리된다.
# 52000/52082 = 0.998초 -> 학습 창(1.000초)과 0.16% 차이라 무시 가능.
CLS_SAMPLES = 52000     # 분류 입력 샘플 수 (약 0.998초)
CLS_UP, CLS_DOWN = 4, 13
CLS_HOP_SEC = 0.5       # 분류 주기
CLS_SR = 16000          # 모델 입력 샘플레이트
LOC_GATE_DB = -60.0     # 이보다 조용하면 위치추정을 건너뛴다 (점이 튀는 것 방지)

# [시도했다가 뺀 것] 위치추정 전 고역통과(200Hz)
#   동기: 무음 측정에서 120Hz 험이 기저 대비 +43~51dB 로 나와 GCC-PHAT 을
#         오염시킬 것이라 판단.
#   결과: 효과 없음. 험을 신호의 2배로 넣어도 위치 오차가 0~1cm 로 동일.
#   이유: PHAT 가중이 이미 R /= |R| 로 스펙트럼을 백색화하므로 협대역 험이
#         자동으로 무력화된다. 애초에 PHAT 이 그러라고 있는 것.
#   -> 아무 일도 하지 않는 코드를 남기지 않기 위해 제거함. 다시 넣지 말 것.

# [알려진 편향] 아래 격자는 z 를 GRID_Z 로 고정한다.
#   실제 음원이 그보다 높으면 추정 (x,y) 가 체계적으로 '중심 쪽'으로 끌려온다.
#     실제 z=15cm -> 오차 0~1cm      (가정과 일치)
#     실제 z=30cm -> 오차 4cm
#     실제 z=50cm -> 오차 9cm
#     실제 z=80cm -> 오차 12cm       (사분면은 맞지만 크기가 절반 이하)
#   실사용(림 위 10~25cm)에서는 문제가 안 되고, z 오차는 빔포밍 성능에
#   영향이 없다(측정상 손실 0.0dB). 스피커로 테스트할 때만 높이를 의식할 것.
GRID_Z = 0.15
TRAIL = 25              # 잔상 개수


import os

CFG_PATH = os.path.join(paths.ROOT, "array_config.json")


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

    def latest(self, m):
        """가장 최근 m 샘플을 시간순으로 반환."""
        with self.lock:
            if self.total < m:
                return None
            idx = (self.w - m) % self.n
            if idx + m <= self.n:
                return self.buf[:, idx:idx + m].copy()
            k = self.n - idx
            return np.hstack([self.buf[:, idx:], self.buf[:, :m - k]]).copy()


class Reader(threading.Thread):
    """시리얼에서 12바이트 프레임을 읽어 링버퍼에 넣는다."""

    def __init__(self, port, baud, ring, gains):
        super().__init__(daemon=True)
        self.port, self.baud, self.ring = port, baud, ring
        self.gains = gains.astype(np.float32)
        self.stop = threading.Event()
        self.lost = 0
        self.rx = 0

    def run(self):
        ser = serial.Serial(self.port, self.baud, timeout=0.1)
        time.sleep(0.3)
        ser.reset_input_buffer()
        buf = bytearray()
        prev = None
        synced = False
        while not self.stop.is_set():
            c = ser.read(65536)
            if c:
                buf.extend(c)
            if not synced:
                i = self._sync(buf)
                if i < 0:
                    if len(buf) > (1 << 20):
                        del buf[:len(buf) - FRAME * 4]
                    continue
                del buf[:i]
                synced = True
            n = (len(buf) // FRAME) * FRAME
            if n == 0:
                continue
            a = np.frombuffer(bytes(buf[:n]), dtype=np.uint8).reshape(-1, FRAME)
            ok = (a[:, 0] == MAGIC0) & (a[:, 1] == MAGIC1)
            if not ok.all():
                bad = int(np.argmax(~ok))
                a = a[:bad]
                synced = False
                used = (bad + 1) * FRAME
            else:
                used = n
            if len(a):
                seq = a[:, 2].astype(np.uint16) | (a[:, 3].astype(np.uint16) << 8)
                pcm = a[:, 4:].copy().view(np.int16).reshape(-1, NCH)
                s = seq.astype(np.int32)
                if prev is not None:
                    d = (np.diff(np.r_[prev, s]) - 1) & 0xFFFF
                    self.lost += int(d[d != 0].sum())
                prev = int(seq[-1])
                x = pcm.astype(np.float32) / 32768.0 * self.gains
                self.ring.push(x)
                self.rx += len(x)
            del buf[:used]
        ser.close()

    @staticmethod
    def _sync(b):
        for i in range(0, max(0, len(b) - FRAME * 3)):
            if (b[i] == MAGIC0 and b[i + 1] == MAGIC1
                    and b[i + FRAME] == MAGIC0 and b[i + FRAME + 1] == MAGIC1
                    and b[i + 2 * FRAME] == MAGIC0 and b[i + 2 * FRAME + 1] == MAGIC1):
                return i
        return -1


def srp_2d(sig, mics, fs, grid_pts, tab_idx_builder):
    """z 를 고정하고 (x,y) 만 탐색. z 는 관측이 어렵고 빔포밍에 영향이 없다."""
    ccs = []
    lag0 = None
    ms = int(0.0025 * fs) + 2
    for i, j in PAIRS:
        cc, lags = gcc_phat(sig[i], sig[j], fs, ms, interp=2)
        ccs.append(cc)
        lag0 = lags
    ccs = np.array(ccs)
    idx = tab_idx_builder(lag0)
    score = np.zeros(len(grid_pts))
    for k in range(len(PAIRS)):
        score += ccs[k][idx[k]]
    b = int(np.argmax(score))
    return grid_pts[b], float(score[b] / len(PAIRS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM8")
    ap.add_argument("--baud", type=int, default=2000000)
    ap.add_argument("--thr", type=float, default=None, help="방귀 판정 임계값")
    ap.add_argument("--model", default="fart_detector_v7_aug.joblib")
    ap.add_argument("--no-gain-cal", action="store_true", help="이득 보정 끄기")
    ap.add_argument("--no-mask", action="store_true", help="마스킹 출력 끄기")
    ap.add_argument("--volume", type=float, default=-24.0,
                    help="마스킹 기본 음량 dBFS (기본 -24)")
    ap.add_argument("--on-thr", type=float, default=None, help="마스킹 켜는 확률")
    ap.add_argument("--off-thr", type=float, default=0.35, help="마스킹 끄는 확률")
    ap.add_argument("--hangover", type=float, default=6.0,
                    help="마지막 탐지 후 마스킹 유지 시간(초)")
    a = ap.parse_args()

    cfg = json.load(open(CFG_PATH, encoding="utf-8"))
    fs = int(cfg["sample_rate_hz"])
    mics = np.array(cfg["array"]["positions_m"], dtype=float)
    gains = np.ones(NCH, dtype=np.float32)
    if not a.no_gain_cal:
        gains = np.array([10 ** (-g / 20.0)
                          for g in cfg["gain_calibration_db"]], dtype=np.float32)

    bundle = joblib.load(paths.model(a.model))
    thr = a.thr if a.thr is not None else float(bundle["default_threshold"])
    print(f"모델 {a.model}  임계값 {thr:.3f}")
    print(f"샘플레이트 {fs}Hz  이득보정 {'끔' if a.no_gain_cal else '켬'}")

    gx = np.arange(-0.34, 0.341, 0.02)
    pts = np.stack(np.meshgrid(gx, gx, indexing="ij"), -1).reshape(-1, 2)
    grid = np.hstack([pts, np.full((len(pts), 1), GRID_Z)])
    dmat = np.linalg.norm(grid[:, None, :] - mics[None, :, :], axis=2) / C

    def build_idx(lags):
        step = lags[1] - lags[0]
        out = []
        for i, j in PAIRS:
            k = np.round((dmat[:, i] - dmat[:, j] - lags[0]) / step).astype(int)
            out.append(np.clip(k, 0, len(lags) - 1))
        return out
    idx_cache = {}

    ring = Ring(NCH, int(fs * 3))
    reader = Reader(a.port, a.baud, ring, gains)
    reader.start()

    # ---------------- GUI ----------------
    app = pg.mkQApp("매너 변기 - 실시간 데모")
    win = pg.GraphicsLayoutWidget(show=True, title="매너 변기 실시간 데모")
    win.resize(1150, 620)

    pv = win.addPlot(row=0, col=0, title="어레이 평면도 (위에서 본 모습)")
    pv.setAspectLocked(True)
    pv.setXRange(-0.40, 0.40)
    pv.setYRange(-0.40, 0.40)
    pv.showGrid(x=True, y=True, alpha=0.3)
    pv.addItem(pg.ScatterPlotItem(x=mics[:, 0], y=mics[:, 1], size=18,
                                  symbol="s", brush=pg.mkBrush(80, 140, 255),
                                  pen=pg.mkPen("w", width=1)))
    for i, m in enumerate(mics):
        t = pg.TextItem(f"ch{i}", color=(180, 200, 255), anchor=(0.5, 1.4))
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
    lab_prob = side.addLabel("확률 --", row=1, col=0, size="18pt")
    lab_pos = side.addLabel("위치 --", row=2, col=0, size="12pt")
    lab_rx = side.addLabel("", row=3, col=0, size="10pt")

    lvl = side.addPlot(row=4, col=0, title="채널 레벨 (dBFS)")
    lvl.setYRange(-100, 0)
    lvl.showGrid(y=True, alpha=0.3)
    bars = pg.BarGraphItem(x=np.arange(NCH), height=[-100] * NCH, width=0.6,
                           brush=pg.mkBrush(90, 180, 120))
    lvl.addItem(bars)
    lvl.getAxis("bottom").setTicks([[(i, f"ch{i}") for i in range(NCH)]])

    prob_plot = side.addPlot(row=5, col=0, title="방귀 확률 (최근)")
    prob_plot.setYRange(0, 1)
    prob_plot.showGrid(y=True, alpha=0.3)
    prob_curve = prob_plot.plot(pen=pg.mkPen((120, 220, 140), width=2))
    thr_line = pg.InfiniteLine(pos=thr, angle=0,
                               pen=pg.mkPen((255, 150, 60), width=1,
                                            style=QtCore.Qt.DashLine))
    prob_plot.addItem(thr_line)

    # ---------------- 마스킹 엔진 ----------------
    engine = None
    if not a.no_mask:
        try:
            import sounddevice as sd
            osr = int(sd.query_devices(kind="output")["default_samplerate"])
            gate = masking.SessionGate(
                on_thr=a.on_thr if a.on_thr is not None else thr,
                off_thr=a.off_thr, hangover_s=a.hangover)
            engine = masking.MaskingEngine(sr=osr, base_db=a.volume, gate=gate)
            engine.start()
            print(f"마스킹 출력 켜짐: {osr}Hz, 기본 {a.volume:.0f}dBFS, "
                  f"on={gate.on_thr:.2f} off={gate.off_thr:.2f} "
                  f"행오버 {a.hangover:.0f}s")
        except Exception as e:
            print("마스킹 출력 비활성:", e)
            engine = None
    else:
        print("마스킹 출력 꺼짐 (--no-mask)")

    hist = deque(maxlen=TRAIL)
    prob_hist = deque([0.0] * 120, maxlen=120)
    state = {"pos": np.array([0.0, 0.0, GRID_Z]), "prob": 0.0,
             "hit_until": 0.0, "mask_on": False, "mask_left": 0.0,
             "level_db": -99.0}

    # ---------------- 분류 워커 ----------------
    def classify_loop():
        need = CLS_SAMPLES
        while not reader.stop.is_set():
            time.sleep(CLS_HOP_SEC)
            sig = ring.latest(need)
            if sig is None:
                continue
            try:
                bf = delay_and_sum(sig, mics, state["pos"], fs)
                y16 = resample_poly(bf, CLS_UP, CLS_DOWN)   # 52000 -> 16000
                p = np.max(np.abs(y16))
                if p <= 0:
                    continue
                y16 = (y16 / p * 0.95).astype(np.float32)   # ★ 학습과 동일한 정규화
                b = base_features_from_y(y16)
                if b is None:
                    continue
                f = np.concatenate([b, modulation_features(y16, mode=MODE)])
                pr = float(bundle["model"].predict_proba(
                    bundle["scaler"].transform(f.reshape(1, -1)))[0][1])
                state["prob"] = pr
                state["level_db"] = float(
                    20 * np.log10(np.sqrt(np.mean(bf ** 2)) + 1e-12))
                if pr >= thr:
                    state["hit_until"] = time.time() + 1.5
                if engine is not None:
                    state["mask_on"] = engine.update(pr, state["level_db"])
                    state["mask_left"] = engine.gate.remaining()
            except Exception as e:      # 데모가 통째로 죽지 않게
                print("classify error:", e)

    threading.Thread(target=classify_loop, daemon=True).start()

    # ---------------- 화면 갱신 ----------------
    def update():
        sig = ring.latest(LOC_WIN)
        if sig is not None:
            rms = np.sqrt(np.mean(sig ** 2, axis=1)) + 1e-12
            db = 20 * np.log10(rms)
            bars.setOpts(height=np.maximum(db, -100))

            if db.max() > LOC_GATE_DB:
                key = "k"
                if key not in idx_cache:
                    _, lags = gcc_phat(sig[0], sig[1], fs,
                                       int(0.0025 * fs) + 2, interp=2)
                    idx_cache[key] = build_idx(lags)
                pos, _ = srp_2d(sig, mics, fs, grid, lambda l: idx_cache["k"])
                state["pos"] = pos
                hist.append((pos[0], pos[1]))
                cur.setData(x=[pos[0]], y=[pos[1]])
                lab_pos.setText(f"위치  x {pos[0]*100:+5.1f} cm   "
                                f"y {pos[1]*100:+5.1f} cm")
                if hist:
                    hx = [h[0] for h in hist]
                    hy = [h[1] for h in hist]
                    br = [pg.mkBrush(255, 120, 120, int(30 + 150 * i / len(hist)))
                          for i in range(len(hist))]
                    trail.setData(x=hx, y=hy, brush=br)

        prob_hist.append(state["prob"])
        prob_curve.setData(np.arange(len(prob_hist)), list(prob_hist))
        lab_prob.setText(f"확률  {state['prob']:.3f}")

        recent = time.time() < state["hit_until"]
        if state["mask_on"]:
            win.setBackground("#0f6b24" if recent else "#0b4a19")
            txt = "방귀 탐지!" if recent else "마스킹 중"
            lab_state.setText(
                f'<span style="color:#b6ffc4">{txt}</span>')
        elif recent:
            win.setBackground("#0f6b24")
            lab_state.setText('<span style="color:#b6ffc4">방귀 탐지!</span>')
        else:
            win.setBackground("#111318")
            lab_state.setText('<span style="color:#8a90a0">대기 중</span>')

        lab_rx.setText(
            f"수신 {reader.rx/1000:.0f}k   손실 {reader.lost}   "
            f"레벨 {state['level_db']:.0f}dBFS   "
            + (f"마스킹 {state['mask_left']:.1f}s" if state["mask_on"] else "마스킹 --"))

    timer = QtCore.QTimer()
    timer.timeout.connect(update)
    timer.start(66)          # ~15Hz

    def on_quit():
        reader.stop.set()
        if engine is not None:
            engine.stop()
    app.aboutToQuit.connect(on_quit)

    print("창을 닫거나 Ctrl+C 로 종료")
    pg.exec()


if __name__ == "__main__":
    main()
