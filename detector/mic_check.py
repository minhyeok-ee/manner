"""
마이크 하나 시험 (차동 입력 회로 확인용)
=========================================
[왜] 새 차동 입력 회로(MCP6022, 차동 이득 12배)를 채널 하나(J1)에 먼저 붙여 본다. 이 회로로 풀려던 두 문제
     (120 Hz 험, 너무 작은 입력)가 실제로 풀렸는지, 큰 소리에서 잘리지 않는지, 탐지기가 그 채널로 동작하는지를
     한 번에 본다. 펌웨어는 그대로다 (보드는 4채널을 다 보내고, 여기서는 J1 채널만 판정에 쓴다).
     이전 배선의 이득 보정값(array_config.json)은 새 회로에 맞지 않으므로 여기서는 쓰지 않는다.

[0.5초마다 한 줄]
  t | J1 레벨(1초 RMS / 피크, dBFS) | 200~8000Hz 대역 레벨 | 120Hz 험 | 다른 채널 레벨 | 소변·방귀 확률 | 게이트
[끝나면 판정]
  험    조용한 구간의 120 Hz 성분이 대역 잡음 바닥보다 낮은가        (이전 배선: 약 -80 dBFS, 네 채널 공통)
  레벨  소리를 틀었을 때(대역 레벨 상위 10%) -55 dBFS 이상인가       (이전 배선: -72 ~ -83 dBFS)
  잘림  샘플이 최대값에 닿은 적이 없는가
  탐지  소변 / 방귀 세션이 몇 번, 언제 열렸는가
[기록] data/rim/<이름>.wav (보드에서 받은 4채널 원본) + <이름>.csv (줄마다의 값). 같은 이름이 있으면 _2, _3 을 붙인다.
       python mic_check.py --wav data/rim/<이름>.wav 로 같은 분석을 다시 돌릴 수 있다.

실행 (detector 폴더에서):
    python mic_check.py --port COM6                         # J1, Ctrl+C 로 끝
    python mic_check.py --port COM6 --seconds 90 --name diff_j1
    python mic_check.py --wav data/rim/diff_j1.wav          # 녹음 다시 분석 (보드 없이)
권장 순서: 조용히 10초 -> 마이크 앞에서 말하기 / 박수 -> 휴대폰으로 part1.wav (시연 때와 같은 거리) -> 조용히 5초
"""

import os
import csv
import sys
import time
import argparse

import numpy as np

import live_demo as L                    # 시리얼 수신(Reader), 수신율 확인, 원본 기록(Recorder)을 그대로 쓴다
import runtime as R
import paths

HOP_S = 0.5
CLIP = 0.999                             # int16 / 32768 이 이 값 이상이면 최대값에 닿은 것
HUM_HZ = (60.0, 120.0, 180.0)
BAND = (200.0, 8000.0)
TARGET_DB = -55.0                        # 소리를 틀었을 때 대역 레벨 목표
OLD_HUM_DB, OLD_LEVEL = -80.0, "-72 ~ -83"


# ---------------------------------------------------------------- 한 창 분석
def db(v):
    return 20.0 * np.log10(max(float(v), 1e-12))


def analyse(w, fs, ch):
    """w: (채널, 샘플) 1초 창. 고른 채널의 레벨 / 대역 레벨 / 험, 모든 채널의 RMS."""
    w = np.asarray(w, dtype=np.float64)
    ac = w - w.mean(axis=1, keepdims=True)
    rms_all = [db(np.sqrt(np.mean(c ** 2))) for c in ac]
    x = ac[ch]
    n = len(x)
    win = np.hanning(n)
    X = np.fft.rfft(x * win)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    p = (np.abs(X) ** 2) * 2.0 / (n * np.sum(win ** 2))      # 한쪽 스펙트럼, 합 = 평균제곱 (Parseval)
    b = (f >= BAND[0]) & (f <= BAND[1])
    hum = {h: db(np.sqrt(np.sum(p[(f > h - 2.5) & (f < h + 2.5)]))) for h in HUM_HZ}
    return {"rms": rms_all[ch], "rms_all": rms_all, "peak": db(np.max(np.abs(w[ch]))),
            "clip": int(np.sum(np.abs(w[ch]) >= CLIP)), "band": db(np.sqrt(np.sum(p[b]))),
            "hum": hum, "dc": float(w[ch].mean())}


def prob(z):
    return None if z is None else float(1.0 / (1.0 + np.exp(-z)))


# ---------------------------------------------------------------- 출력
def header(nch, ch):
    others = " ".join(f"ch{i}" for i in range(nch) if i != ch)
    return (f"{'t(초)':>6s} {'RMS':>6s} {'피크':>6s} {'대역':>6s} {'험120':>6s} | 다른 채널 RMS ({others}) | "
            f"{'소변':>5s} {'방귀':>5s} 게이트")


def line(t, a, d, ch, names):
    others = " ".join(f"{v:6.1f}" for i, v in enumerate(a["rms_all"]) if i != ch)
    ps = []
    for n in names:
        p = prob(d.logits.get(n)) if d is not None and d.logits else None
        mark = "*" if (d is not None and d.hits.get(n)) else " "
        ps.append(f"{'--':>5s}{mark}" if p is None else f"{p:5.2f}{mark}")
    gate = "--" if d is None else (f"켜짐({L.ko(d.opened_by)})" if d.on else "꺼짐")
    clip = "  잘림!" if a["clip"] else ""
    return (f"{t:6.1f} {a['rms']:6.1f} {a['peak']:6.1f} {a['band']:6.1f} {a['hum'][120.0]:6.1f} | {others} | "
            f"{' '.join(ps)} {gate}{clip}")


def summary(rows, ch, names, fs, src):
    if not rows:
        print("분석한 창이 없습니다.")
        return
    band = np.array([r["a"]["band"] for r in rows])
    hum = np.array([r["a"]["hum"][120.0] for r in rows])
    rms_all = np.array([r["a"]["rms_all"] for r in rows])
    q = band <= np.percentile(band, 20)                      # 가장 조용한 20% 창 = 바닥
    loud = np.percentile(band, 90)
    floor, hum_q = float(np.median(band[q])), float(np.median(hum[q]))
    others_hum = []
    clip = int(sum(r["a"]["clip"] for r in rows))
    peak = max(r["a"]["peak"] for r in rows)
    print("\n" + "=" * 92)
    print(f"요약  ({src}, {len(rows)}창 = {len(rows) * HOP_S:.0f}초, {fs:,.0f}Hz, 판정 채널 ch{ch} = J{ch + 1})")
    print("=" * 92)
    ok_hum = hum_q <= floor - 6.0
    print(f"  험    조용할 때 120 Hz {hum_q:6.1f} dBFS, 대역 잡음 바닥 {floor:6.1f} dBFS  -> "
          + ("통과 (험이 바닥 아래)" if ok_hum else f"남아 있음 (바닥보다 {hum_q - floor:+.1f} dB)")
          + f"   [이전 배선: 약 {OLD_HUM_DB:.0f} dBFS]")
    for h in (60.0, 180.0):
        print(f"        {h:.0f} Hz {float(np.median([r['a']['hum'][h] for r, m in zip(rows, q) if m])):6.1f} dBFS")
    ok_lvl = loud >= TARGET_DB
    print(f"  레벨  소리가 날 때(상위 10%) 대역 {loud:6.1f} dBFS, 바닥 대비 {loud - floor:+.1f} dB  -> "
          + ("통과" if ok_lvl else f"부족 (목표 {TARGET_DB:.0f} 까지 {TARGET_DB - loud:.1f} dB)")
          + f"   [이전 배선: {OLD_LEVEL} dBFS]")
    print(f"  잘림  최대 피크 {peak:6.1f} dBFS, 최대값에 닿은 샘플 {clip}개  -> " + ("통과" if clip == 0 else "잘림 있음 (이득을 낮출 것)"))
    print(f"  직류  ch{ch} 평균 {np.median([r['a']['dc'] for r in rows]):+.4f} (최대값 1 기준)")
    # 소리에 가장 크게 반응한 채널 (J1 이 정말 ch0 인지 확인용)
    swing = np.percentile(rms_all, 90, axis=0) - np.percentile(rms_all, 20, axis=0)
    best = int(np.argmax(swing))
    print("  채널별 변화 (상위10% - 하위20%, dB): " + "  ".join(f"ch{i} {s:+.1f}" for i, s in enumerate(swing)))
    if best != ch and swing[best] > swing[ch] + 6:
        print(f"  [주의] 소리에 가장 크게 반응한 채널은 ch{best} 입니다. 마이크가 J1(ch{ch}) 이 아니라 ch{best} 에 연결된 것일 수 있습니다"
              f" (--jack {best + 1}).")
    # 탐지
    for n in names:
        hits = sum(1 for r in rows if r["d"] is not None and r["d"].hits.get(n))
        print(f"  탐지  [{L.ko(n)}] 임계를 넘은 창 {hits}개")
    sessions, cur = [], None
    for r in rows:
        d = r["d"]
        on = d is not None and d.on
        if on and cur is None:
            cur = [r["t"], r["t"], d.opened_by]
        elif on:
            cur[1] = r["t"]
        elif cur is not None:
            sessions.append(cur)
            cur = None
    if cur is not None:
        sessions.append(cur)
    print(f"  게이트 켜짐 {len(sessions)}회" + ("" if not sessions else ": " + ", ".join(
        f"{a:.1f}~{b:.1f}초({L.ko(by)})" for a, b, by in sessions)))
    print("  (탐지 수치는 이 녹음에 무엇을 틀었는지와 함께 봐야 합니다. 녹음 파일을 보내 주면 시간표와 맞춰 분석합니다.)")


def write_csv(path, rows, names, nch):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "rms_db", "peak_db", "band_db", "hum60_db", "hum120_db", "hum180_db", "clip"]
                   + [f"ch{i}_rms_db" for i in range(nch)]
                   + [f"{n}_prob" for n in names] + [f"{n}_hit" for n in names] + ["gate_on", "opened_by"])
        for r in rows:
            a, d = r["a"], r["d"]
            w.writerow([f"{r['t']:.2f}", f"{a['rms']:.1f}", f"{a['peak']:.1f}", f"{a['band']:.1f}"]
                       + [f"{a['hum'][h]:.1f}" for h in HUM_HZ] + [a["clip"]]
                       + [f"{v:.1f}" for v in a["rms_all"]]
                       + ["" if d is None or not d.logits else f"{prob(d.logits.get(n)):.4f}" for n in names]
                       + [int(bool(d is not None and d.hits.get(n))) for n in names]
                       + [int(bool(d is not None and d.on)), "" if d is None else (d.opened_by or "")])


def free_base(name):
    rec_dir = os.path.join(paths.DATA, "rim")
    os.makedirs(rec_dir, exist_ok=True)
    first = base = os.path.join(rec_dir, name)
    k = 1
    while os.path.exists(base + ".wav") or os.path.exists(base + ".csv"):
        k += 1
        base = f"{first}_{k}"
    return base


# ---------------------------------------------------------------- 실행
def run_file(a, engine, ch, names):
    import soundfile as sf
    x, fs = sf.read(a.wav, always_2d=True, dtype="float32")
    fs = float(a.rate or fs)
    fixed = L.fix_sync_frames(x, scale=1.0 / 32768.0)        # 예전 수신 프로그램이 남긴 끝이 잘린 프레임
    if fixed:
        print(f"[참고] 끝이 잘린 프레임 {fixed}개 (한 채널 = 0x5AA5) 를 앞 프레임 값으로 바꿔 분석합니다")
    x = x.T                                                  # (채널, 샘플). 이득 보정 없이 원본 그대로
    if ch >= x.shape[0]:
        raise SystemExit(f"파일에 채널이 {x.shape[0]}개뿐입니다 (--jack {a.jack} = ch{ch}).")
    print(f"파일: {a.wav}  ({x.shape[0]}채널, {x.shape[1] / fs:.1f}초, {fs:,.0f}Hz)")
    print(header(x.shape[0], ch))
    rows, n = [], int(round(fs))
    t = 1.0
    while int(round(t * fs)) <= x.shape[1]:
        e = int(round(t * fs))
        w = x[:, e - n:e]
        an = analyse(w, fs, ch)
        d = engine.step_audio(w, fs, t)
        rows.append({"t": t, "a": an, "d": d})
        if not a.quiet:
            print(line(t, an, d, ch, names))
        t += HOP_S
    summary(rows, ch, names, fs, os.path.basename(a.wav))
    return rows


def connect(a, ch):
    """보드에 연결해 수신율을 잰다. 반환 (입력원, 기록기 또는 None, 기록 이름 또는 None, 샘플레이트)."""
    nominal = float(R.load_array_config()["fs"])
    src = L.Reader(a.port, a.baud, np.ones(L.NCH, dtype=np.float32), nominal)
    rec = base = None
    if not a.no_record:
        base = free_base(a.name or time.strftime("mic_check_%Y%m%d_%H%M%S"))
        rec = L.Recorder(base + ".wav")
        src.recorder = rec
    src.start()
    print(f"보드 {a.port} 에 연결해 수신율을 잽니다 (약 {L.RATE_SETTLE_S + L.RATE_SPAN_S:.1f}초)...")
    t_wait = time.monotonic()
    while src.rate[0] == "measuring" and time.monotonic() - t_wait < 12.0:
        time.sleep(0.1)
    status, fs, meas = src.rate
    L.OUT.drain(0.5)
    if status == "measuring":
        src.close()
        raise SystemExit(f"12초 동안 데이터를 받지 못했습니다. 포트({a.port})와 보드를 확인하세요. {src.error or ''}")
    if fs is None:
        print(f"[주의] 수신율 {meas:,.0f} 프레임/초가 설정({nominal:,.0f})과 맞지 않습니다. 레벨만 보고 판정 값은 참고만 하세요.")
        fs = float(meas)
    print(f"수신 {fs:,.0f}Hz. 판정 채널 ch{ch} (J{ch + 1})." + (f"  기록: {base}.wav" if rec else ""))
    return src, rec, base, fs


def finish(rows, names, rec, base):
    if base is not None:
        write_csv(base + ".csv", rows, names, L.NCH)
        if rec is not None and rec.error:
            print(f"[기록] WAV 저장 오류: {rec.error}")
        else:
            print(f"\n기록: {base}.wav (4채널 원본), {base}.csv\n  다시 분석: python mic_check.py --wav \"{base}.wav\"")


def run_serial(a, engine, ch, names):
    src, rec, base, fs = connect(a, ch)
    print("Ctrl+C 로 끝냅니다.")
    print(header(L.NCH, ch))
    rows, n = [], int(round(fs))
    t0 = time.monotonic()
    next_t = t0 + HOP_S
    last_rx = src.rx
    try:
        while True:
            time.sleep(max(0.0, next_t - time.monotonic()))
            t = next_t - t0
            next_t += HOP_S
            if a.seconds and t > a.seconds:
                break
            w = src.ring.latest(n)
            if w is None:
                continue
            if src.rx == last_rx:                            # 새 샘플이 안 왔다: 같은 창을 다시 판정하지 않는다
                engine.step_audio(None, fs, t)
                print(f"{t:6.1f}  입력 없음 (보드 연결 확인)")
                continue
            last_rx = src.rx
            an = analyse(w, fs, ch)
            d = engine.step_audio(w, fs, t)
            rows.append({"t": t, "a": an, "d": d})
            if not a.quiet:
                print(line(t, an, d, ch, names), flush=True)
    except KeyboardInterrupt:
        print("\n중단 (Ctrl+C)")
    finally:
        src.close()
        L.OUT.drain(1.0)
        if rec is not None:
            rec.close()
    summary(rows, ch, names, fs, f"시리얼 {a.port}")
    finish(rows, names, rec, base)
    return rows


# ---------------------------------------------------------------- 그래프 화면 (--gui)
SPEC_SMOOTH = 0.6        # 스펙트럼 표시의 지수 평균 (1 = 평균 안 함)
HIST_S = 60.0            # 레벨 / 확률 그래프에 보이는 시간


def spectrum_db(x, fs):
    """1초 창의 한쪽 스펙트럼 (빈마다의 평균제곱, dBFS). 0Hz 는 뺀다 (로그 축)."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    win = np.hanning(len(x))
    X = np.fft.rfft(x * win)
    p = (np.abs(X) ** 2) * 2.0 / (len(x) * np.sum(win ** 2))
    f = np.fft.rfftfreq(len(x), 1.0 / fs)
    return f[1:], 10.0 * np.log10(p[1:] + 1e-20)


def run_gui(a, engine, ch, names):
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore
    from collections import deque

    if a.wav is not None:
        src = L.WavSource(a.wav, gains=None, rate=a.rate, realtime=True)
        fs, rec, base = float(src.fs), None, None
        if ch >= src.nch:
            raise SystemExit(f"파일에 채널이 {src.nch}개뿐입니다 (--jack {a.jack} = ch{ch}).")
        src.start()
        where = f"파일 {os.path.basename(a.wav)}"
    else:
        src, rec, base, fs = connect(a, ch)
        where = f"보드 {a.port}"
    nch = src.nch
    n = int(round(fs))
    thr = {d.name: 1.0 / (1.0 + np.exp(-d.thr_logit)) for d in engine.detectors}
    color = {"urine": (230, 160, 60), "fart": (120, 170, 255)}

    pg.setConfigOptions(antialias=True, background="#111318", foreground="#C9CED6")
    app = pg.mkQApp("마이크 시험")
    win = pg.GraphicsLayoutWidget(show=True, title=f"마이크 시험 - J{ch + 1} ({where})")
    scr = app.primaryScreen().availableGeometry() if app.primaryScreen() is not None else None
    if scr is not None:                                      # 화면보다 큰 창은 잘린다: 화면에 맞춘다
        win.resize(min(1400, int(scr.width() * 0.97)), min(860, int(scr.height() * 0.92)))
        win.move(scr.left() + max(0, (scr.width() - win.width()) // 2), scr.top() + max(0, (scr.height() - win.height()) // 3))
    else:
        win.resize(1400, 860)
    # 상태 줄은 두 칸으로 나눈다 (한 줄로 길게 쓰면 창보다 넓어져 오른쪽 그래프가 잘린다)
    status_l = win.addLabel("", row=0, col=0, size="12pt")
    status_r = win.addLabel("", row=0, col=1, size="12pt")
    win.ci.layout.setColumnStretchFactor(0, 1)
    win.ci.layout.setColumnStretchFactor(1, 1)

    p_wave = win.addPlot(row=1, col=0, title=f"J{ch + 1} 파형 (최근 2초)")
    p_wave.setDownsampling(auto=True, mode="peak")
    p_wave.setClipToView(True)
    p_wave.showGrid(x=True, y=True, alpha=0.2)
    p_wave.setLabel("bottom", "초")
    c_wave = p_wave.plot(pen=pg.mkPen((110, 200, 160), width=1))

    p_spec = win.addPlot(row=1, col=1, title="스펙트럼 (1초 창, dBFS) · 점선 = 60 / 120 / 180 Hz")
    p_spec.setLogMode(x=True, y=False)
    p_spec.setYRange(-150, -20)
    p_spec.showGrid(x=True, y=True, alpha=0.2)
    p_spec.setLabel("bottom", "Hz")
    for h in HUM_HZ:
        p_spec.addItem(pg.InfiniteLine(pos=np.log10(h), angle=90,
                                       pen=pg.mkPen((240, 110, 90), width=1, style=QtCore.Qt.DashLine)))
    c_spec = p_spec.plot(pen=pg.mkPen((200, 205, 215), width=1))

    p_lvl = win.addPlot(row=2, col=0, title="레벨 추이 (dBFS) · 초록 점선 = 목표 -55, 회색 점선 = 예전 배선의 험 -80")
    p_lvl.setYRange(-110, 0)
    p_lvl.showGrid(x=True, y=True, alpha=0.2)
    p_lvl.setLabel("bottom", "초")
    p_lvl.addLegend(offset=(10, 10))
    p_lvl.addItem(pg.InfiniteLine(pos=TARGET_DB, angle=0, pen=pg.mkPen((90, 200, 120), width=1, style=QtCore.Qt.DashLine)))
    p_lvl.addItem(pg.InfiniteLine(pos=OLD_HUM_DB, angle=0, pen=pg.mkPen((140, 140, 140), width=1, style=QtCore.Qt.DotLine)))
    c_rms = p_lvl.plot(pen=pg.mkPen((110, 200, 160), width=2), name="RMS")
    c_band = p_lvl.plot(pen=pg.mkPen((230, 200, 90), width=2), name="200~8000Hz")
    c_hum = p_lvl.plot(pen=pg.mkPen((240, 110, 90), width=2), name="험 120Hz")
    c_oth = [p_lvl.plot(pen=pg.mkPen((90, 95, 110), width=1)) for i in range(nch) if i != ch]

    p_prob = win.addPlot(row=2, col=1, title="탐지 확률 · 점선 = 임계값, 회색 칸 = 게이트(마스킹) 켜짐")
    p_prob.setYRange(-0.02, 1.05)
    p_prob.showGrid(x=True, y=True, alpha=0.2)
    p_prob.setLabel("bottom", "초")
    p_prob.addLegend(offset=(10, 10))
    c_gate = p_prob.plot(pen=None, fillLevel=0, brush=pg.mkBrush(120, 125, 140, 70), stepMode="center")
    c_prob = {}
    for d in engine.detectors:
        col = color.get(d.name, (200, 200, 200))
        p_prob.addItem(pg.InfiniteLine(pos=thr[d.name], angle=0, pen=pg.mkPen(col, width=1, style=QtCore.Qt.DashLine)))
        c_prob[d.name] = p_prob.plot(pen=pg.mkPen(col, width=2), name=L.ko(d.name))

    rows = []
    hist = deque()                                           # (t, rms, band, hum, [다른 채널], {이름: 확률}, 켜짐)
    st = {"spec": None, "t0": time.monotonic(), "next": HOP_S, "last_rx": src.rx, "rx_t": time.monotonic(),
          "clip": 0, "msg": ""}

    def judge(t):
        w = src.ring.latest(n)
        if w is None:
            st["msg"] = "입력 채우는 중"
            return
        if src.rx == st["last_rx"]:
            if time.monotonic() - st["rx_t"] < HOP_S:
                return                                       # 화면이 잠깐 밀려 연달아 부른 것: 멈춘 게 아니다
            engine.step_audio(None, fs, t)
            st["msg"] = "입력 없음 (보드 연결 / 파일 끝)"
            return
        st["last_rx"], st["rx_t"] = src.rx, time.monotonic()
        an = analyse(w, fs, ch)
        d = engine.step_audio(w, fs, t)
        rows.append({"t": t, "a": an, "d": d})
        st["clip"] += an["clip"]
        probs = {k: (prob(d.logits.get(k)) if d.logits else None) for k in thr}
        hist.append((t, an["rms"], an["band"], an["hum"][120.0],
                     [v for i, v in enumerate(an["rms_all"]) if i != ch], probs, bool(d.on)))
        while hist and hist[0][0] < t - HIST_S:
            hist.popleft()
        gate = f"켜짐 ({L.ko(d.opened_by)})" if d.on else "꺼짐"
        ps = "  ".join(f"{L.ko(k)} {'--' if v is None else f'{v:.2f}'}" for k, v in probs.items())
        st["msg"] = (f"RMS {an['rms']:.1f}  피크 {an['peak']:.1f}  대역 {an['band']:.1f}  험120 {an['hum'][120.0]:.1f} dBFS")
        st["msg2"] = f"{ps}  |  게이트 {gate}  |  잘림 {st['clip']}"

    def refresh():
        t = time.monotonic() - st["t0"]
        if a.seconds and t > a.seconds:
            app.quit()
            return
        if a.wav is None and src.rate[0] == "measuring":
            status_l.setText("수신율 재는 중...")
            return
        late = t - st["next"]
        if late >= HOP_S:                                    # 밀렸다: 최신 창은 하나뿐이라 한 번만 본다
            st["next"] += int(late // HOP_S) * HOP_S
        if t >= st["next"]:                                  # 0.5초마다 판정
            judge(st["next"])
            st["next"] += HOP_S
        w = src.ring.latest(min(2 * n, src.ring.n))
        if w is not None:
            y = w[ch]
            c_wave.setData(np.arange(len(y)) / fs - len(y) / fs, y)
            f, s = spectrum_db(y[-n:], fs)
            st["spec"] = s if st["spec"] is None else SPEC_SMOOTH * s + (1 - SPEC_SMOOTH) * st["spec"]
            c_spec.setData(f, st["spec"])
        if hist:
            ht = np.array([h[0] for h in hist])
            c_rms.setData(ht, [h[1] for h in hist])
            c_band.setData(ht, [h[2] for h in hist])
            c_hum.setData(ht, [h[3] for h in hist])
            for i, c in enumerate(c_oth):
                c.setData(ht, [h[4][i] for h in hist])
            for k, c in c_prob.items():
                c.setData(ht, [np.nan if h[5][k] is None else h[5][k] for h in hist])
            edges = np.r_[ht, ht[-1] + HOP_S]
            c_gate.setData(edges, [1.0 if h[6] else 0.0 for h in hist])
        rate = ""
        if a.wav is None:
            frac = src.lost / max(1, src.rx + src.lost)
            rate = f"  |  수신 {src.rate_latest or fs:,.0f}Hz, 손실 {src.lost} ({frac:.1%}), 잘린 {getattr(src, 'corrupt', 0)}"
            if frac > 0.005:
                rate = f"  |  <span style='color:#ff6060'><b>프레임 손실 {frac:.1%} - 기록이 끊깁니다</b></span>"
        status_l.setText(f"<b>J{ch + 1}</b>  {st['msg']}")
        status_r.setText(f"{st.get('msg2', '')}{rate}")

    timer = QtCore.QTimer()
    timer.timeout.connect(refresh)
    timer.start(100)
    print("창을 닫으면 끝나고 요약이 나옵니다.")
    try:
        pg.exec()
    finally:
        timer.stop()
        src.close()
        L.OUT.drain(1.0)
        if rec is not None:
            rec.close()
    summary(rows, ch, names, fs, where)
    finish(rows, names, rec, base)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="마이크 하나 시험: 차동 입력 회로의 험 / 레벨 / 잘림 / 탐지 확인")
    ap.add_argument("--port", default="COM6")
    ap.add_argument("--baud", type=int, default=2000000)
    ap.add_argument("--jack", type=int, default=1, choices=(1, 2, 3, 4), help="마이크를 꽂은 입력 (J1 = ch0, 기본 1)")
    ap.add_argument("--seconds", type=float, default=None, help="이 시간 뒤 끝냄 (기본: Ctrl+C 까지)")
    ap.add_argument("--name", default=None, help="기록 이름 (data/rim/<이름>.wav, .csv)")
    ap.add_argument("--no-record", action="store_true", help="기록하지 않음")
    ap.add_argument("--wav", default=None, help="보드 대신 녹음 파일을 분석")
    ap.add_argument("--rate", type=float, default=None, help="--wav 의 샘플레이트를 헤더 대신 이 값으로")
    ap.add_argument("--quiet", action="store_true", help="줄마다 찍지 않고 요약만")
    ap.add_argument("--gui", action="store_true",
                    help="그래프 화면: 파형, 스펙트럼(험), 레벨 추이, 탐지 확률. --wav 와 쓰면 녹음을 실제 속도로 재생하며 보여 준다")
    a = ap.parse_args(argv)

    ch = a.jack - 1
    if a.wav is None:
        try:
            import serial  # noqa: F401
        except ImportError as e:
            print(f"보드 연결에 필요한 pyserial 이 없습니다 ({e}).\n  설치: {L.pip_hint('pyserial')}")
            return 2
    # 마이크가 하나뿐이라 '가장 큰 채널'을 쓰면 연결 안 된 입력의 잡음을 고를 수 있다: 판정 채널을 고정한다
    cfg = R.load_config().replace(classifier_input=f"ch{ch}")
    engine = R.DecisionEngine(cfg)
    names = [d.name for d in engine.detectors]
    if a.gui:
        try:
            import pyqtgraph  # noqa: F401
        except ImportError as e:
            print(f"그래프 화면에 필요한 패키지가 없습니다 ({e}).\n  설치: {L.pip_hint('pyqtgraph', 'PyQt5')}")
            return 2
    engine.warmup()
    if a.gui:
        run_gui(a, engine, ch, names)
    elif a.wav is not None:
        run_file(a, engine, ch, names)
    else:
        run_serial(a, engine, ch, names)
    return 0


if __name__ == "__main__":
    sys.exit(main())
