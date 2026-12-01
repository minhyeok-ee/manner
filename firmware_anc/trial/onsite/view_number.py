"""보드에서 받은 기록(VIEW_*)에서 화면이 내는 '줄어든 dB' 를 Qt 없이 다시 셈하고, 리드의 값(view_check.py: 상쇄 전 구간을
눈금으로 쓴 값)과 왜 다른지 본다. 파일만 읽는다 (포트를 열지 않는다). detector\\demo_scope.py 의 Scope + BoardFollower 를
화면처럼 100 ms 씩 돌린다.
    python view_number.py [VIEW 폴더] [셈의 이름]
    (폴더는 경로로 주거나, firmware_anc\\trial 아래의 이름만 준다. 주지 않으면 VIEW_20261124_211604)
"""
import sys

import numpy as np
from scipy import signal

import onsite_common as O

O.block_port()
# python demo_scope.py 로 돌릴 때처럼 detector 가 맨 앞이다. 보드 준비 쪽(known_link)은 trial\host 의 것을 쓴다
sys.path.insert(0, str(O.DETECTOR))
if str(O.HOST) not in sys.path:
    sys.path.append(str(O.HOST))
import known_link as K          # noqa: E402
import demo_scope as D          # noqa: E402

FOLDER = O.view_folder(sys.argv[1] if len(sys.argv) > 1 else "VIEW_20261124_211604")
NATIVE_FS = 52083
VIEW, RATE = NATIVE_FS / 2.0, NATIVE_FS / 4.0
TICK = 2604
BANDS = [(160.0, 250.0), (250.0, 350.0), (350.0, 500.0), (500.0, 700.0), (160.0, 700.0)]
LEAD = {"VIEW_20261124_211604": [{(250.0, 350.0): 1.6, (350.0, 500.0): 3.4, (500.0, 700.0): 6.2, (160.0, 700.0): 4.1},
                                 {(250.0, 350.0): 2.8, (350.0, 500.0): 3.3, (500.0, 700.0): 6.1, (160.0, 700.0): 3.3}]}


def demux(data):
    """-> (pcm (n, 4) int16, [(그 앞에 받은 프레임 수, 글줄, 그때의 이어 붙인 번호)])."""
    D_ = D.replay_index(data)
    starts, firsts, frames, end, _ = D_
    a = np.frombuffer(data, dtype=np.uint8)
    pcm = np.empty((frames, 4), dtype="<i2")
    seq = np.empty(frames, dtype=np.int64)
    lines = []
    at = 0
    for r in range(len(starts)):
        count = (int(firsts[r + 1]) if r + 1 < len(starts) else frames) - int(firsts[r])
        text = data[at:int(starts[r])]
        block = a[int(starts[r]):int(starts[r]) + 12 * count].reshape(count, 12)
        f0 = int(firsts[r])
        pcm[f0:f0 + count] = block[:, 4:].copy().view("<i2").reshape(-1, 4)
        seq[f0:f0 + count] = block[:, 2].astype(np.int64) | (block[:, 3].astype(np.int64) << 8)
        for raw in text.split(b"\n"):
            if raw.strip():
                lines.append((f0, raw.decode("ascii", "replace").strip()))
        at = int(starts[r]) + 12 * count
    for raw in data[at:end].split(b"\n"):
        if raw.strip():
            lines.append((frames, raw.decode("ascii", "replace").strip()))
    jumps = int(np.sum((np.diff(seq) & 0xFFFF) != 1))
    no = int(seq[0]) + np.concatenate([[0], np.cumsum(np.diff(seq) & 0xFFFF)])     # 이어 붙인 번호 (MuxReader 와 같은 셈)
    return pcm, seq, no, lines, jumps


def main():
    data = (FOLDER / "raw.bin").read_bytes()
    pcm, seq, no, lines, jumps = demux(data)
    n = len(pcm)
    known = D.KnownB.from_template(D.TEMPLATE, 700.0, 1)
    print(f"[{FOLDER.name}] 프레임 {n:,} ({n / VIEW:.1f}초) · 번호가 끊긴 곳 {jumps} · 글줄 {len(lines)} · 평균 파형 {known.source}")
    scope = D.Scope(known, VIEW)
    scope.pc_fit = False
    scope.rule = sys.argv[2] if len(sys.argv) > 2 else D.NUMBER_RULE
    print(f"줄어든 dB 의 셈: {scope.rule}")
    board = D.BoardFollower(K, scope, VIEW)
    half = pcm.T.astype(np.float32) / 32768.0
    rows, li, total = [], 0, 0
    pos_all = np.full(n // 2 + 8, np.nan)           # 13 kHz 샘플마다 PC 가 맞춘 재생 위치
    while total < n:
        new = min(TICK, n - total)
        got = []
        while li < len(lines) and lines[li][0] <= total + new:
            fc, text = lines[li]
            li += 1
            got.append((fc / VIEW, text, fc, None if fc == 0 else int(no[fc - 1])))
        now = (total + new) / VIEW
        # 글줄은 그 앞의 프레임까지 받은 뒤에 넘어온다: 화면처럼 이번 틱의 줄을 먼저 먹이고 프레임을 넣는다
        events = board.feed(got, 1, now)
        before = scope.total
        scope.push(half[:, total:total + new])
        m_new = scope.total - before
        if m_new:
            pos_all[before:scope.total] = scope.pos[-m_new:]
        total += new
        m = board.measure(now, total)
        raw = None if (m["view"] is None or m["view"][5] is None) else m["view"][5]
        rows.append(dict(t=now, lock=board.locked, gate=board.gate, mask=board.masking, phase=board.phase, agree=m["agree"],
                         number=None if m["number"] is None else m["number"][0], g=m["g"],
                         raw=None if raw is None else raw[0], raw_g=None if m["view"] is None else m["view"][4],
                         levels=None if raw is None else (raw[1], raw[2]), conf=board.state.conf, proj=board.state.proj,
                         index=board.state.index, events=[e for e, _ in events], pc=scope.tracker.locked, r=scope.tracker.r))
    s = board.state
    print(f"보드 상태 줄 {s.lines} · 찾은 횟수 {s.plays} · 번호 맞춤 {s.anchors}번")
    # 재생마다
    plays, cur = [], None
    for r in rows:
        if "lock" in r["events"]:
            cur = dict(lock=r["t"], index=r["index"])
            plays.append(cur)
        if cur is not None:
            for name in ("gate_on", "gate_off", "unlock", "mask_on", "mask_off"):
                if name in r["events"]:
                    cur.setdefault(name, r["t"])
    lead = LEAD.get(FOLDER.name, [])
    # 대역별: 화면의 셈(g = J4 비율)과, 리드의 셈(상쇄 전 구간을 눈금으로) 을 같은 재생 위치로
    mic = scope_series(pcm[:, 1])
    ref = scope_series(pcm[:, 3])
    m13 = len(mic)
    pos = pos_all[:m13]
    e2, ok2 = known.read(known.t_mic, pos)
    e4, _ = known.read(known.t_ref, pos)

    def band(x, lo, hi):
        sos = signal.butter(4, [lo, hi], btype="bandpass", fs=RATE, output="sos")
        return signal.sosfiltfilt(sos, x)

    for k, p in enumerate(plays, 1):
        end = p.get("gate_off", rows[-1]["t"])
        inside = [r for r in rows if r["number"] is not None and p["gate_on"] <= r["t"] <= end + 0.3]
        pre = [r for r in rows if r["raw"] is not None and not r["gate"] and r["lock"] and p["lock"] <= r["t"] < p["gate_on"]]
        v = np.array([r["number"] for r in inside])
        g = np.array([r["g"] for r in inside])
        b = np.array([r["raw"] for r in pre])
        gb = np.array([r["raw_g"] for r in pre if r["raw_g"] is not None])
        conf = np.array([r["conf"] for r in rows if r["lock"] and p["lock"] <= r["t"] <= end])
        lv = np.array([r["levels"] for r in inside])
        print(f"\n재생 {k}: 찾음 {p['lock']:.2f}초 (음원 {p['index'] / RATE:.2f}초 자리) · 상쇄 {p['gate_on']:.2f}~{end:.2f}초 · conf 중앙 {np.median(conf):.2f}")
        print(f"  화면의 값 (상쇄 중, {len(v)}번): 중앙 {np.median(v):+.2f} dB · 5~95% {np.percentile(v, 5):+.2f}~{np.percentile(v, 95):+.2f}"
              f" · g 중앙 {np.median(g):.3f} · 없을 때 {np.median(lv[:, 0]):.1f} → 지금 {np.median(lv[:, 1]):.1f} dBFS")
        if len(b):
            print(f"  같은 셈을 상쇄 전(찾음~상쇄, 물소리만 나는 동안)에 하면 ({len(b)}번): 중앙 {np.median(b):+.2f} dB"
                  f" ({b.min():+.2f}~{b.max():+.2f}) · g 중앙 {np.median(gb):.3f}   <- 0 이어야 하는 값")
            print(f"  화면의 값 - 상쇄 전의 값 = {np.median(v) - np.median(b):+.2f} dB" +
                  (f"   (리드: {lead[k - 1][(160.0, 700.0)]:+.1f})" if k <= len(lead) else ""))
        # 대역별 (13 kHz 샘플로): 상쇄 전 / 상쇄 중 구간
        a0, a1 = int((p["lock"] + 0.3) * RATE), int((p["gate_on"] - 0.15) * RATE)
        c0, c1 = int((p["gate_on"] + 0.5) * RATE), int((end - 0.25) * RATE)
        print("  대역(Hz)    상쇄 전: J2 실제/평균파형  J4 실제/평균파형 | 상쇄 중: J2 실제/평균파형  J4 실제/평균파형 |"
              " 눈금을 상쇄 전으로(리드의 셈)  J4 로(화면의 셈)  리드")
        for lo, hi in BANDS:
            x2, y2, x4, y4 = band(e2, lo, hi), band(mic, lo, hi), band(e4, lo, hi), band(ref, lo, hi)
            out = []
            for u0, u1 in ((a0, a1), (c0, c1)):
                sel = ok2[u0:u1]
                rms = lambda z: float(np.sqrt(np.mean(z[u0:u1][sel] ** 2)))     # noqa: E731
                out.append((20 * np.log10(rms(y2) / rms(x2)), 20 * np.log10(rms(y4) / rms(x4)), rms(y2), rms(x2)))
            (b2, b4, by, bx), (i2, i4, iy, ix) = out
            cal, scr = b2 - i2, i4 - i2
            lead_v = lead[k - 1].get((lo, hi)) if k <= len(lead) else None
            print(f"  {lo:4.0f}~{hi:4.0f}      {b2:+6.2f} dB          {b4:+6.2f} dB     |      {i2:+6.2f} dB          {i4:+6.2f} dB     |"
                  f"        {cal:+5.2f}                 {scr:+5.2f}        {'' if lead_v is None else f'{lead_v:+.1f}'}")
        print(f"  J2 의 160~700 Hz RMS: 상쇄 전 실제 {by:.1f} (평균 파형 {bx:.1f}) · 상쇄 중 실제 {iy:.1f} (평균 파형 {ix:.1f})")
    return 0


def scope_series(x):
    """화면용 스트림의 한 채널(26 kHz) -> Scope 가 간직하는 13 kHz (두 샘플 평균)."""
    m = len(x) // 2
    return x[:2 * m].astype(np.float64).reshape(m, 2).mean(axis=1)


if __name__ == "__main__":
    sys.exit(main())
