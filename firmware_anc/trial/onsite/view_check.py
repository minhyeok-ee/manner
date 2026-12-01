"""통합 화면(--record)이나 view_record.py 가 남긴 기록(VIEW_*)을 읽는다 (파일만. 포트를 열지 않는다).
 1) 재생마다: 찾은 때 / 물소리 / 상쇄 / 끝 / 꼬리,  2) J2 의 저역이 몇 dB 줄었나 (평균 파형과 견줌: 상쇄 전 구간이 눈금).
 python view_check.py <VIEW 폴더> [B_template_spk.npz]
 폴더와 파일은 경로로 주거나, firmware_anc\\trial 아래의 이름만 준다 (VIEW_20261124_211604)."""
import sys

import numpy as np
from scipy import signal

import onsite_common as O

O.block_port()
TRIAL = O.TRIAL
sys.path.insert(0, str(TRIAL / "host"))
import known_link as K          # noqa: E402

if len(sys.argv) < 2:
    raise SystemExit(__doc__)
folder = O.view_folder(sys.argv[1])
template_file = O.trial_file(sys.argv[2]) if len(sys.argv) > 2 else TRIAL / "B_template_spk.npz"
FS, VIEW, ROW = K.NATIVE_FS, K.VIEW_FS, K.ROW_RATE
LOW = [(160.0, 250.0), (250.0, 350.0), (350.0, 500.0), (500.0, 700.0), (160.0, 700.0)]

# ---- 가르기
data = (folder / "raw.bin").read_bytes()
frames, seqs, lines, i, n = bytearray(), [], [], 0, len(data)
while i < n:
    if data[i] == 0xA5:
        if n - i < 12:
            break
        seqs.append(data[i + 2] | (data[i + 3] << 8))
        frames += data[i + 4:i + 12]
        i += 12
        continue
    j = data.find(b"\n", i)
    if j < 0:
        break
    text = data[i:j].decode("ascii", "replace").strip()
    if text:
        lines.append((len(seqs), text))
    i = j + 1
pcm = np.frombuffer(bytes(frames), dtype="<i2").reshape(-1, 4).astype(np.float64)
seqs = np.array(seqs, dtype=np.int64)
jumps = int(np.sum((np.diff(seqs) & 0xFFFF) != 1))
print(f"{folder.name}: 프레임 {len(pcm)} ({len(pcm) / VIEW:.1f}초) · 번호가 끊긴 곳 {jumps} · 글줄 {len(lines)}")

sd = []
for fc, text in lines:
    p = K.parse(text)
    if p is None:
        print("  읽지 못한 줄:", text[:70])
        continue
    if p["tag"] in ("ERR", "AUDIO_FAULT"):
        print(f"  [{p['tag']}] {text[:90]}")
    if p["tag"] == "SD1" and p.get("known"):
        s_next = (int(seqs[0]) + fc) & 0xFFFF
        d = (s_next - K.seq_of_frame(p["rx"])) & 0xFFFF
        if d > 0x10000 - K.MAP_BACK:
            d -= 0x10000
        p["n"] = fc - d                      # 그 줄이 말하는 프레임이 든 스트림 샘플
        sd.append(p)
print(f"SD1 {len(sd)}줄 · irq_max_us 최대 {max(s['irq_max_us'] for s in sd)} · log_drops {sd[-1]['log_drops']} · fault {sum(s['fault'] for s in sd)}")

# ---- 재생마다
plays, cur, prev = [], None, None
for s in sd:
    key = (s["lock"], s["gate"], s["mask_on"], s["stage"])
    old = prev or (False, False, False, 0)
    if s["lock"] and not old[0]:
        cur = dict(lock=s["n"], row=s["index"], stages=[], pts=[], confs=[])
        plays.append(cur)
    if cur is not None:
        if s["stage"] not in cur["stages"]:
            cur["stages"].append(s["stage"])
        if s["lock"]:
            cur["pts"].append((s["n"], s["index"]))
            cur["confs"].append(s["conf"])
            cur["last_locked"] = s["n"]
        if s["mask_on"] and not old[2]:
            cur.setdefault("mask_on", s["n"])
        if s["gate"] and not old[1]:
            cur.setdefault("gate_on", s["n"])
            cur["proj"] = s["proj"]
        if not s["gate"] and old[1]:
            cur["gate_off"] = s["n"]
        if not s["lock"] and old[0]:
            cur["unlock"] = s["n"]
        if not s["mask_on"] and old[2]:
            cur["mask_off"] = s["n"]
        cur["peak"] = max(cur.get("peak", 0), s["peak_max"])
    prev = key
sec = lambda v: v / VIEW          # noqa: E731
print(f"\n찾은 횟수 {len(plays)}")
for k, p in enumerate(plays, 1):
    g = lambda name: f"{sec(p[name]):.2f}초" if name in p else "(기록이 끝날 때까지 없음)"      # noqa: E731
    d = lambda a, b: f"{sec(p[b] - p[a]):+.2f}초" if a in p and b in p else "-"      # noqa: E731
    print(f" 재생 {k}: 찾음 {g('lock')} (음원의 {p['row'] / ROW:.2f}초 자리) · 물소리 켜짐 {d('lock', 'mask_on')} · "
          f"상쇄 켜짐 {d('lock', 'gate_on')} (proj {p.get('proj', 0):.3f}) · 단계 {p['stages']}")
    print(f"         끝 {g('unlock')} (마지막 자리 음원 {p['pts'][-1][1] / ROW:.2f}초) · 상쇄 꺼짐 {d('unlock', 'gate_off')} · "
          f"물소리 꺼짐 {d('unlock', 'mask_off')} · conf 중앙 {np.median(p['confs']):.2f} / 최소 {min(p['confs']):.2f} · 출력 최대 {p.get('peak', 0)}")

# ---- 줄어든 dB: 평균 파형(J2)과 견줌
with np.load(template_file, allow_pickle=False) as z:
    template = np.asarray(z["template"], dtype=np.float64)
table = np.frombuffer((TRIAL / "B_takes700.pcm").read_bytes(), dtype="<i2").reshape(-1, 4)[:, 0].astype(np.float64)
c = signal.fftconvolve(template[3], table[::-1], mode="full")
shift = int(np.argmax(c)) - (len(table) - 1)          # table[k] ~ template[3][k + shift]
print(f"\n평균 파형과 견줌 · 표의 행 k = 평균 파형의 {shift:+d}번째부터")


def band(x, lo, hi, fs):
    sos = signal.butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")


def db(a, b):
    return 20 * np.log10(a / b) if a > 0 and b > 0 else float("nan")


j2 = pcm[:, 1] - pcm[:, 1].mean()
j4 = pcm[:, 3] - pcm[:, 3].mean()
got = {b: band(j2, b[0], b[1], VIEW) for b in LOW}
got4 = {b: band(j4, b[0], b[1], VIEW) for b in LOW}
exp = {b: band(template[1], b[0], b[1], ROW) for b in LOW}
exp4 = {b: band(template[3], b[0], b[1], ROW) for b in LOW}
for k, p in enumerate(plays, 1):
    pts = np.array(p["pts"], dtype=np.float64)
    if "gate_on" not in p or len(pts) < 4:
        print(f" 재생 {k}: 상쇄가 열리지 않았다")
        continue
    row_at = lambda m: np.interp(m, pts[:, 0], pts[:, 1])      # noqa: E731
    end = p.get("gate_off", p.get("unlock", p["last_locked"]))
    spans = dict(before=(p["lock"] + int(0.3 * VIEW), p["gate_on"] - int(0.15 * VIEW)),
                 inside=(p["gate_on"] + int(0.5 * VIEW), end - int(0.25 * VIEW)))
    print(f" 재생 {k}: 상쇄 전 {sec(spans['before'][1] - spans['before'][0]):.1f}초 · 상쇄 중 {sec(spans['inside'][1] - spans['inside'][0]):.1f}초")
    print("   대역(Hz)     상쇄 전: 평균 파형 / 실제 (차이)      상쇄 중: 평균 파형 / 실제 (차이)     → J2 줄어든 dB   |  J4 (줄이려는 자리가 아니다)")
    for b in LOW:
        out = []
        for mic, g_, e_ in ((2, got, exp), (4, got4, exp4)):
            ds = []
            for name in ("before", "inside"):
                a, z_ = spans[name]
                r0, r1 = int(round(row_at(a))) + shift, int(round(row_at(z_))) + shift
                r0, r1 = max(r0, 0), min(r1, template.shape[1])
                ds.append((rms(e_[b][r0:r1]), rms(g_[b][a:z_])))
            out.append(ds)
        (xb, eb), (xi, ei) = out[0]
        (xb4, eb4), (xi4, ei4) = out[1]
        print(f"   {b[0]:4.0f}~{b[1]:4.0f}     {xb:7.1f} / {eb:7.1f} ({db(xb, eb):+5.1f})          {xi:7.1f} / {ei:7.1f} ({db(xi, ei):+5.1f})        →  {db(xi, ei) - db(xb, eb):+5.1f}"
              f"          |  {db(xi4, ei4) - db(xb4, eb4):+5.1f}")

# ---- 물소리의 크기 (2~8 kHz, J2): 재생 전 조용할 때 / 물소리가 날 때 / 꼬리
hi = band(j2, 2000.0, 8000.0, VIEW)
lo_all = band(j2, 160.0, 700.0, VIEW)
if plays:
    p = plays[0]
    quiet = (max(0, p["lock"] - int(3.0 * VIEW)), p["lock"] - int(1.2 * VIEW))
    print(f"\nJ2 의 2~8 kHz RMS: 재생 전 {rms(hi[quiet[0]:quiet[1]]):.1f}", end="")
    for k, p in enumerate(plays, 1):
        if "mask_on" in p:
            a = p["mask_on"] + int(0.5 * VIEW)
            z_ = p.get("unlock", p["last_locked"])
            print(f" · 재생 {k} 동안 {rms(hi[a:z_]):.1f}", end="")
            if "unlock" in p and "mask_off" in p:
                t0, t1 = p["unlock"] + int(0.3 * VIEW), p["mask_off"] - int(0.35 * VIEW)
                print(f" · 꼬리({sec(t1 - t0):.1f}초) {rms(hi[t0:t1]):.1f} (저역 160~700 은 {rms(lo_all[t0:t1]):.1f})", end="")
    print()
