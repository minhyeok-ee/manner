"""--listen 기록 하나에서 저역(700 Hz 아래)이 몇 dB 줄었나를 두 가지로 본다 (파일만 읽는다. 포트를 열지 않는다).
 (1) 기록 안에서: J2 에 잡힌 소리에서 '스피커가 낸 몫'(command 열 * 잰 스피커 경로)을 빼면 상쇄가 없었을 때의 소리다.
 (2) 평균 파형과: 같은 음원 시각의 평균 파형(J2)과 견준다. 상쇄 전 구간의 차이가 이 방법의 눈금 오차다.
 python listen_check.py [듣기 폴더] [speaker_path.npz] [B_template_spk.npz]
 (경로로 주거나, firmware_anc\\trial 아래의 이름만 준다: TAKES_20261124_180018)
 주지 않으면: 폴더 = trial 에서 listen.trace 가 든 가장 최근의 TAKES_*,
            스피커 경로 = 그 기록이 적어 둔 시각의 trial\\takes\\speaker_path_<시각>.npz (없으면 trial\\speaker_path.npz),
            평균 파형 = 그 폴더의 B_takes700.json 이 적어 둔 것 (없으면 B_template_spk.npz).
 2026-11-24 에 쓰던 listen_check2.py 를 옮긴 것이다."""
import json
import sys

import onsite_common as O       # numba 보다 먼저 (캐시 자리)

import numpy as np              # noqa: E402
from scipy import signal        # noqa: E402

O.block_port()
TRIAL = O.TRIAL
sys.path.insert(0, str(TRIAL / "host"))
import compare_hybrid as C                      # noqa: E402
from compare_known_capture import source_phase  # noqa: E402
import sim_board as B                           # noqa: E402

RATE = C.RATE
LOW = [(160.0, 250.0), (250.0, 350.0), (350.0, 500.0), (500.0, 700.0), (160.0, 700.0)]


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


args = sys.argv[1:]
if args:
    folder = O.view_folder(args[0])
else:
    found = sorted(p.parent for p in TRIAL.glob("TAKES_*/listen.trace"))
    if not found:
        raise SystemExit("firmware_anc\\trial 에 listen.trace 가 든 TAKES_* 폴더가 없다")
    folder = found[-1]
if len(args) > 1:
    speaker_file = O.trial_file(args[1], "takes")
else:
    speaker_file = TRIAL / "takes" / f"speaker_path_{_json(folder / 'listen.trace.json').get('speaker_path_stamp')}.npz"
    if not speaker_file.is_file():
        speaker_file = TRIAL / "speaker_path.npz"
if len(args) > 2:
    template_file = O.trial_file(args[2])
else:
    template_file = TRIAL / _json(folder / "B_takes700.json").get("takes", {}).get("template", "B_template_spk.npz")
if len(args) < 3:
    print(f"읽는 것: {folder.name} · 스피커 경로 {speaker_file.name} · 평균 파형 {template_file.name}")


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")


def db(a, b):
    return 20 * np.log10(a / b) if a > 0 and b > 0 else float("nan")


meta, rows, masked = C.read_hybrid_trace(folder / "listen.trace")
phase, repairs = source_phase(rows["index"], RATE)
locked = phase >= 0
idx = np.flatnonzero(locked)
times = np.interp(np.arange(len(rows)), idx, phase[idx] / RATE, left=np.nan, right=np.nan)
error, ref, command = (rows[k].astype(np.float64) for k in ("error", "reference", "command"))
driven = command != 0
first, last = np.flatnonzero(driven & locked)[[0, -1]]
lock0 = times[idx[0]]
print(f"따라간 시간 {locked.sum() / RATE:.1f}초 (음원 {lock0:.2f}초부터) · 상쇄 출력 {driven.sum() / RATE:.1f}초 (음원 {times[first]:.2f}~{times[last]:.2f}초) · "
      f"출력 최대 {int(np.max(np.abs(command)))} · 마스킹이 켜진 행 {masked.sum() / RATE:.1f}초 · 고친 행 {meta.get('gate_repairs', 0)} / 시각 {len(repairs)}")

speaker = B.load_speaker(speaker_file)
h_ref, h_err = B.speaker_impulses(speaker)
n = len(command)
s_err = signal.fftconvolve(command, h_err)[:n]
s_ref = signal.fftconvolve(command, h_ref)[:n]
inside = np.zeros(n, dtype=bool)
inside[first + int(0.3 * RATE): last - int(0.1 * RATE)] = True
inside &= locked
before = locked & ~driven
before[first:] = False
before[:idx[0] + int(0.2 * RATE)] = False

print(f"\n(1) 기록 안에서 · 상쇄가 나간 {inside.sum() / RATE:.1f}초")
print("   대역(Hz)      J2: 상쇄 없었을 때   실제   줄어든 dB   2초씩            |  J4 (줄이려는 자리가 아니다)")
edges = np.arange(np.ceil(times[first] + 0.3), times[last], 2.0)
for lo, hi in LOW:
    p, e = C.band(error - s_err, lo, hi), C.band(error, lo, hi)
    pr, er = C.band(ref - s_ref, lo, hi), C.band(ref, lo, hi)
    parts = []
    for a in edges:
        m = inside & (times >= a) & (times < a + 2.0)
        if m.sum() > 0.8 * RATE:
            parts.append(db(rms(p[m]), rms(e[m])))
    print(f"   {lo:4.0f}~{hi:4.0f}     {rms(p[inside]):10.1f}  {rms(e[inside]):7.1f}   {db(rms(p[inside]), rms(e[inside])):+6.1f}     "
          + " ".join(f"{v:+5.1f}" for v in parts) + f"   |  {db(rms(pr[inside]), rms(er[inside])):+5.1f}")

# (2) 평균 파형과 견줌
with np.load(template_file, allow_pickle=False) as z:
    template = np.asarray(z["template"], dtype=np.float64)
table = np.frombuffer((folder / "B_takes700.pcm").read_bytes(), dtype="<i2").reshape(-1, 4)[:, 0].astype(np.float64)
tj4 = template[3]
c = signal.fftconvolve(tj4, table[::-1], mode="full")
shift = int(np.argmax(c)) - (len(table) - 1)             # table[k] ~ template[3][k + shift]
k = np.arange(len(table))
ok = (k + shift >= 0) & (k + shift < len(tj4))
r = np.corrcoef(table[ok], tj4[k[ok] + shift])[0, 1]
print(f"\n(2) 평균 파형(J2)과 견줌 · 표의 행 k = 평균 파형의 {shift:+d}번째부터 (J4 로 맞춘 상관 {r:.3f})")
src = np.round(phase).astype(np.int64) + shift
valid = locked & (src >= 0) & (src < template.shape[1])
expected = np.zeros(n)
expected[valid] = template[1][src[valid]]
print("   대역(Hz)      상쇄 전: 평균 파형   실제    차이(눈금 오차)  |  상쇄 중: 평균 파형   실제    차이    →  줄어든 dB (눈금 오차를 뺀 값)")
for lo, hi in LOW:
    x, e = C.band(expected, lo, hi), C.band(error, lo, hi)
    b0, b1 = before & valid, inside & valid
    d0, d1 = db(rms(x[b0]), rms(e[b0])), db(rms(x[b1]), rms(e[b1]))
    print(f"   {lo:4.0f}~{hi:4.0f}       {rms(x[b0]):8.1f}  {rms(e[b0]):8.1f}   {d0:+6.1f}         |    {rms(x[b1]):8.1f}  {rms(e[b1]):8.1f}   {d1:+6.1f}   →   {d1 - d0:+6.1f}")
print(f"   (상쇄 전 구간 {before.sum() / RATE:.1f}초, 상쇄 중 {inside.sum() / RATE:.1f}초)")


# (3) 남은 소리를 둘로 가른다: 평균 파형과 결이 맞는 몫 = 남은 소변음, 맞지 않는 몫 = 그 밖의 것 (마스킹이 저역에 흘린 것, 방의 소리)
def split(mask_rows):
    runs = np.flatnonzero(np.diff(np.r_[False, mask_rows, False].astype(int)))
    a, b = max(zip(runs[::2], runs[1::2]), key=lambda r: r[1] - r[0])
    x, e = expected[a:b], error[a:b]
    f, pxx = signal.welch(x, fs=RATE, nperseg=2048, noverlap=1024)
    _, pee = signal.welch(e, fs=RATE, nperseg=2048, noverlap=1024)
    _, pxe = signal.csd(x, e, fs=RATE, nperseg=2048, noverlap=1024)
    coh = np.abs(pxe) ** 2 / np.maximum(pxx * pee, 1e-30)
    return f, pxx, pee, coh, (b - a) / RATE


print("\n(3) 남은 소리 가르기 (J2) · 소변음과 결이 맞는 몫 / 맞지 않는 몫 (RMS)")
print("   대역(Hz)      상쇄 전: 전체  소변음  그 밖   |  상쇄 중: 평균 파형의 소변음   전체  남은 소변음  그 밖   →  소변음만 본 감소 dB")
f, pxx0, pee0, coh0, sec0 = split(before & valid)
_, pxx1, pee1, coh1, sec1 = split(inside & valid)
df = f[1] - f[0]
for lo, hi in LOW:
    m = (f >= lo) & (f < hi)
    tot0, b0, n0 = (np.sqrt(np.sum(v[m]) * df) for v in (pee0, coh0 * pee0, (1 - coh0) * pee0))
    x1, tot1, b1, n1 = (np.sqrt(np.sum(v[m]) * df) for v in (pxx1, pee1, coh1 * pee1, (1 - coh1) * pee1))
    print(f"   {lo:4.0f}~{hi:4.0f}        {tot0:7.1f} {b0:7.1f} {n0:7.1f}      |      {x1:7.1f}      {tot1:7.1f} {b1:7.1f}   {n1:7.1f}       →   {db(x1, b1):+6.1f}")
print(f"   (가장 긴 이어진 구간으로 셈했다: 상쇄 전 {sec0:.1f}초, 상쇄 중 {sec1:.1f}초)")
