"""
TDOA '타겟 존' 이 변기 밖 소리(세면대/샤워)를 걸러 주는지 시뮬레이션
====================================================================
질문: 림 어레이의 TDOA 위치추정이 ±10cm 존 안만 보므로, 세면대 양치·수돗물 소리는
      저절로 걸러지는가?

방법:
  - 욕실을 직육면체로 놓고 이미지 소스법(ISM)으로 4채널 임펄스 응답을 만든다.
    벽 반사가 마이크 사이에 '일관되게' 들어오므로 array_processing.simulate_array 의
    무상관 잔향보다 TDOA 에 불리한(더 현실적인) 조건이다.
  - 방 크기 / 변기 위치 / 음원 위치를 무작위로 바꿔 여러 욕실을 돌린다.
    (한 배치만 쓰면 음원과 어레이가 우연히 대칭일 때 벽 반사가 겹쳐 엉뚱한 결과가 나온다.)
  - 위치추정은 firmware/lib/tdoa/tdoa.c 와 같은 방식:
    2048 샘플 창, 200~8000Hz PHAT, ±10cm 0.5cm 격자, z=0 평면 가정.

결론 (2026-10-02, 욕실 12개):
  A. 추정 위치 (x,y) 만 보면 걸러지지 않는다. 격자 안에서만 최댓값을 찾으므로 밖에서 온
     소리도 항상 존 안의 어느 점으로 나온다 (세면대 24~48%, 샤워 60% 이상이 반경 7.5cm 안).
  B. SRP 피크 세기(펌웨어의 power)는 갈린다. 변기 안 0.46~0.86, 세면대/샤워 0.13~0.21.
     임계값 하나로 변기 안 90~100%, 세면대/샤워 0~2% 통과.
  사각지대: 변기 바로 위(앉은 사람의 입)는 TDOA 가 전부 0 근처라 변기 안과 구분되지 않는다.
  한계: 변기 그릇 반사, 앉은 사람 몸, 마이크 편차가 빠진 시뮬레이션이다.
        임계값은 실제 림 녹음으로 다시 정해야 한다.

음원 목록: data/urine_sources/tdoa_sim_sources.csv (kind,file,t0)
  kind = 소변 / 양치 / 수돗물 / 샤워,  file = data/raw/not_fart 안의 파일명,  t0 = 시작(초)
  (녹음 파일명은 저장소에 올리지 않으려고 코드에서 뺐다.)

실행 (detector 폴더에서):
    python tdoa_zone_sim.py            # 욕실 12개, 수 분
    python tdoa_zone_sim.py --rooms 3  # 빠른 확인
"""
import os
import csv
import argparse
from fractions import Fraction

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

import paths

C = 343.0
FS = 52082                     # array_config.json 의 실측 샘플레이트
WIN = 2048
NFFT = 4096
MAX_LAG = 104
FMIN, FMAX = 200.0, 8000.0
H = 0.225                      # 45cm 정사각 어레이의 반변
MICS = np.array([[-H, -H, 0], [H, -H, 0], [H, H, 0], [-H, H, 0]], float)
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
TMAX = 0.35                    # 임펄스 응답 길이(초)
DUR = 5.0                      # 음원 길이(초)
ROI_R = 0.075                  # tdoa_live.py 의 15cm 관심원
SRC_LIST = os.path.join(paths.DATA, "urine_sources", "tdoa_sim_sources.csv")
CATS = ["변기 안(소변)", "세면대 양치", "세면대 수돗물", "샤워",
        "앉은 사람 입(바로 위)", "변기 앞에 선 사람 입"]


def ism_rir(s, origin, room, beta):
    """직육면체 방 이미지 소스법. s, origin 은 방 좌표. 반환 (4채널 RIR, DRR dB)."""
    rmax = C * TMAX
    axes = []
    for d in range(3):
        L = room[d]
        m = np.arange(-int(rmax / (2 * L)) - 1, int(rmax / (2 * L)) + 2)
        pos = np.concatenate([s[d] + 2 * m * L, -s[d] + 2 * m * L])
        nref = np.concatenate([2 * np.abs(m), np.abs(2 * m - 1)])
        axes.append((pos, nref))
    px, py, pz = np.meshgrid(axes[0][0], axes[1][0], axes[2][0], indexing="ij")
    nr = (axes[0][1][:, None, None] + axes[1][1][None, :, None]
          + axes[2][1][None, None, :]).ravel()
    img = np.stack([px.ravel(), py.ravel(), pz.ravel()], 1)
    n = int(TMAX * FS) + 2
    out = np.zeros((4, n))
    direct = np.zeros(4)
    for i, mic in enumerate(MICS + origin):
        r = np.linalg.norm(img - mic, axis=1)
        keep = r < rmax
        rr, amp = r[keep], (beta ** nr[keep]) / np.maximum(r[keep], 0.02)
        t = rr / C * FS
        i0 = np.floor(t).astype(int)
        fr = t - i0
        np.add.at(out[i], i0, amp * (1 - fr))
        np.add.at(out[i], i0 + 1, amp * fr)
        direct[i] = 1.0 / np.linalg.norm(s - mic)
    e_dir = np.sum(direct ** 2)
    drr = 10 * np.log10(e_dir / max(np.sum(out ** 2) - e_dir, 1e-12))
    return out, drr


_f = np.fft.rfftfreq(NFFT, 1.0 / FS)
BAND = (_f >= FMIN) & (_f <= FMAX)
HANN = np.hanning(WIN)[None, :]
LAGS = np.arange(-MAX_LAG, MAX_LAG + 1)
_g = np.arange(-0.10, 0.1001, 0.005)
_zx, _zy = np.meshgrid(_g, _g, indexing="xy")
ZP = np.stack([_zx.ravel(), _zy.ravel(), np.zeros(_zx.size)], 1)
_dz = np.linalg.norm(ZP[:, None, :] - MICS[None], axis=2)
TAU_ZONE = np.array([(_dz[:, i] - _dz[:, j]) / C * FS for i, j in PAIRS])
ZR = np.hypot(ZP[:, 0], ZP[:, 1])


def analyse(sig):
    """sig (4, n) -> 창별 (존 안 SRP 피크, 존 안 추정 위치의 반경)."""
    starts = list(range(0, sig.shape[1] - WIN, WIN // 2))
    rms = np.array([np.sqrt(np.mean(sig[:, a:a + WIN] ** 2)) for a in starts])
    gate = rms.max() * 10 ** (-25 / 20)          # 조용한 창은 뺀다
    rows = []
    for a, r in zip(starts, rms):
        if r < gate:
            continue
        w = sig[:, a:a + WIN]
        X = np.fft.rfft((w - w.mean(axis=1, keepdims=True)) * HANN, n=NFFT, axis=1)
        sz = np.zeros(len(ZP))
        for k, (i, j) in enumerate(PAIRS):
            R = X[i] * np.conj(X[j])
            R = R / (np.abs(R) + 1e-9) * BAND
            cc = np.fft.irfft(R, n=NFFT)
            cc = np.concatenate([cc[-MAX_LAG:], cc[:MAX_LAG + 1]])
            sz += np.interp(TAU_ZONE[k], LAGS, cc)
        b = int(np.argmax(sz))
        rows.append((sz[b], ZR[b]))
    return np.array(rows)


def load_sources():
    if not os.path.exists(SRC_LIST):
        raise SystemExit(f"음원 목록이 없습니다: {SRC_LIST}\n"
                         "  kind,file,t0 형식으로 소변/양치/수돗물/샤워 한 줄씩 적어 주세요.")
    src = {}
    with open(SRC_LIST, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            p = os.path.join(paths.RAW_NEG, r["file"])
            info = sf.info(p)
            t0 = float(r["t0"])
            y, sr = sf.read(p, start=int(t0 * info.samplerate),
                            stop=int((t0 + DUR) * info.samplerate), always_2d=True)
            fr = Fraction(FS, sr).limit_denominator(1000)
            y = resample_poly(y.mean(axis=1), fr.numerator, fr.denominator)
            src[r["kind"]] = y / (np.max(np.abs(y)) + 1e-9)
    missing = {"소변", "양치", "수돗물", "샤워"} - set(src)
    if missing:
        raise SystemExit(f"음원 목록에 빠진 종류: {sorted(missing)}")
    return src


def agg1s(v, n=26):
    """약 1초(26창) 다수결."""
    k = len(v) // n
    return np.array([np.mean(v[i * n:(i + 1) * n]) >= 0.5 for i in range(k)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", type=int, default=12, help="무작위 욕실 개수")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    src = load_sources()
    rng = np.random.default_rng(a.seed)
    u = lambda lo, hi: float(rng.uniform(lo, hi))

    def polar(rmin, rmax):
        r, th = u(rmin, rmax), u(0, 2 * np.pi)
        return np.array([r * np.cos(th), r * np.sin(th)])

    def inside(p, room, margin=0.08):
        return bool(np.all(p > margin) and np.all(p < room - margin))

    def place(room, origin, make):
        for _ in range(2000):
            rel = make()
            if inside(rel + origin, room):
                return rel
        raise RuntimeError("배치 실패")

    betas = (0.85, 0.95)
    store = {b: {c: [] for c in CATS} for b in betas}
    drrs = {b: {c: [] for c in CATS} for b in betas}

    for k in range(a.rooms):
        room = np.array([u(1.4, 2.0), u(1.9, 2.7), u(2.2, 2.4)])
        # 변기는 뒷벽에 붙어 있다 (뒷벽에서 림 중심까지 0.40~0.50m), 림 높이 0.40m
        origin = np.array([u(0.42, room[0] - 0.42), u(0.40, 0.50), 0.40])
        jobs = []
        for _ in range(2):
            jobs.append(("변기 안(소변)", "소변",
                         place(room, origin, lambda: np.r_[polar(0.0, 0.06), -u(0.08, 0.20)])))
        sink = place(room, origin, lambda: np.r_[polar(0.5, 1.2), u(0.35, 0.55)])
        mouth = sink + np.array([0, 0, u(0.25, 0.45)])
        jobs.append(("세면대 양치", "양치", mouth if inside(mouth + origin, room) else sink))
        jobs.append(("세면대 수돗물", "수돗물", sink))
        jobs.append(("샤워", "샤워",
                     place(room, origin, lambda: np.r_[polar(0.9, 1.9), u(0.9, 1.5)])))
        jobs.append(("앉은 사람 입(바로 위)", "양치",
                     np.array([u(-0.05, 0.05), u(-0.15, 0.10), u(0.65, 0.85)])))
        jobs.append(("변기 앞에 선 사람 입", "양치",
                     place(room, origin,
                           lambda: np.array([u(-0.15, 0.15), u(0.35, 0.60), u(1.05, 1.30)]))))
        for beta in betas:
            for cat, kind, rel in jobs:
                rir, drr = ism_rir(rel + origin, origin, room, beta)
                y = src[kind]
                sig = np.array([fftconvolve(y, rir[i])[:len(y)] for i in range(4)])
                sig += rng.standard_normal(sig.shape) * np.sqrt(np.mean(sig ** 2)) * 10 ** (-30 / 20)
                store[beta][cat].append(analyse(sig))
                drrs[beta][cat].append(drr)
        print(f"방 {k + 1}/{a.rooms}  크기 {np.round(room, 2)}  세면대 거리 "
              f"{np.hypot(sink[0], sink[1]):.2f}m", flush=True)

    pooled = np.concatenate([m[:, 0] for b in store for m in store[b]["변기 안(소변)"]])
    thr = float(np.quantile(pooled, 0.05))
    print(f"\n무작위 욕실 {a.rooms}개 x 잔향 2단계. 존 피크 임계값 하나로 고정: {thr:.3f} "
          "(변기 안 창의 95%가 통과하도록, 전 조건 합쳐서 정함)")
    for beta, label in zip(betas, ("잔향 약함 (RT60 0.15s 안팎)", "잔향 강함·타일 (RT60 0.5s 안팎)")):
        print("=" * 100)
        print(label)
        print(f"{'음원 위치':<20s}{'DRR 중앙':>9s}{'존피크 중앙(5~95%)':>22s}"
              f"{'A 위치만':>10s}{'B 피크':>9s}{'B 1초단위':>10s}{'B 최악의 방':>12s}")
        for c in CATS:
            ms = store[beta][c]
            allm = np.concatenate(ms)
            pa = (allm[:, 1] <= ROI_R).mean() * 100
            pb = (allm[:, 0] >= thr).mean() * 100
            pb1 = np.concatenate([agg1s(m[:, 0] >= thr) for m in ms]).mean() * 100
            per = [(m[:, 0] >= thr).mean() * 100 for m in ms]
            worst = min(per) if c.startswith("변기 안") else max(per)
            q = np.quantile(allm[:, 0], [0.05, 0.5, 0.95])
            print(f"{c:<20s}{np.median(drrs[beta][c]):7.1f}dB"
                  f"{q[1]:10.3f} ({q[0]:.2f}~{q[2]:.2f})"
                  f"{pa:9.0f}%{pb:8.0f}%{pb1:9.0f}%{worst:11.0f}%")
    print("\nA = 펌웨어 출력(x,y)만 보고 '반경 7.5cm 안이면 통과'")
    print("B = 존 안 SRP 피크(펌웨어의 power)가 임계값 이상이면 통과")
    print("숫자 = '변기 안 소리'로 통과된 창의 비율. 변기 안은 높아야, 나머지는 낮아야 좋다.")


if __name__ == "__main__":
    main()
