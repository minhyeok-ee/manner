"""
강건성 분석
============
1) --breakdown : 소리 종류별(걷는 소리/웅성거리는 실내/화장실) 오경보율 분해.
                 데이터셋에 화장실 소리가 950개 들어 있으므로, 실제 배포 환경의
                 주 방해음에 대한 성능을 지금 바로 측정할 수 있다.

2) --degrade   : 분포 변화 시뮬레이션. 학습 데이터의 방귀는 잔향이 거의 없는
                 건조한 녹음이지만 실제로는 타일 화장실에서 울린다.
                 잔향은 진폭 포락선을 뭉개는데, 우리 모델의 핵심 판단축이
                 바로 그 포락선 변조라서 정면으로 위협받는다.
                 RT60(잔향시간)과 DRR(직접음/잔향음 비)을 바꿔가며 저하를 측정.
                 변기 림에 마이크를 붙이면 근접장이라 DRR이 높아 유리하다.

실행:
    python robustness.py --breakdown
    python robustness.py --degrade
"""

import os
# 워커마다 BLAS가 스레드를 또 띄우면 코어를 서로 뺏어 극단적으로 느려진다.
# ProcessPoolExecutor를 쓰기 전에 스레드를 1로 고정해야 한다.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
import csv
import numpy as np
import librosa
import joblib
from concurrent.futures import ProcessPoolExecutor

from train_baseline import DS, SR
from finalize_model import featurize, MODEL_OUT

MAX_WORKERS = 8          # 물리 코어 수준으로 제한

BASE = os.path.dirname(os.path.abspath(__file__))
_BUNDLE = None


def bundle():
    global _BUNDLE
    if _BUNDLE is None:
        _BUNDLE = joblib.load(MODEL_OUT)
    return _BUNDLE


def score(y):
    f = featurize(y)
    if f is None:
        return None
    b = bundle()
    return float(b["model"].predict_proba(
        b["scaler"].transform(f.reshape(1, -1)))[0][1])


def category(source_file):
    stem = os.path.splitext(source_file)[0]
    return stem.split("_")[-1].strip()


# ----------------------------------------------------------- 1) 종류별 분해
def _score_row(args):
    path, label, kind, cat = args
    try:
        y, _ = librosa.load(path, sr=SR, mono=True)
    except Exception:
        return None
    p = score(y)
    return None if p is None else (p, label, kind, cat)


def breakdown():
    with open(os.path.join(DS, "manifest.csv"), encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == "test"]
    jobs = [(os.path.join(DS, "test",
                          "fart" if r["label"] == "1" else "not_fart", r["clip"]),
             int(r["label"]), r.get("kind", ""),
             category(r["source_file"]) if r["label"] == "0" else "fart")
            for r in rows]
    print(f"test {len(jobs)}개 추론 중...")
    out = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for o in ex.map(_score_row, jobs, chunksize=32):
            if o:
                out.append(o)
    p = np.array([o[0] for o in out])
    y = np.array([o[1] for o in out])
    k = np.array([o[2] for o in out])
    c = np.array([o[3] for o in out])

    t = bundle()["default_threshold"]
    print(f"\n임계값 {t:.3f} (recall_80 운용점)")
    print(f"전체 재현율 {(p[y==1] >= t).mean()*100:.1f}%\n")
    print("=" * 74)
    print("음성 소리 종류별 오경보율")
    print("=" * 74)
    print(f"  {'소리 종류':22s}{'n':>7s}{'전체':>9s}{'하드(과도음)':>14s}{'정상배경':>11s}")
    print("-" * 74)
    neg = y == 0
    for cat in sorted(set(c[neg])):
        m = neg & (c == cat)
        mh = m & (k == "event")
        ms = m & (k == "random")
        print(f"  {cat:22s}{m.sum():7d}{(p[m]>=t).mean()*100:8.2f}%"
              f"{(p[mh]>=t).mean()*100 if mh.sum() else float('nan'):13.2f}%"
              f"{(p[ms]>=t).mean()*100 if ms.sum() else float('nan'):10.2f}%")
    print("-" * 74)
    print(f"  {'전체':22s}{neg.sum():7d}{(p[neg]>=t).mean()*100:8.2f}%")


# ----------------------------------------------------------- 2) 잔향 시뮬레이션
def make_rir(rt60, sr=SR, drr_db=6.0, seed=0):
    """지수 감쇠 잡음으로 합성 룸 임펄스 응답을 만든다.
    drr_db: 직접음/잔향음 에너지비(dB). 변기 림처럼 음원에 가까우면 높다."""
    rng = np.random.default_rng(seed)
    n = int(sr * min(rt60 * 1.5, 2.0))
    t = np.arange(n) / sr
    tail = rng.standard_normal(n) * np.exp(-6.908 * t / rt60)
    tail[0] = 0.0
    e_tail = np.sum(tail ** 2) + 1e-12
    direct = 10 ** (drr_db / 20.0) * np.sqrt(e_tail)
    rir = tail.copy()
    rir[0] = direct
    return rir / (np.max(np.abs(rir)) + 1e-12)


def apply_rir(y, rir):
    # np.convolve는 직접 컨볼루션이라 16000x32000에서 클립당 ~105ms가 걸린다.
    # FFT 기반은 ~14ms로 7배 빠르고 결과는 동일하다.
    from scipy.signal import fftconvolve
    out = fftconvolve(y, rir)[:len(y)]
    p = np.max(np.abs(out))
    return out / p * 0.95 if p > 0 else out


def _score_degraded(args):
    path, label, rt60, drr = args
    try:
        y, _ = librosa.load(path, sr=SR, mono=True)
    except Exception:
        return None
    if rt60 > 0:
        y = apply_rir(y, make_rir(rt60, drr_db=drr,
                                  seed=abs(hash(path)) % 100000))
    p = score(y)
    return None if p is None else (p, label)


def degrade():
    with open(os.path.join(DS, "manifest.csv"), encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == "test"]
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(rows))[:1200]
    rows = [rows[i] for i in idx]
    paths = [(os.path.join(DS, "test",
                           "fart" if r["label"] == "1" else "not_fart", r["clip"]),
              int(r["label"])) for r in rows]

    t = bundle()["default_threshold"]
    print(f"표본 {len(paths)}개, 임계값 {t:.3f}\n")
    print("=" * 78)
    print("잔향 하에서의 성능 (RT60=잔향시간, DRR=직접음/잔향음비)")
    print("타일 화장실 RT60은 대략 0.4~1.2s. 림 밀착 마이크는 DRR이 높다(유리)")
    print("=" * 78)
    print(f"  {'조건':28s}{'재현율':>10s}{'오경보율':>11s}{'PR-AUC':>10s}")
    print("-" * 78, flush=True)

    from sklearn.metrics import average_precision_score
    for name, rt60, drr in [("잔향 없음 (현재 평가)", 0.0, 0),
                            ("RT60 0.4s  DRR +12dB", 0.4, 12),
                            ("RT60 0.4s  DRR  +6dB", 0.4, 6),
                            ("RT60 0.8s  DRR +12dB", 0.8, 12),
                            ("RT60 0.8s  DRR  +6dB", 0.8, 6),
                            ("RT60 0.8s  DRR   0dB", 0.8, 0),
                            ("RT60 1.2s  DRR  +6dB", 1.2, 6),
                            ("RT60 1.2s  DRR   0dB", 1.2, 0)]:
        jobs = [(p, l, rt60, drr) for p, l in paths]
        res = []
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
            for o in ex.map(_score_degraded, jobs, chunksize=32):
                if o:
                    res.append(o)
        p = np.array([r[0] for r in res])
        y = np.array([r[1] for r in res])
        print(f"  {name:28s}{(p[y==1]>=t).mean()*100:9.1f}%"
              f"{(p[y==0]>=t).mean()*100:10.2f}%"
              f"{average_precision_score(y, p):10.4f}", flush=True)


if __name__ == "__main__":
    if "--degrade" in sys.argv:
        degrade()
    else:
        breakdown()
