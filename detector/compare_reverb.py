"""
잔향 증강 효과 비교: v6(건조 학습) vs v7(잔향 증강)
====================================================
같은 열화 조건에서 두 모델을 나란히 평가한다.
특징은 조건당 한 번만 계산해 두 모델에 함께 적용한다 (비용 절반).

실행: python compare_reverb.py
"""

import os
import paths
import csv
import numpy as np
import librosa
import joblib
from concurrent.futures import ProcessPoolExecutor
from sklearn.metrics import average_precision_score

from robustness import make_rir, apply_rir, MAX_WORKERS
from train_baseline import DS, SR
from train_modulation import modulation_features
from finalize_model import base_features_from_y, MODE

BASE = os.path.dirname(os.path.abspath(__file__))
V6 = paths.model("fart_detector_v6.joblib")
V7 = paths.model("fart_detector_v7_aug.joblib")
N_SAMPLE = 1200

CONDITIONS = [("잔향 없음", 0.0, 0),
              ("RT60 0.4s DRR +12dB", 0.4, 12),
              ("RT60 0.4s DRR  +6dB", 0.4, 6),
              ("RT60 0.8s DRR +12dB", 0.8, 12),
              ("RT60 0.8s DRR  +6dB", 0.8, 6),
              ("RT60 0.8s DRR   0dB", 0.8, 0),
              ("RT60 1.2s DRR  +6dB", 1.2, 6),
              ("RT60 1.2s DRR   0dB", 1.2, 0)]


def _feat(args):
    path, label, rt60, drr = args
    try:
        y, _ = librosa.load(path, sr=SR, mono=True)
    except Exception:
        return None
    if rt60 > 0:
        y = apply_rir(y, make_rir(rt60, drr_db=drr,
                                  seed=abs(hash(path)) % 100000))
    b = base_features_from_y(y)
    if b is None:
        return None
    return np.concatenate([b, modulation_features(y, mode=MODE)]), label


def main():
    with open(os.path.join(DS, "manifest.csv"), encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == "test"]
    rng = np.random.default_rng(0)
    rows = [rows[i] for i in rng.permutation(len(rows))[:N_SAMPLE]]
    paths = [(os.path.join(DS, "test",
                           "fart" if r["label"] == "1" else "not_fart", r["clip"]),
              int(r["label"])) for r in rows]

    m6, m7 = joblib.load(V6), joblib.load(V7)
    t6, t7 = m6["default_threshold"], m7["default_threshold"]
    print(f"표본 {len(paths)}개   임계값 v6 {t6:.3f} / v7 {t7:.3f}\n")
    print("=" * 88)
    print("잔향 조건별 재현율 / 오경보율   (v6=건조학습, v7=잔향증강)")
    print("=" * 88)
    print(f"  {'조건':22s}{'v6 재현율':>11s}{'v7 재현율':>11s}{'회복':>9s}"
          f"{'v6 오경보':>11s}{'v7 오경보':>11s}")
    print("-" * 88, flush=True)

    for name, rt60, drr in CONDITIONS:
        jobs = [(p, l, rt60, drr) for p, l in paths]
        F, Y = [], []
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
            for o in ex.map(_feat, jobs, chunksize=32):
                if o:
                    F.append(o[0]); Y.append(o[1])
        X, y = np.array(F), np.array(Y)
        p6 = m6["model"].predict_proba(m6["scaler"].transform(X))[:, 1]
        p7 = m7["model"].predict_proba(m7["scaler"].transform(X))[:, 1]
        r6 = (p6[y == 1] >= t6).mean()
        r7 = (p7[y == 1] >= t7).mean()
        print(f"  {name:22s}{r6*100:10.1f}%{r7*100:10.1f}%"
              f"{(r7-r6)*100:+8.1f}p{(p6[y==0]>=t6).mean()*100:10.2f}%"
              f"{(p7[y==0]>=t7).mean()*100:10.2f}%", flush=True)

    print("-" * 88)
    print("회복 = v7 재현율 - v6 재현율 (양수면 증강이 도움)")


if __name__ == "__main__":
    main()
