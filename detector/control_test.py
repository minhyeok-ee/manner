"""
요인 분해 대조 실험
====================
어레이 시뮬레이션에서 재현율이 떨어질 때, 그 원인이 잔향인지 간섭음인지
아니면 처리 체인 자체인지 구분한다. 대조군 없이 측정하면 귀속을 틀린다.

[중요] 매 창을 특징 추출 전에 피크 정규화해야 한다.
       학습 데이터가 전부 0.95로 정규화되어 있어서, 빠뜨리면 체인 통과만으로
       재현율이 78% -> 44%로 떨어진다 (실제로 이 버그를 겪었다).
       배포 펌웨어에도 동일하게 필요한 단계다.

실행: python control_test.py
"""

import os
import csv
import numpy as np
import librosa
import joblib
from scipy.signal import resample_poly

import paths
from array_processing import mic_positions, simulate_array, delay_and_sum, FS
from train_baseline import DS, SR
from train_modulation import modulation_features
from finalize_model import base_features_from_y, MODE

TGT = np.array([0.0, 0.0, 0.15])      # 변기 안 목표음
INT = np.array([0.8, 0.3, 0.6])       # 방 안 간섭음
N = 120


def score(y, m):
    """★ 피크 정규화 후 특징 추출. 학습 전처리와 일치시켜야 한다."""
    p = np.max(np.abs(y))
    y = y / p * 0.95 if p > 0 else y
    b = base_features_from_y(y)
    if b is None:
        return None
    f = np.concatenate([b, modulation_features(y, mode=MODE)])
    return float(m["model"].predict_proba(
        m["scaler"].transform(f.reshape(1, -1)))[0][1])


CONDS = ["원본 16k (기준)", "체인만", "+잔향 RT60 0.8s",
         "+간섭 SIR0 단일", "+간섭 SIR0 빔포밍",
         "+간섭 SIR6 단일", "+간섭 SIR6 빔포밍"]


def run(rows, neg_rows, cls, store, m, mics):
    sub = "fart" if cls == 1 else "not_fart"
    for r in rows:
        y16, _ = librosa.load(os.path.join(DS, "test", sub, r["clip"]),
                              sr=SR, mono=True)
        store["원본 16k (기준)"].append(score(y16, m))

        y48 = resample_poly(y16, 3, 1)
        dry = simulate_array(y48, TGT, mics, FS, rt60=0.0, snr_db=200, seed=7)
        store["체인만"].append(score(resample_poly(dry[0], 1, 3), m))

        rev = simulate_array(y48, TGT, mics, FS, rt60=0.8, drr_db=6,
                             snr_db=200, seed=7)
        store["+잔향 RT60 0.8s"].append(score(resample_poly(rev[0], 1, 3), m))

        ir = neg_rows[hash(r["clip"]) % len(neg_rows)]
        yi, _ = librosa.load(os.path.join(DS, "test", "not_fart", ir["clip"]),
                             sr=SR, mono=True)
        si0 = simulate_array(resample_poly(yi, 3, 1), INT, mics, FS,
                             rt60=0.8, drr_db=6, snr_db=200, seed=8)
        g = np.sqrt(np.mean(rev[0] ** 2) / (np.mean(si0[0] ** 2) + 1e-20))

        for s in (0, 6):
            mix = rev + si0 * g * 10 ** (-s / 20)
            store[f"+간섭 SIR{s} 단일"].append(
                score(resample_poly(mix[0], 1, 3), m))
            store[f"+간섭 SIR{s} 빔포밍"].append(
                score(resample_poly(delay_and_sum(mix, mics, TGT, FS), 1, 3), m))


def main():
    m = joblib.load(paths.model("fart_detector_v7_aug.joblib"))
    thr = m["default_threshold"]
    mics = mic_positions()

    with open(os.path.join(DS, "manifest.csv"), encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == "test"]
    pos = [r for r in rows if r["label"] == "1"][:N]
    neg = [r for r in rows if r["label"] == "0"][:N]

    R = {k: [] for k in CONDS}
    FA = {k: [] for k in CONDS}
    print(f"방귀 {len(pos)}개 / 비방귀 {len(neg)}개 처리 중...", flush=True)
    run(pos, neg, 1, R, m, mics)
    run(neg, neg, 0, FA, m, mics)

    def rate(v):
        a = np.array([x for x in v if x is not None])
        return (a >= thr).mean() * 100 if len(a) else float("nan")

    print("\n" + "=" * 62)
    print(f"요인 분해 (임계값 {thr:.3f})")
    print("=" * 62)
    print(f"  {'조건':24s}{'재현율':>10s}{'오경보율':>12s}")
    prev = None
    for k in CONDS:
        r = rate(R[k])
        d = "" if prev is None else f"  ({r-prev:+.1f}p)"
        print(f"  {k:24s}{r:9.1f}%{rate(FA[k]):11.1f}%{d}")
        prev = r


if __name__ == "__main__":
    main()
