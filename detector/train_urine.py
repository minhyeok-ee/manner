"""
소변 소리 판별 모델 학습
=========================
목적: 화장실에서 소변 소리가 발생했을 때만 ANC 를 켜기 위한 게이트.

방귀 모델과 동일한 특징·모델 구성을 그대로 쓴다.
  · 특징 126차원 (기본 74 + 변조 52), 인과 필터
  · HistGradientBoosting 300회 x 잎31  -> 0.2 MB 급, MCU 적재 가능
  · 학습은 train 만, 임계값은 val, 수치는 test 에서만

배뇨음은 연속음이라 방귀와 달리 이벤트 검출이 필요 없었고,
독립 단위가 유량 50종뿐이라 분할을 유량 블록으로 잡았다.

[반드시 함께 보는 지표]
  무음 오경보율 — 데이터셋 무음은 양성과 같은 방·같은 마이크로 녹음했고
  배뇨음만 없다. 여기서 오경보가 높으면 모델이 배뇨음이 아니라
  '그 화장실의 울림'을 학습했다는 직접 증거이며, 실기기에서는
  화장실에 들어가기만 해도 ANC 가 켜지게 된다.

실행:
    python train_urine.py
"""

import os
import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import librosa
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             precision_recall_curve, confusion_matrix)

import paths
from finalize_model import base_features_from_y, MODE
from train_modulation import modulation_features

DS = paths.dataset("urine_v1")
SR = 16000
CACHE = os.path.join(DS, "features.npz")
MODEL_OUT = paths.model("urine_detector_v1.joblib")
N_ITER, N_LEAVES = 300, 31
TARGET_RECALLS = (0.80, 0.85, 0.90)


def _work(a):
    path, label, kind, dev, flow = a
    try:
        y, _ = librosa.load(path, sr=SR, mono=True)
    except Exception:
        return None
    b = base_features_from_y(y)
    if b is None:
        return None
    f = np.concatenate([b, modulation_features(y, mode=MODE)])
    return f.astype(np.float32), label, kind, dev, flow


def build_cache():
    if os.path.exists(CACHE):
        print(f"캐시 사용: {CACHE}")
        z = np.load(CACHE, allow_pickle=True)
        return {s: {k: z[f"{k}_{s}"] for k in ("X", "y", "kind", "dev", "flow")}
                for s in ("train", "val", "test")}

    rows = list(csv.DictReader(open(os.path.join(DS, "manifest.csv"),
                                    encoding="utf-8")))
    out, save = {}, {}
    for s in ("train", "val", "test"):
        sel = [r for r in rows if r["split"] == s]
        jobs = [(os.path.join(DS, s, "urine" if r["label"] == "1" else "not_urine",
                              r["clip"]), int(r["label"]), r["kind"],
                 r["device"], int(r["flow"])) for r in sel]
        print(f"특징 추출 ({s}) {len(jobs):,}개...", flush=True)
        X, y, k, d, fl = [], [], [], [], []
        with ProcessPoolExecutor(max_workers=8) as ex:
            for o in ex.map(_work, jobs, chunksize=64):
                if o is None:
                    continue
                X.append(o[0]); y.append(o[1]); k.append(o[2])
                d.append(o[3]); fl.append(o[4])
        out[s] = {"X": np.array(X), "y": np.array(y), "kind": np.array(k),
                  "dev": np.array(d), "flow": np.array(fl)}
        for key in ("X", "y", "kind", "dev", "flow"):
            save[f"{key}_{s}"] = out[s][key]
    np.savez_compressed(CACHE, **save)
    print(f"캐시 저장: {CACHE}")
    return out


def main():
    d = build_cache()
    Xtr, ytr = d["train"]["X"], d["train"]["y"]
    Xva, yva = d["val"]["X"], d["val"]["y"]
    Xte, yte = d["test"]["X"], d["test"]["y"]
    kte, dte, fte = d["test"]["kind"], d["test"]["dev"], d["test"]["flow"]

    print(f"\ntrain {Xtr.shape}  val {Xva.shape}  test {Xte.shape}")
    print(f"양성 비율  train {ytr.mean()*100:.1f}%  test {yte.mean()*100:.1f}%")

    sc = StandardScaler().fit(Xtr)
    clf = HistGradientBoostingClassifier(max_iter=N_ITER, max_leaf_nodes=N_LEAVES,
                                         learning_rate=0.1, early_stopping=False,
                                         random_state=42)
    print("\n학습 중...", flush=True)
    clf.fit(sc.transform(Xtr), ytr)
    pva = clf.predict_proba(sc.transform(Xva))[:, 1]
    pte = clf.predict_proba(sc.transform(Xte))[:, 1]

    ap = average_precision_score(yte, pte)
    auc = roc_auc_score(yte, pte)
    print("\n" + "=" * 68)
    print("전체 성능 (test)")
    print("=" * 68)
    print(f"  PR-AUC {ap:.4f}   ROC-AUC {auc:.4f}")

    print(f"\n  {'목표재현율':>10s}{'임계값':>9s}{'실제재현율':>11s}"
          f"{'전체오경보':>11s}{'무음오경보':>12s}{'정밀도':>9s}")
    thresholds = {}
    neg = yte == 0
    sil = neg & (kte == "silence")
    for tr in TARGET_RECALLS:
        t = float(np.quantile(pva[yva == 1], 1 - tr))
        pr = pte >= t
        tp = int((pr & (yte == 1)).sum()); fp = int((pr & neg).sum())
        thresholds[f"recall_{int(tr*100)}"] = t
        print(f"  {tr*100:9.0f}%{t:9.3f}{pr[yte==1].mean()*100:10.1f}%"
              f"{pr[neg].mean()*100:10.2f}%{pr[sil].mean()*100:11.2f}%"
              f"{tp/max(tp+fp,1)*100:8.1f}%")

    t = thresholds["recall_85"]
    pr = pte >= t
    print("\n" + "=" * 68)
    print(f"음성 종류별 오경보율 (임계값 {t:.3f})")
    print("=" * 68)
    for kind, desc in (("silence", "무음 — 같은 방·같은 마이크 (핵심 지표)"),
                       ("event", "한국 배경음 과도음"),
                       ("random", "한국 배경음 정상")):
        m = neg & (kte == kind)
        if m.sum():
            print(f"  {desc:34s} n={m.sum():5d}  {pr[m].mean()*100:6.2f}%")

    print("\n" + "=" * 68)
    print("조건별 재현율")
    print("=" * 68)
    pos = yte == 1
    print("  기기별")
    for dv in sorted(set(dte[pos])):
        m = pos & (dte == dv)
        print(f"    {dv:12s} n={m.sum():5d}  {pr[m].mean()*100:6.1f}%")
    print("  유량별 (ml/s)")
    for lo, hi in ((1, 10), (11, 20), (21, 30), (31, 40), (41, 50)):
        m = pos & (fte >= lo) & (fte <= hi)
        if m.sum():
            print(f"    {lo:2d}-{hi:2d}        n={m.sum():5d}  {pr[m].mean()*100:6.1f}%")

    print("\n  혼동행렬 [[TN FP],[FN TP]]:", confusion_matrix(yte, pr.astype(int)).tolist())
    n_nodes = sum(len(p.nodes) for st in clf._predictors for p in st)
    print(f"  노드 {n_nodes:,}개  추정 플래시 {n_nodes*12/1048576:.2f} MB")

    joblib.dump({"model": clf, "scaler": sc, "thresholds": thresholds,
                 "default_threshold": t, "target": "urine",
                 "feature_spec": {"sr": SR, "win_sec": 1.0, "n_dim": int(Xtr.shape[1]),
                                  "filter_mode": MODE},
                 "metrics": {"test_pr_auc": float(ap), "test_roc_auc": float(auc),
                             "n_nodes": int(n_nodes)},
                 "dataset": os.path.basename(DS)}, MODEL_OUT)
    print(f"\n  저장: {MODEL_OUT}")


if __name__ == "__main__":
    main()
