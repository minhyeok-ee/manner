"""
잔향 증강 재학습 (v7)
======================
[동기] 강건성 측정 결과, 잔향 시간(RT60)이 아니라 DRR(직접음/잔향음비)이
       성능을 지배했다. DRR 0dB에서 재현율이 81.3% -> 41.9%로 무너진다.
       다만 PR-AUC는 0.9822 -> 0.9519로 소폭 하락에 그쳤다. 즉 판별력이
       사라진 게 아니라 확률이 전체적으로 내려가 고정 임계값을 못 넘는
       '보정 문제'다. 그래서 증강 학습으로 회복 가능하다고 판단했다.

[핵심 원칙] 증강은 반드시 '양쪽 클래스에 동일하게' 적용한다.
       양성에만 잔향을 넣으면 모델이 "잔향=방귀"라는 새 지름길을 배운다.
       (초기에 잡았던 무음 패딩 지름길과 같은 함정)

[설계]
  - 학습셋 = 기존 건조 클립(캐시 재사용) + 잔향 사본 1개씩 -> 2배
  - 잔향 파라미터는 무작위: RT60 U(0.3,1.5)s, DRR U(-3,+15)dB
    -> 측정에서 무너졌던 DRR 0dB 부근을 학습 분포에 포함시킨다
  - val도 같은 방식으로 증강. 임계값은 배포 분포에서 골라야 하므로.
  - test는 건조본과 열화 격자 양쪽에서 평가해 회복량을 확인한다

실행: python train_augmented.py
"""

import os
import paths
import csv
import numpy as np
import librosa
import joblib
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

# robustness를 먼저 import해서 스레드 수 고정 부작용을 받는다 (과다구독 방지)
from robustness import make_rir, apply_rir, MAX_WORKERS
from train_baseline import DS, SR
from train_modulation import modulation_features
from finalize_model import base_features_from_y, MODE
from causal_check import CACHE

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_OUT = paths.model("fart_detector_v7_aug.joblib")
AUG_CACHE = os.path.join(DS, "features_reverb_aug.npz")

RT60_RANGE = (0.3, 1.5)
DRR_RANGE = (-3.0, 15.0)
N_ITER, N_LEAVES = 300, 31
TARGET_RECALL = 0.80


def _aug_one(args):
    """클립 하나에 무작위 잔향을 입혀 특징을 뽑는다. 라벨과 무관하게 동일 적용."""
    path, label, kind, seed = args
    try:
        y, _ = librosa.load(path, sr=SR, mono=True)
    except Exception:
        return None
    rng = np.random.default_rng(seed)
    rt60 = float(rng.uniform(*RT60_RANGE))
    drr = float(rng.uniform(*DRR_RANGE))
    y = apply_rir(y, make_rir(rt60, drr_db=drr, seed=seed))
    b = base_features_from_y(y)
    if b is None:
        return None
    f = np.concatenate([b, modulation_features(y, mode=MODE)])
    return f.astype(np.float32), label, kind


def build_aug():
    if os.path.exists(AUG_CACHE):
        print(f"증강 캐시 사용: {AUG_CACHE}")
        z = np.load(AUG_CACHE, allow_pickle=True)
        return {s: (z[f"X_{s}"], z[f"y_{s}"], z[f"k_{s}"])
                for s in ("train", "val")}

    with open(os.path.join(DS, "manifest.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out, save = {}, {}
    for s in ("train", "val"):
        sel = [r for r in rows if r["split"] == s]
        jobs = [(os.path.join(DS, s,
                              "fart" if r["label"] == "1" else "not_fart",
                              r["clip"]), int(r["label"]), r.get("kind", ""), i)
                for i, r in enumerate(sel)]
        print(f"잔향 증강 특징 추출 ({s}) {len(jobs)}개...", flush=True)
        X, y, k = [], [], []
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
            for o in ex.map(_aug_one, jobs, chunksize=32):
                if o:
                    X.append(o[0]); y.append(o[1]); k.append(o[2])
        X, y, k = np.array(X), np.array(y), np.array(k)
        out[s] = (X, y, k)
        save[f"X_{s}"], save[f"y_{s}"], save[f"k_{s}"] = X, y, k
    np.savez_compressed(AUG_CACHE, **save)
    print(f"증강 캐시 저장: {AUG_CACHE}", flush=True)
    return out


def main():
    z = np.load(CACHE, allow_pickle=True)
    clean = {s: (np.hstack([z[f"base_{s}"], z[f"{MODE}_{s}"]]),
                 z[f"y_{s}"], z[f"k_{s}"]) for s in ("train", "val", "test")}
    aug = build_aug()

    # 건조본 + 잔향본을 합쳐 학습 (양쪽 클래스 동일 증강)
    Xtr = np.vstack([clean["train"][0], aug["train"][0]])
    ytr = np.concatenate([clean["train"][1], aug["train"][1]])
    Xva = np.vstack([clean["val"][0], aug["val"][0]])
    yva = np.concatenate([clean["val"][1], aug["val"][1]])
    Xte, yte, kte = clean["test"]

    print(f"\n학습셋 {Xtr.shape} (건조 {len(clean['train'][1])} + "
          f"잔향 {len(aug['train'][1])})")
    print(f"검증셋 {Xva.shape}")

    # 증강이 양쪽에 동일한지 확인 (한쪽에만 들어가면 새 지름길이 생긴다)
    r_pos = aug["train"][1].mean()
    c_pos = clean["train"][1].mean()
    print(f"양성비율  건조 {c_pos*100:.1f}%  잔향 {r_pos*100:.1f}%  "
          f"-> {'동일 (OK)' if abs(r_pos-c_pos) < 0.02 else '불균형!'}")

    sc = StandardScaler().fit(Xtr)
    clf = HistGradientBoostingClassifier(max_iter=N_ITER, max_leaf_nodes=N_LEAVES,
                                         learning_rate=0.1, early_stopping=False,
                                         random_state=42)
    print("\n학습 중...", flush=True)
    clf.fit(sc.transform(Xtr), ytr)

    pva = clf.predict_proba(sc.transform(Xva))[:, 1]
    t = float(np.quantile(pva[yva == 1], 1 - TARGET_RECALL))
    pte = clf.predict_proba(sc.transform(Xte))[:, 1]

    print("\n" + "=" * 74)
    print("건조 test (기존 모델과 비교)")
    print("=" * 74)
    print(f"  PR-AUC {average_precision_score(yte, pte):.4f}  "
          f"ROC {roc_auc_score(yte, pte):.4f}  "
          f"재현율 {(pte[yte==1]>=t).mean()*100:.1f}%  "
          f"오경보 {(pte[yte==0]>=t).mean()*100:.2f}%")
    print(f"  (기존 v6: PR-AUC 0.9822  재현율 81.3%  오경보 0.41%)")

    n_nodes = sum(len(p.nodes) for st in clf._predictors for p in st)
    bundle = joblib.load(paths.model("fart_detector_v6.joblib"))
    bundle.update({
        "model": clf, "scaler": sc, "default_threshold": t,
        "thresholds": {"recall_80": t},
        "metrics": {"n_nodes": int(n_nodes)},
        "note": "잔향 증강 학습(v7). RT60 U(0.3,1.5)s, DRR U(-3,+15)dB를 "
                "양쪽 클래스에 동일 적용. 임계값은 증강된 val에서 선정.",
        "augmentation": {"rt60_range": RT60_RANGE, "drr_db_range": DRR_RANGE},
    })
    joblib.dump(bundle, MODEL_OUT)
    print(f"\n  노드 {n_nodes:,}개  추정 플래시 {n_nodes*12/1048576:.2f} MB")
    print(f"  저장: {MODEL_OUT}")
    print(f"  임계값 {t:.3f}")


if __name__ == "__main__":
    main()
