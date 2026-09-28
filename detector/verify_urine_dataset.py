"""
배뇨음 데이터셋 건전성 검증
=============================
빌드 전 실측: '배뇨음이 전혀 없는' 두 그룹(데이터셋 무음 vs 한국 배경음)을
녹음 환경만으로 AUC 0.9693 으로 구분할 수 있었다.
양성=스페인 실험실, 음성=한국 현장이라 모델이 소리가 아니라 방을 학습할 위험.

여기서 방어가 실제로 작동했는지 확인한다.

  [1] 그룹 누수      split 간 group 교집합 -> 0 이어야 정상
  [2] 환경 혼동      음성 안에서 '데이터셋 무음' vs '한국 배경음' 구분 가능한가
                     -> AUC 가 0.5 에 가까울수록 방어 성공
                     (둘 다 배뇨음이 없으므로 원래 구분되면 안 된다)
  [3] 기기 단서      양성만 놓고 기기(Oppo/Phone/Ultramic)를 맞출 수 있는가
                     -> 맞출 수 있어도 무방하나, 정도를 기록해 둔다
  [4] 유량 분포      split 별 유량 범위가 고르게 덮이는가
  [5] 클래스 균형

실행: python verify_urine_dataset.py
"""

import os
import csv
import random
import collections

import numpy as np
import librosa
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score, GroupKFold

import paths
from finalize_model import base_features_from_y, MODE
from train_modulation import modulation_features

DS = paths.dataset("urine_v1")
SR = 16000
N_PROBE = 320
random.seed(0)


def rows():
    with open(os.path.join(DS, "manifest.csv"), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def clip_path(r):
    return os.path.join(DS, r["split"],
                        "urine" if r["label"] == "1" else "not_urine", r["clip"])


def feats(rs):
    X, g = [], []
    for r in rs:
        try:
            y, _ = librosa.load(clip_path(r), sr=SR, mono=True)
        except Exception:
            continue
        b = base_features_from_y(y)
        if b is None:
            continue
        X.append(np.concatenate([b, modulation_features(y, mode=MODE)]))
        g.append(r["group"])
    return np.array(X), np.array(g)


def main():
    R = rows()
    print(f"manifest {len(R):,}개 클립\n")

    # ---------------- [5] 클래스 균형
    print("=" * 66)
    print("[5] split 별 구성")
    print("=" * 66)
    c = collections.Counter((r["split"], r["label"]) for r in R)
    k = collections.Counter((r["split"], r["kind"]) for r in R if r["label"] == "0")
    for s in ("train", "val", "test"):
        p, n = c[(s, "1")], c[(s, "0")]
        print(f"  {s:5s}  urine {p:6d}  not_urine {n:6d}  (양성 {p/max(p+n,1)*100:4.1f}%)"
              f"   음성내역 무음 {k[(s,'silence')]} / 배경 {k[(s,'random')]} / 과도음 {k[(s,'event')]}")

    # ---------------- [1] 그룹 누수
    print()
    print("=" * 66)
    print("[1] 그룹 누수   기대: 0")
    print("=" * 66)
    g = {s: set() for s in ("train", "val", "test")}
    for r in R:
        g[r["split"]].add((r["label"], r["group"]))
    ok = True
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        inter = g[a] & g[b]
        if inter:
            ok = False
        print(f"  {a:5s} ∩ {b:5s} = {len(inter):4d}   {'OK' if not inter else '!! 누수'}")
    print(f"  -> {'통과' if ok else '실패'}")

    # ---------------- [4] 유량 분포
    print()
    print("=" * 66)
    print("[4] split 별 유량 범위 (ml/s)")
    print("=" * 66)
    for s in ("train", "val", "test"):
        fl = sorted({int(r["flow"]) for r in R if r["split"] == s and r["label"] == "1"})
        print(f"  {s:5s}  {len(fl):2d}종  {fl}")

    # ---------------- [2] 환경 혼동 (핵심)
    print()
    print("=" * 66)
    print("[2] 환경 혼동 검사   빌드 전 AUC 0.9693 -> 0.5 에 가까울수록 방어 성공")
    print("=" * 66)
    sil = [r for r in R if r["kind"] == "silence"]
    bgs = [r for r in R if r["kind"] in ("random", "event")]
    a = random.sample(sil, min(N_PROBE, len(sil)))
    b = random.sample(bgs, min(N_PROBE, len(bgs)))
    Xa, _ = feats(a)
    Xb, _ = feats(b)
    X = np.vstack([Xa, Xb])
    y = np.r_[np.ones(len(Xa)), np.zeros(len(Xb))]
    clf = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15,
                                         random_state=0)
    auc = cross_val_score(clf, X, y, cv=4, scoring="roc_auc").mean()
    print(f"  데이터셋 무음 {len(Xa)}창  vs  한국 배경음 {len(Xb)}창")
    print(f"  두 그룹 모두 배뇨음 없음 — 구분되면 안 됨")
    print(f"\n  환경만으로 구분한 AUC = {auc:.4f}   (빌드 전 0.9693)")
    if auc < 0.75:
        print("  -> 방어 성공. 환경 단서가 크게 약해졌다.")
    elif auc < 0.90:
        print("  -> 부분 성공. 환경 단서가 남아 있으므로 증강을 더 강화할 것.")
    else:
        print("  -> 실패. 모델이 여전히 방을 학습할 수 있다. 설계 재검토 필요.")

    # ---------------- [3] 기기 단서
    print()
    print("=" * 66)
    print("[3] 양성 안에서 기기를 맞출 수 있는가 (참고용)")
    print("=" * 66)
    pos = [r for r in R if r["label"] == "1"]
    smp = random.sample(pos, min(N_PROBE * 2, len(pos)))
    Xp, gp = feats(smp)
    dv = np.array([r["device"] for r in smp[:len(Xp)]])
    if len(set(dv)) > 1:
        gkf = GroupKFold(n_splits=3)
        sc = cross_val_score(HistGradientBoostingClassifier(max_iter=120,
                             max_leaf_nodes=15, random_state=0),
                             Xp, dv, groups=gp, cv=gkf, scoring="accuracy").mean()
        print(f"  기기 3종 분류 정확도 {sc*100:.1f}%  (무작위 33.3%)")
        print("  기기 단서가 남아 있어도 양성 안의 변이이므로 해롭지는 않다.")
        print("  다만 높을수록 실제 4번째 기기(PCM1840)로의 일반화가 어려워진다.")


if __name__ == "__main__":
    main()
