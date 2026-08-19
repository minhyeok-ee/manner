"""
재현율을 맞춘 공정 비교 + 변조 특징 해석
==========================================
앞선 실험은 특징 세트마다 임계값(따라서 재현율)이 달라서 오경보율을 직접
비교할 수 없었다. 여기서는 val에서 '목표 재현율'을 달성하는 임계값을 고른 뒤
test에 적용해, 같은 재현율에서의 오경보율을 비교한다.

덤으로 어떤 변조 주파수 대역이 방귀를 식별하는지도 본다 (물리적 해석).

실행: python compare_matched.py
"""

import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from train_modulation import CACHE, N_MOD, MOD_BANDS, MOD_NMELS, _EDGES

TARGET_RECALLS = (0.80, 0.85, 0.90)


def fit(idx, d):
    Xtr, ytr, _ = d["train"]
    sc = StandardScaler().fit(Xtr[:, idx])
    clf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                 class_weight="balanced_subsample",
                                 n_jobs=-1, random_state=42)
    clf.fit(sc.transform(Xtr[:, idx]), ytr)
    return clf, sc


def main():
    z = np.load(CACHE, allow_pickle=True)
    d = {s: (z[f"X_{s}"], z[f"y_{s}"], z[f"k_{s}"])
         for s in ("train", "val", "test")}
    n = d["train"][0].shape[1]
    n_base = n - N_MOD
    sets = {
        "base(기존)": list(range(n_base)),
        "modulation": list(range(n_base, n)),
        "base+modul": list(range(n)),
    }

    Xva, yva, _ = d["val"]
    Xte, yte, kte = d["test"]
    neg, hard, soft = yte == 0, kte == "event", kte == "random"

    print("=" * 92)
    print("같은 재현율에서의 오경보율 비교 (임계값은 val에서 선정)")
    print("=" * 92)
    print(f"{'특징세트':14s}{'목표재현율':>10s}{'실제재현율':>10s}"
          f"{'하드 오경보':>12s}{'정상 오경보':>12s}{'전체 오경보':>12s}")
    print("-" * 92)

    for name, idx in sets.items():
        clf, sc = fit(idx, d)
        pva = clf.predict_proba(sc.transform(Xva[:, idx]))[:, 1]
        pte = clf.predict_proba(sc.transform(Xte[:, idx]))[:, 1]
        for tr in TARGET_RECALLS:
            t = float(np.quantile(pva[yva == 1], 1 - tr))
            pred = pte >= t
            print(f"{name:14s}{tr*100:9.0f}%{pred[yte==1].mean()*100:9.1f}%"
                  f"{pred[neg & hard].mean()*100:11.2f}%"
                  f"{pred[neg & soft].mean()*100:11.2f}%"
                  f"{pred[neg].mean()*100:11.2f}%")
        print("-" * 92)

    # ---------------- 변조 특징 해석 ----------------
    print()
    print("=" * 92)
    print("어떤 변조 주파수가 방귀를 식별하는가 (변조 특징 중요도)")
    print("=" * 92)
    idx = sets["modulation"]
    clf, _ = fit(idx, d)
    imp = clf.feature_importances_

    # 앞 48개 = 변조대역(6) x 음향대역(8), 뒤 4개 = 전역요약
    band_imp = imp[:MOD_NMELS * len(MOD_BANDS)].reshape(len(MOD_BANDS), MOD_NMELS)
    print("\n변조 주파수 대역별 총 중요도:")
    for i, (lo, hi) in enumerate(MOD_BANDS):
        bar = "#" * int(band_imp[i].sum() * 200)
        print(f"  {lo:3d}-{hi:3d} Hz  {band_imp[i].sum():.4f}  {bar}")

    print("\n음향 주파수 대역별 총 중요도:")
    for j in range(MOD_NMELS):
        bar = "#" * int(band_imp[:, j].sum() * 200)
        print(f"  {_EDGES[j]:6.0f}-{_EDGES[j+1]:6.0f} Hz  "
              f"{band_imp[:, j].sum():.4f}  {bar}")

    names = ["피크 변조주파수", "피크 뾰족함", "변조 평탄도", "변조 중심주파수"]
    print("\n전역 요약 특징:")
    for k, nm in enumerate(names):
        print(f"  {nm:16s} {imp[MOD_NMELS*len(MOD_BANDS)+k]:.4f}")


if __name__ == "__main__":
    main()
