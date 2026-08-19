"""
절제 실험: 이 모델은 '방귀'를 배웠나, 그냥 '과도 신호'를 배웠나?
================================================================
특징 중요도 상위 10개 중 7개가 에너지 역학(crest factor, RMS, 에너지 변화율)
이었다. 모델이 음색이 아니라 "갑작스러움"만 보고 판단한다면 실제 화장실에서
문소리/발소리/기침에 전부 오작동한다.

세 가지로 나눠 학습해 비교한다:
  - full     : 전체 74차원
  - energy   : 에너지/과도성 7차원만 (MFCC0, RMS, crest, 에너지변화율 등)
  - timbre   : 음색만 (MFCC 1~19 및 스펙트럼 형상, 에너지 성분 제외)

energy만으로 full에 근접하면 -> 사실상 과도 신호 검출기. 하드 네거티브 필요.
timbre가 충분히 높으면   -> 음색 정보를 실제로 쓰고 있다는 뜻.

특징은 한 번만 계산해 캐시에 저장하므로 이후 실험은 즉시 돌아간다.
실행: python ablation.py
"""

import os
import csv
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

from train_baseline import load_split, DS

CACHE = os.path.join(DS, "features_cache.npz")

# ---- 74차원 특징의 인덱스 배치 -------------------------------------------
#   0- 19 : MFCC 평균        (0번은 전체 에너지)
#  20- 39 : MFCC 표준편차    (20번은 에너지 변동성)
#  40- 59 : delta MFCC 평균  (40번은 에너지 변화)
#  60- 61 : centroid 평균/표준편차
#  62- 63 : rolloff
#  64- 65 : bandwidth
#  66- 67 : flatness
#  68- 69 : zcr
#  70- 71 : rms 평균/표준편차
#  72     : crest factor
#  73     : 에너지 변화율
ENERGY = [0, 20, 40, 70, 71, 72, 73]
TIMBRE = (list(range(1, 20)) + list(range(21, 40)) + list(range(41, 60))
          + list(range(60, 70)))


def get_features():
    if os.path.exists(CACHE):
        print(f"캐시 사용: {CACHE}")
        z = np.load(CACHE, allow_pickle=True)
        return {s: (z[f"X_{s}"], z[f"y_{s}"]) for s in ("train", "val", "test")}

    with open(os.path.join(DS, "manifest.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out, save = {}, {}
    for s in ("train", "val", "test"):
        print(f"특징 추출 ({s})...")
        X, y, _ = load_split(rows, s)
        out[s] = (X, y)
        save[f"X_{s}"], save[f"y_{s}"] = X, y
    np.savez_compressed(CACHE, **save)
    print(f"캐시 저장: {CACHE}")
    return out


def run(name, idx, d):
    Xtr, ytr = d["train"]
    Xva, yva = d["val"]
    Xte, yte = d["test"]
    sc = StandardScaler().fit(Xtr[:, idx])
    clf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                 class_weight="balanced_subsample",
                                 n_jobs=-1, random_state=42)
    clf.fit(sc.transform(Xtr[:, idx]), ytr)
    pte = clf.predict_proba(sc.transform(Xte[:, idx]))[:, 1]
    pva = clf.predict_proba(sc.transform(Xva[:, idx]))[:, 1]
    ap_te = average_precision_score(yte, pte)
    print(f"  {name:9s} ({len(idx):2d}차원)  "
          f"TEST PR-AUC {ap_te:.4f}   ROC-AUC {roc_auc_score(yte, pte):.4f}   "
          f"| VAL PR-AUC {average_precision_score(yva, pva):.4f}")
    return ap_te


def main():
    d = get_features()
    print(f"\ntrain {d['train'][0].shape} / val {d['val'][0].shape} "
          f"/ test {d['test'][0].shape}")
    print("\n" + "=" * 72)
    print("절제 실험 결과")
    print("=" * 72)
    full = run("full", list(range(d["train"][0].shape[1])), d)
    eng = run("energy", ENERGY, d)
    tim = run("timbre", TIMBRE, d)

    print("\n" + "=" * 72)
    print("해석")
    print("=" * 72)
    print(f"  energy / full = {eng/full*100:.1f}%   "
          f"(높을수록 '그냥 과도 신호 검출기'라는 뜻)")
    print(f"  timbre / full = {tim/full*100:.1f}%   "
          f"(높을수록 음색을 실제로 활용한다는 뜻)")
    if eng > full * 0.93:
        print("\n  -> 에너지 7차원만으로 거의 동등. 사실상 과도 신호 검출기다.")
        print("     하드 네거티브(방귀가 아닌 과도 소리) 추가가 필수.")
    else:
        print("\n  -> 음색 정보가 실질적으로 기여하고 있다.")


if __name__ == "__main__":
    main()
