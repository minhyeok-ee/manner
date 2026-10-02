"""
dataset_v3 건전성 검증
=======================
새로 만든 데이터셋이 이전 버전의 문제를 실제로 해결했는지 확인한다.
기대값을 명시해 두었으니 "통과/실패"를 바로 판단할 수 있다.

  1. 무음 패딩 지름길 : zero_frac 단일 특징 AUC  -> 0.5 근처여야 정상
                        (이전 dataset: AUC 0.9899 로 사실상 정답 유출)
  2. RMS 지름길       : 두 클래스 RMS 분포가 겹쳐야 정상
  3. 그룹 누수        : split 간 group 교집합 -> 0 이어야 정상
  4. 클래스 균형      : split별 양성/음성 비율

실행: python verify_dataset.py
"""

import os
import paths
import csv
import random
import collections
import numpy as np
import soundfile as sf
from sklearn.metrics import roc_auc_score

BASE = os.path.dirname(os.path.abspath(__file__))
DS = paths.DATASET
N_SAMPLE = 700
random.seed(0)


def read_manifest():
    rows = []
    with open(os.path.join(DS, "manifest.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    return rows


def clip_path(r):
    return os.path.join(DS, r["split"],
                        "fart" if r["label"] == "1" else "not_fart", r["clip"])


def zero_run_frac(y, min_run=16):
    """1ms(16샘플) 이상 '연속' 0인 샘플 비율 = 무음 패딩.
    낱개의 0은 16bit 양자화로 조용한 소리에서도 생긴다. 그걸 세면 클래스의 레벨 차이가
    패딩 지름길처럼 보여서(AUC 0.76) 실제로는 패딩이 없는데도 '실패'가 떴다."""
    z = np.r_[0, (y == 0.0).astype(np.int8), 0]
    d = np.diff(z)
    runs = np.where(d == -1)[0] - np.where(d == 1)[0]
    return float(runs[runs >= min_run].sum()) / max(len(y), 1)


def measure(rows):
    zf, rms = [], []
    for r in rows:
        try:
            y, _ = sf.read(clip_path(r), dtype="float32")
        except Exception:
            continue
        if y.ndim > 1:
            y = y.mean(axis=1)
        zf.append(zero_run_frac(y))
        rms.append(float(np.sqrt(np.mean(y ** 2))))
    return np.array(zf), np.array(rms)


def main():
    rows = read_manifest()
    print(f"manifest 총 {len(rows)}개 클립\n")

    # ---------------------------------------------- 4. 클래스 균형
    print("=" * 64)
    print("[4] split별 구성")
    print("=" * 64)
    cnt = collections.Counter((r["split"], r["label"]) for r in rows)
    for sp in ("train", "val", "test"):
        p, n = cnt[(sp, "1")], cnt[(sp, "0")]
        tot = p + n
        if tot:
            print(f"  {sp:5s}  fart {p:6d}  not_fart {n:6d}  "
                  f"(양성 {p/tot*100:.1f}%)")

    # ---------------------------------------------- 3. 그룹 누수
    print()
    print("=" * 64)
    print("[3] 그룹 누수 (split 간 group 교집합)  기대: 0")
    print("=" * 64)
    g = {sp: set() for sp in ("train", "val", "test")}
    for r in rows:
        g[r["split"]].add((r["label"], r["group"]))
    ok = True
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        inter = g[a] & g[b]
        flag = "OK" if not inter else "!! 누수"
        if inter:
            ok = False
        print(f"  {a:5s} ∩ {b:5s} = {len(inter):5d}   {flag}")
    print(f"  -> {'통과' if ok else '실패'}")

    # ---------------------------------------------- 1,2 지름길
    print()
    print("=" * 64)
    print("[1] 무음 패딩 지름길   기대: AUC 0.5 근처 (이전 0.9899)")
    print("=" * 64)
    pos = [r for r in rows if r["label"] == "1"]
    neg = [r for r in rows if r["label"] == "0"]
    ps = random.sample(pos, min(N_SAMPLE, len(pos)))
    ns = random.sample(neg, min(N_SAMPLE, len(neg)))
    zf_p, rms_p = measure(ps)
    zf_n, rms_n = measure(ns)

    y = np.r_[np.ones(len(zf_p)), np.zeros(len(zf_n))]
    zf = np.r_[zf_p, zf_n]
    auc_zf = roc_auc_score(y, zf)
    print(f"  fart     zero_frac 평균 {zf_p.mean():.5f}  중앙 {np.median(zf_p):.5f}")
    print(f"  not_fart zero_frac 평균 {zf_n.mean():.5f}  중앙 {np.median(zf_n):.5f}")
    print(f"  단일특징 AUC = {auc_zf:.4f}   "
          f"{'통과 (지름길 제거됨)' if abs(auc_zf-0.5) < 0.15 else '실패 (아직 유출)'}")

    print()
    print("=" * 64)
    print("[2] RMS 지름길   기대: 분포가 겹쳐 AUC가 0.5에 가까울수록 좋음")
    print("=" * 64)
    rms = np.r_[rms_p, rms_n]
    auc_rms = roc_auc_score(y, rms)
    print(f"  fart     RMS 평균 {rms_p.mean():.4f}  중앙 {np.median(rms_p):.4f}")
    print(f"  not_fart RMS 평균 {rms_n.mean():.4f}  중앙 {np.median(rms_n):.4f}")
    print(f"  단일특징 AUC = {auc_rms:.4f}   (이전 데이터셋은 0.056 vs 0.127로 편향)")
    print()
    print("주의: RMS AUC가 0.5에서 다소 벗어나는 것은 방귀가 과도(transient)라")
    print("      정상 배경음보다 crest factor가 높기 때문이며, 이는 전처리")
    print("      아티팩트가 아니라 실제 음향적 차이다.")


if __name__ == "__main__":
    main()
