"""
모델 압축 실험 (Portenta H7 플래시 2MB 제약)
=============================================
현재 RandomForest(400트리, 무제한 깊이)는 노드 1,356,406개로 추정 15.5MB.
내부 플래시 2MB를 7.8배 초과한다.

깊이/트리수를 제약하거나 부스팅으로 바꾸면 노드 수를 크게 줄일 수 있다.
성능을 얼마나 잃는지 측정해서 '2MB 안에 드는 최선'을 찾는다.

특징은 causal_zi(실시간 가능한 인과 필터) 기준으로 평가한다.
실행: python model_size.py
"""

import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score

from causal_check import CACHE, MODES

BYTES_PER_NODE = 12          # 특징idx2 + 임계값4 + 자식4 + 값2
FLASH_LIMIT = 2 * 1024 * 1024
MODE = "causal_zi"
TARGET_RECALL = 0.80


def load():
    z = np.load(CACHE, allow_pickle=True)
    d = {}
    for s in ("train", "val", "test"):
        d[s] = (np.hstack([z[f"base_{s}"], z[f"{MODE}_{s}"]]),
                z[f"y_{s}"], z[f"k_{s}"])
    return d


def n_nodes(clf):
    if hasattr(clf, "estimators_"):
        return sum(t.tree_.node_count for t in clf.estimators_)
    total = 0
    for stage in clf._predictors:
        for p in stage:
            total += len(p.nodes)
    return total


def evaluate(name, clf, d, sc):
    Xtr, ytr, _ = d["train"]
    Xva, yva, _ = d["val"]
    Xte, yte, kte = d["test"]
    clf.fit(sc.transform(Xtr), ytr)
    pva = clf.predict_proba(sc.transform(Xva))[:, 1]
    pte = clf.predict_proba(sc.transform(Xte))[:, 1]

    ap = average_precision_score(yte, pte)
    t = float(np.quantile(pva[yva == 1], 1 - TARGET_RECALL))
    pr = pte >= t
    neg = yte == 0
    rec = pr[yte == 1].mean()
    hard = pr[neg & (kte == "event")].mean()
    nodes = n_nodes(clf)
    mb = nodes * BYTES_PER_NODE / 1048576
    fit = "OK " if nodes * BYTES_PER_NODE <= FLASH_LIMIT else "초과"
    print(f"  {name:34s}{nodes:>10,}{mb:8.2f}MB {fit}"
          f"{ap:9.4f}{rec*100:8.1f}%{hard*100:9.2f}%")
    return ap, nodes, hard


def main():
    d = load()
    sc = StandardScaler().fit(d["train"][0])
    print(f"특징: base + {MODE}  ({d['train'][0].shape[1]}차원)")
    print("=" * 96)
    print(f"  {'모델':34s}{'노드수':>10s}{'추정크기':>11s}{'2MB':>5s}"
          f"{'PR-AUC':>9s}{'재현율':>8s}{'하드오경보':>10s}")
    print("=" * 96)

    print("-- 기준선 (현재) --")
    evaluate("RF 400트리 무제한",
             RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                    class_weight="balanced_subsample",
                                    n_jobs=-1, random_state=42), d, sc)

    print("-- RandomForest 제약 --")
    for n_est, depth, leaf in [(200, 16, 4), (100, 14, 8), (60, 12, 16),
                               (40, 10, 24), (30, 8, 32)]:
        evaluate(f"RF {n_est}트리 깊이{depth} leaf{leaf}",
                 RandomForestClassifier(n_estimators=n_est, max_depth=depth,
                                        min_samples_leaf=leaf,
                                        class_weight="balanced_subsample",
                                        n_jobs=-1, random_state=42), d, sc)

    print("-- Gradient Boosting (파라미터 효율이 높음) --")
    for it, leaves in [(300, 31), (200, 31), (150, 15), (100, 15), (80, 8)]:
        evaluate(f"HistGBDT {it}회 잎{leaves}",
                 HistGradientBoostingClassifier(max_iter=it,
                                                max_leaf_nodes=leaves,
                                                learning_rate=0.1,
                                                early_stopping=False,
                                                random_state=42), d, sc)

    print("=" * 96)
    print("참고: 2MB는 Portenta H7 '내부' 플래시. 보드에는 외부 NOR 16MB도 있으나")
    print("      접근이 느려 실시간 추론에는 내부에 두는 편이 안전하다.")


if __name__ == "__main__":
    main()
