"""
인과 필터 검증 (임베디드 이식 전제 조건)
==========================================
[문제] 변조 특징이 쓰는 sosfiltfilt는 순방향+역방향 영위상 필터라
       '비인과적'이다. 미래 샘플을 봐야 하므로 실시간 스트리밍에서는
       구현할 수 없다. Portenta H7에 올리려면 인과 필터여야 한다.

[검증] 같은 파이프라인을 인과 필터로 바꿔도 성능이 유지되는가?
       우리는 포락선의 '크기 스펙트럼'만 쓰므로 위상 왜곡 영향이 작을
       것으로 기대되지만, 확인 전에는 가정일 뿐이다.

  noncausal : sosfiltfilt. 현재 방식. 실시간 불가.
  causal    : sosfilt, 상태 0에서 시작. 창 앞에 과도응답이 남아
              실제 스트리밍보다 비관적 (실제로는 상태가 이어짐).
  causal_zi : sosfilt, 첫 샘플로 상태 초기화. 스트리밍에 더 가까운 근사.

정렬 오류를 막기 위해 네 가지를 한 번의 패스에서 함께 계산한다.

실행: python causal_check.py
"""

import os
import csv
import numpy as np
import librosa
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

from train_baseline import extract_features, DS, SR
from train_modulation import modulation_features, N_MOD

CACHE = os.path.join(DS, "features_causal.npz")
MODES = ["noncausal", "causal", "causal_zi"]
TARGET_RECALLS = (0.80, 0.85, 0.90)


def _work(args):
    path, label, kind = args
    try:
        y, _ = librosa.load(path, sr=SR, mono=True)
    except Exception:
        return None
    if len(y) < SR // 4:
        return None
    base = extract_features(path)
    if base is None:
        return None
    mods = [modulation_features(y, mode=m) for m in MODES]
    return base, mods, label, kind


def build_cache():
    if os.path.exists(CACHE):
        print(f"캐시 사용: {CACHE}")
        z = np.load(CACHE, allow_pickle=True)
        return {s: {"base": z[f"base_{s}"],
                    **{m: z[f"{m}_{s}"] for m in MODES},
                    "y": z[f"y_{s}"], "k": z[f"k_{s}"]}
                for s in ("train", "val", "test")}

    with open(os.path.join(DS, "manifest.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out, save = {}, {}
    for s in ("train", "val", "test"):
        sel = [r for r in rows if r["split"] == s]
        jobs = [(os.path.join(DS, s,
                              "fart" if r["label"] == "1" else "not_fart",
                              r["clip"]), int(r["label"]), r.get("kind", ""))
                for r in sel]
        print(f"특징 추출 ({s}) {len(jobs)}개  x {len(MODES)}가지 필터모드...")
        B, M, Y, K = [], [[] for _ in MODES], [], []
        with ProcessPoolExecutor() as ex:
            for o in ex.map(_work, jobs, chunksize=64):
                if o is None:
                    continue
                B.append(o[0])
                for i in range(len(MODES)):
                    M[i].append(o[1][i])
                Y.append(o[2]); K.append(o[3])
        d = {"base": np.array(B), "y": np.array(Y), "k": np.array(K)}
        for i, m in enumerate(MODES):
            d[m] = np.array(M[i])
        out[s] = d
        save[f"base_{s}"], save[f"y_{s}"], save[f"k_{s}"] = d["base"], d["y"], d["k"]
        for m in MODES:
            save[f"{m}_{s}"] = d[m]
    np.savez_compressed(CACHE, **save)
    print(f"캐시 저장: {CACHE}")
    return out


def run(mode, d):
    Xtr = np.hstack([d["train"]["base"], d["train"][mode]])
    Xva = np.hstack([d["val"]["base"], d["val"][mode]])
    Xte = np.hstack([d["test"]["base"], d["test"][mode]])
    ytr, yva, yte = d["train"]["y"], d["val"]["y"], d["test"]["y"]
    kte = d["test"]["k"]

    sc = StandardScaler().fit(Xtr)
    clf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                 class_weight="balanced_subsample",
                                 n_jobs=-1, random_state=42)
    clf.fit(sc.transform(Xtr), ytr)
    pva = clf.predict_proba(sc.transform(Xva))[:, 1]
    pte = clf.predict_proba(sc.transform(Xte))[:, 1]

    ap = average_precision_score(yte, pte)
    auc = roc_auc_score(yte, pte)
    print(f"\n  [{mode}]  PR-AUC {ap:.4f}   ROC-AUC {auc:.4f}")
    neg, hard, soft = yte == 0, kte == "event", kte == "random"
    res = {}
    for tr in TARGET_RECALLS:
        t = float(np.quantile(pva[yva == 1], 1 - tr))
        pr = pte >= t
        res[tr] = (pr[yte == 1].mean(), pr[neg & hard].mean(),
                   pr[neg & soft].mean())
        print(f"     목표재현율 {tr*100:.0f}% -> 실제 {res[tr][0]*100:5.1f}%  "
              f"하드 오경보 {res[tr][1]*100:6.2f}%  정상 {res[tr][2]*100:6.2f}%")
    return ap, res


def main():
    d = build_cache()
    print(f"\ntrain {d['train']['base'].shape[0]}개 / "
          f"test {d['test']['base'].shape[0]}개")
    print("\n" + "=" * 78)
    print("필터 모드별 성능 (base 74 + 변조 52 = 126차원)")
    print("=" * 78)
    out = {m: run(m, d) for m in MODES}

    print("\n" + "=" * 78)
    print("판정")
    print("=" * 78)
    ap0 = out["noncausal"][0]
    print(f"  {'모드':12s}{'PR-AUC':>10s}{'비인과 대비':>12s}"
          f"{'하드오경보@83%':>16s}")
    for m in MODES:
        ap, res = out[m]
        print(f"  {m:12s}{ap:10.4f}{ap/ap0*100:11.1f}%"
              f"{res[0.80][1]*100:15.2f}%")
    worst = min(out[m][0] for m in ("causal", "causal_zi"))
    if worst > ap0 * 0.97:
        print("\n  -> 인과 필터로 바꿔도 성능이 유지된다. 임베디드 이식 가능.")
    else:
        print("\n  -> 인과 필터에서 성능이 떨어진다. 설계 재검토 필요.")


if __name__ == "__main__":
    main()
