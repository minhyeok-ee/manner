"""
변조 스펙트럼 특징 실험 (v5)
==============================
[문제] v4 결과: 하드 네거티브 오경보율 22.80% vs 정상 배경 9.19% (2.48배).
       특징이 1초 전체의 평균/표준편차뿐이라 시간 구조가 통째로 사라진다.
       문 닫는 소리와 방귀는 MFCC 평균/표준편차가 비슷할 수 있다.

[가설] 방귀를 방귀답게 만드는 건 정적 스펙트럼이 아니라 '진동 변조'다.
       살이 떨리며 20~200Hz 진폭 변조를 만든다. 단일 임펄스(문소리)는
       변조가 없어 평평하다. 이게 두 소리를 가르는 가장 직접적인 물리량.

[설계 핵심]
  1. 시간 해상도: hop=32 -> 프레임율 500Hz -> 변조 250Hz까지 관측 가능.
     (기존 hop=160은 프레임율 100Hz라 나이퀴스트 50Hz. 변조를 아예 못 봄)
  2. 레벨 불변: 대역별로 변조 스펙트럼을 정규화한다. 정규화하지 않으면
     그냥 에너지 특징이 하나 더 느는 것에 불과하다.

실행: python train_modulation.py
"""

import os
import csv
import numpy as np
import librosa
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             precision_recall_curve)

from train_baseline import extract_features, DS, SR

CACHE = os.path.join(DS, "features_v5.npz")

MOD_NMELS = 8                     # 음향 대역 수
MOD_BANDS = [(2, 8), (8, 20), (20, 40), (40, 80), (80, 150), (150, 250)]
N_MOD = MOD_NMELS * len(MOD_BANDS) + 4      # 48 + 전역요약 4 = 52
MOD_DEC = 32                      # 포락선 다운샘플 -> 500Hz (변조 250Hz까지)

# STFT로 포락선을 뽑으면 '분석 창 길이'가 변조 관측 한계를 정해버린다.
# n_fft=512(32ms)면 주기 10ms인 100Hz 변조가 창 안에서 평균돼 사라진다.
# 그래서 대역통과 필터 + 정류/저역통과로 포락선을 직접 뽑는다.
# 이러면 주파수 해상도와 시간 해상도의 트레이드오프에서 자유롭다.
from scipy.signal import butter, sosfiltfilt, sosfilt, sosfilt_zi

_EDGES = np.geomspace(100.0, 7000.0, MOD_NMELS + 1)
_BP = [butter(4, [_EDGES[i] / (SR / 2), _EDGES[i + 1] / (SR / 2)],
              btype="band", output="sos") for i in range(MOD_NMELS)]
_LP = butter(4, 250.0 / (SR / 2), btype="low", output="sos")


def _apply(sos, x, mode):
    """mode:
       noncausal - sosfiltfilt (영위상). 오프라인 전용, 실시간 불가.
       causal    - sosfilt, 상태 0으로 시작. 창 앞부분에 과도응답이 남아
                   실제 스트리밍보다 비관적(상태가 이어지지 않으므로).
       causal_zi - sosfilt, 첫 샘플로 상태를 초기화. 상태가 이어지는
                   실제 스트리밍에 더 가까운 근사."""
    if mode == "noncausal":
        return sosfiltfilt(sos, x)
    if mode == "causal":
        return sosfilt(sos, x)
    return sosfilt(sos, x, zi=sosfilt_zi(sos) * x[0])[0]


def modulation_features(y, sr=SR, mode="noncausal"):
    """각 음향 대역의 에너지 포락선을 다시 FFT해서 '떨림의 리듬'을 특징화."""
    if len(y) < 512:
        return np.zeros(N_MOD, dtype=np.float32)

    envs = []
    for sos in _BP:
        band = _apply(sos, y, mode)                     # 대역 분리
        e = _apply(_LP, np.abs(band), mode)             # 정류 + 저역통과 = 포락선
        envs.append(e[::MOD_DEC])
    env = np.asarray(envs)                              # (대역, 시간) @500Hz
    if env.shape[1] < 16:
        return np.zeros(N_MOD, dtype=np.float32)

    env = np.log1p(np.maximum(env, 0) * 100.0)          # 로그 압축
    env = env - env.mean(axis=1, keepdims=True)         # DC 제거
    w = np.hanning(env.shape[1])
    E = np.abs(np.fft.rfft(env * w, axis=1))            # (대역, 변조주파수)
    freqs = np.fft.rfftfreq(env.shape[1], d=MOD_DEC / sr)

    # 레벨 불변성: 대역별 총합으로 정규화 -> '어떤 리듬인가'만 남김
    tot = E.sum(axis=1, keepdims=True) + 1e-10
    En = E / tot

    feats = []
    for lo, hi in MOD_BANDS:
        m = (freqs >= lo) & (freqs < hi)
        feats.append(En[:, m].sum(axis=1) if m.any()
                     else np.zeros(MOD_NMELS))
    band_feats = np.concatenate(feats)                  # 6 x 8 = 48

    # 전역 요약: 대역 평균 변조 스펙트럼의 모양
    g = En.mean(axis=0)
    valid = (freqs >= 2) & (freqs <= 250)
    gv, fv = g[valid], freqs[valid]
    if gv.sum() <= 0:
        glob = np.zeros(4)
    else:
        gp = gv / gv.sum()
        peak_i = int(np.argmax(gv))
        glob = np.array([
            fv[peak_i],                                  # 피크 변조 주파수
            gv[peak_i] / (gv.mean() + 1e-10),             # 피크 뾰족함
            float(np.exp(np.mean(np.log(gv + 1e-10))) /
                  (gv.mean() + 1e-10)),                   # 평탄도
            float((fv * gp).sum()),                       # 변조 중심주파수
        ])
    return np.concatenate([band_feats, glob]).astype(np.float32)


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
    return np.concatenate([base, modulation_features(y)]), label, kind


def build_cache():
    if os.path.exists(CACHE):
        print(f"캐시 사용: {CACHE}")
        z = np.load(CACHE, allow_pickle=True)
        return {s: (z[f"X_{s}"], z[f"y_{s}"], z[f"k_{s}"])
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
        print(f"특징 추출 ({s}) {len(jobs)}개...")
        X, y, k = [], [], []
        with ProcessPoolExecutor() as ex:
            for o in ex.map(_work, jobs, chunksize=64):
                if o is None:
                    continue
                X.append(o[0]); y.append(o[1]); k.append(o[2])
        X, y, k = np.array(X), np.array(y), np.array(k)
        out[s] = (X, y, k)
        save[f"X_{s}"], save[f"y_{s}"], save[f"k_{s}"] = X, y, k
    np.savez_compressed(CACHE, **save)
    print(f"캐시 저장: {CACHE}")
    return out


def evaluate(name, idx, d):
    Xtr, ytr, _ = d["train"]
    Xva, yva, _ = d["val"]
    Xte, yte, kte = d["test"]
    sc = StandardScaler().fit(Xtr[:, idx])
    clf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                 class_weight="balanced_subsample",
                                 n_jobs=-1, random_state=42)
    clf.fit(sc.transform(Xtr[:, idx]), ytr)
    pva = clf.predict_proba(sc.transform(Xva[:, idx]))[:, 1]
    pte = clf.predict_proba(sc.transform(Xte[:, idx]))[:, 1]

    # 임계값은 val에서 F1 최대점으로 고른다 (test를 보고 고르면 부정행위)
    prec, rec, thr = precision_recall_curve(yva, pva)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    t = float(thr[min(int(np.argmax(f1)), len(thr) - 1)])

    ap = average_precision_score(yte, pte)
    neg = yte == 0
    fpr_hard = float((pte[neg & (kte == "event")] >= t).mean())
    fpr_soft = float((pte[neg & (kte == "random")] >= t).mean())
    rec_te = float((pte[yte == 1] >= t).mean())

    print(f"  {name:14s} ({len(idx):3d}차원)  PR-AUC {ap:.4f}  "
          f"ROC {roc_auc_score(yte, pte):.4f}  재현율 {rec_te*100:5.1f}%  |  "
          f"오경보 하드 {fpr_hard*100:5.2f}%  정상 {fpr_soft*100:5.2f}%  "
          f"비율 {fpr_hard/max(fpr_soft,1e-9):.2f}배")
    return ap, fpr_hard, fpr_soft


def main():
    d = build_cache()
    n = d["train"][0].shape[1]
    n_base = n - N_MOD
    BASE_I = list(range(n_base))
    MOD_I = list(range(n_base, n))
    ENERGY_I = [0, 20, 40, 70, 71, 72, 73]

    print(f"\n특징 {n}차원 = 기존 {n_base} + 변조 {N_MOD}")
    print(f"train {d['train'][0].shape} / test {d['test'][0].shape}")
    print("\n" + "=" * 100)
    print("변조 특징 효과 (임계값은 val F1 최대점, 하드=방귀 아닌 과도음)")
    print("=" * 100)
    _, h_b, s_b = evaluate("base(기존)", BASE_I, d)
    _, h_m, s_m = evaluate("modulation", MOD_I, d)
    _, h_e, s_e = evaluate("energy", ENERGY_I, d)
    _, h_f, s_f = evaluate("base+modul", list(range(n)), d)

    print("\n" + "=" * 100)
    print("해석")
    print("=" * 100)
    print(f"  하드 오경보율:  기존 {h_b*100:.2f}%  ->  변조추가 {h_f*100:.2f}%")
    print(f"  하드/정상 비율: 기존 {h_b/max(s_b,1e-9):.2f}배  ->  "
          f"변조추가 {h_f/max(s_f,1e-9):.2f}배")
    if h_f < h_b * 0.85:
        print("\n  -> 변조 특징이 하드 네거티브 오경보를 유의미하게 줄였다. 채택.")
    else:
        print("\n  -> 개선이 미미하다. 시간 구조를 직접 학습하는 CNN이 필요하다.")


if __name__ == "__main__":
    main()
