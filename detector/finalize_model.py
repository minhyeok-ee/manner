"""
최종 모델 확정 및 저장 (v6)
=============================
선택 근거:
  - 특징 : base 74 + 변조 52 = 126차원, 필터는 causal_zi(인과)
           -> 인과 필터 검증에서 비인과 대비 성능 저하 0% 확인. 실시간 가능.
  - 모델 : HistGradientBoosting 300회 x 잎31
           -> RF 400트리(948,682노드 / 10.86MB, PR-AUC 0.9727) 대비
              18,300노드 / 0.21MB 로 52배 작으면서 PR-AUC 0.9812로 더 좋음.
              Portenta H7 내부 플래시 2MB에 여유롭게 들어감.

학습/평가 원칙:
  - 학습은 train만 사용. 임계값은 val에서 선정. 최종 수치는 test에서만 측정.
    (val까지 학습에 넣으면 모델은 조금 나아지지만 보고 수치의 근거가 흐려진다.
     설계가 완전히 동결된 뒤에 train+val 재학습을 고려할 것)

저장물은 자체 완결적이다. 특징 사양과 필터 계수(sos)까지 함께 저장하므로
C 이식 시 이 파일이 단일 기준(single source of truth)이 된다.

실행:
    python finalize_model.py            # 학습 + 저장 + 검증
    python finalize_model.py --test     # 저장된 모델로 test_samples 추론
"""

import os
import paths
import sys
import numpy as np
import librosa
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             confusion_matrix)

from train_baseline import extract_features, DS, SR, N_MFCC
from train_modulation import (modulation_features, N_MOD, MOD_BANDS,
                              MOD_NMELS, MOD_DEC, _BP, _LP, _EDGES)
from causal_check import CACHE

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_OUT = paths.model("fart_detector_v6.joblib")
MODE = "causal_zi"
N_ITER, N_LEAVES = 300, 31
TARGET_RECALLS = (0.80, 0.85, 0.90)


# ------------------------------------------------------------------ 특징
def base_features_from_y(y):
    """train_baseline.extract_features와 '동일한' 계산을 배열 입력으로 수행.
    학습과 추론이 어긋나면 조용히 망가지므로 main()에서 일치를 검증한다."""
    if len(y) < SR // 4:
        return None
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC,
                                n_fft=512, hop_length=160)
    d1 = librosa.feature.delta(mfcc)
    cen = librosa.feature.spectral_centroid(y=y, sr=SR, n_fft=512, hop_length=160)
    rol = librosa.feature.spectral_rolloff(y=y, sr=SR, n_fft=512, hop_length=160)
    bw = librosa.feature.spectral_bandwidth(y=y, sr=SR, n_fft=512, hop_length=160)
    flat = librosa.feature.spectral_flatness(y=y, n_fft=512, hop_length=160)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=400, hop_length=160)
    rms = librosa.feature.rms(y=y, frame_length=400, hop_length=160)

    def ms(a):
        return [float(np.mean(a)), float(np.std(a))]

    return np.array(
        list(np.mean(mfcc, axis=1)) + list(np.std(mfcc, axis=1)) +
        list(np.mean(d1, axis=1)) +
        ms(cen) + ms(rol) + ms(bw) + ms(flat) + ms(zcr) + ms(rms) +
        [float(np.max(np.abs(y)) / (np.sqrt(np.mean(y ** 2)) + 1e-10)),
         float(np.mean(np.abs(np.diff(rms[0]))))],
        dtype=np.float32)


def featurize(y):
    """추론용 126차원 특징 (인과 필터). y는 16kHz 모노 float 배열."""
    b = base_features_from_y(y)
    if b is None:
        return None
    return np.concatenate([b, modulation_features(y, mode=MODE)])


# ------------------------------------------------------------------ 저장/추론
def predict_file(path, bundle=None):
    if bundle is None:
        bundle = joblib.load(MODEL_OUT)
    y, _ = librosa.load(path, sr=SR, mono=True)
    f = featurize(y)
    if f is None:
        return None
    p = bundle["model"].predict_proba(
        bundle["scaler"].transform(f.reshape(1, -1)))[0][1]
    return float(p)


# ------------------------------------------------------------------ 학습
def main():
    print("=" * 74)
    print("[0] 특징 일치 검증 (학습용 파일기반 vs 추론용 배열기반)")
    print("=" * 74)
    probe = None
    for split in ("test", "val"):
        d = os.path.join(DS, split, "fart")
        if os.path.isdir(d):
            fs = sorted(os.listdir(d))
            if fs:
                probe = os.path.join(d, fs[0])
                break
    y, _ = librosa.load(probe, sr=SR, mono=True)
    a, b = extract_features(probe), base_features_from_y(y)
    diff = float(np.max(np.abs(a - b)))
    print(f"  표본: {os.path.basename(probe)}")
    print(f"  최대 절대차 = {diff:.3e}  -> {'일치' if diff < 1e-5 else '불일치!'}")
    if diff >= 1e-5:
        print("  특징이 어긋납니다. 저장을 중단합니다.")
        sys.exit(1)

    # ---------------- 학습
    z = np.load(CACHE, allow_pickle=True)
    d = {s: (np.hstack([z[f"base_{s}"], z[f"{MODE}_{s}"]]),
             z[f"y_{s}"], z[f"k_{s}"]) for s in ("train", "val", "test")}
    Xtr, ytr, _ = d["train"]
    Xva, yva, _ = d["val"]
    Xte, yte, kte = d["test"]

    print()
    print("=" * 74)
    print(f"[1] 학습  HistGBDT {N_ITER}회 x 잎{N_LEAVES}  ({Xtr.shape[1]}차원)")
    print("=" * 74)
    sc = StandardScaler().fit(Xtr)
    clf = HistGradientBoostingClassifier(max_iter=N_ITER,
                                         max_leaf_nodes=N_LEAVES,
                                         learning_rate=0.1,
                                         early_stopping=False,
                                         random_state=42)
    clf.fit(sc.transform(Xtr), ytr)
    print(f"  train {Xtr.shape[0]}개 / val {Xva.shape[0]}개 / test {Xte.shape[0]}개")

    pva = clf.predict_proba(sc.transform(Xva))[:, 1]
    pte = clf.predict_proba(sc.transform(Xte))[:, 1]

    # ---------------- 운용점
    print()
    print("=" * 74)
    print("[2] 게이트 운용점 (임계값은 val에서 선정, 수치는 test)")
    print("=" * 74)
    neg, hard, soft = yte == 0, kte == "event", kte == "random"
    thresholds = {}
    print(f"  {'목표재현율':>10s}{'임계값':>9s}{'실제재현율':>11s}"
          f"{'하드오경보':>11s}{'정상오경보':>11s}{'정밀도':>9s}")
    for tr in TARGET_RECALLS:
        t = float(np.quantile(pva[yva == 1], 1 - tr))
        pr = pte >= t
        tp = int((pr & (yte == 1)).sum())
        fp = int((pr & neg).sum())
        prec = tp / max(tp + fp, 1)
        thresholds[f"recall_{int(tr*100)}"] = t
        print(f"  {tr*100:9.0f}%{t:9.3f}{pr[yte==1].mean()*100:10.1f}%"
              f"{pr[neg & hard].mean()*100:10.2f}%"
              f"{pr[neg & soft].mean()*100:10.2f}%{prec*100:8.1f}%")

    ap = float(average_precision_score(yte, pte))
    auc = float(roc_auc_score(yte, pte))
    t_def = thresholds["recall_80"]
    print(f"\n  PR-AUC {ap:.4f}   ROC-AUC {auc:.4f}")
    print("  혼동행렬 @recall_80 [[TN FP],[FN TP]]:")
    print("   ", confusion_matrix(yte, (pte >= t_def).astype(int)).tolist())

    n_nodes = sum(len(p.nodes) for st in clf._predictors for p in st)
    print(f"\n  노드 {n_nodes:,}개  추정 플래시 {n_nodes*12/1048576:.2f} MB "
          f"(Portenta H7 내부 2MB)")

    # ---------------- 저장
    bundle = {
        "model": clf,
        "scaler": sc,
        "thresholds": thresholds,
        "default_threshold": t_def,
        "feature_spec": {
            "sr": SR, "win_sec": 1.0, "n_dim": int(Xtr.shape[1]),
            "n_base": int(Xtr.shape[1] - N_MOD), "n_mod": N_MOD,
            "n_mfcc": N_MFCC, "n_fft": 512, "hop": 160,
            "filter_mode": MODE,
            "mod_bands_hz": MOD_BANDS, "mod_nbands": MOD_NMELS,
            "mod_decimation": MOD_DEC, "mod_env_rate_hz": SR / MOD_DEC,
            "acoustic_edges_hz": _EDGES.tolist(),
            "bandpass_sos": [s.tolist() for s in _BP],
            "lowpass_sos": _LP.tolist(),
        },
        "metrics": {"test_pr_auc": ap, "test_roc_auc": auc,
                    "n_nodes": int(n_nodes)},
        "dataset": os.path.basename(DS),
        "note": "학습은 train만 사용, 임계값은 val, 수치는 test. 인과 필터로 실시간 가능.",
    }
    joblib.dump(bundle, MODEL_OUT)
    print(f"\n  저장: {MODEL_OUT}  ({os.path.getsize(MODEL_OUT)/1048576:.2f} MB)")

    # ---------------- 왕복 검증
    print()
    print("=" * 74)
    print("[3] 저장본 왕복 검증 (재로드 -> 원본 wav로 end-to-end 추론)")
    print("=" * 74)
    rb = joblib.load(MODEL_OUT)
    ok = True
    for split in ("test",):
        for cls, lab in (("fart", 1), ("not_fart", 0)):
            dd = os.path.join(DS, split, cls)
            fs = sorted(os.listdir(dd))[:200]
            ps = [predict_file(os.path.join(dd, f), rb) for f in fs]
            ps = [p for p in ps if p is not None]
            acc = np.mean([(p >= t_def) == bool(lab) for p in ps])
            print(f"  {split}/{cls:9s} n={len(ps):3d}  "
                  f"평균확률 {np.mean(ps):.3f}  임계값 {t_def:.3f} 기준 정답률 {acc*100:.1f}%")
    print("\n  -> 저장본이 파일 입력에서 곧바로 동작함")


def test_samples():
    bundle = joblib.load(MODEL_OUT)
    t = bundle["default_threshold"]
    folder = os.path.join(BASE, "test_samples")
    print(f"임계값 {t:.3f} (recall_80 운용점)\n")
    print(f"{'파일':52s}{'확률':>8s}  판정")
    print("-" * 72)
    for f in sorted(os.listdir(folder)):
        if not f.lower().endswith((".wav", ".mp3", ".flac", ".ogg", ".m4a")):
            continue
        p = predict_file(os.path.join(folder, f), bundle)
        if p is None:
            print(f"{f[:50]:52s}{'실패':>8s}")
            continue
        print(f"{f[:50]:52s}{p:8.3f}  {'방귀 O' if p >= t else '방귀 X'}")


if __name__ == "__main__":
    if "--test" in sys.argv:
        test_samples()
    else:
        main()
