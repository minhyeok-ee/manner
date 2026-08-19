"""
dataset_v3 기반 정직한 베이스라인
==================================
이전 fart_classifier.py와의 차이:
  - 무작위 분할(X) -> manifest에 박혀 있는 그룹 단위 split을 그대로 사용
  - 정확도(X)      -> PR-AUC 중심. 게이트로 쓸 운용점(재현율/오경보율)까지 리포트
  - 22.05kHz/3초   -> 16kHz/1초 (임베디드 목표 사양)

주의: split을 여기서 다시 나누면 안 된다. dataset_v3를 만들 때 이미 원본 파일
      그룹 단위로 나눠 두었고, 여기서 재분할하면 그룹 누수가 되살아난다.

실행: python train_baseline.py
"""

import os
import paths
import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import librosa
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             precision_recall_curve, confusion_matrix,
                             classification_report)

BASE = os.path.dirname(os.path.abspath(__file__))
DS = paths.DATASET
SR = 16000
N_MFCC = 20
MODEL_OUT = paths.model(os.path.basename(DS).replace("dataset", "fart_model") + ".joblib")


# ---------------------------------------------------------------- 특징
def extract_features(path):
    """CMSIS-DSP로 이식 가능한 수준의 특징만 사용한다.
    (FFT -> mel filterbank -> DCT, 그리고 몇 가지 스펙트럼 통계)"""
    try:
        y, _ = librosa.load(path, sr=SR, mono=True)
    except Exception:
        return None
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
        # 과도(transient) 성질: crest factor와 에너지 변화율
        [float(np.max(np.abs(y)) / (np.sqrt(np.mean(y ** 2)) + 1e-10)),
         float(np.mean(np.abs(np.diff(rms[0]))))],
        dtype=np.float32)


def _work(args):
    path, label, group, kind = args
    f = extract_features(path)
    return None if f is None else (f, label, group, kind)


def load_split(rows, split):
    sel = [r for r in rows if r["split"] == split]
    jobs = [(os.path.join(DS, r["split"],
                          "fart" if r["label"] == "1" else "not_fart", r["clip"]),
             int(r["label"]), r["group"], r.get("kind", "")) for r in sel]
    X, y, g, k = [], [], [], []
    with ProcessPoolExecutor() as ex:
        for out in ex.map(_work, jobs, chunksize=64):
            if out is None:
                continue
            X.append(out[0]); y.append(out[1]); g.append(out[2]); k.append(out[3])
    return np.array(X), np.array(y), np.array(g), np.array(k)


# ---------------------------------------------------------------- 평가
def report(name, y, prob):
    ap = average_precision_score(y, prob)
    auc = roc_auc_score(y, prob)
    print(f"\n--- {name} ---")
    print(f"  PR-AUC (평균정밀도) : {ap:.4f}   <- 불균형 데이터의 주 지표")
    print(f"  ROC-AUC             : {auc:.4f}")
    print(f"  양성 비율           : {y.mean()*100:.1f}%")

    prec, rec, thr = precision_recall_curve(y, prob)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    i = int(np.argmax(f1))
    t_f1 = thr[min(i, len(thr) - 1)]
    print(f"  F1 최대점: F1={f1[i]:.3f}  정밀도={prec[i]:.3f}  "
          f"재현율={rec[i]:.3f}  (임계값 {t_f1:.3f})")

    # 게이트 운용점: ANC를 켜는 판단이므로 재현율을 우선하되 오경보를 본다
    print("  [게이트 운용점 후보]")
    for target in (0.80, 0.90, 0.95):
        idx = np.where(rec >= target)[0]
        if len(idx) == 0:
            continue
        j = idx[-1]
        t = thr[min(j, len(thr) - 1)]
        pred = (prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        fpr = fp / max(tn + fp, 1)
        print(f"    재현율 {target:.0%} 목표 -> 임계값 {t:.3f}  "
              f"정밀도 {prec[j]:.3f}  오경보율 {fpr*100:.2f}%")
    return ap, auc, float(t_f1)


def main():
    with open(os.path.join(DS, "manifest.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    print(f"manifest {len(rows)}개 클립 로드")

    print("\n특징 추출 중 (train)...")
    Xtr, ytr, gtr, ktr = load_split(rows, "train")
    print(f"  train {Xtr.shape}  양성 {ytr.sum()}  그룹 {len(set(gtr))}")

    print("특징 추출 중 (val)...")
    Xva, yva, _, kva = load_split(rows, "val")
    print("특징 추출 중 (test)...")
    Xte, yte, _, kte = load_split(rows, "test")
    print(f"  val {Xva.shape} / test {Xte.shape}")

    scaler = StandardScaler().fit(Xtr)
    clf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                 class_weight="balanced_subsample",
                                 n_jobs=-1, random_state=42)
    print("\n학습 중...")
    clf.fit(scaler.transform(Xtr), ytr)

    p_va = clf.predict_proba(scaler.transform(Xva))[:, 1]
    p_te = clf.predict_proba(scaler.transform(Xte))[:, 1]

    print("\n" + "=" * 64)
    print("평가 결과 (그룹 분할 기준 = 정직한 성능)")
    print("=" * 64)
    report("VAL", yva, p_va)
    ap, auc, t = report("TEST", yte, p_te)

    print("\n--- TEST 상세 (val에서 고른 F1 최대 임계값 적용) ---")
    _, _, t_val = report("VAL(임계값 선정용)", yva, p_va)
    pred = (p_te >= t_val).astype(int)
    print(classification_report(yte, pred, target_names=["not_fart", "fart"],
                                digits=3))
    print("혼동 행렬 [[TN FP],[FN TP]]:\n", confusion_matrix(yte, pred))

    # ---- 핵심 진단: 음성 종류별 오경보율 (하드 vs 정상 배경)
    print("\n" + "=" * 64)
    print("음성 종류별 오경보율 (임계값 %.3f)" % t_val)
    print("=" * 64)
    neg = yte == 0
    for kind, desc in (("event", "하드 네거티브 (방귀 아닌 과도음)"),
                       ("random", "정상 배경음")):
        m = neg & (kte == kind)
        if m.sum() == 0:
            continue
        fpr = float((p_te[m] >= t_val).mean())
        print(f"  {desc:32s} n={m.sum():5d}  오경보율 {fpr*100:6.2f}%")
    m_all = neg
    print(f"  {'전체 음성':32s} n={m_all.sum():5d}  "
          f"오경보율 {float((p_te[m_all] >= t_val).mean())*100:6.2f}%")
    print("\n  -> 하드 쪽이 정상 배경보다 훨씬 높으면 여전히 '과도 신호 검출기'다.")

    joblib.dump({"model": clf, "scaler": scaler, "sr": SR,
                 "n_mfcc": N_MFCC, "threshold": t_val}, MODEL_OUT)
    print(f"\n모델 저장: {MODEL_OUT}")

    imp = clf.feature_importances_
    print("\n상위 기여 특징 인덱스:", np.argsort(imp)[::-1][:10].tolist())


if __name__ == "__main__":
    main()
