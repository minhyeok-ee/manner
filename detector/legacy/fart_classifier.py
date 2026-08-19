"""
방귀소리 판별 모델 학습 파이프라인
====================================
필요 라이브러리: librosa, numpy, scikit-learn, joblib
설치: pip install librosa numpy scikit-learn joblib --break-system-packages

폴더 구조 예시:
    data/
        fart/        <- 방귀소리 wav 파일들
        not_fart/    <- 그 외 소리 wav 파일들
"""

import os
import random
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import joblib

SAMPLE_RATE = 22050
N_MFCC = 20


def extract_features(file_path, sr=SAMPLE_RATE, n_mfcc=N_MFCC):
    """오디오 파일 하나에서 특징 벡터를 추출한다."""
    y, sr = librosa.load(file_path, sr=sr)

    # 무음 구간 제거 (녹음 앞뒤 여백 정리)
    y, _ = librosa.effects.trim(y, top_db=25)
    if len(y) == 0:
        return None

    # 1) MFCC (평균 + 표준편차)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    # 2) Spectral 특징
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)

    features = np.concatenate([
        mfcc_mean, mfcc_std,
        [np.mean(centroid), np.std(centroid)],
        [np.mean(rolloff), np.std(rolloff)],
        [np.mean(bandwidth), np.std(bandwidth)],
        [np.mean(zcr), np.std(zcr)],
        [np.mean(rms), np.std(rms)],
    ])
    return features


def build_dataset(data_dir, max_ratio=1.5, seed=42):
    """data_dir/fart, data_dir/not_fart 폴더를 읽어 X, y 생성

    max_ratio: not_fart 개수가 fart 개수의 몇 배까지 허용할지.
               초과하면 랜덤으로 max_ratio배만큼만 샘플링해서 균형을 맞춘다.
    """
    label_map = {"fart": 1, "not_fart": 0}
    file_lists = {}

    for label_name in label_map:
        folder = os.path.join(data_dir, label_name)
        if not os.path.isdir(folder):
            print(f"경고: {folder} 폴더가 없습니다.")
            file_lists[label_name] = []
            continue
        files = [f for f in os.listdir(folder)
                  if f.lower().endswith((".wav", ".mp3", ".flac", ".ogg"))]
        file_lists[label_name] = files

    n_fart = len(file_lists["fart"])
    n_not_fart = len(file_lists["not_fart"])
    print(f"원본 개수 -> fart: {n_fart}, not_fart: {n_not_fart}")

    # not_fart가 fart의 max_ratio배를 넘으면 랜덤 다운샘플링
    cap = int(n_fart * max_ratio)
    if n_not_fart > cap and cap > 0:
        random.seed(seed)
        file_lists["not_fart"] = random.sample(file_lists["not_fart"], cap)
        print(f"not_fart를 {cap}개로 다운샘플링 (비율 {max_ratio}배 기준)")

    X, y = [], []
    for label_name, label_value in label_map.items():
        folder = os.path.join(data_dir, label_name)
        for fname in file_lists[label_name]:
            fpath = os.path.join(folder, fname)
            try:
                feat = extract_features(fpath)
                if feat is not None:
                    X.append(feat)
                    y.append(label_value)
            except Exception as e:
                print(f"실패: {fpath} -> {e}")

    return np.array(X), np.array(y)


def train(data_dir="data", model_out="fart_model.joblib"):
    print("데이터셋 구성 중...")
    X, y = build_dataset(data_dir)
    print(f"총 샘플 수: {len(y)}  (방귀: {sum(y==1)}, 그 외: {sum(y==0)})")

    if len(y) < 10:
        print("데이터가 너무 적습니다. 최소 수십~수백 개는 모으는 것을 권장합니다.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        class_weight="balanced",  # 데이터 불균형 대비
        random_state=42,
    )
    clf.fit(X_train_scaled, y_train)

    y_pred = clf.predict(X_test_scaled)
    print("\n=== 평가 결과 ===")
    print(classification_report(y_test, y_pred, target_names=["not_fart", "fart"]))
    print("혼동 행렬:\n", confusion_matrix(y_test, y_pred))

    joblib.dump({"model": clf, "scaler": scaler}, model_out)
    print(f"\n모델 저장 완료: {model_out}")


def predict(file_path, model_path="fart_model.joblib", threshold=0.5):
    """새로운 오디오 파일에 대해 방귀 여부 예측"""
    bundle = joblib.load(model_path)
    clf, scaler = bundle["model"], bundle["scaler"]

    feat = extract_features(file_path)
    if feat is None:
        return None

    feat_scaled = scaler.transform(feat.reshape(1, -1))
    prob = clf.predict_proba(feat_scaled)[0][1]  # 방귀일 확률
    is_fart = prob >= threshold

    print(f"파일: {file_path}")
    print(f"방귀일 확률: {prob:.3f}  ->  판정: {'방귀 O' if is_fart else '방귀 X'}")
    return is_fart, prob


if __name__ == "__main__":
    # 사용 예시
    # 1) 학습:  train(data_dir="data")
    # 2) 예측:  predict("test_sound.wav")
    train(data_dir="data")