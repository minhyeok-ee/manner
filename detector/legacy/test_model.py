"""
학습된 모델 테스트 스크립트
============================
fart_classifier.py로 학습한 fart_model.joblib을 가지고
새로운 오디오 파일이 방귀인지 아닌지 판정해본다.

사용법:
    1) 파일 하나만 테스트
       python test_model.py --file test.wav

    2) 폴더 안의 여러 파일을 한 번에 테스트
       python test_model.py --folder test_samples

    3) 정답을 알고 있는 폴더로 정확도까지 확인하고 싶으면
       (폴더 구조: test_labeled/fart/*.wav, test_labeled/not_fart/*.wav)
       python test_model.py --labeled_folder test_labeled

주의: 이 스크립트는 fart_classifier.py와 같은 폴더에 있어야 한다
      (extract_features 함수를 그대로 가져다 씀)
"""

import os
import argparse
import joblib

from fart_classifier import extract_features, SAMPLE_RATE

MODEL_PATH = "fart_model.joblib"
VALID_EXT = (".wav", ".mp3", ".flac", ".ogg", ".m4a")


def load_model(model_path=MODEL_PATH):
    bundle = joblib.load(model_path)
    return bundle["model"], bundle["scaler"]


def predict_one(file_path, clf, scaler, threshold=0.5):
    feat = extract_features(file_path)
    if feat is None:
        return None, None
    feat_scaled = scaler.transform(feat.reshape(1, -1))
    prob = clf.predict_proba(feat_scaled)[0][1]  # 방귀일 확률
    is_fart = prob >= threshold
    return is_fart, prob


def test_single_file(file_path, threshold=0.5):
    clf, scaler = load_model()
    is_fart, prob = predict_one(file_path, clf, scaler, threshold)
    if prob is None:
        print(f"처리 실패: {file_path}")
        return
    label = "방귀 O" if is_fart else "방귀 X"
    print(f"{os.path.basename(file_path):30s}  확률: {prob:.3f}  판정: {label}")


def test_folder(folder_path, threshold=0.5):
    clf, scaler = load_model()
    files = sorted(f for f in os.listdir(folder_path) if f.lower().endswith(VALID_EXT))
    if not files:
        print("폴더에 오디오 파일이 없습니다.")
        return

    print(f"{'파일명':30s}  {'확률':>6s}  판정")
    print("-" * 55)
    for fname in files:
        fpath = os.path.join(folder_path, fname)
        is_fart, prob = predict_one(fpath, clf, scaler, threshold)
        if prob is None:
            print(f"{fname:30s}  실패")
            continue
        label = "방귀 O" if is_fart else "방귀 X"
        print(f"{fname:30s}  {prob:.3f}  {label}")


def test_labeled_folder(root_folder, threshold=0.5):
    """root_folder/fart, root_folder/not_fart 구조로 정답 라벨이 있는 경우
    정확도, 오분류 목록까지 같이 보여준다."""
    clf, scaler = load_model()

    label_map = {"fart": 1, "not_fart": 0}
    y_true, y_pred, wrong_cases = [], [], []

    for label_name, label_value in label_map.items():
        sub_folder = os.path.join(root_folder, label_name)
        if not os.path.isdir(sub_folder):
            print(f"경고: {sub_folder} 없음")
            continue
        for fname in sorted(os.listdir(sub_folder)):
            if not fname.lower().endswith(VALID_EXT):
                continue
            fpath = os.path.join(sub_folder, fname)
            is_fart, prob = predict_one(fpath, clf, scaler, threshold)
            if prob is None:
                continue
            pred_value = 1 if is_fart else 0
            y_true.append(label_value)
            y_pred.append(pred_value)
            if pred_value != label_value:
                wrong_cases.append((fpath, label_name, prob))

    if not y_true:
        print("테스트할 파일을 찾지 못했습니다.")
        return

    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    total = len(y_true)
    print(f"\n정확도: {correct}/{total} ({correct/total*100:.1f}%)")

    if wrong_cases:
        print(f"\n오분류된 파일 ({len(wrong_cases)}개):")
        for fpath, true_label, prob in wrong_cases:
            print(f"  {fpath}  (실제: {true_label}, 예측확률: {prob:.3f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, help="단일 파일 테스트")
    parser.add_argument("--folder", type=str, help="폴더 내 파일들 일괄 테스트 (라벨 없음)")
    parser.add_argument("--labeled_folder", type=str,
                         help="fart/not_fart 하위 폴더 구조로 정확도까지 확인")
    parser.add_argument("--threshold", type=float, default=0.5,
                         help="방귀로 판정할 확률 임계값 (기본 0.5)")
    args = parser.parse_args()

    if args.file:
        test_single_file(args.file, args.threshold)
    elif args.folder:
        test_folder(args.folder, args.threshold)
    elif args.labeled_folder:
        test_labeled_folder(args.labeled_folder, args.threshold)
    else:
        print("사용법: python test_model.py --file test.wav")
        print("       python test_model.py --folder test_samples")
        print("       python test_model.py --labeled_folder test_labeled")