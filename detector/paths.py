"""
프로젝트 경로 단일 정의
========================
경로를 스크립트마다 흩어 두면 폴더 구조가 바뀔 때마다 전부 고쳐야 한다.
여기 한 곳만 보면 되도록 모아 둔다.

구조:
    detector/
      data/
        raw/{fart, not_fart}     원본 녹음 (대체 불가)
        raw/urine_sim/           Deusto 모의 배뇨음 (펌프 1~50 ml/s, CC BY)
        raw/urine_real/          Freesound 실제 소변 녹음 (download_freesound.py)
        dataset_v4/              현행 학습 데이터셋 + 특징 캐시
        urine_v1/                소변 데이터셋 + 특징/스트림 캐시 (build_urine.py, build_urine_real.py)
      models/                    학습된 모델
      test_samples/              외부 검증용 클립
      *.py                       파이프라인 (서로 임포트하므로 평면 유지)

환경변수 FART_DS 로 데이터셋 버전을, URINE_DS 로 소변 데이터셋 위치를 바꿀 수 있다.
(기본 dataset_v4 / urine_v1. 절대경로도 된다.)
"""

import os

ROOT = os.path.dirname(os.path.abspath(__file__))

DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")
RAW_POS = os.path.join(RAW, "fart")
RAW_NEG = os.path.join(RAW, "not_fart")
RAW_URINE = os.path.join(RAW, "urine_sim")

DATASET = os.path.join(DATA, os.environ.get("FART_DS", "dataset_v4"))
URINE_DS = os.path.join(DATA, os.environ.get("URINE_DS", "urine_v1"))

MODELS = os.path.join(ROOT, "models")
TEST_SAMPLES = os.path.join(ROOT, "test_samples")


def model(name):
    """models/ 안의 파일 경로."""
    return os.path.join(MODELS, name)


def dataset(name):
    """data/ 안의 특정 데이터셋 경로."""
    return os.path.join(DATA, name)
