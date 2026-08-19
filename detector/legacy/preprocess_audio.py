"""
오디오 데이터 전처리 / 표준화 스크립트 v2
==========================================
상황:
    - fart/       : 1.wav, 2.wav ... 5초 내외의 짧은 클립 다수
    - not_fart/    : 이름 무작위, 10초~1분까지 다양한 길이

전략:
    - fart 클립: 무음 트리밍 후 고정 길이(TARGET_DURATION_SEC)로 맞춤
    - not_fart 클립: 고정 길이 청크로 "잘라서 여러 개"로 분할
      (긴 파일 하나 -> 여러 학습 샘플, 데이터 손실 없이 다양성 확보)
    - 청크 중 거의 무음인 구간은 자동으로 스킵 (쓸모없는 샘플 방지)

필요 라이브러리: librosa, soundfile, numpy
설치: pip install librosa soundfile numpy --break-system-packages

실행 전 폴더 구조 (현재 디렉토리 기준):
    fart/
        1.wav
        2.wav
        ...
    not_fart/
        아무이름1.wav
        random_name_2.wav
        ...

실행 후 결과:
    data/
        fart/
            fart_0001.wav ...
        not_fart/
            not_fart_0001.wav ...   (긴 파일 하나당 여러 개 생성됨)
"""

import os
import numpy as np
import librosa
import soundfile as sf

SR = 22050
TARGET_DURATION_SEC = 3.0          # 최종 학습에 쓸 클립 길이
CHUNK_HOP_SEC = 3.0                # not_fart를 자를 때 간격 (겹침 없이 순차 분할)
TOP_DB_FOR_TRIM = 25
MIN_RMS_ENERGY = 0.003             # 이 값보다 에너지가 낮으면 "거의 무음"으로 간주해 스킵
VALID_EXT = (".wav", ".mp3", ".flac", ".ogg", ".m4a")


def normalize_audio(y):
    peak = np.max(np.abs(y)) if len(y) > 0 else 0
    if peak > 0:
        y = y / peak * 0.95
    return y


def fix_length(y, sr, duration):
    """길이를 target_length로 고정 (짧으면 패딩, 길면 자르기)"""
    target_length = int(sr * duration)
    if len(y) > target_length:
        y = y[:target_length]
    elif len(y) < target_length:
        y = np.pad(y, (0, target_length - len(y)), mode="constant")
    return y


def process_fart_folder(src_folder, dst_folder, sr=SR, duration=TARGET_DURATION_SEC):
    """짧은 클립(방귀소리): 트림 + 정규화 + 길이 고정만 적용"""
    os.makedirs(dst_folder, exist_ok=True)
    count = 0
    for fname in sorted(os.listdir(src_folder)):
        if not fname.lower().endswith(VALID_EXT):
            continue
        src_path = os.path.join(src_folder, fname)
        try:
            y, _ = librosa.load(src_path, sr=sr, mono=True)
            y_trimmed, _ = librosa.effects.trim(y, top_db=TOP_DB_FOR_TRIM)
            if len(y_trimmed) > 0:
                y = y_trimmed
            y = normalize_audio(y)
            y = fix_length(y, sr, duration)

            count += 1
            out_path = os.path.join(dst_folder, f"fart_{count:05d}.wav")
            sf.write(out_path, y, sr, subtype="PCM_16")
        except Exception as e:
            print(f"실패: {src_path} -> {e}")

    print(f"[fart] {count}개 파일 생성 -> {dst_folder}")
    return count


def process_not_fart_folder(src_folder, dst_folder, sr=SR,
                             duration=TARGET_DURATION_SEC, hop=CHUNK_HOP_SEC):
    """긴 파일(그 외 소리): 여러 청크로 분할"""
    os.makedirs(dst_folder, exist_ok=True)
    count = 0
    skipped_silent = 0
    hop_length_samples = int(sr * hop)
    chunk_length_samples = int(sr * duration)

    for fname in sorted(os.listdir(src_folder)):
        if not fname.lower().endswith(VALID_EXT):
            continue
        src_path = os.path.join(src_folder, fname)
        try:
            y, _ = librosa.load(src_path, sr=sr, mono=True)

            # 파일 전체를 hop 간격으로 순차 분할 (겹침 없음)
            n_samples = len(y)
            start = 0
            while start < n_samples:
                end = start + chunk_length_samples
                chunk = y[start:end]

                # 마지막 청크가 너무 짧으면 스킵 (예: 절반도 안 남았으면)
                if len(chunk) < chunk_length_samples * 0.5:
                    break

                chunk = fix_length(chunk, sr, duration)

                # 거의 무음인 청크는 학습에 의미가 없으므로 스킵
                rms = np.sqrt(np.mean(chunk ** 2))
                if rms < MIN_RMS_ENERGY:
                    skipped_silent += 1
                    start += hop_length_samples
                    continue

                chunk = normalize_audio(chunk)

                count += 1
                out_path = os.path.join(dst_folder, f"not_fart_{count:05d}.wav")
                sf.write(out_path, chunk, sr, subtype="PCM_16")

                start += hop_length_samples

        except Exception as e:
            print(f"실패: {src_path} -> {e}")

    print(f"[not_fart] {count}개 청크 생성, 무음이라 스킵한 청크 {skipped_silent}개 -> {dst_folder}")
    return count


def process_all(fart_src="fart", not_fart_src="not_fart", out_dir="data"):
    fart_count = process_fart_folder(fart_src, os.path.join(out_dir, "fart"))
    not_fart_count = process_not_fart_folder(not_fart_src, os.path.join(out_dir, "not_fart"))

    print(f"\n=== 최종 데이터셋 ===")
    print(f"fart: {fart_count}개")
    print(f"not_fart: {not_fart_count}개")

    ratio = not_fart_count / fart_count if fart_count else 0
    print(f"비율(not_fart/fart): {ratio:.2f}")
    if ratio > 3 or ratio < 0.3:
        print("경고: 두 클래스 비율이 많이 불균형합니다. "
              "학습 시 class_weight='balanced' 옵션이 들어있는지 확인하거나, "
              "많은 쪽에서 일부만 샘플링해서 맞추는 것을 고려하세요.")


if __name__ == "__main__":
    # 현재 디렉토리 기준 fart/, not_fart/ 폴더를 읽어서 data/ 폴더에 표준화된 결과 생성
    process_all(fart_src="fart", not_fart_src="not_fart", out_dir="data")