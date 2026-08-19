"""
원본 오디오 무손실 FLAC 변환
=============================
data/raw/{fart,not_fart} 의 WAV(44.1kHz 모노 PCM_16)를 FLAC으로 바꾼다.
무손실이라 음질 손실은 없고 용량은 대략 절반이 된다.

안전장치:
  - 변환 후 원본과 디코드 결과를 '샘플 단위로 완전 비교'해서 일치할 때만
    원본을 지운다. 하나라도 다르면 FLAC을 지우고 원본을 남긴다.
  - WAV가 아닌 파일(확장자만 .wav인 MPEG 등)은 건드리지 않고 건너뛴다.
  - 중단되어도 안전하다. 이미 변환된 것은 건너뛰고 이어서 진행한다.

실행:
    python to_flac.py --dry     # 무엇이 바뀔지만 확인
    python to_flac.py           # 변환 + 검증 + 원본 삭제
"""

import os
import sys
import argparse
import numpy as np
import soundfile as sf
from concurrent.futures import ProcessPoolExecutor

import paths

WORKERS = 8


def convert_one(args):
    """반환: (상태, 원본바이트, 결과바이트)
    상태: converted / skipped_exists / skipped_unreadable / failed_verify"""
    src, keep = args
    dst = os.path.splitext(src)[0] + ".flac"
    if os.path.exists(dst):
        return ("skipped_exists", 0, 0)
    try:
        x, sr = sf.read(src, dtype="int16", always_2d=True)
    except Exception:
        return ("skipped_unreadable", 0, 0)   # .wav 인데 실제로는 WAV가 아닌 파일

    try:
        sf.write(dst, x, sr, format="FLAC", subtype="PCM_16")
        y, sr2 = sf.read(dst, dtype="int16", always_2d=True)
    except Exception:
        if os.path.exists(dst):
            os.remove(dst)
        return ("failed_verify", 0, 0)

    # 무손실 검증: 샘플레이트와 전체 샘플이 완전히 같아야 한다
    if sr2 != sr or y.shape != x.shape or not np.array_equal(x, y):
        os.remove(dst)
        return ("failed_verify", 0, 0)

    a, b = os.path.getsize(src), os.path.getsize(dst)
    if not keep:
        os.remove(src)
    return ("converted", a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="변환 없이 대상만 확인")
    ap.add_argument("--keep", action="store_true", help="원본 WAV 유지")
    a = ap.parse_args()

    jobs = []
    for folder in (paths.RAW_POS, paths.RAW_NEG):
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith(".wav"):
                jobs.append((os.path.join(folder, f), a.keep))

    print(f"대상 WAV {len(jobs)}개")
    if a.dry:
        tot = sum(os.path.getsize(p) for p, _ in jobs)
        print(f"현재 총 {tot/2**30:.2f} GB -> FLAC 예상 약 {tot/2**30*0.55:.2f} GB")
        return

    stats = {"converted": 0, "skipped_exists": 0,
             "skipped_unreadable": 0, "failed_verify": 0}
    before = after = 0
    done = 0
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for st, x, y in ex.map(convert_one, jobs, chunksize=16):
            stats[st] += 1
            before += x
            after += y
            done += 1
            if done % 500 == 0:
                print(f"  {done}/{len(jobs)}  변환 {stats['converted']}  "
                      f"건너뜀 {stats['skipped_unreadable']}  "
                      f"검증실패 {stats['failed_verify']}", flush=True)

    print("\n" + "=" * 60)
    print("결과")
    print("=" * 60)
    for k, v in stats.items():
        print(f"  {k:22s} {v}")
    if before:
        print(f"\n  {before/2**30:.2f} GB -> {after/2**30:.2f} GB  "
              f"({(1-after/before)*100:.1f}% 절감)")
    if stats["failed_verify"]:
        print("\n  검증 실패분은 FLAC을 삭제하고 원본을 남겼습니다.")
    if stats["skipped_unreadable"]:
        print(f"  {stats['skipped_unreadable']}개는 WAV 형식이 아니라 "
              f"원본 그대로 두었습니다 (librosa가 읽을 수 있으므로 무해).")


if __name__ == "__main__":
    main()
