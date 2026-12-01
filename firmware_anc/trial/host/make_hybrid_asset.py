"""하이브리드용 B 상쇄 파형 표: 스피커 출력을 낮은 대역만 남긴다
=================================================================
[왜] 2026-11-19 J2 실측에서 B 동기 상쇄는 150~350 Hz 만 줄였고(1.7~3.3 dB) 700 Hz 위는 오히려 2~3 dB 키웠다
     (휴대폰 재생과 보드의 시간 맞춤 오차 0.1~0.2 ms 는 1 kHz 에서 위상 70도쯤이다).
     그래서 상쇄 출력은 낮은 대역만 남기고, 그 위는 마스킹 음으로 덮는다 (펌웨어의 KNH 명령).

[무엇을 바꾸나] 표의 네 열(ref_off, ref_correction, dac, error_correction) 가운데 스피커 출력(dac)과 그 출력이
     J4 에 되돌아오는 예측(ref_correction)만 위상 지연이 없는 저역 통과(앞뒤로 두 번 거르기)로 거른다.
     J4 기준 파형(ref_off)과 J2 예측(error_correction)은 그대로 둔다: 보드가 재생마다 맞추는 필터(KnownSourceAdapt)는
     예전과 똑같이 구해지고, 그 필터를 거친 출력은 '예전 출력을 저역 통과한 것'과 같아진다 (선형 필터는 순서를 바꿔도 같다).

실행 (firmware_anc/trial 에서):
    python host/make_hybrid_asset.py                      # B_tracking150_900 -> B_hybrid350 (.pcm / .json)
    python host/make_hybrid_asset.py --cutoff 500         # B_hybrid500
출력의 crc32 는 펌웨어 J4Calibration.h 의 hybridCrc 목록에 있어야 보드가 KNH 명령을 받는다.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zlib

import numpy as np
from scipy import signal

FOLDER = Path(__file__).resolve().parent.parent
RATE = 52083 / 4          # 표는 네 프레임마다 한 행
ORDER = 4                 # 앞뒤로 두 번 거르므로 기울기는 8차, 차단 주파수에서 -6 dB


def lowpass(column, cutoff):
    sos = signal.butter(ORDER, cutoff, btype="lowpass", fs=RATE, output="sos")
    return signal.sosfiltfilt(sos, column.astype(np.float64), padlen=min(len(column) - 1, int(RATE)))


def band_rms(x, lo, hi):
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=RATE, output="sos")
    return float(np.sqrt(np.mean(signal.sosfiltfilt(sos, x.astype(np.float64)) ** 2)))


def main(argv=None):
    ap = argparse.ArgumentParser(description="하이브리드용 B 상쇄 파형 표 만들기 (스피커 출력을 낮은 대역만 남긴다)")
    ap.add_argument("--source", type=Path, default=FOLDER / "B_tracking150_900.json", help="원본 프로필 (.json, 같은 이름의 .pcm)")
    ap.add_argument("--cutoff", type=float, default=350.0, help="상쇄 출력을 남길 위쪽 끝 (Hz, -6 dB 지점)")
    ap.add_argument("--name", help="만들 이름 (기본 B_hybrid<cutoff>)")
    a = ap.parse_args(argv)
    if not 200 <= a.cutoff <= 2000:
        ap.error("--cutoff 는 200 ~ 2000 Hz")
    config = json.loads(a.source.read_text(encoding="utf-8-sig"))
    raw = a.source.with_suffix(".pcm").read_bytes()
    if hashlib.sha256(raw).hexdigest() != config["sha256"]:
        print("원본 .pcm 이 프로필의 sha256 과 다릅니다.")
        return 1
    if config.get("columns") != ["ref_off", "ref_correction", "dac", "error_correction"] or config.get("divisor") != 4:
        print("네 열짜리 적응 프로필(declared-known-source-adaptive-v2)이 필요합니다.")
        return 1
    table = np.frombuffer(raw, dtype="<i2").reshape(-1, 4).copy()
    limit = int(config.get("peak_drive_counts", 3900))
    before = table.copy()
    for col, bound in ((2, limit), (1, 32767)):
        table[:, col] = np.clip(np.rint(lowpass(before[:, col], a.cutoff)), -bound, bound).astype(np.int16)
    out = table.astype("<i2").tobytes()
    name = a.name or f"B_hybrid{a.cutoff:g}"
    dest = FOLDER / (name + ".json")
    crc = zlib.crc32(out) & 0xFFFFFFFF
    made = dict(config)
    made["sha256"] = hashlib.sha256(out).hexdigest()
    made["peak_drive_counts"] = int(np.max(np.abs(table[:, 2].astype(np.int32))))
    made["hybrid"] = dict(
        source_profile=a.source.name, source_pcm_sha256=config["sha256"],
        lowpass_hz=a.cutoff, lowpass="scipy.signal.butter(4, cutoff, fs=13020.75) + sosfiltfilt (zero phase, -6 dB at cutoff)",
        filtered_columns=["dac", "ref_correction"], crc32=f"{crc:08x}",
        note="ANC output band-limited for the hybrid test (KNH). Tracking calibration (J4 taps) is unchanged.")
    dest.with_suffix(".pcm").write_bytes(out)
    dest.write_text(json.dumps(made, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    drive0, drive1 = before[:, 2], table[:, 2]
    print(f"원본 {a.source.name}  crc32 {zlib.crc32(raw) & 0xFFFFFFFF:08x}  출력 최대 {int(np.max(np.abs(drive0.astype(np.int32))))}")
    print(f"만든 것 {dest.name}  crc32 {crc:08x}  출력 최대 {made['peak_drive_counts']}  ({len(table)}행)")
    print("스피커 출력(dac) 대역별 RMS (원본 -> 새 표):")
    for lo, hi in ((150, 350), (350, 700), (700, 1300), (1300, 3000)):
        r0, r1 = band_rms(drive0, lo, hi), band_rms(drive1, lo, hi)
        print(f"  {lo:5d}~{hi:<5d} Hz  {r0:8.1f} -> {r1:8.1f}   ({20 * np.log10(max(r1, 1e-9) / max(r0, 1e-9)):+6.1f} dB)")
    print(f"펌웨어 J4Calibration.h 의 hybridCrc 에 0x{crc:08x}u 가 있어야 한다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
