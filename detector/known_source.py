"""Load the measured, source-locked B demonstration into a Portenta H7."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import time
import zlib

import numpy as np
import serial

from anc_link import identify, stop_stream
from mcu_sound import command, fields


def wait_reply(board, prefix, wait=8.0):
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        line = board.readline().decode("ascii", "replace").strip()
        if line == prefix:
            return
        if line.startswith("ERR"):
            raise ValueError(line)
    raise TimeoutError(f"H7 응답 시간 초과 ({prefix})")


def download_trace(board, dest, fs, ref, error, digest):
    board.write(b"KT\n")
    header = None
    until = time.monotonic() + 5
    while time.monotonic() < until:
        line = board.readline().decode("ascii", "replace").strip()
        if line.startswith("OK KT "):
            header = {k: int(v) for k, v in fields(line).items()}
            break
        if line.startswith("ERR"):
            raise ValueError(line)
    if (header is None or header.get("stride") != 4 or header.get("bytes") != 12
            or not 0 < header.get("count", 0) <= 400000 or header.get("delay") != 96):
        raise ValueError(f"측정 파형 헤더를 확인할 수 없습니다 ({header}).")
    length = header["count"] * header["bytes"]
    trace = bytearray()
    until = time.monotonic() + 45
    while len(trace) < length and time.monotonic() < until:
        trace.extend(board.read(min(length - len(trace), 32768)))
    if len(trace) != length:
        raise TimeoutError("J2 실측 파형 다운로드가 중단됐습니다.")
    wait_reply(board, "OK END")
    meta = dict(**header, native_fs=fs, ref=ref, error=error, asset_sha256=digest,
                trace_sha256=hashlib.sha256(trace).hexdigest(),
                layout="little-endian: ref:i16 error:i16 dac:i16 gate_count:u16 source_index_q8:i32")
    with dest.open("xb") as handle:
        handle.write(trace)
    with Path(str(dest) + ".json").open("x", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)


def run(args, log):
    def show(line, verbose=False):
        if not verbose or args.raw:
            print(line, flush=True)
        if log is not None:
            print(line, file=log, flush=True)

    config = json.loads(args.profile.read_text(encoding="utf-8-sig"))
    if config.get("schema") != "declared-known-source-adaptive-v2" or config.get("columns") != ["ref_off", "ref_correction", "dac", "error_correction"]:
        raise ValueError("B 동기 시험의 네 채널 적응 보정 프로필이 필요합니다.")
    asset = args.profile.with_suffix(".pcm").read_bytes()
    digest = hashlib.sha256(asset).hexdigest()
    if digest != config["sha256"] or len(asset) % 8:
        raise ValueError("보정 파형의 크기 또는 SHA-256이 일치하지 않습니다.")
    table = np.frombuffer(asset, dtype="<i2").reshape(-1, 4)
    if not 2 <= len(table) <= 300000 or len(table) != config["frames"] or np.max(np.abs(table[:, 2].astype(np.int32))) > 4096:
        raise ValueError("파형 길이 또는 스피커 출력 범위가 잘못됐습니다.")
    if config["reference_audio_sha256"] != "616f9475900f91d630d04c21d637a3b97a5b27b104c971bd7cd8ff6275a0ff65":
        raise ValueError("이 시험에는 원본 02_urine_B.mp3의 보정 파형이 필요합니다.")
    fs, delay = config["native_fs"], config["digital_delay_frames"]
    ref, error = config["reference_channel"], config["target_channel"]
    if ref == error or ref not in range(1, 5) or error not in range(1, 5):
        raise ValueError("마이크 채널을 확인하세요.")
    if config["divisor"] != 4:
        raise ValueError("H7 데모 파형은 네 샘플마다 한 행을 사용합니다.")
    quiet = int(args.quiet_reference)
    if args.capture and (args.capture.exists() or Path(str(args.capture) + ".json").exists()):
        raise ValueError("측정 자료를 저장할 새 파일 이름이 필요합니다.")
    show("KNOWN_B " + json.dumps(dict(asset_sha256=digest, source_sha256=config["reference_audio_sha256"],
         quiet_reference=bool(quiet), fs=fs, digital_delay_frames=delay, frames=len(table),
         ref=ref, error=error), ensure_ascii=False))
    with serial.Serial(args.port, 2000000, timeout=.1, write_timeout=12) as board:
        info = identify(board)
        if fs != info["sample_rate_hz"] or delay != info["digital_delay_frames"]:
            raise ValueError("보정과 H7의 샘플레이트 또는 출력 지연이 다릅니다.")
        bulk = False
        try:
            crc = zlib.crc32(asset) & 0xffffffff
            command(board, f"KB4 {ref} {error} {len(table)} {crc:08x} {quiet}", "OK KB4")
            bulk = True
            for start in range(0, len(asset), 8192):
                chunk = asset[start:start + 8192]
                if board.write(chunk) != len(chunk):
                    raise OSError("시리얼 보정 파형 전송이 중단됐습니다.")
            wait_reply(board, "OK DATA", 15.0)
            bulk = False
            command(board, "KJ", "OK KJ")
            command(board, "KN", "OK KN")
            expected = dict(ready="1", fault="0", mode="known_B", controller="preview",
                            known_ref=str(ref), known_error=str(error), known_frames=str(len(table)),
                            known_quiet=str(quiet), known_adaptive="1")
            configured = False
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                line = board.readline().decode("ascii", "replace").strip()
                if line.startswith("ERR"):
                    raise ValueError(line)
                if line.startswith("SD1 "):
                    show(line)
                    values = fields(line)
                    configured = all(values.get(k) == v for k, v in expected.items())
                    break
            if not configured:
                raise RuntimeError("H7에서 B 동기 시험 설정을 확인하지 못했습니다.")
            mode = "무음 기준" if quiet else "동기 상쇄"
            show(f"B 재생 대기 · J{ref}에서 파형 확인 · J{error} {mode} 측정")
            began = last_data = time.monotonic()
            last_match = None
            while args.seconds is None or time.monotonic() - began < args.seconds:
                line = board.readline().decode("ascii", "replace").strip()
                if line:
                    last_data = time.monotonic()
                    show(line, verbose=line.startswith("METER "))
                    if line.startswith(("ERR", "AUDIO_FAULT")) or (line.startswith("SD1 ") and fields(line).get("fault") == "1"):
                        raise RuntimeError(line)
                    if ((line.startswith("METER ") and float(fields(line)["gate_fraction"]) > 0)
                            or (line.startswith("SD1 ") and fields(line).get("known_lock") == "1")):
                        last_match = time.monotonic()
                if args.capture and last_match is not None and time.monotonic() - last_match > 6:
                    download_trace(board, args.capture, fs, ref, error, digest)
                    show(f"J{error} 실측 파형 저장 · {args.capture}")
                    break
                if time.monotonic() - last_data > 6:
                    raise TimeoutError("H7 측정 수신이 중단됐습니다.")
        finally:
            if bulk and board.is_open:
                # Allow the binary parser to return to ASCII before X.
                time.sleep(3.3)
            if board.is_open:
                stop_stream(board)
                command(board, "U", "OK U calibrated=0")
                show("종료 · 스피커 정지 · 무음 소변 판정")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--port", default="COM6")
    parser.add_argument("--quiet-reference", action="store_true")
    parser.add_argument("--capture", type=Path, help="마지막 동기 구간 뒤 실측 파형을 다운로드하고 측정 종료")
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    try:
        with args.log.open("x", encoding="utf-8") if args.log else nullcontext() as log:
            run(args, log)
    except KeyboardInterrupt:
        pass
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"B 동기 시험을 시작하거나 유지하지 못했습니다. {exc}\n")


if __name__ == "__main__":
    main()
