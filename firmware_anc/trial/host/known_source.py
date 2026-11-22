"""Load the measured, source-locked B demonstration into a Portenta H7."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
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


def download_trace(board, dest, fs, ref, error, digest, requested_output_percent=100,
                   known_output_percent=None, known_band_spill=None, crossover_metadata=None):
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
                requested_output_percent=requested_output_percent,
                trace_sha256=hashlib.sha256(trace).hexdigest(),
                layout="little-endian: ref:i16 error:i16 dac:i16 gate_count:u16 source_index_q8:i32")
    if known_output_percent is not None:
        meta["known_output_percent"] = known_output_percent
    if known_band_spill is not None:
        meta["known_band_spill"] = known_band_spill
    if crossover_metadata:
        meta.update(crossover_metadata)
    with dest.open("xb") as handle:
        handle.write(trace)
    with Path(str(dest) + ".json").open("x", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)


def capture_progress(line):
    """Return the H7 native frame counter and any evidence of a lock this run."""
    if line.startswith("SD1 "):
        values = fields(line)
        if values.get("mode") == "known_B":
            # A lock can start and end between two one-second status reports.
            matched = (values["known_lock"] == "1" or int(values["known_n"]) > 0
                       or int(values["known_driven"]) > 0)
            return int(values["rx"]), matched
    elif line.startswith("METER "):
        values = fields(line)
        return int(values["end"]), float(values["gate_fraction"]) > 0
    return None, False


def wait_for_capture(board, initial_status, fs, seconds, capture, show):
    began = last_data = time.monotonic()
    first_frame, matched = capture_progress(initial_status)
    if not capture or not matched:
        first_frame = None
    first_seen = began
    while first_frame is not None or seconds is None or time.monotonic() - began < seconds:
        line = board.readline().decode("ascii", "replace").strip()
        now = time.monotonic()
        if line:
            last_data = now
            show(line, verbose=line.startswith("METER "))
            if line.startswith(("ERR", "AUDIO_FAULT")) or (line.startswith("SD1 ") and fields(line).get("fault") == "1"):
                raise RuntimeError(line)
            if capture:
                frame, matched = capture_progress(line)
                if first_frame is None and matched:
                    first_frame, first_seen = frame, now
                if first_frame is not None and frame is not None:
                    # KnownSourceCapture records for up to 18 s from its first
                    # lock, even across subsequent loss of lock. Its native u32
                    # clock can wrap; queued meter blocks can also arrive late.
                    elapsed_frames = (frame - first_frame) & 0xffffffff
                    if 18 * fs <= elapsed_frames < 0x80000000:
                        return True
        if now - last_data > 6:
            raise TimeoutError("H7 측정 수신이 중단됐습니다.")
        if first_frame is not None and now - first_seen > 35:
            raise TimeoutError("H7 오디오 카운터가 18초 측정 구간을 완료하지 못했습니다.")
    return False


def run(args, log):
    active_ab = None
    def show(line, verbose=False):
        if not verbose or args.raw:
            print(line, flush=True)
        if log is not None:
            print(line, file=log, flush=True)
        if active_ab is not None and line.startswith("SD1 "):
            state = fields(line)
            if any(state.get(key) != value for key, value in active_ab.items()):
                raise RuntimeError("측정 도중 H7의 교차 시험 설정이 달라졌습니다.")

    config_bytes = args.profile.read_bytes()
    config = json.loads(config_bytes.decode("utf-8-sig"))
    if config.get("schema") != "declared-known-source-adaptive-v2" or config.get("columns") != ["ref_off", "ref_correction", "dac", "error_correction"]:
        raise ValueError("B 동기 시험의 네 채널 적응 보정 프로필이 필요합니다.")
    tracker = config.get("tracking_mode", "standard")
    if tracker not in ("standard", "j4_band_spill_v1"):
        raise ValueError(f"지원하지 않는 B 추적 모드입니다 ({tracker}).")
    arm = getattr(args, "crossover_arm", None)
    if arm not in (None, "A", "B") or (arm and args.quiet_reference):
        raise ValueError("교차 시험은 스피커를 활성화한 A 또는 B 설정이 필요합니다.")
    half_drive = getattr(args, "half_drive", False) or bool(arm)
    if half_drive and tracker != "j4_band_spill_v1":
        raise ValueError("50% 출력에는 J4 스피커 유입 보정 프로필이 필요합니다.")
    requested_output_percent = 50 if half_drive else 100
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
    ab_meta = {}
    if arm:
        ab_meta = dict(requested_ab={"A": 1, "B": 2}[arm], profile_sha256=hashlib.sha256(config_bytes).hexdigest(),
                       source_sha256=config["reference_audio_sha256"],
                       crossover_pair_id=args.capture.parent.resolve().name if args.capture else None)
    show("KNOWN_B " + json.dumps(dict(asset_sha256=digest, source_sha256=config["reference_audio_sha256"],
         quiet_reference=bool(quiet), fs=fs, digital_delay_frames=delay, frames=len(table),
         ref=ref, error=error, tracker=tracker, requested_output_percent=requested_output_percent) | ab_meta, ensure_ascii=False))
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
            start_command = "KNL" if tracker == "j4_band_spill_v1" else "KN"
            if half_drive:
                start_command = "KNL50"
            if arm:
                start_command = "KNL" + arm
            command(board, start_command, "OK " + start_command)
            expected = dict(ready="1", fault="0", mode="known_B", controller="preview",
                            known_ref=str(ref), known_error=str(error), known_frames=str(len(table)),
                            known_quiet=str(quiet), known_adaptive="1")
            if tracker == "j4_band_spill_v1":
                expected["known_band_spill"] = "1"
            if half_drive:
                expected["known_output_percent"] = "50"
            if arm:
                expected["known_ab"] = str(ab_meta["requested_ab"])
            known_output_percent = None
            configured = False
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                line = board.readline().decode("ascii", "replace").strip()
                if line.startswith("ERR"):
                    raise ValueError(line)
                if line.startswith("SD1 "):
                    show(line)
                    values = fields(line)
                    if "known_output_percent" in values:
                        known_output_percent = int(values["known_output_percent"])
                        if known_output_percent != requested_output_percent:
                            raise RuntimeError(f"H7 출력 설정이 요청한 {requested_output_percent}%와 다릅니다.")
                    if not arm and values.get("known_ab", "0") != "0":
                        raise RuntimeError("H7이 일반 재생 대신 교차 시험 모드로 설정됐습니다.")
                    configured = all(values.get(k) == v for k, v in expected.items())
                    break
            if not configured:
                raise RuntimeError("H7에서 B 동기 시험 설정을 확인하지 못했습니다.")
            if arm:
                active_ab = expected
                ab_meta.update(known_ab=int(values["known_ab"]), armed_at_utc=datetime.now(timezone.utc).isoformat())
                show("CROSSOVER_ARMED " + json.dumps(ab_meta))
            mode = "무음 기준" if quiet else "동기 상쇄"
            if half_drive and not quiet:
                mode += " 50%"
            show(f"B 재생 대기 · J{ref}에서 파형 확인 · J{error} {mode} 측정")
            if wait_for_capture(board, line, fs, args.seconds, bool(args.capture), show):
                band_spill = int(values["known_band_spill"]) if "known_band_spill" in values else None
                download_trace(board, args.capture, fs, ref, error, digest, requested_output_percent,
                               known_output_percent, band_spill, ab_meta)
                show(f"J{error} 실측 파형 저장 · {args.capture}")
        finally:
            if bulk and board.is_open:
                # Allow the binary parser to return to ASCII before X.
                time.sleep(3.3)
            if board.is_open:
                stop_stream(board)
                if arm:
                    show("교차 측정 종료 · 스피커 정지 · H7 대기")
                else:
                    command(board, "U", "OK U calibrated=0")
                    show("종료 · 스피커 정지 · 무음 소변 판정")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--port", default="COM6")
    parser.add_argument("--quiet-reference", action="store_true")
    parser.add_argument("--half-drive", action="store_true", help="J4 보정 프로필의 스피커 출력을 50%%로 설정")
    parser.add_argument("--crossover-arm", choices=["A", "B"], help="원본 B 음원에 적용할 50%% 교차 출력 순서")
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
