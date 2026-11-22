"""Capture one synchronized 4-channel calibration take for the fixed-point ANC experiment."""
import argparse
import json
from pathlib import Path
import time
import wave

import numpy as np

from anc_link import identify, stop_stream


def read_take(port, mode, rate, seconds):
    frames_needed = round(rate * seconds)
    # Give USB and the probe a moment to settle before keeping samples.
    warmup = round(rate * 0.5)
    data = np.empty((frames_needed, 4), dtype="<i2")
    filled = 0
    previous = None
    partial = bytearray()
    renew_at = 0.0
    # The H7 can buffer a finite take in SDRAM while USB drains more slowly
    # than the acquisition clock. Frame sequence checks still cover the whole take.
    deadline = time.monotonic() + 1.7 * (seconds + 0.5) + 5
    while filled < frames_needed:
        now = time.monotonic()
        if now > deadline:
            raise RuntimeError("보드 스트림이 멈췄습니다. 포트와 ANC 펌웨어를 확인하세요.")
        if mode == "secondary" and now >= renew_at:
            port.write(b".\n")
            renew_at = now + 0.2
        partial.extend(port.read(8192))
        count = len(partial) // 12
        if not count:
            continue
        words = np.frombuffer(bytes(partial[:12 * count]), dtype="<u2").reshape(-1, 6)
        del partial[:12 * count]
        if not np.all(words[:, 0] == 0x5AA5):
            raise ValueError("불완전한 USB 프레임입니다. 같은 배치에서 다시 녹음하세요.")
        seq = words[:, 1]
        if ((previous is not None and int(seq[0]) != (previous + 1) % 65536)
                or np.any(np.diff(seq) != 1)):
            raise ValueError("수음 프레임이 누락됐습니다. 같은 배치에서 다시 녹음하세요.")
        previous = int(seq[-1])
        discard = min(warmup, count)
        warmup -= discard
        keep = min(count - discard, frames_needed - filled)
        data[filled:filled + keep] = words[discard:discard + keep, 2:].view("<i2")
        filled += keep
    return data


def capture(args):
    import serial

    sidecar = Path(str(args.output) + ".json")
    if args.output.exists() or sidecar.exists():
        raise ValueError("이 이름의 측정 파일이 있습니다. 새 파일명을 지정하세요.")
    if args.ref == args.error:
        raise ValueError("기준 마이크와 문밖 측정 마이크는 서로 다른 채널이어야 합니다.")
    if not 3 <= args.seconds <= 60:
        raise ValueError("측정 길이는 3~60초입니다.")
    with serial.Serial(args.port, 2000000, timeout=0.15, write_timeout=0.5) as port:
        info = identify(port)
        mode = "P" if args.mode == "primary" else "C"
        command = "P" if mode == "P" else f"C {args.ref} {args.error}"
        try:
            port.write((command + "\n").encode("ascii"))
            if port.readline().strip() != ("OK " + mode).encode("ascii"):
                raise RuntimeError("측정 모드 전환 응답이 올바르지 않습니다.")
            print(f"{args.mode}: {args.seconds:g}초 수음 중", flush=True)
            samples = read_take(port, args.mode, info["sample_rate_hz"], args.seconds)
        finally:
            try:
                stop_stream(port)
            except (OSError, ValueError, RuntimeError):
                pass  # Opening the next session also sends X; probe requires heartbeats.
    rate = info["sample_rate_hz"]
    metadata = {
        "mode": args.mode, "sample_rate_hz": rate, "digital_delay_frames": info["digital_delay_frames"],
        "ref_channel": args.ref, "error_channel": args.error,
        "feedback_channel": min(set(range(1, 5)) - {args.ref, args.error}),
        "dropped_frames": 0, "frames": len(samples),
    }
    with wave.open(str(args.output), "wb") as out:
        out.setparams((4, 2, rate, 0, "NONE", "PCM"))
        out.writeframes(samples.tobytes())
    sidecar.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"{args.output}  ({rate} Hz, {len(samples)}프레임)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["primary", "secondary"])
    parser.add_argument("output", type=Path, help="새 WAV 파일명")
    parser.add_argument("--port", required=True)
    parser.add_argument("--ref", required=True, type=int, choices=range(1, 5))
    parser.add_argument("--error", required=True, type=int, choices=range(1, 5))
    parser.add_argument("--seconds", type=float, default=10.0)
    try:
        capture(parser.parse_args())
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"측정 실패: {error}\n")


if __name__ == "__main__":
    main()
