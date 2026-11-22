"""Serial protocol and profile checks shared by ANC capture and live control."""
import json
import math
import re
import time
from pathlib import Path


def _reply(ser, command, expected):
    ser.write(command + b"\n")
    # Read exactly through the newline. R immediately follows its ACK with audio.
    deadline = time.monotonic() + 2.0
    line = bytearray()
    while time.monotonic() < deadline and len(line) < 256:
        line.extend(ser.readline())
        if line.endswith(b"\n"):
            reply = bytes(line).strip()
            if expected is None or reply == expected:
                return reply
            raise ValueError(f"ANC board replied {reply[:80]!r}; expected {expected!r}")
    raise TimeoutError("ANC board did not acknowledge the command")


def stop_stream(ser):
    """Silence output and consume the last binary frames through the stop ACK."""
    ser.reset_input_buffer()
    ser.write(b"X\n")
    deadline = time.monotonic() + 2.0
    tail = b""
    while time.monotonic() < deadline:
        chunk = ser.read(max(1, min(65536, ser.in_waiting)))
        buf = tail + chunk
        if b"OK X\n" in buf or b"OK X\r\n" in buf:
            return
        tail = buf[-5:]
    raise TimeoutError("ANC1 stop ACK missing; check the port and ANC firmware")


def identify(ser):
    stop_stream(ser)
    line = _reply(ser, b"?", None)
    match = re.fullmatch(rb"ANC1 fs=(\d+) delay=(\d+) taps=64", line)
    if not match:
        raise ValueError("ANC1 firmware identity missing")
    return dict(sample_rate_hz=int(match[1]), digital_delay_frames=int(match[2]), taps=64)


def load_filter(path):
    profile = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(profile, dict) or profile.get("validated") is not True:
        raise ValueError("A validated ANC profile is required")
    fs = profile.get("sample_rate_hz")
    delay = profile.get("digital_delay_frames")
    if type(fs) not in (int, float) or not math.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid ANC profile sample rate")
    if type(delay) is not int or delay < 0:
        raise ValueError("Invalid ANC profile digital delay")
    ref, error = profile.get("ref_channel"), profile.get("error_channel")
    if not all(type(ch) is int and 1 <= ch <= 4 for ch in (ref, error)) or ref == error:
        raise ValueError("Reference and error must be distinct channels J1..J4")
    taps = profile.get("taps_q15")
    if (not isinstance(taps, list) or len(taps) != 64 or
            any(type(t) is not int or not -32768 <= t <= 32767 for t in taps) or
            sum(map(abs, taps)) > 16384):
        raise ValueError("Invalid 64-tap Q15 ANC filter or gain bound")
    return profile


def upload_filter(ser, profile, info):
    if (abs(info["sample_rate_hz"] - profile["sample_rate_hz"]) > 3 or
            info["digital_delay_frames"] != profile["digital_delay_frames"] or
            info["taps"] != len(profile["taps_q15"])):
        raise ValueError("Board sample rate, delay or filter size differs from calibration")
    params = [profile["ref_channel"], *profile["taps_q15"]]
    _reply(ser, ("F " + " ".join(map(str, params))).encode("ascii"), b"OK F")


def start_stream(ser):
    _reply(ser, b"R", b"OK R")
