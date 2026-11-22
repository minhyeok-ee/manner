"""Listen outside while a phone plays urine B and the H7 plays the selected garden masker."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
import zlib

import numpy as np
import serial
import soundfile as sf
from scipy import signal
from scipy.io import wavfile
from scipy.ndimage import minimum_filter1d, uniform_filter1d

from run_mask_ab import HERE, check_body, identify, matching_signal, read_take, stop_stream
from known_source import wait_reply
from audio_compare import MATCH_RATE, correlation

RATE = 52083
TAKE_SECONDS = 25
GARDEN = HERE.parent / "audio/B_garden_rain_birds_plus3dB.mp3"
PHONE = HERE.parent / "audio/02_urine_B.mp3"
GARDEN_SHA = "865402c1506c66d90548f2d65f56973b58fb198860e63da6f0a28a773bf0151e"
PHONE_SHA = "616f9475900f91d630d04c21d637a3b97a5b27b104c971bd7cd8ff6275a0ff65"
# RMS of the verified DAC track in the original 16:49 ON recording (CRC cc91d564).
ORIGINAL_DAC_RMS = 611.2346451769446


def read_source(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"선택한 음원과 파일 내용이 다릅니다 · {path.name}")
    audio, rate = sf.read(path, always_2d=True)
    return audio.mean(axis=1), rate


def garden_bank(gain_db=0):
    audio, source_rate = read_source(GARDEN, GARDEN_SHA)
    # The source has quiet, faded endpoints. Fourier resampling here also
    # removes content above the board table's Nyquist frequency.
    count = round(len(audio) * RATE / (4 * source_rate))
    if count * 4 != 20 * RATE:
        raise ValueError("정원 음원 재생 길이가 20초와 다릅니다.")
    quarter = signal.resample(audio, count)
    gain = min(1024. / np.sqrt(np.mean(quarter**2)), 4096. / np.max(np.abs(quarter)))
    drive = quarter * gain * 10**(gain_db / 20)
    if gain_db:
        # Use a short gain ramp around peaks instead of flattening the waveform.
        # Each smoothing window sees only gains at or below this sample's limit.
        width = 2 * round(.002 * RATE / 4) + 1
        safe_gain = 4096. / np.maximum(4096., np.abs(drive))
        held_gain = minimum_filter1d(safe_gain, width, mode="nearest")
        drive *= uniform_filter1d(held_gain, width, mode="nearest")
    table = np.zeros((count, 3), dtype="<i2")
    table[:, 2] = np.rint(drive).astype("<i2")
    left = table[:, 2].astype(np.int32)
    right = np.r_[left[1:], np.int32(0)]
    expected = np.empty(4*count, dtype="<i2")
    for phase in range(4):
        value = (4-phase)*left + phase*right
        # Firmware signed integer division rounds toward zero.
        expected[phase::4] = np.sign(value) * (np.abs(value)//4)
    payload = table.tobytes()
    return payload, f"{zlib.crc32(payload):08x}", expected


def upload(board, payload, crc):
    count = len(payload)//6
    try:
        board.write(f"KB 4 2 {count} {crc} 0\n".encode())
        wait_reply(board, "OK KB")
        for offset in range(0, len(payload), 8192):
            chunk = payload[offset:offset+8192]
            if board.write(chunk) != len(chunk):
                raise OSError("H7 음원 전송이 중단됐습니다.")
        wait_reply(board, "OK DATA", 15)
    except BaseException:
        # The H7 treats every byte as PCM until the bulk parser times out.
        time.sleep(3.3)
        raise
    board.write(b"KJ\n")
    wait_reply(board, "OK KJ")


def read_audio(board):
    total = RATE * TAKE_SECONDS * 12
    raw = bytearray()
    deadline = time.monotonic() + TAKE_SECONDS*1.7 + 5
    while len(raw) < total:
        if time.monotonic() > deadline:
            raise TimeoutError(f"25초 녹음 수신이 중단됐습니다 ({len(raw)//12} 프레임).")
        raw.extend(board.read(min(32768, total-len(raw))))
    packet = np.frombuffer(raw, dtype="<u2").reshape(-1, 6)
    if not np.all(packet[:, 0] == 0x5aa5) or np.any(np.diff(packet[:, 1]) != 1):
        raise ValueError("H7 수음 프레임이 누락됐습니다.")
    return packet[:, 2:].view("<i2").copy()


def take(board, condition, payload, crc):
    if condition == "ON":
        print("H7에 빗소리와 새소리를 준비합니다.", flush=True)
        upload(board, payload, crc)
    input(f"휴대폰을 0초에 두고 {condition} 준비가 되면 Enter를 누르세요. 3초 뒤 재생 신호가 나옵니다. ")
    for remaining in (3, 2, 1):
        print(remaining, flush=True)
        time.sleep(1)
    if condition == "ON":
        board.write(b"KP\n")
        wait_reply(board, f"OK KP frames={len(payload)//6} crc={crc}")
    else:
        board.write(b"P\n")
        wait_reply(board, "OK P")
    print(f"READY {condition} · 지금 휴대폰에서 02_urine_B.mp3를 처음부터 한 번 재생하세요.", flush=True)
    return read_audio(board)


def speaker_pickup(mic, reference, anchors=(1, 5, 9, 13, 17)):
    """Compare five short independent portions at plausible near-field acoustic delays."""
    matches = []
    room_delay = int(.08*MATCH_RATE)
    for at in anchors:
        start = round(at*MATCH_RATE)
        end = start + MATCH_RATE//2
        scores = correlation(mic[start:end+room_delay], reference[start:end])
        lag = int(np.argmax(abs(scores)))
        if abs(scores[lag]) >= .16:
            matches.append(lag)
    consistent = max((sum(abs(lag-other) <= 10 for other in matches) for lag in matches), default=0)
    return int(consistent)


def source_output(samples, expected, label, anchors=(1, 5, 9, 13, 17)):
    dac = samples[:, 3]
    wrong = np.count_nonzero(dac[:len(expected)] != expected) + np.count_nonzero(dac[len(expected):])
    reference = matching_signal(expected, RATE)
    matches = {name: speaker_pickup(matching_signal(samples[:, index], RATE), reference, anchors)
               for name, index in (("J4", 0), ("J2", 1), ("J3", 2))}
    picked = [name for name, count in matches.items() if count >= 3]
    print(f"{label} · DAC 디지털 파형 불일치 {wrong} 프레임 · 실제 마이크에서 파형 확인 "
          + (", ".join(picked) if picked else "보류"), flush=True)
    return dict(dac_verified=bool(wrong == 0), mismatched_dac_frames=int(wrong),
                acoustic_matches=matches, acoustically_verified=bool(picked))


def reference_probe(frames):
    # Mirror AncOutput::Probe; read_take discards its first 0.5 s including the attack.
    state = 0x52f6ae39
    warmup = round(RATE * .5)
    output = np.empty(warmup + frames, dtype=np.int16)
    for index in range(len(output)):
        state ^= (state << 13) & 0xffffffff
        state ^= state >> 17
        state ^= (state << 5) & 0xffffffff
        output[index] = 1024 if state & 1 else -1024
    return output[warmup:]


def speaker_only(board, folder, payload, crc, expected, level):
    print("휴대폰 재생은 멈춰 두세요. H7 스피커에서 시험 잡음과 정원 음원을 차례로 재생합니다.", flush=True)
    report = {}
    for label in ("probe", "garden"):
        try:
            if label == "probe":
                board.write(b"C 4 2\n")
                wait_reply(board, "OK C")
                print("지금 · 스피커 경로 확인용 시험 잡음", flush=True)
                samples = read_take(board, "secondary", RATE, 4)
            else:
                upload(board, payload, crc)
                board.write(b"KP\n")
                wait_reply(board, f"OK KP frames={len(payload)//6} crc={crc}")
                print("지금 · 빗소리와 새소리 20초", flush=True)
                samples = read_audio(board)
        finally:
            stop_stream(board)
        wavfile.write(folder / f"{label}.wav", RATE, samples)
        if label == "probe":
            result = source_output(samples, reference_probe(len(samples)), "시험 잡음", (.15, .85, 1.55, 2.25, 2.95))
        else:
            result = source_output(samples, expected, "정원 음원")
            result.update(garden_sha256=GARDEN_SHA, bank_crc32=crc, **level)
        result.update(wav_channels=["J4", "J2", "J3", "DAC"], frames=len(samples), rate_hz=RATE)
        report[label] = result
        (folder / f"{label}.wav.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not all(r["dac_verified"] for r in report.values()):
        raise RuntimeError("디지털 파형 검증에 실패한 구간이 있습니다. 녹음 파일을 확인하세요.")
    if report["garden"]["acoustically_verified"]:
        print("부스 안에서 정원 음원을 수음했습니다. 문밖 청감은 별도로 비교하세요.", flush=True)
    elif report["probe"]["acoustically_verified"]:
        print("시험 잡음은 마이크에 들어왔고 정원 음원은 확인되지 않았습니다.", flush=True)
    else:
        print("두 시험 모두 디지털 출력은 일치했지만 마이크에서 스피커 소리를 확인하지 못했습니다.", flush=True)


def evaluate(condition, samples, phone, phone_seconds, expected, garden_reference, crc):
    on = condition == "ON"
    result = dict(wav_channels=["J4", "J2", "J3", "DAC"] if on else ["J1", "J2", "J3", "J4"],
                  native_rate_hz=RATE, frames=len(samples), phone_sha256=PHONE_SHA,
                  garden_sha256=GARDEN_SHA, bank_crc32=crc, phone_match={}, garden_acoustic_matches={})
    if on:
        dac = samples[:, 3]
        wrong = np.count_nonzero(dac[:len(expected)] != expected) + np.count_nonzero(dac[len(expected):])
        result.update(dac_verified=bool(wrong == 0), mismatched_dac_frames=int(wrong),
                      garden_duration_s=len(expected)/RATE, target_dac_rms=float(np.sqrt(np.mean(expected.astype(float)**2))))
        if wrong == 0:
            print("H7 디지털 출력 확인 · 선택한 20초 정원 음원 전체 일치, 이후 무음", flush=True)
        else:
            print(f"H7 출력 불일치 · {wrong} 프레임. ON 결과를 확인하세요.", flush=True)
    offsets = []
    for channel, index in (("J2", 1), ("J3", 2), ("J4", 0 if on else 3)):
        mic = matching_signal(samples[:, index], RATE)
        if on:
            result["garden_acoustic_matches"][channel] = speaker_pickup(mic, garden_reference)
        checked = check_body(mic, phone)
        match = {"verified": bool(checked["verified"])}
        if match["verified"]:
            alignment = checked["alignment"]
            offsets.append(alignment["offset_s"])
            match.update(start_s=alignment["offset_s"], clock_scale=alignment["clock_scale"])
        result["phone_match"][channel] = match
    if on:
        picked = [c for c,n in result["garden_acoustic_matches"].items() if n >= 3]
        result["acoustically_verified"] = bool(picked)
        print("부스 안 정원 음원 수음 · " + (", ".join(picked) if picked else "확인 보류"), flush=True)
    if offsets and max(offsets)-min(offsets) <= .05:
        start = float(np.median(offsets))
        scale = float(np.median([m["clock_scale"] for m in result["phone_match"].values() if m["verified"]]))
        end = len(expected)/RATE if on else len(samples)/RATE
        left, right = max(0., -start/scale), min(phone_seconds, (end-start)/scale)
        duration = max(0., right-left)
        result["usable_phone_interval_s"] = [left,right] if duration > 0 else []
        print(f"소변 B 시작 · 녹음 {start:.2f}초 / {'디지털 정원음 재생 시간에 기록된' if on else '기록된'} 원본 {duration:.2f}초", flush=True)
    else:
        print("마이크 기록에서 휴대폰 원본 B 시작 시각 확인 보류", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description="정원 빗소리·새소리 +3 dB 문밖 청감 시험")
    parser.add_argument("--port", default="COM6")
    parser.add_argument("--mask-gain-db", type=int, choices=(0, 3), default=3,
                        help="이전 시험 대비 정원음 전체 이득 (기본 +3 dB, 이전 세기 0)")
    parser.add_argument("--speaker-only", action="store_true", help="휴대폰 없이 시험 잡음과 정원 음원의 실제 마이크 수음 확인")
    args = parser.parse_args()
    payload, crc, expected = garden_bank(args.mask_gain_db)
    rms = float(np.sqrt(np.mean(expected.astype(float)**2)))
    level = dict(requested_mask_gain_db=args.mask_gain_db,
                 digital_gain_vs_original_db=float(20*np.log10(rms/ORIGINAL_DAC_RMS)))
    print(f"정원음 전체 출력 · 이전 시험 대비 {level['digital_gain_vs_original_db']:+.2f} dB (디지털 RMS)", flush=True)
    prefix = "Garden_speaker_" if args.speaker_only else "Garden_AB_"
    folder = HERE / datetime.now().strftime(prefix + "%Y%m%d_%H%M%S_%f")
    if not args.speaker_only:
        phone_audio, phone_fs = read_source(PHONE, PHONE_SHA)
        phone = matching_signal(phone_audio, phone_fs)
        garden_reference = matching_signal(expected, RATE)
        print("휴대폰·스피커의 위치와 볼륨, 문 각도를 고정하세요. 두 번 모두 문밖 같은 자리에서 들어보세요.", flush=True)
    with serial.Serial(args.port, 2000000, timeout=.15, write_timeout=12) as board:
        identified = identify(board)
        if identified["sample_rate_hz"] != RATE or identified["digital_delay_frames"] != 96:
            raise ValueError("H7 오디오 설정이 시험 설정과 다릅니다.")
        board.write(b"KP?\n")
        try:
            wait_reply(board, "OK KP1", 3)
        except (ValueError, TimeoutError) as error:
            raise RuntimeError("정원 음원 시험 펌웨어(KP1)를 확인하지 못했습니다.") from error
        folder.mkdir()
        print(f"기록 폴더  {folder}", flush=True)
        if args.speaker_only:
            speaker_only(board, folder, payload, crc, expected, level)
            return
        for condition in ("OFF","ON"):
            try:
                samples = take(board, condition, payload, crc)
            finally:
                stop_stream(board)
            path = folder / f"{condition}.wav"
            wavfile.write(path, RATE, samples)
            result = evaluate(condition, samples, phone, len(phone_audio)/phone_fs, expected, garden_reference, crc)
            if condition == "ON":
                result.update(level)
            path.with_suffix(".wav.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(f"{condition} 저장 · {path.name}", flush=True)
            if condition == "ON" and not result["dac_verified"]:
                raise RuntimeError("저장된 DAC 파형이 정원 음원과 일치하지 않아 ON 청감 비교를 보류합니다.")
            if condition == "ON" and not result["acoustically_verified"]:
                print("정원 음원이 마이크에서 확인되지 않아 스피커 재생 여부는 보류합니다. --speaker-only로 점검할 수 있습니다.", flush=True)
                return
    print("문밖에서 원음이 덜 구별됐는지, 새소리나 빗소리가 거슬렸는지 비교하세요.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, EOFError) as exc:
        sys.exit(f"측정 중단 · {exc}")
    except KeyboardInterrupt:
        sys.exit("측정을 중단했습니다.")
