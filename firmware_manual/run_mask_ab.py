"""Compare the same phone replay with the H7 silent and with fixed broadband masking."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import serial
import soundfile as sf
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "anc" / "trial" / "host"))
from anc_link import identify, stop_stream
from audio_compare import check_body, matching_signal, read_take


def record(port_name, condition):
    masking = condition == "ON"
    command = b"C 4 2\n" if masking else b"P\n"
    expected = b"OK C" if masking else b"OK P"
    with serial.Serial(port_name, 2000000, timeout=.15, write_timeout=.5) as port:
        info = identify(port)
        rate = info["sample_rate_hz"]
        if abs(rate - 52083) > 3:
            raise ValueError(f"H7 수음 속도가 예상과 다릅니다 ({rate} Hz).")
        try:
            port.write(command)
            if port.readline().strip() != expected:
                raise RuntimeError(f"H7에서 {condition} 설정을 확인하지 못했습니다.")
            print(f"READY {condition} · 지금 휴대폰에서 02_urine_B.mp3를 0초부터 한 번 재생하세요.", flush=True)
            samples = read_take(port, "secondary" if masking else "primary", rate, 25)
        finally:
            stop_stream(port)
    return rate, samples


def summarize(condition, rate, samples, source):
    # P streams all four microphones in order. C 4 2 puts DAC in slot 4
    # and moves physical J4 to slot 1. Slots 2 and 3 stay physical J2/J3.
    masking = condition == "ON"
    result = dict(wav_channels=["J4", "J2", "J3", "DAC"] if masking else ["J1", "J2", "J3", "J4"],
                  sample_rate_hz=rate, frames=len(samples), phone_source={})
    if masking:
        drive = samples[:, 3].astype(np.int32)
        fraction = float(np.mean(np.abs(drive) == 1024))
        result["full_level_dac_fraction"] = fraction
        result["dac_verified"] = bool(fraction == 1.0 and drive.min() == -1024 and drive.max() == 1024)
        print(f"H7 마스킹 출력 · 저장 구간에서 설정 세기(±1024 PCM)를 낸 비율 {fraction:.2%}", flush=True)
        if not result["dac_verified"]:
            print("연속 출력 확인 실패 · 이번 ON 기록은 참고용입니다.", flush=True)
    for index in (1, 2):
        channel = f"J{index+1}"
        audio = matching_signal(samples[:, index], rate)
        check = check_body(audio, source)
        match = result["phone_source"][channel] = {"verified": bool(check["verified"])}
        if match["verified"]:
            match["file_start_s_in_capture"] = float(check["alignment"]["offset_s"])
    matched = [mic for mic, state in result["phone_source"].items() if state["verified"]]
    print("부스 안 원본 B 파형 확인 · " + (", ".join(matched) if matched else "확인되지 않음"), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description="문밖 청감용 고정 마스킹 OFF/ON 비교")
    parser.add_argument("--port", default="COM6")
    args = parser.parse_args()
    phone, rate = sf.read(HERE.parent / "audio" / "02_urine_B.mp3", always_2d=True)
    source = matching_signal(phone.mean(axis=1), rate)
    folder = HERE / datetime.now().strftime("Mask_AB_%Y%m%d_%H%M%S_%f")
    folder.mkdir()
    print(f"기록 폴더  {folder}")
    print("문은 지금 각도로 유지하세요. 두 번 모두 휴대폰과 H7 스피커의 위치·볼륨을 그대로 두고 문밖 같은 자리에서 들어보세요.")
    for condition, label in (("OFF", "스피커 무음"), ("ON", "스피커에서 일정한 마스킹 잡음")):
        input(f"휴대폰을 0초에 두세요. {condition} ({label}) 준비가 되면 Enter를 누르고 READY를 기다리세요. ")
        rate, samples = record(args.port, condition)
        wav = folder / f"{condition}.wav"
        wavfile.write(wav, rate, samples)
        print(f"{condition} 녹음 저장 · {wav.name} · H7 스피커 정지", flush=True)
        result = summarize(condition, rate, samples, source)
        wav.with_suffix(".wav.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("문밖 같은 자리에서 OFF와 ON 중 어느 쪽에서 소변 소리를 더 구별하기 어려웠는지 비교하세요.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, EOFError) as exc:
        sys.exit(f"측정 중단 · {exc}")
    except KeyboardInterrupt:
        sys.exit("측정을 중단했습니다.")
