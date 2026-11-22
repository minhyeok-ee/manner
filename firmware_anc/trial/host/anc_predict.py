"""Configure and observe the calibrated, urine-gated H7 resonator controller."""
from pathlib import Path
import hashlib
import json
import math
import time

import serial

from anc_link import identify


def load_bank(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if data.get("schema") != "urine-osc-anc-v1":
        raise ValueError("지원하는 소변 예측 ANC 프로필이 필요합니다.")
    fs, delay = data["sample_rate_hz"], data["digital_delay_frames"]
    ref, error = data["ref_channel"], data["error_channel"]
    lo, hi = data["meter_band_hz"]
    rows = data["sections"]
    if (type(fs) is not int or not 32000 <= fs <= 64000 or type(delay) is not int or delay < 0
            or type(ref) is not int or type(error) is not int or ref == error
            or ref not in range(1, 5) or error not in range(1, 5)
            or not 20 <= lo < hi < fs / 2 or not 1 <= len(rows) <= 16):
        raise ValueError("예측 프로필의 채널·대역·구간 수가 잘못됐습니다.")
    total = 0.0
    for row in rows:
        if len(row) != 5 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in row):
            raise ValueError("예측 계수가 유한한 수인지 확인하세요.")
        pr, pi, b, wr, wi = row
        radius = math.hypot(pr, pi)
        if (not .5 <= radius <= .99999 or b <= 0 or
                abs(b - (1 - radius)) > max(1e-7, .001 * (1 - radius)) or max(abs(wr), abs(wi)) > 128):
            raise ValueError("공진기 극점·입력 정규화·출력 가중치를 확인하세요.")
        total += abs(wr) + abs(wi)
    v = data["validation"]
    if (not 0 < total <= 256 or not 0 <= v["loop_bound"] <= .45
            or not 0 < v["drive_peak_fs"] < .12
            or not all(math.isfinite(v[k]) and v[k] > 0 for k in
                       ("selection_band_reduction_db", "holdout_band_reduction_db"))):
        raise ValueError("프로필의 측정 경로 검증값과 출력 범위를 확인하세요.")
    return data


def monitor(args, log, show, command, fields):
    if (args.listen or args.hybrid or args.urine_anc or args.filter or args.trial_captures
            or any(v is not None for v in (args.gain, args.anc_gain, args.mask_gain))
            or args.speaker_test or args.tone_test):
        raise ValueError("--urine-predict와 다른 스피커 출력 모드를 함께 사용할 수 없습니다.")
    bank = load_bank(args.urine_predict)
    ref, error = bank["ref_channel"], bank["error_channel"]
    lo, hi = bank["meter_band_hz"]
    quiet = args.quiet_reference
    rows = bank["sections"]
    show("PREDICT " + json.dumps(dict(profile_sha256=hashlib.sha256(args.urine_predict.read_bytes()).hexdigest(),
         quiet_reference=quiet, sample_rate_hz=bank["sample_rate_hz"], ref=ref, error=error,
         sections=len(rows), calibration=bank["calibration_sha256s"], validation=bank["validation"]),
         ensure_ascii=False))
    with serial.Serial(args.port, 2000000, timeout=.15, write_timeout=.5) as board:
        info = identify(board)
        if (info["sample_rate_hz"] != bank["sample_rate_hz"] or
                info["digital_delay_frames"] != bank["digital_delay_frames"]):
            raise ValueError("H7 샘플레이트 또는 출력 지연이 보정 당시와 다릅니다.")
        try:
            command(board, "K " + (args.sensitivity or "playback"), "OK K")
            command(board, f"Z {int(args.zone_gate)} {args.zone_target or 'center'}", "OK Z")
            command(board, f"O {ref} {error} {len(rows)} {lo:g} {hi:g}", "OK O")
            for i, row in enumerate(rows):
                values = [*row[:3], 0, 0] if quiet else row
                command(board, f"I {i} " + " ".join(f"{v:.9g}" for v in values), "OK I")
            command(board, "J", "OK J")
            command(board, "U", "OK U calibrated=1")
            ready = False
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                line = board.readline().decode("ascii", "replace").strip()
                if line.startswith("ERR"):
                    raise ValueError(line)
                if line.startswith("SD1 "):
                    show(line)
                    st = fields(line)
                    expected = dict(mode="urine_anc", ready="1", fault="0", controller="osc",
                                    osc_count=str(len(rows)), osc_ref=str(ref), osc_error=str(error),
                                    osc_ready="1", osc_fault="0", calibrated="1")
                    ready = all(st.get(k) == v for k, v in expected.items())
                    break
            if not ready:
                raise ValueError("H7에서 예측 ANC 모드와 채널 설정을 확인하지 못했습니다.")
            state = "스피커 무음 기준 측정" if quiet else "소변 1초 연속 판정 시 예측 역위상 출력"
            show(f"J{ref} → J{error} · {len(rows)}개 주파수 성분 · {state}")
            start = last_decision = time.monotonic()
            while args.seconds is None or time.monotonic() - start < args.seconds:
                line = board.readline().decode("ascii", "replace").strip()
                if line.startswith(("DET ", "METER ", "ACT ", "SD1 ")):
                    if args.raw:
                        show(line)
                    elif log:
                        print(line, file=log, flush=True)
                    st = fields(line)
                    if st.get("osc_fault") == "1" or st.get("fault") == "1":
                        raise ValueError("H7 오디오 또는 예측기 오류가 보고됐습니다.")
                    if line.startswith("DET "):
                        last_decision = time.monotonic()
                        label = "소변 감지" if st["urine"] == "1" else "대기"
                        if quiet:
                            output = "무음 기준"
                        else:
                            output = "역위상 출력" if st["output"] == "1" else "무음"
                        show(f"{last_decision-start:6.1f}초  {label}  {output}  DAC 블록 피크 {st.get('anc_peak','?')}")
                elif line.startswith(("ERR", "AUDIO_FAULT")):
                    raise ValueError(line)
                if time.monotonic() - last_decision > 6:
                    raise TimeoutError("H7 판정 수신이 중단됐습니다.")
        finally:
            if board.is_open:
                from anc_link import stop_stream
                stop_stream(board)
                command(board, "U", "OK U calibrated=0")
                show("OK X · OK U calibrated=0 · 스피커 정지, 소변 판정 대기")
