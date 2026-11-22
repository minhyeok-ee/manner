"""Display Portenta decisions. Inference and the calibrated FIR both run on the H7."""
import argparse
import json
import math
from contextlib import contextmanager, nullcontext
from pathlib import Path
import time
import serial

from anc_link import identify, load_filter, upload_filter

ACTIONS = {"mask": "마스킹", "anc": "역위상", "none": "무음", "monitor": "원음", "tone": "시험음"}


def trial_profile(paths, anc_gain=None):
    """Recompute signed experimental coefficients; never create a validated profile."""
    from anc_fit import load_recording, evaluate

    primary_meta, primary = load_recording(Path(paths[0]), "primary")
    secondary_meta, secondary = load_recording(Path(paths[1]), "secondary")
    keys = ("sample_rate_hz", "digital_delay_frames", "ref_channel", "error_channel", "feedback_channel")
    if any(primary_meta[key] != secondary_meta[key] for key in keys):
        raise ValueError("두 실측 파일의 샘플레이트·지연·마이크 채널 설정이 다릅니다.")
    taps, metrics, reasons = evaluate(primary, secondary, primary_meta["sample_rate_hz"])
    if reasons and reasons != ["insufficient held-out predicted reduction"]:
        raise ValueError("실측 경로·피드백·출력 제한 검사를 통과하지 못했습니다: " + "; ".join(reasons))
    if (len(taps) != 64 or not any(taps) or sum(map(abs, taps)) > 16384
            or any(type(tap) is not int or not -32768 <= tap <= 32767 for tap in taps)
            or any(not math.isfinite(value) for value in metrics.values() if isinstance(value, (int, float)))
            or metrics["measured_loop_gain_bound"] >= .5
            or metrics["predicted_drive_peak_fs"] > .12):
        raise ValueError("실험 계수의 수치·이득·피드백·출력 범위 검사가 실패했습니다.")
    profile = dict(schema=1, validated=False, experimental=True,
                **{key: primary_meta[key] for key in keys}, taps_q15=taps,
                offline_validation=metrics, reasons=reasons)
    if anc_gain is not None:
        try:
            from anc_fit import evaluate_gain
        except ImportError as exc:
            raise ValueError("ANC 증폭 검사 기능이 없습니다. 같은 버전의 anc_fit.py도 설치하세요.") from exc
        profile["gain_validation"] = evaluate_gain(primary, secondary, primary_meta["sample_rate_hz"],
                                                  taps, metrics, anc_gain)
    return profile


def command(board, text, ack):
    board.write((text + "\n").encode("ascii"))
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        line = board.readline().decode("ascii", "replace").strip()
        if line == ack:
            return
        if line.startswith("ERR"):
            raise ValueError(f"H7 명령 {text} 응답 {line}")
    raise TimeoutError(f"H7이 {text} 명령을 확인하지 않았습니다.")


def fields(line):
    return dict(piece.split("=", 1) for piece in line.split()[1:] if "=" in piece)


def confirm_anc_gain(board, gain_db, show):
    """Read a fresh target setting after U/A; ramped gain may still be zero."""
    board.reset_input_buffer()
    board.write(b"S\n")
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        line = board.readline().decode("ascii", "replace").strip()
        if line.startswith("ERR"):
            raise ValueError("ANC 이득 상태 확인 실패: " + line)
        if not line.startswith("SD1 "):
            continue
        state = fields(line)
        show(line)
        if "anc_gain_target_db" not in state:
            raise ValueError("H7이 ANC 이득 상태를 제공하지 않습니다. 새 펌웨어를 업로드하세요.")
        target = float(state["anc_gain_target_db"])
        if (state.get("mode") != "urine_anc" or state.get("calibrated") != "1"
                or state.get("ready") != "1" or state.get("fault") != "0"
                or not math.isfinite(target) or abs(target-gain_db) > .11):
            raise ValueError("H7의 소변 ANC 모드·계수·요청 이득이 일치하지 않습니다.")
        return
    raise TimeoutError("H7의 ANC 이득 확인이 시간 초과됐습니다. 펌웨어 지원 여부를 확인하세요.")


@contextmanager
def raised_trial_session(board, enabled, show):
    """No heartbeat: an established detector remains independent of USB."""
    state = {"setup_done": False}
    cleanup, failure = False, None
    try:
        yield state
        cleanup = enabled  # Explicit --seconds completion.
    except BaseException as exc:
        failure = exc
        cleanup = enabled and (not state["setup_done"] or isinstance(exc, KeyboardInterrupt))
        raise
    finally:
        if cleanup:
            try:
                command(board, "X", "OK X")
                show("OK X")
                show("ANC 이득 시험 종료 · 출력 정지 및 RAM 계수 해제")
            except Exception as exc:
                show("H7 종료 응답을 확인하지 못했습니다: " + str(exc))
                if failure is None:
                    raise


def run(args, log):
    def show(text):
        print(text, flush=True)
        if log:
            print(text, file=log, flush=True)
    if getattr(args, "urine_predict", None):
        from anc_predict import monitor
        return monitor(args, log, show, command, fields)
    if getattr(args, "quiet_reference", False):
        raise ValueError("--quiet-reference는 --urine-predict 기준 측정용입니다.")
    if args.gain is not None and not args.listen:
        raise ValueError("--gain은 원음 재생(--listen)에서 사용합니다.")
    if args.gain is not None and not -18 <= args.gain <= 6:
        raise ValueError("원음 재생 이득 범위는 -18 ~ +6 dB입니다.")
    if args.hybrid and args.listen:
        raise ValueError("--hybrid와 --listen 중 하나를 선택하세요.")
    if args.urine_anc and (args.hybrid or args.listen):
        raise ValueError("--urine-anc는 --hybrid 또는 --listen과 함께 사용할 수 없습니다.")
    if (args.mask_gain is not None or args.speaker_test or args.tone_test) and not args.hybrid:
        raise ValueError("마스킹 이득과 스피커 시험에는 --hybrid를 사용하세요.")
    if args.mask_gain is not None and not -18 <= args.mask_gain <= 6:
        raise ValueError("마스킹 이득 범위는 -18 ~ +6 dB입니다.")
    trial = getattr(args, "trial_captures", None)
    if trial and (not args.urine_anc or args.filter or args.listen):
        raise ValueError("--trial-captures는 --urine-anc 전용이며 --filter/--listen과 함께 사용할 수 없습니다.")
    anc_gain = getattr(args, "anc_gain", None)
    if anc_gain is not None:
        if not trial or not args.urine_anc:
            raise ValueError("--anc-gain은 --urine-anc와 --trial-captures를 함께 쓰는 실측 시험 전용입니다.")
        if not math.isfinite(anc_gain) or not 0 <= anc_gain <= 18:
            raise ValueError("ANC 시험 이득은 0 ~ +18 dB의 유한한 숫자여야 합니다.")
        anc_gain = float(f"{anc_gain:.6f}")  # Check precisely the value sent to the board.
    profile = trial_profile(trial, anc_gain) if trial else (load_filter(args.filter) if args.filter else None)
    if anc_gain is not None:
        show("ANC_GAIN_CHECK " + json.dumps(profile["gain_validation"], ensure_ascii=False))
    with serial.Serial(args.port, 2000000, timeout=0.15, write_timeout=0.5) as board, raised_trial_session(board, anc_gain is not None, show) as session:
        info = identify(board)
        if profile:
            upload_filter(board, profile, info)
        if getattr(args, "sensitivity", None):
            command(board, f"K {args.sensitivity}", "OK K")
        if args.hybrid or args.urine_anc or args.zone_gate or args.zone_target:
            target = args.zone_target or "center"
            command(board, f"Z {int(args.zone_gate)} {target}", "OK Z")
        if args.listen:
            gain = args.gain if args.gain is not None else 3
            command(board, f"G {gain:g}", "OK G")
            command(board, f"M {args.listen}", "OK M")
        elif args.urine_anc:
            command(board, "U", f"OK U calibrated={int(bool(profile))}")
            if anc_gain is not None:
                try:
                    command(board, f"A {anc_gain:.6f}", "OK A")
                except (ValueError, TimeoutError) as exc:
                    raise ValueError("H7이 ANC 이득 명령을 수락하지 않았습니다. 지원 펌웨어를 확인하세요. " + str(exc)) from exc
                confirm_anc_gain(board, anc_gain, show)
                session["setup_done"] = True
        elif args.hybrid:
            if args.mask_gain is not None:
                command(board, f"V {args.mask_gain:g}", "OK V")
            command(board, "H", f"OK H calibrated={int(bool(profile))}")
        else:
            command(board, "L", f"OK L calibrated={int(bool(profile))}")
        if args.listen:
            show(f"감지 중 원음 재생 · J{args.listen} · {gain:+g} dB")
        elif args.urine_anc:
            state = "RAM 실험 계수 · 감쇠 미검증" if trial else ("검증된 보정 파일의 역위상" if profile else "보정 대기 (무음)")
            show(f"소변 ANC 전용 · {state}")
            if trial:
                show(f"실측 J{profile['ref_channel']} → J{profile['error_channel']} · 소변 연속 판정 때만 출력 · 계수 파일 저장 없음")
                show("상태 calibrated=1은 RAM 계수 로드 표시입니다. 실측 감쇠 검증과 구분합니다.")
            if anc_gain is not None:
                show(f"실험 ANC 출력 이득 {anc_gain:+g} dB (약 {10**(anc_gain/20):.2f}배) · 출력 증가가 상쇄 증가를 보장하지 않습니다.")
        elif args.hybrid:
            urine = "보정된 역위상" if profile else "보정 대기 (무음)"
            show(f"소변은 {urine} · 방귀는 H7 스피커 마스킹")
            zone_name = "정사각형 중앙" if target == "center" else "변기 커버"
            zone_use = "확실한 구역 밖 판정 제외" if args.zone_gate else "위치 표시"
            show(f"TDOA 기준은 {zone_name} · {zone_use}")
            if args.speaker_test:
                board.write(b"T\n")
            elif args.tone_test:
                command(board, "B", "OK B")
        elif profile:
            show(f"감지 중 보정된 상쇄 출력 · J{profile['ref_channel']}")
        else:
            show("소변·방귀 실시간 판별 · 스피커 무음")
        show("경과시간      판정       분류 입력                 스피커       TDOA 위치(중앙 기준)")
        renew = 0
        first = None
        last_data = time.monotonic()
        start = last_data
        try:
            while args.seconds is None or time.monotonic() - start < args.seconds:
                now = time.monotonic()
                if args.listen and now >= renew:
                    board.write(b".\n")
                    renew = now + 0.2
                line = board.readline().decode("ascii", "replace").strip()
                if (args.raw or (trial and line.startswith(("ACT ", "SD1 ")))) and line:
                    show(line)
                elif (args.hybrid or args.urine_anc) and log and line.startswith(("DET ", "ACT ", "SD1 ")):
                    print(line, file=log, flush=True)
                values = fields(line)
                if line.startswith("SD1 ") and (values.get("fault") == "1" or values.get("ready") == "0"):
                    until = time.monotonic() + 0.8
                    detail = ""
                    while time.monotonic() < until:
                        extra = board.readline().decode("ascii", "replace").strip()
                        if extra.startswith("AUDIO_FAULT"):
                            detail = extra
                            break
                    message = f"H7 오디오 정지 · {detail or line}"
                    if log:
                        print(message, file=log, flush=True)
                    raise ValueError(message)
                if line.startswith("ACT "):
                    show("스피커 → " + ACTIONS.get(values.get("action"), str(values.get("action"))))
                if line.startswith("ERR"):
                    raise ValueError(line)
                if line.startswith("DET "):
                    last_data = now
                    frame = int(values["end"])
                    if first is None:
                        first = frame
                    elapsed = ((frame-first) & 0xffffffff)/info["sample_rate_hz"]
                    targets = (("urine", "소변"),) if args.urine_anc else (("urine", "소변"), ("fart", "방귀"))
                    labels = [word for key,word in targets if values[key]=="1"]
                    label = "+".join(labels) or "미검출"
                    output = ACTIONS.get(values.get("action"), "켜짐" if values["output"] == "1" else "꺼짐")
                    pos = "위치 미확정"
                    if values.get("loc") == "1":
                        x = 100 * float(values["x"])
                        y = 100 * float(values["y"])
                        pos = f"x {x:+.0f}, y {y:+.0f} cm"
                    raw_action = f" [action={values.get('action', 'unknown')} output={values.get('output', 'unknown')}]" if trial else ""
                    show(f"{elapsed:7.1f}초      {label:6}     J{values['channel']} {values['level_db']} dBFS   {output}   {pos}{raw_action}")
                if now - last_data > 5:
                    raise TimeoutError("5초 동안 MCU 판정이 수신되지 않았습니다.")
        finally:
            if args.listen:
                board.write(b"X\nL\n")  # Continue classifying silently when monitor closes.


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", default="COM6")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--urine-predict", type=Path, metavar="PROFILE", help="지연을 반영한 주파수별 예측 ANC 프로필")
    p.add_argument("--quiet-reference", action="store_true", help="예측 ANC와 같은 조건에서 스피커를 무음으로 측정")
    mode.add_argument("--filter", help="현장 측정에서 검증된 ANC JSON")
    mode.add_argument("--listen", type=int, choices=range(1,5), metavar="J", help="감지 중 원음 재생 채널 (1~4)")
    mode.add_argument("--trial-captures", nargs=2, type=Path, metavar=("PRIMARY", "SECONDARY"),
                      help="소변 전용: 현장 실측 두 WAV로 RAM 실험 계수 계산 (감쇠 미검증, 파일 저장 없음)")
    p.add_argument("--hybrid", action="store_true", help="소변은 보정된 ANC, 방귀는 마스킹")
    p.add_argument("--urine-anc", action="store_true", help="소변 판정만 표시하고 보정된 ANC만 허용 (필터 없으면 무음)")
    p.add_argument("--sensitivity", choices=["standard", "playback"], help="기존 판정 기준 또는 휴대폰·노트북 재생용 기준 선택")
    p.add_argument("--mask-gain", type=float, help="마스킹 잡음의 기준 레벨에 대한 이득 (dB)")
    test = p.add_mutually_exclusive_group()
    test.add_argument("--speaker-test", action="store_true", help="마스킹 잡음을 한 번 짧게 재생")
    test.add_argument("--tone-test", action="store_true", help="유선 스피커 확인용 짧은 신호음 두 번 재생")
    p.add_argument("--zone-gate", action="store_true", help="확실하게 목표 구역 밖으로 추정된 이벤트 제외")
    p.add_argument("--zone-target", choices=["center","cover"], help="위치 비교 기준: 정사각형 중앙 또는 변기 커버")
    p.add_argument("--gain", type=float, help="원음 재생 이득 (dB)")
    p.add_argument("--anc-gain", type=float, help="실측 소변 ANC 시험 출력 이득 0~18 dB (--urine-anc --trial-captures 전용)")
    p.add_argument("--seconds", type=float, help="표시할 시간 (초)")
    p.add_argument("--raw", action="store_true", help="보드 상태와 처리 시간도 표시")
    p.add_argument("--log", type=Path, help="실시간 판정 텍스트를 남길 새 파일")
    try:
        args = p.parse_args()
        with (args.log.open("x", encoding="utf-8") if args.log else nullcontext()) as log:
            run(args, log)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f"MCU 판별을 시작하거나 유지할 수 없습니다. {exc}\n")
