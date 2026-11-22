"""Measure original B replay with the matched J4 reference and J2 target."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime
from itertools import count
import json
import os
from pathlib import Path
import sys

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER / "host"))

from known_source import run as run_board
from mcu_sound import fields
from compare_known_capture import evaluate, read_trace, sha, source_phase


class TrialLog:
    def __init__(self, file, console, speaker_off=False, cue=None):
        self.file = file
        self.console = console
        self.matched = False
        self.driven = False
        self.speaker_off = speaker_off
        self.cue = cue or ("READY OFF" if speaker_off else "READY ANC")
        self.quiet_confirmed = False

    def write(self, line):
        written = self.file.write(line)
        if line.startswith("B 재생 대기"):
            print(f"{self.cue} · 지금 02_urine_B.mp3를 0초부터 한 번 재생하세요.", file=self.console, flush=True)
        elif line.startswith(("SD1 ", "METER ")):
            values = fields(line)
            if self.speaker_off and values.get("mode") == "known_B":
                if values.get("known_quiet") != "1":
                    raise ValueError("H7이 무음 설정을 확인하지 못했습니다.")
                self.quiet_confirmed = True
            if not self.matched and (values.get("known_lock") == "1" or float(values.get("gate_fraction", 0)) > 0):
                print("J4에서 B 파형 동기 확인", file=self.console, flush=True)
                self.matched = True
            if not self.driven and (int(values.get("known_driven", 0)) > 0 or float(values.get("drive_peak", 0)) > 0):
                if self.speaker_off:
                    raise ValueError("무음 시험 중 상쇄 출력 신호가 보고되어 측정을 중지합니다.")
                print("H7에서 0이 아닌 상쇄 신호 생성 확인", file=self.console, flush=True)
                self.driven = True
        return written

    def flush(self):
        self.file.flush()


def report_control(meta, rows):
    start, end = 5.25, 14.45

    def report(label, info, data):
        rate = info["native_fs"] / info["stride"]
        phase, _ = source_phase(data["index"], rate)
        locked = phase[phase >= 0] / rate
        count = ((locked >= start) & (locked < end)).sum()
        print(f"{label} · B {start:.2f}~{end:.2f}초에서 동기 유지 {count / rate:.2f}초")
        if len(locked) and locked[0] > start:
            print(f"첫 동기가 B {locked[0]:.2f}초에 잡혀 비교 구간의 앞부분은 기록되지 않았습니다.")

    report("이번 스피커 OFF", meta, rows)
    on = FOLDER / "ON_20261119_184424_251386" / "on.trace"
    if on.is_file():
        previous, data = read_trace(on)
        if previous["asset_sha256"] == meta["asset_sha256"] and data["command"].any():
            report("18시 44분 스피커 ON", previous, data)


def capture_one(settings, cue):
    with settings.capture.with_suffix(".log").open("x", encoding="utf-8") as log, open(os.devnull, "w") as quiet:
        status = TrialLog(log, sys.stdout, settings.quiet_reference, cue)
        with redirect_stdout(quiet):
            run_board(settings, status)
    return status


def check_arm(path, arm, asset_hash, profile_hash):
    meta, rows = read_trace(path)
    number = {"A": 1, "B": 2}[arm]
    expected = dict(crossover_pair_id=path.parent.name, requested_ab=number, known_ab=number,
                    requested_output_percent=50, known_output_percent=50, known_band_spill=1,
                    delay=96, asset_sha256=asset_hash, profile_sha256=profile_hash)
    if not all(meta.get(k) == v for k,v in expected.items()):
        raise ValueError("저장된 파형의 교차 시험 조건이 일치하지 않습니다.")
    if not len(rows) or not (rows["index"] >= 0).any():
        raise ValueError("저장된 파형에서 B 음원 동기를 확인하지 못했습니다.")
    peak = max(abs(int(rows["command"].min())), abs(int(rows["command"].max())))
    if not 0 < peak <= 1950:
        raise ValueError(f"실제 DAC 최댓값 {peak}이 50% 교차 시험 범위를 벗어났습니다.")


def run_crossover(profile, resume, no_prompt):
    from compare_crossover import compare_crossover
    if resume:
        pair = (FOLDER / resume).resolve()
        if not pair.is_dir() or pair.parent != FOLDER.resolve() or not pair.name.startswith("CROSSOVER_"):
            raise ValueError("이어 측정할 기존 CROSSOVER_ 폴더를 지정하세요.")
    else:
        pair = FOLDER / datetime.now().strftime("CROSSOVER_%Y%m%d_%H%M%S_%f")
        pair.mkdir(exist_ok=False)
    print(f"교차 시험 기록  {pair}", flush=True)
    print(f"중단 후 이어서 측정할 때는 --crossover {pair.name} 옵션을 사용하세요.", flush=True)
    asset_hash, profile_hash = sha(profile.with_suffix(".pcm")), sha(profile)
    captures = []
    for arm in ("A", "B"):
        for attempt in count(1):
            stem = arm.lower() if attempt == 1 else f"{arm.lower()}_retry_{attempt}"
            trace = pair / (stem + ".trace")
            sidecar = trace.with_suffix(".trace.json")
            if not any(p.exists() for p in (trace, sidecar, trace.with_suffix(".log"))):
                break
            try:
                check_arm(trace, arm, asset_hash, profile_hash)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                print(f"{arm}의 이전 기록 {trace.name}은 그대로 보관합니다. {exc}", flush=True)
                continue
            print(f"{arm} 측정 기록 확인 · {trace.name}", flush=True)
            break
        if not trace.exists():
            cue = f"READY {arm}"
            if not no_prompt:
                input(f"휴대폰에서 같은 음원을 0초에 두세요. {arm} 측정 준비가 되면 Enter를 누르고 {cue}를 기다리세요. ")
            settings = argparse.Namespace(profile=profile, port="COM6", quiet_reference=False, raw=False,
                                          capture=trace, seconds=120, half_drive=True, crossover_arm=arm)
            capture_one(settings, cue)
            if not trace.is_file():
                print(f"{arm} 측정 파형이 저장되지 않았습니다. {trace.with_suffix('.log')}를 확인하세요.", flush=True)
                return 1
            check_arm(trace, arm, asset_hash, profile_hash)
            print(f"{arm} 측정 저장 · {trace.name}", flush=True)
        captures.append(trace)
    return 0 if compare_crossover(*captures)["status"] == "ok" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-prompt", action="store_true", help="Enter 입력 없이 H7 측정 준비")
    parser.add_argument("--speaker-off", action="store_true", help="H7을 무음으로 두고 같은 B 동기화 성능 측정")
    parser.add_argument("--j4-corrected", action="store_true", help="J4 스피커 유입 보정 시험 펌웨어 사용")
    parser.add_argument("--half-drive", action="store_true", help="J4 보정을 적용하고 상쇄 신호를 50%%로 출력")
    parser.add_argument("--crossover", nargs="?", const="", metavar="기존_측정_폴더",
                        help="같은 원본 B를 두 번 재생해 교차 시험. 기존 폴더를 지정하면 이어서 진행")
    args = parser.parse_args()
    crossover = args.crossover is not None
    if crossover and args.speaker_off:
        parser.error("--crossover는 --speaker-off와 함께 사용할 수 없습니다.")
    corrected = crossover or args.j4_corrected or args.half_drive
    profile = FOLDER / ("B_tracking150_900.json" if corrected else "B_reference_eq.json")
    baseline = FOLDER / "primary_B.wav"
    provenance = json.loads(profile.read_text(encoding="utf-8"))["acoustic_provenance"]
    for path, key in [(baseline, "primary_selected_sha256"),
                      (baseline.with_suffix(".wav.json"), "primary_selected_sidecar_sha256"),
                      (FOLDER / "raw" / "primary_0001.wav", "primary_source_sha256"),
                      (FOLDER / "raw" / "primary_0001.wav.json", "primary_source_sidecar_sha256")]:
        if sha(path) != provenance[key]:
            raise ValueError(f"기준 녹음 파일 검증 실패  {path}")
    print("휴대폰 위치와 볼륨을 기준 녹음 때와 같게 두고 원본 02_urine_B.mp3를 준비하세요.", flush=True)
    if crossover:
        return run_crossover(profile, args.crossover, args.no_prompt)
    mode = "OFF" if args.speaker_off else "ON"
    cue = "READY OFF" if args.speaker_off else "READY ANC"
    if args.half_drive and not args.speaker_off:
        cue += " 50%"
    if not args.no_prompt:
        input(f"준비되면 Enter를 누르고 {cue} 안내가 뜰 때까지 기다리세요. ")
    folder = FOLDER / (mode + datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))
    folder.mkdir(exist_ok=False)
    trace = folder / f"{mode.lower()}.trace"
    settings = argparse.Namespace(profile=profile, port="COM6", quiet_reference=args.speaker_off, raw=False,
                                  capture=trace, seconds=120, half_drive=args.half_drive)
    print(f"측정 기록  {folder}", flush=True)
    log_path = trace.with_suffix(".log")
    status = capture_one(settings, cue)
    if not trace.is_file():
        reason = "동기 확인 후 파형 저장 미완료" if status.matched else "B 파형 동기 미확인"
        print(f"{reason} · {log_path.name}을 확인하세요.")
        return 1
    meta, rows = read_trace(trace)
    lock_seconds = (rows["index"] >= 0).sum() * meta["stride"] / meta["native_fs"]
    print(f"저장된 파형에서 B 동기 유지 시간 {lock_seconds:.2f}초")
    if args.speaker_off:
        if (not status.quiet_confirmed or rows["command"].any()
                or meta["asset_sha256"] != sha(profile.with_suffix(".pcm"))):
            raise ValueError("무음 시험의 출력 또는 프로필 확인에 실패했습니다.")
        print("H7 스피커 출력 0 확인")
        report_control(meta, rows)
        return 0
    if not status.driven and not rows["command"].any() and not rows["gate"].any():
        print("상쇄 출력이 켜진 구간이 없어 J2 감쇠량을 계산하지 않았습니다.")
        return 1
    if args.half_drive:
        from compare_half_trial import compare_half_trial
        samples = rows["command"]
        peak = max(abs(int(samples.min())), abs(int(samples.max())))
        if not 0 < peak <= 2048:
            print(f"상쇄 출력의 실측 최댓값 {peak}이 50% 시험 범위를 벗어났습니다. 기록은 {trace}에 저장했습니다.")
            return 1
        return 0 if compare_half_trial(FOLDER, trace)["status"] == "ok" else 1
    report = evaluate(baseline, trace, folder / "comparison", profile)
    db = report["treatment_150_3000_hz"]["reduction_db"]
    print(f"J2 실측 감쇠량 {db:+.2f} dB · 150~3000 Hz · 전체 비교 구간 {report['audio_seconds']:.2f}초")
    print("양수이면 상쇄를 켰을 때 작아졌고, 음수이면 커졌습니다.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("측정을 중단했습니다.", file=sys.stderr)
        raise SystemExit(130)
    except (EOFError, OSError, RuntimeError, KeyError, ValueError) as exc:
        print(f"측정 또는 비교를 완료하지 못했습니다. {exc}", file=sys.stderr)
        raise SystemExit(1)
