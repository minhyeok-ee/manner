"""하이브리드 시험: 알려진 B 음원의 낮은 대역은 상쇄, 그 위는 마스킹 잡음
======================================================================
[왜] 2026-11-19 J2 실측에서 B 동기 상쇄는 150~350 Hz 만 줄였고 700 Hz 위는 오히려 키웠다. 그래서 상쇄 출력은
     낮은 대역만 남기고(host/make_hybrid_asset.py 가 만든 표), 그 위는 마스킹 잡음으로 덮는다.
     펌웨어(firmware_anc, sound_detect 빌드)의 KM / KNHA / KNHB 명령을 쓴다.

[하는 일] 같은 02_urine_B.mp3 를 두 번 재생한다 (A, B). 보드는 J4 로 재생 위치를 찾고, 6~14초 동안
     마스킹 잡음을 내면서 상쇄 출력을 2초씩 번갈아 켠다 (A 는 1, 3번 구간, B 는 2, 4번 구간).
     끝나면 J2 기록으로 '상쇄를 켠 구간 / 끈 구간'을 대역별로 견준다 (host/compare_hybrid.py).
     --no-mask 는 마스킹 잡음 없이 상쇄만 번갈아 켠다 (상쇄가 얼마나 줄이는지만 잴 때).

[조건] 스피커, 마이크(J4 기준 / J2 측정), 앰프 볼륨이 표를 만든 측정 때와 같아야 상쇄가 맞는다
     (B_hybrid* 는 2026-11-19, B_takes* 는 그 표를 만들 때 잰 스피커 경로).
     휴대폰은 같은 자리, 같은 볼륨으로 0초부터 한 번 재생한다. 마스킹 레벨은 앰프가 아니라 --mask-db 로 바꾼다.

실행 (firmware_anc/trial 에서):
    python run_hybrid.py                                  # 350 Hz 아래 상쇄 + 1000 Hz 위 마스킹(0 dB)
    python run_hybrid.py --profile B_hybrid500 --mask-db 3
    python run_hybrid.py --mask-hp 500                    # 마스킹을 더 낮은 데서부터 (J4 추적 대역 150~900 Hz 와 겹친다)
    python run_hybrid.py --profile B_takes700 --no-mask   # make_takes_asset.py 가 만든 표, 마스킹 없이
    python run_hybrid.py --profile B_takes700 --mask-clip nature_mask.json   # 자연음 클립, +5 dB
    python run_hybrid.py --resume HYBRID_20261123_170000_000000   # A 만 받고 끊겼을 때 이어서
"""
import argparse
from datetime import datetime
from pathlib import Path
import sys

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER / "host"))

from run_anc import capture_one          # noqa: E402  (READY 안내와 기록 파일 처리)
from compare_hybrid import compare_hybrid  # noqa: E402

NO_MASK_DB = -99.0                       # KM <hp> -99: 마스킹 잡음의 크기 0


def mask_ok(mask_hp, mask_db):
    return 300 <= mask_hp <= 3000 and (-18 <= mask_db <= 12 or mask_db == NO_MASK_DB)


def measure_pair(profile, pair, port="COM6", mask_hp=1000.0, mask_db=0.0, no_prompt=False, bands=None, mask_clip=None):
    """같은 B 를 두 번(A, B) 재생해 pair 폴더에 a.trace / b.trace 를 받고 견준다 (이미 있는 기록은 다시 받지 않는다).
    profile: 표의 .json, bands: compare_hybrid 에 넘길 대역. 반환: 비교 결과(dict) 또는 None (기록이나 비교가 안 됐을 때).
    mask_clip: 자연음 클립의 .json (있으면 마스킹 잡음 대신 그 클립을 낸다. host/nature_clip.py)."""
    hybrid = dict(hp=mask_hp, db=mask_db)
    if mask_clip:
        hybrid["clip"] = str(mask_clip)
    traces = []
    for arm in ("A", "B"):
        trace = pair / f"{arm.lower()}.trace"
        if not trace.exists():
            for stale in (trace.with_suffix(".log"), Path(str(trace) + ".json")):
                if stale.exists():          # 끊긴 시도의 흔적: 이름을 바꿔 둔다
                    stale.rename(stale.with_name(stale.name + datetime.now().strftime(".failed_%H%M%S")))
            cue = f"READY {arm}"
            if not no_prompt:
                input(f"휴대폰에서 같은 음원을 0초에 두세요. {arm} 준비가 되면 Enter 를 누르고 {cue} 를 기다리세요. ")
            settings = argparse.Namespace(profile=profile, port=port, quiet_reference=False, raw=False,
                                          capture=trace, seconds=120, half_drive=False, crossover_arm=arm,
                                          hybrid=dict(hybrid))
            capture_one(settings, cue)
            if not trace.is_file():
                print(f"{arm} 기록이 저장되지 않았습니다. {trace.with_suffix('.log').name} 를 확인하세요.", flush=True)
                return None
            print(f"{arm} 기록 저장 · {trace.name}", flush=True)
        traces.append(trace)
    try:
        return compare_hybrid(*traces, bands=bands)
    except (OSError, KeyError, ValueError) as exc:
        print(f"하이브리드 비교 보류 · {exc}")
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description="하이브리드 시험: B 의 낮은 대역은 상쇄, 그 위는 마스킹 잡음 (같은 B 를 두 번 재생)")
    ap.add_argument("--profile", default="B_hybrid350",
                    help="상쇄 파형 표 이름 (make_hybrid_asset.py 또는 make_takes_asset.py 가 만든 것)")
    ap.add_argument("--port", default="COM6")
    ap.add_argument("--mask-hp", type=float, default=1000.0, help="마스킹 잡음의 아래쪽 끝 (Hz, 300~3000)")
    ap.add_argument("--mask-db", type=float, default=0.0, help="마스킹 레벨 (dB, -18~12. 0 dB = DAC RMS 1000. -99 = 없음)")
    ap.add_argument("--no-mask", action="store_true", help="마스킹 잡음 없이 상쇄만 (= --mask-db -99)")
    ap.add_argument("--mask-clip", metavar="json", help="마스킹 잡음 대신 자연음 클립을 낸다 (host/make_nature_mask.py 가 만든 "
                    "nature_mask.json). --mask-db 를 적지 않으면 +5 dB. 아래쪽 끝은 클립의 것을 쓴다")
    ap.add_argument("--resume", metavar="폴더", help="이어서 받을 HYBRID_ 폴더")
    ap.add_argument("--no-prompt", action="store_true", help="Enter 를 기다리지 않는다")
    a = ap.parse_args(argv)
    if a.no_mask:
        a.mask_db = NO_MASK_DB
    if not mask_ok(a.mask_hp, a.mask_db):
        ap.error("--mask-hp 는 300~3000 Hz, --mask-db 는 -18~12 dB (또는 --no-mask)")
    clip = None
    if a.mask_clip:
        import nature_clip
        if a.mask_db == NO_MASK_DB:
            ap.error("--mask-clip 은 --no-mask / --mask-db -99 와 같이 쓸 수 없습니다")
        # 레벨을 명령줄에 적지 않았으면 클립은 귀로 정한 +5 dB 로 낸다 (--mask-db 의 기본값 0 은 잡음일 때의 것이다)
        given = sys.argv[1:] if argv is None else argv
        if not any(str(word).split("=", 1)[0] in ("--mask-db", "--mask-d") for word in given):
            a.mask_db = nature_clip.DEFAULT_DB
        try:
            clip = nature_clip.load_clip(nature_clip.find_clip(a.mask_clip, FOLDER))
        except ValueError as exc:
            print(exc)
            return 1
        a.mask_hp = clip["mask_hp_hz"]
    profile = FOLDER / (a.profile + ".json")
    if not profile.is_file() or not profile.with_suffix(".pcm").is_file():
        print(f"{profile.name} 이 없습니다. 먼저 python host/make_hybrid_asset.py (또는 host/make_takes_asset.py) 를 실행하세요.")
        return 1
    if a.resume:
        pair = (FOLDER / a.resume).resolve()
        if not pair.is_dir() or not pair.name.startswith("HYBRID_"):
            print("이어서 받을 HYBRID_ 폴더를 지정하세요.")
            return 1
    else:
        pair = FOLDER / datetime.now().strftime("HYBRID_%Y%m%d_%H%M%S_%f")
        pair.mkdir()
    print(f"하이브리드 시험 기록  {pair}", flush=True)
    print("휴대폰 위치와 볼륨을 기준 녹음 때와 같게 두고 원본 02_urine_B.mp3 를 준비하세요.", flush=True)
    if clip:
        for line in nature_clip.level_lines(clip, a.mask_db):
            print(line, flush=True)
        return 0 if measure_pair(profile, pair, a.port, a.mask_hp, a.mask_db, a.no_prompt, mask_clip=clip["json_path"]) else 1
    return 0 if measure_pair(profile, pair, a.port, a.mask_hp, a.mask_db, a.no_prompt) else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("측정을 중단했습니다.", file=sys.stderr)
        raise SystemExit(130)
    except (EOFError, OSError, RuntimeError, ValueError, TimeoutError) as exc:
        print(f"측정을 끝내지 못했습니다. {exc}", file=sys.stderr)
        raise SystemExit(1)
