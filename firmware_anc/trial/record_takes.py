"""B 음원 녹음 모으기: 같은 02_urine_B.mp3 를 여러 번 틀어 4채널 원본으로 남긴다 (ANC 를 B 에 맞추는 자료)
=========================================================================================
[왜] 같은 파일을 다시 틀어도 마이크에 닿는 파형은 조금씩 다르다 (2026-11-19 에는 재생 사이 일치가 약 5 dB 였다).
     여러 번 받은 것을 견주면 '매번 같은 부분'과 '달라지는 부분'을 가를 수 있고, 재생 위치를 맞추는 기준 파형과
     역위상을 B 한 곡에 맞춰 다시 만들 수 있다 (B 에만 맞는 과적합이어도 된다는 전제).

[받는 것] 보드(firmware_anc)의 P 모드: 스피커는 조용하고 J1~J4 를 52 kHz 원본 그대로 받는다. 한 번에 한 파일.
     takes/B_날짜_시각_번호.wav (+ .json). 한 번(22초)에 약 9 MB 다.
     --secondary 는 스피커 경로를 잰다 (스피커에서 시험 잡음이 난다. 휴대폰은 끈다). 배치가 바뀌었으면 한 번 받는다.

[조건] 녹음하는 동안 배치를 바꾸지 않는다: 마이크 네 개, 스피커, 휴대폰 자리와 볼륨, 앰프 볼륨, 문.
     휴대폰은 매번 0초부터 끝까지 한 번 재생한다. 사람은 같은 자리에 가만히 있는다 (움직이면 반사가 달라진다).

실행 (firmware_anc/trial 에서):
    python record_takes.py                      # B 를 12번 받는다 (Enter -> '수음 중' -> 바로 재생)
    python record_takes.py --takes 20           # 20번
    python record_takes.py --secondary          # 스피커 경로 한 번 (10초, 스피커에서 잡음이 난다)
"""
import argparse
from datetime import datetime
from pathlib import Path
import sys

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER / "host"))

from anc_measure import capture      # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description="B 음원 녹음 모으기 (4채널 원본, 스피커는 조용히)")
    ap.add_argument("--takes", type=int, default=12, help="받을 횟수")
    ap.add_argument("--seconds", type=float, default=22.0, help="한 번의 길이 (B 는 16초. 누르는 시간까지 넉넉히)")
    ap.add_argument("--port", default="COM6")
    ap.add_argument("--ref", type=int, default=4, help="기준 마이크 (재생 위치를 찾는 채널)")
    ap.add_argument("--error", type=int, default=2, help="대상 마이크 (줄이려는 자리)")
    ap.add_argument("--secondary", action="store_true", help="스피커 경로를 한 번 잰다 (스피커에서 시험 잡음이 난다)")
    ap.add_argument("--no-prompt", action="store_true", help="Enter 를 기다리지 않는다")
    a = ap.parse_args(argv)
    if not 1 <= a.takes <= 60 or not 3 <= a.seconds <= 60:
        ap.error("--takes 는 1~60, --seconds 는 3~60")
    out = FOLDER / "takes"
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if a.secondary:
        path = out / f"secondary_{stamp}.wav"
        if not a.no_prompt:
            input("휴대폰 재생을 끄고 조용히 한 뒤 Enter (스피커에서 10초 동안 시험 잡음이 난다) ")
        capture(argparse.Namespace(mode="secondary", output=path, port=a.port, ref=a.ref, error=a.error, seconds=10.0))
        print(f"스피커 경로 저장 · {path}")
        return 0
    print(f"B 를 {a.takes}번 받는다. 저장 위치 {out}")
    print("매번: 휴대폰을 0초에 두고 Enter -> 'primary: ...초 수음 중' 이 뜨면 바로 재생 -> 끝까지 둔다")
    done = 0
    for k in range(1, a.takes + 1):
        path = out / f"B_{stamp}_{k:02d}.wav"
        if not a.no_prompt:
            try:
                input(f"[{k}/{a.takes}] 준비되면 Enter ")
            except EOFError:
                break
        try:
            capture(argparse.Namespace(mode="primary", output=path, port=a.port, ref=a.ref, error=a.error,
                                       seconds=a.seconds))
            done += 1
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"[{k}/{a.takes}] 받지 못했다: {exc}  (다시 하려면 그대로 Enter)")
    print(f"{done}번 받았다 · {out}")
    return 0 if done else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("녹음을 중단했습니다.", file=sys.stderr)
        raise SystemExit(130)
