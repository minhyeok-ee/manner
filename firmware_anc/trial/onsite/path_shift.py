"""잰 스피커 경로 둘을 견준다 (파일만 읽는다): 뒤의 것이 앞의 것보다 몇 프레임 일찍 / 늦게 닿나, 크기는 같은가.
 보드를 리셋하거나 껐다 켠 앞뒤로 (아무것도 건드리지 않고) 경로를 두 번 재서 넣으면, 지연이 보드 쪽에서 바뀌는지 알 수 있다.
   python path_shift.py <앞.npz> <뒤.npz>
   (경로로 주거나 이름만 준다: 이름만 주면 firmware_anc\\trial, 그다음 trial\\takes 에서 찾는다.
    예: path_shift.py speaker_path_20261124_132301.npz speaker_path_20261124_173421.npz)
 통과: J4, J2 모두 |차이| <= 0.5 프레임, 크기 차이 <= 0.5 dB.  2 프레임을 넘으면 그 경로로 만든 표 / 탭은 다시 만들어야 한다
 (2026-11-24: 17:34 에 잰 경로와 21:16 의 실제 경로가 J4 5.5 / J2 7.1 프레임 달랐고, 그때 known_conf 가 0.94 -> 0.80~0.85,
  J2 감소가 160~700 Hz 에서 2 dB 쯤 줄었다)."""
import sys

import numpy as np

import onsite_common as O

FS = 52083


def load(path):
    z = np.load(O.trial_file(path, "takes"), allow_pickle=False)
    return z["freq"], {"J4": z["g_ref"], "J2": z["g_error"]}, str(z["stamp"]) if "stamp" in z.files else "?"


def shift(f, ga, gb, lo=150.0, hi=1480.0):
    ok = (np.abs(ga) > 0) & (np.abs(gb) > 0) & (f >= lo) & (f <= hi)
    ratio, w = gb[ok] / ga[ok], np.abs(ga[ok]) ** 2
    best = (1e30, 0.0, 0j)
    for tau in np.arange(-60, 60.001, 0.05) / FS:
        rot = ratio * np.exp(-2j * np.pi * f[ok] * tau)          # 뒤의 것이 tau 만큼 일찍 닿으면 위상이 +2 pi f tau
        c = np.sum(w * rot) / np.sum(w)
        e = np.sum(w * np.abs(rot - np.abs(c)) ** 2)
        if e < best[0]:
            best = (e, tau, c)
    e, tau, c = best
    return tau * FS, 20 * np.log10(np.abs(c)), 10 * np.log10(e / np.sum(w * np.abs(ratio) ** 2))


def main(a, b):
    fa, ga, sa = load(a)
    fb, gb, sb = load(b)
    if len(fa) != len(fb):
        raise SystemExit("두 파일의 격자가 다르다")
    print(f"앞 {sa} · 뒤 {sb}")
    worst = 0.0
    for mic in ("J4", "J2"):
        frames, db, left = shift(fa, ga[mic], gb[mic])
        worst = max(worst, abs(frames))
        print(f"  {mic}: 뒤의 것이 {frames:+.2f} 프레임 ({frames / FS * 1e6:+.0f} us) 일찍 닿는다 · 크기 {db:+.2f} dB · 시간 차이 하나로 설명되지 않는 몫 {left:.1f} dB")
    print("같다고 봐도 된다 (0.5 프레임 안)" if worst <= 0.5 else
          ("조금 다르다 (0.5~2 프레임): 표를 다시 만드는 편이 낫다" if worst <= 2.0 else "다르다 (2 프레임 넘음): 표와 탭을 다시 만든다"))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
