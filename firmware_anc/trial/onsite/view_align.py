"""통합 화면의 기록(VIEW_*)에서 재생마다: 언제 찾았나, 그리고 그 재생이 찾는 격자(8행)에서 몇 행 어긋나 있었나 (파일만 읽는다).
   python view_align.py <VIEW 폴더>      (경로로 주거나, firmware_anc\\trial 아래의 이름만 준다)
 보드는 못 찾은 동안 0.117초마다 한 번 표 전체를 8행 간격으로 훑는다 (coarseSearch). 블록(32프레임 = 8행)이 그 간격과 같아서
 시도하는 순간의 자리가 격자에서 어긋난 만큼(-4 ~ +4행)은 재생 내내 거의 그대로다 (음원과 보드의 속도가 같으면).
 PC 모형 (2026-11-25 의 분석): 어긋남이 3행 안이면 첫 소리부터 0.3~0.5초에 찾고, 3.2행을 넘으면 조용한 방에서도 절반쯤은 1~3초 걸린다.
 읽는 법: '첫 소리부터' 가 1초를 넘은 재생의 어긋남이 3행을 넘으면 그 까닭이다 (2026-11-24 21:16 의 재생 1: +3.6행, 4.1초)."""
import sys
from pathlib import Path

import numpy as np

import lockdata as L

FIRST_SOUND_S = 0.5          # 표에서 첫 소리가 나는 자리 (B_takes700: 0.50초)


def main(folder):
    v = L.load_view(folder)
    sd, f0 = v["sd"], v["f0"]
    plays, cur, prev = [], None, None
    for s in sd:
        if s["lock"] and not (prev and prev["lock"]):
            cur = []
            plays.append(cur)
        if s["lock"]:
            cur.append(s)
        prev = s
    print(f"{Path(folder).name}: {len(v['pcm']) / L.VIEW:.1f}초 · 찾은 횟수 {len(plays)}")
    for i, p in enumerate(plays, 1):
        pts = np.array([(s["rx"], s["index"]) for s in p], dtype=np.float64)
        rx, idx = pts[0]
        # 블록 끝의 행 r (r & 7 == 7) 에서의 자리: index 는 프레임 rx - 1 의 자리다 (rx 는 32 의 배수)
        r = int(rx) // 4 - 1
        pos_r = idx - (rx - 1 - 4 * r) / 4.0
        m = ((pos_r - 7 + 4) % 8) - 4
        # SD1 한 줄 안에서 rx 를 적은 뒤 known_index 를 적기 전에 인터럽트가 한 블록 돌면 index 만 8행(32프레임) 앞선다
        # (2026-11-24 21:16 의 재생 2: 12줄 가운데 3줄). 그런 줄은 8행을 되돌려 놓고 속도를 구한다.
        d = pts[:, 1] - pts[:, 0] / 4.0
        late = d - np.min(d) > 4.0
        pts[late, 1] -= 8.0
        slope = np.polyfit(pts[:, 0] - rx, pts[:, 1], 1)[0] * 4 if len(pts) > 3 else 1.0
        if late.any():
            print(f"   (index 가 rx 보다 한 블록 앞선 줄 {int(late.sum())} / {len(pts)}: 8행 되돌렸다)")
        conf = [s["conf"] for s in p if s["gate"]]
        print(f" 재생 {i}: 찾음 기록 {(rx - f0) / L.FS:.2f}초 · 음원 {idx / L.ROW:.2f}초 자리 (첫 소리부터 {idx / L.ROW - FIRST_SOUND_S:.2f}초) · "
              f"격자와의 어긋남 {m:+.1f}행 · 속도 차이 {(slope - 1) * 1e6:+.0f} ppm (1초에 {(slope - 1) * L.ROW:+.2f}행씩 옮겨 간다)"
              + (f" · 상쇄 중 known_conf 중앙 {np.median(conf):.2f}" if conf else ""))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
