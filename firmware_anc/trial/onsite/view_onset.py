"""VIEW 기록에서 소리가 언제 시작됐나 (J4, J2 의 150~900 Hz 와 2~8 kHz 를 0.25초씩). 파일만 읽는다.
 python view_onset.py <VIEW 폴더> <찾은 초> ...
 폴더는 경로로 주거나, firmware_anc\\trial 아래의 이름만 준다. <찾은 초> 는 view_check.py 가 적는 '찾음 n초' 다."""
import sys

import numpy as np
from scipy import signal

import onsite_common as O

if len(sys.argv) < 3:
    raise SystemExit(__doc__)
folder = O.view_folder(sys.argv[1])
marks = [float(v) for v in sys.argv[2:]]
VIEW = 52083 / 2.0
data = (folder / "raw.bin").read_bytes()
frames, i, n = bytearray(), 0, len(data)
while i < n:
    if data[i] == 0xA5:
        if n - i < 12:
            break
        frames += data[i + 4:i + 12]
        i += 12
        continue
    j = data.find(b"\n", i)
    if j < 0:
        break
    i = j + 1
pcm = np.frombuffer(bytes(frames), dtype="<i2").reshape(-1, 4).astype(np.float64)
pcm -= pcm.mean(axis=0)


def band(x, lo, hi):
    return signal.sosfiltfilt(signal.butter(4, [lo, hi], btype="band", fs=VIEW, output="sos"), x)


low4, low2, high2 = band(pcm[:, 3], 150, 900), band(pcm[:, 1], 150, 900), band(pcm[:, 1], 2000, 8000)
step = int(0.25 * VIEW)
for mark in marks:
    print(f"찾은 때 {mark:.2f}초 앞뒤 (0.25초씩 RMS):  시각   J4 150~900   J2 150~900   J2 2~8k")
    for t in np.arange(mark - 6.0, mark + 1.01, 0.25):
        a = int(t * VIEW)
        if a < 0 or a + step > len(pcm):
            continue
        r = lambda x: float(np.sqrt(np.mean(x[a:a + step] ** 2)))      # noqa: E731
        print(f"   {t:6.2f}   {r(low4):8.1f}   {r(low2):8.1f}   {r(high2):8.1f}" + ("   <- 찾음" if abs(t - mark) < 0.13 else ""))
