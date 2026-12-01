"""NatureClip::sample 을 그대로 옮긴 것 (정수 계산). 보드가 스피커로 낸 물소리의 DAC 값을 프레임마다 되살린다.
 view_path_check.py 가 쓴다. 파일만 읽는다.
 clip_dac(n, start_count=0): 포락선이 다 올라온 채로 낸 n 프레임 (소리가 난 프레임을 start_count 번째부터 센다).
 포락선(올릴 때 6씩 = 105 ms)은 envelope_up(n) 으로 따로 곱한다."""
import json

import onsite_common as O       # numba 보다 먼저 (캐시 자리)

import numpy as np              # noqa: E402
from numba import njit          # noqa: E402

TRIAL = O.TRIAL
C = np.array([10339, -3183, 1624, -902, 492, -249, 110, -39], dtype=np.int64)


def load_clip(name="nature_mask_spk"):
    config = json.loads((TRIAL / f"{name}.json").read_text(encoding="utf-8-sig"))
    data = np.frombuffer((TRIAL / f"{name}.pcm").read_bytes(), dtype="<i2").astype(np.int64)
    assert len(data) == config["samples"]
    return data, config


def gain_q16(data, db):
    power = int(np.sum(data * data))
    rms = np.float32(np.sqrt(np.float32(power / len(data))))
    return int(np.floor(np.float32(65536.0) * np.float32(1000.0) * np.float32(10.0) ** np.float32(db / 20.0) / rms + np.float32(0.5)))


@njit(cache=True)
def _clip(data, gain, start_count, n, out):
    samples = len(data)
    pos = (start_count // 2) % samples
    odd = (start_count & 1) == 1
    for i in range(n):
        if not odd:
            v = data[(pos + 7) % samples]
        else:
            acc = 8192
            for k in range(8):
                acc += C[k] * (data[(pos + 7 - k) % samples] + data[(pos + 8 + k) % samples])
            v = acc >> 14
            pos += 1
            if pos >= samples:
                pos = 0
        odd = not odd
        y = (v * gain + 32768) >> 16
        if y > 8000:
            y = 8000
        if y < -8000:
            y = -8000
        out[i] = y


def clip_dac(data, db, n, start_count=0):
    out = np.zeros(n, np.int64)
    _clip(data, gain_q16(data, db), int(start_count), int(n), out)
    return out


def apply_envelope(y, first_envelope=6):
    """올라가는 포락선: 첫 프레임이 6, 프레임마다 +6, 32768 에서 멈춘다. value = y * env / 32768 (0 쪽으로 버림)."""
    env = np.minimum(first_envelope + 6 * np.arange(len(y), dtype=np.int64), 32768)
    v = y * env
    return np.where(v >= 0, v // 32768, -((-v) // 32768))
