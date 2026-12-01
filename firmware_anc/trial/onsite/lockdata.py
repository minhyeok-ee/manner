"""잠금 분석용 공통 도구 (파일만 읽는다. 포트를 열지 않는다). view_align.py 와 view_path_check.py 가 쓴다.
 - load_view(folder): VIEW 기록(raw.bin) -> 절반 속도 PCM, seq, 글줄, SD1(스트림 자리 포함), 첫 샘플의 보드 프레임 번호
 - rows_from_view(v, f0): 절반 속도 채널 하나 -> 추적기가 보는 행 표본 (보드 상자 [4k-3 .. 4k] 의 평균). 행 번호 k 는 절대값
 - rows_from_native(x): 52 kHz 채널 하나 -> 같은 행 표본 (프레임 0 이 & 3 == 0 이라고 친다)
 - band_ring(obs, taps=None, drive=None): J4Feedback::extract 의 대역 필터 (float32, 보드와 같은 순서) -> 고리에 들어가는 int16
"""
import sys

import onsite_common as O       # numba 보다 먼저 (캐시 자리)

import numpy as np              # noqa: E402
from numba import njit          # noqa: E402
from scipy import signal        # noqa: E402

O.block_port()
TRIAL = O.TRIAL
sys.path.insert(0, str(TRIAL / "host"))
import known_link as K          # noqa: E402
import sim_board as S           # noqa: E402

FS = 52083
VIEW = FS / 2.0
ROW = FS / 4.0
f4 = np.float32


def load_view(folder):
    folder = O.view_folder(folder)
    data = (folder / "raw.bin" if folder.is_dir() else folder).read_bytes()
    frames, seqs, lines, i, n = bytearray(), [], [], 0, len(data)
    while i < n:
        if data[i] == 0xA5:
            if n - i < 12:
                break
            seqs.append(data[i + 2] | (data[i + 3] << 8))
            frames += data[i + 4:i + 12]
            i += 12
            continue
        j = data.find(b"\n", i)
        if j < 0:
            break
        text = data[i:j].decode("ascii", "replace").strip()
        if text:
            lines.append((len(seqs), text))
        i = j + 1
    pcm = np.frombuffer(bytes(frames), dtype="<i2").reshape(-1, 4)
    seqs = np.array(seqs, dtype=np.int64)
    jumps = int(np.sum((np.diff(seqs) & 0xFFFF) != 1))
    sd, meters = [], []
    f0 = None
    for fc, text in lines:
        p = K.parse(text)
        if p is None:
            continue
        if p["tag"] == "SD1" and p.get("known"):
            s_next = (int(seqs[0]) + fc) & 0xFFFF
            d = (s_next - K.seq_of_frame(p["rx"])) & 0xFFFF
            if d > 0x10000 - K.MAP_BACK:
                d -= 0x10000
            p["n"] = fc - d                  # rx 프레임이 든 스트림 샘플
            p["fc"] = fc                     # 그 줄 앞에 받은 프레임 수 (줄이 통로에 끼어든 자리)
            sd.append(p)
            cand = (p["rx"] & ~1) - 2 * p["n"]
            if f0 is None:
                f0 = cand
            elif cand != f0:
                raise ValueError(f"프레임 번호가 어긋난다: {cand} != {f0}")
        elif p["tag"] == "METER":
            raw = p["raw"]
            meters.append(dict(fc=fc, end=int(raw["end"]), n=int(raw["n"]), ref_rms=float(raw["ref_rms"]),
                               error_rms=float(raw["error_rms"]), gate=float(raw["gate_fraction"]),
                               drive=float(raw["drive_fraction"]), peak=int(raw["drive_peak"])))
    return dict(pcm=pcm, seqs=seqs, lines=lines, sd=sd, meters=meters, f0=int(f0), jumps=jumps)


_HALF = None


def _halfband():
    global _HALF
    if _HALF is None:
        # 2배 올림 보간 필터 (52 kHz 기준 차단 13 kHz). 통과 대역(0 ~ 10 kHz)의 오차는 1e-4 아래다.
        _HALF = 2.0 * signal.firwin(511, 0.5, window=("kaiser", 10.0))
    return _HALF


def upsample2(v):
    """절반 속도 v[m] -> 52 kHz 격자의 u[j] (u[2m] ~ v[m])."""
    h = _halfband()
    u = signal.upfirdn(h, np.asarray(v, dtype=np.float64), up=2)
    d = (len(h) - 1) // 2
    return u[d:d + 2 * len(v)]


def rows_from_view(v, f0):
    """v: 절반 속도 채널 (v[m] = (x[f0+2m] + x[f0+2m+1]) >> 1). 돌려주는 것 (k0, obs): obs[i] = 행 k0+i 의 보드 상자 평균
    (x[4k-3] + x[4k-2] + x[4k-1] + x[4k]) / 4 = (y[4k-3] + y[4k-1]) / 2,  y[j] = (x[j] + x[j+1]) / 2 = u[j - f0] (+0.25: >>1 의 내림)."""
    u = upsample2(np.asarray(v, dtype=np.float64) + 0.25)
    k0 = (f0 + 3) // 4 + 1
    k1 = (f0 + len(u) - 1) // 4 - 1
    k = np.arange(k0, k1 + 1)
    a = 4 * k - 3 - f0
    return int(k0), 0.5 * (u[a] + u[a + 2])


def rows_from_native(x):
    """x: 52 kHz 채널 (프레임 0 부터). 돌려주는 것 (k0=0, obs): 행 k 의 상자 [4k-3 .. 4k] (행 0 은 프레임 0 하나)."""
    x = np.asarray(x, dtype=np.int64)
    n = (len(x) - 1) // 4
    return 0, np.r_[float(x[0]), x[1:4 * n + 1].reshape(n, 4).sum(axis=1) / 4.0]


def quantize_rows(obs):
    """보드의 float(rollingSum) / 4: 0.25 단위."""
    return (np.round(np.asarray(obs) * 4.0) / 4.0).astype(np.float32)


@njit(cache=True)
def _band(obs, spill, sos, out):
    s00 = f4(0); s01 = f4(0); s10 = f4(0); s11 = f4(0)
    for k in range(len(obs)):
        x = obs[k] - spill[k]
        y = sos[0, 0] * x + s00
        s00 = sos[0, 1] * x + s01 - sos[0, 3] * y
        s01 = sos[0, 2] * x - sos[0, 4] * y
        x = y
        y = sos[1, 0] * x + s10
        s10 = sos[1, 1] * x + s11 - sos[1, 3] * y
        s11 = sos[1, 2] * x - sos[1, 4] * y
        x = y
        out[k] = x


def band_ring(obs, spill=None):
    """J4Feedback::extract 의 출력 (float32. 고리에는 이 값을 반올림해 넣는다). spill = 탭으로 예측한 스피커 몫 (없으면 0)."""
    _, sos = S.default_taps()
    obs = quantize_rows(obs)
    spill = np.zeros(len(obs), np.float32) if spill is None else np.asarray(spill, np.float32)
    out = np.zeros(len(obs), np.float32)
    _band(obs, spill, sos.astype(np.float32), out)
    return out


def bp(x, lo, hi, fs):
    return signal.sosfiltfilt(signal.butter(4, [lo, hi], btype="band", fs=fs, output="sos"), x)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")
