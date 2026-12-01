"""B 음원 전용 파형 만들기: 여러 번 받은 녹음(takes/B_*.wav)을 서로 맞춰 평균한다
==========================================================================
[왜] 같은 02_urine_B.mp3 를 같은 자리에서 틀면 마이크에 닿는 파형의 큰 부분은 매번 같다 (2026-11-23 녹음 15개:
     조건이 같았던 재생끼리는 상관 0.90~0.95). 그 '매번 같은 부분'을 평균으로 뽑아 두면
       - J4 의 평균 파형으로 재생 위치를 찾고 (기준 파형)
       - 대상 마이크의 평균 파형을 뒤집은 것이 그 자리의 역위상이 된다
     방의 울림까지 들어 있는 파형이라, mp3 에서 짧은 필터로 만드는 것보다 잘 맞는다. 대신 이 배치와 이 음원에만 맞는다.

[하는 일] (1) 재생끼리 맞춘다: J1 + J4 (150~3000 Hz) 의 교차상관으로 지연을 찾고, 구간별 지연으로 재생 속도 차이까지 맞춘다.
     (2) 다른 재생들과 잘 맞지 않는 재생을 뺀다 (J4 150~700 Hz 상관의 중앙값이 --min-corr 아래).
     (3) 남은 재생의 평균을 13 kHz (네 프레임 평균) 로 저장한다: 네 마이크 전부.
     결과: <이름>.npz (template: (4, n) float32, rate, used, lags, ...) 와 <이름>.json (요약).
     demo_scope.py --template <이름>.npz 가 읽는다.

[주의] 평균에 들어간 재생으로 그 파형을 시험하면 실제보다 좋게 나온다. --loo 는 하나씩 빼고 만든 평균으로
     그 재생을 지워 본 값을 낸다 (정직한 값).

실행 (firmware_anc/trial 에서):
    python host/make_b_template.py                       # takes/B_*.wav -> B_template.npz
    python host/make_b_template.py --loo                 # 하나씩 빼고 본 감소 dB 도 같이
    python host/make_b_template.py --glob "takes/B_20261123_19*.wav" --name B_template_1123
"""
import argparse
import glob
import json
from pathlib import Path
import sys

import numpy as np
from scipy import signal
import soundfile as sf

FOLDER = Path(__file__).resolve().parent.parent
DECIM = 4
KEY_BAND = (150.0, 3000.0)        # 맞출 때 쓰는 대역
JUDGE_BAND = (150.0, 700.0)       # 재생을 고를 때 보는 대역 (J4)
FIT_LAGS = np.arange(-64, 65) * 8


def bandpass(x, lo, hi, rate, axis=-1):
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=rate, output="sos")
    return signal.sosfiltfilt(sos, x, axis=axis)


def xcorr_lag(a, b, span):
    """b 를 몇 칸 늦추면 a 와 맞는가 (정수 + 포물선 보간), 그때의 상관."""
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    c = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)
    c = np.concatenate([c[-span:], c[:span + 1]])
    k = int(np.argmax(c))
    frac = 0.0
    if 0 < k < len(c) - 1:
        den = c[k - 1] - 2 * c[k] + c[k + 1]
        if den < 0:
            frac = 0.5 * (c[k - 1] - c[k + 1]) / den
    return k - span + frac, float(c[k] / np.sqrt((a @ a) * (b @ b) + 1e-12))


def load(path):
    x, fs = sf.read(path, dtype="float32", always_2d=True)
    if x.shape[1] != 4:
        raise ValueError(f"{path}: 4채널 녹음이 아닙니다")
    d = x[:len(x) // DECIM * DECIM].reshape(-1, DECIM, 4).mean(axis=1).T * 32768.0     # (채널, 13 kHz 샘플)
    return d, fs


def align(dec, rate, say=print):
    """재생들을 첫 재생의 시간축에 맞춘다. 반환 (맞춘 배열 (재생, 채널, n), 지연, 속도 차이)."""
    count = len(dec)
    n = dec[0].shape[1]
    t = np.arange(n, dtype=float)
    key = [bandpass(d[0] + d[3], *KEY_BAND, rate) for d in dec]
    lag, slope = np.zeros(count), np.zeros(count)
    for k in range(1, count):
        lag[k] = xcorr_lag(key[0], key[k], int(8 * rate))[0]

    def warp(d, l, s):
        src = t - l - s * (t - n / 2)
        return np.stack([np.interp(src, t, d[c], left=0.0, right=0.0) for c in range(4)])

    for _ in range(3):
        keys = np.stack([bandpass(warp(dec[k], lag[k], slope[k])[[0, 3]].sum(axis=0), *KEY_BAND, rate)
                         for k in range(count)])
        for k in range(count):
            tmpl = (keys.sum(axis=0) - keys[k]) / (count - 1)
            cs, ls = [], []
            for part in np.array_split(np.arange(int(4 * rate), n - int(3 * rate)), 6):
                l, r = xcorr_lag(tmpl[part], keys[k][part], 48)
                if r > 0.15:
                    cs.append(part.mean())
                    ls.append(l)
            if len(ls) >= 3:
                fit = np.polyfit(np.array(cs) - n / 2, np.array(ls), 1)
                slope[k] += fit[0]
                lag[k] += fit[1]
    have = []                     # 재생마다: 맞춘 시간축의 그 자리에 실제 녹음이 있는가 (없는 자리는 0 으로 채워져 있다)
    for k in range(count):
        src = t - lag[k] - slope[k] * (t - n / 2)
        have.append((src >= 0.0) & (src <= n - 1.0))
    return np.stack([warp(dec[k], lag[k], slope[k]) for k in range(count)]), lag, slope, np.stack(have)


def covered_mean(aligned, have):
    """그 자리에 녹음이 있는 재생만으로 낸 평균 (재생을 누른 때가 달라 앞뒤가 비는 재생이 평균을 깎지 않게)."""
    count = have.sum(axis=0)
    return aligned.sum(axis=0) / np.maximum(count, 1)[None, :], count


def b_span(aligned, have, rate):
    """맞춘 평균에서 B 가 나는 구간 (샘플 번호).

    2026-11-26: 재생을 누른 때가 2~3초씩 달랐던 녹음에서, 0 으로 채운 자리가 '조용한 바닥'을 0 가까이로 끌어내려
    거의 전체가 B 구간으로 잡혔다 (15초짜리가 20초로). 그래서 재생의 절반 이상에 녹음이 있는 자리만 보고,
    문턱도 바닥의 3배와 B 크기의 3 % 가운데 큰 쪽으로 잡는다.
    """
    mean, count = covered_mean(aligned, have)
    enough = count >= max(2, (have.shape[0] + 1) // 2)
    mean4 = bandpass(mean[3], *KEY_BAND, rate)
    env = np.sqrt(np.clip(signal.sosfiltfilt(signal.butter(2, 2, fs=rate, output="sos"), mean4 ** 2), 1e-9, None))
    level = max(np.percentile(env[enough], 15) * 3, np.percentile(env[enough], 90) * 0.03)
    inside = np.flatnonzero(enough & (env > level))
    return int(inside[0]), int(inside[-1])


def loo_reduction(aligned, used, mic, cutoff, rate, a0, a1):
    """하나씩 빼고 평균한 파형으로 그 재생을 지워 본 감소 dB (앞 2초로 필터를 맞추고 그 뒤에만 적용)."""
    def low(x):
        y = signal.sosfiltfilt(signal.butter(4, cutoff, fs=rate, output="sos"), x)
        return signal.sosfiltfilt(signal.butter(2, 100, btype="highpass", fs=rate, output="sos"), y)

    out = {}
    for k in used:
        others = [g for g in used if g != k]
        tm, mc = low(aligned[others, mic, a0:a1].mean(axis=0)), low(aligned[k, mic, a0:a1])
        idx = np.arange(600, len(mc) - 600)
        a = np.stack([tm[idx + l] for l in FIT_LAGS], axis=1)
        n_fit = int(2.0 * rate)
        at = a[:n_fit] - a[:n_fit].mean(axis=0)
        y = -(mc[idx][:n_fit] - mc[idx][:n_fit].mean())
        r = at.T @ at
        w = np.linalg.solve(r + 0.02 * np.trace(r) / len(FIT_LAGS) * np.eye(len(FIT_LAGS)), at.T @ y)
        m, anti = mc[idx][n_fit + 600:], (a @ w)[n_fit + 600:]
        out[k] = float(10 * np.log10(np.mean(bandpass(m, 150, cutoff, rate) ** 2)
                                     / np.mean(bandpass(m + anti, 150, cutoff, rate) ** 2)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="B 음원 전용 파형 만들기 (여러 번 받은 녹음을 맞춰 평균)")
    ap.add_argument("--glob", default=str(FOLDER / "takes" / "B_*.wav"), help="녹음 파일들")
    ap.add_argument("--name", default="B_template", help="만들 이름 (firmware_anc/trial 아래)")
    ap.add_argument("--min-corr", type=float, default=0.5, help="다른 재생들과의 상관(J4, 중앙값)이 이보다 낮으면 뺀다")
    ap.add_argument("--loo", action="store_true", help="하나씩 빼고 평균한 파형으로 지워 본 감소 dB 를 낸다")
    a = ap.parse_args(argv)
    files = sorted(glob.glob(a.glob))
    if len(files) < 3:
        print("녹음이 세 개 이상 필요합니다.")
        return 1
    loaded = [load(p) for p in files]
    fs = loaded[0][1]
    if any(abs(f - fs) > 1 for _, f in loaded):
        print("녹음의 샘플레이트가 서로 다릅니다.")
        return 1
    rate = fs / DECIM
    n = min(d.shape[1] for d, _ in loaded)
    dec = [d[:, :n] for d, _ in loaded]
    aligned, lag, slope, have = align(dec, rate)
    a0, a1 = b_span(aligned, have, rate)
    judge = bandpass(aligned[:, 3, a0:a1], *JUDGE_BAND, rate)[:, 300:-300]
    corr = np.corrcoef(judge)
    typical = np.array([np.median(np.delete(corr[k], k)) for k in range(len(files))])
    # B 구간의 일부가 녹음 밖으로 나간 재생(늦게 눌러 끝이 잘렸다 등)은 뺀다: 0 으로 채운 자리가 평균을 깎는다
    missing = np.array([float(np.mean(~have[k, a0:a1 + 1])) * (a1 + 1 - a0) / rate for k in range(len(files))])
    whole = missing <= 0.02
    used = [k for k in range(len(files)) if typical[k] >= a.min_corr and whole[k]]
    print(f"녹음 {len(files)}개, B 구간 {(a1 - a0) / rate:.1f}초")
    for k, p in enumerate(files):
        mark = "사용" if k in used else ("제외" if whole[k] else f"제외 (B 구간의 {missing[k]:.2f}초가 녹음 밖이다)")
        print(f"  {k + 1:2d} {Path(p).name}  다른 재생과의 상관 {typical[k]:.2f}  지연 {lag[k] / rate:+.3f}초  {mark}")
    if len(used) < 3:
        print("서로 맞는 재생이 세 개가 안 됩니다. 배치를 고정하고 다시 받으세요.")
        return 1
    pad = int(0.5 * rate)
    lo, hi = max(0, a0 - pad), min(n, a1 + pad)
    template = covered_mean(aligned[used][:, :, lo:hi], have[used][:, lo:hi])[0].astype(np.float32)
    dest = FOLDER / (a.name + ".npz")
    np.savez_compressed(dest, template=template, rate=np.float64(rate), native_fs=np.float64(fs),
                        b_start=np.int64(a0 - lo), b_end=np.int64(a1 - lo),
                        used=np.array([Path(files[k]).name for k in used]),
                        lags_s=(lag / rate).astype(np.float64), slopes=slope.astype(np.float64))
    summary = dict(name=a.name, files=[Path(p).name for p in files], used=[Path(files[k]).name for k in used],
                   typical_corr_j4=[round(float(v), 3) for v in typical], b_seconds=round((a1 - a0) / rate, 2),
                   rate=rate, native_fs=fs, samples=int(template.shape[1]),
                   note="Average of time-aligned takes (13 kHz, 4 mics). Valid only for this layout and this audio file.")
    if a.loo:
        summary["loo_reduction_db"] = {}
        for mic in range(4):
            for cutoff in (350, 500):
                r = loo_reduction(aligned, used, mic, cutoff, rate, a0, a1)
                vals = np.array(list(r.values()))
                summary["loo_reduction_db"][f"J{mic + 1}_below_{cutoff}Hz"] = dict(
                    median=round(float(np.median(vals)), 2), min=round(float(vals.min()), 2),
                    max=round(float(vals.max()), 2))
                print(f"  하나씩 빼고: J{mic + 1} {cutoff} Hz 아래  중앙값 {np.median(vals):4.1f} dB"
                      f"  ({vals.min():.1f} ~ {vals.max():.1f})")
    dest.with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"저장 {dest}  ({template.shape[1] / rate:.1f}초, 재생 {len(used)}개 평균)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
