"""
4채널 마이크 어레이: 음원 위치 추정 + 빔포밍
=============================================
하드웨어(PCM1840 4ch TDM @48kHz + Portenta H7)에 올리기 전에,
4채널 신호를 시뮬레이션해서 알고리즘을 검증한다.

[설계 근거]
1. 근거리장(near-field)이다. 어레이 한 변 ~30cm, 음원 거리 ~10~25cm로
   음원이 어레이보다 가깝거나 비슷하다. 평면파 가정이 성립하지 않으므로
   지연을 |P-mi|/c (구면)로 계산한다. 대신 파면 곡률 덕분에 거리까지 추정된다.

2. 평면 어레이는 위/아래 거울 모호성이 있다. 마이크 4개가 z=0 평면에 있으면
   (x,y,z)와 (x,y,-z)의 TDOA가 완전히 같다. 음원이 림 위에 있음을 알기에
   탐색을 z>0으로 제한해 해결한다.

3. 48kHz에서 처리한다. 샘플당 7.1mm(48k) vs 21.4mm(16k)로 시간 해상도가
   3배 차이난다. 빔포밍 후 16kHz로 내려 분류기에 넣는다.

4. GCC-PHAT을 쓴다. 잔향 환경에서 일반 상호상관보다 강인하다.
   위상만 남기므로 반사음의 진폭 영향을 억제한다.

5. SRP-PHAT(격자 탐색)로 위치를 정한다. 쌍별 TDOA를 따로 풀어 연립하는
   방식보다 잡음/잔향에 강하다.

실행: python array_processing.py            # 자체 검증
"""

import numpy as np

C = 343.0                      # 음속 m/s
FS = 52082                     # 하드웨어 실측 (1kHz 톤 기준, 4채널 3Hz 이내 일치)
ARRAY_SIDE = 0.45              # 정사각 어레이 한 변 (m). 예전 림 배치의 값. 이 파일의 시뮬레이션과 selfcheck 의
                               # 고정 기준이 이 값을 쓴다. 지금 배치(1m 부스 모서리)는 array_config.json 에서 읽는다
                               # (runtime.load_array_config / default_mics)

# SRP-PHAT 탐색 격자 (림 평면 위쪽 반공간으로 제한)
GRID_XY = np.arange(-0.34, 0.341, 0.02)
GRID_Z = np.arange(0.05, 0.401, 0.02)


def mic_positions(side=ARRAY_SIDE):
    """정사각 배치. z=0 평면(림), 중심이 원점."""
    h = side / 2
    return np.array([[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]])


PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


# ------------------------------------------------------------ 시뮬레이션
def simulate_array(src_signal, src_pos, mics, fs=FS, rt60=0.0, drr_db=6.0,
                   snr_db=30.0, seed=0):
    """음원 신호를 4채널 마이크 신호로 변환.
    거리에 따른 지연(분수 샘플)과 감쇠(1/r), 잔향, 마이크 자체잡음을 반영."""
    rng = np.random.default_rng(seed)
    n = len(src_signal)
    out = np.zeros((len(mics), n), dtype=np.float64)

    # 주파수 영역에서 분수 샘플 지연을 정확히 구현
    S = np.fft.rfft(src_signal, n=n)
    freqs = np.fft.rfftfreq(n, d=1 / fs)

    for i, m in enumerate(mics):
        r = float(np.linalg.norm(src_pos - m))
        delay = r / C
        shifted = np.fft.irfft(S * np.exp(-2j * np.pi * freqs * delay), n=n)
        out[i] = shifted / max(r, 0.02)          # 구면 확산 감쇠

        if rt60 > 0:
            # 확산 잔향은 마이크마다 무상관으로 본다 (마이크 간격 > 상관 거리)
            from robustness import make_rir
            from scipy.signal import fftconvolve
            rir = make_rir(rt60, sr=fs, drr_db=drr_db, seed=seed * 10 + i)
            out[i] = fftconvolve(out[i], rir)[:n]

    p = np.sqrt(np.mean(out ** 2)) + 1e-12
    out += rng.standard_normal(out.shape) * p * 10 ** (-snr_db / 20.0)
    return out


# ------------------------------------------------------------ GCC-PHAT
def gcc_phat(a, b, fs=FS, max_shift=None, interp=4, band=None):
    """두 채널의 GCC-PHAT 상관 함수와 지연축을 반환.
    PHAT 가중(크기를 1로 정규화)이 잔향에 대한 강인성을 만든다.

    band=(fmin, fmax) 를 주면 그 대역(Hz) 밖의 빈을 0 으로 만든다. PHAT 은 모든 빈의 크기를
    1 로 맞추므로, 신호가 없는 대역(잡음뿐인 고역, 험이 있는 저역)도 신호 대역과 같은 무게로
    들어온다. 대역을 제한하면 그 빈들이 상관을 흐리지 않는다. None 이면 예전과 완전히 같다."""
    n = 1
    while n < len(a) + len(b):
        n <<= 1
    A = np.fft.rfft(a, n=n)
    B = np.fft.rfft(b, n=n)
    R = A * np.conj(B)
    R /= np.abs(R) + 1e-10                     # PHAT: 위상만 사용
    if band is not None:
        f = np.fft.rfftfreq(n, d=1.0 / fs)
        R[(f < band[0]) | (f > band[1])] = 0.0
    cc = np.fft.irfft(R, n=n * interp)
    if max_shift is None:
        max_shift = n // 2
    ms = int(max_shift * interp)
    cc = np.concatenate([cc[-ms:], cc[:ms + 1]])
    lags = np.arange(-ms, ms + 1) / (fs * interp)
    return cc, lags


def tdoa_pair(a, b, fs=FS, max_delay_s=None, interp=4):
    """쌍의 TDOA(초). 양수면 a가 b보다 늦게 받음."""
    ms = None if max_delay_s is None else int(max_delay_s * fs) + 2
    cc, lags = gcc_phat(a, b, fs, ms, interp)
    return float(lags[int(np.argmax(cc))])


# ------------------------------------------------------------ SRP-PHAT
def srp_phat(sig, mics, fs=FS, interp=4):
    """격자 탐색으로 음원 위치 추정. z>0으로 제한해 거울 모호성 회피."""
    max_d = float(np.max([np.linalg.norm(mics[i] - mics[j])
                          for i, j in PAIRS])) / C
    ms = int(max_d * fs) + 2

    ccs, lag0 = [], None
    for i, j in PAIRS:
        cc, lags = gcc_phat(sig[i], sig[j], fs, ms, interp)
        ccs.append(cc)
        lag0 = lags
    ccs = np.array(ccs)
    step = lag0[1] - lag0[0]
    origin = lag0[0]

    gx, gy, gz = np.meshgrid(GRID_XY, GRID_XY, GRID_Z, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    # 각 격자점에서 기대되는 TDOA를 상관함수에서 조회해 합산
    d = np.linalg.norm(pts[:, None, :] - mics[None, :, :], axis=2) / C
    score = np.zeros(len(pts))
    for k, (i, j) in enumerate(PAIRS):
        idx = np.round((d[:, i] - d[:, j] - origin) / step).astype(int)
        np.clip(idx, 0, ccs.shape[1] - 1, out=idx)
        score += ccs[k][idx]

    return pts[int(np.argmax(score))], score


# ------------------------------------------------------------ 빔포밍
def delay_and_sum(sig, mics, src_pos, fs=FS):
    """추정 위치를 향해 지연-합산. 분수 샘플 지연은 주파수 영역에서 처리.
    각 채널의 거리 감쇠를 보상한 뒤 정렬해서 더한다."""
    n = sig.shape[1]
    freqs = np.fft.rfftfreq(n, d=1 / fs)
    r = np.linalg.norm(src_pos - mics, axis=1)
    r_ref = float(np.mean(r))

    acc = np.zeros(len(freqs), dtype=complex)
    for i in range(len(mics)):
        S = np.fft.rfft(sig[i], n=n)
        # 가까운 마이크일수록 크게 들리므로 거리 보상 후 시간 정렬
        acc += S * np.exp(+2j * np.pi * freqs * (r[i] / C)) * (r[i] / r_ref)
    return np.fft.irfft(acc / len(mics), n=n)


# ------------------------------------------------------------ 자체 검증
def _selftest():
    rng = np.random.default_rng(0)
    mics = mic_positions()
    fs = FS
    dur = 0.5
    t = np.arange(int(fs * dur)) / fs

    # 방귀 유사 신호: 100Hz 변조된 대역잡음
    from scipy.signal import butter, sosfiltfilt
    src = rng.standard_normal(len(t))
    src = sosfiltfilt(butter(4, [150 / (fs / 2), 3000 / (fs / 2)],
                             btype="band", output="sos"), src)
    src *= (1 + 0.9 * np.sin(2 * np.pi * 100 * t)) * np.hanning(len(t)) ** 0.3

    print("=" * 78)
    print(f"어레이: 정사각 한 변 {ARRAY_SIDE*100:.0f}cm, 4채널 @ {fs/1000:.0f}kHz")
    print(f"샘플당 이동거리 {C/fs*1000:.1f}mm   "
          f"최대 TDOA {np.linalg.norm(mics[0]-mics[2])/C*1000:.2f}ms "
          f"({np.linalg.norm(mics[0]-mics[2])/C*fs:.0f}샘플)")
    print("=" * 78)

    print("\n[1] 위치 추정 정확도 (SRP-PHAT, 근거리장 구면 모델)")
    print("-" * 78)
    print(f"  {'실제 위치(cm)':>18s}{'조건':>22s}{'추정(cm)':>20s}{'오차':>9s}")
    truths = [np.array([0.0, 0.0, 0.15]),
              np.array([0.08, -0.05, 0.12]),
              np.array([-0.10, 0.06, 0.20])]
    for sp in truths:
        for label, rt60, snr in [("무잔향 SNR30", 0.0, 30),
                                 ("RT60 0.8s SNR20", 0.8, 20)]:
            sig = simulate_array(src, sp, mics, fs, rt60=rt60,
                                 drr_db=6.0, snr_db=snr, seed=1)
            est, _ = srp_phat(sig, mics, fs)
            err = np.linalg.norm(est - sp) * 100
            print(f"  ({sp[0]*100:5.0f},{sp[1]*100:4.0f},{sp[2]*100:4.0f})"
                  f"{label:>22s}   ({est[0]*100:5.0f},{est[1]*100:4.0f},"
                  f"{est[2]*100:4.0f}){err:8.1f}cm")

    print("\n[2] 빔포밍 이득 (단일 마이크 대비)")
    print("-" * 78)
    print(f"  {'조건':>22s}{'단일 SNR':>12s}{'빔포밍 SNR':>13s}{'이득':>9s}")
    sp = np.array([0.0, 0.0, 0.15])
    for label, rt60, snr in [("무잔향 SNR10", 0.0, 10),
                             ("무잔향 SNR20", 0.0, 20),
                             ("RT60 0.8s SNR20", 0.8, 20)]:
        clean = simulate_array(src, sp, mics, fs, rt60=rt60, drr_db=6.0,
                               snr_db=200, seed=2)
        noisy = simulate_array(src, sp, mics, fs, rt60=rt60, drr_db=6.0,
                               snr_db=snr, seed=2)
        est, _ = srp_phat(noisy, mics, fs)

        def snr_of(x, ref):
            a = float(np.dot(x, ref) / (np.dot(ref, ref) + 1e-20))
            s = a * ref
            return 10 * np.log10((np.sum(s ** 2) + 1e-20) /
                                 (np.sum((x - s) ** 2) + 1e-20))
        s1 = snr_of(noisy[0], clean[0])
        bf = delay_and_sum(noisy, mics, est, fs)
        bfc = delay_and_sum(clean, mics, est, fs)
        s4 = snr_of(bf, bfc)
        print(f"  {label:>22s}{s1:11.1f}dB{s4:12.1f}dB{s4-s1:+8.1f}dB")

    print("\n  이론 상한: 무상관 잡음에 대해 10*log10(4) = +6.0dB")


if __name__ == "__main__":
    _selftest()
