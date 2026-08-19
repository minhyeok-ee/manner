"""
4채널 하드웨어 신호 무결성 / 캘리브레이션 점검 (PC측)
======================================================
PCM1840 4ch TDM -> Portenta H7 로 받은 덤프를 검사한다.
TDOA는 샘플 단위 정합에 의존하므로, 여기서 걸러지지 않은 문제는
이후 모든 측정을 조용히 망가뜨린다.

지원 입력:
  .wav            다채널 WAV
  .raw/.bin       인터리브 원시 이진 (--dtype int16|int32|float32)
  .csv            "RAW,seq,ch1,ch2,ch3,ch4" 형식 (seq로 드롭 직접 검출)

검사 항목:
  info        채널별 기본 통계 / 클리핑 / 채널 중복
  separation  마이크를 하나씩 두드린 녹음에서 TDM 슬롯 순서 확인
  drops       샘플 드롭 (seq 불연속 또는 톤 위상 불연속)
  rate        실제 샘플레이트 (알려진 톤으로 역산)
  calib       채널 간 이득/지연 정합 (등거리 음원 녹음 필요)
  noise       무음 녹음의 잡음 플로어 / 험(hum)

사용:
  python hw_check.py --selftest                     # 도구 자체 검증(먼저 실행 권장)
  python hw_check.py rec.wav --all
  python hw_check.py rec.raw --dtype int32 --channels 4 --fs 48000 --all
  python hw_check.py tone.wav --rate --tone 1000
  python hw_check.py tap.wav --separation
"""

import os
import sys
import argparse
import numpy as np

DEFAULT_FS = 48000
C = 343.0


# ------------------------------------------------------------------ 로더
def load(path, dtype="int32", channels=4, fs=DEFAULT_FS):
    """반환: (data[ch, n] float64 정규화, fs, seq 또는 None)"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav":
        import soundfile as sf
        x, fs = sf.read(path, always_2d=True, dtype="float64")
        return x.T, fs, None
    if ext == ".csv":
        import csv as _csv
        seq, rows = [], []
        with open(path, newline="", encoding="utf-8", errors="ignore") as fh:
            for r in _csv.reader(fh):
                if not r or not r[0].strip().upper().startswith("RAW"):
                    continue
                try:
                    seq.append(int(r[1]))
                    rows.append([float(v) for v in r[2:2 + channels]])
                except (ValueError, IndexError):
                    continue
        d = np.array(rows).T
        d = d / (np.max(np.abs(d)) + 1e-12)
        return d, fs, np.array(seq)
    # 원시 이진
    m = {"int16": np.int16, "int32": np.int32, "float32": np.float32}[dtype]
    raw = np.fromfile(path, dtype=m)
    n = (len(raw) // channels) * channels
    d = raw[:n].reshape(-1, channels).T.astype(np.float64)
    if dtype == "int16":
        d /= 32768.0
    elif dtype == "int32":
        d /= 2147483648.0
    return d, fs, None


# ------------------------------------------------------------------ 검사
def check_info(d, fs):
    print("=" * 72)
    print("[info] 채널별 기본 통계")
    print("=" * 72)
    n = d.shape[1]
    print(f"  채널 {d.shape[0]}개, {n}샘플, {n/fs:.2f}초 @ {fs}Hz")
    print(f"  {'ch':>3s}{'RMS(dBFS)':>12s}{'피크(dBFS)':>12s}{'DC오프셋':>11s}"
          f"{'클리핑':>9s}")
    for i, x in enumerate(d):
        rms = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)
        pk = 20 * np.log10(np.max(np.abs(x)) + 1e-12)
        clip = np.mean(np.abs(x) > 0.999) * 100
        print(f"  {i:>3d}{rms:12.1f}{pk:12.1f}{np.mean(x):11.5f}{clip:8.2f}%")

    # 채널 중복: TDM 설정이 틀리면 같은 슬롯이 복제될 수 있다
    print("\n  채널 중복 검사 (상관계수 1.0에 가까우면 같은 신호):")
    bad = False
    for i in range(len(d)):
        for j in range(i + 1, len(d)):
            a, b = d[i] - d[i].mean(), d[j] - d[j].mean()
            r = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-20))
            flag = ""
            if abs(r) > 0.999:
                flag = "  <== 사실상 동일! TDM 슬롯 설정 확인"
                bad = True
            print(f"    ch{i}-ch{j}  r = {r:+.4f}{flag}")
    print(f"  -> {'실패: 중복 채널 있음' if bad else '통과'}")
    return not bad


def check_separation(d, fs, top_db=20.0):
    """마이크를 1->2->3->4 순서로 하나씩 두드린 녹음에서 슬롯 순서 확인."""
    print("=" * 72)
    print("[separation] TDM 슬롯 순서 (마이크를 하나씩 두드린 녹음 필요)")
    print("=" * 72)
    env = np.abs(d).max(axis=0)
    w = max(1, int(fs * 0.01))
    env = np.convolve(env, np.ones(w) / w, mode="same")
    thr = env.max() * 10 ** (-top_db / 20)
    active = env > thr

    # 연속 구간을 이벤트로 묶기
    edges = np.diff(active.astype(int))
    starts = list(np.where(edges == 1)[0] + 1)
    ends = list(np.where(edges == -1)[0] + 1)
    if active[0]:
        starts = [0] + starts
    if active[-1]:
        ends = ends + [len(active)]
    events = [(s, e) for s, e in zip(starts, ends)
              if (e - s) > fs * 0.01]

    if not events:
        print("  이벤트를 찾지 못했습니다. 두드리는 소리가 충분히 큰지 확인하세요.")
        return False

    print(f"  이벤트 {len(events)}개 검출")
    print(f"  {'#':>3s}{'시각(s)':>10s}{'우세채널':>10s}{'2위와 차이':>12s}   채널별 dB")
    order = []
    for k, (s, e) in enumerate(events):
        seg = d[:, s:e]
        p = 20 * np.log10(np.sqrt(np.mean(seg ** 2, axis=1)) + 1e-12)
        i1 = int(np.argmax(p))
        margin = p[i1] - np.sort(p)[-2]
        order.append(i1)
        bars = "  ".join(f"ch{i}:{v:6.1f}" for i, v in enumerate(p))
        print(f"  {k:>3d}{s/fs:10.2f}{i1:10d}{margin:11.1f}dB   {bars}")

    print(f"\n  검출된 우세채널 순서: {order}")
    if len(set(order)) == d.shape[0] and len(order) == d.shape[0]:
        print(f"  -> 네 채널이 모두 한 번씩 우세. 두드린 순서와 비교하세요.")
        if order == list(range(d.shape[0])):
            print("     (1->2->3->4 순서로 두드렸다면 슬롯 매핑 정상)")
        else:
            print(f"     두드린 순서가 마이크 1,2,3,4였다면 슬롯 매핑이 {order} 로 "
                  f"섞여 있습니다. 펌웨어에서 재정렬 필요.")
        return True
    print("  -> 이벤트 수/채널이 맞지 않습니다. 각 마이크를 또렷하게 한 번씩 두드려 주세요.")
    return False


def check_drops(d, fs, seq=None, tone_hz=None):
    print("=" * 72)
    print("[drops] 샘플 드롭 검사")
    print("=" * 72)
    ok = True
    if seq is not None:
        gaps = np.diff(seq)
        bad = np.where(gaps != 1)[0]
        print(f"  seq 카운터 사용: {len(seq)}개")
        if len(bad) == 0:
            print("  -> 불연속 없음. 통과")
        else:
            ok = False
            print(f"  -> 불연속 {len(bad)}회 발견 (예시 5개):")
            for i in bad[:5]:
                print(f"       seq {seq[i]} -> {seq[i+1]}  ({gaps[i]-1}샘플 손실)")
        return ok

    if tone_hz:
        # 순음 녹음이면 위상 연속성이 드롭에 매우 민감하다
        print(f"  seq 없음 -> {tone_hz}Hz 톤의 위상 연속성으로 검사")
        for i, x in enumerate(d):
            a = np.fft.rfft(x * np.hanning(len(x)))
            k = int(np.argmax(np.abs(a)))
            n = np.arange(len(x))
            ref = np.exp(-2j * np.pi * k * n / len(x))
            ph = np.unwrap(np.angle(x * ref + 1e-20))
            jumps = np.abs(np.diff(ph))
            med = np.median(jumps)
            spikes = int(np.sum(jumps > med + 6 * (np.std(jumps) + 1e-12)))
            print(f"    ch{i}: 위상 급변 {spikes}회")
            if spikes > 5:
                ok = False
        print(f"  -> {'통과' if ok else '의심: 드롭 가능성'}")
        return ok

    print("  seq 카운터도 톤도 없어 직접 검사 불가.")
    print("  권장: 펌웨어에 시퀀스 카운터를 넣거나 순음을 녹음해 재검사.")
    return None


def check_rate(d, fs, tone_hz):
    """알려진 톤으로 실제 샘플레이트를 역산.
    긴 녹음일수록 정밀하다. 0.02% 오차도 긴 창에서 위상을 어긋나게 한다."""
    print("=" * 72)
    print(f"[rate] 실제 샘플레이트 측정 (기준 톤 {tone_hz}Hz)")
    print("=" * 72)
    ests = []
    for i, x in enumerate(d):
        n = len(x)
        X = np.abs(np.fft.rfft(x * np.hanning(n)))
        freqs = np.fft.rfftfreq(n, 1 / fs)

        # 기준 톤이 실제로 녹음돼 있어야 의미가 있다.
        # 공칭 fs 가 틀렸을 수 있으므로 넓게(±40%) 탐색하되,
        # 그 안에서 '충분히 두드러진' 피크가 없으면 측정을 거부한다.
        band = (freqs > tone_hz * 0.6) & (freqs < tone_hz * 1.4)
        if not band.any():
            print(f"    ch{i}: 탐색 대역이 비어 있음 — 건너뜀")
            continue
        kb = int(np.argmax(X[band]))
        k = int(np.where(band)[0][kb])
        # 돌출도는 '탐색 대역 내부' 중앙값 대비로 잰다.
        # 전체 스펙트럼 중앙값과 비교하면, 저주파가 큰 잡음에서 아무 피크나
        # 통과해 버린다 (실제로 그렇게 잘못 통과시킨 적이 있다).
        prom = 20 * np.log10((X[k] + 1e-20) / (np.median(X[band]) + 1e-20))
        if prom < 25.0:
            print(f"    ch{i}: 대역 내 피크 돌출도 {prom:.1f}dB — 톤 없음으로 판단")
            continue

        # 포물선 보간으로 부분빈 해상도 확보
        a, b, c = X[k - 1], X[k], X[k + 1]
        delta = 0.5 * (a - c) / (a - 2 * b + c + 1e-20)
        f_obs = (k + delta) * fs / n
        fs_true = fs * tone_hz / f_obs
        ests.append(fs_true)
        print(f"    ch{i}: 관측 {f_obs:10.4f}Hz (돌출 {prom:5.1f}dB) -> "
              f"실제 fs {fs_true:11.2f}Hz ({(fs_true/fs-1)*1e6:+.0f} ppm)")

    if not ests:
        print()
        print("  측정 불가: 어느 채널에서도 기준 톤을 찾지 못했습니다.")
        print(f"  {tone_hz:.0f}Hz 톤을 마이크 근처에서 충분히 크게 재생하며")
        print("  녹음했는지 확인하세요. 먼저 --info 로 채널이 살아있는지 보십시오.")
        return None
    m = float(np.mean(ests))
    print(f"\n  평균 실제 fs = {m:.2f}Hz  (공칭 {fs})  오차 {(m/fs-1)*1e6:+.0f} ppm")
    if abs(m / fs - 1) > 5e-4:
        print("  -> 0.05% 초과. TDOA/빔포밍에 영향. 펌웨어 클럭 설정 확인 권장.")
    else:
        print("  -> 통과 (0.05% 이내)")
    return m


def _gcc_phat_delay(a, b, fs, interp=8, max_lag=None):
    n = 1
    while n < len(a) + len(b):
        n <<= 1
    A, B = np.fft.rfft(a, n), np.fft.rfft(b, n)
    R = A * np.conj(B)
    R /= np.abs(R) + 1e-12
    cc = np.fft.irfft(R, n * interp)
    ms = int((max_lag or n // 2) * interp)
    cc = np.concatenate([cc[-ms:], cc[:ms + 1]])
    lags = np.arange(-ms, ms + 1) / (fs * interp)
    return float(lags[int(np.argmax(cc))])


def check_calib(d, fs):
    """등거리 음원 녹음에서 채널 간 이득/지연 정합 확인."""
    print("=" * 72)
    print("[calib] 채널 간 이득/지연 정합 (등거리 음원 녹음 필요)")
    print("=" * 72)
    rms = np.sqrt(np.mean(d ** 2, axis=1))
    db = 20 * np.log10(rms + 1e-12)
    ref = db.mean()
    print("  이득 (평균 대비):")
    gain_ok = True
    for i, v in enumerate(db):
        dev = v - ref
        if abs(dev) > 1.5:
            gain_ok = False
        print(f"    ch{i}: {dev:+6.2f} dB   보정계수 {10**(-dev/20):.4f}"
              f"{'   <== 편차 큼' if abs(dev) > 1.5 else ''}")

    print("\n  지연 (ch0 기준, 등거리라면 0에 가까워야 함):")
    max_lag = int(fs * 0.003)
    delay_ok = True
    for i in range(1, d.shape[0]):
        t = _gcc_phat_delay(d[i], d[0], fs, max_lag=max_lag)
        smp = t * fs
        if abs(smp) > 2.0:
            delay_ok = False
        print(f"    ch{i}-ch0: {t*1e6:+8.1f} us  ({smp:+6.2f} 샘플, "
              f"{t*C*1000:+7.1f} mm 상당)"
              f"{'   <== 고정 지연 의심' if abs(smp) > 2 else ''}")

    print(f"\n  -> 이득 {'통과' if gain_ok else '보정 필요'}, "
          f"지연 {'통과' if delay_ok else '보정 필요'}")
    print("  주의: 음원이 정확히 등거리가 아니면 지연이 0이 아닌 게 정상입니다.")
    return gain_ok and delay_ok


def check_noise(d, fs):
    print("=" * 72)
    print("[noise] 잡음 플로어 / 험 (무음 녹음 필요)")
    print("=" * 72)
    # 분류기 동작 대역. 이 안의 잡음만이 실제로 성능에 영향을 준다.
    WORK_LO, WORK_HI = 150.0, 3000.0
    HARMONICS = [50, 60, 100, 120, 180, 240, 300, 360]

    for i, x in enumerate(d):
        n = len(x)
        rms = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)
        X = np.abs(np.fft.rfft(x * np.hanning(n)))
        f = np.fft.rfftfreq(n, 1 / fs)

        def band(lo, hi):
            m = (f >= lo) & (f < hi)
            return (20 * np.log10(np.sqrt(np.mean(X[m] ** 2)) + 1e-12)
                    if m.any() else -999.0)

        base = band(500, 2000)
        # 대역 제한 잡음: 험을 제외한 '실효' 바닥
        m = (f >= WORK_LO) & (f < WORK_HI)
        work = 20 * np.log10(np.sqrt(np.mean(
            (np.abs(np.fft.irfft(np.where(m, np.fft.rfft(x), 0), n)) ** 2)) ) + 1e-12)

        print(f"  ch{i}: 전체 RMS {rms:7.1f} dBFS   "
              f"{WORK_LO:.0f}-{WORK_HI:.0f}Hz 대역 {work:7.1f} dBFS")
        parts = []
        for h in HARMONICS:
            v = band(h - 1.5, h + 1.5) - base
            mark = "!" if (v > 10 and h >= WORK_LO) else " "
            parts.append(f"{h:3d}Hz {v:+5.1f}{mark}")
        print("        배음(기저대비): " + "  ".join(parts[:4]))
        print("                        " + "  ".join(parts[4:]))

    print()
    print(f"  '!' 표시는 분류기 동작 대역({WORK_LO:.0f}Hz 이상) 안에 있는 험입니다.")
    print("  이것만이 실제로 문제가 됩니다. 그 아래 배음은 전처리에서 잘려 나갑니다.")
    print("  대책: 공통 접지 정리, 배터리 전원 시험, 마이크 배선 차폐/단축.")


# ------------------------------------------------------------------ 자체검증
def _selftest():
    """일부러 결함을 넣은 합성 데이터로 도구가 실제로 잡아내는지 확인."""
    fs = DEFAULT_FS
    rng = np.random.default_rng(0)
    print("#" * 72)
    print("# 자체 검증: 합성 결함을 도구가 탐지하는지 확인")
    print("#" * 72)

    # (1) 두드림 테스트: 채널 순서를 일부러 0,1,2,3 -> 0,2,1,3 으로 섞음
    n = int(fs * 4)
    tap = np.zeros((4, n))
    slot_map = [0, 2, 1, 3]           # 마이크 i -> TDM 슬롯 slot_map[i]
    for mic in range(4):
        s = int(fs * (0.5 + mic * 0.8))
        L = int(fs * 0.05)
        burst = rng.standard_normal(L) * np.exp(-np.linspace(0, 6, L))
        for ch in range(4):
            lvl = 1.0 if ch == slot_map[mic] else 0.03
            tap[ch, s:s + L] += burst * lvl
    tap += rng.standard_normal(tap.shape) * 1e-4
    print("\n>>> 기대: 우세채널 순서가 [0, 2, 1, 3] 로 나와야 함")
    check_separation(tap, fs)

    # (2) 이득/지연 결함: ch1 +3dB, ch2를 5샘플 지연
    t = np.arange(int(fs * 2)) / fs
    src = rng.standard_normal(len(t))
    cal = np.stack([src, src * 10 ** (3 / 20), np.roll(src, 5), src])
    cal += rng.standard_normal(cal.shape) * 1e-4
    print("\n>>> 기대: ch1 이득 약 +3dB, ch2 지연 약 +5샘플")
    check_calib(cal, fs)

    # (3) 샘플레이트 오차: 실제로는 48010Hz인데 48000으로 알고 있는 경우
    f0 = 1000.0
    real_fs = 48010.0
    tone = np.sin(2 * np.pi * f0 * np.arange(int(real_fs * 5)) / real_fs)
    print("\n>>> 기대: 실제 fs가 48010Hz 부근으로 추정되어야 함")
    check_rate(np.stack([tone] * 4), fs, f0)

    # (4) 채널 중복
    dup = np.stack([src, src, rng.standard_normal(len(src)),
                    rng.standard_normal(len(src))])
    print("\n>>> 기대: ch0-ch1 이 '사실상 동일'로 표시되어야 함")
    check_info(dup, fs)

    print("\n" + "#" * 72)
    print("# 위 4개가 모두 기대대로 나왔다면 도구를 신뢰할 수 있습니다.")
    print("#" * 72)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--dtype", default="int32",
                    choices=["int16", "int32", "float32"])
    ap.add_argument("--channels", type=int, default=4)
    ap.add_argument("--fs", type=int, default=DEFAULT_FS)
    ap.add_argument("--tone", type=float, default=None, help="기준 톤 주파수(Hz)")
    for f in ("all", "info", "separation", "drops", "rate", "calib", "noise",
              "selftest"):
        ap.add_argument(f"--{f}", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        _selftest()
        return
    if not a.file:
        ap.print_help()
        return

    d, fs, seq = load(a.file, a.dtype, a.channels, a.fs)
    print(f"파일: {a.file}   채널 {d.shape[0]}   {d.shape[1]}샘플   fs={fs}\n")

    if a.all or a.info:
        check_info(d, fs); print()
    if a.all or a.separation:
        check_separation(d, fs); print()
    if a.all or a.drops:
        check_drops(d, fs, seq, a.tone); print()
    if (a.all or a.rate) and a.tone:
        check_rate(d, fs, a.tone); print()
    elif a.rate:
        print("--rate 에는 --tone 이 필요합니다 (예: --tone 1000)\n")
    if a.all or a.calib:
        check_calib(d, fs); print()
    if a.all or a.noise:
        check_noise(d, fs); print()


if __name__ == "__main__":
    main()
