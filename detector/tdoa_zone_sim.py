"""
TDOA '타겟 존' 이 변기 밖 소리(세면대/샤워)를 걸러 주는지 시뮬레이션
====================================================================
질문: 림 어레이의 TDOA 위치추정이 ±10cm 존 안만 보므로, 세면대 양치·수돗물 소리는
      저절로 걸러지는가?

방법:
  - 욕실을 직육면체로 놓고 이미지 소스법(ISM)으로 4채널 임펄스 응답을 만든다.
    벽 반사가 마이크 사이에 '일관되게' 들어오므로 array_processing.simulate_array 의
    무상관 잔향보다 TDOA 에 불리한(더 현실적인) 조건이다.
  - 방 크기 / 변기 위치 / 음원 위치를 무작위로 바꿔 여러 욕실을 돌린다.
    (한 배치만 쓰면 음원과 어레이가 우연히 대칭일 때 벽 반사가 겹쳐 엉뚱한 결과가 나온다.)
  - 위치추정은 runtime.zone_metrics 가 한다 (제품 존 게이트가 쓰는 바로 그 함수).
    firmware/lib/tdoa/tdoa.c 와 같은 방식: 2048 샘플 창, 200~8000Hz PHAT, ±10cm 0.5cm 격자, z=0 평면 가정.
    (2026-10-02 판까지는 이 파일에 계산이 따로 있었다. 그 판의 사본이 selfcheck.py (f2) 에 고정돼 있고,
    zone_metrics 가 그것과 같은 값을 내는지 거기서 확인한다.)
  - 음원 위치마다 세 가지 판정 기준의 통과율을 본다.
      A 위치  : 추정 위치 (x,y) 가 반경 7.5cm 안
      B 피크  : 정규화 존 피크(존 안 SRP 피크 / 이론 최댓값 1.799) >= 임계값. 펌웨어의 power 와 같은 양
      C ratio : 존 안 SRP 피크 / (쌍 6개 각각의 '모든 지연 중 최대 상관'의 합) >= 임계값
    B, C 의 임계값은 기준 잔향(--beta, 기본 0.85 0.95)의 변기 안 창을 모두 합친 5% 분위수로 한 번만 정한다.
  - --dry    : 벽 반사계수를 0(무반향)까지 낮춘 방을 더 돌린다. 임계값은 기준 잔향에서 정한 값 그대로 둔다.
  - --masker : 변기 뒤 스피커에서 마스킹 음(masking.Masker)을 같이 낸다.

결론 (욕실 12개, seed 7. A 와 B 는 2026-10-02, C 와 잔향 / 마스킹은 2026-10-06 측정.
      통과율은 39ms 창 단위이고, 임계값은 B 0.185 (정규화 전 0.332) / C 0.865):
  A. 추정 위치 (x,y) 만 보면 걸러지지 않는다. 격자 안에서만 최댓값을 찾으므로 밖에서 온
     소리도 항상 존 안의 어느 점으로 나온다 (세면대 24~48%, 샤워 60% 이상이 반경 7.5cm 안).
  B. SRP 피크 세기(펌웨어의 power)는 욕실 잔향에서는 갈린다. 변기 안 0.46~0.86, 세면대/샤워 0.13~0.21
     (이론 최댓값 1.799 로 나눈 정규화 값으로는 0.26~0.48 과 0.07~0.12).
     임계값 하나로 변기 안 90~100%, 세면대/샤워 0~2% 통과.
  C. ratio 도 같은 욕실에서 B 만큼 갈린다. 변기 안 0.95~0.97, 세면대/샤워 0.47~0.66.
     임계값 하나로 변기 안 90~100%, 세면대/샤워 0~3% 통과. 1초 단위로는 변기 안 99~100%, 세면대/샤워 0%.
     욕실 잔향만 놓고 보면 B 보다 낫지 않다 (녹음 하나씩 볼 때 가장 나쁜 샤워가 17%, B 는 10%).
  잔향 의존 (--dry, 임계값은 위 값 그대로): 방이 건조해지면 B 는 무너지고 C 는 버틴다.
     반사가 적으면 밖에서 온 소리도 네 마이크에 일관되게 들어와서 존 피크가 같이 올라가기 때문이다.
         벽 반사계수            0      0.5     0.7     0.85    0.95
         RT60 (어림)            0     0.04s   0.08s   0.17s   0.53s
         세면대/샤워 통과 B    78%     63%     21%      1%      0%
         세면대/샤워 통과 C     0%      0%      3%      2%      0%
         변기 안 통과 B, C    100%    100%    100%    100%     90%
     변기 안 창의 5% 분위수(그 방에서 정했다면 나왔을 임계값)는 피크가 0.165~0.929 로 5.6배,
     ratio 가 0.830~0.957 로 1.15배 움직인다. 방마다 임계값을 다시 잡지 않으려면 ratio 를 써야 한다
     (제품 존 게이트 product_gate.json 의 zone.ratio_thr 가 ratio 인 이유. 그 값 0.87 로 판정해도
     욕실 잔향에서 변기 안 89~100%, 세면대/샤워 0~3%).
     C 도 완전하지는 않다. 반사계수 0.7 인 방의 샤워 녹음 하나는 창의 64% 가 통과했다 (샤워 전체로는 7%).
  마스킹 음 (--masker, 스피커는 변기 뒤 가운데 (0, -0.32, 0.25)m. 잔향 약함 / 강함 순):
     마스킹 음만 날 때  B 100% / 93% 통과. 스피커가 어레이에 가깝고 좌우 한가운데라 존 피크가
                        임계값을 넘는다 (정규화 0.27 / 0.22). C 는 1% / 25% (1초 단위 0% / 7%).
     소변 + 마스킹 음   같은 크기(0dB)면 C 56% / 25%, +6dB 면 15% / 15% 로 떨어진다.
                        B 는 92% / 32%, 79% / 25% 인데 마스킹 음만으로도 통과하므로 변기 안을 가려낸 것이 아니다.
     => 마스킹 음이 나오는 동안에는 존 판정을 쓸 수 없다. 존 게이트는 세션을 여는 데만 쓴다
        (runtime.ProductGate 가 그렇게 한다). 세션이 끝나고 마스킹 음이 사그라드는 몇 초 동안에도
        판정이 흐려질 텐데, 그 구간은 따로 재지 않았다.
     참고(욕실 3개만): 스피커를 옆으로 30cm 옮기면 (--masker-pos 0.30 -0.32 0.25) 마스킹 음만으로는
        B, C 모두 0% 통과였다.
  사각지대: 변기 바로 위(앉은 사람의 입)는 TDOA 가 전부 0 근처라 변기 안과 구분되지 않는다
     (C 통과 74% / 19%, 건조한 방에서는 100%). 건조한 방에서는 변기 앞에 선 사람의 입도 33~34% 통과한다.
  변기 안 음원의 범위 (--bowl-r, 2026-10-06. 임계값은 위 값 그대로, 욕실 12개, 잔향 약함 / 강함 순):
     위 결과의 '변기 안' 음원은 어레이 중심에서 반경 6cm 안, 깊이 8~20cm 에만 놓았다. 실제 그릇은 그보다 넓다.
         음원 반경          6cm 까지      10cm 까지     13cm 까지
         C 통과 (창 단위)  100% / 90%    99% / 85%     74% / 61%
         C 통과 (1초 단위) 100% / 99%   100% / 95%     75% / 73%
         B 통과 (창 단위)  100% / 90%   100% / 82%     97% / 68%
     존 격자가 ±10cm(runtime.ZONE_HALF)라서 그 밖의 그릇 안 소리는 격자 안의 어느 점에도 맞지 않는다.
     존 게이트를 켜려면 격자를 그릇 크기에 맞춰 넓히고 임계값을 다시 정해야 한다 (넓히면 밖의 소리도 더 통과한다).
  한계: 변기 그릇 반사, 앉은 사람 몸, 마이크 편차가 빠진 시뮬레이션이다. 음원은 종류마다 녹음 하나(5초)뿐이다.
        임계값(5% 분위수)은 뽑힌 방에 따라 움직인다 (ratio: 욕실 3개 0.852, 12개 0.865).
        임계값은 실제 림 녹음으로 다시 정해야 한다.

음원 목록: data/urine_sources/tdoa_sim_sources.csv (kind,file,t0)
  kind = 소변 / 양치 / 수돗물 / 샤워,  file = data/raw/not_fart 안의 파일명,  t0 = 시작(초)
  (녹음 파일명은 저장소에 올리지 않으려고 코드에서 뺐다.)

실행 (detector 폴더에서):
    python tdoa_zone_sim.py                  # 욕실 12개, 1~2분
    python tdoa_zone_sim.py --rooms 3        # 빠른 확인
    python tdoa_zone_sim.py --beta 0.6 0.9   # 벽 반사계수를 직접 준다 (임계값도 이 조건에서 정한다)
    python tdoa_zone_sim.py --dry --rooms 3  # 건조한 방 스윕 (0.0 0.5 0.7 + 기준 잔향)
    python tdoa_zone_sim.py --masker --rooms 3                 # 마스킹 스피커 (--masker-pos X Y Z 로 위치 변경)
    python tdoa_zone_sim.py --dry --rooms 3 --thr 0.185 0.865  # 임계값을 직접 준다 (정규화 피크, ratio)
    python tdoa_zone_sim.py --bowl-r 0.13 --thr 0.185 0.865    # 변기 안 음원을 반경 13cm 까지 놓는다 (기본 6cm)

난수: 방/음원 배치와 기준 잔향의 잡음은 --seed 하나에서 나오고, --dry 와 --masker 로 더해지는 조건은
      각각 다른 난수열을 쓴다. 그래서 무엇을 붙여도 방과 기준 잔향의 창별 결과는 기본 실행과 같고,
      --dry 로 더한 조건과 --masker 로 더한 조건도 서로 영향을 주지 않는다.
"""
import os
import csv
import argparse
import unicodedata
from fractions import Fraction

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

import paths
import masking
import runtime as R
from array_processing import C     # 음속. 방 모델과 runtime.zone_metrics 가 같은 값을 써야 한다

FS = 52082                     # array_config.json 의 실측 샘플레이트
H = 0.225                      # 45cm 정사각 어레이의 반변. 이 시뮬레이션은 예전 림 배치(욕실, 변기 림) 그대로다.
                               # 2026-11-13 부터의 배치(1m 부스 모서리)는 다루지 않는다: 그쪽은 실제 녹음을 array_check.py 로 본다
MICS = np.array([[-H, -H, 0], [H, -H, 0], [H, H, 0], [-H, H, 0]], float)
TMAX = 0.35                    # 임펄스 응답 길이(초)
DUR = 5.0                      # 음원 길이(초)
ROI_R = 0.075                  # tdoa_live.py 의 15cm 관심원
BOWL_R = 0.06                  # '변기 안' 음원을 놓는 반경 (어레이 중심에서, m). --bowl-r 로 바꾼다
SRC_LIST = os.path.join(paths.DATA, "urine_sources", "tdoa_sim_sources.csv")
BOWL = "변기 안(소변)"
CATS = [BOWL, "세면대 양치", "세면대 수돗물", "샤워",
        "앉은 사람 입(바로 위)", "변기 앞에 선 사람 입"]
OUTSIDE = ["세면대 양치", "세면대 수돗물", "샤워"]

DEFAULT_BETAS = (0.85, 0.95)   # 기준 잔향 (벽 반사계수). 임계값을 정하는 조건
DRY_EXTRA = (0.0, 0.5, 0.7)    # --dry 가 더하는 건조한 방
BETA_NAME = {0.0: "무반향", 0.85: "잔향 약함", 0.95: "잔향 강함(타일)"}

# 마스킹 스피커: 변기 뒤(물탱크 위쯤). 이 파일의 좌표는 뒷벽이 y<0 쪽이라 '뒤'는 y 가 음수다
# (변기 앞에 선 사람은 y = +0.35~0.60). 뒤쪽 마이크 두 개에서 약 35cm, 앞쪽 두 개에서 약 64cm, 뒷벽에서 8~18cm.
MASK_POS = np.array([0.0, -0.32, 0.25])
MASK_DB = (0.0, 6.0)           # 어레이에 닿는 소변 소리 대비 마스킹 음 레벨 (dB)
MASK_SR = 48000                # 마스킹 음을 만드는 샘플레이트 (재생 장치)
MIX_CATS = ["소변 + 마스킹 0dB", "소변 + 마스킹 +6dB"]
MASK_ONLY = "마스킹 음만"
HIGH_IS_GOOD = {BOWL, *MIX_CATS}   # 통과율이 높아야 좋은 행 ('최악' = 최소). 나머지는 낮아야 좋다

# analyse() 가 돌려주는 열
K_RAW, K_RAD, K_PEAK, K_RATIO, K_T = range(5)


def band_drr(rir, direct):
    """분석 대역(runtime.ZONE_BAND, 200~8000Hz) 안의 직접음 대 반사음 에너지 비 (dB, 4채널 합).
    대역을 자르지 않고 RIR 전체 에너지로 재면 두 가지로 틀린다: 이미지 소스의 진폭이 전부 양수라
    늦은 반사가 200Hz 아래에 쌓여 잔향이 크게 잡히고(beta 0.95 에서 6~7dB), 반사가 약한 방에서는
    선형 보간으로 줄어든 직접음 에너지 때문에 잔향이 0 이하로 나온다."""
    f = np.fft.rfftfreq(rir.shape[1], 1.0 / FS)
    band = (f >= R.ZONE_BAND[0]) & (f <= R.ZONE_BAND[1])
    D = np.fft.rfft(direct, axis=1)[:, band]
    A = np.fft.rfft(rir, axis=1)[:, band]
    e_dir = float(np.sum(np.abs(D) ** 2))
    e_rev = float(np.sum(np.abs(A - D) ** 2))
    return 10 * np.log10(e_dir / max(e_rev, 1e-12 * e_dir))


def ism_rir(s, origin, room, beta):
    """직육면체 방 이미지 소스법. s, origin 은 방 좌표. 반환 (4채널 RIR, 분석 대역 DRR dB)."""
    rmax = C * TMAX
    axes = []
    for d in range(3):
        L = room[d]
        m = np.arange(-int(rmax / (2 * L)) - 1, int(rmax / (2 * L)) + 2)
        pos = np.concatenate([s[d] + 2 * m * L, -s[d] + 2 * m * L])
        nref = np.concatenate([2 * np.abs(m), np.abs(2 * m - 1)])
        axes.append((pos, nref))
    px, py, pz = np.meshgrid(axes[0][0], axes[1][0], axes[2][0], indexing="ij")
    nr = (axes[0][1][:, None, None] + axes[1][1][None, :, None]
          + axes[2][1][None, None, :]).ravel()
    img = np.stack([px.ravel(), py.ravel(), pz.ravel()], 1)
    n = int(TMAX * FS) + 2
    out = np.zeros((4, n))
    direct = np.zeros((4, n))                      # 직접음만 (DRR 계산용)
    for i, mic in enumerate(MICS + origin):
        r = np.linalg.norm(img - mic, axis=1)
        keep = r < rmax
        rr, amp = r[keep], (beta ** nr[keep]) / np.maximum(r[keep], 0.02)
        t = rr / C * FS
        i0 = np.floor(t).astype(int)
        fr = t - i0
        np.add.at(out[i], i0, amp * (1 - fr))
        np.add.at(out[i], i0 + 1, amp * fr)
        r0 = float(np.linalg.norm(s - mic))
        t0 = r0 / C * FS
        j, a0 = int(np.floor(t0)), 1.0 / max(r0, 0.02)
        direct[i, j] += a0 * (1 - (t0 - j))
        direct[i, j + 1] += a0 * (t0 - j)
    return out, band_drr(out, direct)


def rt60_eyring(room, beta):
    """Eyring 식으로 어림한 잔향시간(초). 여섯 면의 흡음률이 모두 1 - beta^2 라고 본다."""
    if beta <= 0:
        return 0.0
    v = float(np.prod(room))
    s = 2.0 * float(room[0] * room[1] + room[1] * room[2] + room[0] * room[2])
    return 0.161 * v / (-s * np.log(beta ** 2))


def analyse(sig):
    """sig (4, n) -> 창별 [존 피크(정규화 전 = 펌웨어 power), 추정 위치의 반경(m),
    정규화 존 피크, ratio, 창 가운데 시각(초)]. 계산은 runtime.zone_metrics 가 한다."""
    m = R.zone_metrics(sig, FS, MICS)
    return np.column_stack([m["peak"], np.hypot(m["est_xy"][:, 0], m["est_xy"][:, 1]),
                            m["norm_peak"], m["ratio"], m["frame_t"]])


def per_second(ok, t, min_frac):
    """창별 통과 여부 -> 1초 구간별 통과 여부. 제품 존 게이트(runtime.DecisionEngine)의 규칙:
    그 1초 안에서 분석된 창 가운데 min_frac 이상이 통과하면 그 1초는 통과.
    (제품은 1초 창마다 따로 분석하므로 '조용해서 빼는 창'의 기준이 그 1초의 최댓값이다. 여기는
    5초 전체의 최댓값이라 조용한 구간이 있는 음원에서는 조금 다를 수 있다.)"""
    sec = np.floor(t).astype(int)
    return np.array([ok[sec == s].mean() >= min_frac for s in np.unique(sec)])


def load_sources():
    if not os.path.exists(SRC_LIST):
        raise SystemExit(f"음원 목록이 없습니다: {SRC_LIST}\n"
                         "  kind,file,t0 형식으로 소변/양치/수돗물/샤워 한 줄씩 적어 주세요.")
    src = {}
    with open(SRC_LIST, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            p = os.path.join(paths.RAW_NEG, r["file"])
            info = sf.info(p)
            t0 = float(r["t0"])
            y, sr = sf.read(p, start=int(t0 * info.samplerate),
                            stop=int((t0 + DUR) * info.samplerate), always_2d=True)
            fr = Fraction(FS, sr).limit_denominator(1000)
            y = resample_poly(y.mean(axis=1), fr.numerator, fr.denominator)
            src[r["kind"]] = y / (np.max(np.abs(y)) + 1e-9)
    missing = {"소변", "양치", "수돗물", "샤워"} - set(src)
    if missing:
        raise SystemExit(f"음원 목록에 빠진 종류: {sorted(missing)}")
    return src


def masker_source(n, seed):
    """masking.Masker 가 내는 마스킹 음 n 샘플. 재생 장치처럼 48kHz 로 만들어 FS 로 리샘플한다 (피크 1)."""
    mk = masking.Masker(MASK_SR)
    mk.rng = np.random.default_rng([seed, 2])      # 실행할 때마다 같은 소리가 나오게
    mk.scale = 1.0                                 # 크기는 뒤에서 소변 레벨에 맞추므로 여기서는 고정
    fr = Fraction(FS, MASK_SR).limit_denominator(1000)
    need = int(np.ceil(n * fr.denominator / fr.numerator)) + MASK_SR
    y = np.concatenate([mk.block(masking.BLOCK) for _ in range(need // masking.BLOCK + 1)])
    y = y[MASK_SR:].astype(float)                  # 첫 1초는 필터가 자리 잡는 구간이라 버린다
    y = resample_poly(y, fr.numerator, fr.denominator)[:n]
    if len(y) != n:
        raise RuntimeError(f"마스킹 음 길이 {len(y)} != {n}")
    return y / (np.max(np.abs(y)) + 1e-9)


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


# ---------------------------------------------------------------- 시뮬레이션
def simulate(src, rooms, seed, ref_betas, extra_betas=(), mask_pos=None, bowl_r=BOWL_R):
    """무작위 욕실을 돌려 {beta: {음원 위치: [녹음별 analyse 결과]}} 를 만든다.
    mask_pos 를 주면 그 자리(어레이 중심 기준 m)의 마스킹 스피커 조건을 더한다 (src["마스킹"] 필요).
    bowl_r: 변기 안 음원을 놓는 최대 반경. 난수를 뽑는 횟수는 그대로라서 값을 바꿔도 방과 다른 음원의 배치는 같다.
    반환 (store, drrs, rt60): drrs 는 같은 구조의 DRR(dB) 목록, rt60 은 {beta: [방별 어림 잔향시간]}."""
    with_masker = mask_pos is not None
    if with_masker:
        mask_pos = np.asarray(mask_pos, dtype=float)
    rng = np.random.default_rng(seed)              # 방/음원 배치 + 기준 잔향의 잡음 (기본 실행과 같은 순서)
    rng_dry = np.random.default_rng([seed, 1])     # 기준 잔향이 아닌 조건(--dry)의 잡음
    rng_mask = np.random.default_rng([seed, 3])    # 마스킹 조건의 잡음
    u = lambda lo, hi: float(rng.uniform(lo, hi))

    def polar(rmin, rmax):
        r, th = u(rmin, rmax), u(0, 2 * np.pi)
        return np.array([r * np.cos(th), r * np.sin(th)])

    def inside(p, room, margin=0.08):
        return bool(np.all(p > margin) and np.all(p < room - margin))

    def place(room, origin, make):
        for _ in range(2000):
            rel = make()
            if inside(rel + origin, room):
                return rel
        raise RuntimeError("배치 실패")

    betas = list(ref_betas) + list(extra_betas)
    cats = CATS + (MIX_CATS + [MASK_ONLY] if with_masker else [])
    store = {b: {c: [] for c in cats} for b in betas}
    drrs = {b: {c: [] for c in cats} for b in betas}
    rt60 = {b: [] for b in betas}
    n_src = len(src["소변"])

    for k in range(rooms):
        room = np.array([u(1.4, 2.0), u(1.9, 2.7), u(2.2, 2.4)])
        # 변기는 뒷벽에 붙어 있다 (뒷벽에서 림 중심까지 0.40~0.50m), 림 높이 0.40m
        origin = np.array([u(0.42, room[0] - 0.42), u(0.40, 0.50), 0.40])
        jobs = []
        for _ in range(2):
            jobs.append((BOWL, "소변",
                         place(room, origin, lambda: np.r_[polar(0.0, bowl_r), -u(0.08, 0.20)])))
        sink = place(room, origin, lambda: np.r_[polar(0.5, 1.2), u(0.35, 0.55)])
        mouth = sink + np.array([0, 0, u(0.25, 0.45)])
        jobs.append(("세면대 양치", "양치", mouth if inside(mouth + origin, room) else sink))
        jobs.append(("세면대 수돗물", "수돗물", sink))
        jobs.append(("샤워", "샤워",
                     place(room, origin, lambda: np.r_[polar(0.9, 1.9), u(0.9, 1.5)])))
        jobs.append(("앉은 사람 입(바로 위)", "양치",
                     np.array([u(-0.05, 0.05), u(-0.15, 0.10), u(0.65, 0.85)])))
        jobs.append(("변기 앞에 선 사람 입", "양치",
                     place(room, origin,
                           lambda: np.array([u(-0.15, 0.15), u(0.35, 0.60), u(1.05, 1.30)]))))
        if with_masker and not inside(mask_pos + origin, room, margin=0.0):
            lo, hi = -origin, room - origin
            raise SystemExit(f"마스킹 스피커 위치 {mask_pos} 가 방 {k + 1} 밖입니다. 이 방 안은 "
                             + ", ".join(f"{n} {lo[i]:+.2f}~{hi[i]:+.2f}" for i, n in enumerate("xyz")) + " (m)")

        def render(y, rel, beta):
            rir, drr = ism_rir(rel + origin, origin, room, beta)
            return np.array([fftconvolve(y, rir[i])[:len(y)] for i in range(4)]), drr

        for beta in betas:
            g = rng if beta in ref_betas else rng_dry
            rt60[beta].append(rt60_eyring(room, beta))
            bowl_clean = []
            for cat, kind, rel in jobs:
                sig, drr = render(src[kind], rel, beta)
                if with_masker and cat == BOWL:
                    bowl_clean.append(sig.copy())
                sig += g.standard_normal(sig.shape) * np.sqrt(np.mean(sig ** 2)) * 10 ** (-30 / 20)
                store[beta][cat].append(analyse(sig))
                drrs[beta][cat].append(drr)
            if not with_masker:
                continue
            ms, drr_m = render(src["마스킹"][:n_src], mask_pos, beta)
            for i, ub in enumerate(bowl_clean):
                level = rms(ub)                          # 어레이에 닿은 소변 소리 (4채널 전체 RMS)
                floor = level * 10 ** (-30 / 20)         # 잡음 바닥은 마스킹 없는 행과 같은 절대 크기
                g0 = level / rms(ms)                     # 마스킹 음을 소변과 같은 크기로 맞추는 이득
                for db, cat in zip(MASK_DB, MIX_CATS):
                    x = ub + g0 * 10 ** (db / 20) * ms
                    store[beta][cat].append(analyse(x + rng_mask.standard_normal(x.shape) * floor))
                    drrs[beta][cat].append(np.nan)
                if i == 0:                               # 마스킹 음만: 방마다 한 번 (소변과 같은 크기)
                    x = g0 * ms
                    store[beta][MASK_ONLY].append(analyse(x + rng_mask.standard_normal(x.shape) * floor))
                    drrs[beta][MASK_ONLY].append(drr_m)
        print(f"방 {k + 1}/{rooms}  크기 {np.round(room, 2)}  세면대 거리 "
              f"{np.hypot(sink[0], sink[1]):.2f}m", flush=True)
    return store, drrs, rt60


# ---------------------------------------------------------------- 출력
def _dw(s):
    """화면에서 차지하는 칸 수 (한글은 2칸)."""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def _row(cells, widths):
    """첫 칸은 왼쪽, 나머지는 오른쪽 정렬."""
    out = []
    for i, (c, w) in enumerate(zip(cells, widths)):
        pad = " " * max(0, w - _dw(c))
        out.append(c + pad if i == 0 else pad + c)
    return "".join(out)


def _pct(x):
    return f"{x * 100:.0f}%"


def _med(v):
    q = np.quantile(v, [0.05, 0.5, 0.95])
    return f"{q[1]:.3f} ({q[0]:.2f}~{q[2]:.2f})"


def _beta_label(beta, rts):
    name = BETA_NAME.get(beta)
    rt = "잔향 없음" if beta <= 0 else f"RT60 약 {np.median(rts):.2f}초 (Eyring 어림, 방들의 중앙값)"
    return f"벽 반사계수 {beta:g}" + (f" = {name}" if name else "") + f"  [{rt}]"


def passes(ms, col, thr):
    """녹음 목록 -> (창 통과율, 녹음별 통과율 목록)."""
    allm = np.concatenate(ms)
    return float((allm[:, col] >= thr).mean()), [float((m[:, col] >= thr).mean()) for m in ms]


def report(a, ref_betas, extra_betas, store, drrs, rt60):
    betas = sorted(list(ref_betas) + list(extra_betas))
    cats = list(store[betas[0]])
    pmax = float(R.zone_metrics(np.zeros((4, 8)), FS, MICS)["pmax"])     # SRP 이론 최댓값 (계산 없이 값만 받는다)
    try:
        zone_cfg = R.load_config().zone
    except (OSError, ValueError):
        zone_cfg = None
    min_frac = zone_cfg.min_frac if zone_cfg is not None else 0.5

    ref = np.concatenate([m for b in ref_betas for m in store[b][BOWL]])
    fit_b = float(np.quantile(ref[:, K_PEAK], 0.05))
    fit_c = float(np.quantile(ref[:, K_RATIO], 0.05))
    thr_b, thr_c = (float(a.thr[0]), float(a.thr[1])) if a.thr else (fit_b, fit_c)
    ref_txt = ", ".join(f"{b:g}" for b in ref_betas)

    print(f"\n무작위 욕실 {a.rooms}개 x 잔향 {len(betas)}단계 (벽 반사계수 {', '.join(f'{b:g}' for b in betas)})."
          + (f"  변기 안 음원 반경 {a.bowl_r * 100:g}cm 이내 (--bowl-r. 기본 {BOWL_R * 100:g}cm)" if a.bowl_r != BOWL_R else ""))
    if a.thr:
        print(f"임계값을 직접 줌 (--thr). 이 실행의 기준 잔향({ref_txt}) 변기 안 창 {len(ref)}개의 5% 분위수는 "
              f"B {fit_b:.3f}, C {fit_c:.3f}")
    else:
        print(f"임계값은 기준 잔향({ref_txt})의 변기 안 창 {len(ref)}개를 합쳐, 그 95%가 통과하도록 한 번만 정함")
    print(f"  B 정규화 존 피크 >= {thr_b:.3f}   (정규화 전 값 = 펌웨어 power 로는 {thr_b * pmax:.3f}. 이론 최댓값 {pmax:.3f})")
    print(f"  C ratio          >= {thr_c:.3f}"
          + (f"   (product_gate.json 의 zone.ratio_thr 는 {zone_cfg.ratio_thr:g})" if zone_cfg is not None else ""))

    widths = [26, 11, 21, 21, 8, 8, 9, 8, 8, 9, 9]
    head = ["음원 위치", "DRR 중앙", "정규피크 중앙(5~95%)", "ratio 중앙(5~95%)", "A 위치", "B 피크", "C ratio",
            "B 1초", "C 1초", "B 최악", "C 최악"]
    for beta in betas:
        print("=" * sum(widths))
        print(_beta_label(beta, rt60[beta]) + ("" if beta in ref_betas else "  (임계값을 정하는 데 쓰지 않은 조건)"))
        print(_row(head, widths))
        for c in cats:
            ms = store[beta][c]
            allm = np.concatenate(ms)
            pa = float((allm[:, K_RAD] <= ROI_R).mean())
            pb, per_b = passes(ms, K_PEAK, thr_b)
            pc, per_c = passes(ms, K_RATIO, thr_c)
            b1 = float(np.concatenate([per_second(m[:, K_PEAK] >= thr_b, m[:, K_T], min_frac) for m in ms]).mean())
            c1 = float(np.concatenate([per_second(m[:, K_RATIO] >= thr_c, m[:, K_T], min_frac) for m in ms]).mean())
            worst = min if c in HIGH_IS_GOOD else max
            d = np.asarray(drrs[beta][c], float)
            drr = "-" if np.isnan(d).any() else ("반사 없음" if beta <= 0 else f"{np.median(d):.1f}dB")
            print(_row([c, drr, _med(allm[:, K_PEAK]), _med(allm[:, K_RATIO]), _pct(pa), _pct(pb), _pct(pc),
                        _pct(b1), _pct(c1), _pct(worst(per_b)), _pct(worst(per_c))], widths))
    print()
    print("A = 추정 위치 (x,y) 가 반경 7.5cm 안이면 통과 (펌웨어가 내는 위치만 볼 때)")
    print("B = 정규화 존 피크 >= 임계값,  C = ratio >= 임계값")
    print(f"1초 = 1초 구간 안의 창 {min_frac:.0%} 이상이 통과하면 그 1초를 통과로 본다 (제품 존 게이트의 규칙)")
    print("최악 = 녹음(음원 위치) 하나씩 따로 본 창 통과율 중 가장 나쁜 값. 변기 안과 '소변 + 마스킹'은 최소, 나머지는 최대")
    print("숫자 = '변기 안 소리'로 통과된 비율. 변기 안은 높아야, 나머지는 낮아야 좋다.")

    if a.dry:
        print()
        print(f"잔향에 따른 통과율  (임계값 고정: B {thr_b:.3f}, C {thr_c:.3f}.  세면대/샤워 = "
              f"{' + '.join(OUTSIDE)} 를 합친 것)")
        w2 = [8, 8, 13, 11, 11, 11, 15, 15, 15, 15, 12, 12]
        print(_row(["beta", "RT60", "변기 안 피크", "변기 안 B", "변기 안 C", "변기 안 r", "세면대/샤워 B",
                    "세면대/샤워 C", "그중 최악 B", "그중 최악 C", "5%분위 피크", "5%분위 r"], w2))
        q_b, q_c = [], []
        for beta in betas:
            bowl = np.concatenate(store[beta][BOWL])
            outs = [m for c in OUTSIDE for m in store[beta][c]]
            pb, _ = passes(store[beta][BOWL], K_PEAK, thr_b)
            pc, _ = passes(store[beta][BOWL], K_RATIO, thr_c)
            ob, per_ob = passes(outs, K_PEAK, thr_b)
            oc, per_oc = passes(outs, K_RATIO, thr_c)
            q_b.append(float(np.quantile(bowl[:, K_PEAK], 0.05)))
            q_c.append(float(np.quantile(bowl[:, K_RATIO], 0.05)))
            rt = "0" if beta <= 0 else f"{np.median(rt60[beta]):.2f}s"
            print(_row([f"{beta:g}" + ("" if beta in ref_betas else " *"), rt, f"{np.median(bowl[:, K_PEAK]):.3f}",
                        _pct(pb), _pct(pc), f"{np.median(bowl[:, K_RATIO]):.3f}", _pct(ob), _pct(oc),
                        _pct(max(per_ob)), _pct(max(per_oc)), f"{q_b[-1]:.3f}", f"{q_c[-1]:.3f}"], w2))
        print("* = 임계값을 정하는 데 쓰지 않은 잔향.  변기 안 피크 / r = 변기 안 창의 정규화 존 피크 / ratio 중앙값")
        print("그중 최악 = 세면대/샤워 녹음 하나씩 따로 본 통과율의 최댓값")
        print("5%분위 = 그 잔향의 변기 안 창만으로 임계값을 정했다면 나왔을 값. 잔향에 따라 "
              f"피크는 {min(q_b):.3f}~{max(q_b):.3f} ({max(q_b) / max(min(q_b), 1e-9):.1f}배), "
              f"ratio 는 {min(q_c):.3f}~{max(q_c):.3f} ({max(q_c) / max(min(q_c), 1e-9):.2f}배) 로 움직인다.")

    if a.masker:
        print()
        print(f"마스킹 스피커 위치 {tuple(float(v) for v in a.masker_pos)} m (어레이 중심 기준, 뒷벽 쪽이 y<0). "
              "레벨은 어레이 4채널에 닿은 소변 소리의 RMS 대비.")
        print("임계값은 마스킹 없는 변기 안 창으로 정한 값 그대로다. 잡음 바닥은 마스킹 없는 행과 같은 절대 크기(소변 대비 -30dB).")


def main():
    ap = argparse.ArgumentParser(description="TDOA 타겟 존이 변기 밖 소리를 걸러 주는지 욕실 시뮬레이션으로 확인")
    ap.add_argument("--rooms", type=int, default=12, help="무작위 욕실 개수")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--beta", type=float, nargs="+", default=list(DEFAULT_BETAS), metavar="B",
                    help="벽 반사계수 목록 (0 = 무반향, 0.95 = 타일 욕실). 기본 0.85 0.95. "
                         "B, C 의 임계값은 이 조건들의 변기 안 창으로 정한다")
    ap.add_argument("--dry", action="store_true",
                    help="건조한 방 스윕: --beta 에 0.0 0.5 0.7 을 더해 돌린다. 임계값은 --beta 조건에서 정한 값으로 고정")
    ap.add_argument("--masker", action="store_true",
                    help="변기 뒤 스피커의 마스킹 음을 더한다 (소변 대비 0 / +6dB, 마스킹 음만)")
    ap.add_argument("--masker-pos", type=float, nargs=3, metavar=("X", "Y", "Z"),
                    help="마스킹 스피커 위치를 바꾼다 (m, 어레이 중심 기준. 뒷벽 쪽이 y<0). 기본 0 -0.32 0.25. "
                         "주면 --masker 도 켜진다")
    ap.add_argument("--thr", type=float, nargs=2, metavar=("B", "C"),
                    help="임계값을 직접 준다: 정규화 존 피크, ratio (예: 욕실 12개 실행에서 나온 값)")
    ap.add_argument("--bowl-r", type=float, default=BOWL_R, metavar="M",
                    help=f"변기 안 음원을 놓는 최대 반경 (m, 기본 {BOWL_R:g}). 실제 그릇은 이보다 넓다: 0.13 쯤으로 "
                         "돌려 보면 존 격자(±10cm) 밖의 그릇 안 소리가 얼마나 떨어지는지 보인다. --thr 와 함께 쓸 것")
    a = ap.parse_args()
    if a.rooms < 1:
        ap.error("--rooms 는 1 이상이어야 합니다")
    if not 0.0 < a.bowl_r <= 0.20:
        ap.error("--bowl-r 는 0 보다 크고 0.20 이하여야 합니다 (림 안쪽)")
    if a.seed < 0:
        ap.error("--seed 는 0 이상이어야 합니다")
    ref_betas = list(dict.fromkeys(a.beta))
    if any(not (0.0 <= b < 1.0) for b in ref_betas):
        ap.error("--beta 는 0 이상 1 미만이어야 합니다")
    extra_betas = [b for b in DRY_EXTRA if b not in ref_betas] if a.dry else []
    if a.masker_pos is not None:
        a.masker = True
    elif a.masker:
        a.masker_pos = [float(v) for v in MASK_POS]

    src = load_sources()
    if a.masker:
        src["마스킹"] = masker_source(len(src["소변"]), a.seed)
    store, drrs, rt60 = simulate(src, a.rooms, a.seed, ref_betas, extra_betas, a.masker_pos, a.bowl_r)
    report(a, ref_betas, extra_betas, store, drrs, rt60)


if __name__ == "__main__":
    main()
