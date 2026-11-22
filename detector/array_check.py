"""
4채널 어레이 점검: 차동 입력 회로 / TDOA / 탐지를 녹음 한 번으로 확인
========================================================================
[왜] 마이크 네 개에 모두 차동 입력 회로(MCP6022)를 붙였고, 마이크는 1m x 1m 부스의 네 모서리에 있다.
     휴대폰으로 녹음 파일(재생 목록)을 틀어서 아래 세 가지를 한 번에 본다.
       [1] 회로   채널마다 험 / 잡음 바닥 / 펄스 잡음 / 레벨 / 잘림 / 극성 / 채널 간 차이
       [2] TDOA   음원이 정중앙에 있다고 보고(array_config.json 의 zone.center_m), 마이크 쌍별 도착 시간 차,
                  추정 위치, 존 ratio 를 잰다. 실제 음원이 중앙에서 얼마나 벗어났는지도 여기서 나온다
       [3] 탐지   학습한 모델이 이 마이크 / 이 부스를 거친 소리에서도 동작하는가. 재생 목록(make_playlist.py)을
                  틀었으면 시간표와 자동으로 맞춰 항목별로 채점하고, 같은 소리를 '원본 파일 그대로' 넣었을 때와
                  비교한다 (차이가 나면 모델이 아니라 스피커 -> 부스 -> 마이크 경로 탓이다)
     판정은 전부 runtime.py (제품 경로) 를 쓴다. mic_check.py 는 마이크 하나, 이 도구는 네 개 전부다.

[탐지 채점 방식] 항목 하나 = 재생 목록의 소리 하나. '그 소리만 따로 났다면 세션이 열리는가'를 본다
     (그 항목에 걸친 창들만으로 게이트의 여는 규칙을 돌린다: 소변 3창 중 2창 또는 확신 1창, 방귀 1창).
     전체 녹음에 게이트를 그대로 돌리면 한 번 열린 세션이 최소 15초 유지돼 다음 항목까지 덮기 때문이다.
     열 = 원본 파일 / 제품 경로(가장 큰 채널) / 존 게이트를 켰을 때 / 채널 하나씩.

[기록] 보드에서 받으면 data/rim/<이름>.wav (4채널 원본). 분석 결과는 <이름>.check.txt (화면에 나온 글),
       <이름>.check.csv (0.5초마다의 값). 같은 이름이 있으면 _2, _3 을 붙인다.

실행 (detector 폴더에서):
    python array_check.py --port COM6 --name booth_part1     # 받으면서 기록. 재생이 끝나면 Ctrl+C -> 분석
    python array_check.py --wav data/rim/booth_part1.wav     # 기록을 다시 분석 (보드 없이)
    python array_check.py --wav rec.wav --playlist part2     # 시간표를 직접 고른다 (기본: 가장 잘 맞는 것을 찾는다)
    python array_check.py --port COM6 --monitor              # 채널별 신호 크기만 (회로 / 배선 확인용). 값은 CSV 로 남는다
    python array_check.py --port COM6 --monitor --name touch_test   # 위와 같고 4채널 원본 WAV 도 남긴다
    python array_check.py --port COM6 --monitor --gui        # 위를 그래프로: 채널별 파형 / 스펙트럼 / 레벨 / 험 + 부스 평면도
    python array_check.py --port COM6 --gui --name booth_part1      # 그래프로 보면서 기록 (탐지 확률 포함). 창을 닫으면 전체 분석
    python array_check.py --wav data/rim/booth_part1.wav --gui      # 기록을 실제 속도로 다시 보기
[그래프 화면] 왼쪽: 채널별 파형(보드가 보낸 값 그대로) 4줄과 대역 레벨 추이. 가운데: 채널별 스펙트럼(60/120/180Hz 험)과
       탐지 확률(--monitor 면 험 추이). 오른쪽: 위에서 본 부스. 원 크기 = 그 채널이 자기 바닥보다 얼마나 큰가,
       회색 빈 원 = 신호 없음. 큰 소리가 나면 '가장 큼 / 먼저 도착 / 채널 사이 도착 차이 / 위치'를 보여 준다.
       새 회로를 꾸린 뒤에는 (1) 조용히 두고 네 채널 모두 '신호 없음'이 아닌지, 험 / 펄스가 없는지 (2) 마이크마다
       바로 옆에서 손뼉을 쳐서 그 J 가 '가장 큼 / 먼저 도착'으로 나오는지 (채널 순서와 배치 확인) (3) 부스 가운데에서
       재생 목록을 틀어 레벨이 목표(-55)에 닿는지 본다. 창을 닫으면 채널별 요약이 나오고 0.5초마다의 값은 <이름>.csv 에 남는다 (보드에서 받을 때만.
       --wav 로 다시 볼 때는 남기지 않는다).
주의: 이 보드는 PC 가 포트를 닫으면 스트림이 멈춘다. 받기를 한 번 끝낼 때마다 리셋 버튼을 눌러야 한다.
권장 순서: 기록 시작 -> 조용히 5초 -> 휴대폰을 부스 가운데에 두고 data/rim/playlist/part1.wav 를 처음부터 끝까지
           (최대 음량) -> 조용히 5초 -> Ctrl+C.  화면으로 보면서 하려면 --port COM6 --gui --name 이름
           (창을 닫으면 같은 전체 분석이 이어진다).
"""

import os
import csv
import sys
import math
import time
import signal
import argparse
import traceback
import dataclasses
import unicodedata

import live_demo as L                    # numpy 임포트 전에: BLAS 스레드 수 고정(환경변수) 부작용 포함

import numpy as np
import scipy.fft as sfft

import runtime as R
import mic_check as M
import paths

HUM_HZ = M.HUM_HZ                        # (60, 120, 180)
BAND = M.BAND                            # (200, 8000) Hz
TARGET_DB = M.TARGET_DB                  # 소리를 틀었을 때 대역 레벨 목표 (-55 dBFS)
WIN_S = R.WIN / R.SR                     # 판정 창 길이 (1.000초)

QUIET_PCT, LOUD_PCT = 20, 90             # 조용한 창 = 그 채널 대역 레벨의 하위 20%, 소리 날 때 = 상위 10% 경계
LOUD_OVER_DB = 10.0                      # TDOA 에 쓰는 창: 대역 레벨이 바닥보다 (네 채널 평균으로) 이만큼 이상 큰 창
HUM_UNDER_FLOOR_DB = 6.0                 # 험이 대역 바닥보다 이만큼 낮거나
HUM_UNDER_LOUD_DB = 30.0                 # 소리 날 때의 레벨보다 이만큼 낮으면 통과 (runtime: 험 -30dB 에서 검출 83 -> 81%)
SNR_MIN_DB = 15.0                        # 소리 날 때 - 바닥 이 이보다 작으면 '잡음 바닥 높음'
PULSE_SIGMA = 6.0                        # 조용한 창에서 잡음 표준편차의 이 배수를 넘는 뾰족한 값 = 펄스
PULSE_GAP_S = 0.001                      # 이 간격 안의 값들은 펄스 하나로 센다
PULSE_MAX_PER_S = 5.0                    # 조용한 창의 펄스가 이보다 잦으면 문제 (2026-11-02 J1: 초당 약 56회)
DEAD_SWING_DB, LIVE_SWING_DB = 6.0, 12.0  # 다른 채널은 이만큼 반응하는데 이 채널은 이만큼도 안 변하면 '무반응'
BALANCE_DB = 6.0                         # 소리 날 때 레벨이 채널 중앙값과 이보다 다르면 표시
POL_FRAC = 0.6                           # 상관의 음의 봉우리가 양의 봉우리보다 큰 프레임이 이 비율 이상이면 극성 반대
POL_WINDOWS = 30                         # 극성을 보는 데 쓰는 가장 큰 1초 창의 수
POL_COHERENT = 0.25                      # 쌍의 상관 봉우리가 이론 최댓값의 이 비율 이상인 프레임만 센다
POL_MIN_FRAMES = 15                      # 그런 프레임이 쌍마다 이만큼은 있어야 판단한다
ALIGN_FRAME_S = 0.02                     # 시간표 맞추기: 포락선 프레임 길이
ALIGN_BAND = (300.0, 6000.0)
ALIGN_MIN_SCORE = 0.50                   # 포락선 상관이 이보다 낮으면 맞추지 못한 것으로 본다
ALIGN_MIN_RATIO = 1.25                   # 그리고 다른 자리(ALIGN_SIDE_S 넘게 떨어진 곳)의 최고 점수보다 이 배수 이상 높아야 한다
ALIGN_SIDE_S = 3.0
ALIGN_MIN_OVERLAP = 0.4                  # 녹음과 재생 목록이 겹쳐야 하는 길이 (짧은 쪽에 대한 비율)
ALIGN_MIN_OVERLAP_S = 20.0               # 그리고 적어도 이만큼(초)
ITEM_PAD_S = 0.5                         # 항목 채점에 넣는 창: 항목과 0.5초 이상 겹치는 창

EXPECT = {"소변": True, "방귀": True, "화장실": False, "걷는 소리": False, "웅성거리는 실내": False,
          "소변 아님": False, "무음": False}        # 종류 -> 세션이 열려야 하는가. 여기 없는 종류(시작/끝 신호)는 채점하지 않는다
KIND_ORDER = ["소변", "방귀", "화장실", "소변 아님", "걷는 소리", "웅성거리는 실내", "무음"]


# ---------------------------------------------------------------- 글 모으기 / 표
class Report:
    """화면에 찍으면서 같은 글을 모아 둔다 (끝에 파일로 저장)."""

    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        print(text, flush=True)
        self.lines.append(str(text))

    def save(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(self.lines) + "\n")


def dw(s):
    """화면에서의 폭 (한글은 두 칸)."""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(s))


def lj(s, w):
    return str(s) + " " * max(0, w - dw(s))


def rj(s, w):
    return " " * max(0, w - dw(s)) + str(s)


def db(v):
    return 20.0 * math.log10(max(float(v), 1e-12))


def jack(c):
    return f"J{c + 1}(ch{c})"


def layout_text(mics):
    """마이크 위치를 한 줄로: J1 (-50, +50), J2 (-50, -50), ..."""
    return ", ".join(f"J{c + 1} ({m[0] * 100:+.0f}, {m[1] * 100:+.0f})" for c, m in enumerate(np.asarray(mics)))


# ---------------------------------------------------------------- 한 창, 한 채널
_GEO = {}


def _geo(n, fs):
    key = (int(n), round(float(fs), 3))
    g = _GEO.get(key)
    if g is None:
        nfft = sfft.next_fast_len(int(n), real=True)       # 52,082 는 소인수가 커서 그대로는 FFT 가 느리다
        f = sfft.rfftfreq(nfft, 1.0 / fs)
        win = np.hanning(n)
        g = {"win": win, "nfft": nfft, "scale": 2.0 / (nfft * float(np.sum(win ** 2))),   # 한쪽 스펙트럼, 합 = 평균제곱
             "band": (f >= BAND[0]) & (f <= BAND[1]),
             "hum": [(f > h - 2.5) & (f < h + 2.5) for h in HUM_HZ]}
        _GEO[key] = g
    return g


def chan_stats(x, fs):
    """1채널 1초 창 -> 레벨(dBFS) / 대역 레벨 / 험 / 직류 / 잘림 / 펄스(회/초) / 파고율(dB)."""
    x = np.asarray(x, dtype=np.float64)
    g = _geo(len(x), fs)
    dc = float(x.mean())
    ac = x - dc
    a = np.abs(ac)
    rms = math.sqrt(float(np.mean(ac ** 2)))
    X = sfft.rfft(ac * g["win"], n=g["nfft"])
    p = (X.real ** 2 + X.imag ** 2) * g["scale"]
    # 펄스: 중앙값 기반 표준편차(뾰족한 값에 끌려가지 않는다)의 PULSE_SIGMA 배를 넘는 곳을 센다.
    # 거의 0 뿐인 창(양자화)에서 표준편차가 0 이 되지 않게 아래를 막는다
    s = max(1.4826 * float(np.median(a)), rms / 3.0, 1.0 / 32768.0)
    idx = np.flatnonzero(a > PULSE_SIGMA * s)
    n_pulse = 0 if len(idx) == 0 else 1 + int(np.count_nonzero(np.diff(idx) > fs * PULSE_GAP_S))
    peak = float(a.max()) if len(a) else 0.0
    return {"rms": db(rms), "peak": db(np.max(np.abs(x))), "clip": int(np.sum(np.abs(x) >= M.CLIP)),
            "band": db(math.sqrt(float(p[g["band"]].sum()))),
            "hum": [db(math.sqrt(float(p[m].sum()))) for m in g["hum"]], "dc": dc,
            "pulse": n_pulse / (len(x) / float(fs)), "crest": db(peak / max(rms, 1e-12))}


def loudest_block(w, n):
    """(채널, 샘플) 창에서 길이 n 인 가장 큰 구간 (절반씩 겹치며 훑는다)."""
    if w.shape[1] <= n:
        return w
    p = np.cumsum(np.r_[0.0, np.sum(w.astype(np.float64) ** 2, axis=0)])
    starts = np.arange(0, w.shape[1] - n + 1, max(1, n // 2))
    b = int(starts[int(np.argmax(p[starts + n] - p[starts]))])
    return w[:, b:b + n]


# ---------------------------------------------------------------- 녹음 읽기
class Recording:
    """4채널 녹음. PCM16 이면 정수 그대로 들고 있다가 창을 꺼낼 때 실수로 바꾼다 (6분 녹음이 실수로는 300MB)."""

    def __init__(self, path, rate=None):
        import soundfile as sf
        info = sf.info(path)
        self.path = path
        self.header_fs = float(info.samplerate)
        self.fs = float(rate or info.samplerate)
        kind = "int16" if info.subtype == "PCM_16" else "float32"
        x, _ = sf.read(path, dtype=kind, always_2d=True)
        # 예전 Reader(2026-11-16 전)로 받은 녹음에 남은 '끝이 잘린 프레임' (한 채널 = 0x5AA5) 을 앞 프레임으로 바꾼다
        self.fixed = L.fix_sync_frames(x) if kind == "int16" else 0
        self.x = np.ascontiguousarray(x.T)                   # (채널, 샘플)
        self.scale = 1.0 / 32768.0 if kind == "int16" else 1.0
        self.nch, self.n = self.x.shape

    @property
    def dur(self):
        return self.n / self.fs

    def win(self, a0, e):
        return self.x[:, a0:e].astype(np.float32) * self.scale

    def mono(self, pol):
        """극성을 맞춘 채널 평균 (시간표 맞추기용). 덩어리로 나눠 계산한다."""
        out = np.empty(self.n, dtype=np.float32)
        step = 1 << 20
        p = (np.asarray(pol, dtype=np.float32) * self.scale / self.nch)[:, None]
        for a in range(0, self.n, step):
            out[a:a + step] = np.sum(self.x[:, a:a + step].astype(np.float32) * p, axis=0)
        return out


# ---------------------------------------------------------------- 극성
def detect_polarity(rec, arr):
    """가장 큰 1초 창 몇 개에서 채널 쌍의 상관 부호를 본다.
    반환 (설정된 극성에 곱할 부호 (채널 수,) +1 / -1 / NaN(그 채널은 판단 불가), 전부 판단 불가면 None,
          쌍별 '반대' 프레임 비율 dict, 쓴 창 수)."""
    w = int(round(rec.fs))
    starts = np.arange(0, rec.n - w + 1, w)
    if len(starts) == 0:
        return None, {}, 0
    power = np.array([float(np.mean(rec.win(a, a + w).astype(np.float64) ** 2)) for a in starts])
    keep = [starts[i] for i in np.argsort(power)[::-1][:POL_WINDOWS]]
    peak, neg, pairs, pmax = [], [], None, 1.0
    for a in keep:
        zm = R.zone_metrics(rec.win(a, a + w) * arr["polarity"][:, None], rec.fs, arr["mics"], arr["zone"])
        pairs, pmax = zm["pairs"], zm["pmax"]
        peak.append(zm["pair_peak"])
        neg.append(zm["pair_neg"])
    if not peak or not pairs:
        return None, {}, len(keep)
    peak, neg = np.vstack(peak), np.vstack(neg)
    # 두 채널이 같은 소리를 받은 프레임만 센다 (상관 봉우리가 이론 최댓값의 POL_COHERENT 이상).
    # 잡음뿐인 프레임은 양 / 음의 봉우리가 비슷해서 답이 되지 못한다
    strong = np.maximum(peak, -neg) >= POL_COHERENT * pmax / len(pairs)
    by, edge = {}, {}
    for k, pr in enumerate(pairs):
        if strong[:, k].sum() < POL_MIN_FRAMES:
            continue                                         # 이 쌍은 같은 소리를 받지 못했다 (죽은 채널 등)
        f = float(np.mean(-neg[strong[:, k], k] > peak[strong[:, k], k]))
        by[pr] = f
        if f >= POL_FRAC:
            edge[pr] = -1.0
        elif f <= 1.0 - POL_FRAC:
            edge[pr] = 1.0
    if not edge:
        return None, by, len(keep)
    # 답이 나온 쌍들을 따라가며 부호를 정한다. 닿지 않는 채널은 NaN (판단 불가)
    deg = [sum(1 for pr in edge if c in pr) for c in range(rec.nch)]
    signs = np.full(rec.nch, np.nan)
    signs[int(np.argmax(deg))] = 1.0
    for _ in range(rec.nch):
        for (i, j), s in edge.items():
            if np.isfinite(signs[i]) and not np.isfinite(signs[j]):
                signs[j] = signs[i] * s
            elif np.isfinite(signs[j]) and not np.isfinite(signs[i]):
                signs[i] = signs[j] * s
    for (i, j), s in edge.items():                           # 쌍들이 서로 어긋나는 답을 하면 믿지 않는다
        if np.isfinite(signs[i]) and np.isfinite(signs[j]) and signs[i] * signs[j] != s:
            return None, by, len(keep)
    if np.nansum(signs < 0) > np.nansum(signs > 0):          # 다수 쪽을 + 로 본다
        signs = -signs
    return signs, by, len(keep)


# ---------------------------------------------------------------- hop 마다 훑기
def scan(rec, cfg, dets, arr, pol, say=print):
    """녹음을 0.5초 간격 1초 창으로 훑는다. pol: 이 분석에서 쓸 채널 극성 (+1/-1)."""
    fs, nch = rec.fs, rec.nch
    wins = R.hop_windows(rec.n, fs, cfg.hop_s)
    nh = len(wins)
    names = [d.name for d in dets]
    mics, zone = arr["mics"], arr["zone"]
    sens = np.abs(arr["gains"]).astype(np.float32)          # 감도 보정만 (극성은 pol 로 따로)
    srp = L.SrpMap(mics, fs, z=float(zone["center"][2]))
    res = {"t": np.array([w[0] for w in wins]), "names": names,
           "rms": np.full((nh, nch), np.nan), "peak": np.full((nh, nch), np.nan),
           "band": np.full((nh, nch), np.nan), "hum": np.full((nh, nch, len(HUM_HZ)), np.nan),
           "dc": np.full((nh, nch), np.nan), "clip": np.zeros((nh, nch), int),
           "pulse": np.full((nh, nch), np.nan), "crest": np.full((nh, nch), np.nan),
           "logit": {m: np.full((nh, nch), np.nan) for m in names}, "valid": np.zeros((nh, nch), bool),
           "loud_ch": np.zeros(nh, int), "level": np.full(nh, np.nan),
           "zone_med": np.full(nh, np.nan), "zone_pass": np.full(nh, np.nan), "zone_n": np.zeros(nh, int),
           "pos": np.full((nh, 2), np.nan)}
    fr = {"hop": [], "ratio": [], "xy": [], "lag": [], "pairs": None}
    t_start = time.time()
    for i, (t, a0, e) in enumerate(wins):
        w = rec.win(a0, e)
        for c in range(nch):
            s = chan_stats(w[c], fs)
            res["rms"][i, c], res["peak"][i, c], res["band"][i, c] = s["rms"], s["peak"], s["band"]
            res["hum"][i, c], res["dc"][i, c], res["clip"][i, c] = s["hum"], s["dc"], s["clip"]
            res["pulse"][i, c], res["crest"][i, c] = s["pulse"], s["crest"]
            y16, valid, lvl = R.to_model_window(w[c], fs)
            res["valid"][i, c] = valid
            if valid:
                z = R.score(dets, R.features(y16))
                for m in names:
                    res["logit"][m][i, c] = z[m]
        # 제품 경로가 고르는 채널 (감도 보정을 건 뒤 가장 큰 채널: live_demo 와 같다)
        _, idx = R.select_channel(w * sens[:, None], fs, "loudest", return_index=True)
        res["loud_ch"][i] = idx
        res["level"][i] = res["rms"][i, idx] + db(sens[idx])
        # 위치 / 존 지표는 극성을 맞춘 신호로. 무음 창(제품 경로 채널이 무음)은 잡음의 방향일 뿐이라 뺀다
        if res["valid"][i, idx]:
            wp = w * np.asarray(pol, dtype=np.float32)[:, None]
            zm = R.zone_metrics(wp, fs, mics, zone)
            zs = R.zone_summary(zm, cfg.zone.ratio_thr)
            if zs["n_frames"] > 0:
                res["zone_n"][i] = zs["n_frames"]
                res["zone_med"][i], res["zone_pass"][i] = zs["median_ratio"], zs["pass_frac"]
                # 창이 절반씩 겹친다: 분포에는 창마다 새로 들어온 뒤쪽 hop 의 프레임만 넣는다
                keep = np.ones(len(zm["ratio"]), bool) if i == 0 else (zm["frame_t"] >= WIN_S - cfg.hop_s)
                fr["hop"].extend([i] * int(keep.sum()))
                fr["ratio"].extend(zm["ratio"][keep])
                fr["xy"].extend(zm["est_xy"][keep])
                fr["lag"].extend(zm["pair_lag_s"][keep])
                fr["pairs"] = zm["pairs"]
            p, _ = srp.locate(loudest_block(wp, srp.n))
            res["pos"][i] = p[:2]
        if (i + 1) % 100 == 0:
            el = time.time() - t_start
            say(f"  ... {i + 1}/{nh} 창 ({el:.0f}초 지남, 남은 시간 약 {el / (i + 1) * (nh - i - 1):.0f}초)")
    # 무음 창뿐인 녹음(조용한 방만 받은 것)에서는 프레임이 하나도 없다
    npair = len(fr["pairs"]) if fr["pairs"] else 0
    lag = np.array(fr["lag"], float).reshape(-1, npair) if npair else np.zeros((0, 0))
    res["frames"] = {"hop": np.array(fr["hop"], int), "ratio": np.array(fr["ratio"], float),
                     "xy": np.array(fr["xy"], float).reshape(-1, 2), "lag": lag, "pairs": fr["pairs"] or []}
    return res


def product_logits(res):
    """제품 경로(가장 큰 채널)의 hop 별 로짓과 유효 여부."""
    i = np.arange(len(res["t"]))
    return ({m: res["logit"][m][i, res["loud_ch"]] for m in res["names"]}, res["valid"][i, res["loud_ch"]])


def run_product_gate(res, cfg, dets):
    """녹음 전체에 제품 게이트를 그대로 돌린다 (실시간과 같은 규칙). res 에 gate_on / opened_by 를 붙인다."""
    logits, valid = product_logits(res)
    nh = len(res["t"])
    zone_ok = None
    if cfg.zone.enabled:
        zone_ok = np.array([None if res["zone_n"][i] == 0 else bool(res["zone_pass"][i] >= cfg.zone.min_frac)
                            for i in range(nh)], dtype=object)
    if nh == 0:
        res["gate_on"], res["gate_by"], res["gate"] = np.zeros(0, bool), np.zeros(0, object), None
        return
    g = R.run_gate(cfg, {m: np.nan_to_num(logits[m], nan=-50.0) for m in res["names"]}, hop_s=cfg.hop_s,
                   t0=float(res["t"][0]), valid=valid, detectors=dets, level_db=res["level"], zone_ok=zone_ok)
    res["gate"] = g
    res["gate_on"] = g["on"]
    res["gate_by"] = np.array([g["names"][k] if k >= 0 else "" for k in g["opened_by"]], dtype=object)


# ---------------------------------------------------------------- [1] 회로
def circuit(res, signs):
    """채널별 수치와 판정. 반환 (채널별 dict 목록, 조용한 창 마스크 (hop, 채널), 소리 나는 hop 마스크)."""
    band = res["band"]
    nh, nch = band.shape
    quiet = np.zeros((nh, nch), bool)
    rows = []
    for c in range(nch):
        b = band[:, c]
        q = b <= np.percentile(b, QUIET_PCT)
        quiet[:, c] = q
        floor = float(np.median(b[q]))
        loud = float(np.percentile(b, LOUD_PCT))
        hum = [float(np.median(res["hum"][q, c, k])) for k in range(len(HUM_HZ))]
        rows.append({"floor": floor, "loud": loud, "snr": loud - floor, "hum": hum,
                     "swing": loud - float(np.percentile(b, QUIET_PCT)),
                     "pulse": float(np.median(res["pulse"][q, c])), "crest": float(np.median(res["crest"][q, c])),
                     "peak": float(np.max(res["peak"][:, c])), "clip": int(res["clip"][:, c].sum()),
                     "dc": float(np.median(res["dc"][:, c])), "flags": []})
    best_swing = max(r["swing"] for r in rows)
    alive = [c for c in range(nch) if not (rows[c]["swing"] < DEAD_SWING_DB and best_swing >= LIVE_SWING_DB)]
    ref = float(np.median([rows[c]["loud"] for c in alive])) if alive else float("nan")
    sound = best_swing >= LIVE_SWING_DB                       # 이 녹음에 소리가 들어 있는가
    for c, r in enumerate(rows):
        f = r["flags"]
        r["rel"] = r["loud"] - ref
        if c not in alive:
            f.append("무반응")
        worst = max(r["hum"])
        r["hum_ok"] = worst <= r["floor"] - HUM_UNDER_FLOOR_DB or (sound and worst <= r["loud"] - HUM_UNDER_LOUD_DB)
        if not r["hum_ok"]:
            f.append("험")
        if r["pulse"] >= PULSE_MAX_PER_S:
            f.append("펄스 잡음")
        if r["clip"] > 0:
            f.append("잘림")
        if sound and c in alive:
            if r["loud"] < TARGET_DB:
                f.append("레벨 부족")
            if r["snr"] < SNR_MIN_DB:
                f.append("잡음 바닥 높음")
            if abs(r["rel"]) > BALANCE_DB:
                f.append("채널 차 큼")
        if signs is not None and signs[c] < 0:
            f.append("극성 반대")
    # TDOA 에 쓰는 '소리 나는' hop: 살아 있는 채널들의 (대역 - 바닥) 평균이 LOUD_OVER_DB 이상
    over = np.mean([band[:, c] - rows[c]["floor"] for c in (alive or range(nch))], axis=0)
    return rows, quiet, over >= LOUD_OVER_DB, sound


def print_circuit(out, rows, signs, pol_by, pol_n, arr, sound):
    nch = len(rows)
    out("[1] 채널별 차동 회로 점검")
    out("    조용한 창 = 그 채널 대역(200~8000Hz) 레벨의 하위 20%, 소리 날 때 = 상위 10% 경계")
    head = lj("", 34) + "".join(rj(jack(c), 11) for c in range(nch)) + "   기준"
    out("  " + head)

    def line(label, cells, note=""):
        out("  " + lj(label, 34) + "".join(rj(x, 11) for x in cells) + ("   " + note if note else ""))

    line("조용할 때 대역 바닥 (dBFS)", [f"{r['floor']:.1f}" for r in rows], "예전 배선 약 -97, 11/2 J1 시험 -56")
    for k, h in enumerate(HUM_HZ):
        line(f"조용할 때 {h:g} Hz 험 (dBFS)", [f"{r['hum'][k]:.1f}" for r in rows],
             f"바닥보다 {HUM_UNDER_FLOOR_DB:g} dB 낮거나 소리보다 {HUM_UNDER_LOUD_DB:g} dB 낮을 것" if k == 0
             else ("예전 배선 약 -80" if h == 120.0 else ""))
    line("조용할 때 펄스 (회/초)", [f"{r['pulse']:.0f}" for r in rows], f"{PULSE_MAX_PER_S:g} 미만 (11/2 J1: 약 56)")
    line("조용할 때 파고율 (dB)", [f"{r['crest']:.1f}" for r in rows], "고른 잡음이면 13 안팎")
    line("소리 날 때 대역 (dBFS)", [f"{r['loud']:.1f}" for r in rows], f"{TARGET_DB:g} 이상")
    line("  바닥 대비 (dB)", [f"{r['snr']:+.1f}" for r in rows], f"{SNR_MIN_DB:g} 이상")
    line("  채널 중앙값 대비 (dB)", [f"{r['rel']:+.1f}" for r in rows], f"±{BALANCE_DB:g} 안")
    line("최대 피크 (dBFS)", [f"{r['peak']:.1f}" for r in rows], "0 에 닿으면 잘림")
    line("최대값에 닿은 샘플", [f"{r['clip']}" for r in rows], "0")
    line("직류 오프셋 (최대값 1 기준)", [f"{r['dc']:+.4f}" for r in rows])
    if signs is None:
        line("극성", ["?"] * nch, "판단 불가: 소리가 없거나 채널끼리 같은 소리를 받지 못했다")
    else:
        line("극성 (다수와 비교)", ["?" if not np.isfinite(s) else ("같음" if s > 0 else "반대") for s in signs],
             f"가장 큰 1초 창 {pol_n}개의 채널 간 상관 부호. ? = 다른 채널과 같은 소리를 받지 못함")
    line("판정", ["통과" if not r["flags"] else "확인 필요" for r in rows])
    for c, r in enumerate(rows):
        if r["flags"]:
            out(f"    {jack(c)}: " + ", ".join(r["flags"]))
    if not sound:
        out("  [주의] 이 녹음에는 바닥보다 뚜렷하게 큰 소리가 없습니다. 레벨 / 극성 / TDOA / 탐지 줄은 소리를 틀고 받은 녹음에서만 뜻이 있습니다.")
    hints = {
        "무반응": "소리에 반응하지 않습니다. 마이크, 커넥터, 그 채널 차동 회로의 전원과 VREF 를 확인하세요.",
        "험": "전원 험이 남아 있습니다. 차동 회로는 변환기 '뒤'에서 들어온 험만 지웁니다: 마이크 모듈 전원(+5V) 리플과 "
              "마이크-보드 사이 접지를 확인하고, 변환기를 마이크 가까이에 두세요.",
        "펄스 잡음": "조용할 때 주기적인 뾰족한 값이 있습니다 (11/2 J1 시험 때와 같은 종류). 마이크를 빼고 연산증폭기 입력을 "
                     "VREF 에 묶어 사라지는지, 다른 5V 전원으로 바꿔 사라지는지 확인하세요. 방귀 탐지기가 이 잡음에 켜집니다.",
        "잘림": "입력이 최대값에 닿았습니다. 그 채널의 이득(R2/R3)을 낮추거나 음원을 멀리 두세요.",
        "레벨 부족": f"소리가 목표({TARGET_DB:g} dBFS)에 못 미칩니다. 휴대폰 음량을 최대로, 음원을 마이크에 더 가깝게, "
                     "또는 회로 이득 / 펌웨어 디지털 이득을 올려야 합니다.",
        "잡음 바닥 높음": "소리와 잡음 바닥의 차이가 작습니다. 조용할 때의 바닥이 왜 높은지(전원 잡음, 발진) 먼저 보세요.",
        "채널 차 큼": "같은 소리를 다른 채널보다 훨씬 크거나 작게 받습니다. 회로 이득(저항값)과 마이크 방향, 음원이 정말 가운데인지 확인하세요.",
        "극성 반대": "다른 채널과 파형이 뒤집혀 들어옵니다 (차동 출력 OUT+ / OUT- 가 바뀐 연결). 이 분석은 뒤집어서 계산했습니다.",
    }
    seen = []
    for r in rows:
        for f in r["flags"]:
            if f not in seen:
                seen.append(f)
    for f in seen:
        out(f"    - {f}: {hints[f]}")
    if signs is not None and np.any(signs < 0):
        want = [int(v) for v in (arr["polarity"] * np.where(signs < 0, -1.0, 1.0))]
        out(f"      배선을 고치지 않으려면 array_config.json 의 channel_polarity 를 {want} 로 바꾸세요.")
    if sound and all("무반응" not in r["flags"] for r in rows):
        rel = np.array([r["rel"] for r in rows])
        rel = rel - rel.mean()
        # 음원이 존 중심에 있었다면 마이크까지의 거리가 다른 만큼(1/r) 레벨이 다르다. 그만큼을 뺀 것이 감도 차다.
        # 가벽 안은 반사음이 섞여 실제 차이는 1/r 보다 작으므로, 두 값 사이 어딘가가 맞다
        d = np.linalg.norm(arr["mics"] - arr["zone"]["center"][None, :], axis=1)
        geo = -20.0 * np.log10(d / d.mean())
        geo = geo - geo.mean()
        out("  참고: 소리 날 때 채널 레벨 차 = [" + ", ".join(f"{v:+.1f}" for v in rel) + "] dB.  음원이 존 중심에 있었다면 "
            "거리 차로 [" + ", ".join(f"{v:+.1f}" for v in geo) + "] dB 는 원래 나는 차이이고,")
        out("        그것을 뺀 채널 감도 차(gain_calibration_db 후보) = [" + ", ".join(f"{v:+.1f}" for v in rel - geo) + "] dB")


# ---------------------------------------------------------------- [2] TDOA
def print_tdoa(out, res, loud, cfg, arr, table, rows):
    mics, zone = arr["mics"], arr["zone"]
    zc, zh = zone["center"], zone["half"]
    fr = res["frames"]
    out("")
    out(f"[2] TDOA (음원 자리 = 존 중심 ({zc[0] * 100:+.0f}, {zc[1] * 100:+.0f})cm 로 가정, 존 ±{zh * 100:.0f}cm). "
        f"소리 나는 창만 본다 (바닥보다 {LOUD_OVER_DB:g} dB 이상)")
    dead = [jack(c) for c, r in enumerate(rows) if "무반응" in r["flags"]]
    if dead:
        out(f"  [주의] {', '.join(dead)} 가 소리에 반응하지 않습니다. 위치와 ratio 는 네 채널이 모두 살아 있어야 맞습니다 "
            "(그 채널이 낀 쌍의 시간 차는 잡음이고, ratio 는 낮게 나옵니다). 채널을 고친 뒤 다시 보세요.")
    fm = loud[fr["hop"]] if len(fr["hop"]) else np.zeros(0, bool)
    hm = loud & np.isfinite(res["pos"][:, 0])
    if fm.sum() < 20 or hm.sum() < 3:
        out("  소리 나는 창이 모자라 계산하지 않았습니다.")
        return None
    # 마이크 쌍별 도착 시간 차
    lag = fr["lag"][fm]
    d0 = np.linalg.norm(zc[None, :] - mics, axis=1)
    out(f"  마이크 쌍별 도착 시간 차 (프레임 {int(fm.sum())}개의 중앙값. 양수 = 앞 마이크가 늦게 받음)")
    out("    " + lj("쌍", 12) + rj("중앙 (ms)", 11) + rj("25~75% (ms)", 18) + rj("거리 차 (cm)", 14) + rj("가정값 (ms)", 13))
    worst = 0.0
    for k, (i, j) in enumerate(fr["pairs"]):
        q = np.percentile(lag[:, k], [25, 50, 75]) * 1e3
        exp = (d0[i] - d0[j]) / L.C * 1e3
        worst = max(worst, abs(q[1] - exp))
        out("    " + lj(f"J{i + 1}-J{j + 1}", 12) + rj(f"{q[1]:+.2f}", 11) + rj(f"{q[0]:+.2f} ~ {q[2]:+.2f}", 18)
            + rj(f"{q[1] * 1e-3 * L.C * 100:+.1f}", 14) + rj(f"{exp:+.2f}", 13))
    # 위치
    pos = res["pos"][hm]
    med = np.median(pos, axis=0)
    iqr = np.percentile(pos, 75, axis=0) - np.percentile(pos, 25, axis=0)
    inside = np.mean((np.abs(pos[:, 0] - zc[0]) <= zh + 1e-9) & (np.abs(pos[:, 1] - zc[1]) <= zh + 1e-9))
    off = math.hypot(med[0] - zc[0], med[1] - zc[1])
    out(f"  추정 위치 (부스 전체를 1cm 격자로 탐색, 창 {int(hm.sum())}개): 중앙값 x {med[0] * 100:+.1f}cm, y {med[1] * 100:+.1f}cm "
        f"(25~75% 폭 x {iqr[0] * 100:.1f}, y {iqr[1] * 100:.1f}cm). 존 안에 찍힌 창 {inside * 100:.0f}%")
    # ratio
    r = fr["ratio"][fm]
    q = np.percentile(r, [5, 25, 50, 75, 95])
    wp = res["zone_pass"][loud & (res["zone_n"] > 0)]
    win_pass = float(np.mean(wp >= cfg.zone.min_frac)) if len(wp) else float("nan")
    out(f"  존 ratio (1 에 가까울수록 가장 센 도달 방향이 존 안): 5% {q[0]:.2f} / 25% {q[1]:.2f} / 중앙 {q[2]:.2f} / "
        f"75% {q[3]:.2f} / 95% {q[4]:.2f}")
    out("    기준별 통과: " + "  ".join(f">={x:.2f} {np.mean(r >= x) * 100:.0f}%" for x in (0.5, 0.6, 0.7, 0.8, 0.87, 0.9, 0.95))
        + f"   | 지금 설정(기준 {cfg.zone.ratio_thr:g}, 1초 창의 {cfg.zone.min_frac:.0%} 이상)으로 통과하는 창 {win_pass * 100:.0f}%")
    if table is not None:                                    # 종류별 (시간표를 맞췄을 때)
        out("    종류별 (그 항목의 소리 나는 창): " + "  ".join(
            f"{k} ratio 중앙 {v[0]:.2f} / 통과 {v[1] * 100:.0f}%" for k, v in table.items()))
    # 결론
    if off <= 0.03 and iqr.max() <= 0.10:
        out(f"  -> 음원이 존 중심에서 {off * 100:.0f}cm: 가운데에서 난 소리로 잡힙니다.")
    elif iqr.max() > 0.25:
        out(f"  -> 추정 위치가 넓게 흩어집니다 (폭 {iqr.max() * 100:.0f}cm). 가벽 반사가 강하거나 소리가 작습니다. "
            "ratio 분포와 함께 봐야 합니다.")
    else:
        out(f"  -> 음원이 존 중심에서 약 {off * 100:.0f}cm 벗어나 있습니다 (x {med[0] * 100:+.0f}, y {med[1] * 100:+.0f}cm). "
            f"실제로 그 자리에 뒀다면 array_config.json 의 zone.center_m 을 [{med[0]:.2f}, {med[1]:.2f}, {zc[2]:g}] 로 옮기면 "
            "존이 음원 위에 놓입니다." + ("" if off <= zh else " 지금 존(±%.0fcm) 밖입니다." % (zh * 100)))
    out(f"     (마이크가 {layout_text(mics)} 에 놓였다고 보고 계산한 값입니다." + (f" {arr['axes']}." if arr.get("axes") else "") + ")")
    return {"pos": med, "off": off, "ratio_q": q, "win_pass": win_pass}


# ---------------------------------------------------------------- 시간표
def load_timetables():
    """[(이름, 기준 음원 파일, [(시작, 끝, 종류, 원본 이름), ...]), ...]  (재생 목록의 파트들과 시험 묶음)"""
    out = []
    pl = os.path.join(paths.DATA, "rim", "playlist")
    p = os.path.join(pl, "playlist.csv")
    if os.path.exists(p):
        with open(p, encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        for part in sorted({r["part"] for r in rows}):
            wav = os.path.join(pl, part + ".wav")
            if os.path.exists(wav):
                out.append((part, wav, [(float(r["start_s"]), float(r["end_s"]), r["kind"], r["source_file"])
                                        for r in rows if r["part"] == part]))
    tk = os.path.join(paths.DATA, "rim", "testkit")
    p, wav = os.path.join(tk, "00_시간표.csv"), os.path.join(tk, "00_전체_순서대로.wav")
    if os.path.exists(p) and os.path.exists(wav):
        with open(p, encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.reader(fh))[1:]
        out.append(("testkit", wav, [(float(r[0]), float(r[1]), r[2], r[3]) for r in rows if len(r) >= 4]))
    return out


def envelope(x, fs):
    """1채널 신호 -> 20ms 프레임별 대역(300~6000Hz) 파워 (dB)."""
    from scipy.signal import butter, sosfilt
    sos = butter(4, ALIGN_BAND, btype="band", fs=fs, output="sos")
    p = sosfilt(sos, np.asarray(x, dtype=np.float32)).astype(np.float64) ** 2
    nf = int(len(p) / fs / ALIGN_FRAME_S)
    if nf < 2:
        return np.zeros(0)
    edges = np.round(np.arange(nf + 1) * ALIGN_FRAME_S * fs).astype(int)
    e = np.add.reduceat(p, edges[:-1])[:nf] / np.maximum(np.diff(edges), 1)
    return 10.0 * np.log10(e + 1e-20)


def _unit(e):
    hi = np.percentile(e, 95)
    lo = max(np.percentile(e, 10), hi - 40.0)               # 원본 파일의 디지털 무음(-200dB)이 눈금을 잡아먹지 않게
    z = np.clip(e, lo, hi)
    return z - z.mean()


def align(env_rec, env_ref):
    """포락선 상관으로 '기준 음원의 0초가 녹음의 몇 초인가'를 찾는다.
    반환 (초, 점수 -1..1, 그 자리에서 멀리 떨어진 곳의 가장 높은 점수).
    점수는 두 포락선이 겹치는 부분끼리의 정규화 상관이다 (재생 목록의 일부만 녹음해도 점수가 깎이지 않는다).
    겹치는 길이가 짧은 쪽의 ALIGN_MIN_OVERLAP 에 못 미치는 지연은 보지 않는다."""
    from scipy.signal import correlate
    a, b = _unit(env_rec), _unit(env_ref)
    na, nb = len(a), len(b)
    need = max(int(ALIGN_MIN_OVERLAP_S / ALIGN_FRAME_S), int(ALIGN_MIN_OVERLAP * min(na, nb)))
    if min(na, nb) < need:
        return 0.0, 0.0, 0.0
    num = correlate(a, b, mode="full", method="fft")
    lags = np.arange(-(nb - 1), na)                          # 기준의 0번 프레임이 녹음의 lag 번 프레임에 온다
    a0, a1 = np.maximum(lags, 0), np.minimum(lags + nb, na)  # 녹음에서 겹치는 구간
    ca, cb = np.r_[0.0, np.cumsum(a ** 2)], np.r_[0.0, np.cumsum(b ** 2)]
    ea = ca[a1] - ca[a0]
    eb = cb[a1 - lags] - cb[a0 - lags]
    c = np.where(a1 - a0 >= need, num / (np.sqrt(ea * eb) + 1e-12), -np.inf)
    k = int(np.argmax(c))
    # 봉우리가 하나뿐인가: 그 자리에서 ALIGN_SIDE_S 넘게 떨어진 곳의 최댓값. 켜짐/꺼짐 무늬끼리는 아무 데서나
    # 0.5 쯤은 나오므로, 점수만이 아니라 '다른 자리보다 얼마나 높은가'로 맞았는지를 가린다
    far = np.abs(np.arange(len(c)) - k) > int(ALIGN_SIDE_S / ALIGN_FRAME_S)
    side = float(np.max(c[far])) if far.any() and np.isfinite(c[far]).any() else 0.0
    return float(lags[k] * ALIGN_FRAME_S), float(c[k]), max(side, 0.0)


def find_timetable(rec, pol, choice, offset, out):
    """녹음에 맞는 시간표를 찾는다. 반환 (이름, 기준 파일, 항목들, 녹음에서의 시작 시각, 점수) 또는 None."""
    import soundfile as sf
    tables = load_timetables()
    if choice == "none" or not tables:
        if choice != "none":
            out("  재생 목록(data/rim/playlist, data/rim/testkit)이 없어 시간표 채점을 건너뜁니다 (python make_playlist.py).")
        return None
    if choice != "auto":
        tables = [t for t in tables if t[0] == choice]
        if not tables:
            out(f"  시간표 '{choice}' 가 없습니다 (있는 것: {', '.join(t[0] for t in load_timetables())}).")
            return None
    if offset is not None and len(tables) == 1:
        name, wav, items = tables[0]
        return name, wav, items, float(offset), float("nan")
    env_rec = envelope(rec.mono(pol), rec.fs)
    cands = []
    for name, wav, items in tables:
        y, sr = sf.read(wav, dtype="float32", always_2d=True)
        t0, score, side = align(env_rec, envelope(y.mean(axis=1), float(sr)))
        cands.append((score, name, wav, items, t0, side))
    cands.sort(key=lambda c: -c[0])
    score, name, wav, items, t0, side = cands[0]
    others = ", ".join(f"{c[1]} {c[0]:.2f}" for c in cands[1:])
    rival = max([side] + [c[0] for c in cands[1:]])          # 같은 목록의 다른 자리, 다른 목록의 가장 좋은 자리
    if score < ALIGN_MIN_SCORE or score < ALIGN_MIN_RATIO * rival:
        out(f"  녹음과 맞는 재생 목록을 찾지 못했습니다 (가장 높은 맞춤 점수 {name} {score:.2f}, 그다음 {rival:.2f}. "
            f"{ALIGN_MIN_SCORE:g} 이상이고 그다음의 {ALIGN_MIN_RATIO:g}배 이상이어야 맞은 것으로 봅니다).")
        out("  재생 목록을 튼 녹음이면 --playlist 이름 --offset 초 로 직접 알려 주세요 (소리가 너무 작으면 포락선이 묻힙니다).")
        return None
    out(f"  시간표: {name} (맞춤 점수 {score:.2f}, 같은 목록의 다른 자리 {side:.2f}"
        + (f"; 다른 목록 {others}" if others else "") + f"). 재생 시작 = 녹음의 {t0:.2f}초")
    return name, wav, items, t0 if offset is None else float(offset), score


def clean_scores(wav, cfg, dets, out):
    """기준 음원(휴대폰으로 튼 그 파일)을 그대로 제품 경로에 넣은 hop 별 로짓. 반환 (t, {이름: 로짓}, valid)."""
    import soundfile as sf
    y, sr = sf.read(wav, dtype="float32", always_2d=True)
    x = y.mean(axis=1)
    wins = R.hop_windows(len(x), float(sr), cfg.hop_s)
    names = [d.name for d in dets]
    logit = {m: np.full(len(wins), np.nan) for m in names}
    valid = np.zeros(len(wins), bool)
    for i, (t, a0, e) in enumerate(wins):
        y16, ok, _ = R.to_model_window(x[a0:e], float(sr))
        valid[i] = ok
        if ok:
            z = R.score(dets, R.features(y16))
            for m in names:
                logit[m][i] = z[m]
    return np.array([w[0] for w in wins]), logit, valid


def item_result(cfg, rules, t, logit, valid, s, e, zone_ok=None):
    """항목 [s, e](초) 에 걸친 창들만으로 '세션이 열리는가'. 반환 dict 또는 None(걸친 창 없음).
    opened_by: 연 검출기 이름 또는 "", latency: 항목 시작부터 열릴 때까지(초), pmax: {이름: 최대 확률}."""
    idx = np.flatnonzero((t >= s + ITEM_PAD_S - 1e-6) & (t <= e + (WIN_S - ITEM_PAD_S) + 1e-6))
    if len(idx) == 0:
        return None
    g = R.run_gate(cfg, {m: np.nan_to_num(logit[m][idx], nan=-50.0) for m in logit}, hop_s=cfg.hop_s,
                   t0=float(t[idx[0]]), valid=valid[idx], detectors=rules,
                   zone_ok=None if zone_ok is None else zone_ok[idx])
    op = np.flatnonzero(g["opened_now"])
    by = g["names"][int(g["opened_by"][op[0]])] if len(op) else ""
    pmax = {}
    for m in logit:
        z = logit[m][idx][valid[idx]]
        pmax[m] = float(1.0 / (1.0 + np.exp(-np.max(z)))) if len(z) else float("nan")
    return {"opened_by": by, "latency": float(g["t"][op[0]] - s) if len(op) else float("nan"),
            "pmax": pmax, "n": len(idx), "hits": {m: int(g["hits"][m].sum()) for m in g["names"]}}


def score_items(out, rec, res, cfg, dets, tt, clean, loud, quiet_items=False):
    """시간표 항목별 채점. 반환 (종류별 요약, [2] 에 넘길 종류별 존 표)."""
    name, wav, items, t0, _ = tt
    names = res["names"]
    nch = res["band"].shape[1]
    rules = R.make_rules(cfg)
    zcfg = cfg.replace(zone=dataclasses.replace(cfg.zone, enabled=True))
    t = res["t"]
    prod_logit, prod_valid = product_logits(res)
    zone_ok = np.array([None if res["zone_n"][i] == 0 else bool(res["zone_pass"][i] >= cfg.zone.min_frac)
                        for i in range(len(t))], dtype=object)
    cols = ["원본"] + ["제품", "존 적용"] + [f"ch{c}" for c in range(nch)]
    rows, zone_by_kind = [], {}
    for s, e, kind, label in items:
        if kind not in EXPECT:
            continue
        rs, re_ = t0 + s, t0 + e
        if rs < 0 or re_ > rec.dur:
            rows.append({"kind": kind, "label": label, "s": rs, "e": re_, "skip": True})
            continue
        r = {"kind": kind, "label": label, "s": rs, "e": re_, "skip": False, "res": {}}
        r["res"]["원본"] = None if clean is None else item_result(cfg, rules, clean[0], clean[1], clean[2], s, e)
        r["res"]["제품"] = item_result(cfg, rules, t, prod_logit, prod_valid, rs, re_)
        r["res"]["존 적용"] = item_result(zcfg, rules, t, prod_logit, prod_valid, rs, re_, zone_ok)
        for c in range(nch):
            r["res"][f"ch{c}"] = item_result(cfg, rules, t, {m: res["logit"][m][:, c] for m in names},
                                             res["valid"][:, c], rs, re_)
        idx = np.flatnonzero((t >= rs + ITEM_PAD_S - 1e-6) & (t <= re_ + (WIN_S - ITEM_PAD_S) + 1e-6))
        # 그 항목에서 가장 크게 들린 채널의 대역 레벨 (창들의 상위 10%: 방귀처럼 짧은 소리는 중앙값이 무음이다)
        r["band"] = float(np.max(np.percentile(res["band"][idx], 90, axis=0))) if len(idx) else float("nan")
        zi = idx[(res["zone_n"][idx] > 0) & loud[idx]] if len(idx) else idx
        if len(zi):
            zone_by_kind.setdefault(kind, []).append((res["zone_med"][zi], res["zone_pass"][zi]))
        rows.append(r)

    scored = [r for r in rows if not r["skip"]]
    out("")
    out(f"[3] 탐지: 시간표 '{name}' 의 항목 {len(scored)}개 (녹음 밖이라 뺀 항목 {len(rows) - len(scored)}개)")
    out("    항목마다 '그 소리만 따로 났을 때 세션이 열리는가' (여는 규칙만. 유지 시간은 보지 않는다)")
    if not scored:
        return None, None
    if not quiet_items:
        out("    " + lj("녹음 시각", 14) + lj("종류", 18) + rj("대역dBFS", 9) + rj("소변p", 7) + rj("방귀p", 7) + "  "
            + "".join(lj(c, 9 if c in ("원본", "제품", "존 적용") else 5) for c in cols) + " 원본 소리")
        for r in scored:
            pr = r["res"]["제품"]
            cells = ""
            for c in cols:
                x = r["res"][c]
                wide = c in ("원본", "제품", "존 적용")
                txt = "?" if x is None else ((L.ko(x["opened_by"]) if x["opened_by"] else "-") if wide
                                             else ("O" if x["opened_by"] else "-"))
                cells += lj(txt, 9 if wide else 5)
            pu = "--" if pr is None or math.isnan(pr["pmax"].get("urine", float("nan"))) else f"{pr['pmax']['urine']:.2f}"
            pf = "--" if pr is None or math.isnan(pr["pmax"].get("fart", float("nan"))) else f"{pr['pmax']['fart']:.2f}"
            out("    " + lj(f"{r['s']:6.1f}~{r['e']:6.1f}", 14) + lj(r["kind"], 18) + rj(f"{r['band']:.1f}", 9)
                + rj(pu, 7) + rj(pf, 7) + "  " + cells + " " + str(r["label"])[:44])
    # 종류별 요약
    out("")
    out("    " + lj("종류 (기대)", 28) + rj("항목", 5) + "".join(rj(c, 10) for c in cols) + rj("대역 중앙", 11)
        + rj("늦음(초)", 10))
    summary = {}
    kinds = [k for k in KIND_ORDER if any(r["kind"] == k for r in scored)]
    for k in kinds:
        rk = [r for r in scored if r["kind"] == k]
        cnt = {}
        for c in cols:
            got = [r["res"][c] for r in rk if r["res"][c] is not None]
            cnt[c] = (sum(1 for x in got if x["opened_by"]), len(got))
        lat = [r["res"]["제품"]["latency"] for r in rk if r["res"]["제품"] and r["res"]["제품"]["opened_by"]]
        summary[k] = {"n": len(rk), "cnt": cnt, "band": float(np.nanmedian([r["band"] for r in rk]))}
        out("    " + lj(f"{k} ({'열려야 함' if EXPECT[k] else '안 열려야 함'})", 28) + rj(len(rk), 5)
            + "".join(rj("--" if cnt[c][1] == 0 else f"{cnt[c][0]}/{cnt[c][1]}", 10) for c in cols)
            + rj(f"{summary[k]['band']:.1f}", 11) + rj("--" if not lat else f"{np.median(lat):.1f}", 10))
    out("    원본 = 휴대폰으로 튼 그 파일을 그대로 넣었을 때 / 제품 = 이 녹음의 가장 큰 채널 / 존 적용 = 존 게이트를 켰을 때 / "
        "ch = 그 채널만 썼을 때")
    table = {k: (float(np.median(np.concatenate([a for a, _ in v]))),
                 float(np.mean(np.concatenate([b for _, b in v]) >= cfg.zone.min_frac)))
             for k, v in zone_by_kind.items() if k in ("소변", "방귀", "화장실", "소변 아님", "걷는 소리", "웅성거리는 실내")}
    return summary, table


def print_sessions(out, res, cfg):
    """녹음 전체에 게이트를 그대로 돌린 결과 (실시간 데모가 이 녹음을 들었다면)."""
    names, t = res["names"], res["t"]
    on = res["gate_on"]
    out("")
    out(f"[4] 녹음 전체에 제품 게이트를 그대로 돌린 결과 (유지 {cfg.hangover_s:g}초, 최소 세션 {cfg.min_session_s:g}초, "
        f"존 게이트 {'켬' if cfg.zone.enabled else '끔'})")
    logit, valid = product_logits(res)
    for d in res["dets"]:
        z = logit[d.name]
        hit = int(np.sum(valid & (np.nan_to_num(z, nan=-np.inf) >= d.thr_logit)))
        out(f"  [{L.ko(d.name)}] 임계를 넘은 창 {hit}개 / 무음이 아닌 창 {int(valid.sum())}개")
    cnt = np.bincount(res["loud_ch"], minlength=res["band"].shape[1])
    out("  가장 큰 채널로 뽑힌 횟수: " + ", ".join(f"{jack(c)} {cnt[c]}" for c in range(len(cnt))))
    starts = np.flatnonzero(on & ~np.r_[False, on[:-1]])
    sess = []
    for s in starts:
        e = s
        while e + 1 < len(on) and on[e + 1]:
            e += 1
        sess.append(f"{t[s]:.1f}~{t[e]:.1f}초({L.ko(res['gate_by'][s])})")
    frac = float(on.mean()) if len(on) else 0.0
    out(f"  게이트 켜짐 {len(starts)}회, 켜져 있던 시간 {frac * 100:.0f}%" + ("" if not sess else ": " + ", ".join(sess)))


def write_csv(path, res):
    names = res["names"]
    nh, nch = res["band"].shape
    logit, valid = product_logits(res)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["t"] + [f"band_ch{c}_db" for c in range(nch)] + [f"hum120_ch{c}_db" for c in range(nch)]
                   + [f"pulse_ch{c}_per_s" for c in range(nch)]
                   + [f"{m}_prob_ch{c}" for m in names for c in range(nch)]
                   + ["loudest_ch"] + [f"{m}_prob" for m in names]
                   + ["gate_on", "opened_by", "zone_ratio", "zone_pass", "pos_x_cm", "pos_y_cm"])
        k120 = HUM_HZ.index(120.0)

        def pr(z):
            return "" if not np.isfinite(z) else f"{1.0 / (1.0 + math.exp(-float(z))):.4f}"

        def num(v, fmt="{:.2f}"):
            return "" if not np.isfinite(v) else fmt.format(float(v))
        for i in range(nh):
            w.writerow([f"{res['t'][i]:.2f}"] + [f"{v:.1f}" for v in res["band"][i]]
                       + [f"{v:.1f}" for v in res["hum"][i, :, k120]] + [f"{v:.0f}" for v in res["pulse"][i]]
                       + [pr(res["logit"][m][i, c]) for m in names for c in range(nch)]
                       + [int(res["loud_ch"][i])] + [pr(logit[m][i]) for m in names]
                       + [int(res["gate_on"][i]), res["gate_by"][i], num(res["zone_med"][i], "{:.3f}"),
                          num(res["zone_pass"][i]), num(res["pos"][i, 0] * 100, "{:.1f}"),
                          num(res["pos"][i, 1] * 100, "{:.1f}")])


# ---------------------------------------------------------------- 분석 한 번
def analyse_file(a, cfg, dets, arr, out):
    try:
        rec = Recording(a.wav, a.rate)
    except Exception as e:
        out(f"녹음을 읽을 수 없습니다: {type(e).__name__}: {e}")
        return 2
    if rec.nch != L.NCH:
        out(f"{a.wav}: 채널이 {rec.nch}개입니다. 4채널 어레이 녹음이 필요합니다 (마이크 하나는 mic_check.py).")
        return 2
    mics, zone = arr["mics"], arr["zone"]
    side = float(np.linalg.norm(mics[1] - mics[0]))
    out("=" * 110)
    out(f"녹음: {os.path.basename(a.wav)}  {rec.nch}채널, {rec.dur:.1f}초")
    if rec.fixed:
        out(f"[참고] 끝이 잘린 프레임 {rec.fixed}개 (한 채널 = 0x5AA5, 2026-11-16 전 수신 프로그램의 문제) 를 앞 프레임 값으로 바꿔 분석합니다")
    for line in L.file_rate_notes(rec.fs, rec.header_fs, arr["fs"], rec.nch):
        out(line)
    out(f"배치: 한 변 {side:.2f}m 정사각, {layout_text(mics)} cm" + (f" ({arr['axes']})" if arr.get("axes") else "") + ". "
        f"존 중심 ({zone['center'][0] * 100:+.0f}, {zone['center'][1] * 100:+.0f})cm, 마이크보다 "
        f"{zone['center'][2] * 100:.0f}cm 위, ±{zone['half'] * 100:.0f}cm")
    out(R.describe(cfg, dets))
    out("=" * 110)
    if rec.dur < 3.0:
        out("녹음이 3초보다 짧아 분석하지 않습니다.")
        return 1

    signs, pol_by, pol_n = detect_polarity(rec, arr)
    pol = arr["polarity"] * (np.where(signs < 0, -1.0, 1.0) if signs is not None else 1.0)
    out(f"분석 중 (창 {len(R.hop_windows(rec.n, rec.fs, cfg.hop_s))}개, 채널마다 판정) ...")
    res = scan(rec, cfg, dets, arr, pol, say=lambda s: print(s, flush=True))
    res["dets"] = dets
    run_product_gate(res, cfg, dets)

    rows, quiet, loud, sound = circuit(res, signs)
    out("")
    print_circuit(out, rows, signs, pol_by, pol_n, arr, sound)

    # 시간표 (있으면)
    out("")
    out("시간표 맞추기")
    tt = find_timetable(rec, pol, a.playlist, a.offset, out) if sound or a.offset is not None else None
    if tt is None and not sound and a.offset is None:
        out("  소리가 없는 녹음이라 건너뜁니다.")
    clean = None
    if tt is not None and not a.no_clean:
        print("  원본 파일 채점 중 ...", flush=True)
        clean = clean_scores(tt[1], cfg, dets, out)
    summary = table = None
    buf = Report()                                           # [3] 은 [2] 뒤에 찍는다 ([2] 가 종류별 존 표를 쓴다)
    buf_print = lambda s="": buf.lines.append(str(s))
    if tt is not None:
        summary, table = score_items(buf_print, rec, res, cfg, dets, tt, clean, loud, quiet_items=a.quiet)
    tdoa = print_tdoa(out, res, loud, cfg, arr, table, rows)
    for line in buf.lines:
        out(line)
    print_sessions(out, res, cfg)

    # 한눈에
    out("")
    out("=" * 110)
    out("한눈에")
    bad = [f"{jack(c)} {', '.join(r['flags'])}" for c, r in enumerate(rows) if r["flags"]]
    out("  회로: " + ("네 채널 모두 통과" if not bad else "확인 필요 - " + " / ".join(bad)))
    if tdoa is not None:
        out(f"  TDOA: 추정 위치 ({tdoa['pos'][0] * 100:+.0f}, {tdoa['pos'][1] * 100:+.0f})cm (존 중심에서 {tdoa['off'] * 100:.0f}cm), "
            f"ratio 중앙 {tdoa['ratio_q'][2]:.2f}, 지금 기준으로 통과하는 창 {tdoa['win_pass'] * 100:.0f}%")
    if summary:
        parts = []
        for k, v in summary.items():
            c, o = v["cnt"]["제품"], v["cnt"]["원본"]
            parts.append(f"{k} {c[0]}/{c[1]}" + ("" if o[1] == 0 else f" (원본 {o[0]}/{o[1]})"))
        out("  탐지 (세션이 열린 항목 수): " + ", ".join(parts))
        out("        소변 / 방귀는 많을수록, 나머지는 적을수록 좋다. 원본보다 많이 떨어지면 소리 크기(대역 dBFS)와 잡음 바닥부터 볼 것.")
    out("=" * 110)
    base = os.path.splitext(a.wav)[0]
    try:
        write_csv(base + ".check.csv", res)
        out.save(base + ".check.txt")
        print(f"저장: {base}.check.txt (이 글), {base}.check.csv (0.5초마다의 값)")
    except OSError as e:
        print(f"[저장 실패] {type(e).__name__}: {e}")
    return 0


# ---------------------------------------------------------------- 보드에서 받기
def connect_board(a, arr, wav_path=None):
    """보드에 연결해 수신율을 잰다. wav_path 를 주면 받은 원본(이득 보정 전 int16)을 그 WAV 로 남긴다.
    반환 (입력원, 기록기 또는 None, 샘플레이트). 12초 안에 데이터가 오지 않으면 None."""
    nominal = float(arr["fs"])
    src = L.Reader(a.port, a.baud, np.ones(L.NCH, dtype=np.float32), nominal)       # 원본 그대로 받는다
    rec = None
    if wav_path:
        rec = L.Recorder(wav_path)
        src.recorder = rec
    src.start()
    print(f"보드 {a.port} 에 연결해 수신율을 잽니다 (약 {L.RATE_SETTLE_S + L.RATE_SPAN_S:.1f}초)...")
    t_wait = time.monotonic()
    while src.rate[0] == "measuring" and time.monotonic() - t_wait < 12.0:
        time.sleep(0.1)
    status, fs, meas = src.rate
    L.OUT.drain(0.5)
    if status == "measuring":
        src.close()
        if rec is not None:
            rec.close()
        print(f"12초 동안 데이터를 받지 못했습니다. 포트({a.port})를 확인하고, 보드의 리셋 버튼을 누른 뒤 "
              f"다시 실행하세요. {src.error or ''}")
        return None
    if fs is None:
        print(f"[주의] 수신율 {meas:,.0f} 프레임/초가 설정({nominal:,.0f})과 맞지 않습니다. 위 안내와 달리 이 도구는 "
              f"잰 값으로 처리합니다" + (" (WAV 머리말도 이 값)." if wav_path else "."))
        fs = float(meas)
    return src, rec, float(fs)


def record(a, cfg, dets, arr):
    """보드에서 받아 WAV 로 남기면서 0.5초마다 한 줄씩 보여 준다. 반환: 저장한 WAV 경로 또는 None."""
    base = M.free_base(a.name or time.strftime("array_check_%Y%m%d_%H%M%S"))
    got = connect_board(a, arr, base + ".wav")
    if got is None:
        return None
    src, rec, fs = got
    print(f"수신 {fs:,.0f}Hz. 기록: {base}.wav   (재생이 끝나면 Ctrl+C)")
    engine = R.DecisionEngine(cfg, dets, mics=arr["mics"], zone=arr["zone"])
    names = [d.name for d in dets]
    pol = arr["polarity"].astype(np.float32)[:, None]
    gains = arr["gains"][:, None]
    n = int(round(fs))
    head = (f"{'t(초)':>6s} | 대역 dBFS " + " ".join(f"{'J' + str(c + 1):>6s}" for c in range(L.NCH)) + " | "
            + " ".join(f"{L.ko(m):>4s} " for m in names) + "| 게이트      | 위치 (cm)       ratio")
    print(head)
    t0 = time.monotonic()
    next_t, last_rx, k = t0 + cfg.hop_s, src.rx, 0
    try:
        while True:
            time.sleep(max(0.0, next_t - time.monotonic()))
            t = next_t - t0
            next_t += cfg.hop_s
            if a.seconds and t > a.seconds:
                break
            w = src.ring.latest(n)
            if w is None:
                continue
            if src.rx == last_rx:                            # 새 샘플이 안 왔다: 같은 창을 다시 판정하지 않는다
                engine.step_audio(None, fs, t)
                print(f"{t:6.1f} | 입력 없음 (보드 연결 확인)")
                continue
            last_rx = src.rx
            d = engine.step_audio(w * gains, fs, t)
            if a.quiet:
                continue
            band = [chan_stats(w[c], fs)["band"] for c in range(L.NCH)]
            ps = []
            for m in names:
                z = d.logits.get(m) if d.logits else None
                ps.append(f"{'--':>5s} " if z is None else f"{1.0 / (1.0 + math.exp(-z)):5.2f}{'*' if d.hits.get(m) else ' '}")
            gate = lj(f"켜짐({L.ko(d.opened_by)})" if d.on else "꺼짐", 11)
            loc = ""
            if d.valid:
                zm = R.zone_metrics(w * pol, fs, arr["mics"], arr["zone"])
                if len(zm["ratio"]):
                    xy = np.median(zm["est_xy"], axis=0) * 100
                    loc = f"({xy[0]:+5.1f}, {xy[1]:+5.1f})  {np.median(zm['ratio']):.2f}"
            if k % 40 == 0 and k:
                print(head)
            k += 1
            print(f"{t:6.1f} |           " + " ".join(f"{b:6.1f}" for b in band) + " | " + " ".join(ps)
                  + f"| {gate} | {loc}", flush=True)
    except KeyboardInterrupt:
        print("\n중단 (Ctrl+C)")
    finally:
        src.close()
        L.OUT.drain(1.0)
        rec.close()
    if rec.error:
        print(f"[기록] WAV 저장 오류: {rec.error}")
        return None
    if not os.path.exists(base + ".wav"):
        print("[기록] 수신율이 정해지기 전에 끝나 WAV 를 저장하지 못했습니다.")
        return None
    loss_report(src)
    print(f"기록 저장: {base}.wav")
    print(RESET_NOTE)
    return base + ".wav"


LOSS_WARN = 0.005                        # 받는 동안 잃은 프레임이 이 비율을 넘으면 경고 (기록에 구멍이 난다)


def loss_frac(src):
    """받는 동안 잃은 프레임의 비율 (seq 가 건너뛴 수 / 보드가 보낸 수)."""
    lost, rx = int(getattr(src, "lost", 0)), int(getattr(src, "rx", 0))
    return lost / max(1, rx + lost)


def loss_report(src):
    """받기를 끝낸 뒤 찍는 손실 줄. 손실이 크면 기록을 탐지 채점에 쓸 수 없다는 경고를 붙인다."""
    frac = loss_frac(src)
    print(f"손실 프레임 {src.lost}개 ({frac:.2%}. 그중 보드가 끝을 덜 보내 버린 프레임 {getattr(src, 'corrupt', 0)}개).")
    if frac > LOSS_WARN:
        print("!" * 100)
        print(f"[주의] 받는 동안 프레임의 {frac:.1%} 를 잃었습니다. 이 기록은 소리가 중간중간 빠져 있어 시간표 맞추기와 탐지 채점에")
        print("       쓸 수 없습니다 (채널별 레벨 / 험 / 펄스는 볼 수 있습니다). PC 가 받는 속도가 보드를 못 따라간 것입니다:")
        print("       다른 프로그램을 닫고, 그래프 화면 없이 (--gui 를 빼고 --quiet 를 붙여) 다시 받으세요.")
        print("!" * 100)
    return frac


RESET_NOTE = ("[알림] 이 보드는 PC 가 포트를 닫으면 스트림이 멈춥니다 (2026-11-13 확인). "
              "다음에 받기 전에 보드의 리셋 버튼을 한 번 눌러 주세요.")
MON_WIN_S = 0.5                          # --monitor: 한 줄이 보는 길이
MON_IDLE_SPAN = 8                        # 0.5초 동안 값이 이 칸 수 안에서만 움직이면 '신호 없음'. 빈 입력은 -1~0 (가끔 -2~1),
                                         # 회로가 살아 있으면 조용할 때의 잡음만으로도 수십 칸은 움직인다


def monitor(a, arr):
    """판정 없이 채널별 신호 크기만 0.5초마다 보여 준다 (회로 / 배선을 만지면서 보는 용도).
    값 범위는 보드가 보낸 16비트 정수 그대로다. 입력에 아무것도 오지 않으면 -1~0 (-96.3 dBFS) 에 붙어 있다.
    화면에 찍은 값은 data/rim/<이름>.csv 에 늘 남긴다 (이름을 안 주면 monitor_날짜_시각). --name 을 주면
    4채널 원본 WAV 도 같이 남긴다 (나중에 어떤 소리 / 잡음이었는지 다시 볼 수 있다)."""
    base = M.free_base(a.name or time.strftime("monitor_%Y%m%d_%H%M%S"))
    got = connect_board(a, arr, base + ".wav" if a.name else None)
    if got is None:
        return 1
    src, rec, fs = got
    log_fh = open(base + ".csv", "w", newline="", encoding="utf-8-sig")
    log = csv.writer(log_fh)
    log.writerow(["t"] + [f"J{c + 1}_{k}" for c in range(L.NCH) for k in ("dbfs", "min", "max", "signal")])
    n = int(round(fs * MON_WIN_S))
    print(f"채널별 신호 크기 (Ctrl+C 로 끝).  로그: {base}.csv" + (f",  원본: {base}.wav" if rec else ""))
    print(f"  빈 입력 = -96.3 dBFS, 값 -1~0.   소리가 들어오면 dBFS 가 올라가고 값 범위가 넓어집니다.   목표: 소리 날 때 {TARGET_DB:g} dBFS 이상")
    head = rj("t(초)", 6) + " |" + "|".join(" " + rj(f"J{c + 1} dBFS", 8) + " " + rj("값 범위", 14) + " " + " " * 10
                                            for c in range(L.NCH))
    print(head)
    t0 = time.monotonic()
    next_t, last_rx, k = t0 + MON_WIN_S, src.rx, 0
    seen = np.zeros(L.NCH, bool)
    try:
        while True:
            time.sleep(max(0.0, next_t - time.monotonic()))
            t = next_t - t0
            next_t += MON_WIN_S
            if a.seconds and t > a.seconds:
                break
            w = src.ring.latest(n)
            if w is None:
                continue
            if src.rx == last_rx:
                print(f"{t:6.1f} | 입력 없음 (보드가 멈췄습니다: 리셋 버튼을 누르세요)")
                log.writerow([f"{t:.1f}"] + [""] * (4 * L.NCH))
                continue
            last_rx = src.rx
            cells, row = [], [f"{t:.1f}"]
            for c in range(L.NCH):
                v = np.round(w[c].astype(np.float64) * 32768.0)
                lo, hi = int(v.min()), int(v.max())
                level = db(np.std(v) / 32768.0)
                live = hi - lo > MON_IDLE_SPAN
                seen[c] |= live
                bar = "#" * int(min(10, max(0.0, (level + 96.0) / 6.0))) if live else "신호 없음"
                cells.append(f" {level:8.1f} {f'{lo}~{hi}':>14s} {lj(bar, 10)}")
                row += [f"{level:.1f}", lo, hi, int(live)]
            log.writerow(row)
            log_fh.flush()                                   # 중간에 꺼져도 그때까지의 줄은 남는다
            if k % 30 == 0 and k:
                print(head)
            k += 1
            print(f"{t:6.1f} |" + "|".join(cells), flush=True)
    except KeyboardInterrupt:
        print("\n중단 (Ctrl+C)")
    finally:
        src.close()
        L.OUT.drain(1.0)
        log_fh.close()
        if rec is not None:
            rec.close()
    if rec is not None and rec.error:
        print(f"[기록] WAV 저장 오류: {rec.error}")
    print("신호가 한 번이라도 들어온 채널: " + (", ".join(jack(c) for c in range(L.NCH) if seen[c]) or "없음")
          + "   /   끝까지 빈 입력이던 채널: " + (", ".join(jack(c) for c in range(L.NCH) if not seen[c]) or "없음"))
    print(f"로그 저장: {base}.csv" + (f",  원본 저장: {base}.wav" if rec is not None and not rec.error else ""))
    print(RESET_NOTE)
    return 0


# ---------------------------------------------------------------- 그래프 화면 (--gui)
GUI_HIST_S = 60.0          # 레벨 / 확률 추이에 보이는 시간 (초)
GUI_WAVE_S = 2.0           # 파형에 보이는 시간 (초)
GUI_MIN_SPAN = 16          # 파형 세로축의 최소 폭 (값 칸). 빈 입력(-1~0)이 화면 가득 출렁여 보이지 않게
GUI_SPEC_SMOOTH = 0.6      # 스펙트럼 표시의 지수 평균 (1 = 평균 안 함)
EMPTY_BAND_DB = -102.0     # 입력에 아무것도 오지 않을 때(값 0 / -1)의 대역 레벨 (2026-11-13 quick_quiet: -101 ~ -102)
HUM_OVER_BAND_DB = -6.0    # 한 창에서 험(60/120/180Hz 중 큰 것)이 대역 레벨 - 6dB 보다 크면 '험'
COH_MIN = 0.16             # 쌍의 PHAT 상관 봉우리 (두 채널이 완전히 같은 소리 = 1). 이보다 작으면 그 쌍의 지연은 버린다
                           # (백색 잡음뿐이면 max(봉우리, 음의 봉우리) 0.08 안팎, 상위 1% 0.11, 최대 0.14: 4096 샘플, 창 없음,
                           #  쌍마다 마이크 거리로 정한 지연 범위. 2026-11-16 재측정. 새 회로의 조용한 녹음에서 다시 재 볼 것)
RESID_MAX_S = 1.5e-4       # 도착 시각 최소제곱에서 이보다 잔차가 큰 쌍은 (채널이 계속 이어져 있으면) 빼고 다시 푼다
FLIP_MIN = 0.3             # 음의 봉우리가 이보다 크고 양의 봉우리보다도 크면 그 쌍은 '극성 반대'로 센다
FLIP_MIN_EVENTS = 3        # 요약: 쌍마다 (양 / 음으로 뚜렷한) 소리 사건이 이만큼은 있어야 극성을 판단한다.
                           # 음인 비율이 POL_FRAC(0.6) 이상인 쌍 = 반대. 반대인 쌍들에 공통으로 든 채널 하나 = 의심
GUI_SPEC_SEG = 8192        # 스펙트럼 표시: 이 길이로 잘라 평균 (52kHz 에서 6.4Hz 간격. 60/120/180Hz 는 갈라진다)
FIRST_TIE_S = 1e-4         # 가장 이른 채널과 이 안(경로 차 3.4cm)에 받은 채널은 '동시'로 묶는다 (변기 커버 자리면 J1/J4 동시)
POS_RMS_MAX_S = 2.5e-4     # 위치에서 계산한 도착 차이와 잰 도착 차이가 이보다 (RMS) 어긋나면 위치를 보이지 않는다
TIE_S = 5e-5              # 채널 사이 도착 차이가 모두 이보다 작으면 (경로 차 1.7cm) '동시'로 본다
EMPTY_SUB_S, EMPTY_SUB_SPAN = 0.1, 3   # 1초 창 안에 0.1초 넘게 값이 -1~0 (빈 입력)인 구간이 있으면 그 창은 바닥에 쓰지 않는다
EVENT_HOLD_S = 10.0        # '최근 소리' (가장 큼 / 먼저 도착 / 위치) 를 화면에 남겨 두는 시간
TRAIL_N = 12               # 평면도에 남기는 지난 위치 점 수
GUI_SPEC_PTS = 400         # 스펙트럼은 로그 간격 이만큼의 칸으로 줄여 그린다 (칸마다 최댓값: 험 같은 순음이 남는다)
GUI_SLOW_TICK_S = 0.14     # 0.1초 타이머가 이보다 늦게 돌면 화면 그리기가 밀리는 것: 파형을 덜 자주 그린다
GUI_LAG_WARN_S = 0.5       # 드라이버 버퍼에 이만큼(초) 넘게 쌓이면 화면에 표시한다
GUI_WAVE_PTS = 1500        # 파형은 채널마다 이만큼의 (최소, 최대) 쌍으로 줄여 그린다 (2초 = 10만 점을 그대로 그리면 화면이
                           # 수신 스레드를 굶긴다)
GUI_MAX_ERR = 20           # 화면 갱신 오류가 이만큼 쌓이면 창을 닫는다 (기록은 정상적으로 닫힌다)


def spectrum_avg_db(x, fs, seg=GUI_SPEC_SEG):
    """화면용 스펙트럼: seg 길이로 잘라 절반씩 겹쳐 평균한 빈별 평균제곱 (dBFS). 0Hz 는 뺀다 (로그 축).
    1초 창 그대로(1Hz 간격)는 네 채널을 겹치면 읽을 수 없을 만큼 들쭉날쭉하다. 순음(험)은 빈 하나에 그대로 남는다."""
    from scipy.signal import welch
    x = np.asarray(x, dtype=np.float64)
    f, p = welch(x - x.mean(), fs=fs, window="hann", nperseg=min(seg, len(x)), scaling="spectrum")
    return f[1:], 10.0 * np.log10(p[1:] + 1e-20)


def wave_envelope(y, m=GUI_WAVE_PTS):
    """긴 파형을 화면용으로 줄인다: m 칸으로 나눠 칸마다 (최소, 최대). 반환 (칸 시작 위치 x2, 값) 길이 2m."""
    n = len(y)
    k = n // m
    if k <= 1:
        return np.arange(n), np.asarray(y, dtype=np.float64)
    yy = np.asarray(y[:k * m], dtype=np.float64).reshape(m, k)
    out = np.empty(2 * m)
    out[0::2], out[1::2] = yy.min(axis=1), yy.max(axis=1)
    return np.repeat(np.arange(m) * k, 2), out


def spectrum_log_bins(f, s_db, m=GUI_SPEC_PTS):
    """스펙트럼을 로그 간격 m 칸으로 줄인다 (칸마다 최댓값). 수천 점을 그대로 그리면 느리다."""
    if len(f) <= m:
        return f, s_db
    edges = np.geomspace(f[0], f[-1], m + 1)
    idx = np.clip(np.searchsorted(edges, f, side="right") - 1, 0, m - 1)
    out = np.full(m, -np.inf)
    np.maximum.at(out, idx, s_db)
    keep = np.isfinite(out)                                  # 낮은 주파수 쪽은 칸이 빈 곳이 있다
    return np.sqrt(edges[:-1] * edges[1:])[keep], out[keep]


def channel_flags(s, span, quiet):
    """채널 하나, 창 하나의 상태 글. s: chan_stats 결과, span: 값 범위(칸 수), quiet: 그 채널이 조용한 창인가."""
    if span <= MON_IDLE_SPAN:
        return ["신호 없음"]
    f = []
    if s["clip"]:
        f.append("잘림")
    if max(s["hum"]) > s["band"] + HUM_OVER_BAND_DB:
        f.append("험")
    if quiet and s["pulse"] > PULSE_MAX_PER_S:
        f.append("펄스")
    if s["band"] >= TARGET_DB:
        f.append("목표 도달")
    return f or ["정상"]


def arrival_times(block, fs, chans, mics, band=BAND, up=4):
    """채널 사이 도착 시각 차이. 쌍마다 GCC-PHAT 지연(= t_i - t_j)을 구해 최소제곱으로 묶는다.
    block: (채널, 샘플) 짧은 구간 (설정의 극성을 곱한 신호), chans: 쓸 채널 목록, mics: (채널, 3) 마이크 위치 (m).
    - 창(Hann)을 곱하지 않는다: loudest_block 은 에너지로 구간을 고르므로 박수의 시작이 구간 앞쪽에 오기 쉽고,
      창을 곱하면 직접음이 깎여 반사음에 맞춰진다 (2026-11-16 리뷰). SrpMap 의 gcc_phat 도 창이 없다.
    - 쌍마다 그 두 마이크 거리로 정해지는 지연까지만 본다 (거리 / 음속 x LOC_TAU_MARGIN).
    - 양 / 음 어느 쪽이든 더 큰 봉우리로 지연을 잰다: 극성이 뒤집힌 채널도 도착 시각은 남는다 (반대 여부는 따로 표시).
    - 최소제곱에서 잔차가 RESID_MAX_S 를 넘는 쌍은 (채널들이 계속 이어져 있는 한) 하나씩 빼고 다시 푼다.
    - 푼 결과가 물리적으로 불가능하면 (어떤 쌍의 차이가 두 마이크 거리 / 음속 x LOC_TAU_MARGIN 보다 크면) 버린다.
    반환 (t, pairs)
      t     : (채널 수,) 도착 시각 (초). 가장 먼저 받은 채널 = 0, 구하지 못한 채널 = NaN
      pairs : {(i, j): (지연 초 (양수면 i 가 늦게 받았다), 봉우리, 음의 봉우리)}. 봉우리는 두 채널이 완전히
              같은 소리면 1, 잡음뿐이면 0.08 안팎 (0.15 를 넘지 않는다). 음의 봉우리가 크면 두 채널의 극성이 반대다."""
    block = np.asarray(block, dtype=np.float64)
    mics = np.asarray(mics, dtype=float)
    nch, m = block.shape
    t = np.full(nch, np.nan)
    pairs = {}
    chans = sorted(int(c) for c in chans)
    if len(chans) < 2 or m < 16:
        return t, pairs
    nfft = 1
    while nfft < 2 * m:
        nfft <<= 1
    x = block - block.mean(axis=1, keepdims=True)
    X = np.fft.rfft(x, n=nfft, axis=1)
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    mask = ((f >= band[0]) & (f <= band[1])).astype(np.float64)
    big = nfft * up
    full = 2.0 * float(mask.sum()) / big                     # 두 채널이 완전히 같을 때 지연 0 에서의 값

    def limit(i, j):                                         # 이 쌍이 가질 수 있는 가장 큰 지연 (초)
        return float(np.linalg.norm(mics[i] - mics[j])) / L.C * L.LOC_TAU_MARGIN

    rows = []
    for k, i in enumerate(chans):
        for j in chans[k + 1:]:
            r = X[i] * np.conj(X[j])
            r = r / (np.abs(r) + 1e-12) * mask
            cc = np.fft.irfft(r, n=big)
            lmax = min(max(1, int(math.ceil(limit(i, j) * fs * up))), big // 2 - 1)
            cc = np.concatenate([cc[-lmax:], cc[:lmax + 1]])            # 지연 -lmax .. +lmax
            b = int(np.argmax(np.abs(cc)))
            lag = (b - lmax) / (fs * up)
            pk, ng = float(cc.max() / full), float(-cc.min() / full)
            pairs[(i, j)] = (lag, pk, ng)
            if max(pk, ng) >= COH_MIN:
                rows.append((i, j, lag, max(pk, ng)))
    if not rows:
        return t, pairs

    def components(rs):
        parent = list(range(nch))

        def root(c):
            while parent[c] != c:
                parent[c] = parent[parent[c]]
                c = parent[c]
            return c

        for i, j, *_ in rs:
            parent[root(i)] = root(j)
        groups = {}
        for i, j, *_ in rs:
            groups.setdefault(root(i), set()).update((i, j))
        return list(groups.values())

    # 받아들인 쌍으로 이어진 채널 묶음 가운데 가장 큰 것만 푼다 (이어지지 않은 채널끼리는 시각을 비교할 수 없다)
    comp = sorted(max(components(rows), key=len))
    idx = {c: k for k, c in enumerate(comp)}
    rows = [rw for rw in rows if rw[0] in idx and rw[1] in idx]

    def solve(rs):
        A = [np.ones(len(comp))]                             # 기준: 평균 0 (뒤에서 가장 이른 값을 0 으로 옮긴다)
        rhs = [0.0]
        for i, j, lag, _ in rs:
            r = np.zeros(len(comp))
            r[idx[i]], r[idx[j]] = 1.0, -1.0
            A.append(r)
            rhs.append(lag)
        return np.linalg.lstsq(np.array(A), np.array(rhs), rcond=None)[0]

    sol = solve(rows)
    while True:
        # 잔차 / 봉우리 가 큰 쌍부터 빼 본다 (잔차가 같으면 약한 쌍부터). 가장 큰 값이 둘째와 같으면 (고리 하나 등)
        # 어느 쌍이 틀렸는지 알 수 없으므로 빼지 않는다. 빼면 채널 묶음이 끊기는 쌍도 빼지 않는다
        res = [abs((sol[idx[i]] - sol[idx[j]]) - lag) for i, j, lag, _ in rows]
        key = [r_ / max(rw[3], 1e-6) for r_, rw in zip(res, rows)]
        order = [int(k) for k in np.argsort(key, kind="stable")[::-1]]
        dropped = False
        for q, k in enumerate(order):
            if res[k] <= RESID_MAX_S:
                continue
            if q == 0 and len(order) > 1 and key[order[1]] * 1.01 >= key[k]:
                break
            rest = rows[:k] + rows[k + 1:]
            cs = components(rest)
            if len(cs) == 1 and cs[0] == set(comp):
                rows, sol, dropped = rest, solve(rest), True
                break
        if not dropped:
            break
    for a_ in range(len(comp)):                              # 물리적으로 불가능한 답이면 보여 주지 않는다
        for b_ in range(a_ + 1, len(comp)):
            if abs(sol[a_] - sol[b_]) > limit(comp[a_], comp[b_]):
                return t, pairs
    sol = sol - sol.min()
    for c, k in idx.items():
        t[c] = sol[k]
    return t, pairs


class ArrivalLocator:
    """잰 도착 시각 차이에 가장 잘 맞는 자리를 격자에서 찾는다 (높이가 다른 평면 여러 장).
    2026-11-17 실제 부스 기록(map_check_2): 가벽 반사가 강해 PHAT 상관 봉우리가 0.15~0.3 으로 약하고 음 / 양 봉우리가
    비슷하다. 그 조건에서 SRP 지도(여섯 쌍의 상관을 그대로 더한 것)는 엉뚱한 모서리를 자주 찍었고, 쌍마다 봉우리를 골라
    최소제곱으로 묶은 도착 시각 차이는 손뼉 친 마이크를 맞게 가리켰다. 그래서 화면의 위치는 도착 시각 차이에서 구한다.
    또 마이크는 바닥에 있고 음원 자리(변기 커버)는 45cm 위라, 바닥 마이크 옆 손뼉은 바닥 높이 평면에서 찾아야 맞는다:
    두 평면에서 찾아 더 잘 맞는 쪽을 쓴다 (비슷하면 앞에 준 높이 = 존 높이)."""

    def __init__(self, mics, heights=(0.0,), step=0.01, margin=1.1):
        self.mics = np.asarray(mics, dtype=float)
        half = float(np.max(np.abs(self.mics[:, :2]))) * margin
        g = np.arange(-half, half + step / 2, step)
        xy = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
        self.planes = []
        for z in dict.fromkeys(float(h) for h in heights):                   # 같은 높이는 한 번만
            pts = np.hstack([xy, np.full((len(xy), 1), z)])
            d = np.linalg.norm(pts[:, None, :] - self.mics[None, :, :], axis=2) / L.C
            self.planes.append((z, pts, d))

    def locate(self, t):
        """t: (채널,) 도착 시각 (초, 못 구한 채널은 NaN). 반환 (x, y, z, 어긋남 RMS 초) 또는 None (세 채널 미만)."""
        t = np.asarray(t, dtype=float)
        sel = np.flatnonzero(np.isfinite(t))
        if len(sel) < 3:
            return None
        b = t[sel] - t[sel].mean()
        best = None
        for z, pts, d in self.planes:
            a_ = d[:, sel] - d[:, sel].mean(axis=1, keepdims=True)
            cost = ((a_ - b) ** 2).sum(axis=1)
            k = int(np.argmin(cost))
            rms = math.sqrt(float(cost[k]) / len(sel))
            if best is None or rms < best[3] - 1e-6:                         # 뒤 평면은 뚜렷이 나을 때만
                best = (float(pts[k, 0]), float(pts[k, 1]), z, rms)
        return best


_LOCATORS = {}


def locator_for(srp):
    """SrpMap 과 같은 마이크 / 높이로 ArrivalLocator 를 만든다 (한 번만)."""
    key = id(srp)
    if key not in _LOCATORS:
        _LOCATORS[key] = ArrivalLocator(srp.mics, heights=(srp.z, 0.0))
    return _LOCATORS[key]


def single_flip(neg, pairs):
    """한 사건에서 음의 봉우리로 잰 쌍들(neg)에 공통으로 든 채널 c 하나 (쌍이 둘 이상일 때만). 받아들인 다른 쌍이
    모두 'c 하나만 반대'와 맞아야 한다 (c 가 든 쌍은 음, 나머지는 양). 아니면 None."""
    if len(neg) < 2:
        return None
    common = set(neg[0])
    for p in neg[1:]:
        common &= set(p)
    if len(common) != 1:
        return None
    c = common.pop()
    for (i, j), (_, pk, ng) in pairs.items():
        if max(pk, ng) >= COH_MIN and (ng > pk) != (c in (i, j)):
            return None
    return c


def has_empty_stretch(x, fs):
    """1채널 창 안에 EMPTY_SUB_S 넘게 값이 거의 안 움직이는(빈 입력) 구간이 있는가. x 는 보드 값 / 32768."""
    m = max(1, int(EMPTY_SUB_S * fs))
    k = len(x) // m
    if k == 0:
        return False
    v = np.round(np.asarray(x[:k * m], dtype=np.float64) * 32768.0).reshape(k, m)
    return bool(np.any(v.max(axis=1) - v.min(axis=1) <= EMPTY_SUB_SPAN))


def hop_view(w, fs, floors, srp, pol, locator=None):
    """0.5초마다 보는 1초 창 하나 -> 채널별 상태와, 소리가 났으면 채널 사이 비교.
    w: (채널, 샘플) 보드가 보낸 값 그대로 (-1 ~ 1), floors: 채널별 바닥 (대역 dBFS, None 이면 이 창의 값),
    srp: live_demo.SrpMap (마이크 위치도 여기서), pol: 채널별 +1/-1 (설정의 극성. 위치 / 지연에만 쓴다).
    반환 {"ch": [채널별 chan_stats + lo, hi(값 범위), live, quiet, over(바닥 위 dB), flags],
          "event": None 또는 {loudest, first, tie, tie_ch, n_arr, arrival_ms, pairs, flipped, agree, pos, pos_z, pos_rms_ms}}.
    first: 쌍 지연을 최소제곱으로 묶은 도착 시각이 가장 이른 채널 (FIRST_TIE_S 안에 여럿이면 tie_ch 로 묶고 first=None).
    pos  : 그 도착 시각 차이에 가장 잘 맞는 자리 (ArrivalLocator). 세 채널 이상 풀렸고 어긋남이 POS_RMS_MAX_S 이하일 때만."""
    nch = w.shape[0]
    chs = []
    for c in range(nch):
        s = chan_stats(w[c], fs)
        v = np.round(np.asarray(w[c], dtype=np.float64) * 32768.0)
        lo, hi = int(v.min()), int(v.max())
        fl = s["band"] if floors[c] is None else float(floors[c])
        quiet = s["band"] < fl + LOUD_OVER_DB
        chs.append(dict(s, lo=lo, hi=hi, live=hi - lo > MON_IDLE_SPAN, quiet=quiet, over=s["band"] - fl,
                        floor=None if floors[c] is None else fl, flags=channel_flags(s, hi - lo, quiet)))
    live = [c for c in range(nch) if chs[c]["live"]]
    ev = None
    # 두 채널 이상이 살아 있고, 그중 하나라도 자기 바닥보다 LOUD_OVER_DB 이상 크면 '소리가 났다'
    if len(live) >= 2 and max(chs[c]["over"] for c in live) >= LOUD_OVER_DB:
        wp = np.asarray(w, dtype=np.float64) * np.asarray(pol, dtype=np.float64)[:, None]
        blk = loudest_block(wp, srp.n)
        t_arr, pairs = arrival_times(blk, fs, live, srp.mics)
        ok = np.isfinite(t_arr)
        n_arr = int(ok.sum())
        flipped = [p for p, (_, pk, ng) in pairs.items() if ng >= FLIP_MIN and ng > pk]     # 화면 / 요약용 (뚜렷한 것)
        loudest = max(live, key=lambda c: chs[c]["band"])
        # 먼저 도착: 가장 이른 채널. FIRST_TIE_S 안에 함께 받은 채널이 있으면 '동시'로 묶는다 (변기 커버 자리 = J1/J4 동시).
        # 가장 큰 채널까지 풀렸을 때만 보인다 (일부 쌍만으로 푼 답이 그 채널을 빼먹으면 틀린다)
        first, tie, tie_ch = None, False, None
        if n_arr >= 2 and ok[loudest]:
            near = [c for c in range(nch) if ok[c] and t_arr[c] <= FIRST_TIE_S]
            if len(near) == 1:
                first = near[0]
            else:
                tie, tie_ch = True, near
        ev = {"loudest": loudest, "tie": tie, "n_arr": n_arr, "tie_ch": tie_ch, "first": first, "first_from": "지연",
              "arrival_ms": t_arr * 1000.0, "pairs": pairs, "flipped": flipped,
              "agree": [p for p, (_, pk, ng) in pairs.items() if pk >= COH_MIN and pk >= ng],
              "pos": None, "pos_z": None, "pos_rms_ms": None}
        # 위치: 잰 도착 시각 차이에 가장 잘 맞는 자리. 세 채널 이상 풀렸고 잘 맞을 때만 보인다
        if n_arr >= 3 and nch == len(srp.mics):
            got = (locator or locator_for(srp)).locate(t_arr)
            if got is not None and got[3] <= POS_RMS_MAX_S:
                ev["pos"], ev["pos_z"], ev["pos_rms_ms"] = (got[0], got[1]), got[2], got[3] * 1000.0
    return {"ch": chs, "event": ev}


def first_text(ev, nch):
    """먼저 도착을 글로: J2 / J1/J4 동시 / 동시 (가운데) / --."""
    tie_ch = ev.get("tie_ch") or []
    if ev.get("tie") and tie_ch:
        if len(tie_ch) >= 3 and len(tie_ch) == ev.get("n_arr", 0):
            # 네 마이크에 0.1ms 안에 닿는 소리: 정가운데(또는 머리 위 높은 곳)에서 났거나, 소리가 아닌 전기 잡음 / 진동이다
            return "동시 (가운데 / 위쪽, 또는 전기 잡음)"
        return "/".join(f"J{c + 1}" for c in tie_ch) + " 동시"
    return "--" if ev["first"] is None else f"J{ev['first'] + 1}"


def event_text(ev, nch):
    """소리 사건 하나를 사람이 읽는 두세 줄로."""
    if ev is None:
        return []
    out = [f"가장 큼 J{ev['loudest'] + 1}   먼저 도착 {first_text(ev, nch)}"]
    arr = ev["arrival_ms"]
    out.append("도착 차이(ms) " + " ".join(f"J{c + 1} " + ("--" if not np.isfinite(arr[c]) else f"{arr[c]:+.2f}")
                                        for c in range(nch)))
    if ev["pos"] is not None:
        where = "바닥 높이" if not ev.get("pos_z") else f"{ev['pos_z'] * 100:.0f}cm 높이"
        out.append(f"위치 추정 ({ev['pos'][0] * 100:+.0f}, {ev['pos'][1] * 100:+.0f}) cm ({where} 평면, 어긋남 {ev['pos_rms_ms']:.2f}ms)")
    elif ev.get("n_arr", 0) >= 3:
        out.append("위치: 도착 차이가 한 자리로 맞지 않아 표시 안 함")
    if ev["flipped"]:
        out.append("극성 반대 의심: " + ", ".join(f"J{i + 1}-J{j + 1}" for i, j in ev["flipped"]))
    return out


class GuiTally:
    """그래프 화면을 닫은 뒤 찍을 요약을 모은다."""

    def __init__(self, nch, pol=None):
        self.nch = nch
        self.pol = [1] * nch if pol is None else [int(v) for v in pol]   # 설정(array_config.json)의 극성
        self.hops = self.no_input = self.events = 0
        self.prev_live = np.zeros(nch, bool)
        self.live = np.zeros(nch, int)
        self.clip = np.zeros(nch, int)
        self.band = [[] for _ in range(nch)]                 # 깨끗한 창(빈 입력과 걸치지 않은 창)의 대역 레벨만
        self.floor = [[] for _ in range(nch)]                # 그 창을 판정할 때 쓴 바닥 (judge: 지난 60초 최솟값)
        self.band_any = [[] for _ in range(nch)]             # 모든 창 / 살아 있던 창의 대역 레벨 (깨끗한 창이 없을 때 대신 쓴다)
        self.band_live = [[] for _ in range(nch)]
        self.quiet_hum = [[] for _ in range(nch)]            # 조용한 창의 험 (60/120/180 중 큰 것, dBFS)
        self.quiet_pulse = [[] for _ in range(nch)]
        self.first = np.zeros(nch, int)
        self.ties = {}                                        # 동시에 받은 채널 묶음 -> 횟수
        self.loudest = np.zeros(nch, int)
        self.flipped = {}                                     # 쌍 -> 음의 상관이 뚜렷했던 사건 수
        self.agree = {}                                       # 쌍 -> 양의 상관이 뚜렷했던 사건 수

    def add(self, hv, clean=None):
        """clean: 채널별로 이 창이 빈 입력과 걸치지 않았는가 (judge 가 샘플 위치로 정한다). None 이면 앞 창도 살아 있었는가."""
        self.hops += 1
        for c, s in enumerate(hv["ch"]):
            self.live[c] += s["live"]
            self.clip[c] += s["clip"]
            self.band_any[c].append(s["band"])
            if s["live"]:
                self.band_live[c].append(s["band"])
            # 빈 입력이던 창과, 빈 입력과 걸친 창은 바닥 / 험 / 펄스에 넣지 않는다
            ok = clean[c] if clean is not None else (s["live"] and self.prev_live[c])
            if ok:
                self.band[c].append(s["band"])
                if s.get("floor") is not None:
                    self.floor[c].append(s["floor"])
                if s["quiet"]:
                    self.quiet_hum[c].append(max(s["hum"]))
                    self.quiet_pulse[c].append(s["pulse"])
            self.prev_live[c] = s["live"]
        ev = hv["event"]
        if ev is not None:
            self.events += 1
            self.loudest[ev["loudest"]] += 1
            if ev["first"] is not None:
                self.first[ev["first"]] += 1
            elif ev.get("tie") and ev.get("tie_ch"):
                key = first_text(ev, self.nch)
                self.ties[key] = self.ties.get(key, 0) + 1
            for p in ev["flipped"]:
                self.flipped[p] = self.flipped.get(p, 0) + 1
            for p in ev["agree"]:
                self.agree[p] = self.agree.get(p, 0) + 1

    def reversed_pairs(self):
        """음의 상관이 다수인 쌍 {쌍: (음, 양)} (사건이 FLIP_MIN_EVENTS 번 이상이고 음의 비율이 POL_FRAC 이상)."""
        out = {}
        for p in set(self.flipped) | set(self.agree):
            ng, ps = self.flipped.get(p, 0), self.agree.get(p, 0)
            if ng + ps >= FLIP_MIN_EVENTS and ng >= POL_FRAC * (ng + ps):
                out[p] = (ng, ps)
        return out

    def flip_suspect(self):
        """반대인 쌍들에 공통으로 든 채널이 하나뿐이면 그 채널 (쌍이 하나뿐이면 둘 중 어느 쪽인지 모른다: None)."""
        rev = self.reversed_pairs()
        if len(rev) < 2:
            return None
        common = set(range(self.nch))
        for p in rev:
            common &= set(p)
        return common.pop() if len(common) == 1 else None

    def report(self, say=print):
        if self.hops == 0:
            say("판정한 창이 없습니다 (입력이 들어오기 전에 끝났습니다).")
            return
        say("")
        say(f"요약: 0.5초마다 {self.hops}번 봄" + (f" (입력 없음 {self.no_input}번)" if self.no_input else ""))
        cols = [("채널", 9), ("신호", 6), ("바닥", 8), ("소리 날 때", 11), ("험(바닥 대비)", 14), ("잘림", 6),
                ("펄스/초", 8), ("판정", 0)]
        say(" ".join(lj(h, w) if w else h for h, w in cols))
        say("          (신호 = 값이 움직인 창의 비율, 바닥 = 판정에 쓴 바닥(지난 60초 최솟값)의 중앙값, 소리 날 때 = 상위 10%, dBFS)")
        for c in range(self.nch):
            b = np.asarray(self.band[c], float)
            nan = float("nan")
            # 조용할 때 잡음이 빈 입력만큼 작아(값이 몇 칸만 움직임) 깨끗한 창이 하나도 없는 채널: 소리 날 때만 살아 있다.
            # 그때는 모든 창의 하위 20% 를 바닥으로, 살아 있던 창의 상위 10% 를 소리 날 때로 본다
            quiet_as_empty = not len(b) and len(self.band_live[c]) > 0
            if quiet_as_empty:
                loud = float(np.percentile(self.band_live[c], LOUD_PCT))
                floor = float(np.percentile(self.band_any[c], QUIET_PCT))
            else:
                loud = float(np.percentile(b, LOUD_PCT)) if len(b) else nan
                if self.floor[c]:                            # 판정에 쓴 바닥 (소리를 오래 틀어도 올라가지 않는다)
                    floor = float(np.median(self.floor[c]))
                else:
                    floor = float(np.percentile(b, QUIET_PCT)) if len(b) else nan
            frac = self.live[c] / self.hops
            hum = float(np.median(self.quiet_hum[c])) - floor if self.quiet_hum[c] else float("nan")
            pulse = float(np.median(self.quiet_pulse[c])) if self.quiet_pulse[c] else float("nan")
            if self.live[c] == 0:
                verdict = "빈 입력: 끝까지 값이 -1~0 근처 (마이크 / 회로 신호가 보드까지 오지 않음)"
            else:
                bad = []
                if np.isfinite(hum) and hum > -HUM_UNDER_FLOOR_DB:
                    bad.append("험")
                if self.clip[c]:
                    bad.append("잘림")
                if np.isfinite(pulse) and pulse > PULSE_MAX_PER_S:
                    bad.append("펄스 잡음")
                if np.isfinite(loud) and loud < TARGET_DB:
                    bad.append(f"소리를 틀었다면 크기 부족 (목표 {TARGET_DB:g})")
                if quiet_as_empty:
                    bad.append("조용할 때는 값이 빈 입력처럼 거의 안 움직임 (잡음이 아주 작거나, 큰 소리에만 반응. 험 / 펄스는 판단 못 함)")
                elif not len(b):
                    bad.append("살아 있던 시간이 너무 짧아 판단 못 함")
                verdict = "통과" if not bad else ", ".join(bad)
            fmt = lambda v: "--" if not np.isfinite(v) else f"{v:.1f}"   # noqa: E731
            say(" ".join([lj(jack(c), 9), rj(f"{frac * 100:.0f}%", 6), rj(fmt(floor), 8), rj(fmt(loud), 11),
                          rj("--" if not np.isfinite(hum) else f"{hum:+.1f}", 14), rj(str(self.clip[c]), 6),
                          rj("--" if not np.isfinite(pulse) else f"{pulse:.1f}", 8), verdict]))
        if self.events:
            say(f"소리 사건 {self.events}번 (두 채널 이상이 살아 있고 바닥보다 {LOUD_OVER_DB:g}dB 넘게 큰 창):")
            say("  가장 큼   " + "  ".join(f"J{c + 1} {self.loudest[c]}번" for c in range(self.nch)))
            say("  먼저 도착 " + "  ".join(f"J{c + 1} {self.first[c]}번" for c in range(self.nch))
                + ("   |  " + "  ".join(f"{k} {v}번" for k, v in sorted(self.ties.items(), key=lambda kv: -kv[1])) if self.ties else "")
                + "   (쌍 지연을 묶은 도착 시각이 가장 이른 채널. 0.1ms 안이면 동시)")
            rev = self.reversed_pairs()
            if rev:
                say("  상관이 대부분 음으로 나온 쌍 (음/양 사건 수): "
                    + ", ".join(f"J{i + 1}-J{j + 1} {ng}/{ps}" for (i, j), (ng, ps) in sorted(rev.items())))
                sus = self.flip_suspect()
                if sus is not None:
                    want = list(self.pol)
                    want[sus] = -want[sus]
                    say(f"  -> J{sus + 1} 의 극성이 다른 채널과 반대로 보입니다 (지금 설정 {self.pol[sus]:+d}). "
                        f"배선(OUT+ / OUT-)을 바꾸거나 array_config.json 의 channel_polarity 를 {want} 로")
                else:
                    say("  -> 어느 채널이 반대인지는 이것만으로 정할 수 없습니다 (네 채널 모두 소리를 받은 기록에서 다시 보세요)")
            else:
                say("  극성: 반대로 보이는 쌍 없음")
            say("  마이크 하나 바로 옆에서 손뼉을 쳤다면 그 마이크가 '가장 큼'과 '먼저 도착'에 나와야 합니다. 다른 J 가 "
                "나오면 배선 순서와 array_config.json 의 위치가 다릅니다.")
        else:
            say("소리 사건 없음 (두 채널 이상이 함께 반응한 큰 소리가 없었습니다).")


def run_gui(a, arr, cfg=None, dets=None):
    """4채널 그래프 화면. dets 가 None 이면 (--monitor) 판정 없이 회로만 본다.
    반환: False = 시작하지 못함 (보드 연결 실패, 파일을 열 수 없음 / 4채널이 아님),
          None = 정상으로 끝났고 남긴 WAV 가 없음 (--wav 로 다시 보기, --monitor 에 --name 없음, WAV 저장 실패),
          문자열 = 보드에서 받아 남긴 WAV 경로."""
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore, QtWidgets
    from collections import deque

    detect = dets is not None
    nch = L.NCH
    if a.wav is not None:
        try:
            src = L.WavSource(a.wav, gains=None, rate=a.rate, realtime=True)
        except Exception as e:
            print(f"녹음을 열 수 없습니다: {type(e).__name__}: {e}")
            return False
        if src.nch != nch:
            src.close()
            print(f"{a.wav}: 채널이 {src.nch}개입니다. 4채널 어레이 녹음이 필요합니다 (마이크 하나는 mic_check.py --gui).")
            return False
        fs, rec, base = float(src.fs), None, None
        src.start()
        where = f"파일 {os.path.basename(a.wav)}"
        log_path = None
    else:
        want_wav = detect or bool(a.name)                    # 판정 모드는 늘 남긴다 (닫은 뒤 전체 분석에 쓴다)
        base = M.free_base(a.name or time.strftime(("array_check" if detect else "monitor") + "_%Y%m%d_%H%M%S"))
        got = connect_board(a, arr, base + ".wav" if want_wav else None)
        if got is None:
            return False
        src, rec, fs = got
        where = f"보드 {a.port}"
        log_path = base + ".csv"
    n = int(round(fs))
    hop = cfg.hop_s if detect else M.HOP_S                   # 0.5초
    mics = arr["mics"]
    pol = arr["polarity"].astype(np.float64)
    gains = arr["gains"][:, None]
    zone = arr["zone"]
    srp = L.SrpMap(mics, fs, z=float(zone["center"][2]))
    engine = R.DecisionEngine(cfg, dets, mics=mics, zone=zone) if detect else None
    names = [d.name for d in dets] if detect else []
    thr = {d.name: 1.0 / (1.0 + math.exp(-d.thr_logit)) for d in dets} if detect else {}
    dcol = {"urine": (230, 160, 60), "fart": (120, 170, 255)}
    col = [tuple(c) for c in L.COLORS[:nch]]
    tally = GuiTally(nch, arr["polarity"])

    log_fh = log = None
    if log_path:
        log_fh = open(log_path, "w", newline="", encoding="utf-8-sig")
        log = csv.writer(log_fh)
        # t = 화면을 연 뒤의 시각, wav_s = 같은 이름의 WAV (그리고 그 WAV 를 분석한 <이름>.check.csv) 에서의 시각.
        # 연결 / 수신율 재기에 걸린 몇 초만큼 둘이 다르고, 입력이 멈췄다 이어지면 차이가 바뀐다
        head = (["t", "wav_s"] + [f"J{c + 1}_{k}" for c in range(nch)
                                  for k in ("band_db", "rms_db", "hum_db", "min", "max", "clip", "pulse_per_s", "state")]
                + ["event_loudest", "event_first"] + [f"J{c + 1}_arrival_ms" for c in range(nch)]
                + ["pos_x_cm", "pos_y_cm", "flipped_pairs"]
                + [f"{m}_prob" for m in names] + (["gate_on", "opened_by"] if detect else []))
        log.writerow(head)

    # ---- 창 배치: [파형 4줄 | 스펙트럼 | 평면도] / [레벨 추이 | 탐지 확률 또는 험 추이 | 평면도]
    # antialias 는 끈다: 선을 부드럽게 그리는 비용이 커서 화면이 실제 소리보다 늦게 따라온다
    pg.setConfigOptions(antialias=False, background="#111318", foreground="#C9CED6")
    app = pg.mkQApp("어레이 점검")
    # 창 크기는 화면에 맞춘다 (노트북 화면이나 글자 배율이 큰 화면에서는 1600x920 고정 창이 넘친다). --window 로 직접 줄 수 있다.
    # 글(상태 / 채널 / 최근 소리)은 그래프 밖의 줄바꿈되는 글상자에 둔다: 그래프 안의 글은 줄바꿈이 안 돼 길어지면 그래프를 창 밖으로 민다
    scr = app.primaryScreen().availableGeometry() if app.primaryScreen() is not None else None
    if a.window:
        W, H = a.window
    elif scr is not None:
        W, H = min(1600, int(scr.width() * 0.97)), min(920, int(scr.height() * 0.92))
    else:
        W, H = 1280, 720
    pt = 10 if W >= 1500 else 9                              # 글자 크기 (pt)
    root = QtWidgets.QWidget()
    root.setWindowTitle(f"4채널 어레이 점검 ({where})")
    root.setStyleSheet("background-color: #111318; color: #C9CED6;")
    vbox = QtWidgets.QVBoxLayout(root)
    vbox.setContentsMargins(6, 4, 6, 4)
    vbox.setSpacing(2)
    top = QtWidgets.QHBoxLayout()
    top.setSpacing(14)

    def text_box(stretch):
        lb = QtWidgets.QLabel("")
        lb.setTextFormat(QtCore.Qt.RichText)
        lb.setWordWrap(True)
        lb.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        f = lb.font()
        f.setPointSize(pt)
        lb.setFont(f)
        lb.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)   # 글 길이가 창 폭을 정하지 않게
        top.addWidget(lb, stretch)
        return lb

    status_l, status_r, lbl_ev = text_box(5), text_box(4), text_box(3)   # 아래 그래프 세 칸과 같은 비율
    for lb in (status_l, status_r, lbl_ev):
        lb.setMinimumHeight(lb.fontMetrics().lineSpacing() * 4 + 4)     # 네 줄은 늘 차지한다 (글이 바뀔 때 그래프가 출렁이지 않게)
    vbox.addLayout(top)
    win = pg.GraphicsLayoutWidget()
    vbox.addWidget(win, 1)
    root.resize(W, H)
    if scr is not None and not a.window:
        root.move(scr.left() + max(0, (scr.width() - W) // 2), scr.top() + max(0, (scr.height() - H) // 3))
    root.show()
    for k, s in enumerate((5, 4, 3)):
        win.ci.layout.setColumnStretchFactor(k, s)
    tpt = f"{pt}pt"

    wl = win.addLayout(row=0, col=0)
    p_wave, c_wave = [], []
    for c in range(nch):
        p = wl.addPlot(row=c, col=0)
        p.showGrid(x=True, y=True, alpha=0.2)
        p.setLabel("left", f"J{c + 1}")
        p.enableAutoRange(axis="y", enable=False)
        p.setMouseEnabled(x=False, y=False)
        if c:
            p.setXLink(p_wave[0])
        if c < nch - 1:
            p.getAxis("bottom").setStyle(showValues=False)
        else:
            p.setLabel("bottom", "초 (세로축 = 보드 값)")
        p_wave.append(p)
        c_wave.append(p.plot(pen=pg.mkPen(col[c], width=1)))

    p_spec = win.addPlot(row=0, col=1)
    p_spec.setTitle("스펙트럼 (dBFS) · 점선 60/120/180Hz", size=tpt)
    p_spec.setLogMode(x=True, y=False)
    p_spec.setYRange(-150, -20)
    p_spec.showGrid(x=True, y=True, alpha=0.2)
    p_spec.setLabel("bottom", "Hz")
    p_spec.addLegend(offset=(10, 10))
    for h in HUM_HZ:
        p_spec.addItem(pg.InfiniteLine(pos=np.log10(h), angle=90,
                                       pen=pg.mkPen((240, 110, 90), width=1, style=QtCore.Qt.DashLine)))
    c_spec = [p_spec.plot(pen=pg.mkPen(col[c], width=1), name=f"J{c + 1}") for c in range(nch)]

    p_lvl = win.addPlot(row=1, col=0)
    p_lvl.setTitle(f"대역 레벨 200~8000Hz (dBFS) · 초록 = 목표 {TARGET_DB:g}, 회색 = 빈 입력", size=tpt)
    p_lvl.setYRange(-110, 0)
    p_lvl.showGrid(x=True, y=True, alpha=0.2)
    p_lvl.setLabel("bottom", "초")
    p_lvl.addLegend(offset=(10, 10))
    p_lvl.addItem(pg.InfiniteLine(pos=TARGET_DB, angle=0, pen=pg.mkPen((90, 200, 120), width=1, style=QtCore.Qt.DashLine)))
    p_lvl.addItem(pg.InfiniteLine(pos=EMPTY_BAND_DB, angle=0, pen=pg.mkPen((140, 140, 140), width=1, style=QtCore.Qt.DotLine)))
    c_lvl = [p_lvl.plot(pen=pg.mkPen(col[c], width=2), name=f"J{c + 1}") for c in range(nch)]

    c_gate, c_prob, c_hum = None, {}, []
    if detect:
        p_d = win.addPlot(row=1, col=1)
        p_d.setTitle("탐지 확률 · 점선 = 임계값, 회색 = 게이트 켜짐", size=tpt)
        p_d.setYRange(-0.02, 1.05)
        p_d.addLegend(offset=(10, 10))
        c_gate = p_d.plot(pen=None, fillLevel=0, brush=pg.mkBrush(120, 125, 140, 70), stepMode="center")
        for d in dets:
            cc = dcol.get(d.name, (200, 200, 200))
            p_d.addItem(pg.InfiniteLine(pos=thr[d.name], angle=0, pen=pg.mkPen(cc, width=1, style=QtCore.Qt.DashLine)))
            c_prob[d.name] = p_d.plot(pen=pg.mkPen(cc, width=2), name=L.ko(d.name))
    else:
        p_d = win.addPlot(row=1, col=1)
        p_d.setTitle("험 60/120/180Hz 중 큰 것 (dBFS)", size=tpt)
        p_d.setYRange(-140, -40)
        p_d.addLegend(offset=(10, 10))
        p_d.addItem(pg.InfiniteLine(pos=M.OLD_HUM_DB, angle=0, pen=pg.mkPen((140, 140, 140), width=1, style=QtCore.Qt.DotLine)))
        c_hum = [p_d.plot(pen=pg.mkPen(col[c], width=2), name=f"J{c + 1}") for c in range(nch)]
    p_d.showGrid(x=True, y=True, alpha=0.2)
    p_d.setLabel("bottom", "초")

    p_plan = win.addPlot(row=0, col=2, rowspan=2)
    p_plan.setTitle("부스 평면 (cm) · 원 = 레벨, 점 = 위치", size=tpt)
    p_plan.setAspectLocked(True)
    p_plan.setMouseEnabled(x=False, y=False)
    p_plan.showGrid(x=True, y=True, alpha=0.15)
    mxy = mics[:, :2] * 100.0
    half = float(np.max(np.abs(mxy))) * 1.3 + 5.0
    p_plan.setXRange(-half, half, padding=0)
    p_plan.setYRange(-half, half, padding=0)
    p_plan.plot(np.r_[mxy[:, 0], mxy[0, 0]], np.r_[mxy[:, 1], mxy[0, 1]], pen=pg.mkPen((110, 115, 130), width=1))
    zc, zh = zone["center"][:2] * 100.0, zone["half"] * 100.0
    p_plan.plot(zc[0] + np.array([-zh, zh, zh, -zh, -zh]), zc[1] + np.array([-zh, -zh, zh, zh, -zh]),
                pen=pg.mkPen((90, 200, 120), width=1, style=QtCore.Qt.DashLine))
    mic_sc = pg.ScatterPlotItem()
    trail_sc = pg.ScatterPlotItem(size=7, pen=None, brush=pg.mkBrush(230, 230, 240, 70))
    cur_sc = pg.ScatterPlotItem(size=16, pen=pg.mkPen("w", width=1), brush=pg.mkBrush(240, 90, 80))
    for it in (mic_sc, trail_sc, cur_sc):
        p_plan.addItem(it)
    for c in range(nch):
        ti = pg.TextItem(f"J{c + 1}", color=col[c], anchor=(0.5, 0.5))
        d = mxy[c] / max(float(np.linalg.norm(mxy[c])), 1e-6)
        ti.setPos(mxy[c, 0] + d[0] * half * 0.17, mxy[c, 1] + d[1] * half * 0.17)
        p_plan.addItem(ti)

    hist = deque()                                           # (t, [대역], [험], {이름: 확률}, 켜짐)
    band_hist = [deque(maxlen=int(GUI_HIST_S / hop)) for _ in range(nch)]
    trail = deque(maxlen=TRAIL_N)
    st = {"t0": time.monotonic(), "next": hop, "last_end": src.ring.total, "rx_t": time.monotonic(),
          "live_at": [None] * nch, "msg": "입력 채우는 중", "msg2": "",
          "chan": [""] * nch, "event": None, "spec": [None] * nch, "skipped": 0, "live": [False] * nch,
          "over": [0.0] * nch, "errors": 0, "dirty": True, "spec_f": None, "ev_on": None, "status": None,
          "tick_t": time.monotonic(), "tick_dt": 0.1, "wave_every": 1, "n_tick": 0,
          "yr": [(0.0, 0.0)] * nch}

    def judge(t):
        # 창과 그 끝 위치를 같은 순간에 읽는다. 끝 위치 = 받은(또는 파일에서 읽은) 프레임 수 = 같은 이름 WAV 에서의 위치
        w, end = src.ring.latest_total(n)
        ws = end / (rec.fs if rec is not None and rec.fs else fs)
        if w is None:
            st["msg"] = "입력 채우는 중"
            return
        if end == st["last_end"]:                            # 새 샘플이 안 왔다: 같은 창을 다시 보지 않는다
            if time.monotonic() - st["rx_t"] < hop:
                return                                       # 화면이 잠깐 밀려 연달아 부른 것: 멈춘 게 아니다
            if engine is not None:
                engine.step_audio(None, fs, t)
            tally.no_input += 1
            st["msg"] = ("파일 끝 (창을 닫으면 요약이 나옵니다)" if a.wav is not None
                         else "입력 없음 (보드가 멈췄습니다: 리셋 버튼을 누르세요)")
            if log is not None:
                log.writerow([f"{t:.1f}", f"{ws:.2f}"] + (["", "", "", "", "", "", "", "입력 없음"] * nch)
                             + [""] * (len(head) - 2 - 8 * nch))
                log_fh.flush()
            return
        st["last_end"], st["rx_t"] = end, time.monotonic()
        # 채널별 바닥 = 지난 GUI_HIST_S 동안 '깨끗한' 창의 대역 레벨 최솟값. 1초 창 잡음 레벨은 0.x dB 밖에 흔들리지
        # 않아 최솟값이 바닥을 거의 그대로 준다. 하위 20% 를 쓰면 재생 목록을 트는 동안 바닥이 소리 크기로 올라간다.
        # 앞 창에서 살아 있지 않던 채널(막 살아남 / 다시 꽂음)은 바닥 없이 (이 창 자신을 바닥으로) 본다
        floors = [float(np.min(h)) if len(h) and st["live"][c] else None for c, h in enumerate(band_hist)]
        hv = hop_view(w, fs, floors, srp, pol)
        # 깨끗한 창 = 살아난 뒤로 창 하나(n 샘플)가 다 지나갔고, 창 안에 빈 입력 구간(접촉 불량 등)이 없다.
        # 그런 창만 바닥과 요약에 쓴다 (빈 입력이 섞인 창의 낮은 레벨이 최솟값 바닥을 60초 동안 끌어내리지 않게)
        clean = []
        for c, s in enumerate(hv["ch"]):
            if not s["live"]:
                st["live_at"][c] = None
            elif st["live_at"][c] is None:
                st["live_at"][c] = end                       # 이 창 안에서 살아났다
                band_hist[c].clear()
            clean.append(bool(s["live"] and st["live_at"][c] is not None and end - st["live_at"][c] >= n
                              and not has_empty_stretch(w[c], fs)))
        tally.add(hv, clean)
        for c, s in enumerate(hv["ch"]):
            if clean[c]:
                band_hist[c].append(s["band"])
        probs, on, d = {}, False, None
        if engine is not None:
            d = engine.step_audio(w * gains, fs, t)
            probs = {m: (None if not d.logits else 1.0 / (1.0 + math.exp(-d.logits[m]))) for m in names}
            on = bool(d.on)
        hist.append((t, [s["band"] for s in hv["ch"]], [max(s["hum"]) for s in hv["ch"]], probs, on))
        while hist and hist[0][0] < t - GUI_HIST_S:
            hist.popleft()
        ev = hv["event"]
        if ev is not None:
            st["event"] = (t, ev, ws)
            if ev["pos"] is not None:
                trail.append(ev["pos"])
        st["live"] = [s["live"] for s in hv["ch"]]
        st["over"] = [s["over"] for s in hv["ch"]]
        for c in range(nch):                                 # 스펙트럼은 판정할 때만 (0.5초마다) 계산한다
            st["spec_f"], s_db = spectrum_log_bins(*spectrum_avg_db(w[c], fs))
            st["spec"][c] = s_db if st["spec"][c] is None else GUI_SPEC_SMOOTH * s_db + (1 - GUI_SPEC_SMOOTH) * st["spec"][c]
        st["dirty"] = True
        st["chan"] = [f"<span style='color:rgb{col[c]}'>■ <b>J{c + 1}</b></span> {s['band']:.1f} dBFS · "
                      f"값 {s['lo']}~{s['hi']} · 험 {max(s['hum']):.0f} · {', '.join(s['flags'])}"
                      for c, s in enumerate(hv["ch"])]
        ps = "  ".join(f"{L.ko(m)} {'--' if v is None else f'{v:.2f}'}" for m, v in probs.items())
        st["msg"] = f"{where} · {'녹음' if rec is not None else ('파일' if a.wav is not None else '수신')} {ws:.1f}초"
        st["msg2"] = (f"{ps}  |  게이트 {'켜짐 (' + L.ko(d.opened_by) + ')' if on else '꺼짐'}" if detect
                      else "판정 없이 회로만 봅니다 (--monitor)")
        if log is not None:
            row = [f"{t:.1f}", f"{ws:.2f}"]
            for s in hv["ch"]:
                row += [f"{s['band']:.1f}", f"{s['rms']:.1f}", f"{max(s['hum']):.1f}", s["lo"], s["hi"], s["clip"],
                        f"{s['pulse']:.1f}", "/".join(s["flags"])]
            if ev is None:
                row += ["", ""] + [""] * nch + ["", "", ""]
            else:
                row += [f"J{ev['loudest'] + 1}", first_text(ev, nch).replace("--", "")]
                row += ["" if not np.isfinite(v) else f"{v:.3f}" for v in ev["arrival_ms"]]
                row += (["", ""] if ev["pos"] is None else [f"{ev['pos'][0] * 100:.1f}", f"{ev['pos'][1] * 100:.1f}"])
                row += [" ".join(f"J{i + 1}-J{j + 1}" for i, j in ev["flipped"])]
            row += ["" if probs.get(m) is None else f"{probs[m]:.4f}" for m in names]
            if detect:
                row += [int(on), (d.opened_by or "") if on else ""]
            log.writerow(row)
            log_fh.flush()                                   # 중간에 꺼져도 그때까지의 줄은 남는다

    def refresh():
        t = time.monotonic() - st["t0"]
        if a.seconds and t > a.seconds:
            app.quit()
            return
        late = t - st["next"]
        if late >= hop:                                      # 밀렸다: 최신 창은 하나뿐이라 한 번만 본다
            k = int(late // hop)
            st["skipped"] += k
            st["next"] += k * hop
        if t >= st["next"]:
            judge(st["next"])
            st["next"] += hop
        # 0.1초마다 하는 일은 파형(줄여서)과 상태 줄뿐이다. 나머지 그림은 판정이 새로 나왔을 때만 다시 그린다:
        # 화면이 파이썬을 오래 붙잡으면 수신 스레드가 못 돌아 보드가 프레임을 잃는다.
        # 타이머가 0.1초보다 늦게 돌면 그리기가 밀리는 것이다: 파형을 그리는 간격을 늘려 화면이 실제 소리를 따라오게 한다
        now = time.monotonic()
        st["tick_dt"] = 0.8 * st["tick_dt"] + 0.2 * min(1.0, now - st["tick_t"])
        st["tick_t"] = now
        if st["tick_dt"] > GUI_SLOW_TICK_S and st["wave_every"] < 10:
            st["wave_every"] += 1
            st["tick_dt"] = 0.1                              # 바꾼 뒤의 효과를 새로 잰다
        elif st["tick_dt"] < 0.105 and st["wave_every"] > 1 and st["n_tick"] % 50 == 0:
            st["wave_every"] -= 1
        st["n_tick"] += 1
        w = src.ring.latest(min(int(GUI_WAVE_S * fs), src.ring.n)) if st["n_tick"] % st["wave_every"] == 0 else None
        if w is not None:
            for c in range(nch):
                ix, y = wave_envelope(w[c])
                y = y * 32768.0
                c_wave[c].setData((ix - w.shape[1]) / fs, y)
                lo, hi = float(y.min()), float(y.max())
                span = max(hi - lo, GUI_MIN_SPAN) * 1.15
                mid = (hi + lo) / 2.0
                # 세로 범위는 넘치거나 절반 아래로 줄었을 때만 바꾼다: 매번 바꾸면 그때마다 눈금을 다시 그려 화면이 느려진다
                m0, s0 = st["yr"][c]
                if lo < m0 - s0 / 2 or hi > m0 + s0 / 2 or span < 0.5 * s0:
                    st["yr"][c] = (mid, span)
                    p_wave[c].setYRange(mid - span / 2, mid + span / 2, padding=0)
        dirty, st["dirty"] = st["dirty"], False
        if dirty and st["spec_f"] is not None:
            for c in range(nch):
                if st["spec"][c] is not None:
                    c_spec[c].setData(st["spec_f"], st["spec"][c])
        if dirty and hist:
            ht = np.array([h[0] for h in hist])
            for c in range(nch):
                c_lvl[c].setData(ht, [h[1][c] for h in hist])
                if c_hum:
                    c_hum[c].setData(ht, [h[2][c] for h in hist])
            for m, cc in c_prob.items():
                cc.setData(ht, [np.nan if h[3].get(m) is None else h[3][m] for h in hist])
            if c_gate is not None:
                c_gate.setData(np.r_[ht, ht[-1] + hop], [1.0 if h[4] else 0.0 for h in hist])
        ev_t = st["event"][0] if st["event"] is not None else None
        ev_on = ev_t is not None and t - ev_t <= EVENT_HOLD_S
        if dirty or ev_on != st["ev_on"]:
            st["ev_on"] = ev_on
            spots = []
            for c in range(nch):
                if st["live"][c]:
                    size = 12.0 + 1.6 * float(np.clip(st["over"][c], 0.0, 30.0))
                    spots.append({"pos": mxy[c], "size": size, "brush": pg.mkBrush(*col[c], 170), "pen": pg.mkPen("w", width=1)})
                else:
                    spots.append({"pos": mxy[c], "size": 12, "brush": None, "pen": pg.mkPen((120, 120, 120), width=2)})
            mic_sc.setData(spots=spots)
            if ev_on:
                ev_lines = [f"<b>최근 소리 ({st['event'][2]:.1f}초)</b>"] + event_text(st["event"][1], nch)
                pos = st["event"][1]["pos"]
                cur_sc.setData(pos=[(pos[0] * 100, pos[1] * 100)] if pos is not None else [])
            else:
                ev_lines = ["최근 소리 없음", "마이크 옆에서 손뼉을 치면 그 J 가 '가장 큼 / 먼저 도착'으로 나와야 합니다"]
                cur_sc.setData(pos=[])
            trail_sc.setData(pos=[(x * 100, y * 100) for x, y in list(trail)[:-1]])
            lbl_ev.setText("<br>".join(ev_lines))
            status_r.setText("<br>".join(st["chan"]))
        extra = []
        if a.wav is None:
            frac = loss_frac(src)
            loss = f"손실 {src.lost} ({frac:.1%}), 잘린 프레임 {getattr(src, 'corrupt', 0)}"
            lag = getattr(src, "backlog_bytes", 0) / (L.FRAME * fs)      # 아직 못 읽고 쌓여 있는 분량 (초)
            loss += f", 밀림 {lag:.1f}초" if lag < GUI_LAG_WARN_S else f", <span style='color:#ffcc55'><b>밀림 {lag:.1f}초</b></span>"
            if frac > LOSS_WARN:                             # 기록에 구멍이 난다: 눈에 띄게
                loss = f"<span style='color:#ff6060'><b>프레임 손실 {frac:.1%} - 기록이 끊깁니다 (PC 가 못 따라감)</b></span>"
            extra.append(f"수신 {src.rate_latest or fs:,.0f}Hz, {loss}")
            if rec is not None:
                extra.append(f"기록 {os.path.basename(rec.path)}")
        if st["skipped"]:
            extra.append(f"밀려서 건너뛴 판정 {st['skipped']}번")
        if st["wave_every"] > 1:
            extra.append(f"화면이 느려 파형을 {st['wave_every'] * 0.1:.1f}초마다 그림")
        text = f"<b>{st['msg']}</b>  " + "  |  ".join(extra) + f"<br>{st['msg2']}"
        if text != st["status"]:
            st["status"] = text
            status_l.setText(text)

    def tick():
        # Qt 타이머 안에서 예외가 빠져나가면 PyQt 가 프로그램을 그 자리에서 끝낸다 (WAV 머리말을 못 닫는다).
        # 그래서 여기서 다 잡는다: Ctrl+C 는 창을 닫은 것과 같게, 다른 오류는 화면에 보이고 계속 간다
        try:
            refresh()
        except KeyboardInterrupt:
            app.quit()
        except Exception as e:
            st["errors"] += 1
            if st["errors"] == 1:
                traceback.print_exc()
            st["msg2"] = f"[오류 {st['errors']}번] {type(e).__name__}: {e}"
            status_l.setText(f"<b>{st['msg']}</b><br>{st['msg2']}")
            if st["errors"] >= GUI_MAX_ERR:
                print(f"오류가 {GUI_MAX_ERR}번 나서 화면을 닫습니다.")
                app.quit()

    timer = QtCore.QTimer()
    timer.timeout.connect(tick)
    timer.start(100)
    old_sigint = signal.signal(signal.SIGINT, lambda *_: app.quit())   # 콘솔의 Ctrl+C = 창 닫기
    print("창을 닫거나 Ctrl+C 로 끝내면 요약이 나옵니다." + (f"  기록: {rec.path}" if rec is not None else ""))
    try:
        pg.exec()
    finally:
        signal.signal(signal.SIGINT, old_sigint)
        timer.stop()
        src.close()
        L.OUT.drain(1.0)
        if rec is not None:
            rec.close()
        if log_fh is not None:
            log_fh.close()
    tally.report()
    saved = None
    if rec is not None:
        if rec.error:
            print(f"[기록] WAV 저장 오류: {rec.error}")
        elif os.path.exists(rec.path):
            saved = rec.path
    if log_path:
        print(f"0.5초마다의 값: {log_path}" + (f",  4채널 원본: {saved}" if saved else ""))
    if a.wav is None:
        loss_report(src)
        print(RESET_NOTE)
    return saved


def main(argv=None):
    ap = argparse.ArgumentParser(description="4채널 어레이 점검: 차동 입력 회로 / TDOA / 탐지")
    ap.add_argument("--monitor", action="store_true",
                    help="분석 없이 채널별 신호 크기만 0.5초마다 보여 준다 (회로와 배선을 만지면서 볼 때). "
                         "보드에서 받을 때 찍은 값은 data/rim/<이름 또는 monitor_날짜_시각>.csv 에 남고, --name 을 주면 "
                         "원본 WAV 도 남긴다 (--wav 로 다시 볼 때는 아무것도 남기지 않는다)")
    ap.add_argument("--port", default="COM6")
    ap.add_argument("--baud", type=int, default=2000000)
    ap.add_argument("--seconds", type=float, default=None, help="이 시간 뒤 받기를 끝냄 (기본: Ctrl+C 까지)")
    ap.add_argument("--name", default=None, help="기록 이름 (data/rim/<이름>.wav)")
    ap.add_argument("--wav", default=None, help="보드 대신 4채널 녹음 파일을 분석")
    ap.add_argument("--rate", type=float, default=None, help="--wav 의 샘플레이트를 헤더 대신 이 값으로")
    ap.add_argument("--playlist", default="auto",
                    help="시간표: auto(가장 잘 맞는 것, 기본) / none / part1 / part2 / part3 / testkit")
    ap.add_argument("--offset", type=float, default=None,
                    help="재생 목록의 0초가 녹음의 몇 초인지 직접 준다 (--playlist 이름과 함께. 자동 맞춤 대신)")
    ap.add_argument("--no-clean", action="store_true", help="원본 파일을 그대로 넣은 비교 채점을 건너뛴다")
    ap.add_argument("--config", default=None, metavar="PATH", help="게이트 설정 파일 (기본 product_gate.json)")
    ap.add_argument("--quiet", action="store_true", help="받는 동안의 줄과 항목별 줄을 찍지 않는다")
    ap.add_argument("--gui", action="store_true",
                    help="4채널 그래프 화면: 채널별 파형 / 스펙트럼(험) / 레벨 추이 / 탐지 확률, 위에서 본 부스(채널 레벨, "
                         "가장 큰 채널, 먼저 받은 채널, 소리 위치). 보드에서 받으면 창을 닫은 뒤 전체 분석을 한다. "
                         "--monitor 와 쓰면 판정 없이 회로만 본다. --wav 와 쓰면 녹음을 실제 속도로 재생하며 보여 준다")
    ap.add_argument("--window", default=None, metavar="가로x세로",
                    help="그래프 화면의 창 크기 (예: 1280x700). 기본: 화면 크기에 맞춘다")
    a = ap.parse_args(argv)
    if a.window:
        try:
            w_, h_ = (int(v) for v in a.window.lower().replace("*", "x").split("x"))
            if w_ < 640 or h_ < 480:
                raise ValueError
            a.window = (w_, h_)
        except ValueError:
            ap.error("--window 는 가로x세로 (예: 1280x700, 640x480 이상) 로 줍니다")
    if a.offset is not None and a.playlist in ("auto", "none"):
        ap.error("--offset 은 --playlist 이름(part1 등)과 함께 씁니다")

    if a.gui:
        try:
            import pyqtgraph  # noqa: F401
        except ImportError as e:
            print(f"그래프 화면에 필요한 패키지가 없습니다 ({e}).\n  설치: {L.pip_hint('pyqtgraph', 'PyQt5')}")
            return 2
    if a.wav is None:
        try:
            import serial  # noqa: F401
        except ImportError as e:
            print(f"보드 연결에 필요한 pyserial 이 없습니다 ({e}).\n  설치: {L.pip_hint('pyserial')}")
            return 2

    if a.monitor:                                            # 모델을 읽지 않는다: 바로 시작한다
        if a.wav is not None and not a.gui:
            ap.error("--monitor 는 보드에서 받을 때만 씁니다 (녹음을 판정 없이 보려면 --wav 파일 --monitor --gui)")
        try:
            arr = R.load_array_config()
        except (OSError, KeyError, ValueError) as e:
            print(f"설정 오류: {e}")
            return 2
        if a.gui:
            if run_gui(a, arr) is False:
                return 2 if a.wav is not None else 1
            return 0
        return monitor(a, arr)

    try:
        cfg = R.load_config(a.config)
        arr = R.load_array_config()
        dets = R.load_detectors(cfg)
        R.check_channel_mode(cfg.classifier_input, L.NCH)
    except (R.ConfigError, OSError, KeyError, ValueError) as e:
        print(f"설정 오류: {e}")
        return 2
    if cfg.classifier_input != "loudest":
        print(f"[참고] 설정의 분류기 입력이 '{cfg.classifier_input}' 입니다. 이 도구의 '제품' 열은 가장 큰 채널(loudest) 기준입니다.")
    R.DecisionEngine(cfg, dets).warmup()
    if a.gui:
        if a.wav is not None:                                # 녹음을 다시 보기만 한다. 전체 분석은 --gui 없이
            if run_gui(a, arr, cfg, dets) is False:
                return 2
            extra = ((f" --rate {a.rate:g}" if a.rate is not None else "")
                     + (f" --playlist {a.playlist}" if a.playlist != "auto" else "")
                     + (f" --offset {a.offset:g}" if a.offset is not None else "")
                     + (f" --config \"{a.config}\"" if a.config else ""))
            print(f"전체 분석(회로 표 / TDOA / 항목 채점): python array_check.py --wav \"{a.wav}\"{extra}")
            return 0
        a.wav = run_gui(a, arr, cfg, dets)
        if not a.wav:                                        # False = 연결 실패, None = WAV 를 남기지 못함
            return 1
        print("\n전체 분석을 시작합니다 (Ctrl+C 로 건너뜀)...")
        try:
            return analyse_file(a, cfg, dets, arr, Report())
        except KeyboardInterrupt:
            print(f"\n분석을 건너뛰었습니다. 나중에: python array_check.py --wav \"{a.wav}\"")
            return 0
    if a.wav is None:
        a.wav = record(a, cfg, dets, arr)
        if a.wav is None:
            return 1
        print()
    return analyse_file(a, cfg, dets, arr, Report())


if __name__ == "__main__":
    sys.exit(main())
