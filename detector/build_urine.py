"""
소변 '시작음' 데이터셋 생성 (urine_v1)
======================================
[원천] data/raw/urine_sim : Deusto 모의 배뇨음 데이터셋
       (M. L. Alvarez et al., "Annotated dataset of simulated voiding sound for
        urine flow estimation", 2025, CC BY -> 사용 시 인용 필요)
       펌프로 1~50 ml/s 를 물이 담긴 세라믹 변기에 떨어뜨리고
       Phone(48k) / Oppo 워치(44.1k) / Ultramic(192k)이 '동시에' 녹음했다.
       Ultramic은 50개 전부 클리핑(최대 25만 샘플)이라 기본 제외한다.

[문제] 원본은 앞 15초/뒤 5초를 잘라 '정상상태'만 남겼다. 실측 결과 150개
       파일 모두 첫 100ms가 이미 전체 레벨(중앙값 -0.4 dB)이라 실제 시작음이
       없다. 그래서 시작 순간을 '합성'한다.

[설계]
  - 시작음 창(onset): 1초 창의 무작위 지점 U(0.05,0.65)s 에서 물줄기가 시작되도록
    그 앞은 비우고, 물줄기를 상승시간 U(10,200)ms 로 올려서 얹는다.
    위치를 고정(0.2s)하면 0.5초 홉으로 도는 live_demo에서 실제 시작음이
    놓이는 위치(0~0.5s)의 대부분을 못 본다 (고정 시 0.5s 지점 재현율 6%).
  - 배경: 같은 split의 dataset_v4 not_fart 'random' 창을 SNR U(5,20)dB 로
    창 전체에 깐다 (build_dataset.py와 같은 범위). 배경은 split을 넘지 않는다.

  [지름길 차단] 양성에만 있는 '비음향적' 흔적은 전부 음성에도 똑같이 넣는다.
    (train_augmented.py의 '양쪽 클래스 동일 적용' 원칙)
    1) 상승 모양/위치 : not_fart 정상음을 같은 함수로 시작시킨 neg_onset 을
                        split마다 양성과 같은 개수로 만든다.
    2) 녹음 체인      : 양성은 전부 Deusto 욕실+폰/워치 잡음을 갖는다. 같은 방/기기의
                        무유량 녹음(f_0)으로 만든 neg_silence 를 넣어 "Deusto 잡음 =
                        소변"을 막는다. f_0 파일은 시간 구간으로 split을 나눈다.
    3) 펌프 맥동      : 연동펌프 롤러 때문에 모든 양성에 0.6*유량 Hz 의 주기적
                        진폭변조(+배음)가 있다 (실측: 10ml/s -> 6.00Hz 선).
                        실제 소변엔 없고, 변조 특징이 정확히 이걸 본다.
                        그래서 합성 음성(neg_onset/neg_silence)에도 같은 분포의
                        주기 변조를 입힌다.
    4) 리샘플 경계    : 양성은 48k/44.1k -> 16k 변환 필터의 7.6kHz 급경사를 갖는다.
                        neg_onset 재료 중 그 경계가 없는 것(16k 원본 소스)에만
                        같은 응답을 한 번 입힌다.
    5) 끊김 규칙      : 시작 직후 200ms가 조용한 슬롯은 양쪽 모두 버린다.
                        저유량은 기기 잡음바닥(f_0 기준)도 넘어야 한다.
  - 정상상태 창(steady): 물줄기 한가운데 1초. 학습 기본 미사용, 진단용.
  - 그룹 = 유량 번호. 같은 유량은 기기만 다를 뿐 '같은 사건'이므로
    같은 split에 넣어야 누수가 없다. 유량 구간(1~10, 11~20, ...)마다
    7/2/1, 7/1/2 를 교대로 배정해 test가 전체 유량 범위를 덮게 한다.
  - 제외 목록: data/urine_exclude.txt 에 적은 not_fart source_file 은 음성 재료로
    쓰지 않는다 (예: '화장실' 녹음 중 실제 소변이 섞인 것). train_urine도 따른다.

사용법:
    python build_urine.py --preview     # 합성 시작음 몇 개를 그림+wav로 확인
    python build_urine.py --build       # 데이터셋 생성 (끝나면 자동 검증)
    python build_urine.py --verify      # 검증만 다시
"""

import os
import re
import csv
import json
import random
import shutil
import hashlib
import argparse
import collections

import numpy as np
import librosa
import soundfile as sf

import paths
from build_dataset import SR, WIN, BG_SNR_RANGE, SILENCE_RMS, peak_normalize
from robustness import category

# ---------------------------------------------------------------- 설정
SRC = paths.RAW_URINE
V4 = paths.DATASET
OUT_DIR = paths.URINE_DS
EXCLUDE_FILE = os.path.join(paths.DATA, "urine_exclude.txt")

DEVICES = ("Phone_1min", "Oppo_1min")      # Ultramic_1min 은 클리핑으로 제외
PRE_RANGE = (0.05, 0.65)                   # 창 안에서 물줄기가 시작되는 지점 (초).
# live_demo 는 0.5초 + 처리시간마다 창을 본다. 폭이 딱 0.5초면 시작음이 두 창 사이로 빠질 수 있어
# 0.6초 폭으로 겹침 여유를 둔다.
BODY_MAX = WIN - int(PRE_RANGE[0] * SR)    # 물줄기 구간 최대 길이
RISE_MS = (10.0, 200.0)                    # 물줄기 상승시간 (raised cosine)
N_ONSET_PER_FILE = 30                      # 60초 파일당 시작음 창 (겹치지 않는 슬롯)
N_STEADY_PER_FILE = 8                      # 60초 파일당 정상상태 창 (진단용)
QUIET_DB = 15.0                            # 끊김 판정: 파일 중앙값 대비
FLOOR_MARGIN_DB = 6.0                      # 끊김 판정: 기기 잡음바닥(f_0 p95) 대비
SIL_ONSET_FRAC = 0.2                       # neg_silence 시작음형 = 시작음 개수 x 이 비율
SIL_STEADY_FRAC = 0.5                      # neg_silence 정상형 = 정상상태 개수 x 이 비율
SIL_SPLIT_SEC = {"train": (0.0, 21.0), "val": (21.0, 25.5), "test": (25.5, 30.0)}
AM_FLOW = (1, 50)                          # 펌프 맥동 = 0.6 * 유량 Hz (실측)
AM_INDEX = (0.03, 0.5)                     # 1초 창 변조지수 실측 범위 (고유량일수록 작음)
AM_H2 = (0.2, 0.6)                         # 2배음 상대 크기
WATER_TOKENS = {"toilet", "toilets", "bath", "bathroom", "water", "flush", "flushing",
                "shower", "faucet", "sink", "tap", "pour", "pouring", "urinal",
                "화장실", "변기", "물소리", "수돗물", "샤워", "세면", "세면대", "수도"}
WATER_FRAC = 0.5                           # 음성 시작음 중 물소리 계열 목표 비율
SEED = 42
FNAME = re.compile(r"^([a-z]+)_f_(\d+)_(\d+)s\.wav$", re.I)


# ---------------------------------------------------------------- 공용
def md5(p):
    with open(p, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def load_exclude():
    if not os.path.exists(EXCLUDE_FILE):
        return set()
    with open(EXCLUDE_FILE, encoding="utf-8") as fh:
        return {ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")}


def is_water(cat):
    """토큰 단위로 비교한다. 부분 문자열로 보면 '물'이 동물/건물에, 'tap'이 tape에 걸린다."""
    for t in re.split(r"[^0-9a-z가-힣]+", cat.lower()):
        if t in WATER_TOKENS or (len(t) > 3 and t.rstrip("s") in WATER_TOKENS):
            return True
    return False


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12)


def db(x):
    return 20 * np.log10(rms(x))


def frame_db(y, hop=SR // 10):
    n = len(y) // hop
    f = y[:n * hop].reshape(n, hop)
    return 10 * np.log10(np.mean(f.astype(np.float64) ** 2, axis=1) + 1e-20)


def zero_run_frac(y, min_run=SR // 1000):
    """1ms 이상 '연속' 0인 샘플 비율 = 디지털 무음/패딩.
    낱개의 0은 16bit 양자화로 조용한 소리에서도 생기므로 세지 않는다."""
    z = np.r_[0, (np.asarray(y) == 0).astype(np.int8), 0]
    d = np.diff(z)
    runs = np.where(d == -1)[0] - np.where(d == 1)[0]
    return float(runs[runs >= min_run].sum()) / max(len(y), 1)


# ---------------------------------------------------------------- 원천 목록
def list_sources(devices=DEVICES):
    """([(경로, 기기, 유량>0)], {기기: 무유량 f_0 경로})"""
    out, silence = [], {}
    for dev in devices:
        d = os.path.join(SRC, dev)
        if not os.path.isdir(d):
            raise SystemExit(f"원천 폴더가 없습니다: {d}")
        for f in sorted(os.listdir(d)):
            m = FNAME.match(f)
            if not m:
                continue
            if int(m.group(2)) == 0:
                silence[dev] = os.path.join(d, f)
            else:
                out.append((os.path.join(d, f), dev, int(m.group(2))))
        if dev not in silence:
            raise SystemExit(f"{dev}: 무유량 기준 녹음(*_f_0_*.wav)이 없습니다. "
                             "녹음 체인 통제(neg_silence)에 필요합니다.")
    return out, silence


def split_flows(flows, rng):
    """유량 구간별 층화 분할. 10개 구간에서 7/2/1, 7/1/2 를 교대로."""
    out = {"train": [], "val": [], "test": []}
    flows = sorted(set(flows))
    for bi, i in enumerate(range(0, len(flows), 10)):
        blk = flows[i:i + 10]
        rng.shuffle(blk)
        n_tr = round(len(blk) * 0.7)
        n_va = (len(blk) - n_tr + (1 if bi % 2 == 0 else 0)) // 2
        out["train"] += blk[:n_tr]
        out["val"] += blk[n_tr:n_tr + n_va]
        out["test"] += blk[n_tr + n_va:]
    return out


def device_floor_db(sil_path):
    """기기 잡음바닥 = 무유량 녹음의 200ms 레벨 95퍼센타일."""
    y, _ = librosa.load(sil_path, sr=SR, mono=True)
    return float(np.percentile(frame_db(y, hop=SR // 5), 95))


# ---------------------------------------------------------------- 합성
def make_onset(stream, pre, rise_s, bg, snr_db):
    """앞 pre 샘플은 비우고 stream(WIN-pre 샘플)을 rise_s 동안 올려 얹은 뒤
    bg를 창 전체에 SNR(body 기준)로 섞는다. 양성/음성이 '같은 함수'를 쓴다."""
    body = np.asarray(stream[:WIN - pre], dtype=np.float32).copy()
    r = max(1, min(len(body), int(rise_s * SR)))
    body[:r] *= (0.5 - 0.5 * np.cos(np.pi * np.arange(r) / r)).astype(np.float32)
    out = np.zeros(WIN, dtype=np.float32)
    out[pre:pre + len(body)] = body
    scale = (rms(body) / rms(bg)) / (10 ** (snr_db / 20.0))
    return out + bg[:WIN].astype(np.float32) * scale


def mix_steady(clip, bg, snr_db):
    scale = (rms(clip) / rms(bg)) / (10 ** (snr_db / 20.0))
    return clip[:WIN].astype(np.float32) + bg[:WIN].astype(np.float32) * scale


def pump_am(x, rng):
    """연동펌프 맥동을 흉내 낸 주기 진폭변조 (기본파 + 2배음). 합성 음성에만 쓴다.
    반환: (변조된 신호, 기본파 Hz, 변조지수)"""
    f0 = 0.6 * rng.uniform(*AM_FLOW)
    m = rng.uniform(*AM_INDEX)
    m2 = m * rng.uniform(*AM_H2)
    ph1, ph2 = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
    t = np.arange(len(x)) / SR
    env = 1 + m * np.sin(2 * np.pi * f0 * t + ph1) + m2 * np.sin(4 * np.pi * f0 * t + ph2)
    return (x * env).astype(np.float32), f0, m


_EDGE_H = None


def _edge_response():
    """librosa 기본 리샘플러(soxr_hq) 48k -> 16k 한 번의 크기 응답 |H(f)|^2 (16k 격자).
    백색잡음으로 한 번 측정해 둔다."""
    global _EDGE_H
    if _EDGE_H is None:
        from scipy.signal import welch
        x = np.random.default_rng(0).standard_normal(48000 * 20).astype(np.float32)
        y = librosa.resample(x, orig_sr=48000, target_sr=SR)
        f, p = welch(y, fs=SR, nperseg=2048)
        _EDGE_H = (f, p / np.median(p[(f > 500) & (f < 6000)]))
    return _EDGE_H


def edge_match(x):
    """양성(48k/44.1k 원본)에는 리샘플 필터의 7.6kHz 급경사가 있다. dataset_v4도 대부분
    같은 리샘플을 한 번 거쳤지만, 16k 원본 소스는 그 경계가 없다.
    경계가 '없는' 재료에만 같은 응답을 한 번 입힌다. (무조건 왕복하면 두 번 걸려
    -65dB로 오히려 반대쪽 흔적이 생긴다: 실측 양성 -38dB)"""
    x = np.asarray(x, np.float32)
    if band_edge_db(x) < EDGE_DB_HAS:
        return x
    f, h2 = _edge_response()
    X = np.fft.rfft(x)
    g = np.sqrt(np.interp(np.fft.rfftfreq(len(x), 1 / SR), f, h2))
    return np.fft.irfft(X * g, n=len(x)).astype(np.float32)


EDGE_DB_HAS = -20.0     # 경계비가 이보다 낮으면 이미 리샘플 경계가 있다고 본다


def band_edge_db(x):
    """10log10( E(7.8~8kHz) / E(7.0~7.5kHz) ) — 리샘플 필터 '경계의 가파름'.
    고역이 원래 많은가(음향 차이)와 섞이지 않도록 바로 옆 대역끼리 비교한다.
    실측: Deusto 양성 -38dB, 16k 원본 백색잡음 -4dB."""
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return 10 * np.log10((X[f >= 7800].sum() + 1e-20)
                         / (X[(f >= 7000) & (f < 7500)].sum() + 1e-20))


# ---------------------------------------------------------------- dataset_v4 풀
def read_v4_manifest():
    p = os.path.join(V4, "manifest.csv")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def v4_path(r):
    return os.path.join(V4, r["split"], "fart" if r["label"] == "1" else "not_fart",
                        r["clip"])


def check_v4_complete(rows):
    """복사 중인 dataset_v4로 빌드하면 풀이 조용히 줄어든다. 먼저 전수 확인."""
    miss = [r["clip"] for r in rows if not os.path.exists(v4_path(r))]
    if miss:
        raise SystemExit(f"dataset_v4 클립 {len(miss)}/{len(rows)}개가 없습니다 "
                         f"(예: {miss[0]}). 복사가 끝났는지 확인하세요.")


class ClipPool:
    """dataset_v4 한 split 안에서만 1초 클립을 뽑는다 (split 누수 방지).
    전부 읽으면 수 GB라 무작위 부분집합만 메모리에 올린다."""

    def __init__(self, rows, rng, cache_size=600, name=""):
        self.rng = rng
        rows = list(rows)
        rng.shuffle(rows)
        self.items, tried = [], 0
        for r in rows:
            if len(self.items) >= cache_size:
                break
            tried += 1
            try:
                y, sr = sf.read(v4_path(r), dtype="float32")
            except Exception:
                continue
            if y.ndim > 1:
                y = y.mean(axis=1)
            if sr != SR or len(y) < WIN or rms(y) < SILENCE_RMS:
                continue
            self.items.append((y[:WIN], r))
        if name:
            print(f"  풀[{name}] {len(self.items)}개 적재 (시도 {tried})")
        if rows and not self.items:
            raise SystemExit(f"풀[{name}]: 클립을 하나도 읽지 못했습니다 ({V4})")

    def __len__(self):
        return len(self.items)

    def sample(self):
        return self.items[self.rng.randrange(len(self.items))]


# ---------------------------------------------------------------- 창 추출
def head_ok(y, st, med_db, floor_db=-np.inf):
    """시작 직후 200ms가 '끊김'이 아닌가. 양성/음성에 '같은 규칙'을 적용해야
    '시작 직후가 크다 = 소변'이라는 새 지름길이 생기지 않는다.
    저유량 물방울은 파일 중앙값이 잡음바닥 근처라 기기 잡음바닥 기준도 함께 본다."""
    h = db(y[st:st + SR // 5])
    return h >= med_db - QUIET_DB and h >= floor_db + FLOOR_MARGIN_DB


def onset_slots(y, rng, k, floor_db):
    """겹치지 않는 BODY_MAX 길이 슬롯 중 k개."""
    med = float(np.median(frame_db(y)))
    slots = list(range(0, len(y) - BODY_MAX + 1, BODY_MAX))
    rng.shuffle(slots)
    return [st for st in slots if head_ok(y, st, med, floor_db)][:k]


def steady_slots(y, rng, k):
    slots = list(range(0, len(y) - WIN + 1, WIN))
    rng.shuffle(slots)
    return slots[:k]


def neg_body(pool, rng, n, tries=30):
    """음성 시작음 재료: 1초 클립에서 n 샘플을 고르되 양성과 같은 끊김 규칙 적용."""
    for _ in range(tries):
        y, r = pool.sample()
        off = rng.randrange(0, WIN - n + 1)
        if head_ok(y, off, float(np.median(frame_db(y)))):
            return y[off:off + n], r
    return y[off:off + n], r      # 드물게 전부 실패하면 마지막 후보 (개수 유지)


def draw_pre(rng):
    return int(rng.uniform(*PRE_RANGE) * SR)


# ---------------------------------------------------------------- 미리보기
def preview(n=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(OUT_DIR, exist_ok=True)
    rng = random.Random(SEED)
    src, silence = list_sources()
    floors = {d: device_floor_db(p) for d, p in silence.items()}
    rows = read_v4_manifest()
    if rows:
        bgp = ClipPool([r for r in rows if r["label"] == "0" and r["kind"] == "random"],
                       rng, cache_size=60)
    else:
        bgp = None
        print("주의: dataset_v4가 없어 배경 없이(무음 배경) 양성만 미리봅니다.")

    picks = [src[i] for i in rng.sample(range(len(src)), n)]
    n_rows = len(picks) + (2 if bgp else 0)
    fig, axes = plt.subplots(n_rows, 1, figsize=(13, 2.0 * n_rows))
    axes = np.atleast_1d(axes)
    t = np.arange(WIN) / SR
    for ax, (path, dev, flow) in zip(axes, picks):
        y, _ = librosa.load(path, sr=SR, mono=True)
        st = onset_slots(y, rng, 1, floors[dev])[0]
        pre, rise = draw_pre(rng), rng.uniform(*RISE_MS) / 1000
        bg = bgp.sample()[0] if bgp else np.zeros(WIN, np.float32)
        snr = rng.uniform(*BG_SNR_RANGE)
        w = peak_normalize(make_onset(y[st:st + WIN - pre], pre, rise, bg, snr))
        name = f"preview_urine_{dev.split('_')[0].lower()}_f{flow:02d}.wav"
        sf.write(os.path.join(OUT_DIR, name), w, SR, subtype="PCM_16")
        ax.plot(t, w, lw=0.5, color="#2b6cb0")
        ax.axvline(pre / SR, color="tab:red", lw=1)
        ax.set_title(f"URINE onset  {dev} flow {flow} ml/s  onset {pre/SR:.2f}s  "
                     f"rise {rise*1000:.0f}ms  SNR {snr:.1f}dB", fontsize=9, loc="left")
        ax.set_yticks([])
    if bgp:
        for ax in axes[len(picks):]:
            pre, rise = draw_pre(rng), rng.uniform(*RISE_MS) / 1000
            body, r = neg_body(bgp, rng, WIN - pre)
            body, f0, m = pump_am(edge_match(body), rng)
            snr = rng.uniform(*BG_SNR_RANGE)
            w = peak_normalize(make_onset(body, pre, rise, bgp.sample()[0], snr))
            ax.plot(t, w, lw=0.5, color="#4a5568")
            ax.axvline(pre / SR, color="tab:red", lw=1)
            ax.set_title(f"NEG onset  {category(r['source_file'])}  onset {pre/SR:.2f}s  "
                         f"rise {rise*1000:.0f}ms  AM {f0:.1f}Hz x{m:.2f}  SNR {snr:.1f}dB",
                         fontsize=9, loc="left")
            ax.set_yticks([])
    plt.tight_layout()
    png = os.path.join(OUT_DIR, "preview_urine.png")
    plt.savefig(png, dpi=110)
    print(f"미리보기 그림: {png}")
    print(f"미리보기 클립: {OUT_DIR}\\preview_urine_*.wav ({len(picks)}개)")


# ---------------------------------------------------------------- 본 생성
HEADER = ["split", "label", "clip", "folder", "source_file", "group", "device", "flow",
          "start_sec", "onset_sec", "rise_ms", "mix_snr_db", "am_hz", "am_index",
          "bg_clip", "kind", "shape", "category"]


def build(devices=DEVICES):
    rows = read_v4_manifest()
    if rows is None:
        raise SystemExit(f"dataset_v4 manifest가 없습니다: {V4}\n"
                         "배경음/음성 시작음을 같은 split에서 뽑아야 하므로 필요합니다.")
    check_v4_complete(rows)
    excl = load_exclude()
    if excl:
        print(f"제외 목록 {len(excl)}개 적용 ({EXCLUDE_FILE})")

    # 원천 폴더 확인은 지우기 '전에' 한다. 원천이 없으면 여기서 멈추고(SystemExit),
    # 이미 만들어 둔 데이터셋은 그대로 남는다. (예전에는 지운 뒤에 확인해서 데이터셋만 사라졌다.)
    src, silence = list_sources(devices)

    # 이전 빌드의 wav/특징 캐시가 남아 있으면 manifest와 어긋난다 -> 이 스크립트 산출물만 비움
    for part in ("train", "val", "test"):
        shutil.rmtree(os.path.join(OUT_DIR, part), ignore_errors=True)
    for f in ("features_urine.npz", "features_urine_reverb.npz", "manifest.csv"):
        p = os.path.join(OUT_DIR, f)
        if os.path.exists(p):
            os.remove(p)

    rng = random.Random(SEED)
    floors = {d: device_floor_db(p) for d, p in silence.items()}
    print("기기 잡음바닥(f_0, 200ms p95):",
          {d: round(v, 1) for d, v in floors.items()})
    fsplit = split_flows([f for _, _, f in src], rng)
    print("유량 분할:", {k: sorted(v) for k, v in fsplit.items()})
    sil_audio = {d: librosa.load(p, sr=SR, mono=True)[0] for d, p in silence.items()}

    manifest = []
    for part in ("train", "val", "test"):
        prng = random.Random(f"{SEED}-{part}")     # hash()는 실행마다 달라 재현이 안 된다
        d = os.path.join(OUT_DIR, part)
        for sub in ("urine", "neg_onset", "neg_silence"):
            os.makedirs(os.path.join(d, sub), exist_ok=True)

        neg_rows = [r for r in rows if r["split"] == part and r["label"] == "0"
                    and r["source_file"] not in excl]
        bg_rows = [r for r in neg_rows if r["kind"] == "random"]
        if not bg_rows:
            raise SystemExit(f"[{part}] not_fart random 창이 없습니다.")
        print(f"\n[{part}]")
        bgp = ClipPool(bg_rows, prng, name="배경/일반")
        water_rows = [r for r in bg_rows if is_water(category(r["source_file"]))]
        waterp = ClipPool(water_rows, prng, name="물소리") if water_rows else None
        cats = collections.Counter(category(r["source_file"]) for r in bg_rows)
        print("  not_fart random 카테고리 상위: "
              + ", ".join(f"{c}({n})" for c, n in cats.most_common(12)))
        print("  물소리 계열로 인식: "
              + (", ".join(sorted({category(r['source_file']) for r in water_rows}))
                 if water_rows else "없음 -> 음성 시작음은 전부 일반 정상음에서"))

        def put(folder, name, w, meta):
            sf.write(os.path.join(d, folder, name), w, SR, subtype="PCM_16")
            row = {"split": part, "clip": name, "folder": folder, **meta}
            manifest.append([row.get(h, "") for h in HEADER])

        # ---- 양성: 시작음 + 정상상태
        n_on = n_st = n_skip = 0
        for path, dev, flow in [s for s in src if s[2] in fsplit[part]]:
            y, _ = librosa.load(path, sr=SR, mono=True)
            stem = os.path.splitext(os.path.basename(path))[0]
            base = {"label": 1, "source_file": os.path.basename(path),
                    "group": f"flow{flow:02d}", "device": dev, "flow": flow,
                    "category": dev}
            slots = onset_slots(y, prng, N_ONSET_PER_FILE, floors[dev])
            n_skip += N_ONSET_PER_FILE - len(slots)
            for j, st in enumerate(slots):
                pre, rise = draw_pre(prng), prng.uniform(*RISE_MS) / 1000
                snr = prng.uniform(*BG_SNR_RANGE)
                bg, br = bgp.sample()
                w = peak_normalize(make_onset(y[st:st + WIN - pre], pre, rise, bg, snr))
                put("urine", f"urine__{stem}__o{j:02d}.wav", w, {
                    **base, "start_sec": round(st / SR, 3), "onset_sec": round(pre / SR, 3),
                    "rise_ms": round(rise * 1000, 1), "mix_snr_db": round(snr, 1),
                    "bg_clip": br["clip"], "kind": "onset", "shape": "onset"})
                n_on += 1
            for j, st in enumerate(steady_slots(y, prng, N_STEADY_PER_FILE)):
                snr = prng.uniform(*BG_SNR_RANGE)
                bg, br = bgp.sample()
                w = peak_normalize(mix_steady(y[st:st + WIN], bg, snr))
                put("urine", f"urine__{stem}__s{j:02d}.wav", w, {
                    **base, "start_sec": round(st / SR, 3), "mix_snr_db": round(snr, 1),
                    "bg_clip": br["clip"], "kind": "steady", "shape": "steady"})
                n_st += 1

        # ---- 음성 시작음: 양성 시작음과 같은 개수, 같은 합성 + 같은 흔적(맥동/경계)
        p_w = min(WATER_FRAC, 2 * len(waterp) / max(n_on, 1)) if waterp else 0.0
        n_neg = n_neg_w = 0
        for j in range(n_on):
            use_w = prng.random() < p_w
            pre, rise = draw_pre(prng), prng.uniform(*RISE_MS) / 1000
            body, r = neg_body(waterp if use_w else bgp, prng, WIN - pre)
            body, f0, m = pump_am(edge_match(body), prng)
            snr = prng.uniform(*BG_SNR_RANGE)
            bg, br = bgp.sample()
            w = peak_normalize(make_onset(body, pre, rise, bg, snr))
            put("neg_onset", f"negonset__{os.path.splitext(r['clip'])[0]}__{j:05d}.wav", w, {
                "label": 0, "source_file": r["source_file"], "group": r["group"],
                "onset_sec": round(pre / SR, 3), "rise_ms": round(rise * 1000, 1),
                "mix_snr_db": round(snr, 1), "am_hz": round(f0, 2), "am_index": round(m, 3),
                "bg_clip": br["clip"], "kind": "neg_onset", "shape": "onset",
                "category": category(r["source_file"])})
            n_neg += 1
            n_neg_w += int(use_w)

        # ---- 녹음 체인 통제: Deusto 무유량 녹음 (이 split의 시간 구간만)
        a, b = (int(s * SR) for s in SIL_SPLIT_SEC[part])
        n_sil = 0
        devs = sorted(sil_audio)
        for j in range(int(n_on * SIL_ONSET_FRAC)):
            dev = devs[j % len(devs)]
            seg = sil_audio[dev][a:b]
            pre, rise = draw_pre(prng), prng.uniform(*RISE_MS) / 1000
            off = prng.randrange(0, len(seg) - (WIN - pre) + 1)
            body, f0, m = pump_am(seg[off:off + WIN - pre], prng)
            snr = prng.uniform(*BG_SNR_RANGE)
            bg, br = bgp.sample()
            w = peak_normalize(make_onset(body, pre, rise, bg, snr))
            put("neg_silence", f"negsil__{dev.split('_')[0].lower()}__o{j:05d}.wav", w, {
                "label": 0, "source_file": os.path.basename(silence[dev]),
                "group": f"silence_{dev}", "device": dev, "flow": 0,
                "start_sec": round((a + off) / SR, 3), "onset_sec": round(pre / SR, 3),
                "rise_ms": round(rise * 1000, 1), "mix_snr_db": round(snr, 1),
                "am_hz": round(f0, 2), "am_index": round(m, 3), "bg_clip": br["clip"],
                "kind": "neg_silence", "shape": "onset", "category": "deusto_silence"})
            n_sil += 1
        for j in range(int(n_st * SIL_STEADY_FRAC)):
            dev = devs[j % len(devs)]
            seg = sil_audio[dev][a:b]
            off = prng.randrange(0, len(seg) - WIN + 1)
            body, f0, m = pump_am(seg[off:off + WIN], prng)
            snr = prng.uniform(*BG_SNR_RANGE)
            bg, br = bgp.sample()
            w = peak_normalize(mix_steady(body, bg, snr))
            put("neg_silence", f"negsil__{dev.split('_')[0].lower()}__s{j:05d}.wav", w, {
                "label": 0, "source_file": os.path.basename(silence[dev]),
                "group": f"silence_{dev}", "device": dev, "flow": 0,
                "start_sec": round((a + off) / SR, 3), "mix_snr_db": round(snr, 1),
                "am_hz": round(f0, 2), "am_index": round(m, 3), "bg_clip": br["clip"],
                "kind": "neg_silence", "shape": "steady", "category": "deusto_silence"})
            n_sil += 1

        print(f"  [{part:5s}] 유량 {len(fsplit[part]):2d}개 | 시작음 {n_on:5d} "
              f"| 정상상태 {n_st:4d} | 음성시작음 {n_neg:5d} (물소리 {n_neg_w}, "
              f"목표비율 {p_w:.2f}) | 무유량 통제 {n_sil:4d} | 끊김으로 건너뜀 {n_skip}")

    with open(os.path.join(OUT_DIR, "manifest.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        w.writerows(manifest)
    # train_urine이 '같은 dataset_v4'로 학습하는지 확인하는 지문
    with open(os.path.join(OUT_DIR, "build_info.json"), "w", encoding="utf-8") as fh:
        json.dump({"v4_manifest_md5": md5(os.path.join(V4, "manifest.csv")),
                   "v4_dir": os.path.basename(V4), "devices": list(devices),
                   "exclude": sorted(excl), "seed": SEED,
                   "pre_range": PRE_RANGE, "rise_ms": RISE_MS,
                   "snr_db": BG_SNR_RANGE, "am_flow": AM_FLOW, "am_index": AM_INDEX},
                  fh, ensure_ascii=False, indent=1)
    print(f"\n총 {len(manifest)}개 클립 -> {OUT_DIR}")
    verify()


# ---------------------------------------------------------------- 검증
def verify():
    """지름길/누수 회귀 테스트. 기대값을 적어 두어 통과/실패를 바로 본다."""
    from sklearn.metrics import roc_auc_score
    from train_modulation import modulation_features, N_MOD

    with open(os.path.join(OUT_DIR, "manifest.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    print("\n" + "=" * 74)
    print("[1] split 구성")
    print("=" * 74)
    cnt = collections.Counter((r["split"], r["kind"]) for r in rows)
    for sp in ("train", "val", "test"):
        print(f"  {sp:5s}  시작음 {cnt[(sp, 'onset')]:5d}  정상상태 {cnt[(sp, 'steady')]:4d}  "
              f"음성시작음 {cnt[(sp, 'neg_onset')]:5d}  무유량통제 {cnt[(sp, 'neg_silence')]:4d}")

    print("\n" + "=" * 74)
    print("[2] 누수   기대: 유량 교집합 0, 무유량 녹음 시간구간 겹침 0, v4 지문 일치")
    print("=" * 74)
    g = collections.defaultdict(set)
    for r in rows:
        if r["label"] == "1":
            g[r["split"]].add(r["group"])
    ok = True
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        inter = g[a] & g[b]
        ok &= not inter
        print(f"  유량 {a:5s} ∩ {b:5s} = {len(inter):3d}   {'OK' if not inter else '!! 누수'}")
    def sil_len(r):      # 시작음형은 창의 onset_sec 뒤쪽만 원본에서 가져온다
        return WIN / SR - (float(r["onset_sec"]) if r["shape"] == "onset" else 0.0)

    for sp, (lo, hi) in SIL_SPLIT_SEC.items():
        bad = [r for r in rows if r["kind"] == "neg_silence" and r["split"] == sp and not
               (lo <= float(r["start_sec"]) and float(r["start_sec"]) + sil_len(r) <= hi + 1e-3)]
        ok &= not bad
        print(f"  무유량 {sp:5s} 구간 {lo:4.1f}~{hi:4.1f}s 밖 {len(bad):3d}   "
              f"{'OK' if not bad else '!! 누수'}")
    info_p = os.path.join(OUT_DIR, "build_info.json")
    if os.path.exists(info_p):
        with open(info_p, encoding="utf-8") as fh:
            info = json.load(fh)
        same = info["v4_manifest_md5"] == md5(os.path.join(V4, "manifest.csv"))
        ok &= same
        print(f"  dataset_v4 지문 {'일치' if same else '!! 불일치 -> 다시 빌드하세요'}")
    print(f"  -> {'통과' if ok else '실패'}")

    print("\n" + "=" * 74)
    print("[3] 합성 대칭성 (시작음 양성 vs 음성 시작음)  기대: AUC 0.5 근처 (|AUC-0.5|<0.15)")
    print("=" * 74)
    rng = random.Random(0)
    pos = [r for r in rows if r["kind"] == "onset"]
    neg = [r for r in rows if r["kind"] == "neg_onset"]
    ps = rng.sample(pos, min(600, len(pos)))
    ns = rng.sample(neg, min(600, len(neg)))
    n_base = None

    def meas(rs):
        out = collections.defaultdict(list)
        for r in rs:
            y, _ = sf.read(os.path.join(OUT_DIR, r["split"], r["folder"], r["clip"]),
                           dtype="float32")
            pre = int(float(r["onset_sec"]) * SR)
            out["pre"].append(20 * np.log10(rms(y[:pre]) / rms(y[pre:])))
            out["head"].append(20 * np.log10(rms(y[pre:pre + SR // 5]) / rms(y[:pre])))
            out["onset"].append(pre / SR)
            out["zero"].append(zero_run_frac(y))
            out["edge"].append(band_edge_db(y[pre:]))
            mf = modulation_features(y, mode="causal_zi")
            out["mod_peak"].append(mf[N_MOD - 3])       # 변조 피크 뾰족함 (펌프 맥동 흔적)
            out["rms"].append(rms(y))
        return {k: np.array(v) for k, v in out.items()}

    a, b = meas(ps), meas(ns)
    yy = np.r_[np.ones(len(ps)), np.zeros(len(ns))]
    checks = (("pre", "시작 전/후 에너지비(dB)", True),
              ("head", "시작 직후200ms/전 비(dB)", True),
              ("onset", "시작 위치(초)", True),
              ("zero", "연속 무음 비율(>=1ms)", True),
              ("edge", "7.8k+/7~7.5k 경계비(dB)", True),
              ("mod_peak", "변조 피크 뾰족함", False),
              ("rms", "RMS (피크정규화 후)", False))
    for key, nm, expect in checks:
        v = np.r_[a[key], b[key]]
        if np.ptp(v) == 0:
            print(f"  {nm:24s} 양쪽 모두 {v[0]:.3f} 로 동일  AUC 0.500  통과")
            continue
        auc = roc_auc_score(yy, v)
        flag = ("통과" if abs(auc - 0.5) < 0.15 else "실패 (합성 흔적이 새어 나감)") \
            if expect else "참고 (음향 차이일 수 있음)"
        print(f"  {nm:24s} 양성 중앙 {np.median(a[key]):8.3f}  음성 중앙 "
              f"{np.median(b[key]):8.3f}  AUC {auc:.3f}  {flag}")

    # 경계비는 '원래 dataset_v4 창'과도 비교한다: 16k 원본 소스가 섞였는지 확인
    v4r = [r for r in (read_v4_manifest() or []) if r["label"] == "0" and r["kind"] == "random"]
    if v4r:
        e4 = []
        for r in rng.sample(v4r, min(600, len(v4r))):
            y, _ = sf.read(v4_path(r), dtype="float32")
            e4.append(band_edge_db(y))
        v = np.r_[a["edge"], e4]
        auc = roc_auc_score(np.r_[np.ones(len(a["edge"])), np.zeros(len(e4))], v)
        print(f"  {'경계비: 시작음 vs v4 원본':22s} 양성 중앙 {np.median(a['edge']):8.3f}  "
              f"v4 중앙 {np.median(e4):8.3f}  AUC {auc:.3f}  "
              f"{'통과' if abs(auc - 0.5) < 0.15 else '주의: v4 원본과 대역 끝 모양이 다름'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--devices", nargs="+", default=list(DEVICES),
                    help="기본 Phone_1min Oppo_1min (Ultramic_1min은 클리핑)")
    a = ap.parse_args()
    if a.preview:
        preview(a.n)
    elif a.build:
        build(tuple(a.devices))
    elif a.verify:
        verify()
    else:
        print(__doc__)
