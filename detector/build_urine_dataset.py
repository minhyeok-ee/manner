"""
배뇨음 데이터셋 생성 (v1)
==========================
방귀(단발성) 대신 소변(연속음)을 대상으로 한다.

[원본] Audio_FlowDataset  — 연동 펌프로 만든 합성 배뇨음
  · 유량 1~50 ml/s 를 3기기(Ultramic 192k / Phone 48k / Oppo 44.1k)로 동시 녹음
  · 각 60초 정상상태 · 총 150파일 = 2.5시간
  · 기기별 무음 참조 30초 1개씩 (같은 방, 같은 마이크, 배뇨음만 없음)

[방귀와 달라지는 점]
  방귀는 단발성이라 '소리가 나는 순간'을 찾아 잘라내야 했다.
  배뇨음은 60초 내내 이어지는 연속음이므로 이벤트 검출이 불필요하고,
  균일 랜덤 창으로 추출한다. 처리가 오히려 단순해진다.

[핵심 위험 — 녹음 환경 혼동]
  양성은 스페인 실험실 화장실, 음성은 한국 현장 녹음이다.
  실측 결과 '배뇨음이 전혀 없는' 두 그룹(데이터셋 무음 vs 한국 배경음)을
  녹음 환경만으로 AUC 0.9693 으로 구분할 수 있었다.
  그대로 학습시키면 모델이 배뇨음이 아니라 '어느 방에서 녹음했는가'를 배운다.

  [1차 시도 실패 기록]
   양성·무음만 배경음과 합성하고 한국 배경음은 단독으로 두었더니,
   모델이 '두 녹음이 섞였는가'만으로 구분 가능해져 AUC 가 0.9907 로 오히려 올랐다.
   무음 패딩 함정과 같은 '비대칭 처리' 실수였다.
   -> 모든 클립을 예외 없이 '전경 + 배경' 구조로 통일했다.

  네 겹으로 방어한다:
   1) 대칭 합성     — 모든 클립이 전경+배경 구조. 전경만 다르고 처리는 동일
   2) 무음을 음성으로 — 데이터셋 무음(같은 방·같은 기기)을 음성 샘플에 포함
   3) 랜덤 EQ       — 양쪽에 동일 적용해 고정된 기기·룸 스펙트럼 서명을 파괴
   4) 랜덤 잔향     — 룸 서명을 추가로 흐림
  생성 후 verify_urine_dataset.py 로 방어가 실제로 작동했는지 재측정할 것.

[그룹 분할]
  같은 유량을 3기기로 동시 녹음했으므로 유량이 곧 독립 단위다.
  또한 인접 유량(24 vs 25 ml/s)은 음향적으로 거의 같으므로,
  10단위 구간마다 연속 블록으로 train/val/test 를 나눈다.

실행:
    python build_urine_dataset.py --preview
    python build_urine_dataset.py --build
"""

import os
import re
import csv
import glob
import random
import argparse

import numpy as np
import librosa
import soundfile as sf

import paths

SRC_POS = os.path.join(paths.RAW, "urine")
SRC_NEG = paths.RAW_NEG
OUT_DIR = paths.dataset("urine_v1")

SR = 16000
WIN_SEC = 1.0
WIN = int(SR * WIN_SEC)

POS_WIN_PER_FILE = 40        # 유량파일 1개당 양성 창 (150파일 -> 6,000)
NEG_RANDOM_WIN = 2           # 한국 배경음 파일당 균일 랜덤 창
NEG_EVENT_WIN = 1            # 한국 배경음 파일당 이벤트 중심 창 (하드 네거티브)
SIL_WIN_TOTAL = 1000         # 데이터셋 무음에서 만들 음성 창 수

BG_SNR_RANGE = (0.0, 18.0)   # 배경 대비 배뇨음 SNR(dB)
SIL_SNR_RANGE = (0.0, 18.0)  # 무음도 같은 분포로 얹어야 대칭이 유지된다

EQ_DB = 6.0                  # 랜덤 EQ 최대 변형폭
RIR_PROB = 0.5               # 랜덤 잔향 적용 확률
RT60_RANGE = (0.2, 0.9)
DRR_RANGE = (3.0, 15.0)

SILENCE_RMS = 1e-4
SEED = 42
VALID_EXT = (".wav", ".flac", ".mp3", ".ogg", ".m4a")

# 이벤트 검출(하드 네거티브용)은 방귀 파이프라인 것을 그대로 쓴다
from build_dataset import detect_events, place_window, NEG_PEAK_PROM_DB
from robustness import make_rir, apply_rir


# ------------------------------------------------------------------ 유틸
def peak_norm(y, t=0.95):
    p = np.max(np.abs(y))
    return y / p * t if p > 0 else y


def flow_of(path):
    """파일명에서 유량(ml/s)을 뽑는다. oppo_f_24_60s.wav -> 24"""
    m = re.search(r"_f_(\d+)_", os.path.basename(path))
    return int(m.group(1)) if m else None


def device_of(path):
    return os.path.basename(os.path.dirname(path)).replace("_1min", "")


def random_eq(y, rng, max_db=EQ_DB):
    """부드러운 무작위 스펙트럼 곡선을 곱해 기기·룸 서명을 흐린다.

    고정된 주파수 응답이 클래스 단서가 되는 것을 막는 것이 목적이므로,
    양성·음성 구분 없이 동일한 분포로 적용해야 한다.
    """
    n = len(y)
    Y = np.fft.rfft(y)
    f = np.fft.rfftfreq(n, 1 / SR)
    # 로그 주파수축에 제어점 6개를 두고 보간 -> 완만한 곡선
    ctrl_f = np.geomspace(50, SR / 2, 6)
    # random.Random 에는 size 인자가 없다 (numpy 문법과 혼동 주의)
    ctrl_g = np.array([rng.uniform(-max_db, max_db) for _ in range(6)])
    g_db = np.interp(np.log(np.maximum(f, 1.0)), np.log(ctrl_f), ctrl_g)
    return np.fft.irfft(Y * 10 ** (g_db / 20.0), n=n).astype(np.float32)


def maybe_reverb(y, rng):
    if rng.random() > RIR_PROB:
        return y
    rt60 = rng.uniform(*RT60_RANGE)
    drr = rng.uniform(*DRR_RANGE)
    return apply_rir(y, make_rir(rt60, sr=SR, drr_db=drr,
                                 seed=int(rng.random() * 1e6)))


def mix(fg, bg, snr_db):
    """fg 를 bg 위에 지정 SNR 로 얹는다. 길이는 WIN 으로 맞춘다."""
    out = np.zeros(WIN, dtype=np.float32)
    out[:min(len(fg), WIN)] = fg[:WIN]
    p_f = np.sqrt(np.mean(out ** 2)) + 1e-10
    p_b = np.sqrt(np.mean(bg ** 2)) + 1e-10
    return out + bg * ((p_f / p_b) / (10 ** (snr_db / 20.0)))


class BackgroundPool:
    """split 별로 분리된 한국 배경음 제공자."""

    def __init__(self, files, rng, cache=35):
        self.files, self.rng, self.cache, self.buf = files, rng, cache, []

    def _fill(self):
        for _ in range(min(self.cache, len(self.files))):
            try:
                y, _ = librosa.load(os.path.join(SRC_NEG,
                                                 self.rng.choice(self.files)),
                                    sr=SR, mono=True)
            except Exception:
                continue
            if len(y) >= WIN:
                self.buf.append(y)

    def sample(self):
        if not self.buf:
            self._fill()
        if not self.buf:
            return np.zeros(WIN, dtype=np.float32)
        y = self.buf[self.rng.randrange(len(self.buf))]
        s = self.rng.randrange(0, len(y) - WIN + 1)
        return y[s:s + WIN]


# ------------------------------------------------------------------ 분할
def split_flows():
    """유량을 10단위 구간마다 연속 블록으로 나눈다.

    인접 유량은 음향적으로 거의 같으므로 무작위 분할은 누수가 된다.
    구간마다 나누면 전 유량 범위를 고르게 덮으면서 블록 경계에서만
    인접이 발생한다.
    """
    out = {"train": [], "val": [], "test": []}
    for base in range(0, 50, 10):
        for i in range(1, 11):
            f = base + i
            if f > 50:
                break
            part = "train" if i <= 7 else ("val" if i == 8 else "test")
            out[part].append(f)
    return out


def split_neg(files, rng):
    groups = {}
    for f in files:
        stem = os.path.splitext(f)[0]
        groups.setdefault(stem.split("_")[0], []).append(f)
    keys = sorted(groups)
    rng.shuffle(keys)
    n = len(keys)
    out = {"train": [], "val": [], "test": []}
    for i, k in enumerate(keys):
        part = ("train" if i < int(n * .70)
                else ("val" if i < int(n * .85) else "test"))
        out[part].extend(groups[k])
    return out


# ------------------------------------------------------------------ 미리보기
def preview():
    rng = random.Random(SEED)
    fs = sorted(glob.glob(os.path.join(SRC_POS, "*", "*.wav")))
    pos = [f for f in fs if flow_of(f) not in (None, 0)]
    sil = [f for f in fs if flow_of(f) == 0]
    sp = split_flows()
    print(f"양성 파일 {len(pos)}개 · 무음 참조 {len(sil)}개")
    print(f"기기: {sorted(set(device_of(f) for f in pos))}")
    print(f"\n유량 분할  train {len(sp['train'])}개  "
          f"val {len(sp['val'])}개  test {len(sp['test'])}개")
    for k in ("train", "val", "test"):
        print(f"  {k:5s} {sp[k]}")
    print(f"\n예상 생성량")
    print(f"  양성   {len(pos)} 파일 x {POS_WIN_PER_FILE} = {len(pos)*POS_WIN_PER_FILE:,}창")
    nneg = len(os.listdir(SRC_NEG))
    print(f"  음성   한국 배경음 {nneg} 파일 x {NEG_RANDOM_WIN+NEG_EVENT_WIN} "
          f"≈ {nneg*(NEG_RANDOM_WIN+NEG_EVENT_WIN):,}창  +  무음 {SIL_WIN_TOTAL}창")


# ------------------------------------------------------------------ 생성
def build():
    rng = random.Random(SEED)
    fs = sorted(glob.glob(os.path.join(SRC_POS, "*", "*.wav")))
    pos_files = [f for f in fs if flow_of(f) not in (None, 0)]
    sil_files = [f for f in fs if flow_of(f) == 0]
    neg_files = sorted(f for f in os.listdir(SRC_NEG)
                       if f.lower().endswith(VALID_EXT))

    flow_split = split_flows()
    neg_split = split_neg(neg_files, rng)
    flow_part = {f: p for p, fl in flow_split.items() for f in fl}

    # 무음 참조는 시간축으로 3등분해 split 에 배분 (파일이 3개뿐이므로)
    manifest = []
    for part in ("train", "val", "test"):
        for cls in ("urine", "not_urine"):
            os.makedirs(os.path.join(OUT_DIR, part, cls), exist_ok=True)

    prng = random.Random(SEED + 7)
    pools = {p: BackgroundPool(neg_split[p], random.Random(SEED + hash(p) % 999))
             for p in ("train", "val", "test")}
    counts = {p: [0, 0] for p in ("train", "val", "test")}

    # ---------------- 양성: 배뇨음
    for f in pos_files:
        flow = flow_of(f)
        part = flow_part.get(flow)
        if part is None:
            continue
        try:
            y, _ = librosa.load(f, sr=SR, mono=True)
        except Exception:
            continue
        if len(y) < WIN:
            continue
        dev = device_of(f)
        starts = prng.sample(range(0, len(y) - WIN + 1),
                             min(POS_WIN_PER_FILE, len(y) - WIN + 1))
        for j, s in enumerate(sorted(starts)):
            w = y[s:s + WIN].copy()
            w = random_eq(w, prng)
            w = maybe_reverb(w, prng)
            snr = prng.uniform(*BG_SNR_RANGE)
            w = peak_norm(mix(w, pools[part].sample(), snr))
            if np.sqrt(np.mean(w ** 2)) < SILENCE_RMS:
                continue
            name = f"urine__{dev}_f{flow:02d}__w{j:02d}.wav"
            sf.write(os.path.join(OUT_DIR, part, "urine", name), w, SR,
                     subtype="PCM_16")
            manifest.append([part, 1, name, os.path.basename(f), f"flow{flow:02d}",
                             dev, flow, round(s / SR, 2), round(snr, 1), "urine"])
            counts[part][0] += 1

    # ---------------- 음성 A: 데이터셋 무음 (같은 방·같은 기기)
    per_file = max(1, SIL_WIN_TOTAL // max(len(sil_files), 1))
    for f in sil_files:
        try:
            y, _ = librosa.load(f, sr=SR, mono=True)
        except Exception:
            continue
        dev = device_of(f)
        n = len(y)
        for j in range(per_file):
            # 시간 3등분으로 split 배분 -> 같은 구간이 여러 split 에 걸치지 않음
            part = ("train" if j % 10 < 7 else ("val" if j % 10 == 7 else "test"))
            lo, hi = {"train": (0, .7), "val": (.7, .85), "test": (.85, 1.)}[part]
            a, b = int(n * lo), max(int(n * hi) - WIN, int(n * lo) + 1)
            if b <= a:
                continue
            s = prng.randrange(a, b)
            w = y[s:s + WIN].copy()
            if len(w) < WIN:
                continue
            w = random_eq(w, prng)
            w = maybe_reverb(w, prng)
            snr = prng.uniform(*SIL_SNR_RANGE)
            w = peak_norm(mix(w, pools[part].sample(), snr))
            if np.sqrt(np.mean(w ** 2)) < SILENCE_RMS:
                continue
            name = f"sil__{dev}__w{j:03d}.wav"
            sf.write(os.path.join(OUT_DIR, part, "not_urine", name), w, SR,
                     subtype="PCM_16")
            manifest.append([part, 0, name, os.path.basename(f), f"sil_{dev}_{part}",
                             dev, 0, round(s / SR, 2), round(snr, 1), "silence"])
            counts[part][1] += 1

    # ---------------- 음성 B: 한국 배경음 (랜덤 + 이벤트 중심)
    for part in ("train", "val", "test"):
        for f in neg_split[part]:
            try:
                y, _ = librosa.load(os.path.join(SRC_NEG, f), sr=SR, mono=True)
            except Exception:
                continue
            if len(y) < WIN:
                continue
            stem = os.path.splitext(f)[0]
            picks = []
            for span in detect_events(y, prominence=NEG_PEAK_PROM_DB,
                                      max_events=NEG_EVENT_WIN):
                picks.append((place_window(y, span)[0], "event"))
            k = min(NEG_RANDOM_WIN, max(1, len(y) // WIN))
            for s in prng.sample(range(0, len(y) - WIN + 1),
                                 min(k, len(y) - WIN + 1)):
                picks.append((s, "random"))
            for j, (s, kind) in enumerate(picks):
                w = y[s:s + WIN].copy()
                if len(w) < WIN:
                    continue
                w = random_eq(w, prng)
                w = maybe_reverb(w, prng)
                # 양성·무음과 동일하게 배경음을 합성한다.
                # 이 단계를 빠뜨리면 '섞였는가'가 클래스 단서가 된다(1차 시도 실패).
                snr = prng.uniform(*BG_SNR_RANGE)
                w = peak_norm(mix(w, pools[part].sample(), snr))
                if np.sqrt(np.mean(w ** 2)) < SILENCE_RMS:
                    continue
                name = f"bg__{stem}__{kind[0]}{j:02d}.wav"
                sf.write(os.path.join(OUT_DIR, part, "not_urine", name), w, SR,
                         subtype="PCM_16")
                manifest.append([part, 0, name, f, stem.split("_")[0],
                                 "field", -1, round(s / SR, 2), round(snr, 1), kind])
                counts[part][1] += 1

    with open(os.path.join(OUT_DIR, "manifest.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "label", "clip", "source_file", "group",
                    "device", "flow", "start_sec", "mix_snr_db", "kind"])
        w.writerows(manifest)

    print("\n생성 결과")
    for p in ("train", "val", "test"):
        a, b = counts[p]
        print(f"  {p:5s}  urine {a:6d}   not_urine {b:6d}   "
              f"(양성 {a/max(a+b,1)*100:.1f}%)")
    print(f"\n총 {len(manifest):,}개 클립 -> {OUT_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    if a.preview:
        preview()
    elif a.build:
        build()
    else:
        print(__doc__)
