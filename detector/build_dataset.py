"""
이벤트 기반 데이터셋 생성 파이프라인 v3
=========================================
기존 preprocess_audio.py의 문제를 해결한 재작성 버전.

[기존 문제]
  1. fart는 트림 후 0으로 패딩, not_fart는 연속 절단 -> 클래스마다 처리가 달라서
     "무음 패딩 비율"만으로 AUC 0.99가 나오는 지름길(shortcut)이 생겼음
  2. 긴 원본 하나가 청크 수십 개로 쪼개지는데 무작위 분할을 해서
     같은 녹음의 형제 청크가 train/test에 동시에 들어감 (그룹 누수)
  3. 출처 파일명을 덮어써서 그룹 분할 자체가 불가능했음

[이번 설계]
  - 양성(fart): RMS 포락선으로 실제 이벤트 구간을 찾아 그 순간을 잘라냄
                (측정 결과 이벤트는 클립의 38%에 불과 -> 고정창 절단은 부적합)
  - 음성(not_fart): 정상 신호(이벤트가 클립의 98%)이므로 균일 랜덤 창
  - 창이 모자라면 0이 아니라 "실제 배경음"으로 채움 -> 패딩 지름길 원천 차단
  - 원본 파일명을 group으로 보존 -> GroupShuffleSplit 가능
  - split을 먼저 나눈 뒤 각 split 내부의 배경음만 사용 -> 배경음 누수 방지

사용법:
    python build_dataset.py --preview      # 검출 품질 눈으로 확인 (권장: 먼저 실행)
    python build_dataset.py --build        # 전체 데이터셋 생성
"""

import os
import paths
import argparse
import random
import csv
import numpy as np
import librosa
import soundfile as sf

# ---------------------------------------------------------------- 설정
BASE = os.path.dirname(os.path.abspath(__file__))
SRC_POS = paths.RAW_POS
SRC_NEG = paths.RAW_NEG
OUT_DIR = paths.DATASET          # 기본 dataset_v4. 다른 스크립트처럼 FART_DS 를 따른다
                                 # (고정해 두면 FART_DS 로 시험 빌드할 때 실제 v4와 그 캐시를 덮어쓴다)

SR = 16000
WIN_SEC = 1.0
WIN = int(SR * WIN_SEC)

FRAME, HOP = 400, 160            # 25ms 분석창 / 10ms 홉
DROP_DB = 20.0                   # 피크 대비 이 값만큼 떨어지면 이벤트 종료로 간주
ONSET_POS = 0.20                 # 이벤트 시작을 창의 몇 % 지점에 놓을지 (앞부분 여유)
MIN_EVENT_SEC = 0.05             # 이보다 짧으면 검출 실패로 처리

# 한 파일에 방귀가 여러 번 들어있는 경우가 많아 다중 이벤트로 검출한다
PEAK_REL_DB = 15.0               # 전역 피크 대비 이 안에 드는 피크만 이벤트로 인정
PEAK_PROM_DB = 6.0               # 잔물결을 이벤트로 오인하지 않도록 최소 돌출도
MIN_SEP_SEC = 0.25               # 이벤트 간 최소 간격
MAX_EVENTS_PER_FILE = 6          # 긴 파일 하나가 데이터셋을 지배하지 않도록 상한

NEG_WIN_PER_FILE = 8             # 긴 녹음 하나가 데이터셋을 지배하지 않도록 상한

# [하드 네거티브] 절제 실험 결과 에너지 7차원만으로 full의 95.2%가 나왔다.
# 양성=과도 버스트 / 음성=정상 배경음 구도라 모델이 "방귀"가 아니라 "갑작스러움"만
# 배웠다는 뜻. 그래서 음성 쪽에도 이벤트 검출을 돌려 '방귀가 아닌 과도 소리'
# (발소리, 문소리 등)를 섞어 넣는다. 이게 없으면 실제 화장실에서 오작동한다.
NEG_EVENT_WIN = 4                # 파일당 이벤트 중심(하드) 음성 창 개수
NEG_RANDOM_WIN = 4               # 파일당 균일 랜덤(정상 배경) 음성 창 개수
NEG_PEAK_PROM_DB = 9.0           # 음성 이벤트는 더 엄격하게: 진짜 과도음만
SILENCE_RMS = 1e-4               # 디지털 무음만 걸러내는 아주 낮은 기준 (양 클래스 동일)

BG_MIX_PROB = 1.0                # 양성 샘플에 배경음을 섞을 확률
BG_SNR_RANGE = (5.0, 20.0)       # 배경 대비 이벤트 SNR (dB)

SPLIT = (0.70, 0.15, 0.15)       # train / val / test (원본 파일 단위로 분할)
SEED = 42
VALID_EXT = (".wav", ".mp3", ".flac", ".ogg", ".m4a")


# ---------------------------------------------------------------- 유틸
def list_audio(folder):
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(VALID_EXT))


def load(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y


def rms_db(y):
    r = librosa.feature.rms(y=y, frame_length=FRAME, hop_length=HOP)[0]
    return 20 * np.log10(r + 1e-10)


def peak_normalize(y, target=0.95):
    p = np.max(np.abs(y))
    return y / p * target if p > 0 else y


def group_of(fname, label):
    """같은 녹음/세션에서 나온 것들을 하나의 그룹으로 묶는다.
    not_fart는 파일명 앞부분이 녹음자/세션 ID라서 그것으로 묶어 더 보수적으로 처리."""
    stem = os.path.splitext(fname)[0]
    if label == 0 and "_" in stem:
        return stem.split("_")[0]
    return stem


# ---------------------------------------------------------------- 이벤트 검출
def detect_events(y, prominence=PEAK_PROM_DB, max_events=MAX_EVENTS_PER_FILE):
    """RMS 포락선에서 이벤트를 '여러 개' 찾는다.

    한 파일에 방귀가 7번 들어있는 경우도 있어서, 전역 피크 하나만 잡으면
    나머지를 통째로 버리게 된다. 그래서 조건을 만족하는 모든 피크를 찾고
    각각 DROP_DB 경계까지 확장한 뒤 겹치는 구간을 병합한다.

    반환: [(시작 샘플, 끝 샘플), ...]  (검출 실패 시 빈 리스트)"""
    from scipy.signal import find_peaks

    if len(y) < FRAME * 2:
        return []
    db = rms_db(y)
    if not np.isfinite(db).any():
        return []

    gmax = db.max()
    peaks, _ = find_peaks(db,
                          height=gmax - PEAK_REL_DB,
                          prominence=prominence,
                          distance=max(1, int(MIN_SEP_SEC * SR / HOP)))
    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(db))])

    # 돌출도가 큰 순서로 상한만큼만 취한 뒤 시간순 정렬
    if len(peaks) > max_events:
        peaks = peaks[np.argsort(db[peaks])[::-1][:max_events]]
    peaks = np.sort(peaks)

    thr = gmax - DROP_DB
    spans = []
    for p in peaks:
        a = b = int(p)
        while a > 0 and db[a - 1] >= thr:
            a -= 1
        while b < len(db) - 1 and db[b + 1] >= thr:
            b += 1
        s, e = a * HOP, min(len(y), (b + 1) * HOP)
        if (e - s) / SR >= MIN_EVENT_SEC:
            spans.append((s, e))

    # 겹치거나 맞닿은 구간 병합
    merged = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def place_window(y, span):
    """이벤트 시작이 창의 ONSET_POS 지점에 오도록 1초 창 위치를 정한다.
    반환: (창 시작 인덱스, 원본에서 실제로 가져온 구간)"""
    s, _ = span
    start = int(s - WIN * ONSET_POS)
    start = max(0, min(start, max(0, len(y) - WIN)))
    return start, y[start:start + WIN]


def mix_background(clip, bg, snr_db):
    """clip(이벤트)을 bg(배경) 위에 지정 SNR로 얹는다. 길이는 WIN으로 맞춰짐."""
    out = np.zeros(WIN, dtype=np.float32)
    out[:len(clip)] = clip[:WIN]

    p_sig = np.sqrt(np.mean(out ** 2)) + 1e-10
    p_bg = np.sqrt(np.mean(bg ** 2)) + 1e-10
    scale = (p_sig / p_bg) / (10 ** (snr_db / 20.0))
    return out + bg * scale


# ---------------------------------------------------------------- 배경음 풀
class BackgroundPool:
    """split별로 분리된 배경음 제공자. 배경음이 split 경계를 넘지 않게 한다."""

    def __init__(self, files, rng, cache_size=40):
        self.files = files
        self.rng = rng
        self.cache = []
        self.cache_size = cache_size

    def _fill(self):
        for _ in range(min(self.cache_size, len(self.files))):
            f = self.rng.choice(self.files)
            try:
                y = load(os.path.join(SRC_NEG, f))
            except Exception:
                continue
            if len(y) >= WIN:
                self.cache.append(y)

    def sample(self):
        if not self.cache:
            self._fill()
        if not self.cache:
            return np.zeros(WIN, dtype=np.float32)
        y = self.cache[self.rng.randrange(len(self.cache))]
        st = self.rng.randrange(0, len(y) - WIN + 1)
        return y[st:st + WIN]


# ---------------------------------------------------------------- split
def split_groups(files, label, rng):
    groups = {}
    for f in files:
        groups.setdefault(group_of(f, label), []).append(f)
    keys = sorted(groups)
    rng.shuffle(keys)
    n = len(keys)
    n_tr = int(n * SPLIT[0])
    n_va = int(n * (SPLIT[0] + SPLIT[1]))
    out = {"train": [], "val": [], "test": []}
    for i, k in enumerate(keys):
        part = "train" if i < n_tr else ("val" if i < n_va else "test")
        out[part].extend(groups[k])
    return out


# ---------------------------------------------------------------- 미리보기
def preview(n=8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(OUT_DIR, exist_ok=True)
    rng = random.Random(SEED)
    files = list_audio(SRC_POS)
    picks, tried = [], 0
    # 다중 이벤트 검출이 잘 되는지 보려면 긴 파일도 섞여야 하므로 절반은 2초 이상에서 고른다
    while len(picks) < n and tried < n * 40:
        tried += 1
        f = rng.choice(files)
        try:
            y = load(os.path.join(SRC_POS, f))
        except Exception:
            continue
        spans = detect_events(y)
        if not spans:
            continue
        want_long = len(picks) % 2 == 1
        if want_long and len(y) / SR < 2.0 and tried < n * 30:
            continue
        picks.append((f, y, spans))

    fig, axes = plt.subplots(len(picks), 1, figsize=(13, 2.1 * len(picks)))
    if len(picks) == 1:
        axes = [axes]
    for ax, (f, y, spans) in zip(axes, picks):
        t = np.arange(len(y)) / SR
        ax.plot(t, y, lw=0.5, color="#4a5568")
        for i, sp in enumerate(spans):
            s, e = sp
            ax.axvspan(s / SR, e / SR, color="tab:red", alpha=0.22,
                       label="detected event" if i == 0 else None)
            st, clip = place_window(y, sp)
            ax.axvspan(st / SR, (st + WIN) / SR, facecolor="none",
                       edgecolor="tab:blue", lw=1.6,
                       label="extracted 1s window" if i == 0 else None)
            sf.write(os.path.join(
                OUT_DIR, f"preview_{os.path.splitext(f)[0]}_e{i}.wav"),
                peak_normalize(clip), SR, subtype="PCM_16")
        ax.set_title(f"{f}   source {len(y)/SR:.2f}s   events={len(spans)}",
                     fontsize=9, loc="left")
        ax.set_xlim(0, max(len(y) / SR, WIN / SR))
        ax.set_yticks([])
        ax.legend(fontsize=7, loc="upper right")

    plt.tight_layout()
    out_png = os.path.join(OUT_DIR, "preview_events.png")
    plt.savefig(out_png, dpi=110)
    print(f"미리보기 그림: {out_png}")
    print(f"미리보기 클립: {OUT_DIR}\\preview_*.wav ({len(picks)}개)")


# ---------------------------------------------------------------- 본 생성
def build():
    rng = random.Random(SEED)
    pos_files = list_audio(SRC_POS)
    neg_files = list_audio(SRC_NEG)
    pos_split = split_groups(pos_files, 1, rng)
    neg_split = split_groups(neg_files, 0, rng)

    manifest = []
    stats = {}

    # 클립을 다시 만들면 특징 캐시(*.npz)는 낡은 것이 된다. 학습 스크립트들이 캐시를
    # '있기만 하면' 재사용하므로 여기서 지워 두어야 낡은 특징으로 학습하지 않는다.
    if os.path.isdir(OUT_DIR):
        for f in os.listdir(OUT_DIR):
            if f.endswith(".npz"):
                os.remove(os.path.join(OUT_DIR, f))

    for part in ("train", "val", "test"):
        d = os.path.join(OUT_DIR, part)
        os.makedirs(os.path.join(d, "fart"), exist_ok=True)
        os.makedirs(os.path.join(d, "not_fart"), exist_ok=True)

        # hash(str)은 파이썬 실행마다 값이 달라(PYTHONHASHSEED) 같은 데이터셋을 다시 만들 수 없었다.
        # 문자열 시드는 실행과 무관하게 같은 난수열을 준다.
        prng = random.Random(f"{SEED}-{part}")
        bg = BackgroundPool(neg_split[part], prng)

        n_pos = n_neg = n_fail = 0

        # ---- 양성: 이벤트 검출 후 그 순간을 잘라냄
        for f in pos_split[part]:
            try:
                y = load(os.path.join(SRC_POS, f))
            except Exception:
                n_fail += 1
                continue
            spans = detect_events(y)
            if not spans:
                n_fail += 1
                continue
            stem = os.path.splitext(f)[0]
            for i, span in enumerate(spans):
                st, clip = place_window(y, span)
                if len(clip) < WIN or prng.random() < BG_MIX_PROB:
                    snr = prng.uniform(*BG_SNR_RANGE)
                    clip = mix_background(clip, bg.sample(), snr)
                else:
                    snr = None
                clip = peak_normalize(clip)
                if np.sqrt(np.mean(clip ** 2)) < SILENCE_RMS:
                    continue

                name = f"fart__{stem}__e{i:02d}.wav"
                sf.write(os.path.join(d, "fart", name), clip, SR,
                         subtype="PCM_16")
                manifest.append([part, 1, name, f, group_of(f, 1),
                                 round(st / SR, 3),
                                 round((span[1] - span[0]) / SR, 3),
                                 "" if snr is None else round(snr, 1), "event"])
                n_pos += 1

        # ---- 음성: 하드(이벤트 중심) + 정상 배경(균일 랜덤) 두 종류를 섞는다
        n_hard = 0
        for f in neg_split[part]:
            try:
                y = load(os.path.join(SRC_NEG, f))
            except Exception:
                n_fail += 1
                continue
            if len(y) < WIN:
                continue
            stem = os.path.splitext(f)[0]
            picked = []          # (시작샘플, 종류)

            # (a) 하드 네거티브: 방귀가 아닌 과도음 순간
            for span in detect_events(y, prominence=NEG_PEAK_PROM_DB,
                                      max_events=NEG_EVENT_WIN):
                st, _ = place_window(y, span)
                picked.append((st, "event"))

            # (b) 정상 배경음: 균일 랜덤
            k = min(NEG_RANDOM_WIN, max(1, len(y) // WIN))
            for st in prng.sample(range(0, len(y) - WIN + 1),
                                  min(k, len(y) - WIN + 1)):
                picked.append((st, "random"))

            for j, (st, kind) in enumerate(picked):
                clip = y[st:st + WIN]
                if len(clip) < WIN or np.sqrt(np.mean(clip ** 2)) < SILENCE_RMS:
                    continue
                clip = peak_normalize(clip)
                name = f"notfart__{stem}__{kind[0]}{j:02d}.wav"
                sf.write(os.path.join(d, "not_fart", name), clip, SR,
                         subtype="PCM_16")
                manifest.append([part, 0, name, f, group_of(f, 0),
                                 round(st / SR, 3), "", "", kind])
                n_neg += 1
                if kind == "event":
                    n_hard += 1

        stats[part] = (n_pos, n_neg, n_fail)
        print(f"[{part:5s}] fart {n_pos:6d} | not_fart {n_neg:6d} "
              f"(하드 {n_hard}) | 실패 {n_fail}")

    with open(os.path.join(OUT_DIR, "manifest.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "label", "clip", "source_file", "group",
                    "start_sec", "event_sec", "mix_snr_db", "kind"])
        w.writerows(manifest)

    print(f"\n총 {len(manifest)}개 클립 -> {OUT_DIR}")
    print(f"manifest: {os.path.join(OUT_DIR, 'manifest.csv')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true", help="검출 품질 확인용")
    ap.add_argument("--build", action="store_true", help="전체 데이터셋 생성")
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    if a.preview:
        preview(a.n)
    elif a.build:
        build()
    else:
        print(__doc__)
