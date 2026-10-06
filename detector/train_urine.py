"""
소변 시작음 검출기 학습 (urine_detector_v1)
============================================
[목표] "지금 소변이 시작됐다"를 1초 창에서 잡는다. 방귀 검출기(v7)와 별도 모델로
       두고, 게이트는 두 모델 중 하나라도 켜지면 소음 대책을 켠다(OR, 미구현).
       방귀 모델을 건드리지 않으므로 v7의 검증된 수치가 그대로 유지된다.

[특징] v7과 '완전히 같은' 126차원 (base 74 + 변조 52, causal_zi).
       펌웨어는 특징을 한 번만 계산해 두 모델에 같이 넣으면 된다.

[데이터] 세 가지 원천을 합친다. 없는 것은 건너뛴다.
   real   : Freesound 실제 소변 (build_urine_real.py). 실제 시작음 + 같은 녹음 안의
            물내림/손씻기/배경(음성). 업로더 단위 fold.
   deusto : Deusto 펌프 모의 배뇨 (build_urine.py). 합성 시작음 + 합성 음성 + 무유량 통제.
   v4     : dataset_v4 전체(방귀 + not_fart) = 일반 음성.
   정상상태 창은 기본적으로 학습에서 빼고 진단에만 쓴다 (--with-steady 로 포함).

[평가] 실제 녹음은 업로더 단위 5-fold 교차검증으로 평가한다. fold 하나만 떼어 보면
       시작음 사건이 20개 남짓이라 같은 목표 재현율에서도 fold 에 따라 54~95%로 흔들렸다.
       각 fold 의 운용 임계값은 그 fold 를 뺀 나머지에서 다시 fold 를 돌려 얻은
       '안 본 모델'의 시작음 점수(OOF) 분위수다. test fold 는 학습에도 임계값에도 안 쓴다.
       v4 / deusto 는 build 단계의 train/test 분할을 그대로 쓴다.

[저장하는 모델] 교차검증으로 성능을 잰 뒤, 실제 녹음 '전체'로 다시 학습한 모델을 저장한다.
       임계값은 교차검증의 OOF 시작음 점수 분위수. (성능 수치는 교차검증 값이 근거)
       임계값은 로짓(decision_function)에서 고른다. 확률은 1 근처에서 포화돼
       운용점이 구분되지 않고 float32(펌웨어)로 표현할 수도 없다.

[수치를 읽을 때]
   - 재현율은 임계값을 '재현율 80%가 되게' 고른 결과라 80% 근처로 맞춰진다.
     학습 설정끼리는 재현율이 아니라 '같은 재현율에서의 오경보율'로 비교해야 한다.
     그래서 실제 녹음이 있으면 --pos deusto 여도 임계값은 실제 시작음에서 고른다.
   - PR-AUC 는 양성 비율에 따라 달라진다. 시작음 하나당 창이 5개라 그대로 세면 부풀려지므로
     사건당 창 1개로 계산하고, 음성 종류를 고정해 따로 보고한다.
   - real 수치도 '다른 사람의 손 녹음기' 기준이다. 변기 림 마이크 성능은 아니다.
     deusto 수치는 합성 시작음 + 학습과 같은 욕실/펌프/기기 안에서의 성능이다.

실행:
    python train_urine.py                     # 교차검증 + 전체로 최종 학습 + 저장
    python train_urine.py --cv                # 교차검증만 (저장 안 함)
    python train_urine.py --pos deusto --cv   # 합성으로만 학습 -> 실제 시작음을 잡는가
    python train_urine.py --with-steady       # 정상상태 창도 양성으로 학습
    python train_urine.py --reverb            # v7처럼 양쪽 클래스 잔향 증강
    python train_urine.py --no-v4 --cv        # dataset_v4 없이 임시 평가 (실제 녹음 내부 음성만)

저장 이름 (배포 설정 --reverb + 실제/합성 + dataset_v4 일 때만 models/ 에 저장한다):
    --with-steady 있음 -> models/urine_detector_v1.joblib   제품 모델 (시작음 + 정상상태)
    --with-steady 없음 -> models/urine_onset_v1.joblib      시작음 전용 참고 모델
"""

import os
import sys
import csv
import json
import hashlib
import argparse
import collections

# robustness를 먼저 import해서 스레드 수 고정 부작용을 받는다 (과다구독 방지)
from robustness import MAX_WORKERS, category, make_rir, apply_rir

import numpy as np
import librosa
import joblib
from concurrent.futures import ProcessPoolExecutor
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

import paths
from train_baseline import DS, SR
from finalize_model import featurize, MODE, N_ITER, N_LEAVES
from causal_check import CACHE
from build_urine import is_water, load_exclude

UDS = paths.URINE_DS
URINE_MAN = os.path.join(UDS, "manifest.csv")
REAL_MAN = os.path.join(UDS, "manifest_real.csv")
V4_MAN = os.path.join(DS, "manifest.csv")
URINE_CACHE = os.path.join(UDS, "features_urine.npz")
URINE_REV_CACHE = os.path.join(UDS, "features_urine_reverb.npz")
REAL_CACHE = os.path.join(UDS, "features_real.npz")
REAL_REV_CACHE = os.path.join(UDS, "features_real_reverb.npz")
V4_FALLBACK = os.path.join(UDS, "features_v4_aligned.npz")
# 기본 저장 이름. 제품에 쓰는 것은 정상상태까지 학습한 모델(--with-steady)이라 그쪽이 v1 이름을 갖는다.
MODEL_OUT = paths.model("urine_detector_v1.joblib")         # --with-steady (제품 모델)
MODEL_OUT_ONSET = paths.model("urine_onset_v1.joblib")      # 시작음만 학습 (참고용)
FART_MODEL = paths.model("fart_detector_v7_aug.joblib")
TARGET_RECALLS = (0.80, 0.85, 0.90)
SPLITS = ("train", "val", "test")
N_FOLDS = 5
FLOW_BANDS = ((1, 10), (11, 20), (21, 30), (31, 40), (41, 50))   # build_urine 분할 구간과 동일
POS_BINS = ((0.05, 0.15), (0.15, 0.25), (0.25, 0.35), (0.35, 0.45), (0.45, 0.55), (0.55, 0.66))
RT60_RANGE, DRR_RANGE = (0.3, 1.5), (-3.0, 15.0)                  # train_augmented와 동일
REVERB_TEST = ((0.8, 6.0), (0.8, 0.0))
STEADY = ("steady", "real_steady")
REAL_NEG = ("real_neg_onset", "real_neg", "real_bg")
# 특징/라벨/종류/카테고리/기기/유량/시작위치/모양/그룹/원천/fold/압축원본/사건/창 시작(초)/원본 피크(dBFS)
FIELDS = ("X", "y", "k", "c", "d", "f", "o", "sh", "g", "src", "fo", "lz", "ev", "st", "pk")
N_DIM = 126


# ---------------------------------------------------------------- 공용
def read_csv(p):
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def md5(p):
    """캐시 유효성 키. 행 수만 보면 같은 개수로 다시 만든 데이터셋에서
    낡은 특징을 조용히 재사용하게 된다."""
    with open(p, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def cache_ok(z, key, splits):
    """md5가 같고 필요한 배열이 모두 있는 캐시만 믿는다 (옛 형식 캐시 방지)."""
    return ("manifest_md5" in z.files and str(z["manifest_md5"]) == key
            and all(f"{k}_{s}" in z.files for k in FIELDS for s in splits))


def seed_of(s):
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)


def meta(n, **kw):
    """메타 배열 묶음. 안 준 항목은 기본값."""
    obj = lambda: np.array([""] * n, dtype=object)
    d = {"y": np.zeros(n, int), "k": obj(), "c": obj(), "d": obj(), "f": np.zeros(n, int),
         "o": np.full(n, np.nan), "sh": obj(), "g": obj(), "src": obj(), "fo": np.full(n, -1),
         "lz": np.zeros(n, int), "ev": obj(), "st": np.full(n, np.nan), "pk": np.full(n, np.nan)}
    for k, v in kw.items():
        d[k] = np.asarray(v, dtype=d[k].dtype)
    return d


def empty():
    return {"X": np.zeros((0, N_DIM), np.float32), **meta(0)}


def cat_(parts):
    parts = [p for p in parts if p is not None]
    if not parts:
        return empty()
    return {k: np.concatenate([p[k] for p in parts]) for k in FIELDS}


def sub(d, m):
    return {k: v[m] for k, v in d.items()}


def fnum(x):
    return float(x) if x not in ("", None) else np.nan


def _feat(path):
    try:
        y, _ = librosa.load(path, sr=SR, mono=True)
    except Exception:
        return None
    f = featurize(y)
    return None if f is None else f.astype(np.float32)


def _feat_rir(args):
    path, rt60, drr, seed = args
    try:
        y, _ = librosa.load(path, sr=SR, mono=True)
    except Exception:
        return None
    f = featurize(apply_rir(y, make_rir(rt60, drr_db=drr, seed=seed)))
    return None if f is None else f.astype(np.float32)


def _feat_rand_rir(args):
    path, seed = args
    rng = np.random.default_rng(seed)
    return _feat_rir((path, float(rng.uniform(*RT60_RANGE)),
                      float(rng.uniform(*DRR_RANGE)), seed % 100000))


def pmap(fn, jobs):
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        return list(ex.map(fn, jobs, chunksize=32))


def extract(tag, jobs, names, fn=_feat):
    feats = pmap(fn, jobs)
    fail = [names[i] for i, f in enumerate(feats) if f is None]
    if fail:
        raise SystemExit(f"  [{tag}] {len(fail)}개 클립을 읽지 못했습니다 (예: {fail[0]}). "
                         "복사/빌드가 끝났는지 확인하세요. 불완전한 캐시는 저장하지 않습니다.")
    return np.array(feats, dtype=np.float32)


# ---------------------------------------------------------------- dataset_v4
def v4_path(r):
    return os.path.join(DS, r["split"], "fart" if r["label"] == "1" else "not_fart", r["clip"])


def v4_meta(rows):
    return meta(len(rows),                                   # 소변 모델에선 v4 전부 음성
                k=["fart" if r["label"] == "1" else r["kind"] for r in rows],
                c=["fart" if r["label"] == "1" else category(r["source_file"]) for r in rows],
                sh=["clip"] * len(rows), g=[r["group"] for r in rows], src=["v4"] * len(rows))


def cache_aligned(z, by):
    """캐시가 manifest와 행 단위로 맞는가 (개수/라벨/종류). 추출 실패 행을
    조용히 건너뛰는 캐시라서 셋 다 같아야 정렬을 믿을 수 있다."""
    for s in by:
        y_c, k_c = z[f"y_{s}"], z[f"k_{s}"]
        y_m = np.array([int(r["label"]) for r in by[s]])
        k_m = np.array([r.get("kind", "") for r in by[s]])
        if len(y_c) != len(y_m) or (y_c != y_m).any() or (k_c != k_m).any():
            return False, f"[{s}] 캐시 {len(y_c)}행 / manifest {len(y_m)}행"
    return True, ""


def load_v4(excl):
    rows = read_csv(V4_MAN)
    key = md5(V4_MAN)
    by = {s: [r for r in rows if r["split"] == s] for s in SPLITS}
    keep = {s: np.array([r["source_file"] not in excl for r in by[s]], bool) for s in SPLITS}
    if excl:
        print(f"  제외 목록으로 v4 음성 {sum(int((~m).sum()) for m in keep.values())}개 제외")

    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        ok, why = cache_aligned(z, by)
        fresh = os.path.getmtime(CACHE) >= os.path.getmtime(V4_MAN)
        if ok and fresh:
            print(f"  dataset_v4 특징: causal 캐시 재사용 ({os.path.basename(CACHE)})")
            return {s: sub({"X": np.hstack([z[f"base_{s}"], z[f"{MODE}_{s}"]]).astype(np.float32),
                            **v4_meta(by[s])}, keep[s]) for s in SPLITS}
        print("  causal 캐시를 쓸 수 없어 새로 계산: "
              + (why if not ok else "manifest가 캐시보다 새것 (dataset_v4 재생성?)"))

    if os.path.exists(V4_FALLBACK):
        z = np.load(V4_FALLBACK, allow_pickle=True)
        if cache_ok(z, key, SPLITS):
            print(f"  dataset_v4 특징: 정렬 캐시 재사용 ({os.path.basename(V4_FALLBACK)})")
            return {s: sub({k: z[f"{k}_{s}"] for k in FIELDS}, keep[s]) for s in SPLITS}
        print("  dataset_v4 manifest가 정렬 캐시와 달라 새로 계산")

    save, out = {"manifest_md5": key}, {}
    for s in SPLITS:
        print(f"  dataset_v4 특징 추출 ({s}) {len(by[s])}개...", flush=True)
        X = extract(f"v4 {s}", [v4_path(r) for r in by[s]], [r["clip"] for r in by[s]])
        d = {"X": X, **v4_meta(by[s])}
        save.update({f"{k}_{s}": v for k, v in d.items()})
        out[s] = sub(d, keep[s])
    os.makedirs(UDS, exist_ok=True)
    np.savez_compressed(V4_FALLBACK, **save)
    print(f"  정렬 캐시 저장: {V4_FALLBACK}")
    return out


def load_v4_reverb(excl):
    """v7이 쓰는 잔향 증강 캐시(train/val)를 음성으로 붙인다. 없으면 만든다."""
    from train_augmented import build_aug, AUG_CACHE
    aug = build_aug()
    rows = read_csv(V4_MAN)
    by = {s: [r for r in rows if r["split"] == s] for s in ("train", "val")}
    ok, why = cache_aligned(np.load(AUG_CACHE, allow_pickle=True), by)
    out = {}
    for s in ("train", "val"):
        X, _, k = aug[s]
        if ok:
            d = {"X": X.astype(np.float32), **v4_meta(by[s])}
            out[s] = sub(d, np.array([r["source_file"] not in excl for r in by[s]], bool))
        elif not excl:
            print(f"  잔향 캐시 정렬 불가({why}) -> 제외 목록이 없으므로 전체를 음성으로 사용")
            out[s] = {"X": X.astype(np.float32),
                      **meta(len(k), k=k, c=["?"] * len(k), sh=["clip"] * len(k),
                             src=["v4"] * len(k))}
        else:
            print(f"  잔향 캐시 정렬 불가({why}) + 제외 목록 있음 -> v4 잔향 음성 생략")
            return None
    return out


def _dense_feats(path):
    """원본 녹음 전체를 겹치지 않는 1초 창으로 훑은 특징 (창마다 피크정규화)."""
    from build_dataset import WIN, SILENCE_RMS, peak_normalize
    try:
        y, _ = librosa.load(path, sr=SR, mono=True)
    except Exception:
        return None
    X = [featurize(peak_normalize(y[s:s + WIN])) for s in range(0, len(y) - WIN + 1, WIN)
         if np.sqrt(np.mean(y[s:s + WIN] ** 2)) >= SILENCE_RMS]
    return np.array(X, np.float32) if X else np.zeros((0, N_DIM), np.float32)


def load_dense(cats, excl):
    """dataset_v4 는 not_fart 원본 하나(1분)에서 창 8개만 뽑는다. 물소리처럼 소변과 헷갈리는
    카테고리는 그걸로 부족해서(스트리밍에서 화장실 물소리 오작동 22회/시간), 'train split 의'
    원본을 통째로 1초 창으로 잘라 음성에 더한다. test/val 원본은 건드리지 않는다."""
    rows = read_csv(V4_MAN)
    files = sorted({r["source_file"] for r in rows if r["split"] == "train" and r["label"] == "0"
                    and category(r["source_file"]) in cats and r["source_file"] not in excl})
    key = hashlib.md5((md5(V4_MAN) + "|".join(files)).encode("utf-8")).hexdigest()
    cache = os.path.join(UDS, "features_dense.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if str(z["key"]) == key:
            print(f"  밀집 음성 특징: 캐시 재사용 ({os.path.basename(cache)})")
            return {k: z[k] for k in FIELDS}
    print(f"  밀집 음성 특징 추출: {cats} train 원본 {len(files)}개 (통째로 1초 창)...", flush=True)
    feats = pmap(_dense_feats, [os.path.join(paths.RAW_NEG, f) for f in files])
    bad = [f for f, x in zip(files, feats) if x is None]
    if bad:
        raise SystemExit(f"  원본 {len(bad)}개를 읽지 못했습니다 (예: {bad[0]}).")
    n = [len(x) for x in feats]
    d = {"X": np.vstack(feats).astype(np.float32),
         **meta(sum(n), k=["dense"] * sum(n),
                c=np.repeat([category(f) for f in files], n),
                g=np.repeat([f.split("_")[0] for f in files], n),      # build_dataset.group_of 와 같은 규칙
                sh=["clip"] * sum(n), src=["v4"] * sum(n))}
    np.savez_compressed(cache, key=key, **d)
    print(f"  밀집 음성 {sum(n)}개 창, 캐시 저장: {cache}")
    return d


# ---------------------------------------------------------------- deusto (합성)
def urine_path(r):
    return os.path.join(UDS, r["split"], r["folder"], r["clip"])


def urine_meta(sel):
    return meta(len(sel), y=[int(r["label"]) for r in sel], k=[r["kind"] for r in sel],
                c=[r["category"] for r in sel], d=[r["device"] for r in sel],
                f=[int(r["flow"] or 0) for r in sel], o=[fnum(r["onset_sec"]) for r in sel],
                sh=[r["shape"] for r in sel], g=[r["group"] for r in sel],
                src=["deusto"] * len(sel))


def cached(path, key, splits, tag, compute):
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        if cache_ok(z, key, splits):
            print(f"  {tag} 특징: 캐시 재사용 ({os.path.basename(path)})")
            return {s: {k: z[f"{k}_{s}"] for k in FIELDS} for s in splits}
        print(f"  {tag} manifest가 캐시와 달라 새로 계산")
    out, save = {}, {"manifest_md5": key}
    for s in splits:
        out[s] = compute(s)
        save.update({f"{k}_{s}": v for k, v in out[s].items()})
    np.savez_compressed(path, **save)
    print(f"  캐시 저장: {path}")
    return out


def load_urine(reverb=False):
    rows = read_csv(URINE_MAN)
    tag = "deusto 잔향" if reverb else "deusto"

    def compute(s):
        sel = [r for r in rows if r["split"] == s]
        print(f"  {tag} 특징 추출 ({s}) {len(sel)}개...", flush=True)
        names = [r["clip"] for r in sel]
        if reverb:
            X = extract(tag, [(urine_path(r), seed_of(r["clip"])) for r in sel], names, _feat_rand_rir)
        else:
            X = extract(tag, [urine_path(r) for r in sel], names)
        return {"X": X, **urine_meta(sel)}

    return cached(URINE_REV_CACHE if reverb else URINE_CACHE, md5(URINE_MAN),
                  ("train", "val") if reverb else SPLITS, tag, compute)


# ---------------------------------------------------------------- real (Freesound)
def real_path(r):
    return os.path.join(UDS, "real", r["folder"], r["clip"])


def load_real(reverb=False):
    rows = read_csv(REAL_MAN)
    tag = "real 잔향" if reverb else "real"

    def compute(_):
        print(f"  {tag} 특징 추출 {len(rows)}개...", flush=True)
        names = [r["clip"] for r in rows]
        if reverb:
            X = extract(tag, [(real_path(r), seed_of(r["clip"])) for r in rows], names, _feat_rand_rir)
        else:
            X = extract(tag, [real_path(r) for r in rows], names)
        pos = [r["label"] == "1" for r in rows]
        return {"X": X, **meta(
            len(rows), y=[int(r["label"]) for r in rows], k=[r["kind"] for r in rows],
            c=[r["surface"] if p else (r["note"] or "메모없음") for r, p in zip(rows, pos)],
            o=[fnum(r["onset_sec"]) for r in rows],
            sh=["onset" if r["onset_sec"] else "steady" for r in rows],
            g=[r["group"] for r in rows], src=["real"] * len(rows),
            fo=[int(r["fold"]) for r in rows], lz=[int(r["lossy"]) for r in rows],
            ev=[f"{r['freesound_id']}:{r['seg']}" for r in rows],
            st=[fnum(r["start_sec"]) for r in rows], pk=[fnum(r["raw_peak_db"]) for r in rows])}

    return cached(REAL_REV_CACHE if reverb else REAL_CACHE, md5(REAL_MAN), ("all",), tag,
                  compute)["all"]


# ---------------------------------------------------------------- 학습 집합
def keep_for_fit(d, a):
    """학습에 넣을 행. 정상상태 제외(기본), 양성 원천 제한, 기기 제한."""
    m = np.ones(len(d["y"]), bool)
    if not a.with_steady:
        m &= ~np.isin(d["k"], STEADY)
    pos = d["y"] == 1
    for src in ("deusto", "real"):
        if src not in a.pos:
            # 합성만으로 학습할 때는 real 을 통째로 뺀다 (순수 sim-to-real).
            # deusto 를 뺄 때는 양성만 뺀다 (합성 음성은 여전히 유효한 음성).
            m &= ~((d["src"] == src) & (pos | (src == "real")))
    if a.train_devices:
        m &= ~((d["src"] == "deusto") & pos & ~np.isin(d["d"], a.train_devices))
    return sub(d, m)


def real_budget(D, a, test_folds):
    """학습에 쓸 수 있는 실제 녹음 업로더 (test fold 제외). --real-frac 으로 일부만 쓰면
    학습 곡선을 그릴 수 있다. 안쪽 OOF 모델과 최종 모델이 '같은 예산' 안에서 움직이도록
    바깥 fold 마다 한 번만 정한다."""
    r = D["real"]
    g = sorted(set(r["g"][~np.isin(r["fo"], test_folds)]))
    np.random.default_rng(a.seed).shuffle(g)
    return np.array(g[:max(1, int(round(len(g) * a.real_frac)))], dtype=object)


def train_set(D, a, out_folds, budget=None):
    """학습 집합: v4/deusto 의 train + 실제 녹음 중 (예산 안 업로더) & (out_folds 가 아닌 것)."""
    tr = [D[n]["train"] for n in ("v4", "deusto") if D.get(n)]
    if a.reverb:
        tr += [D[n]["train"] for n in ("v4_rev", "deusto_rev") if D.get(n)]
    for n in ("real",) + (("real_rev",) if a.reverb else ()):
        if D.get(n) is not None:
            m = ~np.isin(D[n]["fo"], out_folds)
            if budget is not None:
                m &= np.isin(D[n]["g"], budget)
            tr.append(sub(D[n], m))
    return keep_for_fit(cat_(tr), a)


def fit(tr):
    sc = StandardScaler().fit(tr["X"])
    clf = HistGradientBoostingClassifier(max_iter=N_ITER, max_leaf_nodes=N_LEAVES,
                                         learning_rate=0.1, early_stopping=False,
                                         random_state=42)
    clf.fit(sc.transform(tr["X"]), tr["y"])
    return clf, sc


def score(m, d):
    return m[0].decision_function(m[1].transform(d["X"])) if len(d["y"]) else np.zeros(0)


def quantiles(pos):
    return {f"recall_{int(q*100)}": float(np.quantile(pos, 1 - q)) for q in TARGET_RECALLS}


def pick_thresholds(D, a, t, budget):
    """바깥 test fold t 를 뺀 데이터만으로 운용 임계값을 고른다. 반환 (임계값 dict, 기준 이름).

    실제 기준: 나머지 fold 를 하나씩 빼고 학습한 '안 본 모델'의 실제 시작음 점수(OOF)의
    분위수. (OOF 모델은 최종 모델보다 fold 하나만큼 덜 배웠으므로 근사다.)
    실제 녹음을 학습에 쓰지 않는 설정(--pos deusto)이면 모델이 하나뿐이므로 그 모델로
    test 가 아닌 fold 의 실제 시작음을 채점한다 -> 다른 설정과 같은 재현율에서 비교된다."""
    if a.thr_src == "real":
        r = D["real"]
        on = (r["k"] == "real_onset") & np.isin(r["g"], budget)
        inner = [f for f in range(N_FOLDS) if f != t]
        if "real" not in a.pos:
            m = fit(train_set(D, a, [t], budget))
            pos = score(m, sub(r, on & np.isin(r["fo"], inner)))
            name = "실제 시작음 (학습에 안 쓴 fold)"
        else:
            pos = np.concatenate([score(fit(train_set(D, a, [t, j], budget)), sub(r, on & (r["fo"] == j)))
                                  for j in inner])
            name = "실제 시작음 (OOF)"
    else:
        va = D["deusto"]["val"]
        on = va["k"] == "onset"
        if a.train_devices:                       # 안 본 기기로 임계값을 고르면 기기 교차 점검이 샌다
            on &= np.isin(va["d"], a.train_devices)
        pos, name = score(fit(train_set(D, a, [t], budget)), sub(va, on)), "합성 시작음 (deusto val)"
    if len(pos) < 20:
        raise SystemExit(f"임계값을 고를 시작음({name})이 {len(pos)}개뿐입니다.")
    return quantiles(pos), name


# ---------------------------------------------------------------- 평가
def boot_ci(hit, groups, B=2000, seed=0):
    """그룹(업로더/유량 = 독립 사건) 단위 부트스트랩 95% 구간. 창 단위로 뽑으면 같은
    사건의 창 여러 개를 독립으로 착각해 구간이 비현실적으로 좁아진다."""
    if len(hit) == 0:
        return float("nan"), float("nan")
    u = np.unique(groups)
    if hit.sum() == 0:
        # 0건이면 부트스트랩은 항상 0~0 을 준다. 그건 '불확실성 없음'이 아니라 표본이 못 본 것이므로
        # 그룹을 독립 단위로 본 단측 95% 상한(3의 법칙의 정확한 꼴)을 준다.
        return 0.0, float((1 - 0.05 ** (1 / len(u))) * 100)
    if hit.sum() == len(hit):
        return float(0.05 ** (1 / len(u)) * 100), 100.0
    rng = np.random.default_rng(seed)
    h = np.array([hit[groups == g].sum() for g in u], float)
    n = np.array([(groups == g).sum() for g in u], float)
    idx = rng.integers(0, len(u), size=(B, len(u)))
    r = h[idx].sum(axis=1) / n[idx].sum(axis=1)
    return tuple(np.percentile(r, [2.5, 97.5]) * 100)


def tally(te, hit):
    """평가 표의 한 줄 = (맞은 수, 전체 수). 이름 앞 글자: R 재현율 / S 표면별 / F 오경보 / N 메모별."""
    R = collections.OrderedDict()

    def add(name, m):
        if m.any():
            R[name] = (int(hit[m].sum()), int(m.sum()))

    k, src, neg = te["k"], te["src"], te["y"] == 0
    ro, so = k == "real_onset", k == "onset"
    add("R|실제 시작음 (창)", ro)
    if ro.any():                                    # 사건 단위: 그 시작음의 창 과반이 켜졌는가
        ev = te["ev"][ro]
        per = [hit[ro][ev == e].mean() >= 0.5 for e in np.unique(ev)]
        R["R|실제 시작음 (사건, 창 과반)"] = (int(np.sum(per)), len(per))
    add("R|실제 정상상태", k == "real_steady")
    for a, b in POS_BINS:
        add(f"R|  시작 위치 {a:.2f}~{b:.2f}s", ro & (te["o"] >= a) & (te["o"] < b))
    add("R|  무손실 원본", ro & (te["lz"] == 0))
    add("R|  압축 원본(mp3/m4a)", ro & (te["lz"] == 1))
    add("R|  녹음 시작 2초 이내의 시작음", ro & (te["st"] < 2))
    add("R|  녹음 시작 2초 이후의 시작음", ro & (te["st"] >= 2))
    for c in sorted(set(te["c"][ro])):
        add(f"S|{c}", ro & (te["c"] == c))
    add("F|실제 음성: 물내림 등의 '시작' (핵심)", k == "real_neg_onset")
    add("F|실제 음성: 물내림 등 구간", k == "real_neg")
    add("F|실제 음성: 라벨 안 된 나머지(배경)", k == "real_bg")
    add("F|  배경 중 원본 피크 -40dBFS 이상", (k == "real_bg") & (te["pk"] >= -40))
    add("F|  배경 중 원본 피크 -40dBFS 미만(잡음바닥)", (k == "real_bg") & (te["pk"] < -40))
    add("F|실제 음성 전체", neg & (src == "real"))
    rn = np.isin(k, ["real_neg_onset", "real_neg"])
    for c in sorted(set(te["c"][rn])):
        add(f"N|{c[:20]}", rn & (te["c"] == c))

    add("R|합성 시작음 (Deusto)", so)
    add("R|합성 정상상태", k == "steady")
    for dev in sorted(set(te["d"][so])):
        add(f"R|  기기 {dev}", so & (te["d"] == dev))
    for a, b in FLOW_BANDS:
        add(f"R|  유량 {a}~{b} ml/s", so & (te["f"] >= a) & (te["f"] <= b))
    add("F|합성 음성 시작음 (상승모양 점검)", k == "neg_onset")
    add("F|Deusto 무유량 (녹음체인 점검)", k == "neg_silence")
    add("F|not_fart 하드 (과도음)", (src == "v4") & (k == "event"))
    add("F|not_fart 정상 배경", (src == "v4") & (k == "random"))
    add("F|방귀", k == "fart")
    add("F|일반/합성 음성 전체", neg & (src != "real"))
    v4n = (src == "v4") & (k != "fart")
    for c in sorted(set(te["c"][v4n])):
        add(f"C|{c} (전체)", v4n & (te["c"] == c))
        add(f"C|{c} (하드=과도음)", v4n & (te["c"] == c) & (k == "event"))
    return R


def show(R, title):
    print("\n" + "-" * 80)
    print(f"  {title}")
    print("-" * 80)
    for tag, head in (("R", "재현율 (높을수록 좋음)"),
                      ("S", "실제 시작음: 라벨된 표면별 재현율 (5창 = 1사건. 20창 미만은 판단 근거가 못 됨)"),
                      ("F", "오경보율 (낮을수록 좋음)"),
                      ("C", "일반 음성(dataset_v4 not_fart) 카테고리별 오경보율"),
                      ("N", "실제 음성의 라벨 메모별 오경보율 (표본이 작아 참고만)")):
        rows = [(name, v) for name, v in R.items() if name.startswith(tag + "|")]
        if tag in ("N", "S"):       # fold 마다 나오는 항목이 달라 순서가 섞이므로 표본 수로 정렬
            rows.sort(key=lambda x: -x[1][1])
        if rows:
            print(f"  [{head}]")
        for name, (h, n) in rows:
            print(f"    {name[2:]:42s} {h:6g}/{n:<6g} {h / n * 100:6.2f}%")


def one_per_event(d, m):
    """시작음 사건당 창 1개만 남긴 마스크 (창 5개를 그대로 세면 양성 비율이 부풀려진다)."""
    out = np.zeros(len(m), bool)
    seen = set()
    for i in np.where(m)[0]:
        if d["ev"][i] not in seen:
            seen.add(d["ev"][i])
            out[i] = True
    return out


def auc_table(te, s):
    """고정된 음성 집합별 AUC. (이름, ROC-AUC, PR-AUC, 양성 수, 음성 수)"""
    out = []
    pos = one_per_event(te, te["k"] == "real_onset")
    sets = (("실제 시작음 vs 실제 음성 시작(물내림 등)", pos, te["k"] == "real_neg_onset"),
            ("실제 시작음 vs 같은 녹음의 모든 음성", pos, (te["y"] == 0) & (te["src"] == "real")),
            ("실제 시작음 vs 일반 음성(v4)", pos, te["src"] == "v4"),
            ("합성 시작음 vs 합성 음성+일반 음성", te["k"] == "onset", (te["y"] == 0) & (te["src"] != "real")))
    for name, p, n in sets:
        if p.sum() >= 5 and n.sum() >= 5:
            m = p | n
            out.append((name, float(roc_auc_score(p[m], s[m])),
                        float(average_precision_score(p[m], s[m])), int(p.sum()), int(n.sum())))
    return out


def category_table(te, hit):
    print("\n" + "-" * 80)
    print("  소리 카테고리별 오경보율 (not_fart + 합성 음성 시작음, n>=20, 물소리 계열 *)")
    print("-" * 80)
    m = (te["y"] == 0) & np.isin(te["k"], ["event", "random", "neg_onset"])
    rows = [(hit[m & (te["c"] == c)].mean() * 100, c, n)
            for c, n in collections.Counter(te["c"][m]).items() if n >= 20]
    for r, c, n in sorted(rows, reverse=True)[:25]:
        print(f"  {'*' if is_water(c) else ' '} {c[:30]:30s} n={n:6d}  {r:6.2f}%")


def fart_model_check(D):
    """기존 방귀 모델이 소변에 어떻게 반응하는가. v7은 이 창들을 본 적이 없으므로 전부 쓴다."""
    if not os.path.exists(FART_MODEL):
        return
    fb = joblib.load(FART_MODEL)
    tf = fb["default_threshold"]
    d = cat_([D.get("real")] + ([D["deusto"]["test"]] if D.get("deusto") else []))
    pf = fb["model"].predict_proba(fb["scaler"].transform(d["X"]))[:, 1]
    print("\n" + "-" * 80)
    print(f"  참고: 방귀 모델 v7 (임계값 {tf:.3f}) 이 소변 창에서 켜지는 비율")
    print("-" * 80)
    for kind, desc in (("real_onset", "실제 소변 시작음(전체)"), ("real_steady", "실제 소변 정상상태(전체)"),
                       ("onset", "합성 시작음(test)"), ("steady", "합성 정상상태(test)")):
        m = d["k"] == kind
        if m.any():
            print(f"  {desc:24s} n={m.sum():5d}  {(pf[m] >= tf).mean()*100:5.1f}%")


def real_reverb_features(D):
    """실제 녹음의 시작음/음성 창에 잔향을 입힌 특징 (조건별). fold 모델로 채점할 때 쓴다."""
    r = D["real"]
    rows = read_csv(REAL_MAN)
    idx = np.where(np.isin(r["k"], ("real_onset",) + REAL_NEG))[0]
    out = {}
    for rt60, drr in REVERB_TEST:
        F = pmap(_feat_rir, [(real_path(rows[i]), rt60, drr, seed_of(rows[i]["clip"]) % 100000)
                             for i in idx])
        out[(rt60, drr)] = (idx, np.array(F, dtype=np.float32))
    return out


def reverb_test_static(m, t_log, D, excl, drop_cat=None):
    """v4/deusto test 의 잔향 조건 시험 (실제 녹음은 교차검증 안에서 따로 잰다)."""
    drop = set(drop_cat or [])
    groups = collections.OrderedDict()
    if D.get("deusto"):
        rows = [r for r in read_csv(URINE_MAN) if r["split"] == "test"]
        groups["합성 시작음"] = [urine_path(r) for r in rows if r["kind"] == "onset"]
        groups["합성 음성시작음"] = [urine_path(r) for r in rows if r["kind"] == "neg_onset"
                              and r["category"] not in drop]
    if D.get("v4"):
        rows = [r for r in read_csv(V4_MAN) if r["split"] == "test" and r["source_file"] not in excl
                and not (r["label"] == "0" and category(r["source_file"]) in drop)]
        rng = np.random.default_rng(0)
        groups["v4 음성"] = [v4_path(rows[i]) for i in rng.permutation(len(rows))[:1500]]
    groups = {k: v for k, v in groups.items() if v}
    if not groups:
        return None
    print("\n" + "-" * 80)
    print("  잔향 조건 test @recall_80 (최종 모델)   시작음 = 재현율, 음성 = 오경보율")
    print("-" * 80)
    print(f"  {'조건':20s}" + "".join(f"{k + '(' + str(len(v)) + ')':>20s}" for k, v in groups.items()))
    out = {}
    # 시드는 data/ 기준 상대경로로 만든다. 절대경로를 쓰면 저장소 위치가 바뀔 때 이 표의 값이 달라진다.
    rel = lambda p: os.path.relpath(p, paths.DATA).replace(os.sep, "/")
    for rt60, drr in ((0.0, 0.0),) + REVERB_TEST:
        res = []
        for paths_ in groups.values():
            F = pmap(_feat, paths_) if rt60 == 0 else pmap(
                _feat_rir, [(p, rt60, drr, seed_of(rel(p)) % 100000) for p in paths_])
            F = np.array([f for f in F if f is not None])
            res.append(float((m[0].decision_function(m[1].transform(F)) >= t_log).mean()) * 100)
        name = "건조" if rt60 == 0 else f"RT60 {rt60}s DRR {drr:+.0f}dB"
        print(f"  {name:20s}" + "".join(f"{r:19.1f}%" for r in res), flush=True)
        out[name] = dict(zip(groups, res))
    return out


# ---------------------------------------------------------------- 교차검증
def run_cv(D, a):
    """실제 녹음 fold 를 돌려 가며 평가. 반환: 요약 dict (최종 모델의 임계값/기록에 쓴다)."""
    print("\n" + "=" * 80)
    print(f"[CV] 실제 녹음 {N_FOLDS}-fold: fold 마다 '그 fold 업로더를 본 적 없는' 모델로 평가")
    print("=" * 80)
    r = D["real"]
    static = cat_([D[n]["test"] for n in ("v4", "deusto") if D.get(n)])
    rev = None if a.no_reverb_test else real_reverb_features(D)
    real_rows, stat_rows = collections.OrderedDict(), collections.OrderedDict()
    S = np.full(len(r["y"]), np.nan)          # 실제 녹음 전 창의 OOF 로짓
    H = np.zeros(len(r["y"]), bool)           # 각 창이 '자기 fold 임계값'을 넘었는가
    aucs, thr_list, rev_hit = collections.defaultdict(list), [], {}
    for t in range(N_FOLDS):
        budget = real_budget(D, a, [t])
        model = fit(train_set(D, a, [t], budget))
        thr, thr_name = pick_thresholds(D, a, t, budget)
        t80 = thr["recall_80"]
        thr_list.append(t80)
        mt = r["fo"] == t
        te = sub(r, mt)
        s = score(model, te)
        S[mt], H[mt] = s, s >= t80
        for name, v in tally(te, s >= t80).items():
            h, n = real_rows.get(name, (0, 0))
            real_rows[name] = (h + v[0], n + v[1])
        ss = score(model, static)
        for name, v in tally(static, ss >= t80).items():
            h, n = stat_rows.get(name, (0, 0))
            stat_rows[name] = (h + v[0], n + v[1])
        full = cat_([te, static])
        for name, auc, ap, npos, nneg in auc_table(full, np.r_[s, ss]):
            aucs[name].append((auc, ap, npos, nneg))
        if rev:
            for cond, (idx, F) in rev.items():
                sel = mt[idx]
                rev_hit.setdefault(cond, np.zeros(len(idx), bool))[sel] = \
                    model[0].decision_function(model[1].transform(F[sel])) >= t80
        on = te["k"] == "real_onset"
        print(f"  fold {t}: 임계 로짓 {t80:6.2f}  실제 시작음 {int((s >= t80)[on].sum())}/{int(on.sum())}  "
              f"실제 음성 오경보 {int((s >= t80)[te['y'] == 0].sum())}/{int((te['y'] == 0).sum())}"
              + (f"  일반/합성 음성 오경보 {int((ss >= t80)[static['y'] == 0].sum())}/"
                 f"{int((static['y'] == 0).sum())}" if len(static["y"]) else ""), flush=True)

    # v4/deusto test 는 fold 마다 같은 창을 다시 채점한 것이므로 합이 아니라 fold 평균으로 보여 준다
    rows = collections.OrderedDict(real_rows)
    for name, (h, n) in stat_rows.items():
        rows[name + " [fold 평균]"] = (round(h / N_FOLDS, 1), n // N_FOLDS)
    show(rows, f"{N_FOLDS}-fold @recall_80 (임계값 기준: {thr_name})")

    print("\n" + "-" * 80)
    print("  95% 구간 (업로더 단위 부트스트랩: 같은 사람의 창들을 한 덩어리로 다시 뽑음)")
    print("-" * 80)
    ci = {}
    for kind, lab in (("real_onset", "실제 시작음 재현율"),
                      ("real_neg_onset", "오경보: 물내림 등의 '시작'"),
                      ("real_neg", "오경보: 물내림 등 구간"),
                      ("real_bg", "오경보: 라벨 안 된 나머지(배경)")):
        m = r["k"] == kind
        if m.any():
            lo, hi = boot_ci(H[m], r["g"][m])
            ci[kind] = [float(H[m].mean() * 100), float(lo), float(hi)]
            print(f"  {lab:28s} {H[m].mean()*100:5.1f}%  ({lo:4.1f}~{hi:4.1f}%)   "
                  f"창 {int(m.sum())}개 / 사건 {len(set(r['ev'][m])) if kind != 'real_bg' else '-'}"
                  f" / 업로더 {len(set(r['g'][m]))}명")
    print("  ※ 재현율은 임계값을 80%에 맞춘 결과다. 설정 비교는 위 오경보율로 한다.")

    print("\n" + "-" * 80)
    print("  판별력 (fold 평균 ± 표준편차). 시작음은 사건당 창 1개로 계산")
    print("-" * 80)
    auc_out = {}
    for name, v in aucs.items():
        v = np.array(v)
        auc_out[name] = [float(v[:, 0].mean()), float(v[:, 1].mean())]
        print(f"  {name:36s} ROC-AUC {v[:, 0].mean():.3f} ± {v[:, 0].std():.3f}   "
              f"PR-AUC {v[:, 1].mean():.3f}   (fold당 양성 {v[:, 2].mean():.0f} / 음성 {v[:, 3].mean():.0f})")

    rev_out = None
    if rev:
        print("\n" + "-" * 80)
        print("  잔향 조건 (실제 녹음, 각 fold 모델과 임계값으로 채점)")
        print("-" * 80)
        on, ng = r["k"] == "real_onset", np.isin(r["k"], REAL_NEG)
        print(f"  {'조건':22s}{'실제 시작음 재현율':>16s}{'실제 음성 오경보율':>18s}")
        print(f"  {'건조':22s}{H[on].mean()*100:15.1f}%{H[ng].mean()*100:17.1f}%")
        rev_out = {}
        for (rt60, drr), (idx, _) in rev.items():
            h = rev_hit[(rt60, drr)]
            k = r["k"][idx]
            a_, b_ = h[k == "real_onset"].mean() * 100, h[np.isin(k, REAL_NEG)].mean() * 100
            rev_out[f"RT60 {rt60}s DRR {drr:+.0f}dB"] = [float(a_), float(b_)]
            print(f"  {'RT60 %.1fs DRR %+.0fdB' % (rt60, drr):22s}{a_:15.1f}%{b_:17.1f}%")
    if not D.get("v4"):
        print("\n  !! dataset_v4 가 없는 임시 평가입니다. 오경보율은 '같은 녹음 안의 물내림/손씻기/"
              "나머지'에 대해서만 잰 것이고, 발소리/말소리/방귀 같은 일반 소리는 포함되지 않았습니다.")
    return {"oof_onset_logits": S[r["k"] == "real_onset"], "thr_name": thr_name,
            "rows": {k.replace("|", ":", 1): [float(h), int(n)] for k, (h, n) in rows.items()},
            "ci95": ci, "auc": auc_out, "reverb": rev_out,
            "fold_thresholds_logit": [float(x) for x in thr_list]}


# ---------------------------------------------------------------- 메인
def load_all(a):
    D = {}
    excl = load_exclude()
    have_v4 = os.path.exists(V4_MAN) and not a.no_v4
    if not os.path.exists(V4_MAN) and not a.no_v4:
        raise SystemExit(f"dataset_v4 가 없습니다 ({V4_MAN}).\n"
                         "일반 음성 없이 실제 녹음 내부 음성만으로 임시 평가하려면 --no-v4 를 붙이세요.")
    if have_v4:
        D["v4"] = load_v4(excl)
        if os.path.exists(URINE_MAN):
            # urine_v1(deusto)이 지금 이 dataset_v4로 만들어졌는가 (아니면 split 누수 위험)
            with open(os.path.join(UDS, "build_info.json"), encoding="utf-8") as fh:
                info = json.load(fh)
            if info["v4_manifest_md5"] != md5(V4_MAN):
                raise SystemExit("urine_v1이 다른 dataset_v4로 만들어졌습니다. "
                                 "build_urine.py --build 를 다시 실행하세요.")
            if set(excl) != set(info.get("exclude", [])):
                raise SystemExit("제외 목록이 빌드 때와 다릅니다. build_urine.py --build 를 다시 실행하세요.")
            D["deusto"] = load_urine()
        else:
            print("  deusto(합성) 없음: build_urine.py --build 를 실행하면 포함됩니다.")
    else:
        print("  !! dataset_v4 없이 진행: 일반 음성(방귀/발소리/말소리 등)이 없는 임시 평가입니다.")
    if os.path.exists(REAL_MAN):
        D["real"] = load_real()
    else:
        print("  real(실제 녹음) 없음: build_urine_real.py --build 를 실행하면 포함됩니다.")
    if a.reverb:
        if have_v4:
            D["v4_rev"] = load_v4_reverb(excl)
            if "deusto" in D:
                D["deusto_rev"] = load_urine(reverb=True)
        if "real" in D:
            D["real_rev"] = load_real(reverb=True)
    if getattr(a, "dense_cat", None) and have_v4:
        dense = load_dense(a.dense_cat, excl)
        D["v4"]["train"] = cat_([D["v4"]["train"], dense])
        print(f"  밀집 음성 {len(dense['y'])}개를 v4 train 에 추가 (카테고리 {a.dense_cat})")
    if a.drop_cat:
        # 특정 카테고리의 음성을 학습/평가에서 뺀다. 예: '화장실' 녹음에 실제 소변이 섞여 있으면
        # 소변을 음성으로 가르치게 되므로, 넣었을 때와 뺐을 때를 비교해 본다.
        n = 0
        for name in ("v4", "deusto", "v4_rev", "deusto_rev"):
            for s in (D.get(name) or {}):
                d = D[name][s]
                m = ~((d["y"] == 0) & np.isin(d["c"], a.drop_cat))
                n += int((~m).sum())
                D[name][s] = sub(d, m)
        print(f"  카테고리 {a.drop_cat} 의 음성 {n}개를 학습/평가에서 제외")
    a.pos = [p for p in a.pos if p in D]
    if not a.pos:
        raise SystemExit("학습에 쓸 양성 원천이 없습니다 (--pos 와 빌드 상태를 확인하세요).")
    if D.get("real") is None and a.cv:
        raise SystemExit("--cv 는 실제 녹음(fold)이 있어야 합니다.")
    # 임계값 기준: 실제 녹음이 있으면 (학습에 안 쓰더라도) 실제 시작음 -> 설정끼리 같은 재현율에서 비교
    a.thr_src = a.thr_on or ("real" if D.get("real") is not None else "deusto")
    if a.thr_src == "deusto" and not D.get("deusto"):
        raise SystemExit("--thr-on deusto 인데 deusto(합성) 데이터가 없습니다.")
    if a.thr_src == "real" and D.get("real") is None:
        raise SystemExit("--thr-on real 인데 실제 녹음이 없습니다.")
    return D, excl


def describe(tr):
    kc = collections.Counter(tr["k"])
    print(f"  train {tr['X'].shape}  양성 {int(tr['y'].sum())}  "
          + "  ".join(f"{k}={kc[k]}" for k in
                      ("real_onset", "real_steady", "onset", "steady", "real_neg_onset",
                       "real_neg", "real_bg", "neg_onset", "neg_silence", "event", "random", "fart")
                      if kc[k]))


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--pos", default="real,deusto",
                     help="학습 양성 원천 (쉼표). 기본 real,deusto 중 있는 것 전부")
    ap_.add_argument("--with-steady", action="store_true", help="정상상태 소변 창도 양성으로 학습")
    ap_.add_argument("--reverb", action="store_true", help="양쪽 클래스 잔향 증강 (v7 방식)")
    ap_.add_argument("--cv", action="store_true", help="교차검증만 하고 모델은 저장하지 않음")
    ap_.add_argument("--thr-on", choices=("real", "deusto"), default=None,
                     help="임계값을 고를 시작음 원천 (기본: 실제 녹음이 있으면 실제)")
    ap_.add_argument("--train-devices", nargs="+", default=None,
                     help="deusto 학습 양성을 이 기기로 제한 (기기 교차 점검)")
    ap_.add_argument("--no-v4", action="store_true", help="dataset_v4 없이 임시 평가")
    ap_.add_argument("--real-frac", type=float, default=1.0,
                     help="학습에 쓸 실제 녹음 업로더 비율 (학습 곡선용)")
    ap_.add_argument("--seed", type=int, default=0, help="--real-frac 표본 추출 시드")
    ap_.add_argument("--drop-cat", nargs="+", default=None,
                     help="이 카테고리의 v4/합성 음성을 학습과 평가에서 제외 (예: 화장실)")
    ap_.add_argument("--dense-cat", nargs="+", default=None,
                     help="이 카테고리의 train 원본을 통째로 음성으로 추가 (예: 화장실)")
    ap_.add_argument("--no-reverb-test", action="store_true")
    ap_.add_argument("--model-out", default=None)
    a = ap_.parse_args()
    a.pos = [p.strip() for p in a.pos.split(",") if p.strip()]

    print("=" * 80)
    print("[0] 특징 로드")
    print("=" * 80)
    D, excl = load_all(a)
    has_real = D.get("real") is not None
    print(f"  학습 양성 원천: {a.pos}" + ("  [잔향 증강]" if a.reverb else "")
          + ("  [정상상태 포함]" if a.with_steady else "")
          + (f"  [실제 녹음 업로더 {a.real_frac:.0%}]" if a.real_frac < 1 else ""))

    cv = run_cv(D, a) if has_real else None
    if has_real:
        fart_model_check(D)
    if a.cv:
        return

    # ------------------------------------------------------------ 최종 모델
    # 기본 저장 이름은 '배포 설정' 두 가지에만 쓴다. 다른 설정(실험)이 저장된 모델을 덮어쓰지 않게.
    standard = (D.get("v4") and a.reverb and set(a.pos) == {"real", "deusto"} and not a.drop_cat
                and not a.dense_cat and not a.train_devices and a.real_frac == 1.0)
    if a.model_out is None and not standard:
        print("\n  배포 설정(--reverb, 실제+합성, dataset_v4 포함)이 아니므로 models/ 에 저장하지 않습니다. "
              "(이 설정을 저장하려면 --model-out <경로>)")
        return
    out_path = a.model_out or (MODEL_OUT if a.with_steady else MODEL_OUT_ONSET)
    budget = real_budget(D, a, []) if has_real else None
    tr = train_set(D, a, [], budget)
    print("\n" + "=" * 80)
    print(f"[1] 최종 모델 학습 (실제 녹음 전체 사용)  HistGBDT {N_ITER}회 x 잎{N_LEAVES}, v7과 같은 설정")
    print("=" * 80, flush=True)
    describe(tr)
    model = fit(tr)
    if a.thr_src == "real":
        thr_log, thr_name = quantiles(cv["oof_onset_logits"]), cv["thr_name"] + ", 교차검증 전체"
    else:
        thr_log, thr_name = pick_thresholds(D, a, -1, budget)
    t_log = thr_log["recall_80"]
    print(f"  임계값 기준: {thr_name}")
    print(f"  {'운용점':>10s}{'로짓':>8s}{'확률':>11s}")
    for name, v in thr_log.items():
        print(f"  {name:>10s}{v:8.2f}{expit(v):11.7f}")

    static = cat_([D[n]["test"] for n in ("v4", "deusto") if D.get(n)])
    stat_rows, rev = {}, None
    if len(static["y"]):
        print("\n" + "=" * 80)
        print("[2] 최종 모델의 v4 / deusto test 성능  (실제 녹음 성능은 위 교차검증이 근거)")
        print("=" * 80)
        hit = score(model, static) >= t_log
        R = tally(static, hit)
        show(R, f"@recall_80 (로짓 {t_log:.2f} / 확률 {expit(t_log):.7f})")
        stat_rows = {k.replace("|", ":", 1): [h, n] for k, (h, n) in R.items()}
        so = static["k"] == "onset"
        if so.any():
            lo, hi = boot_ci(hit[so], static["g"][so])
            print(f"\n  합성 시작음 재현율 {hit[so].mean()*100:.1f}%  (유량 {len(set(static['g'][so]))}개 "
                  f"단위 부트스트랩 95% 구간 {lo:.1f}~{hi:.1f}%)")
        if D.get("v4"):
            category_table(static, hit)
        if not a.no_reverb_test:
            rev = reverb_test_static(model, t_log, D, excl, a.drop_cat)
    if not has_real:
        fart_model_check(D)

    clf, sc = model
    n_nodes = sum(len(p.nodes) for st in clf._predictors for p in st)
    print(f"\n  노드 {n_nodes:,}개  추정 플래시 {n_nodes*12/1048576:.2f} MB")

    # ---- 저장: 특징 사양은 v7에서 그대로 가져온다 (같은 특징이어야 하므로)
    spec = None
    if os.path.exists(FART_MODEL):
        spec = joblib.load(FART_MODEL).get("feature_spec")
        if spec and (spec.get("n_dim") != tr["X"].shape[1] or spec.get("filter_mode") != MODE):
            print(f"  !! v7 특징 사양과 다릅니다 ({spec.get('n_dim')}/{spec.get('filter_mode')}"
                  f" vs {tr['X'].shape[1]}/{MODE}). 저장을 중단합니다.")
            sys.exit(1)
    else:
        print("  주의: v7 모델이 없어 feature_spec 없이 저장합니다.")
    if cv:
        cv = {k: v for k, v in cv.items() if k != "oof_onset_logits"}
    bundle = {
        "model": clf, "scaler": sc,
        # live_demo 호환: default_threshold 는 predict_proba 기준 확률
        "thresholds": {k: float(expit(v)) for k, v in thr_log.items()},
        "default_threshold": float(expit(t_log)),
        # 펌웨어(float32)용: decision_function(로짓) 기준
        "thresholds_logit": thr_log, "default_threshold_logit": t_log,
        "feature_spec": spec,
        "metrics": {"real_cv": cv, "static_test_rows_hits_n": stat_rows, "reverb_test": rev,
                    "n_nodes": int(n_nodes)},
        "dataset": {"sources": sorted(k for k in D if not k.endswith("_rev")),
                    "negatives": os.path.basename(DS) if D.get("v4") else None,
                    "urine": os.path.basename(UDS),
                    # 제외 목록은 녹음 기여자 ID 가 든 파일명이라 번들에는 개수와 지문만 남긴다.
                    # (목록 자체는 data/urine_exclude.txt, 빌드 기록은 urine_v1/build_info.json)
                    "exclude_n": len(excl),
                    "exclude_sha256": hashlib.sha256(
                        "\n".join(sorted(excl)).encode("utf-8")).hexdigest()},
        "positive": "소변 시작음: 실제(Freesound, 사람이 확인하고 에너지 상승에 맞춘 시작 순간) + "
                    "합성(Deusto, 물줄기 상승 10~200ms). 시작 위치는 1초 창의 0.05~0.65s",
        "train_options": {"pos": a.pos, "with_steady": bool(a.with_steady),
                          "reverb": bool(a.reverb), "train_devices": a.train_devices,
                          "threshold_on": thr_name, "general_negatives": bool(D.get("v4")),
                          "real_frac": a.real_frac, "dense_cat": a.dense_cat,
                          "drop_cat": a.drop_cat},
        "source": "Freesound (각 소리의 CC 라이선스, data/raw/urine_real/ATTRIBUTION.txt); "
                  "M. L. Alvarez et al., Annotated dataset of simulated voiding sound for "
                  "urine flow estimation, 2025 (CC BY)",
        "note": "실제 녹음 성능은 업로더 단위 교차검증(metrics.real_cv)이 근거이고, 이 모델은 그 뒤 "
                "실제 녹음 전체로 다시 학습한 것. 입력은 v7과 같은 126차원 특징(피크정규화된 1초 창). "
                "림 마이크 성능은 미검증. dataset_v4 의 '화장실' 녹음은 물소리/샤워 등으로 보고 "
                "(아무도 듣지 않음) 음성으로 썼다."
                + ("" if D.get("v4") else " !! dataset_v4 없이 학습한 임시 모델: 배포 금지."),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    joblib.dump(bundle, out_path)
    print(f"  저장: {out_path}  ({os.path.getsize(out_path)/1048576:.2f} MB)")

    # ---- 왕복 검증: 저장본 재로드 -> wav 파일에서 곧바로 추론 (live_demo 방식 = 확률)
    print("\n" + "=" * 80)
    print("[3] 저장본 왕복 검증 (재로드 -> wav -> predict_proba >= default_threshold)")
    print("    실제 녹음은 이 모델의 학습에 들어갔으므로 여기 정답률은 성능이 아니라 동작 확인용")
    print("=" * 80)
    rb = joblib.load(out_path)
    sets = []
    if has_real:
        rr = read_csv(REAL_MAN)
        sets += [("real_onset", 1, [real_path(x) for x in rr if x["kind"] == "real_onset"]),
                 ("real 음성", 0, [real_path(x) for x in rr if x["label"] == "0"])]
    if D.get("deusto"):
        rr = [x for x in read_csv(URINE_MAN) if x["split"] == "test"]
        sets += [("onset", 1, [urine_path(x) for x in rr if x["kind"] == "onset"]),
                 ("neg_onset", 0, [urine_path(x) for x in rr if x["kind"] == "neg_onset"])]
    for name, lab, ps in sets:
        ps = ps[::max(1, len(ps) // 100)][:100]
        if not ps:
            continue
        Xs = rb["scaler"].transform(np.array(pmap(_feat, ps)))
        by_p = rb["model"].predict_proba(Xs)[:, 1] >= rb["default_threshold"]
        by_l = rb["model"].decision_function(Xs) >= rb["default_threshold_logit"]
        print(f"  {name:11s} n={len(ps):3d}  정답률 {(by_p == bool(lab)).mean()*100:5.1f}%  "
              f"확률/로짓 판정 불일치 {int((by_p != by_l).sum())}개")


if __name__ == "__main__":
    main()
