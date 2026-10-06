"""
스트리밍 게이트 평가 — 제품 관점의 수치
========================================
[왜] train_urine.py 의 수치는 '잘라 놓은 1초 창'의 정답률이다. 제품은 소리를 계속 듣다가
     "지금 소변 중"이면 소음 대책을 켜고 끝나면 끈다. 그래서 물어야 할 것은
       - 소변이 시작되고 몇 초 만에 켜지는가
       - 소변이 이어지는 동안 얼마나 켜져 있는가
       - 소변이 아닌 소리에서 한 시간에 몇 번, 얼마나 오래 잘못 켜지는가
     이다. live_demo.py 처럼 녹음 전체를 1초 창 / 0.5초 간격으로 훑어서 잰다.

[정직한 평가] 실제 소변 녹음(Freesound)은 '그 업로더를 학습에서 뺀' fold 모델과 그 fold 의
     임계값으로 채점한다. dataset_v4 쪽은 test split 의 '원본' 녹음(학습에 안 쓴 파일)을
     저장된 최종 모델로 채점한다. 방귀 검출기는 dataset_v4 로만 학습했으므로 실제 소변 녹음에도
     저장된 모델을 그대로 쓴다.

[게이트] 창마다 나오는 판정을 그대로 쓰면 깜빡거린다. [1][2] 는 예전부터 보고해 온 세 가지를 비교한다
     (소변 검출기만. 수치가 이어지는지 확인하는 기준이다).
     raw      : 창 판정 그대로
     hold     : 한 번 켜지면 마지막 검출 뒤 HOLD_S 초 유지
     vote+hold: 최근 3개 창 중 2개 이상 검출되면 켜고, 마지막 검출 뒤 HOLD_S 초 유지

     [3] 은 제품이 실제로 쓰는 게이트다. product_gate.json 의 설정을 runtime.run_gate 로 돌린다
     (live_demo.py 가 부르는 것과 같은 코드). 소변 검출기 + 방귀 검출기, 유지 시간, 최소 세션,
     즉시 트리거가 모두 들어간다. 조건을 하나씩 바꾼 줄을 나란히 찍어서 무엇을 주고 무엇을 받는지 보이게 한다.

사용법:
    python stream_eval.py                 # [1][2] 예전 게이트 비교 + [3] 제품 게이트
    python stream_eval.py --config onset  # 시작음 전용 모델 ([3] 은 제품 모델일 때만 나온다)
    python stream_eval.py --tune-fart     # 방귀 임계값을 dataset_v4 VAL 스트림에서 골라 product_gate.json 에 적는다
    python stream_eval.py --tune-fart --no-write --fart-budget 5    # 표만 본다
    python stream_eval.py --wav-dir DIR   # 임의의 녹음(휴대폰, 림 어레이 WAV)을 제품 경로로 채점한다
    python stream_eval.py --wav-dir rec.wav --rate 52082  # WAV 머리의 샘플레이트가 실제와 다를 때

--wav-dir 는 live_demo.py --wav / replay_array.py 와 같은 창(runtime.hop_windows)과 같은 이득 보정
(runtime.apply_gain_cal, 4채널 녹음에만. --no-gain-cal 로 끈다)을 쓴다. 같은 파일이면 세 도구의 로짓이 같다.
"""

import os
import re
import csv
import json
import time
import datetime
import argparse
import collections
import unicodedata

from robustness import MAX_WORKERS, category      # 스레드 수 고정 부작용 포함

import numpy as np
import joblib
import soundfile as sf
from concurrent.futures import ProcessPoolExecutor

import paths
import runtime as R
import train_urine as T
from build_dataset import SR, WIN, SILENCE_RMS, peak_normalize
from finalize_model import featurize
from label_urine import load_audio, SRC as REAL_SRC
from build_urine_real import read_labels, assign_folds, is_outdoor

HOP_S = 0.5
WIN_S = WIN / SR
HOLD_S = 3.0
UDS = paths.URINE_DS
CONFIGS = {"steady": dict(with_steady=True, model="urine_detector_v1.joblib"),
           "onset": dict(with_steady=False, model="urine_onset_v1.joblib")}

FART_CAT = "방귀"
DET_LABEL = {"urine": "소변", "fart": "방귀"}
FART_BUDGET = 8.0                 # --tune-fart: 방귀가 아닌 카테고리의 오작동(회/시간) 평균 상한
BLIND_RECOVER_S = 3.0             # [3] '꺼진 뒤에도 가려진다' 줄: 마스킹 음이 사그라드는 동안으로 치는 시간
AUDIO_EXT = (".wav", ".flac", ".ogg", ".aiff", ".aif", ".mp3", ".m4a")


# ---------------------------------------------------------------- 특징 (녹음 전체)
def _feats(path):
    try:
        y, _ = load_audio(path)
    except Exception:
        return None
    X, ok = [], []
    for st in range(0, len(y) - WIN + 1, int(HOP_S * SR)):
        w = y[st:st + WIN]
        good = np.sqrt(np.mean(w ** 2)) >= SILENCE_RMS
        ok.append(good)
        X.append(featurize(peak_normalize(w)) if good else np.zeros(T.N_DIM, np.float32))
    if not X:
        return None
    return np.array(X, np.float32), np.array(ok)


def stream_features(name, files):
    """files: {키: 경로}. 0.5초 간격 창 특징을 캐시한다 (모델/게이트를 바꿔 가며 다시 쓰려고)."""
    cache = os.path.join(UDS, f"stream_{name}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if "__req__" in z.files and set(files) <= set(z["__req__"]):     # 일부만 요청해도 캐시를 쓴다
            print(f"  스트림 특징 캐시 재사용 ({os.path.basename(cache)})")
            return {k: (z[f"X{i}"], z[f"ok{i}"]) for i, k in enumerate(z["__keys__"]) if k in files}
    keys = sorted(files)
    print(f"  스트림 특징 추출 [{name}] 녹음 {len(keys)}개...", flush=True)
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        res = list(ex.map(_feats, [files[k] for k in keys], chunksize=4))
    keep = [(k, r) for k, r in zip(keys, res) if r is not None]
    save = {"__keys__": np.array([k for k, _ in keep], dtype=object),
            "__req__": np.array(keys, dtype=object)}      # 읽기 실패한 것도 '요청했던 목록'에는 남긴다
    for i, (_, (X, ok)) in enumerate(keep):
        save[f"X{i}"], save[f"ok{i}"] = X, ok
    np.savez_compressed(cache, **save)
    print(f"  창이 안 나온 녹음 {len(keys) - len(keep)}개 (1초 미만이거나 읽기 실패), 캐시 저장: {cache}")
    return {k: r for k, r in keep}


def logits(model, X, ok):
    s = model[0].decision_function(model[1].transform(X))
    s[~ok] = -99.0
    return s


def short_fart_features(split, files, feats):
    """1초 미만이라 스트림 평가(창이 하나도 안 나온다)에서 빠지는 방귀 녹음의 특징.
    앞을 0 으로 채운 1초 창 하나로 만든다 (runtime.to_model_window 가 1초 미만 입력을 다루는 방식).
    files: 요청했던 {키: 경로}, feats: stream_features 의 결과. 반환 (X (n,126), ok (n,), 빠진 방귀 녹음 수).
    읽지 못했거나 비어 있거나 1초 이상인데 빠진 녹음은 ok=False 로 남긴다 (검출 못 한 것으로 센다).
    0 으로 채운 창은 실제 스트림(주변 소음 위의 짧은 방귀)과 다르므로 이 수치는 어림이다."""
    keys = sorted(k for k in files if k.startswith("fart/") and k not in feats)
    cache = os.path.join(UDS, f"stream_v4{split}_short.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if list(z["keys"]) == keys:
            return z["X"], z["ok"], len(keys)
    print(f"  1초 미만 방귀 녹음 특징 추출 [{split}] {len(keys)}개...", flush=True)
    X, ok = np.zeros((len(keys), T.N_DIM), np.float32), np.zeros(len(keys), bool)
    for i, k in enumerate(keys):
        try:
            y, _ = load_audio(files[k])
        except Exception:
            continue
        if not 0 < len(y) < WIN:
            continue
        w = np.concatenate([np.zeros(WIN - len(y), np.float32), np.asarray(y, np.float32)])
        if np.sqrt(np.mean(w ** 2)) < SILENCE_RMS:
            continue
        X[i], ok[i] = featurize(peak_normalize(w)), True
    np.savez_compressed(cache, keys=np.array(keys, dtype=object), X=X, ok=ok)
    print(f"  캐시 저장: {cache}  (쓸 수 있는 것 {int(ok.sum())}개)")
    return X, ok, len(keys)


def short_fart_on(cfg, dets, X, ok, thr, names=None):
    """1초 미만 방귀 녹음마다 '창 하나를 제품 게이트에 넣었을 때 켜지는가'. dets: 검출기 목록, thr: {이름: 로짓 임계값}."""
    if len(X) == 0:
        return np.zeros(0, bool)
    z = {d.name: d.logit(X) for d in dets}
    return np.array([bool(ok[i]) and bool(run_product(cfg, {n: z[n][i:i + 1] for n in z}, ok[i:i + 1], thr, names)["on"].any())
                     for i in range(len(X))])


def v4_originals(split, excl):
    """dataset_v4 의 한 split 에 속한 '원본' 녹음. 반환: ({키: 경로}, {키: 카테고리}, 제외 목록에 걸린 원본 수)."""
    with open(T.V4_MAN, encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == split]
    files, cats = {}, {}
    n_excl = len({r["source_file"] for r in rows if r["source_file"] in excl})
    for r in rows:
        if r["source_file"] in excl:
            continue
        sub = "fart" if r["label"] == "1" else "not_fart"
        key = f"{sub}/{r['source_file']}"
        files[key] = os.path.join(paths.RAW, sub, r["source_file"])
        cats[key] = FART_CAT if r["label"] == "1" else category(r["source_file"])
    return files, cats, n_excl


# ---------------------------------------------------------------- 게이트
def gate(hit, mode):
    """hit: 창마다의 검출(bool). 반환: 각 판정 시각(창 끝)에서 게이트가 켜져 있는가."""
    n = len(hit)
    if mode == "raw":
        return hit.copy()
    hold = int(round(HOLD_S / HOP_S))
    trig = hit.copy()
    if mode == "vote+hold":
        trig = np.array([hit[max(0, i - 2):i + 1].sum() >= 2 for i in range(n)])
    on, last = np.zeros(n, bool), -10 ** 9
    for i in range(n):
        if trig[i]:
            last = i
        # 켜진 뒤에는 '검출이 이어지는 동안 + hold' 유지 (vote 는 켜는 조건에만 쓴다)
        if hit[i] and i - last <= hold:
            last = i
        on[i] = i - last <= hold
    return on


def dec_time(i):
    return i * HOP_S + WIN_S          # 창 i 의 판정이 나오는 시각 = 창의 끝


def run_product(cfg, z, ok, thr, names=None, **kw):
    """캐시된 로짓에 제품 게이트를 돌린다. runtime.run_gate = 실시간이 부르는 것과 같은 코드.
    z: {검출기 이름: 로짓 배열}, thr: {검출기 이름: 로짓 임계값}, names: 일부 검출기만 쓸 때.
    kw 는 run_gate 로 넘긴다 (예: blind_while_on=True)."""
    use = [n for n in cfg.names if names is None or n in names]
    c = cfg if len(use) == len(cfg.names) else cfg.only(*use)
    return R.run_gate(c, {n: z[n] for n in use}, hop_s=HOP_S, t0=WIN_S, valid=ok,
                      detectors={n: thr[n] for n in use}, **kw)


# ---------------------------------------------------------------- 폴드 모델
def fold_models(cfg, a, D, excl):
    tag = cfg + ("_dense" if a.dense_cat else "")
    cache = os.path.join(UDS, f"stream_folds_{tag}.joblib")
    # 학습 데이터를 바꾸는 것은 전부 키에 넣는다. (제외 목록을 빼먹어서, 목록을 바꾼 뒤에도
    # 예전 fold 모델이 그대로 쓰인 적이 있다.)
    key = "|".join([T.md5(T.REAL_MAN), T.md5(T.V4_MAN),
                    T.md5(T.URINE_MAN) if os.path.exists(T.URINE_MAN) else "-",
                    str(a.dense_cat), ",".join(sorted(excl)), str(len(T.train_set(D, a, [0])["y"]))])
    if os.path.exists(cache):
        b = joblib.load(cache)
        if b.get("key") == key:
            print(f"  fold 모델 캐시 재사용 ({os.path.basename(cache)})")
            return b["models"]
    out = []
    for t in range(T.N_FOLDS):
        budget = T.real_budget(D, a, [t])
        m = T.fit(T.train_set(D, a, [t], budget))
        thr, _ = T.pick_thresholds(D, a, t, budget)
        out.append((m, thr))
        print(f"  fold {t} 모델 준비 (임계 로짓 {thr['recall_80']:.2f})", flush=True)
    joblib.dump({"key": key, "models": out}, cache)
    return out


# ---------------------------------------------------------------- 평가
def _wavg(v):
    return float(np.average([x[0] for x in v], weights=[x[1] for x in v])) * 100 if v else float("nan")


def real_metrics(files, feats, gate_of):
    """실제 소변 녹음의 지표. gate_of(f) -> (on, remaining_s 또는 None).
    on: 판정 시각마다 게이트가 켜져 있는가. remaining_s: 그 시각에 '검출이 더 없으면 몇 초 뒤에 꺼지는가'
    (runtime.run_gate 가 준다. 없으면 '끝난 뒤 꺼지기까지'는 재지 않는다)."""
    lat, lat_new, cov, det, false_on, bg_on, tail = [], [], [], [], [], [], []
    n_tail_open = n_tail_next = 0
    for f in files:
        if f["file"] not in feats:
            continue
        on, rem = gate_of(f)
        tt = np.array([dec_time(i) for i in range(len(on))])
        occupied = np.zeros(len(on), bool)
        for s in f["segs"]:
            inside = (tt > s["s"]) & (tt <= s["e"] + WIN_S)
            occupied |= (tt > s["s"] - 0.5) & (tt <= s["e"] + WIN_S + HOLD_S)
            if s["status"] == "use":
                if not inside.any():
                    continue
                det.append(bool(on[inside].any()))
                core = (tt > s["s"] + 1.0) & (tt <= s["e"])      # 창이 소변으로 가득 찬 뒤
                if core.any():
                    cov.append((float(on[core].mean()), int(core.sum())))
                if s["onset"] and on[inside].any():
                    lat.append(float(tt[inside][np.argmax(on[inside])] - s["s"]))
                    before = on[tt <= s["s"]]
                    if not (len(before) and before[-1]):         # 소변이 시작될 때 꺼져 있다가 새로 켜진 구간
                        lat_new.append(lat[-1])
                if rem is not None and on[inside].any():
                    # 이 구간에서 마지막으로 켜져 있던 시각부터 '켜짐'이 이어지는 끝까지 따라간다
                    k = int(np.flatnonzero(inside & on)[-1])
                    while k + 1 < len(on) and on[k + 1]:
                        k += 1
                    t_off = float(tt[k] + rem[k])                # 더 검출이 없으면 꺼지는 시각
                    if any(x["status"] == "use" and s["s"] < x["s"] < t_off for x in f["segs"]):
                        n_tail_next += 1                         # 꺼지기 전에 다음 소변이 시작됐다: 세지 않는다
                    else:
                        tail.append(max(0.0, t_off - s["e"]))
                        n_tail_open += k == len(on) - 1          # 녹음이 먼저 끝났다 (남은 유지 시간을 더한 값)
            elif s["status"] == "exclude":
                core = (tt > s["s"] + 1.0) & (tt <= s["e"])
                if core.any():
                    false_on.append((float(on[core].mean()), int(core.sum()), s["note"]))
        rest = ~occupied
        if rest.any():
            bg_on.append((float(on[rest].mean()), int(rest.sum())))
    nan = float("nan")
    return {"n_seg": len(det), "detected": float(np.mean(det)) * 100,
            "latency_med": float(np.median(lat)) if lat else nan,
            "latency_p90": float(np.percentile(lat, 90)) if lat else nan,
            "n_lat": len(lat), "coverage": _wavg(cov),
            "flush_on": _wavg(false_on), "n_flush": len(false_on), "bg_on": _wavg(bg_on),
            "n_pre_on": len(lat) - len(lat_new), "n_lat_new": len(lat_new),
            "latency_new_med": float(np.median(lat_new)) if lat_new else nan,
            "latency_new_p90": float(np.percentile(lat_new, 90)) if lat_new else nan,
            "tail_med": float(np.median(tail)) if tail else nan,
            "tail_p90": float(np.percentile(tail, 90)) if tail else nan,
            "n_tail": len(tail), "n_tail_open": int(n_tail_open), "n_tail_next": int(n_tail_next)}


def eval_real(models, feats, files, mode, op):
    """실제 소변 녹음 ([1] 의 예전 게이트). 반환 dict."""
    def gate_of(f):
        X, ok = feats[f["file"]]
        m, thr = models[f["fold"]]
        return gate(logits(m, X, ok) >= thr[op], mode), None
    return real_metrics(files, feats, gate_of)


def static_metrics(feats, cats, on_of):
    """소변이 없는 녹음(dataset_v4 원본). on_of(키) -> 켜짐 배열, 또는 (켜짐 배열, remaining_s 배열). 카테고리별 dict:
    on_pct 켜진 시간 %, per_h 시간당 켜진 횟수, hours, acts 켜진 횟수, files 녹음 수, files_on 한 번이라도 켜진 녹음 수,
    on_pct_full 녹음이 끝날 때 켜져 있던 세션의 남은 유지 시간(tail_s)까지 더한 켜진 시간 %, n_cut 그런 세션 수.
    (원본 녹음은 평균 22~62초라서, 한 번 켜지면 최소 15초인 게이트는 녹음 끝에서 잘린다. on_pct 는 그만큼 작게 나온다.
    remaining_s 를 안 주면 on_pct_full = on_pct.)"""
    acc = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0.0, 0])   # on 프레임, 전체 프레임, 켜짐 횟수, 켜진 녹음, 녹음, 잘린 시간, 잘린 세션
    for k in feats:
        res = on_of(k)
        on, rem = res if isinstance(res, tuple) else (res, None)
        a = acc[cats[k]]
        a[0] += int(on.sum())
        a[1] += len(on)
        a[2] += int((on[1:] & ~on[:-1]).sum() + on[0])
        a[3] += int(on.any())
        a[4] += 1
        if rem is not None and len(on) and on[-1]:
            a[5] += float(rem[-1])
            a[6] += 1
    out = {}
    for c, (o, n, r, fo, nf, tail, ncut) in acc.items():
        hours = n * HOP_S / 3600
        out[c] = {"on_pct": o / n * 100, "per_h": r / hours, "hours": hours,
                  "acts": r, "files": nf, "files_on": fo,
                  "on_pct_full": (o * HOP_S + tail) / (n * HOP_S) * 100, "tail_s": tail, "n_cut": ncut}
    return out


def eval_static(model, thr, feats, cats, mode):
    """소변이 없는 녹음(dataset_v4 test 원본). 카테고리별 (켜진 시간 %, 시간당 오작동 횟수, 시간)."""
    res = static_metrics(feats, cats, lambda k: gate(logits(model, *feats[k]) >= thr, mode))
    return {c: (r["on_pct"], r["per_h"], r["hours"]) for c, r in res.items()}


# ---------------------------------------------------------------- 표 찍기 (한글 폭 맞추기)
def _dw(s):
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def lj(s, w):
    return s + " " * max(0, w - _dw(s))


def rj(s, w):
    return " " * max(0, w - _dw(s)) + s


def neg_cats(cats):
    """방귀가 아닌 카테고리 이름 (정렬)."""
    return sorted({c for c in cats.values() if c != FART_CAT})


def cat_summary(feats, cats):
    n = collections.Counter(cats[k] for k in feats)
    h = collections.Counter()
    for k, (_, ok) in feats.items():
        h[cats[k]] += len(ok) * HOP_S / 3600
    return ", ".join(f"{c} {n[c]}개 {h[c]:.2f}시간" for c in sorted(n))


# ---------------------------------------------------------------- [3] 제품 게이트
def gate_variants(cfg):
    """[3] 에서 나란히 보는 게이트 조건: (이름, 설정, run_gate 추가 인자)."""
    legacy = cfg.replace(hangover_s=HOLD_S, min_session_s=0.0)
    no_inst = cfg
    for d in cfg.detectors:
        if d.instant_margin is not None:
            legacy = legacy.with_detector(d.name, instant_margin=None)
            no_inst = no_inst.with_detector(d.name, instant_margin=None)
    if "urine" in cfg.names:
        legacy = legacy.with_detector("urine", vote=(2, 3))
    return [(f"예전 조건 (유지 {HOLD_S:g}초, 최소 0, 즉시 없음)", legacy, {}),
            (f"제품 설정 (유지 {cfg.hangover_s:g}초, 최소 {cfg.min_session_s:g}초)", cfg, {}),
            ("  즉시 트리거 없음", no_inst, {}),
            ("  최소 세션 0초", cfg.replace(min_session_s=0.0), {}),
            ("  최소 세션 20초", cfg.replace(min_session_s=20.0), {}),
            ("  마스킹 중 탐지 0 가정", cfg, {"blind_while_on": True}),
            (f"  마스킹 중 + 꺼진 뒤 {BLIND_RECOVER_S:g}초 탐지 0", cfg,
             {"blind_while_on": True, "blind_recover_s": BLIND_RECOVER_S})]


def product_section(cfg, models, files, real_feats, v4_feats, v4_cat, v4_short=None):
    """[3] 게이트 설정(product_gate.json)을 runtime.run_gate 로 돌려 본다. 모델과 임계값은 설정에 적힌 대로.
    v4_short: short_fart_features 의 결과 (X, ok, 개수). 주면 1초 미만 방귀 녹음의 검출도 같이 낸다."""
    if abs(cfg.hop_s - HOP_S) > 1e-9:
        print(f"  건너뜀: 캐시된 스트림 특징은 {HOP_S:g}초 간격인데 설정의 hop_s 는 {cfg.hop_s:g}초입니다.")
        return
    if "urine" not in cfg.names:
        print("  건너뜀: 설정에 urine 검출기가 없습니다.")
        return
    dets = R.load_detectors(cfg)
    names = cfg.names
    uc = cfg.detector("urine")
    print(R.describe(cfg, dets))

    # 로짓은 한 번만 계산한다. 실제 소변 녹음의 소변 검출기는 그 업로더를 뺀 fold 모델 + 그 fold 의 임계값
    def fold_thr(thr, d):
        if uc.op is None:
            return d.thr_logit
        if uc.op not in thr:
            raise R.ConfigError(f"fold 모델에 운용점 '{uc.op}' 의 임계값이 없습니다 (있는 것: {sorted(thr)})")
        return float(thr[uc.op])

    files = [f for f in files if f["file"] in real_feats]
    zr, thr_r = {}, {}
    for f in files:
        X, _ = real_feats[f["file"]]
        m, thr = models[f["fold"]]
        zr[f["file"]] = {d.name: (m[0].decision_function(m[1].transform(X)) if d.name == "urine" else d.logit(X))
                         for d in dets}
        thr_r[f["file"]] = {d.name: (fold_thr(thr, d) if d.name == "urine" else d.thr_logit) for d in dets}
    zv = {k: {d.name: d.logit(X) for d in dets} for k, (X, _) in v4_feats.items()}
    thr_v = {d.name: d.thr_logit for d in dets}
    print(f"  소변 검출기: 실제 소변 녹음은 fold 모델과 그 fold 의 임계값"
          f"({uc.op or '설정 임계값'}), dataset_v4 는 저장된 모델(임계 로짓 {thr_v['urine']:+.3f}).")
    if len(names) > 1:
        print("  그 밖의 검출기: 어디서나 저장된 모델 (같은 126차원 특징, 각자의 scaler).")

    variants = gate_variants(cfg)
    legacy = variants[0][1]

    def real_row(c, use, kw):
        def gate_of(f):
            r = run_product(c, zr[f["file"]], real_feats[f["file"]][1], thr_r[f["file"]], use, **kw)
            return r["on"], r["remaining_s"]
        return real_metrics(files, real_feats, gate_of)

    # 예전 조건(소변만)을 run_gate 로 돌린 것이 [1][2] 의 vote+hold 와 녹음마다 같은가
    bad = n_cmp = 0
    for f in files:
        ok = real_feats[f["file"]][1]
        z = zr[f["file"]]["urine"].copy()
        z[~ok] = -99.0
        a = run_product(legacy, zr[f["file"]], ok, thr_r[f["file"]], ["urine"])["on"]
        bad += not np.array_equal(a, gate(z >= thr_r[f["file"]]["urine"], "vote+hold"))
        n_cmp += 1
    for k, (_, ok) in v4_feats.items():
        z = zv[k]["urine"].copy()
        z[~ok] = -99.0
        a = run_product(legacy, zv[k], ok, thr_v, ["urine"])["on"]
        bad += not np.array_equal(a, gate(z >= thr_v["urine"], "vote+hold"))
        n_cmp += 1
    print(f"  확인: 예전 조건(소변만)을 runtime.run_gate 로 돌린 결과가 위 vote+hold 와 "
          + (f"녹음 {n_cmp}개 모두 같다." if bad == 0 else f"!! 녹음 {bad}/{n_cmp}개에서 다르다 !!"))

    others = [n for n in names if n != "urine"]
    sys_label = "시스템 = " + " + ".join(DET_LABEL.get(n, n) for n in names) if others else "소변 검출기"
    rows = [("예전 조건, 소변만 (= [1] vote+hold)", legacy, ["urine"], {})]
    for i, (label, c, kw) in enumerate(variants[1:]):
        rows.append((label, c, None, kw))
        if i == 0:
            for n in names if others else []:
                rows.append((f"  {DET_LABEL.get(n, n)} 검출기만", c, [n], {}))

    print(f"\n  (가) 실제 소변 녹음 {len(files)}개. 표시가 없는 줄은 {sys_label}")
    W = 38
    print("  " + lj("게이트", W) + rj("소변 구간", 10) + rj("켜지기까지", 14) + rj("소변 중", 10)
          + rj("끝난 뒤 꺼지기까지", 20) + rj("물내림 등", 11) + rj("그 외 구간", 11))
    print("  " + lj("", W) + rj("검출", 10) + rj("중앙", 8) + rj("90%", 6) + rj("켜진 시간", 10)
          + rj("중앙", 12) + rj("90%", 8) + rj("에서 켜짐", 11) + rj("켜짐", 11))
    res_real = []
    for label, c, use, kw in rows:
        r = real_row(c, use, kw)
        res_real.append(r)
        print("  " + lj(label, W) + f"{r['detected']:9.1f}%{r['latency_med']:7.2f}s{r['latency_p90']:5.2f}s"
              f"{r['coverage']:9.1f}%{r['tail_med']:11.1f}s{r['tail_p90']:7.1f}s"
              f"{r['flush_on']:10.1f}%{r['bg_on']:10.1f}%", flush=True)
    r0, r1 = res_real[0], res_real[1]
    print(f"  (소변 구간 {r1['n_seg']}개, 시작 시각이 있는 구간 {r1['n_lat']}개, 물내림 등 구간 {r1['n_flush']}개.)")
    print(f"  ※ '켜지기까지'는 [1] 과 같은 정의다: 소변이 시작되기 전부터 켜져 있던 구간도 들어간다"
          f" (예전 조건 {r0['n_pre_on']}개, 제품 설정 {r1['n_pre_on']}개).\n"
          f"     꺼져 있다가 새로 켜진 구간만 보면 중앙/90%: 예전 조건 {r0['latency_new_med']:.2f}s/{r0['latency_new_p90']:.2f}s"
          f" ({r0['n_lat_new']}개), 제품 설정 {r1['latency_new_med']:.2f}s/{r1['latency_new_p90']:.2f}s ({r1['n_lat_new']}개).")
    print(f"  ※ '끝난 뒤 꺼지기까지' = 소변 구간이 끝난 시각부터 게이트가 꺼지는 시각까지. 꺼지기 전에 다음 소변이\n"
          f"     시작된 구간은 뺐다(제품 설정 {r1['n_tail_next']}개). 녹음이 먼저 끝난 구간은 남은 유지 시간을 더했다"
          f"(제품 설정 {r1['n_tail_open']}/{r1['n_tail']}개).\n"
          f"     뒤따르는 물내림 소리에 다시 검출돼 길어진 것도 들어 있다.")
    print(f"  ※ '그 외 구간'은 [1] 과 같은 정의(구간 끝 + {WIN_S + HOLD_S:g}초까지는 뺀다)라서, 유지 시간이 길어지면 소변이\n"
          f"     끝난 뒤의 꼬리가 여기에 잡힌다.")
    print(f"  ※ '마스킹 중 탐지 0 가정' = 게이트가 켜져 있는 동안의 검출을 전부 지운 경우. 최악은 아니다: 마스킹 음은 꺼진\n"
          f"     뒤에도 사그라드는 동안(해제 시상수 2.5초) 검출기를 가린다. 그 아래 줄은 꺼진 뒤 {BLIND_RECOVER_S:g}초도 지운 경우다.\n"
          f"     실제로 얼마나 가리는지는 스피커 음량과 위치에 달렸고, 림 녹음으로 재 본 적이 없다.")

    print(f"\n  (나) 소변이 없는 녹음 (dataset_v4 test 원본: {cat_summary(v4_feats, v4_cat)})")
    cats = neg_cats(v4_cat)
    has_fart = any(v == FART_CAT for v in v4_cat.values())
    n_short = 0
    if has_fart and v4_short is not None:
        Xs, oks, n_short = v4_short
    sets = [([n], f"{DET_LABEL.get(n, n)} 검출기만") for n in names]
    if others:
        sets.append((None, sys_label))
    CW = 28
    for use, title in sets:
        print(f"\n    [{title}]  회/h = 시간당 켜진 횟수, % = 켜진 시간 (괄호 = 녹음 끝에서 잘린 유지 시간까지 더한 값)")
        print("    " + lj("게이트", W) + "".join(rj(c, CW) for c in cats)
              + (rj("방귀 녹음 검출: 1초 이상", 28) + (rj("1초 미만", 10) + rj("전체", 8) if n_short else "")
                 if has_fart else ""))
        for label, c, kw in variants:
            def on_of(k):
                r = run_product(c, zv[k], v4_feats[k][1], thr_v, use, **kw)
                return r["on"], r["remaining_s"]
            res = static_metrics(v4_feats, v4_cat, on_of)
            line = "    " + lj(label, W) + "".join(
                rj(f"{res[x]['per_h']:.1f}회/h {res[x]['on_pct']:5.2f}% ({res[x]['on_pct_full']:5.2f}%)", CW) for x in cats)
            if has_fart:
                fr = res[FART_CAT]
                line += rj(f"{fr['files_on'] / fr['files'] * 100:.1f}% ({fr['files_on']}/{fr['files']})", 28)
                if n_short:
                    son = int(short_fart_on(c, dets, Xs, oks, thr_v, use).sum())
                    line += rj(f"{son / n_short * 100:.1f}%", 10) + rj(f"{(fr['files_on'] + son) / (fr['files'] + n_short) * 100:.1f}%", 8)
            print(line, flush=True)
    print("\n  ※ 켜진 시간 %: 원본 녹음이 짧아서(평균 22~62초) 한 번 켜지면 최소 "
          f"{cfg.min_session_s:g}초인 세션이 녹음 끝에서 잘린다.\n"
          "     괄호 안은 녹음이 끝날 때 켜져 있던 세션의 남은 유지 시간을 더해 녹음 길이로 나눈 값이다 (회/h 는 그대로).")
    if has_fart:
        print("  ※ 방귀 녹음 검출 = 한 번이라도 켜진 녹음의 비율. '1초 이상' 은 스트림으로 훑은 녹음이다."
              + (f"\n     '1초 미만' {n_short}개는 창이 하나도 안 나와 스트림 평가에서 빠지는 녹음이다. 앞을 0 으로 채운 1초 창 하나를\n"
                 f"     게이트에 넣어 채점했다 (실제 스트림에서는 0 이 아니라 주변 소음이 채우므로 어림값이다). '전체' = 둘을 합친 것."
                 if n_short else " 1초 미만이라 창이 하나도 안 나오는 방귀 녹음은 여기에 없다."))
    print("  ※ '화장실' 녹음에 대한 주의는 [2] 와 같다 (대부분 양치질/세수/샤워, 미확인 소변이 섞여 있을 수 있다).")


# ---------------------------------------------------------------- --tune-fart
def default_fart_grid(bundle_default):
    """0.80~0.99 (0.01 간격) + 0.995 + 번들 기본값."""
    g = {round(0.80 + 0.01 * i, 2) for i in range(20)} | {0.995, float(bundle_default)}
    return sorted(g)


def fart_row(cfg, p, feats, cats, z, thr_all=None, short=None):
    """방귀 임계값 p 에서의 수치. 방귀 검출기만 제품 게이트(설정의 유지/최소 세션/투표)로 돌린다.
    thr_all({검출기: 로짓 임계값})을 주면 다른 검출기까지 합친 시스템 수치도 낸다.
    short = (방귀 검출기, X, ok, 개수): 1초 미만 방귀 녹음(short_fart_features)의 검출도 같이 낸다."""
    thr = {"fart": R.logit_of(p)}

    def on_of(k):
        r = run_product(cfg, z[k], feats[k][1], thr, ["fart"])
        return r["on"], r["remaining_s"]
    res = static_metrics(feats, cats, on_of)
    neg = neg_cats(cats)
    row = {"p": float(p), "per_h": {c: res[c]["per_h"] for c in neg}, "on_pct": {c: res[c]["on_pct"] for c in neg},
           "on_pct_full": {c: res[c]["on_pct_full"] for c in neg},
           "mean_per_h": float(np.mean([res[c]["per_h"] for c in neg]))}
    if FART_CAT in res:
        row.update(fart_files=res[FART_CAT]["files"], fart_files_on=res[FART_CAT]["files_on"],
                   fart_det=res[FART_CAT]["files_on"] / res[FART_CAT]["files"] * 100)
        if short is not None and short[3]:
            det, Xs, oks, n_short = short
            son = int(short_fart_on(cfg, [det], Xs, oks, thr, ["fart"]).sum())
            row.update(short_files=n_short, short_files_on=son, short_det=son / n_short * 100,
                       all_det=(row["fart_files_on"] + son) / (row["fart_files"] + n_short) * 100)
    if thr_all is not None:
        thr2 = dict(thr_all, fart=thr["fart"])
        rs = static_metrics(feats, cats, lambda k: run_product(cfg, z[k], feats[k][1], thr2)["on"])
        row["sys_per_h"] = {c: rs[c]["per_h"] for c in neg}
        row["sys_on_pct"] = {c: rs[c]["on_pct"] for c in neg}
        if FART_CAT in rs:
            row["sys_fart_det"] = rs[FART_CAT]["files_on"] / rs[FART_CAT]["files"] * 100
    return row


def choose_fart_threshold(rows, budget):
    """예산(방귀가 아닌 카테고리의 회/시간 평균) 이하인 가장 낮은 임계값의 줄. 없으면 None.
    위에서부터 내려오다 예산을 처음 넘는 곳에서 멈춘다: 임계값을 많이 낮추면 세션이 서로 붙어
    '켜진 횟수'가 도로 줄어드는데, 그런 구간을 고르지 않기 위해서다."""
    best = None
    for r in sorted(rows, key=lambda r: -r["p"]):
        if r["mean_per_h"] > budget:
            break
        best = r
    return best


def _json_text(o, ind=0, width=170):
    """사람이 읽기 좋은 JSON 글. 값이 전부 숫자/문자열인 짧은 객체와 목록은 한 줄에 쓴다."""
    flat = json.dumps(o, ensure_ascii=False)
    if not isinstance(o, (dict, list)) or not o:
        return flat
    simple = all(not isinstance(v, (dict, list)) for v in (o.values() if isinstance(o, dict) else o))
    if simple and (isinstance(o, list) or len(flat) <= width - ind):
        return flat
    pad = " " * (ind + 2)
    if isinstance(o, dict):
        body = [f"{pad}{json.dumps(k, ensure_ascii=False)}: {_json_text(v, ind + 2, width)}" for k, v in o.items()]
        return "{\n" + ",\n".join(body) + "\n" + " " * ind + "}"
    return "[\n" + ",\n".join(pad + _json_text(v, ind + 2, width) for v in o) + "\n" + " " * ind + "]"


def write_fart_threshold(path, prob, tuned):
    """product_gate.json 의 detectors.fart.prob_threshold 와 tuned 만 바꿔 쓴다 (다른 글자는 그대로 둔다)."""
    with open(path, encoding="utf-8", newline="") as fh:
        text = fh.read()
    want = json.loads(text)
    if "prob_threshold" not in want.get("detectors", {}).get("fart", {}):
        raise R.ConfigError(f"{path}: detectors.fart.prob_threshold 가 없어 고쳐 쓸 수 없습니다")
    want["detectors"]["fart"]["prob_threshold"] = prob
    want["tuned"] = tuned
    nl = "\r\n" if "\r\n" in text else "\n"
    new = None
    dec = json.JSONDecoder()
    m = re.search(r'"fart"\s*:\s*\{[^{}]*?"prob_threshold"\s*:\s*', text)
    if m:
        _, end = dec.raw_decode(text, m.end())
        t2 = text[:m.end()] + json.dumps(prob) + text[end:]
        m2 = re.search(r'\n([ \t]*)"tuned"\s*:\s*', t2)
        if m2:
            _, end2 = dec.raw_decode(t2, m2.end())
            t3 = t2[:m2.end()] + _json_text(tuned, len(m2.group(1))).replace("\n", nl) + t2[end2:]
            try:
                if json.loads(t3) == want:
                    new = t3
            except ValueError:
                pass
    if new is None:                       # 파일 모양이 달라 부분 수정이 안 되면 전체를 다시 쓴다 (값은 같다)
        new = (_json_text(want) + "\n").replace("\n", nl)
    R.load_config(json.loads(new))        # 쓰기 전에 설정 검사
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        fh.write(new)
    os.replace(tmp, path)


def _print_fart_table(rows, neg, mark=None, system=None):
    """system: 시스템(검출기 전부) 열의 이름. None 이면 그 열을 찍지 않는다."""
    short = any("short_det" in r for r in rows)
    print("  " + rj("p 임계", 8) + "".join(rj(c, 28) for c in neg) + rj("평균 회/h", 11) + rj("방귀 녹음 검출", 16)
          + (rj("1초 미만", 10) + rj("전체", 8) if short else "") + (rj(f"{system} 회/h", 30) if system else ""))
    for r in rows:
        line = "  " + f"{r['p']:8.4f}" + "".join(
            rj(f"{r['per_h'][c]:.1f}회/h {r['on_pct'][c]:5.2f}% ({r['on_pct_full'][c]:5.2f}%)", 28) for c in neg)
        line += f"{r['mean_per_h']:11.2f}" + rj(f"{r['fart_det']:.1f}%" if "fart_det" in r else "-", 16)
        if short:
            line += (rj(f"{r['short_det']:.1f}%", 10) + rj(f"{r['all_det']:.1f}%", 8)) if "short_det" in r else rj("-", 18)
        if system and "sys_per_h" in r:
            line += rj(" / ".join(f"{r['sys_per_h'][c]:.1f}" for c in neg), 30)
        if mark is not None and r["p"] == mark:
            line += "   <- 선택"
        print(line, flush=True)


def tune_fart(c):
    """방귀 임계값을 dataset_v4 VAL 스트림에서 고른다. TEST 는 고른 뒤에 따로 보고만 한다."""
    cfg = R.load_config(c.gate)
    if "fart" not in cfg.names or cfg.detector("fart").prob_threshold is None:
        raise SystemExit("게이트 설정에 detectors.fart.prob_threshold 가 있어야 합니다.")
    if abs(cfg.hop_s - HOP_S) > 1e-9:
        raise SystemExit(f"캐시된 스트림 특징은 {HOP_S:g}초 간격인데 설정의 hop_s 는 {cfg.hop_s:g}초입니다.")
    dets = {d.name: d for d in R.load_detectors(cfg)}
    fc = cfg.detector("fart")
    p_now = float(fc.prob_threshold)
    p_bundle = float(R.load_bundle(fc.model)["default_threshold"])
    budget = float(c.fart_budget)
    grid = sorted({float(p) for p in c.fart_grid}) if c.fart_grid else default_fart_grid(p_bundle)
    if any(not 0.0 < p < 1.0 for p in grid):
        raise SystemExit("--fart-grid 의 값은 0 과 1 사이여야 합니다.")

    print("=" * 84)
    print("방귀 검출기 운용점 고르기 (dataset_v4 VAL 원본 녹음의 스트림)")
    print("=" * 84)
    print(R.describe(cfg, list(dets.values())))
    excl = T.load_exclude()
    data = {}
    for split in ("val", "test"):
        files, cats, n_excl = v4_originals(split, excl)
        if n_excl:
            print(f"  [{split}] 제외 목록의 원본 {n_excl}개는 뺀다 (소변 확인/의심 파일)")
        feats = stream_features(f"v4{split}", files)
        cats = {k: cats[k] for k in feats}
        z = {k: {d.name: d.logit(X) for d in dets.values()} for k, (X, _) in feats.items()}
        data[split] = (feats, cats, z, files, (dets["fart"],) + short_fart_features(split, files, feats))
    thr_all = {d.name: d.thr_logit for d in dets.values()} if len(dets) > 1 else None

    feats, cats, z, req, short = data["val"]
    neg = neg_cats(cats)
    n_fart_req = sum(k.startswith("fart/") for k in req)
    n_fart = sum(v == FART_CAT for v in cats.values())
    print(f"\n[VAL] 녹음 {len(feats)}개: {cat_summary(feats, cats)}")
    print(f"  (원본 {len(req)}개 중 창이 하나도 안 나온 것 {len(req) - len(feats)}개. "
          f"방귀 녹음 {n_fart_req}개 중 {n_fart_req - n_fart}개가 1초 미만이거나 읽지 못해 빠졌다.)")
    n, m = fc.vote
    gate_txt = f"방귀 검출기만, 투표 {n}/{m}, 유지 {cfg.hangover_s:g}초, 최소 세션 {cfg.min_session_s:g}초"
    print(f"  게이트: {gate_txt} (runtime.run_gate). 회/h = 시간당 켜진 횟수, % = 켜진 시간 "
          "(괄호 = 녹음 끝에서 잘린 유지 시간까지 더한 값)")
    print("  방귀 녹음 검출 = 한 번이라도 켜진 녹음의 비율(1초 이상). '1초 미만' = 창이 안 나와 빠진 녹음을 앞을 0 으로 채운 "
          "창 1개로 채점(어림값), '전체' = 둘을 합친 것. 고르는 기준에는 쓰지 않는다")
    rows = [fart_row(cfg, p, feats, cats, z, short=short) for p in grid]
    best = choose_fart_threshold(rows, budget)
    _print_fart_table(rows, neg, None if best is None else best["p"])
    rule = (f"{' / '.join(neg)} 오작동(회/시간)의 평균이 {budget:g} 이하인 가장 낮은 임계값 "
            f"(높은 쪽에서 내려오다 예산을 처음 넘기 전까지)")
    print(f"\n  기준: {rule}")
    if best is None:
        print(f"  격자의 가장 높은 값({grid[-1]:g})도 예산 {budget:g}회/시간을 넘습니다. 설정 파일은 그대로 둡니다.")
        return
    p_new = best["p"]
    below = [r for r in rows if r["p"] < p_new]
    below = below[-1] if below else None
    print(f"  선택: prob_threshold = {p_new:g}  (지금 설정 {p_now:g}, 번들 기본값 {p_bundle:.4f})")

    tfeats, tcats, tz, treq, tshort = data["test"]
    n_tf = sum(k.startswith("fart/") for k in treq)
    print(f"\n[TEST] 고르는 데 쓰지 않았다. 고른 값에서의 수치만 본다. 녹음 {len(tfeats)}개: {cat_summary(tfeats, tcats)}")
    print(f"  (방귀 녹음 {n_tf}개 중 {n_tf - sum(v == FART_CAT for v in tcats.values())}개가 1초 미만이거나 읽지 못해 빠졌다.)")
    ref = [(p_new, "선택")]
    if abs(p_now - p_new) > 1e-12:
        ref.append((p_now, "바꾸기 전 설정"))
    if all(abs(p_bundle - p) > 1e-12 for p, _ in ref):
        ref.append((p_bundle, "번들 기본값"))
    sys_name = "시스템(" + "+".join(DET_LABEL.get(x, x) for x in cfg.names) + ")"
    trows = [fart_row(cfg, p, tfeats, tcats, tz, thr_all, short=tshort) for p, _ in ref]
    _print_fart_table(trows, neg_cats(tcats), system=sys_name if thr_all is not None else None)
    print("  (" + ", ".join(f"{p:.4f} = {name}" for p, name in ref) + ")")
    test_row = trows[0]

    def short(r, system=False):
        d = {"prob_threshold": r["p"]}
        d.update({c: round(r["per_h"][c], 1) for c in r["per_h"]})
        d["평균"] = round(r["mean_per_h"], 2)
        if "fart_det" in r:
            d["방귀 녹음 검출 %"] = round(r["fart_det"], 1)
        if "short_det" in r:
            d["1초 미만 방귀 녹음 검출 %"] = round(r["short_det"], 1)
            d["방귀 녹음 전체 검출 %"] = round(r["all_det"], 1)
        if system and "sys_per_h" in r:
            d[f"{sys_name} 회/시간"] = " / ".join(f"{c} {r['sys_per_h'][c]:.1f}" for c in r["sys_per_h"])
        return d

    per = lambda r: " / ".join(f"{c} {r['per_h'][c]:.1f}" for c in r["per_h"])

    def det_txt(r):
        """'방귀 녹음 검출 92.6% (1초 미만 265개를 0 으로 채워 넣으면 74.7%, 합쳐서 88.4%)'"""
        t = f"방귀 녹음 검출 {r['fart_det']:.1f}%"
        if "short_det" in r:
            t += (f" (1초 이상 {r['fart_files']}개. 1초 미만 {r['short_files']}개는 앞을 0 으로 채운 창 1개로 채점하면 "
                  f"{r['short_det']:.1f}%, 합쳐서 {r['all_det']:.1f}%)")
        return t
    old = dict(cfg.tuned)
    tuned = dict(old)
    tuned["date"] = datetime.date.today().isoformat()
    tuned["status"] = ("방귀 prob_threshold 만 dataset_v4 VAL 스트림에서 정했다 (stream_eval.py --tune-fart). "
                       "나머지는 리뷰에서 정한 값이고, 실제 림 녹음으로 조정한 값은 아직 하나도 없다.")
    tuned["fart"] = (
        f"prob_threshold {p_new:g}: stream_eval.py --tune-fart 가 dataset_v4 VAL 원본 녹음 {len(feats)}개"
        f"({sum(len(ok) for _, ok in feats.values()) * HOP_S / 3600:.1f}시간)를 0.5초 간격으로 훑어 고른 값. "
        f"기준: {gate_txt}로 돌렸을 때 {rule}. "
        f"VAL: {per(best)} 회/시간(평균 {best['mean_per_h']:.2f}), {det_txt(best)}. "
        f"TEST(고르는 데 쓰지 않음): {per(test_row)} 회/시간, {det_txt(test_row)}. "
        + ("방귀는 창 1~2개로 끝나서 투표를 걸면 검출이 무너진다 -> 1/1. " if (n, m) == (1, 1) else "")
        + "1초 미만 녹음의 수치는 어림이다 (실제 스트림에서는 0 이 아니라 주변 소음이 창을 채운다). 표의 줄은 fart_tune 에 있다.")
    prev = p_now
    if abs(p_now - p_new) <= 1e-12 and isinstance(old.get("fart_tune"), dict):
        prev = old["fart_tune"].get("previous", p_now)      # 같은 값으로 다시 돌렸으면 예전 기록을 남긴다
    block = {
        "date": tuned["date"],
        "command": "python stream_eval.py --tune-fart" + (f" --fart-budget {budget:g}" if budget != FART_BUDGET else "")
                   + (" --fart-grid " + " ".join(f"{p:g}" for p in grid) if c.fart_grid else ""),
        "data": f"dataset_v4 VAL 원본 녹음 {len(feats)}개 ({cat_summary(feats, cats)}), 1초 창 / 0.5초 간격 "
                f"(stream_v4val.npz). 1초 미만이거나 읽지 못해 빠진 방귀 녹음 {n_fart_req - n_fart}개",
        "gate": gate_txt,
        "rule": rule,
        "budget_per_h": budget,
        "grid": ("0.80~0.99 (0.01 간격), 0.995, 번들 기본값 " + f"{p_bundle:.4f}") if not c.fart_grid
                else ", ".join(f"{p:g}" for p in grid),
        "chosen": p_new,
        "previous": prev,
        "val_row": short(best),
    }
    if below is not None:
        block["val_row_one_step_lower"] = short(below)
    block["test_row_not_used_for_choice"] = short(test_row, system=True)
    tuned["fart_tune"] = block

    path = cfg.path
    if c.no_write or path is None:
        print("\n  --no-write: 설정 파일은 그대로 둡니다." if c.no_write else "\n  설정 파일 경로가 없어 쓰지 않습니다.")
        return
    write_fart_threshold(path, p_new, tuned)
    change = f"{p_now:g} -> {p_new:g}" if abs(p_now - p_new) > 1e-12 else f"{p_new:g} (그대로)"
    print(f"\n  {path} 에 적었다: detectors.fart.prob_threshold {change}, tuned.fart / tuned.fart_tune")
    print(R.describe(R.load_config(path)))


# ---------------------------------------------------------------- --wav-dir
def read_any(path):
    """녹음 하나를 읽는다. 반환: ((채널, 샘플) float32, 샘플레이트, 메모).
    wav/flac/ogg/aiff/mp3 는 채널과 샘플레이트를 그대로 둔다. soundfile 이 못 읽는 것(m4a)은
    label_urine.load_audio 로 1채널 16kHz 로 푼다."""
    try:
        x, fs = sf.read(path, dtype="float32", always_2d=True)
        return np.ascontiguousarray(x.T), float(fs), ""
    except Exception:
        y, fs = load_audio(path)
        return np.asarray(y, np.float32)[None, :], float(fs), "1채널 16kHz 로 풀어서 읽음"


def score_stream(eng, sig, fs):
    """(채널, 샘플) 녹음 하나를 제품 경로(runtime.DecisionEngine.step_audio)로 훑는다.
    창은 runtime.hop_windows 가 정한다: 스트림의 실제 샘플레이트로 1.000초, 간격 = 설정의 hop_s, 창의 끝 = round(t*fs).
    live_demo.py --wav / replay_array.py 와 같은 창이다. 1초보다 짧으면 창 하나(앞을 0 으로 채운다).
    반환: 판정(Decision) 목록."""
    eng.reset()
    return [eng.step_audio(sig[:, a:b], fs, t) for t, a, b in R.hop_windows(sig.shape[1], fs, eng.cfg.hop_s)]


def on_runs(ds):
    """판정 목록 -> 켜진 구간 목록. 구간마다 {t0, t1(마지막으로 켜져 있던 판정 시각), rem(그때 남은 유지 시간),
    by: [(시각, 세션을 연 검출기)], open_end(녹음 끝까지 켜져 있었는가)}."""
    runs, cur = [], None
    for i, d in enumerate(ds):
        if not d.on:
            cur = None
            continue
        if cur is None:
            cur = {"t0": d.t, "by": []}
            runs.append(cur)
        cur.update(t1=d.t, rem=d.remaining_s, open_end=i == len(ds) - 1)
        if d.opened_now:
            cur["by"].append((d.t, d.opened_by))
    return runs


def score_dir(c):
    """--wav-dir: 폴더(또는 파일 하나)의 녹음을 제품 경로로 채점한다."""
    cfg = R.load_config(c.gate)
    target = c.wav_dir
    if os.path.isdir(target):
        paths_ = [os.path.join(target, f) for f in sorted(os.listdir(target)) if f.lower().endswith(AUDIO_EXT)]
    elif os.path.isfile(target):
        paths_ = [target]
    else:
        raise SystemExit(f"폴더나 파일이 없습니다: {target}")
    if not paths_:
        raise SystemExit(f"{target} 에 녹음 파일({', '.join(AUDIO_EXT)})이 없습니다.")
    if c.channel:
        try:
            cfg = cfg.replace(classifier_input=c.channel.lower())
        except R.ConfigError as e:
            raise SystemExit(f"--channel: {e}")
    mode = cfg.classifier_input
    eng = R.DecisionEngine(cfg)
    print("=" * 84)
    print(f"녹음 채점 (제품 경로: runtime.DecisionEngine)  {target}")
    print("=" * 84)
    print(eng.describe())
    print(f"  1초 창 / {cfg.hop_s:g}초 간격, 분류기 입력 {mode}"
          + (f", 샘플레이트를 {c.fs:g}Hz 로 본다(--rate)" if c.fs else "") + ". 시각은 창의 끝(판정이 나오는 때)."
          + "\n  이득 보정: " + ("걸지 않는다 (--no-gain-cal)." if c.no_gain_cal
                               else "4채널(어레이) 녹음에만 건다 (array_config.json 의 gain_calibration_db).")
          + " 세션의 끝 = 꺼졌다는 판정이 나오는 시각.")
    eng.warmup()
    names = eng.gate.names
    thr = {d.name: d.thr_logit for d in eng.detectors}
    tot_s = tot_on = tot_act = 0.0
    for j, p in enumerate(paths_):
        name = os.path.basename(p)
        try:
            sig, fs, note = read_any(p)
            if c.fs:
                fs = float(c.fs)
            if sig.shape[1] == 0:
                raise ValueError("빈 파일")
            R.check_channel_mode(mode, sig.shape[0])
            gain_on = False
            if not c.no_gain_cal:
                sig, gain_on = R.apply_gain_cal(sig)
            t0 = time.time()
            ds = score_stream(eng, sig, fs)
        except Exception as e:
            print(f"\n  [{j + 1}/{len(paths_)}] {name}: 건너뜀 ({type(e).__name__}: {e})")
            continue
        dur = sig.shape[1] / fs
        on = np.array([d.on for d in ds], bool)
        runs = on_runs(ds)
        on_s, span = float(on.sum()) * cfg.hop_s, len(ds) * cfg.hop_s      # 판정 하나가 hop 만큼의 시간을 대표한다
        tot_s, tot_on, tot_act = tot_s + span, tot_on + on_s, tot_act + len(runs)
        n_silent = sum(not d.valid for d in ds)
        print(f"\n  [{j + 1}/{len(paths_)}] {name}")
        print(f"      길이 {dur:.1f}초, {sig.shape[0]}채널 {fs:g}Hz, 창 {len(ds)}개 (무음 {n_silent}개)"
              + (", 이득 보정 켬" if gain_on else "")
              + (f", {note}" if note else "") + (", 1초 미만이라 앞을 0 으로 채운 창 1개" if dur < WIN_S else "")
              + f"  [{time.time() - t0:.1f}s]")
        if sig.shape[0] == 4 and not c.fs and round(fs) in (48000, 16000):
            print("      ※ capture.py 로 받은 림 어레이 녹음이면 파일 머리의 샘플레이트는 공칭값이다. "
                  "실측값을 --rate 로 주어야 한다 (52082, 펌웨어 RAW_DECIMATION=3 이면 17360.667).")
        print(f"      켜짐 {len(runs)}회, 켜진 시간 {on.mean() * 100:.1f}% ({on_s:.1f}초)")
        parts = []
        for n in names:
            zz = [d.logits[n] for d in ds if d.logits is not None]
            hits = sum(d.hits[n] for d in ds)
            parts.append(f"{DET_LABEL.get(n, n)} {hits}/{len(ds)}창"
                         + (f" (최대 로짓 {max(zz):+.2f}, 임계 {thr[n]:+.2f})" if zz else ""))
        print("      검출 창: " + ", ".join(parts))
        if sig.shape[0] > 1:
            ch = collections.Counter(d.channel for d in ds)
            print("      고른 채널: " + ", ".join(
                f"{'ch' + str(k) if k is not None and k >= 0 else mode} {v / len(ds) * 100:.0f}%"
                for k, v in sorted(ch.items(), key=lambda kv: -kv[1])))
        for i, r in enumerate(runs):
            by = ", ".join(f"{DET_LABEL.get(b, b)} {t:.1f}s" for t, b in r["by"])
            if r["open_end"]:
                end = f"녹음 끝 (그 뒤로도 {r['rem']:.1f}초 더 유지)"
            else:
                end = f"{r['t1'] + cfg.hop_s:.1f}s"          # 꺼졌다는 판정이 나오는 hop (live_demo / replay_array 와 같은 표기)
            print(f"      세션 {i + 1}: {r['t0']:.1f}s ~ {end}, 연 검출기: {by}")
    if tot_s > 0:
        print(f"\n  합계: 녹음 {len(paths_)}개 {tot_s:.0f}초, 켜짐 {tot_act:.0f}회 "
              f"(시간당 {tot_act / (tot_s / 3600):.1f}회), 켜진 시간 {tot_on / tot_s * 100:.1f}%")


# ---------------------------------------------------------------- 실행
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS), default="steady")
    ap.add_argument("--op", default="recall_80", help="[1][2] 의 운용점: recall_80 / recall_85 / recall_90")
    ap.add_argument("--dense-cat", nargs="+", default=None,
                    help="train_urine.py --dense-cat 과 같은 설정으로 fold 모델을 만든다")
    ap.add_argument("--model", default=None, help="[2]에 쓸 최종 모델 파일 (기본: models/ 의 저장본)")
    ap.add_argument("--gate", default=None, help="게이트 설정 파일 (기본: product_gate.json)")
    ap.add_argument("--tune-fart", action="store_true",
                    help="방귀 임계값을 dataset_v4 VAL 스트림에서 골라 게이트 설정 파일에 적는다")
    ap.add_argument("--fart-budget", type=float, default=FART_BUDGET,
                    help=f"--tune-fart: 방귀가 아닌 카테고리의 오작동(회/시간) 평균 상한 (기본 {FART_BUDGET:g})")
    ap.add_argument("--fart-grid", nargs="+", type=float, default=None,
                    help="--tune-fart: 훑을 확률 임계값들 (기본 0.80~0.99 0.01 간격 + 0.995 + 번들 기본값)")
    ap.add_argument("--no-write", action="store_true", help="--tune-fart: 표만 찍고 설정 파일은 고치지 않는다")
    ap.add_argument("--wav-dir", default=None, metavar="DIR",
                    help="이 폴더(또는 파일)의 녹음을 제품 경로로 채점한다 (1채널/다채널, 샘플레이트 무관)")
    ap.add_argument("--channel", default=None,
                    help="--wav-dir: 분류기 입력을 설정과 다르게 (loudest / ch0.. / mean / beam)")
    ap.add_argument("--rate", "--fs", dest="fs", type=float, default=None,
                    help="--wav-dir: 파일 머리의 샘플레이트 대신 쓸 실제 값 "
                         "(capture.py 는 공칭값을 적는다. 림 어레이 실측은 52082). live_demo / replay_array 의 --rate 와 같다")
    ap.add_argument("--no-gain-cal", action="store_true",
                    help="--wav-dir: 4채널 녹음에 어레이 이득 보정을 걸지 않는다 (기본은 건다)")
    c = ap.parse_args()
    if c.wav_dir:
        return score_dir(c)
    if c.tune_fart:
        return tune_fart(c)

    cfg = CONFIGS[c.config]
    a = argparse.Namespace(pos=["real", "deusto"], with_steady=cfg["with_steady"], reverb=True,
                           cv=True, thr_on=None, train_devices=None, no_v4=False, real_frac=1.0,
                           seed=0, drop_cat=None, dense_cat=c.dense_cat, no_reverb_test=True,
                           model_out=None)
    print("=" * 84)
    print(f"[0] 준비 ({c.config} 모델, 운용점 {c.op})")
    print("=" * 84)
    D, excl = T.load_all(a)
    models = fold_models(c.config, a, D, excl)

    files = [f for f in read_labels() if f["reviewed"] and f["status"] == "use"]
    fold = assign_folds(read_labels())
    for f in files:
        f["fold"] = fold[f["user"]]
        for s in f["segs"]:                       # 야외 소변은 평가에서 뺀다 (양성도 음성도 아님)
            if s["status"] == "use" and is_outdoor(f, s):
                s["status"] = "ignore"
    real_feats = stream_features("real", {f["file"]: os.path.join(REAL_SRC, f["file"]) for f in files})

    v4_files, v4_cat, n_excl = v4_originals("test", excl)
    if n_excl:
        print(f"  제외 목록의 원본 {n_excl}개는 '소변 없는 녹음' 평가에서 뺀다 (소변 확인/의심 파일)")
    v4_feats = stream_features("v4test", v4_files)
    v4_short = short_fart_features("test", v4_files, v4_feats)

    b = joblib.load(c.model or paths.model(cfg["model"]))
    final = (b["model"], b["scaler"])
    thr_final = b["thresholds_logit"][c.op]

    print("\n" + "=" * 84)
    print("[1] 실제 소변 녹음 (업로더를 본 적 없는 fold 모델로 채점)")
    print("=" * 84)
    print(f"  {'게이트':10s}{'소변 구간 검출':>12s}{'켜지기까지(중앙)':>14s}{'(90%)':>8s}"
          f"{'소변 중 켜진 시간':>14s}{'물내림 등에서 켜짐':>16s}{'그 외 구간 켜짐':>14s}")
    for mode in ("raw", "hold", "vote+hold"):
        r = eval_real(models, real_feats, files, mode, c.op)
        print(f"  {mode:10s}{r['detected']:11.1f}%{r['latency_med']:13.1f}s{r['latency_p90']:7.1f}s"
              f"{r['coverage']:13.1f}%{r['flush_on']:15.1f}%{r['bg_on']:13.1f}%")
    print(f"  (소변 구간 {r['n_seg']}개, 시작 시각이 있는 구간 {r['n_lat']}개, 물내림 등 구간 {r['n_flush']}개. "
          f"'켜지기까지'에는 1초 창이 차는 시간이 포함된다)")

    print("\n" + "=" * 84)
    print("[2] 소변이 없는 녹음 (dataset_v4 test 의 원본 녹음, 저장된 최종 모델)")
    print("=" * 84)
    for mode in ("raw", "hold", "vote+hold"):
        res = eval_static(final, thr_final, v4_feats, v4_cat, mode)
        print(f"  [{mode}]")
        for cat in sorted(res):
            p, per_h, hours = res[cat]
            print(f"    {cat:12s} {hours:5.1f}시간  켜진 시간 {p:5.2f}%   오작동 {per_h:6.1f}회/시간")
    # 같은 설정으로 학습한 fold 모델 5개(각자 임계값)로도 재 본다: 재학습에 따른 흔들림의 크기
    per = collections.defaultdict(list)
    for m, thr in models:
        for cat, (p, per_h, _) in eval_static(m, thr[c.op], v4_feats, v4_cat, "vote+hold").items():
            per[cat].append(per_h)
    print("\n  [vote+hold, 같은 설정의 fold 모델 5개] 시간당 오작동: 평균 (최소~최대)")
    for cat in sorted(per):
        v = per[cat]
        print(f"    {cat:12s} {np.mean(v):6.1f}회/시간  ({min(v):.1f}~{max(v):.1f})")
    print("\n  ※ '화장실' 녹음은 21개를 들어 본 결과 대부분 양치질/세수/샤워였다 (소변 1개). 소변으로 확인된\n"
          "     파일과 의심 파일(data/urine_exclude.txt)은 뺐지만, 미확인 소변이 1~3% 섞여 있을 수 있다.")

    print("\n" + "=" * 84)
    print(f"[3] 제품 게이트 ({os.path.basename(c.gate or R.CONFIG_PATH)} 을 runtime.run_gate 로: 실시간과 같은 코드)")
    print("=" * 84)
    try:
        gcfg = R.load_config(c.gate)
        product_model = gcfg.detector("urine").model if "urine" in gcfg.names else None
        if c.dense_cat or product_model != cfg["model"]:
            print(f"  건너뜀: 제품 설정의 소변 모델({product_model})과 같은 설정의 fold 모델일 때만 낸다 "
                  f"(지금: --config {c.config}{', --dense-cat' if c.dense_cat else ''}).")
        else:
            if c.model or c.op != (gcfg.detector("urine").op or c.op):
                print("  (--model / --op 는 [1][2] 에만 적용된다. [3] 은 게이트 설정에 적힌 모델과 운용점을 쓴다.)")
            product_section(gcfg, models, files, real_feats, v4_feats, v4_cat, v4_short)
    except R.ConfigError as e:               # 게이트 설정이 깨졌으면 제품 수치를 낼 수 없다: 실패로 끝낸다
        print(f"  [3] 을 낼 수 없습니다: {e}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
