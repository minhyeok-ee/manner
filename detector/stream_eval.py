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
     저장된 최종 모델로 채점한다.

[게이트] 창마다 나오는 판정을 그대로 쓰면 깜빡거린다. 세 가지를 비교한다.
     raw      : 창 판정 그대로
     hold     : 한 번 켜지면 마지막 검출 뒤 HOLD_S 초 유지 (live_demo 의 1.5초 유지와 같은 방식)
     vote+hold: 최근 3개 창 중 2개 이상 검출되면 켜고, 마지막 검출 뒤 HOLD_S 초 유지

사용법:
    python stream_eval.py                 # 정상상태 포함 모델(제품용) 평가
    python stream_eval.py --config onset  # 시작음 전용 모델
"""

import os
import csv
import argparse
import collections

from robustness import MAX_WORKERS, category      # 스레드 수 고정 부작용 포함

import numpy as np
import librosa
import joblib
from concurrent.futures import ProcessPoolExecutor

import paths
import train_urine as T
from build_dataset import SR, WIN, SILENCE_RMS, peak_normalize
from finalize_model import featurize
from label_urine import load_audio, SRC as REAL_SRC
from build_urine_real import read_labels, assign_folds, is_outdoor

HOP_S = 0.5
WIN_S = WIN / SR
HOLD_S = 3.0
UDS = paths.URINE_DS
CONFIGS = {"steady": dict(with_steady=True, model="urine_detector_v1_steady.joblib"),
           "onset": dict(with_steady=False, model="urine_detector_v1.joblib")}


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
def eval_real(models, feats, files, mode, op):
    """실제 소변 녹음. 반환 dict."""
    lat, cov, det, false_on, bg_on = [], [], [], [], []
    for f in files:
        if f["file"] not in feats:
            continue
        X, ok = feats[f["file"]]
        m, thr = models[f["fold"]]
        on = gate(logits(m, X, ok) >= thr[op], mode)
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
            elif s["status"] == "exclude":
                core = (tt > s["s"] + 1.0) & (tt <= s["e"])
                if core.any():
                    false_on.append((float(on[core].mean()), int(core.sum()), s["note"]))
        rest = ~occupied
        if rest.any():
            bg_on.append((float(on[rest].mean()), int(rest.sum())))
    w = lambda v: float(np.average([x[0] for x in v], weights=[x[1] for x in v])) * 100 if v else float("nan")
    return {"n_seg": len(det), "detected": float(np.mean(det)) * 100,
            "latency_med": float(np.median(lat)), "latency_p90": float(np.percentile(lat, 90)),
            "n_lat": len(lat), "coverage": w(cov),
            "flush_on": w(false_on), "n_flush": len(false_on), "bg_on": w(bg_on)}


def eval_static(model, thr, feats, cats, mode):
    """소변이 없는 녹음(dataset_v4 test 원본). 카테고리별 (켜진 시간 %, 시간당 오작동 횟수, 시간)."""
    acc = collections.defaultdict(lambda: [0, 0, 0])       # on 프레임, 전체 프레임, 켜짐 횟수
    for k, (X, ok) in feats.items():
        on = gate(logits(model, X, ok) >= thr, mode)
        a = acc[cats[k]]
        a[0] += int(on.sum())
        a[1] += len(on)
        a[2] += int((on[1:] & ~on[:-1]).sum() + on[0])
    out = {}
    for c, (o, n, r) in acc.items():
        hours = n * HOP_S / 3600
        out[c] = (o / n * 100, r / hours, hours)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS), default="steady")
    ap.add_argument("--op", default="recall_80", help="운용점: recall_80 / recall_85 / recall_90")
    ap.add_argument("--dense-cat", nargs="+", default=None,
                    help="train_urine.py --dense-cat 과 같은 설정으로 fold 모델을 만든다")
    ap.add_argument("--model", default=None, help="[2]에 쓸 최종 모델 파일 (기본: models/ 의 저장본)")
    c = ap.parse_args()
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

    with open(T.V4_MAN, encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == "test"]
    v4_files, v4_cat = {}, {}
    n_excl = len({r["source_file"] for r in rows if r["source_file"] in excl})
    if n_excl:
        print(f"  제외 목록의 원본 {n_excl}개는 '소변 없는 녹음' 평가에서 뺀다 (소변 확인/의심 파일)")
    for r in rows:
        if r["source_file"] in excl:
            continue
        sub = "fart" if r["label"] == "1" else "not_fart"
        key = f"{sub}/{r['source_file']}"
        v4_files[key] = os.path.join(paths.RAW, sub, r["source_file"])
        v4_cat[key] = "방귀" if r["label"] == "1" else category(r["source_file"])
    v4_feats = stream_features("v4test", v4_files)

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


if __name__ == "__main__":
    main()
