"""
실제 소변 녹음(Freesound)에서 학습/평가용 1초 창 만들기  ->  urine_v1/real/
==========================================================================
[원천] data/raw/urine_real      : Freesound 원본 (download_freesound.py)
       data/urine_sources/urine_labels.csv : 사람이 확인한 구간/시작음 라벨 (label_urine.py)

[Deusto 합성 시작음과 다른 점] 여기에는 '진짜' 시작 순간이 있다. 그래서 합성하지
       않고 원본을 그대로 자른다. 시작 전 구간도 그 녹음의 실제 소리다.
       dataset_v4 배경을 섞지 않으므로 dataset_v4 없이도 만들 수 있고,
       업로더 단위 교차검증(fold)을 자유롭게 돌릴 수 있다.

[시작 시각 보정] 라벨된 시작 시각을 그대로 믿지 않는다. 107개 중 64개가 자동 표시
       경계 그대로였고, 실제 소리가 커지는 순간과 0.2초 넘게 어긋난 사건이 18개,
       뚜렷한 상승이 없는 사건이 13개였다 (정확한 사건의 재현율 92.6% vs 어긋난 34~63%).
       그래서 1.5kHz 이상 대역의 20ms 포락선에서 '시작 전 레벨과 물줄기 레벨의 중간'을
       처음 60ms 이상 넘는 지점으로 시작 시각을 맞춘다 (라벨 앞 1.0초 ~ 뒤 0.5초 탐색).
       상승이 6dB 미만이거나 탐색 범위 안에서 시작을 못 찾으면 시작음으로 쓰지 않고
       data/urine_sources/onset_recheck.csv 에 적어 사람이 다시 보게 한다.

[창 종류]
  real_onset     (양성) 보정된 시작 순간이 창의 U(0.05,0.65)s 지점에 오도록 자름.
                 시작 전 구간에 다른 소변 구간이 끼면 진짜 '시작'이 아니므로
                 그만큼 앞 여유를 줄이고, 여유가 0.05s 미만이면 만들지 않는다.
                 직전 소변 구간과 1초 미만으로 붙은 재개는 시작음이 아니다 (라벨 규칙 5).
                 시작음 하나당 위치만 바꿔 N_JITTER개 (서로 강하게 상관 -> 같은 그룹).
  real_steady    (양성) 소변 구간 한가운데 1초. 학습 기본 미사용, 진단용.
  real_neg_onset (음성) '제외'로 표시된 구간(물내림/손씻기/지퍼 등)의 시작 순간을
                 양성과 '같은 방식'(같은 보정, 같은 위치 분포)으로 자름.
                 시작음 모양을 가진 유일한 실제 음성이라 가장 중요한 통제군이다.
  real_neg       (음성) 제외 구간 한가운데 1초.
  real_bg        (음성) 라벨 안 된 나머지. 소변 구간 앞뒤 0.5초는 띄운다 (경계 오차 때문에
                 소변 시작/끝물이 음성으로 들어가는 것을 막음). 소변 사이의 3초 미만
                 틈과, 쓸 수 있는 소변 구간이 하나도 없는 파일에서는 만들지 않는다.

[쓰지 않는 것] 미검토 파일, 파일 판정이 제외인 파일, '확인' 구간, 야외 소변.
       야외는 구간의 표면 라벨이 outdoor 이거나, 다운로드 때 후보 목록에서 야외로
       분류된 파일(표면을 '모름'으로 둔 경우가 많다)이면 해당한다.
       '소변 아님'으로 제외된 파일을 음성으로 쓰지 않는 이유: 그중에 물 붓는 모의음이
       섞여 있을 수 있는데, 모의음(Deusto)은 양성으로 쓰고 있어 서로 모순된다.

[그룹/분할] 그룹 = 업로더. 같은 사람은 같은 변기/마이크로 여러 번 올리므로 파일 단위로
       나누면 누수다. 업로더를 시작음 수가 고르게 되도록 N_FOLDS 묶음으로 나눈다.

사용법:
    python build_urine_real.py --build      # 창 생성 + 검증
    python build_urine_real.py --verify     # 검증만
    python build_urine_real.py --build --include-outdoor
"""

import os
import csv
import json
import random
import shutil
import argparse
import collections

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

import paths
from build_dataset import SR, WIN, SILENCE_RMS, peak_normalize
from build_urine import PRE_RANGE, rms, zero_run_frac, band_edge_db, md5
from label_urine import load_audio, LABELS, SRC, AUTO_JSON

OUT = os.path.join(paths.URINE_DS, "real")
MANIFEST = os.path.join(paths.URINE_DS, "manifest_real.csv")
CANDIDATES = os.path.join(paths.DATA, "urine_sources", "freesound_candidates.csv")
RECHECK = os.path.join(paths.URINE_DS, "onset_recheck.csv")   # manifest 옆: URINE_DS 를 바꾼 시험 빌드가
                                                               # 프로젝트의 목록을 덮어쓰지 않게

N_FOLDS = 5
N_JITTER = 5                 # 시작음 하나당 창 수 (시작 위치만 다름)
N_JITTER_NEG = 3             # 제외 구간 시작 하나당 창 수
MIN_ONSET_SEG_S = 0.3        # 이보다 짧은 구간은 시작음으로 쓰지 않음
MIN_RESTART_GAP_S = 1.0      # 직전 소변 구간과 이보다 가까우면 '재개'로 보지 않음 (라벨 규칙 5)
MIN_RISE_DB = 6.0            # 시작 전후 고역 레벨 차가 이보다 작으면 시작음으로 인정 안 함
SNAP_BACK_S, SNAP_FWD_S = 1.0, 0.5   # 라벨 기준 시작 시각 탐색 범위
STEADY_SKIP_S = 0.6          # 시작음 창과 겹치지 않게 구간 앞부분은 건너뜀
MAX_STEADY_PER_FILE = 12     # 긴 녹음 하나가 지배하지 않도록 (build_dataset의 상한과 같은 취지)
MAX_NEG_PER_SEG = 6
MAX_BG_PER_FILE = 4
BG_MARGIN_S = 0.5            # 소변 구간과 배경 창 사이 최소 간격
BG_MIN_PAUSE_S = 3.0         # 소변 구간 사이 틈이 이보다 짧으면 배경으로 쓰지 않음
ENV_HOP_S = 0.02
LOSSY = ("mp3", "m4a")
SEED = 42
HEADER = ["clip", "folder", "label", "kind", "source_file", "freesound_id", "group", "fold",
          "start_sec", "onset_sec", "seg", "surface", "lossy", "license", "note",
          "raw_peak_db", "snap_ms", "rise_db", "auto_overlap"]
_HP = butter(4, 1500.0 / (SR / 2), btype="high", output="sos")


# ---------------------------------------------------------------- 라벨 읽기
def read_labels():
    if not os.path.exists(LABELS):
        raise SystemExit(f"{LABELS} 가 없습니다. label_urine.py --merge 를 먼저 실행하세요.")
    with open(LABELS, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    with open(os.path.join(SRC, "sources.csv"), encoding="utf-8-sig") as fh:
        src = {r["freesound_id"]: r for r in csv.DictReader(fh)}
    setting = {}
    if os.path.exists(CANDIDATES):
        with open(CANDIDATES, encoding="utf-8-sig") as fh:
            setting = {r["freesound_id"]: r["setting"] for r in csv.DictReader(fh)}
    files = collections.OrderedDict()
    for r in rows:
        fid = r["freesound_id"]
        f = files.setdefault(fid, {
            "id": fid, "file": r["file"], "status": r["file_status"],
            "reviewed": r["reviewed"] == "1", "segs": [],
            "user": src[fid]["username"], "type": src[fid]["type"],
            "license": src[fid]["license"],
            "outdoor_file": setting.get(fid, "").startswith("outdoor")})
        if r["seg"] != "-1":
            f["segs"].append({"i": int(r["seg"]), "s": float(r["start_s"]), "e": float(r["end_s"]),
                              "onset": r["onset_real"] == "1", "status": r["seg_status"],
                              "surface": r["surface"] or "unknown", "note": r["note"]})
    for f in files.values():
        f["segs"].sort(key=lambda x: x["s"])
    return list(files.values())


def is_outdoor(f, s):
    return s["surface"] == "outdoor" or f["outdoor_file"]


def assign_folds(files, include_outdoor=False):
    """업로더 -> fold. 시작음이 많은 업로더부터 지그재그로 배정해 fold별 시작음 수를 맞춘다.
    '실제로 쓰일 수 있는' 시작음만 센다 (제외 파일/야외를 세면 fold가 한쪽으로 기운다)."""
    n_on = collections.Counter()
    for f in files:
        ok = f["reviewed"] and f["status"] == "use"
        n_on[f["user"]] += sum(ok and s["onset"] and s["status"] == "use" and s["s"] > 0
                               and (include_outdoor or not is_outdoor(f, s))
                               for s in f["segs"])
    users = sorted(n_on)
    random.Random(SEED).shuffle(users)
    users.sort(key=lambda u: -n_on[u])            # 안정 정렬: 같은 수끼리는 섞인 순서 유지
    fold = {}
    for i, u in enumerate(users):
        r, k = divmod(i, N_FOLDS)
        fold[u] = k if r % 2 == 0 else N_FOLDS - 1 - k
    return fold


# ---------------------------------------------------------------- 시작 시각 보정
def hf_env_db(y):
    """1.5kHz 이상 대역의 20ms 프레임 레벨(dB). 물줄기는 고역이 강해 저역 잡음에 덜 흔들린다."""
    x = sosfilt(_HP, y)
    hop = int(ENV_HOP_S * SR)
    n = len(x) // hop
    return 10 * np.log10(np.mean(x[:n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)


def _longest_false(mask):
    best = cur = 0
    for v in mask:
        cur = 0 if v else cur + 1
        best = max(best, cur)
    return best


def snap_onset(env, label_s, lo_s, hi_s):
    """라벨 시각 근처에서 실제로 소리가 커져서 '계속 이어지는' 순간을 찾는다.
    lo_s: 이 시각 이전은 보지 않음(직전 구간 끝), hi_s: 구간 끝.
    반환 (시작 시각 또는 None, 상승 dB, 사유, 후보 개수)

    처음에는 임계를 60ms 넘는 '첫' 지점을 그대로 썼는데, 소변 직전의 짧은 소리(지퍼, 뚜껑,
    손 잡음)에 걸려 시작이 최대 0.9초 앞으로 끌려갔다 (3사건에서 양성 창에 물줄기가 없었다).
    그래서 그 지점부터 물줄기 구간(라벨+0.3초)까지 100ms 이상 다시 조용해지지 않는
    첫 후보만 시작으로 인정한다."""
    ix = lambda t: int(round(t / ENV_HOP_S))
    a, b = ix(max(lo_s, label_s - SNAP_BACK_S)), ix(max(lo_s, label_s - 0.1))
    c, d = ix(label_s + 0.3), ix(min(hi_s, label_s + 1.0))
    if b - a < 2 or d - c < 2 or d > len(env):
        return None, float("nan"), "앞뒤 여유 부족", 0
    pre = float(np.percentile(env[a:b], 20))      # 시작이 라벨보다 앞이어도 조용한 쪽을 잡도록
    post = float(np.median(env[c:d]))
    rise = post - pre
    if rise < MIN_RISE_DB:
        return None, rise, "뚜렷한 상승 없음", 0
    thr = pre + rise / 2
    j0, j1 = a, min(ix(min(label_s + SNAP_FWD_S, hi_s)), len(env) - 3)
    above = env >= thr
    if above[j0:j0 + 3].all():
        return None, rise, "탐색 범위 시작부터 이미 큼(시작이 더 앞)", 0
    cands = [j for j in range(j0 + 1, j1 + 1) if above[j:j + 3].all() and not above[j - 1]]
    gap = int(round(0.1 / ENV_HOP_S))
    for j in cands:
        if _longest_false(above[j:max(c, j + 3)]) < gap:
            return j * ENV_HOP_S, rise, "", len(cands)
    return None, rise, ("짧은 소리만 있고 이어지는 시작을 못 찾음" if cands
                        else "탐색 범위 안에서 시작을 못 찾음"), len(cands)


# ---------------------------------------------------------------- 창 자르기
def overlaps(a, b, segs, statuses):
    return any(s["s"] < b and s["e"] > a for s in segs if s["status"] in statuses)


def onset_windows(t_on, prev_end, dur, rng, n):
    """시작 시각 t_on 이 창의 pre 지점에 오게 하는 (창 시작 시각, pre) 목록."""
    lo, hi = PRE_RANGE[0], min(PRE_RANGE[1], t_on - prev_end)
    if hi < lo:
        return []
    k = n if hi - lo >= 0.1 else min(n, 2)        # 여유가 좁으면 거의 같은 창만 나온다
    out = []
    for _ in range(k):
        pre = rng.uniform(lo, hi)
        st = t_on - pre
        if st + WIN / SR <= dur + 1e-6:
            out.append((st, pre))
    return out


def free_gaps(segs, dur, urine_status):
    """배경 창을 뽑아도 되는 구간 = 전체에서 '금지 영역'을 뺀 나머지.
    금지 영역: 소변(일 수 있는) 구간은 앞뒤 BG_MARGIN_S 를 더해서, 그 밖의 라벨 구간은 그대로,
    그리고 소변 구간 사이의 BG_MIN_PAUSE_S 미만 틈. 소변 구간의 시작은 라벨과 보정된 시작 중
    더 앞선 쪽을 쓴다. (직전 구간 하나만 기억하던 방식은 짧은 비소변 구간이 끼면 여유가 사라졌다.)"""
    ban = []
    ur = []
    for s in segs:
        if s["status"] in urine_status:
            a = min(s["s"], s.get("t_on", s["s"]))
            ur.append((a, s["e"]))
            ban.append((a - BG_MARGIN_S, s["e"] + BG_MARGIN_S))
        else:
            ban.append((s["s"], s["e"]))
    ur.sort()
    for (a0, e0), (a1, _) in zip(ur, ur[1:]):
        if a1 - e0 < BG_MIN_PAUSE_S:
            ban.append((e0, a1))
    gaps, cur = [], 0.0
    for a, b in sorted(ban):
        if a - cur >= WIN / SR:
            gaps.append((cur, a))
        cur = max(cur, b)
    if dur - cur >= WIN / SR:
        gaps.append((cur, dur))
    return gaps


def grid(a, b, rng, cap):
    """[a,b] 안의 겹치지 않는 1초 창 시작 시각 (무작위 위상, 상한 cap)."""
    if b - a < WIN / SR:
        return []
    n = int((b - a) // (WIN / SR))
    off = rng.uniform(0, (b - a) - n * WIN / SR)
    starts = [a + off + i * WIN / SR for i in range(n)]
    rng.shuffle(starts)
    return sorted(starts[:cap])


def build(include_outdoor=False):
    files = read_labels()
    fold = assign_folds(files, include_outdoor)
    auto = {}
    if os.path.exists(AUTO_JSON):
        with open(AUTO_JSON, encoding="utf-8") as fh:
            auto = {x["id"]: [(s["s"], s["e"]) for s in x["segs"]] for x in json.load(fh)}
    shutil.rmtree(OUT, ignore_errors=True)
    for f in (MANIFEST, os.path.join(paths.URINE_DS, "features_real.npz"),
              os.path.join(paths.URINE_DS, "features_real_reverb.npz")):
        if os.path.exists(f):
            os.remove(f)
    for sub in ("pos", "neg"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)

    rng = random.Random(SEED)
    manifest, skip, recheck, outdoor_files = [], collections.Counter(), [], []
    URINE = ("use", "check", "ignore")       # 소변이거나 소변일 수 있는 구간
    for f in files:
        if not f["reviewed"]:
            skip["미검토 파일"] += 1
            continue
        if f["status"] != "use":
            skip[f"파일 제외({f['status']})"] += 1
            continue
        segs = f["segs"]
        for s in segs:                       # 야외 소변은 양성도 음성도 아닌 '무시' 구간으로
            if s["status"] == "use" and is_outdoor(f, s) and not include_outdoor:
                s["status"] = "ignore"
                skip["야외 소변 구간(무시)"] += 1
                if s["surface"] != "outdoor" and f["file"] not in outdoor_files:
                    outdoor_files.append(f["file"])
        y, _ = load_audio(os.path.join(SRC, f["file"]))
        dur = len(y) / SR
        env = hf_env_db(y)
        base = {"source_file": f["file"], "freesound_id": f["id"], "group": f["user"],
                "fold": fold[f["user"]], "lossy": int(f["type"].lower() in LOSSY),
                "license": f["license"]}
        n_file = collections.Counter()

        def put(kind, label, st, extra):
            a = int(round(st * SR))
            w = y[a:a + WIN]
            if len(w) < WIN or rms(w) < SILENCE_RMS:
                skip["짧음/무음 창"] += 1
                return
            folder = "pos" if label else "neg"
            name = f"{kind}__fs{f['id']}__{n_file[kind]:03d}.wav"
            n_file[kind] += 1
            sf.write(os.path.join(OUT, folder, name), peak_normalize(w), SR, subtype="PCM_16")
            row = {**base, "clip": name, "folder": folder, "label": label, "kind": kind,
                   "start_sec": round(st, 3),
                   "raw_peak_db": round(20 * np.log10(np.max(np.abs(w)) + 1e-10), 1), **extra}
            manifest.append([row.get(h, "") for h in HEADER])

        def snapped(s, kind):
            """구간 시작을 보정해 (시작 시각, 직전 소변 끝, 추가 열) 을 주거나 None."""
            prev = max([x["e"] for x in segs if x is not s and x["status"] in URINE
                        and x["e"] <= s["s"] + 1e-6] + [0.0])
            if kind == "real_onset" and prev > 0 and s["s"] - prev < MIN_RESTART_GAP_S:
                skip["시작음: 직전 소변과 1초 미만(재개 아님)"] += 1
                return None
            lo = max([x["e"] for x in segs if x is not s and x["e"] <= s["s"] + 1e-6] + [0.0])
            t_on, rise, why, n_cand = snap_onset(env, s["s"], lo, s["e"])
            if t_on is None:
                skip[f"{'시작음' if kind == 'real_onset' else '음성 시작'}: {why}"] += 1
                if kind == "real_onset":
                    recheck.append([f["file"], f["id"], s["i"], s["s"], s["e"],
                                    "" if np.isnan(rise) else round(rise, 1), why, ""])
                return None
            s["t_on"] = t_on                      # 배경 창이 '보정된' 시작을 침범하지 않게 기억
            if kind == "real_onset" and (n_cand > 1 or abs(t_on - s["s"]) > 0.3):
                recheck.append([f["file"], f["id"], s["i"], s["s"], s["e"], round(rise, 1),
                                f"자동 보정을 썼지만 확인 권장 (후보 {n_cand}개, 보정 "
                                f"{(t_on - s['s']) * 1000:+.0f}ms)", round(t_on, 2)])
            return t_on, prev, {"snap_ms": int(round((t_on - s["s"]) * 1000)),
                                "rise_db": round(rise, 1)}

        # ---- 양성
        steady, n_pos_seg = [], 0
        for s in segs:
            if s["status"] != "use":
                continue
            n_pos_seg += 1
            ex = {"seg": s["i"], "surface": s["surface"], "note": s["note"]}
            if s["onset"]:
                if s["e"] - s["s"] < MIN_ONSET_SEG_S:
                    skip["시작음: 구간이 너무 짧음"] += 1
                else:
                    r = snapped(s, "real_onset")
                    if r:
                        t_on, prev, ex2 = r
                        # 시작 뒤쪽에 물내림 등이 끼어들면 '소변 시작' 창이 아니게 된다
                        ws = [(st, pre) for st, pre in onset_windows(t_on, prev, dur, rng, N_JITTER)
                              if not overlaps(t_on, st + WIN / SR, segs, ("exclude", "check", "ignore"))]
                        if not ws:
                            skip["시작음: 앞 여유 없음/뒤에 다른 소리"] += 1
                        for st, pre in ws:
                            put("real_onset", 1, st, {**ex, **ex2, "onset_sec": round(pre, 3)})
            a = s["s"] + (STEADY_SKIP_S if s["onset"] else 0.0)
            steady += [(st, ex) for st in grid(a, s["e"], rng, 10 ** 6)
                       if not overlaps(st, st + WIN / SR, segs, ("exclude", "check", "ignore"))]
        rng.shuffle(steady)
        for st, ex in sorted(steady[:MAX_STEADY_PER_FILE], key=lambda t: t[0]):
            put("real_steady", 1, st, ex)

        # ---- 음성: 같은 녹음 안의 '제외' 구간 (물내림/손씻기/지퍼 ...)
        for s in segs:
            if s["status"] != "exclude":
                continue
            ex = {"seg": s["i"], "surface": "", "note": s["note"]}
            r = snapped(s, "real_neg_onset")
            if r:
                t_on, prev, ex2 = r
                for st, pre in onset_windows(t_on, prev, dur, rng, N_JITTER_NEG):
                    if not overlaps(st, st + WIN / SR, segs, URINE):
                        put("real_neg_onset", 0, st, {**ex, **ex2, "onset_sec": round(pre, 3)})
            for st in grid(s["s"], s["e"], rng, MAX_NEG_PER_SEG):
                if not overlaps(st, st + WIN / SR, segs, URINE):
                    put("real_neg", 0, st, ex)

        # ---- 음성: 라벨 안 된 나머지 (소변 구간과는 BG_MARGIN_S 이상 띄움)
        if n_pos_seg == 0:
            skip["배경: 쓸 수 있는 소변 구간이 없는 파일"] += 1
            continue
        gaps = free_gaps(segs, dur, URINE)
        bg = [st for a, b in gaps for st in grid(a, b, rng, 10 ** 6)]
        rng.shuffle(bg)
        for st in sorted(bg[:MAX_BG_PER_FILE]):
            ov = sum(max(0.0, min(e, st + WIN / SR) - max(s_, st)) for s_, e in auto.get(f["id"], []))
            put("real_bg", 0, st, {"seg": "", "surface": "", "note": "",
                                   "auto_overlap": int(ov >= 0.5)})

    with open(MANIFEST, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        w.writerows(manifest)
    with open(RECHECK, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "freesound_id", "seg", "label_start_s", "label_end_s", "rise_db",
                    "reason", "auto_start_s"])
        w.writerows(recheck)
    print(f"창 {len(manifest)}개 -> {OUT}")
    print("건너뜀:")
    for k, v in sorted(skip.items()):
        print(f"  {v:4d}  {k}")
    if outdoor_files:
        print(f"후보 목록에서 야외로 분류돼 무시한 파일 {len(outdoor_files)}개 "
              "(표면이 실내면 라벨에서 표면을 고치고 후보 목록의 setting 을 바꾸세요):")
        for x in outdoor_files:
            print("   ", x)
    n_drop = sum(1 for r in recheck if r[7] == "")
    print(f"사람이 다시 볼 시작음 {len(recheck)}개 -> {RECHECK}\n"
          f"  (시작음으로 못 쓴 것 {n_drop}개: 시작 시각을 고치면 살릴 수 있음 / "
          f"자동 보정을 썼지만 확인이 필요한 것 {len(recheck) - n_drop}개)")
    verify()


# ---------------------------------------------------------------- 검증
def verify():
    from sklearn.metrics import roc_auc_score
    with open(MANIFEST, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    kinds = ("real_onset", "real_steady", "real_neg_onset", "real_neg", "real_bg")

    print("\n" + "=" * 78)
    print("[1] fold별 구성 (업로더 단위)")
    print("=" * 78)
    print(f"  {'fold':>4s}{'업로더':>7s}{'파일':>6s}{'시작음(사건)':>13s}" + "".join(f"{k:>16s}" for k in kinds))
    for k in list(range(N_FOLDS)) + [None]:
        rs = [r for r in rows if k is None or int(r["fold"]) == k]
        ev = {(r["freesound_id"], r["seg"]) for r in rs if r["kind"] == "real_onset"}
        c = collections.Counter(r["kind"] for r in rs)
        print(f"  {'합' if k is None else k:>4}{len({r['group'] for r in rs}):7d}"
              f"{len({r['freesound_id'] for r in rs}):6d}{len(ev):13d}"
              + "".join(f"{c[x]:16d}" for x in kinds))
    ne = {(r["freesound_id"], r["seg"]) for r in rows if r["kind"] == "real_neg_onset"}
    print(f"  음성 시작음: 사건 {len(ne)}개 / 업로더 "
          f"{len({r['group'] for r in rows if r['kind'] == 'real_neg_onset'})}명  "
          "<- 시작음 모양의 실제 음성은 이것뿐이다 (표본이 작다)")

    print("\n" + "=" * 78)
    print("[2] 누수/경계   기대: 모두 0")
    print("=" * 78)
    g = collections.defaultdict(set)
    for r in rows:
        g[r["group"]].add(r["fold"])
    bad = [u for u, f in g.items() if len(f) > 1]
    print(f"  여러 fold에 걸친 업로더 {len(bad)}명   {'통과' if not bad else '!! 누수: ' + str(bad[:5])}")
    lab = {f["id"]: f for f in read_labels()}
    snapped = {}                       # (파일, 구간) -> 보정된 시작 시각
    for r in rows:
        if r["kind"] == "real_onset":
            snapped[(r["freesound_id"], r["seg"])] = float(r["start_sec"]) + float(r["onset_sec"])
    near = 0
    for r in rows:
        if r["kind"] != "real_bg":
            continue
        st = float(r["start_sec"])
        for s in lab[r["freesound_id"]]["segs"]:
            a = min(s["s"], snapped.get((r["freesound_id"], str(s["i"])), s["s"]))
            if s["status"] in ("use", "check") and a < st + WIN / SR + BG_MARGIN_S - 1e-3 \
                    and s["e"] > st - BG_MARGIN_S + 1e-3:
                near += 1
                break
    print(f"  소변 구간(보정된 시작 포함) {BG_MARGIN_S}초 이내의 배경 창 {near}개   "
          f"{'통과' if near == 0 else '!! 경계 침범'}")

    print("\n" + "=" * 78)
    print("[3] 시작 시각 보정")
    print("=" * 78)
    for kind in ("real_onset", "real_neg_onset"):
        ev = {}
        for r in rows:
            if r["kind"] == kind:
                ev[(r["freesound_id"], r["seg"])] = (float(r["snap_ms"]), float(r["rise_db"]))
        if not ev:
            continue
        sn = np.array([v[0] for v in ev.values()])
        ri = np.array([v[1] for v in ev.values()])
        print(f"  {kind:15s} 사건 {len(ev):3d}  보정량(ms) 5/50/95% = "
              f"{np.percentile(sn, [5, 50, 95]).round(0)}  |보정|>200ms {int((np.abs(sn) > 200).sum())}개"
              f"  상승(dB) 5/50/95% = {np.percentile(ri, [5, 50, 95]).round(1)}")

    print("\n" + "=" * 78)
    print("[4] 양성 시작음 vs 음성 시작음 (같은 방식으로 잘랐는가)  기대: 위치 AUC 0.5 근처")
    print("=" * 78)

    def meas(rs):
        out = collections.defaultdict(list)
        for r in rs:
            y, _ = sf.read(os.path.join(OUT, r["folder"], r["clip"]), dtype="float32")
            pre = int(float(r["onset_sec"]) * SR)
            out["onset"].append(pre / SR)
            out["pre"].append(20 * np.log10(rms(y[:pre]) / rms(y[pre:])))
            out["zero"].append(zero_run_frac(y))
        return {k: np.array(v) for k, v in out.items()}

    pos = [r for r in rows if r["kind"] == "real_onset"]
    neg = [r for r in rows if r["kind"] == "real_neg_onset"]
    if pos and neg:
        a, b = meas(pos), meas(neg)
        yy = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        for key, nm, expect in (("onset", "시작 위치(초)", True),
                                ("zero", "연속 무음 비율(>=1ms)", True),
                                ("pre", "시작 전/후 에너지비(dB)", False)):
            v = np.r_[a[key], b[key]]
            if np.ptp(v) == 0:
                print(f"  {nm:24s} 양쪽 동일  AUC 0.500  통과")
                continue
            auc = roc_auc_score(yy, v)
            flag = ("통과" if abs(auc - 0.5) < 0.15 else "주의") if expect else "참고 (실제 음향 차이)"
            print(f"  {nm:24s} 양성 중앙 {np.median(a[key]):8.3f}  음성 중앙 {np.median(b[key]):8.3f}"
                  f"  AUC {auc:.3f}  {flag}")
    else:
        print("  음성 시작음이 없어 비교 생략")

    print("\n" + "=" * 78)
    print("[5] 종류별 원본 레벨 / 압축 원본 비율 / 대역 끝 모양")
    print("    (배경은 피크정규화로 크게 증폭된 잡음바닥이 많다 -> 배경 오경보율은 낙관적)")
    print("=" * 78)
    for kind in kinds:
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        lossy = np.mean([r["lossy"] == "1" for r in rs]) * 100
        pk = np.array([float(r["raw_peak_db"]) for r in rs])
        rng = random.Random(0)
        e = []
        for r in rng.sample(rs, min(200, len(rs))):
            y, _ = sf.read(os.path.join(OUT, r["folder"], r["clip"]), dtype="float32")
            e.append(band_edge_db(y))
        print(f"  {kind:15s} n={len(rs):5d}  원본 피크 중앙 {np.median(pk):6.1f} dBFS "
              f"(-40 미만 {np.mean(pk < -40) * 100:4.1f}%)  압축 원본 {lossy:5.1f}%  "
              f"경계비 중앙 {np.median(e):6.1f} dB")
    print(f"\n  라벨 파일 md5 {md5(LABELS)[:12]}  (라벨을 고치면 --build 를 다시 실행)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--include-outdoor", action="store_true", help="야외 소변도 양성으로")
    a = ap.parse_args()
    if a.build:
        build(a.include_outdoor)
    elif a.verify:
        verify()
    else:
        print(__doc__)
