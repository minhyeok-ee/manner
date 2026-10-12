"""
시연 환경 보정용 재생 목록 만들기
==================================
[왜] 시연은 실제 용변이 아니라 휴대폰으로 녹음을 틀어서 한다 (가벽 1m x 1m 안, 변기 림 어레이).
     모델과 임계값은 '깨끗한 녹음 파일' 기준이라서, 휴대폰 스피커 -> 가벽 안 -> 림 마이크를 거친
     소리에서 어떻게 나오는지는 재 봐야 안다. 그래서 종류를 아는 소리 수십 개를 한 파일로 이어 붙여
     한 번 틀고, 보드로 녹음한 것(live_demo.py --record)을 시간표대로 잘라 채점한다.

[만드는 것] data/rim/playlist/ (git 에 올라가지 않는다. 시간표에 녹음 파일명이 들어간다)
     part1.wav ~ partN.wav   44.1kHz 모노. 각 파트는 '삑' 으로 시작해서 '삑삑' 으로 끝난다
                             (보드 녹음과 맞추고, 휴대폰과 보드의 시계 차이를 재는 데 쓴다)
     playlist.csv            파트, 시작/끝(초), 종류, 원본 파일, 원본에서의 위치, 분할(split / fold)

[담는 소리]
     소변     라벨된 실제 소변 구간 (업로더가 서로 다른 녹음, 시작 1초 전부터 10초). fold 를 적어 둔다
     방귀     dataset_v4 의 원본 녹음 (1~4초). train / val / test 를 적어 둔다
     소변아님 화장실(양치/수돗물/샤워) / 걷는 소리 / 웅성거리는 실내 원본에서 10초
     무음     바닥 잡음 재기
     분할을 적어 두는 이유: 이 녹음으로 임계값을 맞추거나 학습에 넣더라도, 검증은 학습에 쓰지 않은
     소리(다른 업로더 / test 원본)로 따로 할 수 있어야 한다.

실행 (detector 폴더에서):
    python make_playlist.py                 # 3파트, 파트당 약 6분
    python make_playlist.py --parts 2 --urine 24 --fart 40
틀 때:
    python live_demo.py --port COMx --no-mask --record booth_part1     # 그리고 part1.wav 를 처음부터 끝까지
"""

import os
import csv
import argparse

import numpy as np
import soundfile as sf
import librosa

import paths
from robustness import category
from build_urine import load_exclude
from build_urine_real import read_labels, assign_folds, is_outdoor
from label_urine import SRC as REAL_SRC

SR = 44100
OUT = os.path.join(paths.DATA, "rim", "playlist")
RMS_DB = -20.0            # 항목마다 같은 크기로 맞춘다 (휴대폰 음량은 한 번만 정하면 되게)
PEAK = 0.89
GAP_S = 1.5               # 항목 사이 무음
URINE_S, NEG_S = 10.0, 10.0


def level(y, rms_db=RMS_DB):
    y = y - np.mean(y)
    y = y * (10 ** (rms_db / 20) / (np.sqrt(np.mean(y ** 2)) + 1e-12))
    p = np.max(np.abs(y))
    return (y * (PEAK / p) if p > PEAK else y).astype(np.float32)


def fade(y, ms=20):
    n = min(int(SR * ms / 1000), len(y) // 2)
    w = np.ones(len(y), np.float32)
    w[:n], w[-n:] = np.linspace(0, 1, n), np.linspace(1, 0, n)
    return y * w


def beep(n=1):
    t = np.arange(int(SR * 0.3)) / SR
    one = (0.25 * np.sin(2 * np.pi * 1000 * t) * np.hanning(len(t))).astype(np.float32)
    out = [one]
    for _ in range(n - 1):
        out += [np.zeros(int(SR * 0.2), np.float32), one]
    return np.concatenate(out)


def load(path, offset, dur):
    y, _ = librosa.load(path, sr=SR, mono=True, offset=max(0.0, offset), duration=dur)
    return y


# ---------------------------------------------------------------- 고르기
def pick_urine(n, rng):
    labels = read_labels()
    fold = assign_folds(labels)
    cand = {}
    for f in labels:
        if not (f["reviewed"] and f["status"] == "use") or f["file"].lower().endswith(".m4a"):
            continue
        segs = [s for s in f["segs"] if s["status"] == "use" and not is_outdoor(f, s)
                and s["e"] - s["s"] >= URINE_S - 2.0]
        if segs:
            cand.setdefault(f["user"], []).append((f, max(segs, key=lambda s: s["e"] - s["s"])))
    users = sorted(cand)
    rng.shuffle(users)
    out = []
    for u in users[:n]:                                   # 업로더당 하나
        f, s = cand[u][int(rng.integers(len(cand[u])))]
        out.append({"kind": "소변", "path": os.path.join(REAL_SRC, f["file"]), "file": f["file"],
                    "offset": max(0.0, s["s"] - 1.0), "dur": URINE_S, "split": f"fold{fold[u]}",
                    "note": "시작 포함" if s.get("onset") else ""})
    return out


def v4_sources():
    rows = list(csv.DictReader(open(os.path.join(paths.DATASET, "manifest.csv"), encoding="utf-8")))
    src = {}
    for r in rows:
        src[(r["label"], r["source_file"])] = r["split"]
    return src


SPLITS = ("train", "val", "test")


def per_split(n):
    """n 개를 train/val/test 에 고르게 나눈다 (그대로 뽑으면 원본 비율대로 train 에 몰린다)."""
    return {s: n // 3 + (1 if i < n % 3 else 0) for i, s in enumerate(SPLITS)}


def pick_fart(n, rng, src):
    out = []
    for split, want in per_split(n).items():
        names = sorted(k[1] for k, v in src.items() if k[0] == "1" and v == split)
        rng.shuffle(names)
        got = 0
        for name in names:
            if got == want:
                break
            p = os.path.join(paths.RAW_POS, name)
            try:
                d = sf.info(p).duration
            except Exception:
                continue                                  # 확장자만 wav 인 파일 등
            if 1.0 <= d <= 4.0:
                out.append({"kind": "방귀", "path": p, "file": name, "offset": 0.0, "dur": d,
                            "split": split, "note": ""})
                got += 1
    return out


def pick_neg(n_by_cat, rng, src, excl):
    out = []
    for cat, n in n_by_cat.items():
        for split, want in per_split(n).items():
            names = sorted(k[1] for k, v in src.items()
                           if k[0] == "0" and v == split and k[1] not in excl and category(k[1]) == cat)
            rng.shuffle(names)
            got = 0
            for name in names:
                if got == want:
                    break
                p = os.path.join(paths.RAW_NEG, name)
                try:
                    d = sf.info(p).duration
                except Exception:
                    continue
                if d < NEG_S + 2:
                    continue
                out.append({"kind": cat, "path": p, "file": name,
                            "offset": float(rng.uniform(1.0, d - NEG_S - 0.5)),
                            "dur": NEG_S, "split": split, "note": ""})
                got += 1
    return out


# ---------------------------------------------------------------- 만들기
def main():
    ap = argparse.ArgumentParser(description="시연 환경 보정용 재생 목록 (data/rim/playlist)")
    ap.add_argument("--parts", type=int, default=3)
    ap.add_argument("--urine", type=int, default=36, help="소변 녹음 수 (업로더당 하나)")
    ap.add_argument("--fart", type=int, default=60)
    ap.add_argument("--toilet", type=int, default=12, help="화장실(양치/수돗물/샤워) 녹음 수")
    ap.add_argument("--walk", type=int, default=8)
    ap.add_argument("--talk", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261012)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    src = v4_sources()
    items = (pick_urine(a.urine, rng) + pick_fart(a.fart, rng, src)
             + pick_neg({"화장실": a.toilet, "걷는 소리": a.walk, "웅성거리는 실내": a.talk}, rng, src,
                        set(load_exclude())))
    order = rng.permutation(len(items))                   # 종류를 섞는다 (파트마다 고르게)
    items = [items[i] for i in order]

    os.makedirs(OUT, exist_ok=True)
    for old in os.listdir(OUT):
        if old.startswith("part") and old.endswith(".wav"):
            os.remove(os.path.join(OUT, old))
    rows, total = [], 0.0
    gap = np.zeros(int(SR * GAP_S), np.float32)
    for k in range(a.parts):
        part = items[k::a.parts]
        chunks, pos = [], 0.0

        def add(y, row=None):
            nonlocal pos
            if row is not None:
                rows.append([f"part{k + 1}", f"{pos:.2f}", f"{pos + len(y) / SR:.2f}"] + row)
            chunks.append(y)
            pos += len(y) / SR

        add(beep(1), ["시작 신호", "", "", "", ""])
        add(np.zeros(int(SR * 6.0), np.float32), ["무음", "", "", "", "바닥 잡음"])
        for it in part:
            try:
                y = load(it["path"], it["offset"], it["dur"])
            except Exception as e:
                print(f"  건너뜀: {it['file']} ({type(e).__name__})")
                continue
            if len(y) < SR * 0.8:
                continue
            add(fade(level(y, -18.0 if it["kind"] == "방귀" else RMS_DB)),
                [it["kind"], it["file"], f"{it['offset']:.2f}", it["split"], it["note"]])
            add(gap)
        add(np.zeros(int(SR * 4.0), np.float32), ["무음", "", "", "", "바닥 잡음"])
        add(beep(2), ["끝 신호", "", "", "", ""])
        y = np.concatenate(chunks)
        sf.write(os.path.join(OUT, f"part{k + 1}.wav"), y, SR, subtype="PCM_16")
        total += len(y) / SR
        print(f"  part{k + 1}.wav  {len(y) / SR / 60:.1f}분  항목 {len(part)}개")

    with open(os.path.join(OUT, "playlist.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["part", "start_s", "end_s", "kind", "source_file", "source_offset_s", "split", "note"])
        w.writerows(rows)
    kinds = {}
    for r in rows:
        kinds[r[3]] = kinds.get(r[3], 0) + 1
    print(f"저장: {OUT}  (전체 {total / 60:.1f}분, 시간표 playlist.csv)")
    print("  " + ", ".join(f"{k} {v}개" for k, v in kinds.items() if k not in ("시작 신호", "끝 신호")))
    print("틀 때: python live_demo.py --port COMx --no-mask --record booth_part1  (파트마다 따로 녹음)")


if __name__ == "__main__":
    main()
