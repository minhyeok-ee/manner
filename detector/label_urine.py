"""
Freesound 실제 소변 녹음 반자동 라벨링
======================================
[왜] Freesound 클립에는 소변 말고도 물내림/손씻기/말소리/문소리가 섞여 있고,
     파일 시작이 곧 소변 시작도 아니다. 학습에는 '소변 구간'과 '실제 시작 순간'이
     필요하다. 사람이 처음부터 표시하면 137개 x 평균 34초라 오래 걸리므로
     스크립트가 먼저 후보를 표시하고, 사람은 듣고 확인/수정만 한다.

[자동 표시] 16kHz 모노로 읽어 10ms RMS 포락선을 110ms 중앙값으로 다듬고,
     배경(10퍼센타일)과 최고(95퍼센타일) 사이 문턱을 넘는 구간을 찾는다
     (0.4초 미만 틈은 잇고 0.5초 미만 구간은 버림). 구간마다 스펙트럼 평탄도/
     중심주파수/레벨 흔들림으로 '물줄기?' '말소리?' 힌트를 붙인다.
     파일 시작 0.3초 안에서 시작한 구간은 '녹음이 소변 도중부터'일 가능성이 커서
     실제 시작음=아니오 로 둔다. 전부 힌트일 뿐이고 최종 판단은 사람이 한다.

[검토 페이지] data/urine_sources/review/index.html 을 크롬/엣지로 연다.
     스펙트로그램 위 색 막대 = 구간 (초록 사용 / 주황 확인필요 / 회색 제외).
     그림을 클릭하면 그 위치부터 재생. 진행 상황은 브라우저에 자동 저장되고,
     [CSV 저장] 으로 urine_labels.csv 를 받아 data/urine_sources/ 에 넣으면 끝.
     오디오는 모델이 실제로 보는 16kHz 모노로 변환한 미리듣기다.

사용법:
    python label_urine.py --auto          # 자동 표시 + 검토 페이지 생성 (약 20초)
    python label_urine.py --package 2     # 두 사람에게 나눠 줄 zip (data/urine_sources/share/)
    python label_urine.py --merge a.csv b.csv   # 받은 파트별 CSV 합치기 + 검사
    python label_urine.py --check         # data/urine_sources/urine_labels.csv 검사/요약
"""

import os
import re
import csv
import sys
import json
import argparse
import warnings
import collections

import numpy as np
import librosa
import soundfile as sf

import paths

SR = 16000
SRC = os.path.join(paths.RAW, "urine_real")
LABEL_DIR = os.path.join(paths.DATA, "urine_sources")
REVIEW = os.path.join(LABEL_DIR, "review")
AUTO_JSON = os.path.join(LABEL_DIR, "labels_auto.json")
LABELS = os.path.join(LABEL_DIR, "urine_labels.csv")

HOP = 160                     # 10ms
FRAME = 400                   # 25ms
SMOOTH = 11                   # 110ms 중앙값
MIN_GAP_S, MIN_SEG_S = 0.6, 0.5   # 물줄기 안의 순간적 레벨 저하는 잇는다
EDGE_S = 0.3                  # 이보다 앞에서 시작하면 '도중부터 녹음'으로 봄
QUIET_BEFORE_S = 1.0          # 앞에 이만큼 조용해야 '실제 시작음' 후보 (짧은 끊김 재개는 제외)
# '물줄기 유사' 기준: Deusto 물줄기 1초 창 실측 (중심 5~95% = 1978~4560Hz,
# 흔들림 중앙 2.3dB / 95% 6.6dB). 평탄도는 물줄기도 0.003~0.04 로 낮아서
# 말소리 판별에 못 쓴다 (처음에 0.02 문턱을 썼다가 413개 중 385개를 말소리로 오판).
STREAM_CEN = (1500, 6000)
STREAM_WOBBLE = 7.0
FILE_STATUS = ("use", "exclude_not_urine", "exclude_simulated", "exclude_quality")
SEG_STATUS = ("use", "check", "exclude")
SURFACES = ("water", "ceramic", "urinal", "outdoor", "mixed", "unknown")
CSV_COLS = ["file", "freesound_id", "file_status", "reviewed", "seg", "start_s", "end_s",
            "onset_real", "seg_status", "surface", "note", "auto_tag"]


# ---------------------------------------------------------------- 읽기
def load_audio(path, sr=SR):
    """wav/flac/aiff/mp3 는 librosa, m4a(AAC)는 PyAV로 디코드."""
    if path.lower().endswith(".m4a"):
        import av
        with av.open(path) as c:
            st = c.streams.audio[0]
            parts = []
            for fr in c.decode(st):
                a = fr.to_ndarray().astype(np.float32)
                if a.ndim == 1:
                    a = a[None]
                if fr.format.is_packed and a.shape[0] == 1 and st.channels > 1:
                    a = a.reshape(-1, st.channels).T
                parts.append(a)
            x = np.concatenate(parts, axis=1).mean(axis=0)
            return librosa.resample(x, orig_sr=st.rate, target_sr=sr), sr
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return librosa.load(path, sr=sr, mono=True)


def read_sources():
    p = os.path.join(SRC, "sources.csv")
    if not os.path.exists(p):
        sys.exit(f"{p} 가 없습니다. download_freesound.py 를 먼저 실행하세요.")
    with open(p, encoding="utf-8-sig") as fh:
        return [r for r in csv.DictReader(fh) if os.path.exists(os.path.join(SRC, r["file"]))]


# ---------------------------------------------------------------- 자동 구간
def _runs(mask):
    z = np.r_[0, mask.astype(np.int8), 0]
    d = np.diff(z)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def auto_segments(y):
    """반환: [dict(s, e, onset, status, surface, note, tag, ...)]"""
    from scipy.signal import medfilt
    dur = len(y) / SR
    if len(y) < FRAME * 4:
        return []
    rms = librosa.feature.rms(y=y, frame_length=FRAME, hop_length=HOP)[0]
    db = medfilt(20 * np.log10(rms + 1e-10), SMOOTH)
    S = np.abs(librosa.stft(y, n_fft=512, hop_length=HOP)) ** 2
    flat = librosa.feature.spectral_flatness(S=S)[0]
    cen = librosa.feature.spectral_centroid(S=S, sr=SR)[0]
    n = min(len(db), len(flat), len(cen))
    db, flat, cen = db[:n], flat[:n], cen[:n]

    bg, hi = np.percentile(db, 10), np.percentile(db, 95)
    if hi - bg < 8:                       # 파일 전체가 거의 한 레벨 = 통째로 한 구간
        runs = [(0, n)]
    else:
        thr = bg + max(6.0, 0.35 * (hi - bg))
        runs = _runs(db > thr)
        merged = []                       # 짧은 틈 잇기
        for a, b in runs:
            if merged and (a - merged[-1][1]) * HOP / SR < MIN_GAP_S:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        runs = [(a, b) for a, b in merged if (b - a) * HOP / SR >= MIN_SEG_S]

    segs, prev_end = [], 0.0
    for a, b in runs:
        s, e = a * HOP / SR, min(dur, b * HOP / SR)
        f_med, c_med = float(np.median(flat[a:b])), float(np.median(cen[a:b]))
        wobble = float(np.std(db[a:b]))
        if e - s < 1.0:
            tag = "짧음"
        elif c_med < 800:
            tag = "저음 위주(물내림/말소리/잡음?)"
        elif STREAM_CEN[0] <= c_med <= STREAM_CEN[1] and wobble <= STREAM_WOBBLE:
            tag = "물줄기 유사"
        else:
            tag = "확인"
        # 실제 시작음 후보: 파일 첫머리가 아니고, 앞이 충분히 조용했던 구간만
        first = not segs
        onset = (s >= EDGE_S) if first else (s - prev_end >= QUIET_BEFORE_S)
        segs.append({
            "s": round(float(s), 2), "e": round(float(e), 2), "onset": bool(onset),
            "status": "use" if tag == "물줄기 유사" else "check",
            "surface": "unknown", "note": "", "tag": tag,
            "flat": round(f_med, 3), "cen": int(c_med), "wobble": round(wobble, 1)})
        prev_end = e
    return segs


def spectrogram_png(y, path, width=1200, height=200):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=512, hop_length=HOP)),
                                ref=np.max, top_db=80)
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])        # 여백 0: HTML 구간 막대가 시간축과 정확히 겹치게
    ax.imshow(S, aspect="auto", origin="lower", cmap="magma",
              extent=[0, len(y) / SR, 0, SR / 2], interpolation="nearest")
    ax.axis("off")
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------- 생성
def run_auto():
    rows = read_sources()
    os.makedirs(os.path.join(REVIEW, "audio"), exist_ok=True)
    os.makedirs(os.path.join(REVIEW, "img"), exist_ok=True)
    items, fail = [], []
    for i, r in enumerate(rows, 1):
        print(f"\r  {i}/{len(rows)} {r['file'][:50]:50s}", end="", flush=True)
        try:
            y, _ = load_audio(os.path.join(SRC, r["file"]))
        except Exception as e:
            fail.append((r["file"], str(e)))
            continue
        if len(y) == 0 or np.max(np.abs(y)) == 0:
            fail.append((r["file"], "무음/빈 파일"))
            continue
        fid = r["freesound_id"]
        y_prev = y / np.max(np.abs(y)) * 0.95          # 들을 때 크기만 맞춤 (원본은 그대로)
        sf.write(os.path.join(REVIEW, "audio", f"fs{fid}.wav"), y_prev, SR, subtype="PCM_16")
        spectrogram_png(y, os.path.join(REVIEW, "img", f"fs{fid}.png"))
        items.append({
            "id": fid, "file": r["file"], "name": r["name"], "user": r["username"],
            "license": r["license"], "type": r["type"], "sr": r["samplerate"],
            "url": r["url"], "dur": round(len(y) / SR, 2),
            "audio": f"audio/fs{fid}.wav", "img": f"img/fs{fid}.png",
            "status": "use", "reviewed": False, "segs": auto_segments(y)})
    print()
    with open(AUTO_JSON, "w", encoding="utf-8") as fh:
        json.dump(items, fh, ensure_ascii=False, indent=0)
    write_page(os.path.join(REVIEW, "index.html"), items, "소변 구간 검토",
               "manner_urine_labels_v1", "urine_labels.csv",
               "<code>detector/data/urine_sources/</code> 에 넣어 주세요")

    tags = collections.Counter(s["tag"] for it in items for s in it["segs"])
    n_on = sum(s["onset"] for it in items for s in it["segs"])
    print(f"파일 {len(items)}개 처리, 실패 {len(fail)}개" + (f": {fail}" if fail else ""))
    print(f"자동 구간 {sum(len(it['segs']) for it in items)}개  힌트 {dict(tags)}  "
          f"실제 시작음 후보 {n_on}개")
    print(f"\n검토 페이지: {os.path.join(REVIEW, 'index.html')}")
    print("크롬/엣지로 열어 확인한 뒤 [CSV 저장] -> urine_labels.csv 를 "
          f"{LABEL_DIR} 에 넣으세요.")


def write_page(path, items, title, key, csvname, sendto):
    html = (HTML.replace("__TITLE__", title).replace("__KEY__", key)
            .replace("__CSVNAME__", csvname).replace("__SENDTO__", sendto)
            .replace("__DATA__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/")))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)


# ---------------------------------------------------------------- 나눠서 맡기기
README_PART = """소변 구간 라벨링 안내 (파트 {k}/{n})
==========================================

설치할 것은 없습니다. 인터넷 연결도 필요 없습니다. PC에서 크롬 또는 엣지만 있으면 됩니다.
맡은 분량: 녹음 {count}개, 약 {minutes:.0f}분 (들으면서 확인하면 1시간 안팎)

[시작하기]
1. 이 zip 파일을 먼저 '압축 풀기' 하세요.
   (zip 안에서 바로 열면 소리와 그림이 나오지 않습니다)
2. 풀린 폴더 안의 index.html 을 더블클릭하세요. 크롬/엣지로 열리면 됩니다.
   다른 프로그램으로 열리면: index.html 우클릭 -> 연결 프로그램 -> Chrome 또는 Microsoft Edge
3. 이어폰/헤드폰을 권장합니다.

[화면 보는 법]
- 녹음마다 카드가 하나씩 있습니다. 위쪽 그림(스펙트로그램)을 클릭하면 그 위치부터 재생됩니다.
- 그림 위 색 막대 = 컴퓨터가 자동으로 찾은 '소리 구간' 입니다.
    초록 = 사용 / 주황 = 확인 필요 / 회색 = 제외
- 막대 왼쪽의 흰 세로선 = '실제 시작음' 으로 표시된 구간
- 아래 표에서 구간마다 시작/끝(초), 실제 시작음, 판정, 표면, 메모를 고칠 수 있습니다.
    ▶ : 그 구간만 재생
    ⇤현재 : 지금 재생 위치를 구간 시작으로
    현재⇥ : 지금 재생 위치를 구간 끝으로
    ✕ : 구간 삭제
    + 구간 추가 : 지금 재생 위치부터 새 구간
- 다 봤으면 카드 아래 '검토 완료' 를 체크하세요. 위쪽에 진행률이 나옵니다.
- 위쪽 필터에서 '미검토만' 을 고르면 남은 것만 보입니다.

[판단 규칙]  (두 사람이 같은 기준으로 해야 합니다)
1) 판정 '사용' : 소변 물줄기 소리가 들리는 구간 (변기 물, 도기, 소변기, 바닥/풀 모두 포함)
   - 끝에 똑똑 떨어지는 끝물도 소변 구간에 포함합니다.
2) 판정 '제외' : 소변이 아닌 소리만 있는 구간
   - 물내림, 물탱크 차는 소리, 손 씻기/수도, 말소리, 문, 발소리, 옷 소리, 방귀만 있는 구간
   - 소변과 물내림이 겹치는 부분은 제외 (구간을 나눠서 겹치기 전까지만 '사용')
3) 판정 '확인' : 소변인지 애매할 때. 메모에 이유를 적어 주세요.
4) 구간 경계 : 소변 소리가 시작/끝나는 지점에 0.1~0.2초 이내로 맞춰 주세요.
   자동 구간이 두 소리를 합쳐 놓았으면 [+ 구간 추가] 와 경계 수정으로 나눠 주세요.
5) '실제 시작음' 체크
   - 조용하다가 물줄기가 처음 떨어지는 순간이 녹음에 들어 있으면 체크, 그 순간을 구간 시작으로.
   - 녹음이 소변 도중부터 시작하면 체크 해제.
   - 소변이 끊겼다가 1초 이상 쉬고 다시 나오면 그 재시작도 체크.
6) '표면' (선택) : 들리는 대로 물/도기/소변기/야외/섞임, 모르면 '모름'.
7) '파일 판정' : 녹음 전체가 진짜 소변이 아니면(컵이나 호스로 물 붓기, 샤워 등)
   '제외: 모의 소리' 또는 '제외: 소변 아님'. 잡음이 심해 못 쓰면 '제외: 품질 불량'.

[저장]
- 작업 내용은 이 PC의 이 브라우저에 자동 저장됩니다. 창을 닫았다가 다시 열어도 이어집니다.
  (단, 브라우저 '인터넷 사용 기록 삭제' 를 하면 지워질 수 있으니 중간중간 [CSV 저장] 해 두세요)
- 다른 PC에서 이어 하려면: 저장해 둔 CSV를 가져가서 [CSV 불러오기].
- 다 끝나면 위쪽 [CSV 저장] -> 다운로드 폴더에 생긴 {csvname} 을 보내 주세요.

[들어 있는 파일]
index.html  검토 페이지
audio/      녹음 (16kHz 모노로 변환, Freesound 원본 {count}개)
img/        스펙트로그램 그림
각 녹음은 Freesound의 CC 라이선스 소리입니다. 연구용으로만 쓰고 다른 곳에 올리지 말아 주세요.
"""


def split_balanced(items, n):
    """녹음 길이 합이 비슷하도록 나눈다 (긴 것부터 가장 가벼운 파트에 배정)."""
    parts = [[] for _ in range(n)]
    load = [0.0] * n
    for it in sorted(items, key=lambda x: -x["dur"]):
        k = int(np.argmin(load))
        parts[k].append(it)
        load[k] += it["dur"]
    return [sorted(p, key=lambda x: int(x["id"])) for p in parts]


def run_package(n_parts):
    """팀원에게 나눠 줄 zip. 소리는 FLAC(무손실), 그림은 JPG로 줄인다."""
    import zipfile
    from PIL import Image

    if not os.path.exists(AUTO_JSON):
        sys.exit("labels_auto.json 이 없습니다. --auto 를 먼저 실행하세요.")
    with open(AUTO_JSON, encoding="utf-8") as fh:
        items = json.load(fh)
    share = os.path.join(LABEL_DIR, "share")
    os.makedirs(share, exist_ok=True)
    for k, part in enumerate(split_balanced(items, n_parts), 1):
        name = f"urine_labeling_part{k}"
        csvname = f"urine_labels_part{k}.csv"
        zpath = os.path.join(share, f"{name}.zip")
        minutes = sum(x["dur"] for x in part) / 60
        with zipfile.ZipFile(zpath, "w") as z:
            for it in part:
                y, _ = sf.read(os.path.join(REVIEW, it["audio"]), dtype="float32")
                buf = os.path.join(share, "_tmp.flac")
                sf.write(buf, y, SR, format="FLAC", subtype="PCM_16")
                z.write(buf, f"{name}/audio/fs{it['id']}.flac", compress_type=zipfile.ZIP_STORED)
                jpg = os.path.join(share, "_tmp.jpg")
                Image.open(os.path.join(REVIEW, it["img"])).convert("RGB").save(jpg, quality=85)
                z.write(jpg, f"{name}/img/fs{it['id']}.jpg", compress_type=zipfile.ZIP_STORED)
            page = [dict(it, audio=f"audio/fs{it['id']}.flac", img=f"img/fs{it['id']}.jpg")
                    for it in part]
            tmp_html = os.path.join(share, "_tmp.html")
            write_page(tmp_html, page, f"소변 구간 검토 (파트 {k}/{n_parts})",
                       f"manner_urine_labels_part{k}", csvname, "보내 주세요")
            z.write(tmp_html, f"{name}/index.html", compress_type=zipfile.ZIP_DEFLATED)
            z.writestr(f"{name}/README.txt", "﻿" + README_PART.format(
                k=k, n=n_parts, count=len(part), minutes=minutes, csvname=csvname),
                compress_type=zipfile.ZIP_DEFLATED)
        for f in ("_tmp.flac", "_tmp.jpg", "_tmp.html"):
            p = os.path.join(share, f)
            if os.path.exists(p):
                os.remove(p)
        print(f"  파트 {k}: 녹음 {len(part)}개, {minutes:.1f}분, "
              f"구간 {sum(len(x['segs']) for x in part)}개 -> {zpath} "
              f"({os.path.getsize(zpath)/1048576:.0f} MB)")


def run_merge(files):
    """팀원들이 보낸 파트별 CSV를 하나로 합쳐 urine_labels.csv 로 저장."""
    rows, seen = [], {}
    for f in files:
        with open(f, encoding="utf-8-sig") as fh:
            part = list(csv.DictReader(fh))
        ids = {r["freesound_id"] for r in part}
        dup = ids & set(seen)
        if dup:
            sys.exit(f"{os.path.basename(f)} 와 {seen[next(iter(dup))]} 에 같은 녹음이 있습니다: "
                     f"{sorted(dup)[:5]}")
        seen.update({i: os.path.basename(f) for i in ids})
        rows += part
        print(f"  {os.path.basename(f)}: 녹음 {len(ids)}개, 행 {len(part)}개")
    with open(LABELS, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in CSV_COLS})
    print(f"합친 파일: {LABELS}")
    run_check()


# ---------------------------------------------------------------- 검사
def run_check():
    if not os.path.exists(LABELS):
        sys.exit(f"{LABELS} 가 없습니다. 검토 페이지에서 [CSV 저장] 한 파일을 여기에 넣으세요.")
    with open(AUTO_JSON, encoding="utf-8") as fh:
        dur = {it["id"]: it["dur"] for it in json.load(fh)}
    with open(LABELS, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    missing = [c for c in CSV_COLS if c not in (rows[0].keys() if rows else [])]
    if missing:
        sys.exit(f"열이 빠졌습니다: {missing}")

    errs, files = [], collections.defaultdict(list)
    for r in rows:
        files[r["freesound_id"]].append(r)
        if r["file_status"] not in FILE_STATUS:
            errs.append(f"{r['file']}: file_status '{r['file_status']}'")
        if r["seg"] == "-1":
            continue
        s, e = float(r["start_s"]), float(r["end_s"])
        if not (0 <= s < e <= dur.get(r["freesound_id"], 1e9) + 0.05):
            errs.append(f"{r['file']} 구간 {r['seg']}: {s}~{e}s (길이 {dur.get(r['freesound_id'])}s)")
        if r["seg_status"] not in SEG_STATUS:
            errs.append(f"{r['file']} 구간 {r['seg']}: seg_status '{r['seg_status']}'")
    not_seen = sorted(set(dur) - set(files))

    used = [r for r in rows if r["file_status"] == "use" and r["seg"] != "-1"
            and r["seg_status"] == "use"]
    left = [r for r in rows if r["file_status"] == "use" and r["seg_status"] == "check"]
    fs = collections.Counter(rs[0]["file_status"] for rs in files.values())
    reviewed = sum(rs[0]["reviewed"] == "1" for rs in files.values())
    secs = sum(float(r["end_s"]) - float(r["start_s"]) for r in used)
    print("=" * 64)
    print(f"파일 {len(files)}개 (검토 완료 {reviewed}개)  판정 {dict(fs)}")
    if not_seen:
        print(f"  라벨에 없는 파일 {len(not_seen)}개: {not_seen[:10]}")
    print(f"사용 구간 {len(used)}개 = {secs/60:.1f}분  -> 겹치지 않는 1초 창 약 {int(secs)}개")
    print(f"실제 시작음 {sum(r['onset_real'] == '1' for r in used)}개  "
          f"(사용 파일 {len({r['freesound_id'] for r in used})}개 / 업로더 "
          f"{len({r['file'].split('__')[1] for r in used})}명)")
    print(f"표면 {dict(collections.Counter(r['surface'] for r in used))}")
    print(f"아직 '확인필요'인 구간 {len(left)}개")
    # 파일 판정은 '사용'인데 사용 구간이 없으면: 소변이 든 파일의 나머지가 음성으로 쓰일 수 있다
    zero = [rs[0]["file"] for rs in files.values() if rs[0]["file_status"] == "use"
            and not any(r["seg"] != "-1" and r["seg_status"] == "use" for r in rs)]
    if zero:
        print(f"파일 판정은 '사용'인데 사용 구간이 없는 파일 {len(zero)}개 (구간을 표시하거나 제외로 바꾸세요):")
        for z in zero:
            print("  " + z)
    todo = [rs[0]["file"] for rs in files.values() if rs[0]["reviewed"] != "1"]
    if todo:
        print(f"미검토 파일 {len(todo)}개: {todo}")
    print("=" * 64)
    if errs:
        print(f"오류 {len(errs)}개:")
        for e in errs[:30]:
            print("  " + e)
    else:
        print("형식 오류 없음")


# ---------------------------------------------------------------- 검토 페이지
HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<title>__TITLE__</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1f2937;--mute:#6b7280;--line:#e5e7eb;
--use:#16a34a;--check:#f59e0b;--ex:#9ca3af;--accent:#2563eb}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.5 "Malgun Gothic","Apple SD Gothic Neo",system-ui,sans-serif}
header{position:sticky;top:0;z-index:5;background:#111827;color:#fff;padding:10px 16px;
display:flex;flex-wrap:wrap;gap:10px;align-items:center}
header h1{font-size:16px;margin:0 12px 0 0}header .prog{font-weight:600}
button,select,input{font:inherit}
header button,header select{border:0;border-radius:6px;padding:6px 10px;cursor:pointer}
.primary{background:var(--accent);color:#fff}
.help{max-width:1240px;margin:12px auto;padding:0 16px;color:var(--mute)}
.help b{color:var(--ink)}
main{max-width:1240px;margin:0 auto;padding:0 16px 80px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;margin:14px 0;padding:12px;overflow-x:auto}
.card.done{border-left:6px solid var(--use)}
.top{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center}
.top .t{font-weight:700}.top .m{color:var(--mute);font-size:12px}
.spec{position:relative;margin:8px 0;cursor:crosshair;background:#000;border-radius:6px;overflow:hidden}
.spec img{display:block;width:100%;height:160px;object-fit:fill}
.seg{position:absolute;top:0;height:100%;border:2px solid;opacity:.9;pointer-events:none}
.seg span{position:absolute;left:2px;top:2px;background:rgba(0,0,0,.6);color:#fff;font-size:11px;padding:0 4px;border-radius:3px}
.seg.use{border-color:var(--use);background:rgba(22,163,74,.15)}
.seg.check{border-color:var(--check);background:rgba(245,158,11,.18)}
.seg.exclude{border-color:var(--ex);background:rgba(156,163,175,.25)}
.seg .on{position:absolute;left:-2px;top:0;bottom:0;width:4px;background:#fff}
.ph{position:absolute;top:0;bottom:0;width:2px;background:#22d3ee;pointer-events:none}
.axis{display:flex;justify-content:space-between;color:var(--mute);font-size:11px}
audio{width:100%;height:34px}
table{width:100%;border-collapse:collapse;margin-top:6px;font-size:13px}
th,td{border-bottom:1px solid var(--line);padding:4px;text-align:left;white-space:nowrap}
td input[type=number]{width:70px}td input.note{width:100%;min-width:120px}
.row-use{background:#f0fdf4}.row-check{background:#fffbeb}.row-exclude{background:#f3f4f6;color:var(--mute)}
.btns button{border:1px solid var(--line);background:#fff;border-radius:5px;padding:2px 6px;cursor:pointer;margin-right:2px}
.foot{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:8px}
.foot label{display:flex;gap:4px;align-items:center}
.tag{font-size:11px;color:var(--mute)}
.hidden{display:none}
</style></head><body>
<header><h1>__TITLE__</h1><span class="prog" id="prog"></span>
<select id="filter"><option value="all">전체</option><option value="todo">미검토만</option>
<option value="check">확인필요 구간 있는 파일</option></select>
<button class="primary" id="exp">CSV 저장</button>
<button id="imp">CSV 불러오기</button><input type="file" id="impf" accept=".csv" class="hidden">
<button id="reset" title="자동 표시 상태로 되돌림">초기화</button></header>
<div class="help">
<b>방법</b>: 소리를 들으며 색 막대(구간)가 <b>실제 소변 물줄기</b>와 맞는지 확인하세요.
그림을 클릭하면 그 위치부터 재생됩니다. 막대 왼쪽 흰 선 = <b>실제 시작음</b>(물줄기가 처음 떨어지는 순간).
<br>· 물내림/손씻기/말소리/문소리는 <b>제외</b>, 소변이지만 애매하면 <b>확인</b>으로 두세요.
· 녹음이 소변 도중부터 시작하면 '실제 시작음' 체크를 끄세요.
· 구간 경계는 숫자를 고치거나, 재생 중 <b>[⇤현재]</b>/<b>[현재⇥]</b> 버튼으로 맞추세요.
· 파일이 소변이 아니거나(모의/호스/컵) 쓸 수 없으면 파일 판정을 제외로 바꾸세요.
· 확인이 끝난 파일은 <b>검토 완료</b>를 체크. 진행 상황은 이 브라우저에 자동 저장되지만,
끝나면 꼭 <b>[CSV 저장]</b> 을 눌러 받은 <b>__CSVNAME__</b> 을 __SENDTO__.
</div>
<main id="list"></main>
<script>
const DATA = __DATA__;
const KEY = "__KEY__";
const FS = [["use","사용"],["exclude_not_urine","제외: 소변 아님"],["exclude_simulated","제외: 모의 소리"],["exclude_quality","제외: 품질 불량"]];
const SS = [["use","사용"],["check","확인"],["exclude","제외"]];
const SU = [["unknown","모름"],["water","물"],["ceramic","도기"],["urinal","소변기"],["outdoor","야외"],["mixed","섞임"]];
let st;
function fresh(){return JSON.parse(JSON.stringify(DATA))}
function load(){try{const s=localStorage.getItem(KEY);if(s){const m=JSON.parse(s),by={};m.forEach(x=>by[x.id]=x);
 return DATA.map(d=>by[d.id]?Object.assign(JSON.parse(JSON.stringify(d)),{status:by[d.id].status,reviewed:by[d.id].reviewed,segs:by[d.id].segs}):JSON.parse(JSON.stringify(d)))}}catch(e){}return fresh()}
function save(){try{localStorage.setItem(KEY,JSON.stringify(st.map(x=>({id:x.id,status:x.status,reviewed:x.reviewed,segs:x.segs}))))}catch(e){}prog()}
function prog(){const n=st.filter(x=>x.reviewed).length;document.getElementById("prog").textContent=`검토 완료 ${n} / ${st.length}`}
function opt(list,v){return list.map(([k,t])=>`<option value="${k}"${k===v?" selected":""}>${t}</option>`).join("")}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}
function render(){const L=document.getElementById("list");L.innerHTML="";st.forEach((it,i)=>L.appendChild(card(it,i)));applyFilter();prog()}
function card(it,i){
 const c=document.createElement("section");c.className="card"+(it.reviewed?" done":"");c.dataset.i=i;
 c.innerHTML=`<div class="top"><span class="t">#${i+1} fs${it.id} · ${esc(it.name)}</span>
 <span class="m">${esc(it.user)} · ${esc(it.license)} · ${it.type} ${it.sr}Hz · ${it.dur.toFixed(1)}s ·
 <a href="${it.url}" target="_blank" rel="noopener">Freesound</a></span></div>
 <audio preload="none" controls src="${it.audio}"></audio>
 <div class="spec"><img loading="lazy" src="${it.img}" alt=""><div class="ph" style="left:0"></div></div>
 <div class="axis"><span>0s</span><span>0~8kHz</span><span>${it.dur.toFixed(1)}s</span></div>
 <table><thead><tr><th>#</th><th>시작(s)</th><th>끝(s)</th><th>실제 시작음</th><th>판정</th><th>표면</th><th>메모</th><th>자동 힌트</th><th></th></tr></thead><tbody></tbody></table>
 <div class="foot"><button class="add">+ 구간 추가 (현재 위치부터)</button>
 <label>파일 판정 <select class="fst">${opt(FS,it.status)}</select></label>
 <label><input type="checkbox" class="rev"${it.reviewed?" checked":""}> 검토 완료</label></div>`;
 const au=c.querySelector("audio"),sp=c.querySelector(".spec"),ph=c.querySelector(".ph");
 let stopAt=null,raf=null;
 function tick(){ph.style.left=(au.currentTime/it.dur*100)+"%";if(stopAt!==null&&au.currentTime>=stopAt){au.pause();stopAt=null}
  if(!au.paused)raf=requestAnimationFrame(tick)}
 au.addEventListener("play",()=>{document.querySelectorAll("audio").forEach(a=>{if(a!==au)a.pause()});tick()});
 au.addEventListener("seeked",tick);
 sp.addEventListener("click",e=>{const r=sp.getBoundingClientRect();au.currentTime=Math.max(0,Math.min(it.dur,(e.clientX-r.left)/r.width*it.dur));stopAt=null;au.play()});
 c.querySelector(".fst").onchange=e=>{it.status=e.target.value;save()};
 c.querySelector(".rev").onchange=e=>{it.reviewed=e.target.checked;c.classList.toggle("done",it.reviewed);save();applyFilter()};
 c.querySelector(".add").onclick=()=>{const t=+au.currentTime.toFixed(2);it.segs.push({s:t,e:Math.min(it.dur,+(t+2).toFixed(2)),onset:true,status:"use",surface:"unknown",note:"",tag:"수동"});
  it.segs.sort((a,b)=>a.s-b.s);draw();save()};
 function draw(){
  sp.querySelectorAll(".seg").forEach(x=>x.remove());
  it.segs.forEach((s,k)=>{const d=document.createElement("div");d.className="seg "+s.status;
   d.style.left=(s.s/it.dur*100)+"%";d.style.width=Math.max(.3,(s.e-s.s)/it.dur*100)+"%";
   d.innerHTML=`<span>${k+1}</span>`+(s.onset?`<i class="on"></i>`:"");sp.appendChild(d)});
  const tb=c.querySelector("tbody");tb.innerHTML="";
  it.segs.forEach((s,k)=>{const tr=document.createElement("tr");tr.className="row-"+s.status;
   tr.innerHTML=`<td>${k+1}</td><td><input type="number" step="0.05" min="0" max="${it.dur}" class="s" value="${s.s}"></td>
   <td><input type="number" step="0.05" min="0" max="${it.dur}" class="e" value="${s.e}"></td>
   <td><input type="checkbox" class="on"${s.onset?" checked":""}></td>
   <td><select class="ss">${opt(SS,s.status)}</select></td><td><select class="su">${opt(SU,s.surface)}</select></td>
   <td><input class="note" value="${esc(s.note||"")}"></td><td class="tag">${esc(s.tag||"")}</td>
   <td class="btns"><button class="p" title="이 구간 재생">▶</button><button class="ps" title="현재 재생 위치를 시작으로">⇤현재</button>
   <button class="pe" title="현재 재생 위치를 끝으로">현재⇥</button><button class="d" title="구간 삭제">✕</button></td>`;
   const upd=()=>{draw();save()};
   tr.querySelector(".s").onchange=e=>{s.s=Math.max(0,Math.min(+e.target.value,s.e-.05));upd()};
   tr.querySelector(".e").onchange=e=>{s.e=Math.min(it.dur,Math.max(+e.target.value,s.s+.05));upd()};
   tr.querySelector(".on").onchange=e=>{s.onset=e.target.checked;upd()};
   tr.querySelector(".ss").onchange=e=>{s.status=e.target.value;upd()};
   tr.querySelector(".su").onchange=e=>{s.surface=e.target.value;save()};
   tr.querySelector(".note").onchange=e=>{s.note=e.target.value;save()};
   tr.querySelector(".p").onclick=()=>{au.currentTime=Math.max(0,s.s-.5);stopAt=s.e;au.play()};
   tr.querySelector(".ps").onclick=()=>{s.s=Math.min(+au.currentTime.toFixed(2),s.e-.05);upd()};
   tr.querySelector(".pe").onclick=()=>{s.e=Math.max(+au.currentTime.toFixed(2),s.s+.05);upd()};
   tr.querySelector(".d").onclick=()=>{it.segs.splice(k,1);upd()};
   tb.appendChild(tr)});
 }
 draw();return c}
function applyFilter(){const f=document.getElementById("filter").value;
 document.querySelectorAll(".card").forEach(c=>{const it=st[+c.dataset.i];let show=true;
  if(f==="todo")show=!it.reviewed;if(f==="check")show=it.segs.some(s=>s.status==="check");c.classList.toggle("hidden",!show)})}
const COLS=["file","freesound_id","file_status","reviewed","seg","start_s","end_s","onset_real","seg_status","surface","note","auto_tag"];
function q(v){v=String(v??"");return /[",\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v}
function toCSV(){const out=[COLS.join(",")];
 st.forEach(it=>{if(!it.segs.length)out.push([it.file,it.id,it.status,it.reviewed?1:0,-1,"","","","","","",""].map(q).join(","));
  it.segs.forEach((s,k)=>out.push([it.file,it.id,it.status,it.reviewed?1:0,k,s.s,s.e,s.onset?1:0,s.status,s.surface,s.note,s.tag].map(q).join(",")))});
 return "﻿"+out.join("\r\n")}
function parseCSV(t){const rows=[];let r=[],v="",i=0,qd=false;t=t.replace(/^﻿/,"");
 for(;i<t.length;i++){const ch=t[i];if(qd){if(ch==='"'){if(t[i+1]==='"'){v+='"';i++}else qd=false}else v+=ch}
  else if(ch==='"')qd=true;else if(ch===","){r.push(v);v=""}else if(ch==="\n"){r.push(v.replace(/\r$/,""));rows.push(r);r=[];v=""}else v+=ch}
 if(v||r.length){r.push(v);rows.push(r)}const h=rows.shift();return rows.filter(x=>x.length>1).map(x=>Object.fromEntries(h.map((k,j)=>[k,x[j]])))}
document.getElementById("exp").onclick=()=>{const b=new Blob([toCSV()],{type:"text/csv"});const a=document.createElement("a");
 a.href=URL.createObjectURL(b);a.download="__CSVNAME__";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
document.getElementById("imp").onclick=()=>document.getElementById("impf").click();
document.getElementById("impf").onchange=e=>{const f=e.target.files[0];if(!f)return;f.text().then(t=>{const rows=parseCSV(t),by={};
 rows.forEach(r=>(by[r.freesound_id]=by[r.freesound_id]||[]).push(r));
 st.forEach(it=>{const rs=by[it.id];if(!rs)return;it.status=rs[0].file_status;it.reviewed=rs[0].reviewed==="1";
  it.segs=rs.filter(r=>r.seg!=="-1").map(r=>({s:+r.start_s,e:+r.end_s,onset:r.onset_real==="1",status:r.seg_status,surface:r.surface||"unknown",note:r.note||"",tag:r.auto_tag||""}))});
 save();render()})};
document.getElementById("reset").onclick=()=>{if(confirm("자동 표시 상태로 모두 되돌릴까요? (저장된 진행 상황이 지워집니다)")){st=fresh();save();render()}};
document.getElementById("filter").onchange=applyFilter;
st=load();render();
</script></body></html>
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto", action="store_true", help="자동 구간 표시 + 검토 페이지 생성")
    ap.add_argument("--check", action="store_true", help="urine_labels.csv 검사/요약")
    ap.add_argument("--package", type=int, metavar="N", help="N명에게 나눠 줄 zip 만들기")
    ap.add_argument("--merge", nargs="+", metavar="CSV", help="파트별 CSV 합치기 + 검사")
    a = ap.parse_args()
    if a.auto:
        run_auto()
    elif a.package:
        run_package(a.package)
    elif a.merge:
        run_merge(a.merge)
    elif a.check:
        run_check()
    else:
        print(__doc__)
