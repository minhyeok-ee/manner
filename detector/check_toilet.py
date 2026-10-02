"""
'화장실' 음성 녹음에 실제 소변 소리가 섞여 있는지 확인
====================================================
[왜] dataset_v4의 not_fart 에는 '화장실' 녹음 950개(약 17시간)가 있다. 방귀 모델에겐
     그냥 음성이지만, 소변 모델에겐 문제다. 화장실에서 1분씩 녹음한 것이라 실제 소변이
     들어 있을 수 있고, 그러면 소변을 "소변 아님"으로 가르치게 된다.
     실제로 소변 모델의 오경보율이 걷는 소리 0.58% / 웅성거리는 실내 0.24% 인데
     화장실만 1.70% 였다. 이것이 진짜 오경보(물내림/수돗물)인지 실제 소변인지는
     들어 봐야만 알 수 있다.

[방법] 1) --scan : '화장실 음성을 빼고' 학습한 소변 모델 둘(시작음용 / 정상상태 포함)로
                   화장실 녹음 전체를 0.5초 간격으로 훑는다.
       2) --page : 후보 구간을 골라 듣기용 페이지를 만든다.
                   - 시작음 모델 점수가 높은 순 (녹음당 1개)
                   - 정상상태 모델이 길게 켜진 순 (녹음당 1개)
                   - 무작위 녹음의 무작위 20초 (선택 편향 없는 기준선)
       3) 사람이 듣고 표시 -> [CSV 저장]
       4) --summary <csv> : 결과 요약. --write-exclude 를 붙이면 '소변 있음'으로 표시된
                   원본 파일을 data/urine_exclude.txt 에 적는다 (그 뒤 build_urine.py --build).

사용법:
    python check_toilet.py --scan --onset-model A.joblib --steady-model B.joblib
    python check_toilet.py --page
    python check_toilet.py --summary data/urine_sources/toilet_review.csv [--write-exclude]
"""

import os
import sys
import csv
import json
import random
import zipfile
import argparse
import collections

from robustness import MAX_WORKERS, category      # 스레드 수 고정 부작용 포함

import numpy as np
import librosa
import joblib
import soundfile as sf
from concurrent.futures import ProcessPoolExecutor

import paths
from build_dataset import SR, WIN, SILENCE_RMS, peak_normalize
from finalize_model import featurize
from build_urine import EXCLUDE_FILE
from label_urine import spectrogram_png

SRC_DIR = os.path.join(paths.DATA, "urine_sources")
SCAN = os.path.join(SRC_DIR, "toilet_scan.npz")
PAGE = os.path.join(SRC_DIR, "review_toilet")
HOP_S = 0.5
CAT = "화장실"
N_PRIO, N_ONSET, N_STEADY, N_RANDOM = 15, 40, 25, 40
LABELS = [("urine", "소변 있음"), ("flush", "물내림"), ("tap", "수돗물/손씻기"),
          ("water_other", "그 외 물소리"), ("no_water", "물소리 없음"), ("unsure", "모르겠음")]
_M = None


# ---------------------------------------------------------------- 훑기
def _init(paths_):
    global _M
    _M = [joblib.load(p) for p in paths_]


def _scan_one(f):
    try:
        y, _ = librosa.load(os.path.join(paths.RAW_NEG, f), sr=SR, mono=True)
    except Exception:
        return f, None
    X, ok = [], []
    for st in range(0, len(y) - WIN + 1, int(HOP_S * SR)):
        w = y[st:st + WIN]
        good = np.sqrt(np.mean(w ** 2)) >= SILENCE_RMS
        ok.append(good)
        X.append(featurize(peak_normalize(w)) if good else np.zeros(126, np.float32))
    if not X:
        return f, None
    X, ok = np.array(X, np.float32), np.array(ok)
    out = []
    for b in _M:
        s = b["model"].decision_function(b["scaler"].transform(X))
        s[~ok] = -99.0
        out.append(s.astype(np.float32))
    return f, np.stack(out)


def run_scan(onset_model, steady_model):
    files = [f for f in sorted(os.listdir(paths.RAW_NEG)) if category(f) == CAT]
    print(f"'{CAT}' 녹음 {len(files)}개를 훑습니다...", flush=True)
    res = {}
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, initializer=_init,
                             initargs=([onset_model, steady_model],)) as ex:
        for i, (f, s) in enumerate(ex.map(_scan_one, files, chunksize=4), 1):
            if s is not None:
                res[f] = s
            if i % 200 == 0:
                print(f"  {i}/{len(files)}", flush=True)
    thr = [joblib.load(p)["default_threshold_logit"] for p in (onset_model, steady_model)]
    os.makedirs(SRC_DIR, exist_ok=True)
    np.savez_compressed(SCAN, __thr__=np.array(thr), **res)
    on = np.concatenate([s[0] >= thr[0] for s in res.values()])
    st = np.concatenate([s[1] >= thr[1] for s in res.values()])
    print(f"저장: {SCAN}")
    print(f"시작음 모델이 켜진 창 {on.mean()*100:.2f}%  (녹음당 평균 {on.sum()/len(res):.1f}개)")
    print(f"정상상태 모델이 켜진 창 {st.mean()*100:.2f}%")


def longest_run(mask):
    best, cur, start, bs = 0, 0, 0, 0
    for i, v in enumerate(mask):
        if v:
            if cur == 0:
                start = i
            cur += 1
            if cur > best:
                best, bs = cur, start
        else:
            cur = 0
    return bs, best


# ---------------------------------------------------------------- 페이지
def run_page():
    z = np.load(SCAN, allow_pickle=True)
    t_on, t_st = z["__thr__"]
    files = [f for f in z.files if f != "__thr__"]
    rng = random.Random(0)
    picks, used, prio = [], set(), []

    # ---- 우선 청취: '시작음이 켜지고 + 그 뒤 1~5초 동안 정상상태 모델도 켜지는' 복합 패턴.
    # 실제 소변 사건의 약 절반이 이 기준 상위권 점수를 넘고, 물내림은 거의 못 넘는다.
    # 그래서 상위 N_PRIO개가 전부 소변이 아니면 '소변이 섞인 파일은 많아야 몇 개'라고 할 수 있다.
    comp = []
    for f in files:
        on, stt = z[f][0] - t_on, z[f][1] - t_st
        best, bj = -1e9, 0
        for j in range(len(on) - 10):
            v = min(on[j], float(np.median(stt[j + 2:j + 11])))
            if v > best:
                best, bj = v, j
        comp.append((best, f, bj))
    for best, f, j in sorted(comp, reverse=True)[:N_PRIO]:
        t = j * HOP_S
        prio.append({"file": f, "kind": "priority", "a": max(0.0, t - 4), "b": t + 10,
                     "mark": [t, t + 6], "score": float(best)})
        used.add(f)

    by_on = sorted([f for f in files if f not in used], key=lambda f: -float(z[f][0].max()))
    for f in by_on[:N_ONSET]:
        i = int(np.argmax(z[f][0]))
        t = i * HOP_S
        picks.append({"file": f, "kind": "onset", "a": max(0.0, t - 4), "b": t + 8,
                      "mark": [t, t + 1], "score": float(z[f][0][i])})
        used.add(f)
    runs = []
    for f in files:
        s, n = longest_run(z[f][1] >= t_st)
        runs.append((n, f, s))
    for n, f, s in sorted(runs, reverse=True):
        if len([p for p in picks if p["kind"] == "steady"]) >= N_STEADY:
            break
        if f in used or n < 4:
            continue
        a, b = s * HOP_S, s * HOP_S + n * HOP_S + 0.5
        picks.append({"file": f, "kind": "steady", "a": max(0.0, a - 3), "b": min(b + 3, a + 17),
                      "mark": [a, b], "score": float(n * HOP_S)})
        used.add(f)
    rest = [f for f in files if f not in used]
    for f in rng.sample(rest, min(N_RANDOM, len(rest))):
        n = len(z[f][0]) * HOP_S
        a = rng.uniform(0, max(0.0, n - 20))
        picks.append({"file": f, "kind": "random", "a": a, "b": a + 20, "mark": None, "score": 0.0})
    rng.shuffle(picks)            # 나머지는 종류를 섞는다
    picks = prio + picks          # 우선 청취 N_PRIO개는 맨 앞에 (이것만 들어도 판정 가능)
    emit(picks)


def run_page_list(path, n_prio):
    """사람이 들을 클립을 목록(csv: file,t0,t1[,evidence])으로 직접 지정해 페이지를 만든다.
    앞 n_prio 개는 ★(먼저 들을 것)로 표시한다."""
    with open(path, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    picks = [{"file": r["file"], "kind": "priority" if i < n_prio else "shortlist",
              "a": float(r["t0"]), "b": float(r["t1"]), "mark": None, "score": 0.0}
             for i, r in enumerate(rows)]
    emit(picks)


def emit(picks):
    """클립 오디오/그림/페이지/zip 을 쓴다."""
    import shutil
    shutil.rmtree(PAGE, ignore_errors=True)       # 예전 클립이 남으면 번호가 어긋난다
    os.makedirs(os.path.join(PAGE, "audio"), exist_ok=True)
    os.makedirs(os.path.join(PAGE, "img"), exist_ok=True)
    items = []
    for k, p in enumerate(picks):
        y, _ = librosa.load(os.path.join(paths.RAW_NEG, p["file"]), sr=SR, mono=True)
        a, b = int(p["a"] * SR), min(len(y), int(p["b"] * SR))
        seg = y[a:b]
        if len(seg) < SR:
            continue
        name = f"c{k:03d}"
        sf.write(os.path.join(PAGE, "audio", name + ".flac"), seg / (np.max(np.abs(seg)) + 1e-9) * 0.95,
                 SR, format="FLAC", subtype="PCM_16")
        spectrogram_png(seg, os.path.join(PAGE, "img", name + ".png"), width=1000, height=160)
        items.append({"id": name, "file": p["file"], "kind": p["kind"], "t0": round(a / SR, 2),
                      "t1": round(b / SR, 2), "dur": round(len(seg) / SR, 2),
                      "mark": None if p["mark"] is None else
                      [round(p["mark"][0] - a / SR, 2), round(min(p["mark"][1], b / SR) - a / SR, 2)],
                      "score": round(p["score"], 2), "audio": f"audio/{name}.flac",
                      "img": f"img/{name}.png"})
    with open(os.path.join(PAGE, "items.json"), "w", encoding="utf-8") as fh:
        json.dump(items, fh, ensure_ascii=False)
    import hashlib
    key = hashlib.md5("|".join(f"{i['id']}:{i['file']}:{i['t0']}" for i in items).encode()).hexdigest()[:10]
    with open(os.path.join(PAGE, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(HTML.replace("__DATA__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/"))
                 .replace("__LABELS__", json.dumps(LABELS, ensure_ascii=False))
                 .replace("__KEY__", "manner_toilet_review_" + key)      # 페이지를 다시 만들면 저장 공간도 새로
                 .replace("__NPRIO__", str(sum(i["kind"] == "priority" for i in items))))
    zpath = os.path.join(SRC_DIR, "share", "toilet_review.zip")
    os.makedirs(os.path.dirname(zpath), exist_ok=True)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as zf:
        for root, _, fs in os.walk(PAGE):
            for f in fs:
                if f != "items.json":
                    full = os.path.join(root, f)
                    zf.write(full, os.path.join("toilet_review", os.path.relpath(full, PAGE)))
        zf.writestr("toilet_review/README.txt", "﻿" + README)
    kinds = collections.Counter(i["kind"] for i in items)
    names = {"priority": "★ 먼저 들을 것", "shortlist": "추가 확인", "onset": "시작음 후보",
             "steady": "긴 물소리 후보", "random": "무작위"}
    print(f"클립 {len(items)}개 (" + ", ".join(f"{names[k]} {n}" for k, n in kinds.items()) + "), "
          f"합 {sum(i['dur'] for i in items)/60:.1f}분 "
          f"(★만 {sum(i['dur'] for i in items if i['kind'] == 'priority')/60:.1f}분)")
    print(f"검토 페이지: {os.path.join(PAGE, 'index.html')}")
    print(f"공유용 zip : {zpath} ({os.path.getsize(zpath)/1048576:.0f} MB)")


README = """'화장실' 녹음 확인 안내
======================
설치할 것 없음. zip을 '압축 풀기' 한 뒤 index.html 을 크롬/엣지로 엽니다.

** 맨 앞의 ★ 표시 클립이 가장 중요합니다. 시간이 없으면 ★만 들어도 됩니다. **
나머지도 들으면 판단이 더 정확해집니다.

각 클립(12~20초)을 듣고, 들리는 것을 하나 고르세요.
  소변 있음      : 사람이 소변 보는 소리가 조금이라도 들림 (다른 소리와 섞여 있어도)
  물내림         : 변기 물 내리는 소리 / 물탱크 차는 소리
  수돗물/손씻기  : 세면대 물, 손 씻는 소리
  그 외 물소리   : 샤워, 비데, 물 떨어지는 소리 등
  물소리 없음    : 환풍기, 발소리, 말소리, 문소리 등만 들림
  모르겠음       : 판단이 안 됨
소변과 다른 물소리가 같이 들리면 '소변 있음'을 고르고 메모에 적어 주세요.
그림 위 노란 띠는 컴퓨터가 반응한 구간입니다 (없는 클립도 있습니다. 참고만).

진행 상황은 브라우저에 자동 저장됩니다. 다 끝나면 [CSV 저장] ->
다운로드 폴더의 toilet_review.csv 를 보내 주세요.
"""

HTML = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>화장실 녹음 확인</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
body{margin:0;background:#f6f7f9;color:#1f2937;font:14px/1.5 "Malgun Gothic",system-ui,sans-serif}
header{position:sticky;top:0;z-index:5;background:#111827;color:#fff;padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header h1{font-size:16px;margin:0}button{font:inherit;border:0;border-radius:6px;padding:6px 10px;cursor:pointer}
.primary{background:#2563eb;color:#fff}.help{max-width:1100px;margin:12px auto;padding:0 16px;color:#6b7280}
main{max-width:1100px;margin:0 auto;padding:0 16px 80px}
.card{background:#fff;border:1px solid #e5e7eb;border-radius:10px;margin:12px 0;padding:12px}
.card.done{border-left:6px solid #16a34a}.t{font-weight:700}
.spec{position:relative;margin:6px 0;background:#000;border-radius:6px;overflow:hidden;cursor:crosshair}
.spec img{display:block;width:100%;height:130px;object-fit:fill}
.mark{position:absolute;top:0;height:100%;background:rgba(250,204,21,.25);border-left:2px solid #facc15;border-right:2px solid #facc15;pointer-events:none}
.ph{position:absolute;top:0;bottom:0;width:2px;background:#22d3ee;pointer-events:none}
audio{width:100%;height:34px}.opts{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
.opts label{border:1px solid #d1d5db;border-radius:6px;padding:4px 10px;cursor:pointer;background:#fff}
.opts input{display:none}.opts label.on{background:#2563eb;color:#fff;border-color:#2563eb}
input.note{width:100%;margin-top:6px;font:inherit;padding:4px}.hidden{display:none}
</style></head><body>
<header><h1>화장실 녹음 확인</h1><span id="prog"></span>
<button id="todo">남은 것만 보기</button><button class="primary" id="exp">CSV 저장</button></header>
<div class="help"><b>맨 앞 __NPRIO__개(★)가 가장 중요합니다.</b> 나머지도 들으면 판단이 더 정확해집니다.<br>
각 클립을 듣고 <b>들리는 것</b>을 하나 고르세요. 그림을 클릭하면 그 위치부터 재생됩니다.
노란 띠는 컴퓨터가 반응한 구간입니다 (참고만). 사람이 소변 보는 소리가 조금이라도 들리면 <b>소변 있음</b>.
진행 상황은 자동 저장되고, 끝나면 <b>[CSV 저장]</b> 으로 받은 toilet_review.csv 를 보내 주세요.</div>
<main id="list"></main><script>
const DATA=__DATA__, LABELS=__LABELS__, KEY="__KEY__";
let st={};try{st=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify(st))}catch(e){}prog()}
function prog(){const n=DATA.filter(d=>st[d.id]&&st[d.id].label).length;document.getElementById("prog").textContent=`${n} / ${DATA.length} 완료`}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}
const L=document.getElementById("list");
DATA.forEach((d,i)=>{const c=document.createElement("section");c.className="card";c.dataset.id=d.id;
 const cur=st[d.id]||{};
 c.innerHTML=`<div class="t">#${i+1}${d.kind==="priority"?" ★ 먼저 들을 것":""}</div><audio preload="none" controls src="${d.audio}"></audio>
 <div class="spec"><img loading="lazy" src="${d.img}" alt="">${d.mark?`<div class="mark" style="left:${d.mark[0]/d.dur*100}%;width:${(d.mark[1]-d.mark[0])/d.dur*100}%"></div>`:""}<div class="ph" style="left:0"></div></div>
 <div class="opts">${LABELS.map(([k,t])=>`<label class="${cur.label===k?"on":""}"><input type="radio" name="${d.id}" value="${k}">${t}</label>`).join("")}</div>
 <input class="note" placeholder="메모 (선택)" value="${esc(cur.note||"")}">`;
 if(cur.label)c.classList.add("done");
 const au=c.querySelector("audio"),sp=c.querySelector(".spec"),ph=c.querySelector(".ph");
 function tick(){ph.style.left=(au.currentTime/d.dur*100)+"%";if(!au.paused)requestAnimationFrame(tick)}
 au.addEventListener("play",()=>{document.querySelectorAll("audio").forEach(a=>{if(a!==au)a.pause()});tick()});
 sp.addEventListener("click",e=>{const r=sp.getBoundingClientRect();au.currentTime=Math.max(0,Math.min(d.dur,(e.clientX-r.left)/r.width*d.dur));au.play()});
 c.querySelectorAll(".opts input").forEach(inp=>inp.onchange=()=>{st[d.id]=Object.assign(st[d.id]||{},{label:inp.value});
  c.querySelectorAll(".opts label").forEach(l=>l.classList.toggle("on",l.querySelector("input").checked));c.classList.add("done");save()});
 c.querySelector(".note").onchange=e=>{st[d.id]=Object.assign(st[d.id]||{},{note:e.target.value});save()};
 L.appendChild(c)});
let only=false;document.getElementById("todo").onclick=e=>{only=!only;e.target.textContent=only?"전체 보기":"남은 것만 보기";
 document.querySelectorAll(".card").forEach(c=>c.classList.toggle("hidden",only&&!!(st[c.dataset.id]&&st[c.dataset.id].label)))};
function q(v){v=String(v??"");return /[",\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v}
document.getElementById("exp").onclick=()=>{const rows=["id,file,kind,t0,t1,score,label,note"];
 DATA.forEach(d=>{const s=st[d.id]||{};rows.push([d.id,d.file,d.kind,d.t0,d.t1,d.score,s.label||"",s.note||""].map(q).join(","))});
 const b=new Blob(["﻿"+rows.join("\r\n")],{type:"text/csv"}),a=document.createElement("a");
 a.href=URL.createObjectURL(b);a.download="toilet_review.csv";a.click()};
prog();
</script></body></html>
"""


# ---------------------------------------------------------------- 요약
def run_summary(path, write_exclude):
    with open(path, encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh)]
    done = [r for r in rows if r["label"]]
    names = dict(LABELS)
    print(f"클립 {len(rows)}개 중 {len(done)}개 표시됨\n")
    print(f"{'고른 방법':14s}{'표시':>5s}" + "".join(f"{names[k]:>12s}" for k, _ in LABELS))
    for kind, lab in (("priority", "우선 청취"), ("onset", "시작음 후보"), ("steady", "긴 물소리 후보"),
                      ("random", "무작위 20초")):
        rs = [r for r in done if r["kind"] == kind]
        c = collections.Counter(r["label"] for r in rs)
        print(f"{lab:14s}{len(rs):5d}" + "".join(f"{c[k]:12d}" for k, _ in LABELS))
    pr = [r for r in done if r["kind"] == "priority"]
    n_pr_all = sum(r["kind"] == "priority" for r in rows)
    if pr and len(pr) == n_pr_all:
        n_u = sum(r["label"] == "urine" for r in pr)
        print()
        if n_u == 0:
            print(f"판정: 우선 청취 {len(pr)}개에 소변이 없음 -> 소변이 섞인 화장실 녹음은 많아야 몇 개"
                  " (약 1% 이하, 가정에 따라 2배까지). 화장실 녹음을 음성으로 계속 써도 된다.")
        else:
            print(f"판정: 우선 청취 {len(pr)}개 중 {n_u}개에서 소변이 들림 -> 화장실 녹음에 소변이 꽤 섞여 있다."
                  "\n      들은 파일만 빼는 것으로는 부족하다 (나머지 수백 개는 그대로 음성으로 남는다)."
                  "\n      train_urine.py --drop-cat 화장실 로 다시 학습하고, 화장실 녹음은 평가 전용으로 두는 것을 권한다.")
    elif n_pr_all:
        print(f"\n우선 청취 {n_pr_all}개 중 {len(pr)}개만 표시됨. 전부 표시해야 판정할 수 있다.")
    rnd = [r for r in done if r["kind"] == "random" and r["label"] != "unsure"]
    if rnd:
        p = np.mean([r["label"] == "urine" for r in rnd])
        print(f"\n무작위 20초 중 소변이 들린 비율 {p*100:.0f}% ({len(rnd)}개 기준) "
              "-> 화장실 녹음 전체의 오염 정도에 대한 추정")
    ur = sorted({r["file"] for r in done if r["label"] == "urine"})
    print(f"소변이 들린 원본 파일 {len(ur)}개: {ur}")
    if not write_exclude:
        return
    # 제외 목록 갱신: [확정] = 들어서 소변으로 확인된 파일, [격리] = 아직 안 들은 의심 파일.
    # 격리 파일을 들어서 소변이 아니면 음성으로 되돌린다 (목록에서 뺀다).
    conf, quar, sec = set(), set(), None
    if os.path.exists(EXCLUDE_FILE):
        with open(EXCLUDE_FILE, encoding="utf-8") as fh:
            for ln in fh:
                ln = ln.strip()
                if ln.startswith("#"):
                    sec = "conf" if "[확정]" in ln else "quar" if "[격리]" in ln else sec
                elif ln:
                    (quar if sec == "quar" else conf).add(ln)
    heard = {r["file"]: r["label"] for r in done}
    released = sorted(f for f in quar if heard.get(f) not in (None, "urine", "unsure"))
    conf |= set(ur)
    quar = {f for f in quar if f not in conf and f not in released}
    with open(EXCLUDE_FILE, "w", encoding="utf-8") as fh:
        fh.write("# 소변 모델의 '음성'으로 쓰지 않을 not_fart 원본 파일 (check_toilet.py --write-exclude 가 갱신)\n"
                 "# 바꾼 뒤에는 build_urine.py --build 를 다시 실행해야 한다.\n#\n"
                 "# [확정] 사람이 듣고 소변으로 확인\n")
        fh.writelines(f + "\n" for f in sorted(conf))
        fh.write("#\n# [격리] 아직 아무도 듣지 않은 의심 파일 (양성으로 쓰지 말 것)\n")
        fh.writelines(f + "\n" for f in sorted(quar))
    print(f"제외 목록 갱신: 확정 {len(conf)}개, 격리 유지 {len(quar)}개, "
          f"음성으로 되돌림 {len(released)}개 {released}")
    print("이어서 build_urine.py --build 와 train_urine.py 를 다시 실행하세요.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--onset-model")
    ap.add_argument("--steady-model")
    ap.add_argument("--page", action="store_true")
    ap.add_argument("--page-list", metavar="CSV", help="들을 클립을 직접 지정한 목록(file,t0,t1)으로 페이지 생성")
    ap.add_argument("--n-prio", type=int, default=6, help="--page-list 에서 ★로 표시할 앞쪽 클립 수")
    ap.add_argument("--summary")
    ap.add_argument("--write-exclude", action="store_true")
    a = ap.parse_args()
    if a.scan:
        if not (a.onset_model and a.steady_model):
            sys.exit("--scan 에는 --onset-model 과 --steady-model 이 필요합니다.")
        run_scan(a.onset_model, a.steady_model)
    elif a.page_list:
        run_page_list(a.page_list, a.n_prio)
    elif a.page:
        run_page()
    elif a.summary:
        run_summary(a.summary, a.write_exclude)
    else:
        print(__doc__)
