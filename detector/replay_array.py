"""
어레이 녹음 재생 분석 (오프라인)
================================
[왜] 림에 붙인 어레이로 받은 녹음 하나를 놓고 아래 질문에 답하려는 도구다.
       - 분류기에 채널 1개를 넣는 것과 빔을 넣는 것 중 어느 쪽이 나은가
       - 존 지표(ratio)의 임계값을 얼마로 잡아야 변기 안 소리와 세면대 소리가 갈리는가
       - 어떤 소리가 마이크에서 몇 dBFS 로 들어오는가
     계산은 전부 runtime.py 를 쓴다. 실시간(live_demo.py)과 같은 창, 같은 특징, 같은 게이트다.
     live_demo.py --wav FILE --headless --fast, stream_eval.py --wav-dir 와 같은 hop 격자(runtime.hop_windows:
     창 끝 1.0초, 1.5초, ...)와 같은 이득 보정(runtime.apply_gain_cal)을 쓰므로 설정된 입력의 로짓과 게이트
     결과는 그쪽 출력과 같다. (live_demo 는 파일이 끝난 뒤에도 세션이 닫힐 때까지 '입력 없음' hop 을 더 돌고,
     여기서는 녹음 안에 온전히 들어가는 창까지만 본다. 1초보다 짧은 녹음은 앞을 0 으로 채운 창 하나로 본다.)

[hop 마다 계산하는 것]  (hop = 설정의 hop_s, 창 = 스트림 샘플레이트로 1.000초)
     - 채널별 레벨 (dBFS), 직류 오프셋, 60Hz / 120Hz 험의 크기
     - 분류기 입력 후보마다(ch0..ch3, loudest, mean, beam) 검출기별 로짓
     - 존 지표: 창 안 프레임(약 39ms)들의 ratio 중앙값과 통과 비율
     - 후보마다 제품 게이트 상태 (화면에는 설정된 입력의 것을 찍는다)

[요약]
     - 채널별 레벨 분포, 직류와 험이 창 RMS 에 비해 얼마나 큰가
       (분류기는 직류도 험도 빼지 않는다. 창 RMS 대비 직류 -40dB, 120Hz 험 -20dB 를 넘으면 소변 검출이
       떨어진다: runtime.to_model_window 머리말. 첫 림 녹음에서 이 줄부터 볼 것)
     - 후보마다: 검출기별 로짓 중앙값, 임계값을 넘은 창의 비율, 게이트가 켜진 횟수와 시간
     - 존 ratio 분포와 임계값별 통과 비율
     --seg 이름:시작-끝 을 주면 구간별로 따로 낸다 (예: 변기 안 소변 구간과 세면대 구간을 한 녹음에서 비교).

주의: firmware/tools/capture.py 는 --rate 로 준 값(기본 48000)을 WAV 헤더에 그대로 적는다.
      이 보드의 실제 샘플레이트는 52,082Hz (RAW_DECIMATION=3 이면 17,360.7Hz) 이므로,
      헤더가 다르면 --rate 로 바로잡아야 한다. 파일에서는 샘플레이트를 잴 방법이 없다.

사용법 (detector 폴더에서):
    python replay_array.py rec.wav
    python replay_array.py rec.wav --rate 52082 --csv rec_hops.csv
    python replay_array.py rec.wav --seg 변기:3-15 --seg 세면대:23-33 --no-hops
"""

import os
import csv
import math
import argparse

from live_demo import NCH, file_rate_notes, ko     # numpy 임포트 전에: BLAS 스레드 수 고정(환경변수) 부작용 포함

import numpy as np
import soundfile as sf

import runtime as R

RATIO_GRID = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)          # 통과 비율을 보여 줄 ratio 임계값들
WIN_S = R.WIN / R.SR                                         # 판정 창 길이 (1.000초)
HUM_HZ = (60.0, 120.0)                                       # 전원 험(60Hz)과 그 2배음. array_config.json 은 120Hz 가 크다고 적는다
DC_WARN_DB, HUM_WARN_DB = -40.0, -20.0                       # 창 RMS 대비 이 값을 넘으면 소변 검출이 떨어지기 시작한다


def parse_seg(s):
    try:
        name, span = s.rsplit(":", 1)
        t0, t1 = (float(v) for v in span.split("-"))
        if not name or not t1 > t0 >= 0:
            raise ValueError
        return name, t0, t1
    except ValueError:
        raise argparse.ArgumentTypeError("'이름:시작초-끝초' 꼴이어야 합니다 (예: 변기:3-15)")


def db(x):
    return 20.0 * math.log10(math.sqrt(float(np.mean(np.asarray(x, dtype=np.float64) ** 2))) + 1e-12)


def dc_hum(x, fs):
    """1채널 창 -> (교류 RMS dBFS, 직류 dBFS, [험 주파수별 RMS dBFS]).
    험은 그 주파수의 sin/cos 에 사영해 잰다 (창이 1초라서 1Hz 폭의 성분이다)."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return -240.0, -240.0, [-240.0] * len(HUM_HZ)
    m = float(x.mean())
    ac = x - m
    t = np.arange(len(x)) / float(fs)
    hum = []
    for f in HUM_HZ:
        a = 2.0 * float(np.mean(ac * np.cos(2 * np.pi * f * t)))
        b = 2.0 * float(np.mean(ac * np.sin(2 * np.pi * f * t)))
        hum.append(20.0 * math.log10(math.hypot(a, b) / math.sqrt(2.0) + 1e-12))
    return db(ac), 20.0 * math.log10(abs(m) + 1e-12), hum


def variants_for(nch):
    """분류기 입력 후보. 모노 파일이면 ch0 하나뿐이다."""
    if nch == 1:
        return ["ch0"]
    return [f"ch{i}" for i in range(nch)] + ["loudest", "mean", "beam"]


def analyse(sig, fs, cfg, dets, mics, progress=True, zone=None):
    """sig (채널, 샘플) -> hop 별 결과 dict.  zone: 존 (runtime.make_zone). None 이면 예전 림 배치의 값.
      t                 (hop,)        창 끝 시각
      level_db          (hop, 채널)
      ac_db / dc_db     (hop, 채널)   직류를 뺀 RMS / 직류 오프셋 (dBFS)
      hum_db            (hop, 채널, 험 주파수)   60Hz / 120Hz 성분의 RMS (dBFS)
      valid[v]          (hop,) bool   그 후보의 창이 무음이 아니었는가
      logit[v][검출기]  (hop,)        무음이면 NaN
      loud_ch           (hop,)        loudest 가 고른 채널
      zone_med / zone_pass / zone_n   (hop,)   존 요약 (모노이거나 무음 창이면 NaN/0)
      frames            (N, 2)        겹치지 않게 모은 존 프레임의 (시각, ratio). 무음 창은 뺀다
      gate[v]           {on, opened_now, opened_by, hits{검출기}, session_level_db, zone_blocked}
    """
    nch, n = sig.shape
    hop_s = float(cfg.hop_s)
    wins = R.hop_windows(n, fs, hop_s)       # live_demo / stream_eval --wav-dir 와 같은 창
    ts = [w[0] for w in wins]
    nh = len(ts)
    names = [d.name for d in dets]
    vs = variants_for(nch)
    out = {"t": np.array(ts), "level_db": np.full((nh, nch), np.nan), "names": names, "variants": vs,
           "ac_db": np.full((nh, nch), np.nan), "dc_db": np.full((nh, nch), np.nan),
           "hum_db": np.full((nh, nch, len(HUM_HZ)), np.nan),
           "valid": {v: np.zeros(nh, bool) for v in vs},
           "logit": {v: {m: np.full(nh, np.nan) for m in names} for v in vs},
           "level": {v: np.full(nh, np.nan) for v in vs},
           "loud_ch": np.full(nh, -1, int),
           "zone_med": np.full(nh, np.nan), "zone_pass": np.full(nh, np.nan), "zone_n": np.zeros(nh, int),
           "gate": {v: {"on": np.zeros(nh, bool), "opened_now": np.zeros(nh, bool),
                        "opened_by": np.full(nh, "", dtype=object),
                        "hits": {m: np.zeros(nh, bool) for m in names},
                        "session_level_db": np.full(nh, np.nan), "zone_blocked": np.zeros(nh, bool)}
                    for v in vs}}
    gates = {v: R.ProductGate(cfg, dets) for v in vs}
    frames = []
    for i, (t, a0, e) in enumerate(wins):
        w = sig[:, a0:e]
        out["level_db"][i] = [db(c) for c in w]
        for c in range(nch):
            out["ac_db"][i, c], out["dc_db"][i, c], out["hum_db"][i, c] = dc_hum(w[c], fs)

        def score_of(x):
            y16, valid, lvl = R.to_model_window(x, fs)
            return (R.score(dets, R.features(y16)) if valid else None), valid, lvl

        per = {}
        for c in range(nch):
            per[f"ch{c}"] = score_of(w[c])
        if nch > 1:
            _, idx = R.select_channel(w, fs, "loudest", mics, return_index=True)
            out["loud_ch"][i] = idx
            per["loudest"] = per[f"ch{idx}"]                 # 같은 채널이므로 다시 계산하지 않는다
            per["mean"] = score_of(R.select_channel(w, fs, "mean", mics))
            per["beam"] = score_of(R.select_channel(w, fs, "beam", mics))
        else:
            out["loud_ch"][i] = 0

        zone_ok = None
        if nch == len(mics):
            zm = R.zone_metrics(w, fs, mics, zone)
            zs = R.zone_summary(zm, cfg.zone.ratio_thr)
            if zs["n_frames"] > 0:
                zone_ok = zs["pass_frac"] >= cfg.zone.min_frac          # DecisionEngine.step_audio 와 같은 판정
            # 표와 분포에는 무음이 아닌 창만 넣는다 (무음 창의 ratio 는 마이크 잡음의 방향일 뿐이다)
            if zs["n_frames"] > 0 and per["loudest"][1]:
                out["zone_n"][i] = zs["n_frames"]
                out["zone_med"][i], out["zone_pass"][i] = zs["median_ratio"], zs["pass_frac"]
                # 창이 절반씩 겹치므로, 분포를 낼 때는 창마다 '새로 들어온 뒤쪽 hop' 의 프레임만 모은다
                t_frame = a0 / fs + zm["frame_t"]
                keep = np.ones(len(t_frame), bool) if i == 0 else (zm["frame_t"] >= WIN_S - hop_s)
                frames.extend(zip(t_frame[keep], zm["ratio"][keep]))

        for v in vs:
            logits, valid, lvl = per[v]
            out["valid"][v][i], out["level"][v][i] = valid, lvl
            if logits is not None:
                for m in names:
                    out["logit"][v][m][i] = logits[m]
            d = gates[v].step(t, logits, lvl, zone_ok)
            g = out["gate"][v]
            g["on"][i], g["opened_now"][i], g["zone_blocked"][i] = d.on, d.opened_now, d.zone_blocked
            g["opened_by"][i] = d.opened_by or ""
            if d.session_level_db is not None:
                g["session_level_db"][i] = d.session_level_db
            for m in names:
                g["hits"][m][i] = d.hits[m]
        if progress and (i + 1) % 200 == 0:
            print(f"  ... {i + 1}/{nh} hop", flush=True)
    out["frames"] = np.array(frames, dtype=float).reshape(-1, 2)
    return out


# ---------------------------------------------------------------- 출력
def print_hops(res, cfg, dets):
    names, vs = res["names"], res["variants"]
    nch = res["level_db"].shape[1]
    conf = cfg.classifier_input            # main 이 입력의 채널 수에 맞는 값으로 정해 둔다
    head = f"{'t(초)':>6s} |" + "".join(f"{'ch' + str(c):>6s}" for c in range(nch)) + " dBFS |"
    for m in names:
        head += f" {ko(m)} 로짓:" + "".join(f"{v[:5]:>6s}" for v in vs) + " |"
    head += f" 존 ratio 통과 | 게이트({conf})"
    for i, t in enumerate(res["t"]):
        if i % 40 == 0:
            print(head)
        line = f"{t:6.1f} |" + "".join(f"{x:6.1f}" for x in res["level_db"][i]) + "      |"
        for m in names:
            cells = ""
            for v in vs:
                z = res["logit"][v][m][i]
                cells += f"{'--':>6s}" if math.isnan(z) else f"{z:6.1f}"
            line += " " * (len(ko(m)) * 2 + 7) + cells + " |"
        if res["zone_n"][i] > 0:
            line += f"    {res['zone_med'][i]:.2f} {res['zone_pass'][i] * 100:4.0f}% |"
        else:
            line += f"{'--':>8s}{'':6s}|"
        g = res["gate"][conf]
        line += (f" 켜짐({ko(g['opened_by'][i])})" if g["on"][i] else " 꺼짐")
        if g["zone_blocked"][i]:
            line += " 존이 막음"
        print(line)


def _q(a, qs):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return [float("nan")] * len(qs) if len(a) == 0 else [float(x) for x in np.quantile(a, qs)]


def print_summary(res, cfg, dets, segs, hop_s):
    names, vs = res["names"], res["variants"]
    t = res["t"]
    nh, nch = res["level_db"].shape
    thr = {d.name: d.thr_logit for d in dets}
    conf = cfg.classifier_input
    scopes = [("전체", 0.0, float("inf"))] + list(segs)

    def in_scope(t0, t1):                    # 1초 창이 구간 안에 온전히 들어가는 hop
        return (t - WIN_S >= t0 - 1e-9) & (t <= t1 + 1e-9)

    print("=" * 110)
    print(f"요약: hop {nh}개 ({hop_s:g}초 간격, 창 {WIN_S:g}초)."
          + ("" if not segs else "  구간 = 1초 창이 그 안에 온전히 들어가는 hop 만 센다"))
    print("=" * 110)

    # ---- 레벨
    print("[1] 마이크에서의 레벨 (1초 창 RMS, dBFS). 무음 창(가장 큰 채널이 -80dBFS 미만)은 뺀다")
    print(f"  {'구간':<14s}{'창 수':>6s}  " + "".join(f"{'ch' + str(c) + ' 중앙/90%/최대':>24s}" for c in range(nch)))
    for name, t0, t1 in scopes:
        m = in_scope(t0, t1) & (np.nanmax(res["level_db"], axis=1) >= 20 * math.log10(R.SILENCE_RMS))
        row = f"  {name:<14s}{int(m.sum()):>6d}  "
        for c in range(nch):
            q = _q(res["level_db"][m, c], [0.5, 0.9, 1.0])
            row += f"{q[0]:10.1f} /{q[1]:6.1f} /{q[2]:6.1f}" if m.any() else f"{'--':>24s}"
        print(row)
    if nch > 1:
        cnt = np.bincount(res["loud_ch"][res["loud_ch"] >= 0], minlength=nch)
        print("  가장 큰 채널로 뽑힌 횟수: " + ", ".join(f"ch{c} {cnt[c]}" for c in range(nch)))
    # 직류와 험: 분류기는 빼지 않는다. 창 RMS 에 비해 크면 검출이 떨어진다
    hz = " / ".join(f"{f:g}Hz" for f in HUM_HZ)
    print(f"  직류 / {hz} 험: 그 창의 교류 RMS 대비 dB, 중앙값 (괄호 = dBFS 중앙값). 무음 창은 뺀다. "
          f"직류 {DC_WARN_DB:g}dB, 120Hz 험 {HUM_WARN_DB:g}dB 를 넘으면 '!'")
    print(f"  {'구간':<14s}  " + "".join(f"{'ch' + str(c):>38s}" for c in range(nch)))
    warn = False
    for name, t0, t1 in scopes:
        m = in_scope(t0, t1) & (np.nanmax(res["level_db"], axis=1) >= 20 * math.log10(R.SILENCE_RMS))
        row = f"  {name:<14s}  "
        for c in range(nch):
            if not m.any():
                row += f"{'--':>38s}"
                continue
            dc_rel = float(np.median(res["dc_db"][m, c] - res["ac_db"][m, c]))
            hum_rel = [float(np.median(res["hum_db"][m, c, j] - res["ac_db"][m, c])) for j in range(len(HUM_HZ))]
            bad = dc_rel > DC_WARN_DB or hum_rel[HUM_HZ.index(120.0)] > HUM_WARN_DB
            warn |= bad
            cell = (f"{dc_rel:.0f} / " + " / ".join(f"{h:.0f}" for h in hum_rel)
                    + f" ({np.median(res['dc_db'][m, c]):.0f} / "
                    + " / ".join(f"{np.median(res['hum_db'][m, c, j]):.0f}" for j in range(len(HUM_HZ))) + ")"
                    + ("!" if bad else ""))
            row += f"{cell:>38s}"
        print(row)
    if warn:
        print("  [주의] '!' 가 붙은 채널/구간은 직류나 험이 분류기에 영향을 줄 크기다 (얹어 본 시험: 직류 -40dB 에서 소변 검출 "
              "83 -> 78%, 120Hz 험 -20dB 에서 83 -> 66%). 펌웨어/배선을 먼저 확인할 것.")

    # ---- 분류기 입력 후보
    print()
    print("[2] 분류기 입력 후보별 검출 (로짓 중앙값 / 임계값을 넘은 창의 비율). "
          + ", ".join(f"{ko(m)} 임계 로짓 {thr[m]:+.2f}" for m in names))
    for name, t0, t1 in scopes:
        m = in_scope(t0, t1)
        print(f"  <{name}> 창 {int(m.sum())}개")
        print(f"    {'입력':<9s}{'무음 아님':>9s}" + "".join(f"{ko(k) + ' 로짓중앙':>15s}{ko(k) + ' 초과':>11s}" for k in names))
        for v in vs:
            ok = m & res["valid"][v]
            row = f"    {v:<9s}{int(ok.sum()):>9d}"
            for k in names:
                z = res["logit"][v][k]
                med = _q(z[ok], [0.5])[0]
                share = float(np.mean(np.nan_to_num(z[m], nan=-np.inf) >= thr[k]) * 100) if m.any() else float("nan")
                row += f"{med:15.2f}{share:10.1f}%"
            print(row + ("   <- 설정된 입력" if v == conf else ""))

    # ---- 게이트
    print()
    print(f"[3] 제품 게이트 (유지 {cfg.hangover_s:g}초, 최소 세션 {cfg.min_session_s:g}초, "
          f"존 게이트 {'켬' if cfg.zone.enabled else '끔'}). 녹음 전체 {nh * hop_s:.1f}초 기준")
    print(f"    {'입력':<9s}{'켜진 횟수':>9s}{'켜진 시간':>11s}{'비율':>8s}   세션 (시작~끝, 연 검출기)")
    for v in vs:
        g = res["gate"][v]
        on = g["on"]
        starts = np.flatnonzero(on & ~np.r_[False, on[:-1]])
        sess = []
        for s in starts:
            e = s
            while e + 1 < nh and on[e + 1]:
                e += 1
            end = f"{t[e] + hop_s:.1f}" if e + 1 < nh else "끝"
            sess.append(f"{t[s]:.1f}~{end}({ko(g['opened_by'][s])})")
        print(f"    {v:<9s}{len(starts):>9d}{on.sum() * hop_s:>10.1f}s{on.mean() * 100 if nh else 0:>7.1f}%   "
              + " ".join(sess) + ("   <- 설정된 입력" if v == conf else ""))
        if cfg.zone.enabled and g["zone_blocked"].any():
            print(f"    {'':<9s} 존 게이트가 세션 열기를 막은 hop: {int(g['zone_blocked'].sum())}")

    # ---- 존
    fr = res["frames"]
    if len(fr):
        print()
        print(f"[4] 존 ratio (프레임 약 39ms 단위. 1 에 가까울수록 '가장 센 도달 방향이 존 안'). "
              f"설정 임계 {cfg.zone.ratio_thr:g}, 1초 창에서 {cfg.zone.min_frac:.0%} 이상 통과해야 연다")
        print(f"  {'구간':<14s}{'프레임':>7s}{'5%':>7s}{'25%':>7s}{'중앙':>7s}{'75%':>7s}{'95%':>7s}  |  ratio >= "
              + "".join(f"{x:>6.2f}" for x in RATIO_GRID) + "  | 1초 창 통과")
        for name, t0, t1 in scopes:
            fm = (fr[:, 0] >= t0) & (fr[:, 0] <= t1)
            r = fr[fm, 1]
            hm = in_scope(t0, t1) & (res["zone_n"] > 0)
            if len(r) == 0:
                print(f"  {name:<14s}{0:>7d}   (쓸 프레임 없음)")
                continue
            q = _q(r, [0.05, 0.25, 0.5, 0.75, 0.95])
            passes = "".join(f"{np.mean(r >= x) * 100:5.0f}%" for x in RATIO_GRID)
            win_pass = np.mean(res["zone_pass"][hm] >= cfg.zone.min_frac) * 100 if hm.any() else float("nan")
            print(f"  {name:<14s}{len(r):>7d}" + "".join(f"{x:7.2f}" for x in q)
                  + f"  |            {passes}  | {win_pass:5.0f}% ({int(hm.sum())}창)")
        print("  (무음 창은 빼고, 남은 창에서도 그 창의 가장 큰 프레임보다 25dB 넘게 조용한 프레임은 뺀다.)")
    else:
        print()
        print("[4] 존 ratio: 4채널 어레이 녹음이 아니라 계산하지 않았습니다.")


def write_csv(path, res, cfg):
    names, vs = res["names"], res["variants"]
    nch = res["level_db"].shape[1]
    conf = cfg.classifier_input
    head = ["t_s"] + [f"level_ch{c}_db" for c in range(nch)] + ["loudest_ch"]
    for v in vs:
        head += [f"{v}_valid"] + [f"{v}_{m}_logit" for m in names]
    head += ["zone_ratio_median", "zone_pass_frac", "zone_n_frames"]
    head += [f"gate_{v}_on" for v in vs]
    head += ["gate_input", "gate_on", "gate_opened_by", "gate_session_level_db", "gate_zone_blocked"]
    head += [f"gate_hit_{m}" for m in names]

    def num(x, fmt="{:.4f}"):
        return "" if (isinstance(x, float) and math.isnan(x)) else fmt.format(x)

    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(head)
        for i, t in enumerate(res["t"]):
            row = [f"{t:.3f}"] + [num(float(x), "{:.2f}") for x in res["level_db"][i]] + [int(res["loud_ch"][i])]
            for v in vs:
                row += [int(res["valid"][v][i])] + [num(float(res["logit"][v][m][i])) for m in names]
            row += [num(float(res["zone_med"][i])), num(float(res["zone_pass"][i])), int(res["zone_n"][i])]
            row += [int(res["gate"][v]["on"][i]) for v in vs]
            g = res["gate"][conf]
            row += [conf, int(g["on"][i]), g["opened_by"][i], num(float(g["session_level_db"][i]), "{:.2f}"),
                    int(g["zone_blocked"][i])]
            row += [int(g["hits"][m][i]) for m in names]
            w.writerow(row)


def main(argv=None):
    ap = argparse.ArgumentParser(description="어레이 녹음 한 개를 제품 판정 경로(runtime.py)로 훑어 분석한다")
    ap.add_argument("wav", help="녹음 파일 (4채널 어레이 녹음. 모노도 되지만 채널 비교와 존 지표는 없다)")
    ap.add_argument("--rate", type=float, default=None, help="헤더의 샘플레이트 대신 쓸 값 (Hz)")
    ap.add_argument("--csv", default=None, metavar="OUT.csv", help="hop 별 결과를 CSV 로 저장")
    ap.add_argument("--config", default=None, metavar="PATH", help="게이트 설정 파일 (기본 product_gate.json)")
    ap.add_argument("--seg", action="append", type=parse_seg, default=[], metavar="이름:시작-끝",
                    help="요약을 따로 낼 구간(초). 여러 번 줄 수 있다 (예: --seg 변기:3-15 --seg 세면대:23-33)")
    ap.add_argument("--no-gain-cal", action="store_true", help="이득 보정 끄기")
    ap.add_argument("--no-hops", action="store_true", help="hop 별 표를 찍지 않고 요약만 낸다")
    a = ap.parse_args(argv)

    try:
        cfg = R.load_config(a.config)
        arr = R.load_array_config()
        dets = R.load_detectors(cfg)
    except (R.ConfigError, OSError, KeyError, ValueError) as e:
        print(f"설정 오류: {e}")
        return 2
    try:
        x, header_fs = sf.read(a.wav, dtype="float32", always_2d=True)
    except Exception as e:
        print(f"녹음을 읽을 수 없습니다: {e}")
        return 2
    nch = x.shape[1]
    if nch not in (1, NCH):
        print(f"{a.wav}: 채널이 {nch}개입니다. 모노(1채널) 또는 어레이 녹음({NCH}채널)만 됩니다")
        return 2
    fs = float(a.rate) if a.rate else float(header_fs)
    if not fs > 0:
        print(f"샘플레이트가 이상합니다: {fs}")
        return 2
    sig = np.ascontiguousarray(x.T)
    # --no-gain-cal 은 감도 보정만 끈다. 극성(뒤집힌 채널)은 존 지표에 꼭 필요하므로 그대로 건다 (live_demo 와 같다)
    sig, gain_on = R.apply_gain_cal(sig, arr["polarity"].astype(np.float32) if a.no_gain_cal else arr["gains"])
    gain_on = gain_on and not a.no_gain_cal                      # 4채널에만 걸린다

    print(f"녹음: {os.path.basename(a.wav)}  {nch}채널, {sig.shape[1] / fs:.1f}초")
    for line in file_rate_notes(fs, float(header_fs), arr["fs"], nch):
        print(line)
    print(f"  이득 보정 {'켬 (array_config.json 의 gain_calibration_db)' if gain_on else '끔'}"
          + ("" if nch == NCH else "  모노 입력: 채널 비교와 존 지표는 없습니다"))
    # 설정의 분류기 입력이 이 녹음의 채널 수에 맞는가 (live_demo 와 같은 처리: 모노는 ch0, 그 밖에는 오류)
    if nch == 1 and cfg.classifier_input not in ("loudest", "ch0"):
        print(f"  분류기 입력 '{cfg.classifier_input}' 는 모노에서 쓸 수 없어 ch0 으로 봅니다.")
    if nch == 1:
        cfg = cfg.replace(classifier_input="ch0")
    try:
        R.check_channel_mode(cfg.classifier_input, nch)
    except R.ConfigError as e:
        print(f"설정 오류: {e}")
        return 2
    print(R.describe(cfg, dets))
    if sig.shape[1] == 0:
        print("빈 녹음입니다.")
        return 1
    if sig.shape[1] < int(round(fs)):
        print("  녹음이 1초보다 짧습니다: 앞을 0 으로 채운 창 하나로 판정합니다 (live_demo / stream_eval --wav-dir 와 같은 규칙).")

    zone = arr["zone"]
    print(f"  배치: 한 변 {float(np.linalg.norm(arr['mics'][1] - arr['mics'][0])):.2f}m, "
          f"존 중심 ({zone['center'][0] * 100:+.0f}, {zone['center'][1] * 100:+.0f})cm ±{zone['half'] * 100:.0f}cm "
          "(array_config.json)")
    res = analyse(sig, fs, cfg, dets, arr["mics"], zone=zone)
    if not a.no_hops:
        print()
        print_hops(res, cfg, dets)
    print()
    print_summary(res, cfg, dets, a.seg, float(cfg.hop_s))
    if a.csv:
        write_csv(a.csv, res, cfg)
        print(f"\nhop 별 결과 저장: {a.csv}  ({len(res['t'])}행)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
