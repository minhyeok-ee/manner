"""통합 화면의 기록(VIEW_* / raw.bin)만으로 '잰 스피커 경로가 아직 맞는가' 를 본다 (파일만 읽는다. 포트를 열지 않는다).
 보드가 낸 물소리(클립)의 DAC 값을 되살려, 그 소리가 J4 / J2 에 닿은 응답을 800~1450 Hz 에서 구하고 speaker_path.npz 와 견준다.
   python view_path_check.py <VIEW 폴더> [speaker_path.npz] [클립 이름(기본 nature_mask_spk)]
   (폴더와 파일은 경로로 주거나, firmware_anc\\trial 아래의 이름만 준다. 경로 파일은 trial\\takes 에서도 찾는다)
 읽는 법: '일찍 닿는 프레임' 이 +-1 안이고 '빼고 남는 몫' 이 -8 dB 아래면 경로가 그대로다.
          2 프레임을 넘으면 run_takes_anc.py --listen 으로 경로를 다시 재고 표를 다시 만든다.
 한계: 물소리가 클립일 때만 된다 (잡음 마스킹은 되살리지 못한다). 재생마다 물소리가 3초 넘게 나야 한다.
       경로를 잰 대역(100~1500 Hz)과 클립의 대역(800 Hz~)이 겹치는 곳만 본다: 상쇄 대역(700 Hz 아래)은 직접 보지 못한다."""
import sys
from pathlib import Path

import numpy as np
from scipy import signal

import onsite_common as O
import lockdata as L
import masker as M

FS = L.FS


def main(folder, path_file=None, clip_name="nature_mask_spk"):
    v = L.load_view(folder)
    sd, f0 = v["sd"], v["f0"]
    speaker = np.load(O.trial_file(path_file, "takes") if path_file else (L.TRIAL / "speaker_path.npz"), allow_pickle=False)
    freq = speaker["freq"]
    g = {"J4": speaker["g_ref"], "J2": speaker["g_error"]}
    clip, cfg = M.load_clip(clip_name)
    known = [s for s in sd if s.get("mask")]
    if not known or not any(s["raw"].get("mask_clip") == "1" for s in known):
        raise SystemExit("이 기록의 물소리는 클립이 아니다 (되살릴 수 없다)")
    crc = cfg.get("crc32")
    db = float(known[0]["raw"]["mask_db"])
    print(f"{Path(folder).name}: {len(v['pcm']) / L.VIEW:.1f}초 · 물소리 {clip_name} (crc {crc}) {db:+.1f} dB · 견줄 경로 {speaker['stamp'] if 'stamp' in speaker.files else '?'}")
    k0, obs4 = L.rows_from_view(v["pcm"][:, 3], f0)
    _, obs2 = L.rows_from_view(v["pcm"][:, 1], f0)
    # 물소리가 이어서 난 토막들: mask_on 인 SD1 줄의 (rx - mask_frames) 가 같은 것끼리
    spans, count_before, cur = [], 0, None
    for s in sd:
        mf = int(s["raw"]["mask_frames"])
        if s["mask_on"]:
            if cur is None:
                cur = dict(offs=[], last=s["rx"], before=count_before)
                spans.append(cur)
            cur["offs"].append(s["rx"] - mf)
            cur["last"] = s["rx"]
        else:
            if cur is not None:
                cur = None
            count_before = mf
    band = (freq >= 800) & (freq <= 1450) & (np.abs(g["J4"]) > 0) & (np.abs(g["J2"]) > 0)
    fb = freq[band]
    n_ok = 0
    for i, sp in enumerate(spans, 1):
        start = int(np.median(sp["offs"])) + sp["before"]
        n = sp["last"] - start
        if n < 3 * FS:
            print(f" 물소리 {i}: {n / FS:.1f}초 뿐이라 건너뛴다")
            continue
        d = M.apply_envelope(M.clip_dac(clip, db, n, sp["before"])).astype(np.float64)
        # 보드 상자 [4k-3 .. 4k] 평균. 올라오는 0.15초와 끝의 0.1초는 뺀다 (꼬리에서는 포락선이 내려간다)
        ka, kb = (start + int(0.15 * FS)) // 4 + 2, (sp["last"] - int(0.45 * FS)) // 4 - 2
        kk = np.arange(ka, kb)
        idx = 4 * kk[:, None] - 3 + np.arange(4)[None, :] - start
        dg = d[np.clip(idx, 0, len(d) - 1)].mean(axis=1)
        line = [f" 물소리 {i} ({(kb - ka) / L.ROW:.1f}초, 기록 {(start - f0) / FS:.1f}초부터)"]
        for mic, obs in (("J4", obs4), ("J2", obs2)):
            y = obs[kk - k0]
            _, sdd = signal.welch(dg, fs=L.ROW, nperseg=4096, noverlap=3072)
            _, sdy = signal.csd(dg, y, fs=L.ROW, nperseg=4096, noverlap=3072)
            ratio = (sdy / sdd)[band] / g[mic][band]
            w = (sdd * np.abs(g[mic]) ** 2)[band]
            best = (1e30, 0.0, 0j)
            for tau in np.arange(-30, 30.001, 0.05) / FS:
                rot = ratio * np.exp(-2j * np.pi * fb * tau)
                c = np.sum(w * rot) / np.sum(w)
                e = np.sum(w * np.abs(rot - np.abs(c)) ** 2)
                if e < best[0]:
                    best = (e, tau, c)
            _, tau, c = best
            left = 10 * np.log10(np.sum(w * np.abs(ratio - 1) ** 2) / np.sum(w))
            line.append(f"{mic}: {tau * FS:+.1f} 프레임 일찍 · 크기 {20 * np.log10(np.abs(c)):+.1f} dB · 잰 경로로 빼고 남는 몫 {left:+.1f} dB")
            n_ok += abs(tau * FS) <= 1.0
        print(" · ".join(line))
    confs = [s["conf"] for s in sd if s["lock"] and s["gate"]]
    if confs:
        print(f" 상쇄 중의 known_conf: 중앙 {np.median(confs):.3f} · 최소 {min(confs):.3f} (2026-11-24 오후, 경로가 맞을 때: 중앙 0.94, 최소 0.75~0.90)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(*sys.argv[1:4])
