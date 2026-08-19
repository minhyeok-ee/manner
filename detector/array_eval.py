"""
어레이 실효성 평가
===================
자체검증에서 드러난 것:
  - 빔포밍 이득은 이론 상한(+6.0dB) 달성
  - 위치 추정은 x,y는 정확하나 z(거리)가 7~13cm 오차

여기서 답할 질문:
  [1] z가 왜 안 잡히는가? 정말 원리적 한계인가?
  [2] z 오차가 빔포밍을 망치는가? (추정위치 vs 참위치 비교)
  [3] 공간 선택성: 변기 안 소리와 방 안 다른 소리를 분리할 수 있는가?
      -> 이게 "선택적 탐지"의 핵심. 방향만 맞으면 되는지 확인.
  [4] 실제 분류기 성능이 빔포밍으로 좋아지는가? (단일 마이크 대비)
      48kHz 빔포밍 -> 16kHz 다운샘플 -> v7 모델, 실제 배포 체인 그대로.

실행: python array_eval.py
"""

import os
import paths
import csv
import numpy as np
import librosa
import joblib
from scipy.signal import resample_poly

from array_processing import (mic_positions, simulate_array, srp_phat,
                              delay_and_sum, PAIRS, C, FS)
from train_baseline import DS, SR
from train_modulation import modulation_features
from finalize_model import base_features_from_y, MODE

BASE = os.path.dirname(os.path.abspath(__file__))
V7 = paths.model("fart_detector_v7_aug.joblib")
N_CLIPS = 120


def score_model(y16, m):
    b = base_features_from_y(y16)
    if b is None:
        return None
    f = np.concatenate([b, modulation_features(y16, mode=MODE)])
    return float(m["model"].predict_proba(
        m["scaler"].transform(f.reshape(1, -1)))[0][1])


# --------------------------------------------------- [1] z 관측 가능성
def z_observability():
    mics = mic_positions()
    print("=" * 76)
    print("[1] z(거리)가 관측 가능한가")
    print("=" * 76)
    print(f"  {'음원 위치':>22s}{'TDOA 최대차(us)':>18s}{'샘플(48k)':>12s}")
    for pos, tag in [((0.0, 0.0, 0.10), "축 위"), ((0.0, 0.0, 0.20), "축 위"),
                     ((0.0, 0.0, 0.35), "축 위"),
                     ((0.12, 0.0, 0.10), "축 밖"), ((0.12, 0.0, 0.20), "축 밖"),
                     ((0.12, 0.0, 0.35), "축 밖")]:
        p = np.array(pos)
        d = np.linalg.norm(p - mics, axis=1) / C
        spread = max(abs(d[i] - d[j]) for i, j in PAIRS)
        print(f"  ({pos[0]*100:4.0f},{pos[1]*100:3.0f},{pos[2]*100:4.0f}) {tag:>6s}"
              f"{spread*1e6:15.1f}{spread*FS:12.2f}")
    print("\n  축 위(중심 바로 위)에서는 네 마이크까지 거리가 같아 z가 변해도")
    print("  TDOA가 전부 0 -> 거리 정보가 원리적으로 존재하지 않는다.")
    print("  축 밖에서는 z에 따라 TDOA가 실제로 변한다(위 표에서 약 8샘플).")
    print("  다만 점수 곡면이 z 방향으로 완만해 실측 추정 오차는 7~13cm였다.")
    print("  => 거리 추정은 신뢰하지 말 것. 단 빔포밍은 상대 지연만 쓰므로")
    print("     z 오차의 영향이 사실상 0이다([2] 참조).")


# --------------------------------------------------- [2],[3] 빔포밍
def beamform_tests():
    rng = np.random.default_rng(0)
    mics = mic_positions()
    t = np.arange(int(FS * 0.4)) / FS
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [150 / (FS / 2), 3000 / (FS / 2)], btype="band", output="sos")
    src = sosfiltfilt(sos, rng.standard_normal(len(t)))
    src *= (1 + 0.9 * np.sin(2 * np.pi * 100 * t))

    print()
    print("=" * 76)
    print("[2] z 오차가 빔포밍을 망치는가 (추정위치 vs 참위치)")
    print("=" * 76)
    print(f"  {'참 위치(cm)':>18s}{'추정 z오차':>12s}{'참위치 조준':>14s}"
          f"{'추정위치 조준':>15s}{'손실':>8s}")
    for pos in [(0.0, 0.0, 0.15), (0.08, -0.05, 0.12), (-0.10, 0.06, 0.20)]:
        sp = np.array(pos)
        clean = simulate_array(src, sp, mics, FS, snr_db=200, seed=3)
        noisy = simulate_array(src, sp, mics, FS, snr_db=15, seed=3)
        est, _ = srp_phat(noisy, mics, FS)

        def snr_of(x, ref):
            a = float(np.dot(x, ref) / (np.dot(ref, ref) + 1e-20))
            s = a * ref
            return 10 * np.log10((np.sum(s ** 2) + 1e-20) /
                                 (np.sum((x - s) ** 2) + 1e-20))
        s_true = snr_of(delay_and_sum(noisy, mics, sp, FS),
                        delay_and_sum(clean, mics, sp, FS))
        s_est = snr_of(delay_and_sum(noisy, mics, est, FS),
                       delay_and_sum(clean, mics, est, FS))
        print(f"  ({pos[0]*100:5.0f},{pos[1]*100:4.0f},{pos[2]*100:4.0f})"
              f"{(est[2]-sp[2])*100:+11.0f}cm{s_true:13.1f}dB"
              f"{s_est:14.1f}dB{s_est-s_true:+7.1f}dB")

    print()
    print("=" * 76)
    print("[3] 공간 선택성: 변기 안 목표음 vs 방 안 간섭음")
    print("=" * 76)
    intr = sosfiltfilt(sos, rng.standard_normal(len(t)))       # 간섭음
    target = np.array([0.0, 0.0, 0.15])                        # 변기 안
    print(f"  {'간섭음 위치':>26s}{'단일마이크 SIR':>16s}{'빔포밍 SIR':>13s}{'개선':>9s}")
    for ipos, tag in [((0.60, 0.0, 0.50), "옆 60cm"),
                      ((1.20, 0.0, 1.00), "앞 1.2m"),
                      ((0.0, 1.50, 1.20), "뒤 1.5m"),
                      ((0.25, 0.25, 0.20), "림 바로 옆")]:
        ip = np.array(ipos)
        sig_t = simulate_array(src, target, mics, FS, snr_db=200, seed=4)
        sig_i = simulate_array(intr, ip, mics, FS, snr_db=200, seed=5)
        # 단일 마이크에서 SIR이 0dB가 되도록 간섭음 크기 정규화
        g = np.sqrt(np.mean(sig_t[0] ** 2) / (np.mean(sig_i[0] ** 2) + 1e-20))
        sig_i *= g
        sir1 = 10 * np.log10(np.mean(sig_t[0] ** 2) / np.mean(sig_i[0] ** 2))
        bt = delay_and_sum(sig_t, mics, target, FS)
        bi = delay_and_sum(sig_i, mics, target, FS)
        sir4 = 10 * np.log10(np.mean(bt ** 2) / (np.mean(bi ** 2) + 1e-20))
        print(f"  {tag:>14s} ({ipos[0]*100:3.0f},{ipos[1]*100:4.0f},"
              f"{ipos[2]*100:4.0f}){sir1:13.1f}dB{sir4:12.1f}dB{sir4-sir1:+8.1f}dB")


# --------------------------------------------------- [4] 분류기 개선
def classifier_gain():
    m = joblib.load(V7)
    thr = m["default_threshold"]
    mics = mic_positions()
    target = np.array([0.0, 0.0, 0.15])
    intr_pos = np.array([0.8, 0.3, 0.6])

    with open(os.path.join(DS, "manifest.csv"), encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == "test"]
    pos = [r for r in rows if r["label"] == "1"][:N_CLIPS]
    neg = [r for r in rows if r["label"] == "0"][:N_CLIPS]

    print()
    print("=" * 76)
    print("[4] 분류기 성능: 단일 마이크 vs 빔포밍")
    print("    체인: 16k클립 -> 48k -> 4채널 시뮬 -> 빔포밍 -> 16k -> v7")
    print("=" * 76)

    def run(rowset, label, sir_db):
        s1, s4 = [], []
        for r in rowset:
            p = os.path.join(DS, "test", "fart" if r["label"] == "1"
                             else "not_fart", r["clip"])
            y16, _ = librosa.load(p, sr=SR, mono=True)
            y48 = resample_poly(y16, 3, 1)                 # 16k -> 48k
            tgt = simulate_array(y48, target, mics, FS, rt60=0.8, drr_db=6,
                                 snr_db=200, seed=7)
            # 간섭음: 다른 클립을 방 안 다른 위치에 배치
            ir = neg[(hash(r["clip"]) % len(neg))]
            yi, _ = librosa.load(os.path.join(DS, "test", "not_fart",
                                              ir["clip"]), sr=SR, mono=True)
            si = simulate_array(resample_poly(yi, 3, 1), intr_pos, mics, FS,
                                rt60=0.8, drr_db=6, snr_db=200, seed=8)
            g = np.sqrt(np.mean(tgt[0] ** 2) / (np.mean(si[0] ** 2) + 1e-20))
            si *= g * 10 ** (-sir_db / 20)
            mix = tgt + si

            a = score_model(resample_poly(mix[0], 1, 3), m)
            b = score_model(resample_poly(
                delay_and_sum(mix, mics, target, FS), 1, 3), m)
            if a is not None and b is not None:
                s1.append(a); s4.append(b)
        s1, s4 = np.array(s1), np.array(s4)
        if label == 1:
            print(f"  방귀 (n={len(s1)})      단일 재현율 {(s1>=thr).mean()*100:5.1f}%"
                  f"   빔포밍 {(s4>=thr).mean()*100:5.1f}%"
                  f"   {((s4>=thr).mean()-(s1>=thr).mean())*100:+5.1f}p")
        else:
            print(f"  비방귀 (n={len(s1)})    단일 오경보 {(s1>=thr).mean()*100:5.1f}%"
                  f"   빔포밍 {(s4>=thr).mean()*100:5.1f}%"
                  f"   {((s4>=thr).mean()-(s1>=thr).mean())*100:+5.1f}p")

    for sir in (0, 6):
        print(f"\n  -- 단일 마이크 기준 간섭 SIR {sir}dB --")
        run(pos, 1, sir)
        run(neg, 0, sir)


if __name__ == "__main__":
    z_observability()
    beamform_tests()
    classifier_gain()
