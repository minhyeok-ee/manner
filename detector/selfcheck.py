"""
제품 판정 경로 자체 점검
========================
runtime.py / product_gate.json / array_config.json / masking.py / array_processing.py / live_demo.py /
array_check.py 를 고친 뒤에 돌린다.
pytest 없이 돌아가고, 하나라도 실패하면 종료 코드 1 로 끝난다. 2분 안에 끝난다.

확인하는 것:
  (a)  ProductGate 가 stream_eval 의 vote+hold 게이트와 같은가 (무작위 검출 열 200개)
  (b1~b7) 최소 세션 / 즉시 트리거 / 두 검출기 OR / 입력 없음 / 마스킹 중 검출 없음(blind) /
       존 게이트(입력 없는 hop 으로 우회되지 않는가 포함) / 세션 입력 레벨
  (c)  특징이 126차원이고 같은 입력에 같은 값이 나오는가
  (d)  52,082Hz 스트림 -> to_model_window 가 학습 경로(librosa.load 16kHz + 피크정규화)와 같은 로짓을 내는가
  (e)  모델 번들이 읽히고 임계값이 풀리고 두 검출기의 특징 사양이 같은가, (e2) 잘못된 설정을 거부하는가
  (h)  채널 고르기 / 모델 입력 창 만들기 (입력 방향 검사 포함), (h2) 창 격자 / 이득 보정 / 채널 모드 검사
  (f)  zone_metrics 가 정중앙 음원과 존 밖 음원을 가르는가 (자유음장 합성 백색잡음. 1/3 로 줄인 스트림 포함),
  (f2) 2026-10-02 판 tdoa_zone_sim.analyse (이 파일 안의 고정 사본)와 같은 값을 내는가
  (g)  gcc_phat(band=None) 이 예전 구현과 완전히 같은가
  (i)  마스킹 엔진의 drive() 와 페이드 (실제 오디오 장치는 열지 않는다)
  (j)  엔진 전체 경로(step_audio = step_logits = run_gate)와 한 스텝 처리 시간
  (k1~k3) live_demo 의 판정 루프: 입력 끊김 / 연속 오류 / 시간 제한 / 콘솔이 멈췄을 때도 마스킹이 꺼지는가
       (가짜 입력원과 가짜 마스킹 장치로 돈다. 보드, 화면, 오디오 장치는 쓰지 않는다)
  (l1) 지금 배치(array_config.json 의 마이크 위치와 존)에서 존 지표 / 쌍별 지연 / 극성 / 화면 위치추정이 맞는가.
       배치 값을 박아 두지 않고 설정에서 읽어 시험하므로 zone.center_m 을 옮긴 뒤에도 그대로 돈다
  (l2) array_check.py 의 부품: 채널 수치(대역 레벨, 험, 펄스), 극성 판별, 시간표 맞추기, 항목 채점

(d) 는 data/raw/urine_real 의 녹음이 필요하다. 없으면 그 항목만 건너뛴다(SKIP, 실패로 치지 않는다).
(j) 는 녹음이 없으면 합성 잡음으로 돈다. 처리 시간이 허용치를 넘으면 실패가 아니라 경고로 찍는다
(PC 가 바쁠 때 기능과 상관없이 넘을 수 있다).

실행 (detector 폴더에서):
    python selfcheck.py
"""

import os
import sys
import time
import types
import threading
import contextlib

import numpy as np
import librosa
import soundfile as sf
from scipy.signal import resample_poly

import paths
import runtime as R
import masking
import array_processing as AP
from build_dataset import SR, WIN, SILENCE_RMS, peak_normalize
from finalize_model import featurize

REAL_DIR = os.path.join(paths.RAW, "urine_real")
FS_ARRAY = 52082
RESAMPLE_TOL = 0.15            # (d) 로짓 차이 중앙값 허용치
RESAMPLE_MAX = 1.0             # (d) 로짓 차이 최댓값 허용치 (창 306개에서 잰 최댓값이 0.65)
RESAMPLE_FLIP = 0.05           # (d) 판정이 뒤집힌 창의 비율 허용치 (잰 값 1/306)
N_REAL_FILES = 3               # (d) 에 쓰는 녹음 수
STEP_BUDGET_S = 0.25           # 한 스텝 처리 시간 허용치 (hop 0.5초의 절반). 넘으면 경고
WARNINGS = []                  # 실패는 아니지만 끝에 다시 찍을 것


class Skip(Exception):
    pass


CHECKS = []


def check(name):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


def need(cond, msg):
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------- 도우미
def gate_cfg(hangover=3.0, min_session=0.0, detectors=None, zone=None):
    """모델 파일 없이 게이트만 시험하는 설정. 임계값은 detectors={이름: 로짓} 으로 따로 준다."""
    d = {"hop_s": 0.5, "hangover_s": hangover, "min_session_s": min_session,
         "classifier_input": "loudest",
         "detectors": detectors or {"x": {"model": "unused.joblib", "vote": [2, 3]}}}
    if zone is not None:
        d["zone"] = zone
    return R.load_config(d)


def ref_vote_hold(hit, hold_s=3.0, hop_s=0.5):
    """stream_eval.gate(hit, "vote+hold") 를 2026-10-02 판 그대로 옮긴 것.
    stream_eval 쪽이 나중에 runtime 을 부르도록 바뀌어도 비교 기준이 남아 있게 여기 고정해 둔다."""
    n = len(hit)
    hold = int(round(hold_s / hop_s))
    trig = np.array([hit[max(0, i - 2):i + 1].sum() >= 2 for i in range(n)], dtype=bool)
    on, last = np.zeros(n, bool), -10 ** 9
    for i in range(n):
        if trig[i]:
            last = i
        if hit[i] and i - last <= hold:
            last = i
        on[i] = i - last <= hold
    return on


def random_hits(rng, n):
    """드문드문한 검출과 몰려 있는 검출이 섞인 열."""
    p = rng.choice([0.02, 0.08, 0.2, 0.5])
    hit = rng.random(n) < p
    for _ in range(int(rng.integers(0, 4))):          # 이어지는 구간(소변처럼)
        a = int(rng.integers(0, n))
        b = min(n, a + int(rng.integers(2, 40)))
        hit[a:b] |= rng.random(b - a) < 0.8
    return hit


def on_steps(res):
    return [int(i) for i in np.flatnonzero(res["on"])]


def find_real_files(n=N_REAL_FILES):
    """(d) 에 쓸 녹음: m4a/mp3 가 아니고 44.1kHz 이상, 15초 이상인 파일을 이름순으로 n 개까지."""
    if not os.path.isdir(REAL_DIR):
        raise Skip(f"녹음 폴더가 없습니다 ({REAL_DIR})")
    out = []
    for f in sorted(os.listdir(REAL_DIR)):
        if not f.lower().endswith((".wav", ".flac", ".aiff", ".aif")):
            continue
        p = os.path.join(REAL_DIR, f)
        try:
            info = sf.info(p)
        except Exception:
            continue
        if info.samplerate >= 44100 and info.frames / info.samplerate >= 15.0:
            out.append(p)
            if len(out) >= n:
                break
    if not out:
        raise Skip(f"조건에 맞는 녹음이 없습니다 ({REAL_DIR}, wav/flac/aiff, 44.1kHz 이상, 15초 이상)")
    return out


_REAL = {}


def real_audio(k=0, max_s=30.0):
    """k번째 녹음의 (16kHz 학습 경로 신호, 52,082Hz 로 만든 신호, 파일 이름). 처음 max_s 초만 쓴다."""
    if "paths" not in _REAL:
        _REAL["paths"] = find_real_files()
    if k >= len(_REAL["paths"]):
        raise Skip(f"녹음이 {len(_REAL['paths'])}개뿐입니다")
    if k not in _REAL:
        p = _REAL["paths"][k]
        y_nat, sr = librosa.load(p, sr=None, mono=True, duration=max_s)
        y16, _ = librosa.load(p, sr=SR, mono=True, duration=max_s)          # 학습과 같은 읽기
        y52 = librosa.resample(y_nat, orig_sr=sr, target_sr=FS_ARRAY)       # 림 어레이가 받았을 신호
        _REAL[k] = (y16, y52, os.path.basename(p))
    return _REAL[k]


_DETS = {}


def product():
    if not _DETS:
        cfg = R.load_config()
        _DETS.update(cfg=cfg, dets=R.load_detectors(cfg))
    return _DETS["cfg"], _DETS["dets"]


# ---------------------------------------------------------------- (a)
@check("(a) 게이트 = stream_eval vote+hold")
def check_gate_equivalence():
    rng = np.random.default_rng(20261006)
    se_gate, se_note, hold, hop = None, "", 3.0, 0.5
    try:
        import stream_eval as SE
        se_gate, hold, hop = SE.gate, float(SE.HOLD_S), float(SE.HOP_S)
    except Exception as e:
        se_note = f" [stream_eval.gate 를 불러오지 못해 고정 사본으로만 비교: {type(e).__name__}]"
    cfg = gate_cfg(hangover=hold, min_session=0.0)
    n_seq, n_step, bad_ref, bad_se = 200, 0, 0, 0
    for _ in range(n_seq):
        hit = random_hits(rng, int(rng.integers(3, 400)))
        n_step += len(hit)
        got = R.run_gate(cfg, {"x": np.where(hit, 1.0, -1.0)}, hop_s=hop, detectors={"x": 0.0})["on"]
        bad_ref += not np.array_equal(got, ref_vote_hold(hit, hold, hop))
        if se_gate is not None:
            try:
                bad_se += not np.array_equal(got, se_gate(hit, "vote+hold"))
            except Exception as e:
                se_gate, se_note = None, f" [stream_eval.gate 호출 실패, 고정 사본으로만 비교: {type(e).__name__}]"
    # hop 이 0.5 의 배수가 아니어도(부동소수 오차) 정수 스텝처럼 동작하는가
    bad_hop = 0
    for hp in (0.1, 0.3):
        for _ in range(50):
            hit = random_hits(rng, int(rng.integers(3, 400)))
            got = R.run_gate(gate_cfg(3.0, 0.0), {"x": np.where(hit, 1.0, -1.0)}, hop_s=hp,
                             detectors={"x": 0.0})["on"]
            bad_hop += not np.array_equal(got, ref_vote_hold(hit, 3.0, hp))
    need(bad_ref == 0, f"고정 사본과 다른 열 {bad_ref}/{n_seq}")
    need(bad_se == 0, f"stream_eval.gate 와 다른 열 {bad_se}/{n_seq}")
    need(bad_hop == 0, f"hop 0.1/0.3 에서 다른 열 {bad_hop}/100")
    src = "stream_eval.gate + 고정 사본" if se_gate is not None else "고정 사본"
    return (f"무작위 {n_seq}개 열({n_step}스텝) 불일치 0 (기준: {src}, 유지 {hold:g}s), "
            f"hop 0.1/0.3 추가 100개 불일치 0{se_note}")


# ---------------------------------------------------------------- (b)
@check("(b1) 최소 세션")
def check_min_session():
    hit = np.zeros(40, bool)
    hit[[0, 1]] = True                                     # 스텝 1(t=1.5)에서 2/3 투표로 켜진다
    z = np.where(hit, 1.0, -1.0)
    a = on_steps(R.run_gate(gate_cfg(3.0, 0.0), {"x": z}, detectors={"x": 0.0}))
    b = on_steps(R.run_gate(gate_cfg(3.0, 10.0), {"x": z}, detectors={"x": 0.0}))
    # 스텝 2 에서도 '최근 3개 중 2개'가 성립해 한 번 더 갱신된다 (stream_eval 과 같은 규칙) -> 스텝 2 + 3초
    need(a == list(range(1, 9)), f"min_session 0: 켜진 스텝 {a} (기대 1~8 = 마지막 트리거 뒤 3초)")
    need(b == list(range(1, 21)), f"min_session 10: 켜진 스텝 {b} (기대 1~20 = 열린 뒤 10초 미만)")
    hit[[15, 16]] = True                                   # 세션 안에서 다시 검출 -> 갱신만, 새 세션 아님
    r = R.run_gate(gate_cfg(3.0, 10.0), {"x": np.where(hit, 1.0, -1.0)}, detectors={"x": 0.0})
    c = on_steps(r)
    need(c == list(range(1, 24)) and r["n_sessions"] == 1,
         f"세션 안 재검출: 켜진 스텝 {c[0]}~{c[-1]}, 세션 {r['n_sessions']}개 (기대 1~23, 1개)")
    need(abs(r["remaining_s"][1] - 10.0) < 1e-9 and abs(r["session_elapsed_s"][5] - 2.0) < 1e-9,
         f"remaining {r['remaining_s'][1]}, elapsed {r['session_elapsed_s'][5]} (기대 10.0, 2.0)")
    return ("검출 2개 뒤 조용: min_session 0 이면 스텝 1~8(마지막 트리거 뒤 3초), "
            "10 이면 스텝 1~20(열린 뒤 10초 미만), 세션 안 재검출은 새 세션이 아니라 갱신(스텝 1~23)")


@check("(b2) 즉시 트리거")
def check_instant():
    dets = {"x": {"model": "unused.joblib", "vote": [2, 3], "instant_margin": 3.0}}
    cfg = gate_cfg(3.0, 0.0, dets)
    z = np.full(20, -5.0)
    z[4] = 2.9                                             # 검출이지만 임계+3 미만: 창 1개로는 안 켜진다
    a = R.run_gate(cfg, {"x": z}, detectors={"x": 0.0})
    z[4] = 3.0                                             # 임계+3 이상: 바로 켜진다
    b = R.run_gate(cfg, {"x": z}, detectors={"x": 0.0})
    need(not a["on"].any() and a["hits"]["x"][4] and not a["triggers"]["x"][4],
         f"로짓 2.9: 켜진 스텝 {on_steps(a)} (기대 없음)")
    need(on_steps(b) == list(range(4, 11)) and b["opened_now"][4],
         f"로짓 3.0: 켜진 스텝 {on_steps(b)} (기대 4~10)")
    return "임계+2.9 창 1개 -> 안 켜짐, 임계+3.0 창 1개 -> 그 창에서 켜짐"


@check("(b3) 두 검출기 OR")
def check_two_detectors():
    dets = {"urine": {"model": "unused.joblib", "vote": [2, 3]},
            "fart": {"model": "unused.joblib", "vote": [1, 1]}}
    cfg = gate_cfg(3.0, 0.0, dets)
    thr = {"urine": 0.0, "fart": 0.0}
    u, f = np.full(30, -5.0), np.full(30, -5.0)
    u[20] = 1.0                                            # 세션이 없을 때 소변 검출 1개: 아무 일 없음
    a = R.run_gate(cfg, {"urine": u, "fart": f}, detectors=thr)
    f[3] = 1.0                                             # 방귀 창 1개 -> 켜짐
    b = R.run_gate(cfg, {"urine": u, "fart": f}, detectors=thr)
    u[6] = 1.0                                             # 열린 세션 안의 소변 검출 1개 -> 갱신
    c = R.run_gate(cfg, {"urine": u, "fart": f}, detectors=thr)
    need(not a["on"].any(), f"소변 검출 1개만: 켜진 스텝 {on_steps(a)} (기대 없음)")
    need(on_steps(b) == list(range(3, 10)) and b["names"][b["opened_by"][3]] == "fart",
         f"방귀 1개: 켜진 스텝 {on_steps(b)} (기대 3~9), 연 검출기 {b['names'][b['opened_by'][3]]}")
    need(on_steps(c) == list(range(3, 13)) and not c["triggers"]["urine"][6] and c["n_sessions"] == 1,
         f"방귀 뒤 소변 1개: 켜진 스텝 {on_steps(c)} (기대 3~12)")
    need(c["opened_by"][0] == -1 and c["names"] == ["urine", "fart"], "opened_by / names 형식")
    for bad in (lambda: R.run_gate(cfg, {"urine": u}, detectors=thr),                      # 배열이 모자람
                lambda: R.run_gate(cfg.only("urine"), {"urine": u, "fart": f}, detectors={"urine": 0.0})):  # 남음
        try:
            bad()
            raise AssertionError("검출기와 로짓 배열이 안 맞는데 오류가 나지 않았다")
        except KeyError:
            pass
    only_u = R.run_gate(cfg.only("urine"), {"urine": u}, detectors={"urine": 0.0})
    need(only_u["names"] == ["urine"] and not only_u["on"].any(), "cfg.only('urine') 게이트")
    return "방귀 창 1개가 세션을 열고(opened_by=fart), 그 안의 소변 검출 1개가 3초 더 연장. 세션 밖 소변 1개는 무시"


@check("(b4) 입력 없음 / 끊김")
def check_none():
    g = R.ProductGate(gate_cfg(3.0, 0.0), {"x": 0.0})
    seq = [g.step(1.0, {"x": 1.0}), g.step(1.5, None), g.step(2.0, {"x": 1.0})]
    need([d.on for d in seq] == [False, False, True] and seq[1].hits == {"x": False} and seq[1].logits is None,
         f"검출-없음-검출: {[d.on for d in seq]} (기대 꺼짐,꺼짐,켜짐)")
    t, last_on = 2.0, None
    while t < 12.0:                                        # 스트림이 끊겨 입력이 없는 동안에도 시간은 흐른다
        t += 0.5
        d = g.step(t, None)
        if d.on:
            last_on = t
    need(last_on == 5.0 and not d.on, f"입력이 끊긴 뒤 마지막으로 켜져 있던 시각 {last_on} (기대 5.0 = 2.0 + 3초)")
    # 오래된 검출은 투표에 넣지 않는다: 4초 전 검출 + 지금 검출로는 안 켜진다
    g.reset()
    a = g.step(1.0, {"x": 1.0})
    b = g.step(5.0, {"x": 1.0})
    c = g.step(5.5, {"x": 1.0})
    need((a.on, b.on, c.on) == (False, False, True), f"스텝 공백: {(a.on, b.on, c.on)} (기대 꺼짐,꺼짐,켜짐)")
    # valid 배열 = 무음 창
    r = R.run_gate(gate_cfg(3.0, 0.0), {"x": np.ones(6)}, valid=np.array([1, 0, 0, 1, 0, 1], bool),
                   detectors={"x": 0.0})
    need(on_steps(r) == [5] and r["hits"]["x"].tolist() == [True, False, False, True, False, True],
         f"valid 배열: 켜진 스텝 {on_steps(r)} (기대 [5])")
    try:
        g.step(1.0, None)
        raise AssertionError("시각이 거꾸로 가도 오류가 나지 않았다")
    except ValueError:
        pass
    return "입력 없는 창은 '검출 없음'으로 투표에 들어가고, 입력이 끊겨도 3초 뒤 꺼지며, 4초 묵은 검출은 투표에서 빠진다"


@check("(b5) 마스킹 중 검출 없음(blind)")
def check_blind():
    z = np.ones(60)                                        # 30초 내내 검출 (긴 소변)
    cfg = gate_cfg(6.0, 15.0)
    a = R.run_gate(cfg, {"x": z}, detectors={"x": 0.0})
    b = R.run_gate(cfg, {"x": z}, detectors={"x": 0.0}, blind_while_on=True)
    need(on_steps(a) == list(range(1, 60)), "blind 없음: 스텝 1 부터 끝까지 켜져 있어야 한다")
    off = [i for i in range(1, 60) if not b["on"][i]]
    need(off == [31, 32] and b["n_sessions"] == 2,
         f"blind: 꺼진 스텝 {off}, 세션 {b['n_sessions']}개 (기대 [31, 32], 2개)")
    need(not b["hits"]["x"][2:32].any() and b["hits"]["x"][32] and b["blind"][2:32].all() and not b["blind"][32],
         "blind: 켜져 있는 동안의 검출이 지워지지 않았다")
    c = R.run_gate(gate_cfg(6.0, 0.0), {"x": z}, detectors={"x": 0.0}, blind_while_on=True)
    d = R.run_gate(cfg, {"x": z}, detectors={"x": 0.0}, blind_while_on=True, blind_recover_s=1.5)
    off_d = [i for i in range(1, 60) if not d["on"][i]]
    need(off_d == [31, 32, 33, 34], f"blind_recover 1.5s: 꺼진 스텝 {off_d} (기대 [31..34])")
    return (f"30초 연속 검출: 가림 없음 켜짐 {a['on'].mean() * 100:.0f}%, "
            f"완전히 가려져도 최소 세션 15초면 {b['on'].mean() * 100:.0f}% (1초 끊김 1번), "
            f"최소 세션 0 이면 {c['on'].mean() * 100:.0f}%")


@check("(b6) 존 게이트는 여는 것만 막는다")
def check_zone_veto():
    zone = {"enabled": True, "ratio_thr": 0.87, "min_frac": 0.5}
    z = np.full(30, -5.0)
    z[2:8] = 1.0
    ok = np.ones(30, bool)
    ok[2:5] = False                                        # 처음 세 창은 존 밖으로 판정
    r = R.run_gate(gate_cfg(3.0, 0.0, zone=zone), {"x": z}, detectors={"x": 0.0}, zone_ok=ok)
    # 존 판정은 그 창의 검출에 붙는다: 존 안 검출이 2개 모이는 스텝 6 에서 열린다 (스텝 5 는 존 안 검출 1개뿐)
    need(on_steps(r) == list(range(6, 15)) and r["zone_blocked"][3:6].all() and not r["zone_blocked"][6],
         f"켜진 스텝 {on_steps(r)} (기대 6~14), 막힌 스텝 {np.flatnonzero(r['zone_blocked']).tolist()} (기대 3,4,5)")
    ok[:] = True
    ok[6:] = False                                         # 열린 뒤에는 존 판정이 나빠도 유지/갱신
    r2 = R.run_gate(gate_cfg(3.0, 0.0, zone=zone), {"x": z}, detectors={"x": 0.0}, zone_ok=ok)
    need(on_steps(r2) == list(range(3, 15)), f"열린 뒤: 켜진 스텝 {on_steps(r2)} (기대 3~14)")
    r3 = R.run_gate(gate_cfg(3.0, 0.0), {"x": z}, detectors={"x": 0.0}, zone_ok=np.zeros(30, bool))
    need(on_steps(r3) == list(range(3, 15)), "zone.enabled=false 인데 zone_ok 가 영향을 줬다")

    # 우회 경로: 존 밖 검출 2개 뒤에 '존 판정이 없는 hop' 이 와도 앞의 두 표로 열리면 안 된다
    def run(steps, dets=None, hang=6.0, minsess=15.0):
        g = R.ProductGate(gate_cfg(hang, minsess, dets, zone=zone), {k: 0.0 for k in (dets or {"x": 0})})
        return [g.step(1.0 + 0.5 * i, lg, zone_ok=zo) for i, (lg, zo) in enumerate(steps)]
    hit, miss = {"x": 1.0}, {"x": -9.0}
    e1 = run([(hit, False), (hit, False), (None, None)])                  # 입력 끊김 hop
    e2 = run([(hit, False), (hit, False), (miss, True)])                  # 검출이 아닌 창의 존 판정만 '안'
    e3 = run([(hit, False), (hit, True), (hit, True)])                    # 밖, 안, 안 -> 세 번째에 연다
    e4 = run([(hit, None), (hit, None)])                                  # 존 판정이 없는 창(모노 등)은 막지 않는다
    e5 = run([(hit, True), (hit, True), (hit, False), (miss, False)])     # 열린 뒤에는 존 밖 검출도 갱신
    need([d.on for d in e1] == [False] * 3 and e1[2].zone_blocked and e1[2].triggers["x"],
         f"존 밖 검출 2개 + 입력 없는 hop 에서 세션이 열렸다: {[(d.on, d.zone_blocked) for d in e1]}")
    need([d.on for d in e2] == [False] * 3 and e2[2].zone_blocked,
         f"존 밖 검출 2개 + 검출 없는 존 안 창에서 세션이 열렸다: {[(d.on, d.zone_blocked) for d in e2]}")
    need([d.on for d in e3] == [False, False, True] and e3[2].opened_now, f"밖,안,안: {[d.on for d in e3]}")
    need([d.on for d in e4] == [False, True], f"zone_ok=None 인 검출: {[d.on for d in e4]} (기대 꺼짐,켜짐)")
    need([d.on for d in e5] == [False, True, True, True] and e5[2].remaining_s == 15.0 - 0.5,
         f"열린 뒤 존 밖 검출: {[d.on for d in e5]}")
    # 즉시 트리거도 그 창이 존 밖이면 열지 못한다. 방귀(1/1)도 같다
    inst = {"x": {"model": "unused.joblib", "vote": [2, 3], "instant_margin": 3.0}}
    i1 = run([({"x": 5.0}, False), (None, None)], inst)
    i2 = run([({"x": 5.0}, True)], inst)
    need(not i1[0].on and i1[0].zone_blocked and not i1[1].on and i2[0].on,
         f"즉시 트리거 + 존: 밖 {i1[0].on}/{i1[1].on}, 안 {i2[0].on} (기대 꺼짐/꺼짐, 켜짐)")
    one = {"f": {"model": "unused.joblib", "vote": [1, 1]}}
    f1 = run([({"f": 1.0}, False), (None, None), ({"f": 1.0}, True)], one)
    need([d.on for d in f1] == [False, False, True], f"투표 1/1 + 존: {[d.on for d in f1]} (기대 꺼짐,꺼짐,켜짐)")
    # run_gate 의 zone_ok 배열에 None 이 섞여도 된다
    r4 = R.run_gate(gate_cfg(3.0, 0.0, zone=zone), {"x": np.array([1.0, 1.0, -5.0, -5.0])}, detectors={"x": 0.0},
                    valid=np.array([1, 1, 0, 1], bool), zone_ok=np.array([False, False, None, True], dtype=object))
    need(not r4["on"].any() and r4["zone_blocked"].tolist() == [False, True, True, False],
         f"run_gate + None 섞인 zone_ok: 켜짐 {r4['on'].tolist()} 막음 {r4['zone_blocked'].tolist()}")
    return ("존 밖 판정인 동안은 안 열리고(존 안 검출 2개가 모여야 연다), 열린 세션은 존 판정과 무관하게 유지. "
            "존 밖 검출 2개 뒤의 입력 없는 hop / 검출 없는 창으로 우회되지 않음. 즉시 트리거와 1/1 투표도 같음. "
            "enabled=false 면 무시")


@check("(b7) 세션 입력 레벨 (마스킹 음량용)")
def check_session_level():
    hit = np.zeros(50, bool)
    hit[[0, 1, 11, 12, 40, 41]] = True
    level = np.full(50, -20.0)                             # 세션 중에는 마스킹 음 때문에 레벨이 높게 잡힌다
    level[1], level[12], level[41] = -40.0, -25.0, -30.0   # 세션이 열리는 창들의 레벨
    r = R.run_gate(gate_cfg(3.0, 0.0), {"x": np.where(hit, 1.0, -1.0)}, detectors={"x": 0.0}, level_db=level)
    s = r["session_level_db"]
    need(r["opened_now"].nonzero()[0].tolist() == [1, 12, 41], f"세션이 열린 스텝 {r['opened_now'].nonzero()[0]}")
    need(np.all(s[1:9] == -40.0) and np.isnan(s[9]), f"첫 세션 레벨 {s[1:10]} (기대 -40 유지, 꺼지면 없음)")
    need(np.all(s[12:20] == -40.0), f"1.5초 뒤 다시 열린 세션 레벨 {s[12]} (기대 -40: 앞 세션 값을 물려받는다)")
    need(s[41] == -30.0, f"10초 넘게 지난 뒤 열린 세션 레벨 {s[41]} (기대 -30: 새로 잰다)")
    g = R.ProductGate(gate_cfg(3.0, 0.0), {"x": 0.0})
    g.step(1.0, {"x": 1.0}, -50.0)
    d = g.step(1.5, {"x": 1.0})                            # 레벨을 안 넘기면 None
    need(d.on and d.session_level_db is None and d["on"] is True and d.as_dict()["opened_by"] == "x",
         "레벨 없이 열린 세션 / Decision 접근")
    # 물려받기에는 상한이 있다: 세션이 끝나자마자 다시 열리는 일이 이어져도 잰 지 LEVEL_MAX_AGE_S 가 넘은 값은 버린다
    g = R.ProductGate(gate_cfg(3.0, 0.0, {"f": {"model": "unused.joblib", "vote": [1, 1]}}), {"f": 0.0})
    opened = [(1.0, g.step(1.0, {"f": 1.0}, -50.0).session_level_db)]
    for k in range(1, 40):                                 # 4.5초마다 검출 1개: 꺼진 직후에 다시 열린다
        t = 1.0 + 4.5 * k
        for tt in np.arange(t - 4.0, t, 0.5):
            g.step(float(tt), {"f": -1.0}, -60.0)
        d = g.step(t, {"f": 1.0}, -20.0)
        need(d.opened_now, f"t={t}: 세션이 다시 열리지 않았다")
        opened.append((t, d.session_level_db))
    old = [lv for t, lv in opened if t - 1.0 <= R.LEVEL_MAX_AGE_S]
    new = [(t, lv) for t, lv in opened if t - 1.0 > R.LEVEL_MAX_AGE_S]
    need(all(lv == -50.0 for lv in old) and len(old) >= 10, f"상한 안에서는 물려받아야 한다: {opened[:4]}")
    need(new and new[0][1] == -20.0 and all(lv == -20.0 for _, lv in new[:10]),
         f"잰 지 {R.LEVEL_MAX_AGE_S:g}초가 넘으면 새로 재야 한다: {new[:3]}")
    return (f"세션을 연 창의 레벨 {s[1]:.0f}dB 를 세션 내내 유지(그 뒤 창들은 {level[5]:.0f}dB), "
            f"{R.LEVEL_CARRY_S:g}초 안에 다시 열리면 물려받고({s[12]:.0f}dB), 그 뒤에는 새로 잰다({s[41]:.0f}dB). "
            f"4.5초마다 다시 열리는 세션은 {new[0][0]:.1f}초(잰 지 {R.LEVEL_MAX_AGE_S:g}초 넘음)에 새로 잰다")


# ---------------------------------------------------------------- (c)
@check("(c) 특징 126차원 / 결정적")
def check_features():
    rng = np.random.default_rng(1)
    y = peak_normalize(rng.standard_normal(WIN).astype(np.float32) * np.hanning(WIN).astype(np.float32))
    f1, f2 = R.features(y), R.features(y.copy())
    ref = np.asarray(featurize(np.asarray(y, np.float32)), np.float32)
    need(f1.shape == (R.N_DIM,) and R.N_DIM == 126 and f1.dtype == np.float32, f"모양 {f1.shape} {f1.dtype}")
    need(np.isfinite(f1).all(), "특징에 NaN/Inf")
    need(np.array_equal(f1, f2), f"같은 입력인데 값이 다르다 (최대 차 {np.max(np.abs(f1 - f2)):.3e})")
    need(np.array_equal(f1, ref), "finalize_model.featurize 와 다르다")
    return f"차원 {len(f1)}, 두 번 계산한 최대 차 {float(np.max(np.abs(f1 - f2))):.1e}, featurize 와 동일"


# ---------------------------------------------------------------- (d)
@check("(d) 리샘플 경로 = 학습 경로")
def check_resample():
    cfg, dets = product()
    urine = next(d for d in dets if d.name == "urine")
    ref, got, poly, names = [], [], [], []
    for f in range(N_REAL_FILES):
        try:
            y16, y52, name = real_audio(f)
        except Skip:
            if f == 0:
                raise
            break
        names.append(name[:14])
        for k in range(min(len(y16) // SR, len(y52) // FS_ARRAY, 25)):
            a = y16[k * SR:(k + 1) * SR]
            b = y52[k * FS_ARRAY:(k + 1) * FS_ARRAY]
            w, valid, _ = R.to_model_window(b, FS_ARRAY)
            if not valid or np.sqrt(np.mean(a ** 2)) < SILENCE_RMS:
                continue
            ref.append(urine.logit(featurize(peak_normalize(a))))                 # 학습/평가 캐시와 같은 경로
            got.append(urine.logit(R.features(w)))
            p = resample_poly(b[:52000], 4, 13)                                    # 예전 live_demo 경로 (참고)
            poly.append(urine.logit(featurize(peak_normalize(p).astype(np.float32))))
    need(len(ref) >= 10, f"쓸 수 있는 창이 {len(ref)}개뿐")
    ref, got, poly = map(np.array, (ref, got, poly))
    d = np.abs(got - ref)
    flips = int(((got >= urine.thr_logit) != (ref >= urine.thr_logit)).sum())
    msg = (f"녹음 {len(names)}개({', '.join(names)}) 창 {len(ref)}개: |Δ로짓| 중앙 {np.median(d):.3f} 최대 {d.max():.3f}, "
           f"판정 뒤집힘 {flips}개 (허용: 중앙 {RESAMPLE_TOL}, 최대 {RESAMPLE_MAX}, 뒤집힘 {RESAMPLE_FLIP:.0%}). "
           f"참고: resample_poly 4/13 은 중앙 {np.median(np.abs(poly - ref)):.3f}")
    need(np.median(d) <= RESAMPLE_TOL, msg)
    need(d.max() <= RESAMPLE_MAX, msg)
    need(flips <= RESAMPLE_FLIP * len(ref), msg)
    return msg


# ---------------------------------------------------------------- (e)
@check("(e) 모델 번들 / 임계값 / 특징 사양")
def check_bundles():
    cfg, dets = product()
    need([d.name for d in dets] == ["urine", "fart"], f"검출기 {[d.name for d in dets]} (기대 urine, fart)")
    u, f = dets
    ub = R.load_bundle(cfg.detector("urine").model)
    need(abs(u.thr_logit - ub["thresholds_logit"]["recall_80"]) < 1e-12, "소변 임계값이 번들의 recall_80 과 다르다")
    p_f = cfg.detector("fart").prob_threshold
    need(p_f is not None and abs(f.thr_logit - np.log(p_f / (1 - p_f))) < 1e-9,
         "방귀 임계값이 logit(prob_threshold) 와 다르다")
    need(u.feature_spec is not None and R._spec_key(u.feature_spec) == R._spec_key(f.feature_spec),
         "두 검출기의 feature_spec 이 다르다")
    need(u.feature_spec["n_dim"] == 126 and u.feature_spec["sr"] == SR, "feature_spec 이 126차원/16kHz 가 아니다")
    # 이름 바꾸기 확인: 제품 모델은 정상상태까지 학습한 것, onset 모델은 아닌 것
    need(ub.get("train_options", {}).get("with_steady") is True,
         "urine_detector_v1.joblib 이 정상상태 포함 모델이 아니다 (이름이 뒤바뀌었는가?)")
    onset = paths.model("urine_onset_v1.joblib")
    need(os.path.exists(onset), "models/urine_onset_v1.joblib 이 없다")
    need(R.load_bundle(onset).get("train_options", {}).get("with_steady") is False,
         "urine_onset_v1.joblib 이 시작음 전용 모델이 아니다")
    need(not os.path.exists(paths.model("urine_detector_v1_steady.joblib")),
         "예전 이름 urine_detector_v1_steady.joblib 이 남아 있다")
    # 임계값 지정이 없으면 번들 default_threshold(확률)의 로짓
    d0 = R.load_detectors(cfg.with_detector("fart", prob_threshold=None))[1]
    fb = R.load_bundle(cfg.detector("fart").model)
    need(abs(d0.thr_logit - R.logit_of(fb["default_threshold"])) < 1e-12, "default_threshold 대체 경로 오류")
    # 한 번 계산한 특징으로 두 모델 점수 = 각 번들을 직접 부른 값
    x = np.random.default_rng(2).standard_normal((5, 126)).astype(np.float32)
    s = R.score(dets, x)
    for d, b in ((u, ub), (f, fb)):
        direct = b["model"].decision_function(b["scaler"].transform(x))
        need(np.allclose(s[d.name], direct, atol=1e-9), f"{d.name}: score 가 번들을 직접 부른 값과 다르다")
        pr = b["model"].predict_proba(b["scaler"].transform(x))[:, 1]
        need(np.array_equal(pr >= 1 / (1 + np.exp(-d.thr_logit)), s[d.name] >= d.thr_logit),
             f"{d.name}: 로짓 판정과 확률 판정이 다르다")
    return (f"urine 로짓 임계 {u.thr_logit:+.4f} (recall_80), fart 로짓 임계 {f.thr_logit:+.4f} "
            f"(확률 {cfg.detector('fart').prob_threshold:g}, 기본값이면 {d0.thr_logit:+.4f}), 특징 사양 동일, 모델 이름 확인")


@check("(e2) 설정 오류를 잡는가")
def check_config_errors():
    base = R.load_config().to_dict()
    cases = {
        "모르는 키": lambda d: d.update(hangover=3),
        "빠진 키": lambda d: d.pop("min_session_s"),
        "음수 시간": lambda d: d.update(hangover_s=-1),
        "투표 n>m": lambda d: d["detectors"]["urine"].update(vote=[3, 2]),
        "op 와 prob 동시": lambda d: d["detectors"]["urine"].update(prob_threshold=0.5),
        "확률 범위": lambda d: d["detectors"]["fart"].update(prob_threshold=1.5),
        "채널 모드": lambda d: d.update(classifier_input="loud"),
        "검출기 모르는 키": lambda d: d["detectors"]["fart"].update(threshold=0.9),
        "존 모르는 키": lambda d: d["zone"].update(thr=0.9),
    }
    caught = 0
    for name, mut in cases.items():
        d = R.load_config().to_dict()
        mut(d)
        try:
            R.load_config(d)
        except R.ConfigError:
            caught += 1
            continue
        raise AssertionError(f"'{name}' 을 잡지 못했다")
    # 번들에 없는 운용점 / 없는 모델 파일은 검출기를 읽을 때 잡는다
    for name, mut in (("없는 운용점", lambda c: c.with_detector("fart", op="recall_80", prob_threshold=None)),
                      ("없는 모델", lambda c: c.with_detector("fart", model="no_such_model.joblib"))):
        try:
            R.load_detectors(mut(R.load_config()))
        except R.ConfigError:
            caught += 1
            continue
        raise AssertionError(f"'{name}' 을 잡지 못했다")
    need(R.load_config(base).to_dict() == base, "to_dict -> load_config 왕복이 달라졌다")
    return f"잘못된 설정 {caught}가지를 모두 ConfigError 로 거부, to_dict 왕복 동일"


# ---------------------------------------------------------------- 입력 만들기
@check("(h) 채널 고르기 / 모델 창")
def check_input():
    rng = np.random.default_rng(3)
    fs = FS_ARRAY
    base = rng.standard_normal(fs).astype(np.float32) * 0.01
    sig = np.stack([base * 0.5, base * 2.0, base, base * 0.2])
    sig[3] += 0.5                                          # 직류 오프셋이 큰 채널을 '가장 큰 채널'로 고르면 안 된다
    x, idx = R.select_channel(sig, fs, "loudest", return_index=True)
    need(idx == 1 and np.array_equal(x, sig[1]), f"loudest 가 ch{idx} 를 골랐다 (기대 ch1)")
    need(np.array_equal(R.select_channel(sig, fs, "ch2"), sig[2]), "ch2")
    need(np.allclose(R.select_channel(sig, fs, "mean"), sig.mean(axis=0)), "mean")
    bm = R.select_channel(sig - sig.mean(axis=1, keepdims=True), fs, "beam", mics=AP.mic_positions())
    need(bm.shape == (fs,) and np.isfinite(bm).all(), "beam")
    # (샘플, 채널) 방향은 어느 함수로 들어와도 잡는다. 엔진이 그대로 받으면 (샘플, 샘플) 배열(52,082Hz 면 10GiB)을 만든다
    small = np.zeros((2000, 4), np.float32)
    for bad in (lambda: R.select_channel(sig, fs, "ch7"), lambda: R.select_channel(sig.T, fs, "loudest"),
                lambda: R.last_second(small, 2000), lambda: R.last_second(sig.T, fs),
                lambda: R.DecisionEngine(*product()).step_audio(small, 2000, 1.0)):
        try:
            bad()
            raise AssertionError("잘못된 입력을 잡지 못했다")
        except ValueError:
            pass
    need(R.last_second(sig[:, :100], fs).shape == (4, fs) and R.last_second(sig[1], fs).shape == (fs,), "last_second 모양")
    y, valid, lv = R.to_model_window(sig[1], fs)
    need(y.shape == (WIN,) and y.dtype == np.float32 and valid, f"창 모양 {y.shape} {y.dtype} valid={valid}")
    need(abs(float(np.max(np.abs(y))) - 0.95) < 1e-6, f"피크 {np.max(np.abs(y)):.4f} (기대 0.95)")
    need(abs(lv - 20 * np.log10(np.sqrt(np.mean(sig[1].astype(np.float64) ** 2)))) < 1e-6, "level_db")
    _, v_silent, _ = R.to_model_window(np.zeros(fs, np.float32), fs)
    _, v_quiet, _ = R.to_model_window(base * (0.5 * SILENCE_RMS / 0.01), fs)
    need(not v_silent and not v_quiet, "무음 창이 valid 로 나왔다")
    # 길이가 다르면 마지막 1초, 짧으면 앞을 0 으로
    long = np.concatenate([rng.standard_normal(1234).astype(np.float32), sig[1]])
    need(np.array_equal(R.to_model_window(long, fs)[0], y), "긴 입력에서 마지막 1초를 쓰지 않았다")
    short, _, _ = R.to_model_window(sig[1][-fs // 2:], fs)
    need(short.shape == (WIN,) and float(np.max(np.abs(short[:WIN // 2 - 200]))) < 0.02, "짧은 입력의 앞이 0 이 아니다")
    # int16 PCM 도 같은 결과
    pcm = np.round(sig[1] * 32768).astype(np.int16)
    yi, vi, li = R.to_model_window(pcm, fs)
    need(vi and abs(li - lv) < 0.1, "int16 입력의 레벨이 다르다")
    # 다른 스트림 샘플레이트(펌웨어 RAW_DECIMATION=3)와 16kHz 그대로
    y3, v3, _ = R.to_model_window(rng.standard_normal(17361).astype(np.float32) * 0.01, 52082 / 3)
    y1, v1, _ = R.to_model_window(base[:SR], SR)
    need(y3.shape == (WIN,) and v3 and y1.shape == (WIN,) and v1, "다른 샘플레이트에서 창 길이가 틀렸다")
    need(np.allclose(y1, peak_normalize(base[:SR]), atol=1e-7), "16kHz 입력은 리샘플 없이 그대로여야 한다")
    return (f"loudest 가 직류 오프셋 채널을 피함(ch{idx}), 창 {y.shape[0]}샘플/피크 0.95, 무음 판정, "
            f"(샘플,채널) 방향 거부, 긴/짧은/int16/17,361Hz/16kHz 입력 처리")


@check("(h2) 창 격자 / 이득 보정 / 채널 모드 검사")
def check_helpers():
    # 창 격자: 창의 끝 = round(t*fs). 실시간(링버퍼의 마지막 1초)과 같은 식
    for fs in (52082.0, 52082.0 / 3, 17361.0, 16000.0, 44100.0):
        n = int(round(fs * 7.3))
        ws = R.hop_windows(n, fs, 0.5)
        w = int(round(fs))
        need(len(ws) == 13 and ws[0] == (1.0, 0, w), f"fs={fs}: 창 {len(ws)}개, 첫 창 {ws[0]} (기대 13개, (1.0, 0, {w}))")
        need(all(e - s == w and e == int(round(t * fs)) and e <= n for t, s, e in ws), f"fs={fs}: 창 경계가 round(t*fs) 가 아니다")
        need([t for t, _, _ in ws] == [1.0 + 0.5 * k for k in range(13)], f"fs={fs}: 창 시각")
    need(R.hop_windows(int(52082 * 0.6), 52082, 0.5) == [(1.0, 0, int(52082 * 0.6))], "1초 미만 녹음은 창 하나여야 한다")
    need(R.hop_windows(0, 52082, 0.5) == [] and len(R.hop_windows(52082, 52082, 0.5)) == 1, "빈 녹음 / 정확히 1초")
    # 이득 보정: 4채널에만, 한 번만
    arr = R.load_array_config()
    x = np.ones((4, 8), np.float32)
    y, on = R.apply_gain_cal(x)
    need(on and np.allclose(y[:, 0], arr["gains"]) and y.dtype == np.float32, "4채널 이득 보정")
    m, on1 = R.apply_gain_cal(np.ones((1, 8), np.float32))
    m2, on2 = R.apply_gain_cal(np.ones(8, np.float32))
    need(not on1 and not on2 and np.all(m == 1) and np.all(m2 == 1), "모노에는 보정을 걸지 않아야 한다")
    yi, _ = R.apply_gain_cal(np.full((4, 8), 16384, np.int16))
    need(np.allclose(yi[:, 0], 0.5 * arr["gains"]), "int16 입력의 이득 보정")
    # 채널 모드 검사
    need(R.check_channel_mode("ch3", 4) == "ch3" and R.check_channel_mode("Loudest", 1) == "loudest", "check_channel_mode")
    for mode, nch in (("ch4", 4), ("ch7", 4), ("ch1", 1), ("beam", 1), ("loud", 4)):
        try:
            R.check_channel_mode(mode, nch)
            raise AssertionError(f"'{mode}' ({nch}채널)를 잡지 못했다")
        except R.ConfigError:
            pass
    return ("창의 끝 = round(t*fs) (52,082 / 17,360.667 / 17,361 / 16,000 / 44,100Hz), 1초 미만은 창 1개, "
            "이득 보정은 4채널에만, ch4 이상(4채널) / ch1(모노) / 모노 beam 거부")


# ---------------------------------------------------------------- (f)
@check("(f) 존 지표 (자유음장 합성)")
def check_zone():
    rng = np.random.default_rng(4)
    fs = FS_ARRAY
    mics = AP.mic_positions()
    src = rng.standard_normal(1 << 15)                     # 약 0.63초 백색잡음
    same = np.tile(src, (4, 1))                            # 완전히 일관된 정중앙 음원 (네 채널이 같은 신호)
    z0 = R.zone_metrics(same, fs, mics)
    need(len(z0["ratio"]) > 20, f"창이 {len(z0['ratio'])}개뿐")
    need(abs(np.median(z0["norm_peak"]) - 1.0) < 1e-3 and abs(np.median(z0["ratio"]) - 1.0) < 1e-3,
         f"완전 일관 신호: norm_peak {np.median(z0['norm_peak']):.4f}, ratio {np.median(z0['ratio']):.4f} (기대 1.0)")
    need(abs(z0["pmax"] - 1.799) < 0.002, f"이론 최댓값 {z0['pmax']:.4f} (52,082Hz 에서 1.799 여야 한다)")
    cen = AP.simulate_array(src, np.array([0.0, 0.0, -0.10]), mics, fs=fs, snr_db=30.0, seed=1)
    out = AP.simulate_array(src, np.array([0.8, -0.2, 0.45]), mics, fs=fs, snr_db=30.0, seed=1)
    off = AP.simulate_array(src, np.array([0.05, -0.03, -0.12]), mics, fs=fs, snr_db=30.0, seed=1)
    zc, zo, zf = (R.zone_metrics(s, fs, mics) for s in (cen, out, off))
    sc, so = R.zone_summary(zc, 0.87), R.zone_summary(zo, 0.87)
    err_c = float(np.median(np.hypot(zc["est_xy"][:, 0], zc["est_xy"][:, 1])))
    err_f = float(np.median(np.hypot(zf["est_xy"][:, 0] - 0.05, zf["est_xy"][:, 1] + 0.03)))
    msg = (f"정중앙: ratio {sc['median_ratio']:.3f} norm_peak {np.median(zc['norm_peak']):.3f} "
           f"통과 {sc['pass_frac'] * 100:.0f}% 위치오차 {err_c * 100:.1f}cm | "
           f"(0.8,-0.2,0.45)m: ratio {so['median_ratio']:.3f} 통과 {so['pass_frac'] * 100:.0f}% | "
           f"(5,-3)cm 음원 위치오차 {err_f * 100:.1f}cm | 완전 일관 신호 norm_peak {np.median(z0['norm_peak']):.4f}")
    need(sc["median_ratio"] > 0.9 and np.median(zc["norm_peak"]) > 0.8, msg)
    need(so["median_ratio"] < 0.6, msg)
    need(err_c <= 0.01 and err_f <= 0.03, msg)
    need(sc["pass_frac"] > 0.9 and so["pass_frac"] < 0.1, msg)
    empty = R.zone_summary(R.zone_metrics(np.zeros((4, 100)), fs, mics), 0.87)
    need(empty["n_frames"] == 0 and empty["pass_frac"] == 0.0, "짧은 입력 처리")
    # 샘플레이트가 달라도(두 샘플씩 평균해 fs/2 로 만든 스트림) 같은 판정
    zc3 = R.zone_summary(R.zone_metrics(cen.reshape(4, -1, 2).mean(axis=2), fs / 2, mics), 0.87)
    need(zc3["median_ratio"] > 0.9, f"fs/2 스트림에서 정중앙 ratio {zc3['median_ratio']:.3f}")
    # 펌웨어 RAW_DECIMATION=3 (세 샘플 평균, 17,361Hz): 중심에서 벗어난 그릇 안 음원의 ratio 가 52kHz 때와 같아야 한다.
    # 정수 지연 사이를 선형 보간만 하면 0.90 까지 떨어져 임계 0.87 에 붙는다 (상관을 올려 뽑아서 막는다)
    n3 = off.shape[1] // 3 * 3
    dec = lambda x: x[:, :n3].reshape(4, -1, 3).mean(axis=2)
    zf3 = R.zone_metrics(dec(off), fs / 3, mics)
    zo3 = R.zone_metrics(dec(out), fs / 3, mics)
    r52, r17, o17 = float(np.median(zf["ratio"])), float(np.median(zf3["ratio"])), float(np.median(zo3["ratio"]))
    msg += f" | 1/3 스트림: (5,-3)cm ratio {r17:.3f} (52kHz {r52:.3f}), 존 밖 {o17:.3f}"
    need(r17 > 0.95 and abs(r17 - r52) < 0.03 and float(np.percentile(zf3["ratio"], 5)) > 0.92, msg)
    need(o17 < 0.6 and R.zone_summary(zo3, 0.87)["pass_frac"] < 0.1, msg)
    need(R._zone_geometry(fs, mics)["up"] == 1 and R._zone_geometry(fs / 3, mics)["up"] == 3
         and R._zone_geometry(48000.0, mics)["up"] == 1, "지연 격자 배수(up)")
    return msg


def _zone_analyse_orig(sig):
    """2026-10-02 판 tdoa_zone_sim.analyse (git 8a9c195) 와 그 상수를 그대로 옮긴 것.
    지금의 tdoa_zone_sim.analyse 는 runtime.zone_metrics 를 부르므로 비교 기준이 되지 못한다.
    (a) 의 ref_vote_hold 처럼 여기 고정해 둔다. 반환: 창별 (존 안 SRP 피크, 추정 위치의 반경)."""
    C, FS, WIN_, NFFT, MAX_LAG = 343.0, 52082, 2048, 4096, 104
    H = 0.225
    MICS = np.array([[-H, -H, 0], [H, -H, 0], [H, H, 0], [-H, H, 0]], float)
    PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    f = np.fft.rfftfreq(NFFT, 1.0 / FS)
    BAND = (f >= 200.0) & (f <= 8000.0)
    HANN = np.hanning(WIN_)[None, :]
    LAGS = np.arange(-MAX_LAG, MAX_LAG + 1)
    g = np.arange(-0.10, 0.1001, 0.005)
    zx, zy = np.meshgrid(g, g, indexing="xy")
    ZP = np.stack([zx.ravel(), zy.ravel(), np.zeros(zx.size)], 1)
    dz = np.linalg.norm(ZP[:, None, :] - MICS[None], axis=2)
    TAU_ZONE = np.array([(dz[:, i] - dz[:, j]) / C * FS for i, j in PAIRS])
    ZR = np.hypot(ZP[:, 0], ZP[:, 1])
    starts = list(range(0, sig.shape[1] - WIN_, WIN_ // 2))
    rms = np.array([np.sqrt(np.mean(sig[:, a:a + WIN_] ** 2)) for a in starts])
    gate = rms.max() * 10 ** (-25 / 20)          # 조용한 창은 뺀다
    rows = []
    for a, r in zip(starts, rms):
        if r < gate:
            continue
        w = sig[:, a:a + WIN_]
        X = np.fft.rfft((w - w.mean(axis=1, keepdims=True)) * HANN, n=NFFT, axis=1)
        sz = np.zeros(len(ZP))
        for k, (i, j) in enumerate(PAIRS):
            Rr = X[i] * np.conj(X[j])
            Rr = Rr / (np.abs(Rr) + 1e-9) * BAND
            cc = np.fft.irfft(Rr, n=NFFT)
            cc = np.concatenate([cc[-MAX_LAG:], cc[:MAX_LAG + 1]])
            sz += np.interp(TAU_ZONE[k], LAGS, cc)
        b = int(np.argmax(sz))
        rows.append((sz[b], ZR[b]))
    return np.array(rows), MICS, FS


@check("(f2) zone_metrics = 예전 tdoa_zone_sim.analyse (고정 사본)")
def check_zone_port():
    rng = np.random.default_rng(7)
    src = rng.standard_normal(1 << 15)
    worst_p, worst_r, n = 0.0, 0.0, 0
    for pos in ((0.03, 0.02, -0.12), (0.08, -0.06, -0.15), (0.6, 0.5, 0.4), (0.0, 0.05, 0.7)):   # 변기 안 2 / 세면대 쪽 / 바로 위
        mics = AP.mic_positions()
        sig = AP.simulate_array(src, np.array(pos), mics, fs=FS_ARRAY, snr_db=20.0, seed=3)
        ref, mics_ref, fs_ref = _zone_analyse_orig(sig)         # 창별 (존 피크, 추정 위치 반경)
        need(fs_ref == FS_ARRAY and np.allclose(mics_ref, mics), "고정 사본의 fs/마이크 배치가 다르다")
        got = R.zone_metrics(sig, FS_ARRAY, mics_ref)
        k = len(ref)
        # 예전 판은 마지막 시작점 하나를 세지 않았다 (range 의 끝이 n - WIN). 앞의 k 개가 같은 창이다
        need(k > 20 and len(got["peak"]) in (k, k + 1), f"창 수 {k} / {len(got['peak'])}")
        worst_p = max(worst_p, float(np.max(np.abs(got["peak"][:k] - ref[:, 0]))))
        worst_r = max(worst_r, float(np.max(np.abs(np.hypot(got["est_xy"][:k, 0], got["est_xy"][:k, 1]) - ref[:, 1]))))
        n += k
    need(worst_p < 1e-9 and worst_r < 1e-9, f"존 피크 최대 차 {worst_p:.2e}, 위치 반경 최대 차 {worst_r:.2e}")
    note = ""
    try:                                                         # 지금의 시뮬레이션이 runtime 을 부르는지도 확인해 둔다
        import tdoa_zone_sim as Z
        a = Z.analyse(sig)
        need(np.allclose(a[:, 0], got["peak"]) and np.allclose(a[:, 3], got["ratio"]),
             "tdoa_zone_sim.analyse 가 runtime.zone_metrics 와 다른 값을 낸다")
        note = ", 지금의 tdoa_zone_sim.analyse 는 zone_metrics 를 그대로 쓴다"
    except ImportError as e:
        note = f" [tdoa_zone_sim 을 불러오지 못함: {type(e).__name__}]"
    return (f"음원 4곳 창 {n}개에서 존 피크 최대 차 {worst_p:.0e}, 추정 위치 반경 최대 차 {worst_r:.0e} "
            f"(2026-10-02 판 계산과 같다){note}")


# ---------------------------------------------------------------- (g)
def _gcc_phat_orig(a, b, fs=AP.FS, max_shift=None, interp=4):
    """band 인자를 넣기 전의 array_processing.gcc_phat (2026-09-21 판) 그대로."""
    n = 1
    while n < len(a) + len(b):
        n <<= 1
    A = np.fft.rfft(a, n=n)
    B = np.fft.rfft(b, n=n)
    Rr = A * np.conj(B)
    Rr /= np.abs(Rr) + 1e-10
    cc = np.fft.irfft(Rr, n=n * interp)
    if max_shift is None:
        max_shift = n // 2
    ms = int(max_shift * interp)
    cc = np.concatenate([cc[-ms:], cc[:ms + 1]])
    lags = np.arange(-ms, ms + 1) / (fs * interp)
    return cc, lags


@check("(g) gcc_phat(band=None) = 예전 구현")
def check_gcc():
    rng = np.random.default_rng(5)
    n_case, worst = 0, 0.0
    for n in (1000, 2048, 4096, 5000):
        a, b = rng.standard_normal(n), rng.standard_normal(n)
        for ms in (None, 106, 132):
            for interp in (1, 2, 4):
                c0, l0 = _gcc_phat_orig(a, b, 52082, ms, interp)
                c1, l1 = AP.gcc_phat(a, b, 52082, ms, interp)
                c2, _ = AP.gcc_phat(a, b, 52082, ms, interp, band=None)
                need(np.array_equal(c0, c1) and np.array_equal(l0, l1) and np.array_equal(c0, c2),
                     f"n={n} max_shift={ms} interp={interp} 에서 다르다")
                worst = max(worst, float(np.max(np.abs(c0 - c1))))
                n_case += 1
    # band: 대역 밖 성분이 사라지고, 지연 추정은 그대로 맞는가
    fs, delay = 52082, 10
    s = rng.standard_normal(4096 + delay)
    a, b = s[:-delay], s[delay:]                           # a 가 b 보다 10 샘플 늦다
    cb, lb = AP.gcc_phat(a, b, fs, 132, 1, band=(200.0, 8000.0))
    need(abs(lb[int(np.argmax(cb))] * fs - delay) < 0.5, f"band 지연 추정 {lb[int(np.argmax(cb))] * fs:.1f} 샘플 (기대 10)")
    full, _ = AP.gcc_phat(a, b, fs, None, 1, band=(200.0, 8000.0))
    spec = np.abs(np.fft.rfft(np.fft.ifftshift(full[:-1])))
    f = np.fft.rfftfreq(len(full) - 1, 1.0 / fs)
    leak = float(spec[(f < 190) | (f > 8010)].max() / spec.max())
    need(leak < 1e-9, f"대역 밖 누설 {leak:.2e}")
    return f"{n_case}개 조합에서 완전히 같음(최대 차 {worst:.0e}). band=(200,8000): 대역 밖 누설 {leak:.0e}, 지연 추정 유지"


# ---------------------------------------------------------------- 마스킹
class _FakeStream:
    def __init__(self, **kw):
        self.kw = kw

    def start(self):
        pass

    def stop(self):
        pass

    def close(self):
        pass


@contextlib.contextmanager
def fake_sounddevice():
    """실제 오디오 장치를 열지 않도록 sounddevice 를 가짜로 바꿔 끼운다 (끝나면 되돌린다)."""
    old = sys.modules.get("sounddevice")
    m = types.ModuleType("sounddevice")
    m.OutputStream = _FakeStream
    sys.modules["sounddevice"] = m
    try:
        yield
    finally:
        if old is None:
            sys.modules.pop("sounddevice", None)
        else:
            sys.modules["sounddevice"] = old


@check("(i) 마스킹 엔진 drive / 페이드")
def check_masking():
    base, adapt = 10 ** (-24.0 / 20.0), 6.0
    for lv in (None, -80.0, -57.0, -45.0, -40.0, -33.0, -10.0):          # 예전 update 의 공식 그대로
        g = base
        if lv is not None:
            g *= 10 ** (np.clip((lv + 45.0) * 0.5, -adapt, adapt) / 20.0)
        need(masking.mask_gain(True, lv, base, adapt) == float(g), f"음량 공식이 달라졌다 (level {lv})")
        need(masking.mask_gain(False, lv, base, adapt) == 0.0, "꺼져 있을 때 이득이 0 이 아니다")
    with fake_sounddevice():
        e1 = masking.MaskingEngine(sr=48000)
        e2 = masking.MaskingEngine(sr=48000, gate=masking.SessionGate(hangover_s=2.0, release_s=1.5))
        e3 = masking.MaskingEngine(sr=48000, attack_s=0.1, release_s=4.0)
        k = lambda tc: 1 - np.exp(-masking.BLOCK / (48000 * tc))
        need(e1.k_up == k(0.3) and e1.k_dn == k(2.5), "gate 없이 만들면 기본 페이드(0.3s/2.5s)여야 한다")
        need(e2.k_up == k(0.3) and e2.k_dn == k(1.5), "gate 를 넘기면 그 gate 의 페이드를 따라야 한다")
        need(e3.k_up == k(0.1) and e3.k_dn == k(4.0), "attack_s/release_s 인자가 반영되지 않았다")
        need(e1.update(0.95, -40.0) is True and e2.drive(True, -40.0) is True, "update/drive 반환값")
        need(e1.target == e2.target == masking.mask_gain(True, -40.0, base, adapt) and e1.target > base,
             f"drive 와 update 의 목표 음량이 다르다 ({e1.target} vs {e2.target})")
        need(e2.gate.active is False, "drive 가 안쪽 SessionGate 를 건드렸다")
        need(e2.drive(False, -40.0) is False and e2.target == 0.0, "drive(False) 뒤 목표 음량이 0 이 아니다")
        e2.drive(True)
        need(e2.target == base, "level_db 없이 켜면 기본 음량이어야 한다")
        out = np.zeros((masking.BLOCK, 2), np.float32)
        for _ in range(200):                                # 콜백을 직접 돌려 페이드 인 확인
            e2._cb(out, masking.BLOCK, None, None)
        need(abs(e2.gain - base) / base < 1e-3 and float(np.abs(out).max()) > 0, "페이드 인 뒤 이득이 목표에 못 미친다")
        e2.drive(False)
        for _ in range(1500):
            e2._cb(out, masking.BLOCK, None, None)
        need(e2.gain < 1e-4 and float(np.abs(out).max()) == 0.0, "페이드 아웃 뒤에도 소리가 남는다")
    g = masking.SessionGate(on_thr=0.7, off_thr=0.35, hangover_s=6.0)       # 예전 게이트도 그대로 동작
    seq = [g.update(p, now=i * 0.5) for i, p in enumerate([0.1, 0.8, 0.1] + [0.0] * 30)]
    need(seq[1] and seq[13] and not seq[14] and not seq[0], "SessionGate 동작이 달라졌다")
    return (f"drive(True,-40dB) 목표 {20 * np.log10(e1.target):.1f}dBFS = update 와 같음, drive(False) 0, "
            f"페이드 0.3s/2.5s 는 gate 없이도 기본값, SessionGate 동작 유지")


# ---------------------------------------------------------------- 엔진
@check("(j) 엔진 전체 경로 / 처리 시간")
def check_engine():
    cfg, dets = product()
    try:
        y16, y52, name = real_audio()
        src = "실제 녹음"
    except Skip:
        rng = np.random.default_rng(6)
        y52 = (rng.standard_normal(FS_ARRAY * 12) * 0.05).astype(np.float32)
        y16, src = None, "합성 잡음 (실제 녹음 없음)"
    gains = np.array([0.3, 1.0, 0.5, 0.2], np.float32)
    sig4 = gains[:, None] * y52[None, :]
    eng = R.DecisionEngine(cfg, dets)
    eng.warmup()
    hop = int(round(cfg.hop_s * FS_ARRAY))
    n = min((sig4.shape[1] - FS_ARRAY) // hop + 1, 40)
    logs = {d.name: [] for d in dets}
    on, ch, dt, valid, level = [], [], [], [], []
    for i in range(n):
        w = sig4[:, i * hop:i * hop + FS_ARRAY]
        t0 = time.perf_counter()
        d = eng.step_audio(w, FS_ARRAY, WIN / SR + i * cfg.hop_s)
        dt.append(time.perf_counter() - t0)
        on.append(d.on)
        ch.append(d.channel)
        valid.append(d.valid)
        level.append(d.level_db)
        for k in logs:
            logs[k].append(d.logits[k] if d.logits else -99.0)
    need(set(ch) == {1}, f"가장 큰 채널(ch1)을 고르지 않았다: {sorted(set(ch))}")
    # 같은 로짓을 run_gate 에 넣으면 같은 결과 (평가와 실시간이 같은 코드)
    r = R.run_gate(cfg, {k: np.array(v) for k, v in logs.items()}, hop_s=cfg.hop_s, valid=np.array(valid),
                   detectors=dets, level_db=np.array(level))
    need(np.array_equal(r["on"], np.array(on)), "step_audio 와 run_gate 의 결과가 다르다")
    eng.reset()
    on2 = [eng.step_logits(WIN / SR + i * cfg.hop_s, {k: logs[k][i] for k in logs} if valid[i] else None).on
           for i in range(n)]
    need(on2 == on, "step_logits 와 step_audio 의 결과가 다르다")
    extra = ""
    if y16 is not None:                                    # stream_eval 방식(16kHz 에서 0.5초 간격 창)과 비교
        u = dets[0]
        ref = []
        for i in range(n):
            a = y16[int(i * cfg.hop_s * SR):int(i * cfg.hop_s * SR) + WIN]
            ok = len(a) == WIN and np.sqrt(np.mean(a ** 2)) >= SILENCE_RMS
            ref.append(u.logit(featurize(peak_normalize(a))) if ok else -99.0)
        ref, got = np.array(ref), np.array(logs[u.name])
        both = (ref > -90) & (got > -90)
        dl = np.abs(ref[both] - got[both])
        extra = f", 학습 경로 대비 소변 |Δ로짓| 중앙 {np.median(dl):.3f} (창 {int(both.sum())}개)"
        need(np.median(dl) <= RESAMPLE_TOL, f"엔진 경로의 로짓이 학습 경로와 다르다{extra}")
    med, mx = float(np.median(dt)), float(np.max(dt))
    slow = ""
    if med >= STEP_BUDGET_S:                               # 기능 오류가 아니다 (PC 가 바쁘면 넘는다): 실패로 치지 않는다
        slow = f" [경고: hop 의 절반({STEP_BUDGET_S * 1000:.0f}ms)을 넘는다]"
        WARNINGS.append(f"(j) 한 스텝 처리 시간 중앙 {med * 1000:.0f}ms 가 {STEP_BUDGET_S * 1000:.0f}ms 를 넘었다. "
                        "실시간에서 hop 을 건너뛸 수 있다. 다른 프로그램을 끄고 다시 재 볼 것")
    return (f"{src} {n}스텝: 채널 ch1 선택, step_audio = step_logits = run_gate, 켜진 스텝 {int(np.sum(on))}개, "
            f"한 스텝 중앙 {med * 1000:.0f}ms 최대 {mx * 1000:.0f}ms{slow}{extra}")


# ---------------------------------------------------------------- live_demo 판정 루프
# 보드 / 화면 / 오디오 장치 없이 live_demo.Pipeline 만 돌린다. 입력은 가짜 입력원(샘플 수만 맞는 잡음),
# 판정은 runtime.ProductGate 를 그대로 쓰되 오디오 대신 대본(시각 -> 로짓)을 읽는 엔진, 출력은 명령만 적는 가짜 장치다.
# 시계는 live_demo.FileClock (기다리지 않는다).
LIVE_FS = 2000.0


def _live_parts():
    import live_demo as L

    class FakeSource(L.Source):
        """gaps 의 구간에는 샘플을 넣지 않는다 (시리얼이 멈춘 상황). hop 격자에 맞춰 준다."""
        kind = "fake"

        def __init__(self, gaps=()):
            super().__init__(1, LIVE_FS, LIVE_FS)
            self.rate = ("file", LIVE_FS, None)
            self.connected = True
            self.gaps = list(gaps)
            self.t_fed = 0.0
            self.rng = np.random.default_rng(0)

        def start(self):
            pass

        def feed_until(self, t):
            n = int(round(t * LIVE_FS)) - int(round(self.t_fed * LIVE_FS))
            if n > 0 and not any(a <= self.t_fed and t <= b for a, b in self.gaps):
                self.ring.push(self.rng.standard_normal((n, 1)).astype(np.float32) * 0.01)
                self.rx += n
            self.t_fed = float(t)

    class ScriptEngine:
        """runtime.ProductGate + 대본. fail 구간에는 step_audio 가 예외를 내고, block=(시각, 초)면 그 hop 에서 멈춘다."""

        def __init__(self, cfg, logit_at, fail=(), block=None):
            self.cfg = cfg
            self.gate = R.ProductGate(cfg, {"x": 0.0})
            self.detectors = self.gate.rules
            self.logit_at, self.fail, self.block = logit_at, list(fail), block

        def reset(self):
            self.gate.reset()

        def step_audio(self, sig, fs, t, mics=None):
            if sig is None:
                d = self.gate.step(t, None)
                d.valid = False
                return d
            if any(a <= t < b for a, b in self.fail):
                raise RuntimeError("가짜 판정 오류")
            if self.block is not None and abs(t - self.block[0]) < 1e-9:
                time.sleep(self.block[1])
            d = self.gate.step(t, {"x": float(self.logit_at(t))}, -40.0)
            d.valid, d.channel = True, 0
            return d

    class FakeMasker:
        def __init__(self):
            self.calls = []                                # (명령을 내린 스레드, 켜라/꺼라, 레벨)
            self.stopped = False

        def drive(self, on, level_db=None):
            self.calls.append((threading.current_thread().name, bool(on), level_db))
            return on

        def stop(self):
            self.stopped = True

    return L, FakeSource, ScriptEngine, FakeMasker


@contextlib.contextmanager
def live_output(block=None):
    """live_demo 의 출력(say -> 출력 스레드 -> print)을 가로채 줄 목록에 모은다.
    block(Event)을 주면 그 Event 가 켜질 때까지 print 가 돌아오지 않는다 (콘솔이 멈춘 상황)."""
    import live_demo as L
    lines = []

    def fake_print(*a, **k):
        if block is not None:
            block.wait()
        lines.append(" ".join(str(x) for x in a))
    L.print = fake_print
    try:
        yield lines
    finally:
        if block is not None:
            block.set()
        L.OUT.drain(3.0)
        del L.print


def run_live(cfg, logit_at, seconds, gaps=(), fail=(), block=None, max_mask_s=180.0, masker=True, on_hop=None):
    """가짜 입력으로 Pipeline 을 seconds 초(스트림 시각) 돌린다. 반환 (pipe, 마스킹 장치, hop 목록, 끝났는가)."""
    L, FakeSource, ScriptEngine, FakeMasker = _live_parts()
    src = FakeSource(gaps)
    m = FakeMasker() if masker else None
    pipe = L.Pipeline(ScriptEngine(cfg, logit_at, fail, block), src, AP.mic_positions(), masker=m,
                      clock=L.FileClock(src), max_mask_s=max_mask_s)
    hops = []

    def cb(h):
        hops.append(h)
        if on_hop is not None:
            on_hop(h)
    th = threading.Thread(target=pipe.run, kwargs=dict(on_hop=cb, max_s=seconds), daemon=True, name="loop")
    th.start()
    th.join(20.0)
    done = not th.is_alive()
    pipe.stop.set()
    return pipe, m, hops, done


def _spans(hops, key):
    """hop 목록 -> key(h) 가 참인 구간 [(시작, 끝)]. 끝 = 처음으로 거짓이 된 hop 의 시각 (끝까지 참이면 None)."""
    out, t0 = [], None
    for h in hops:
        if key(h) and t0 is None:
            t0 = h.t
        elif not key(h) and t0 is not None:
            out.append((t0, h.t))
            t0 = None
    if t0 is not None:
        out.append((t0, None))
    return out


@check("(k1) live_demo: 입력이 끊기면 세션을 닫는다")
def check_live_stall():
    cfg = gate_cfg(6.0, 15.0)                               # 제품과 같은 유지 6초 / 최소 15초, 투표 2/3
    with live_output() as lines:
        pipe, m, hops, done = run_live(cfg, lambda t: 1.0, 26.0, gaps=[(8.0, 20.0)])
    L = sys.modules["live_demo"]
    need(done and not pipe.dead, f"판정 루프가 끝나지 않았다 (dead={pipe.dead})")
    on = _spans(hops, lambda h: h.on)
    mask = _spans(hops, lambda h: h.mask)
    st = {h.t: h.status for h in hops}
    need(st[8.5] == L.ST_STALL and st[20.5] == L.ST_FILL and st[21.0] == L.ST_OK, f"hop 상태: 8.5 {st[8.5]!r}, 20.5 {st[20.5]!r}")
    # 마지막으로 판정한 hop 이 8.0초. 3초를 넘긴 첫 hop(11.5초)에 닫는다. 그대로 두면 최소 세션 때문에 16.5초까지 켜져 있다
    need(on == [(1.5, 11.5), (21.5, None)] and mask == on, f"세션 {on}, 마스킹 명령 {mask} (기대 1.5~11.5, 21.5~)")
    need(pipe.n_input_off == 1 and any("세션을 닫았습니다" in x for x in lines), "입력 없음으로 닫았다는 집계/메시지가 없다")
    need(m.calls[-1][1] is False, "루프가 끝난 뒤 마지막 마스킹 명령이 '끔' 이 아니다")
    # 파일이 끝난 것은 고장이 아니다: 닫지 않고 유지 시간이 다할 때까지 간다 (최소 세션 15초)
    L2, FakeSource, ScriptEngine, FakeMasker = _live_parts()

    class Ending(FakeSource):
        def feed_until(self, t):
            if t > 6.0 + 1e-9:
                self.ended, self.connected, self.tail_cut = True, False, False
                self.t_fed = float(t)
                return
            super().feed_until(t)
    src = Ending()
    p2 = L.Pipeline(ScriptEngine(cfg, lambda t: 1.0), src, AP.mic_positions(), masker=None, clock=L.FileClock(src))
    h2 = []
    with live_output():
        p2.run(on_hop=h2.append)
    on2 = _spans(h2, lambda h: h.on)
    need(on2 == [(1.5, 16.5)] and p2.n_input_off == 0 and h2[-1].status == L.ST_END,
         f"파일 끝: 세션 {on2}, 입력 없음으로 닫음 {p2.n_input_off}회 (기대 1.5~16.5, 0회)")
    return (f"8.0초에 입력이 끊기면 {on[0][1]:g}초에 세션을 닫고 마스킹을 끈다 (그대로 두면 최소 세션 때문에 16.5초), "
            f"20초에 돌아오면 {on[1][0]:g}초에 다시 연다. 파일이 끝난 경우는 닫지 않는다 (1.5~16.5초)")


@check("(k2) live_demo: 연속 오류 / 시간 제한")
def check_live_safety():
    cfg = gate_cfg(6.0, 15.0)
    with live_output() as lines:
        pipe, m, hops, done = run_live(cfg, lambda t: 1.0, 10.0, fail=[(5.0, 7.0)])
    L = sys.modules["live_demo"]
    need(done and not pipe.dead, "판정 루프가 끝나지 않았다")
    mask = {h.t: h.mask for h in hops}
    # 5.0 / 5.5 초의 오류 두 번은 버티고, 세 번째(6.0초)에 끈다. 7.0초에 판정이 돌아오고 7.5초에 다시 연다
    need([mask[t] for t in (4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5)] == [True, True, True, False, False, False, True],
         f"오류 구간의 마스킹 명령 {[(t, mask[t]) for t in (4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5)]}")
    need(pipe.n_err == 4 and pipe.n_err_off == 1 and any("강제로 껐습니다" in x for x in lines), "오류 집계/메시지")
    with live_output() as lines2:
        p2, m2, h2, done2 = run_live(cfg, lambda t: 1.0, 12.0, max_mask_s=5.0)
    need(done2 and _spans(h2, lambda h: h.mask) == [(1.5, 6.5)] and _spans(h2, lambda h: h.on) == [(1.5, None)],
         f"시간 제한: 마스킹 {_spans(h2, lambda h: h.mask)}, 세션 {_spans(h2, lambda h: h.on)} (기대 1.5~6.5, 1.5~)")
    need(p2.n_limit_off == 1 and h2[-1].note == "시간 제한" and any("이어졌습니다" in x for x in lines2), "시간 제한 집계/메시지")
    return ("판정 오류 2번까지는 유지, 3번째에 마스킹을 끄고 게이트를 비운다(복구 뒤 다시 연다). "
            "마스킹이 --max-mask-s(5초)를 넘으면 그 세션 동안 마스킹만 끈다")


@check("(k3) live_demo: 콘솔이 멈춰도 마스킹이 꺼진다")
def check_live_frozen_console():
    """Windows 콘솔에서 글자를 드래그해 선택하면 print 가 돌아오지 않는다. 그동안에도 판정 루프는 돌아야 하고,
    끄는 명령은 메시지보다 먼저 나가야 한다. (예전에는 감시 스레드가 '끕니다' 를 찍다가 막혀 끄지 못했다.)"""
    cfg = gate_cfg(6.0, 15.0)
    L = sys.modules.get("live_demo") or _live_parts()[0]
    # (1) 화면 없는 모드처럼 hop 마다 한 줄 찍는데 콘솔이 멈춰 있다: 루프가 끝까지 돌고, 입력이 끊기면 닫는다
    frozen = threading.Event()
    with live_output(block=frozen) as lines:
        pipe, m, hops, done = run_live(cfg, lambda t: 1.0, 14.0, gaps=[(6.0, 99.0)],
                                       on_hop=lambda h: L.say(f"hop {h.t:.1f}"))
        need(done, "콘솔이 멈추자 판정 루프도 멈췄다")
        need(len(lines) == 0, "막힌 print 가 돌아왔다 (시험이 잘못됐다)")
        need(len(hops) == 28 and _spans(hops, lambda h: h.mask) == [(1.5, 9.5)] and m.calls[-1][1] is False,
             f"콘솔이 멈춘 동안: hop {len(hops)}개, 마스킹 {_spans(hops, lambda h: h.mask)} (기대 28개, 1.5~9.5)")
        frozen.set()
        need(L.OUT.drain(3.0) and any("세션을 닫았습니다" in x for x in lines) and "hop 14.0" in lines,
             "콘솔이 풀린 뒤에 밀린 줄이 찍히지 않았다")
    # (2) 판정 루프가 한 hop 에서 멈추고(1.6초) 콘솔도 멈춰 있다: 감시 스레드가 끈다
    old = L.WATCHDOG_S
    L.WATCHDOG_S = 0.3
    frozen = threading.Event()
    try:
        with live_output(block=frozen) as lines:
            pipe, m, hops, done = run_live(cfg, lambda t: 1.0, 5.0, block=(3.0, 1.6))
            need(done and pipe.n_watchdog >= 1, f"감시 스레드가 움직이지 않았다 (감시 {pipe.n_watchdog}회)")
            i_watch = [i for i, c in enumerate(m.calls) if c[0] != "loop"]
            need(i_watch and m.calls[i_watch[0]][1] is False and m.calls[i_watch[0] - 1][1] is True,
                 "루프가 멈춘 동안 감시 스레드가 끄는 명령을 내리지 않았다")
            need(len(lines) == 0, "막힌 print 가 돌아왔다 (시험이 잘못됐다)")
            frozen.set()
            need(L.OUT.drain(3.0) and any("[감시]" in x for x in lines), "감시 메시지가 찍히지 않았다")
    finally:
        L.WATCHDOG_S = old
    # (3) 큐가 차면 버리고 센다 (판정이 출력보다 먼저다)
    c = L.Console(maxsize=5)
    gate = threading.Event()
    L.print = lambda *a, **k: gate.wait()
    try:
        t0 = time.perf_counter()
        for i in range(50):
            c.say(f"줄 {i}")
        dt = time.perf_counter() - t0
        need(dt < 0.5 and c.dropped >= 44, f"say 가 막혔거나 버린 줄을 세지 않았다 ({dt:.2f}s, 버림 {c.dropped})")
    finally:
        gate.set()
        c.drain(2.0)
        del L.print
    return ("print 가 돌아오지 않아도 판정 루프는 끝까지 돌고(28 hop) 입력이 끊기면 닫는다. 루프가 멈추면 감시 스레드가 "
            "메시지보다 먼저 끈다. 출력 큐가 차면 버리고 센다")


# ---------------------------------------------------------------- 지금 배치 (array_config.json)
@check("(l1) 지금 배치의 존 지표 / 화면 위치추정 (array_config.json)")
def check_layout_zone():
    import live_demo as L
    arr = R.load_array_config()
    mics, zone, fs = arr["mics"], arr["zone"], FS_ARRAY
    zc, half = zone["center"], zone["half"]
    need(len(mics) == 4 and np.all(np.abs(arr["polarity"]) == 1) and np.allclose(np.abs(arr["gains"]) > 0, True),
         "array_config.json: 마이크 4개, 극성 ±1, 이득 > 0 이어야 한다")
    g = R._zone_geometry(fs, mics, zone)
    dmax = max(float(np.linalg.norm(mics[i] - mics[j])) for i, j in g["pairs"])
    need(g["max_lag"] >= dmax / AP.C * fs, f"상관을 보는 최대 지연 {g['max_lag']} 샘플이 대각선 지연 {dmax / AP.C * fs:.0f} 샘플보다 짧다")
    need(abs(g["zp"][:, 0].min() - (zc[0] - half)) < 1e-9 and abs(g["zp"][:, 1].max() - (zc[1] + half)) < 1e-9,
         "존 격자가 center_m ± half_m 이 아니다")
    rim = R._zone_geometry(fs, AP.mic_positions())             # mics 만 주면 예전 림 배치의 존이어야 한다
    need(abs(rim["zp"][:, 0].max() - R.ZONE_HALF) < 1e-9 and len(rim["zp"]) == 41 * 41, "mics 만 준 호출의 존이 바뀌었다")
    rng = np.random.default_rng(11)
    src = rng.standard_normal(1 << 15)
    inside = zc + np.array([0.6 * half, -0.4 * half, 0.0])
    outside = zc + np.array([3.0 * half, 2.0 * half, 0.0])
    sim = lambda p: AP.simulate_array(src, np.asarray(p, float), mics, fs=fs, snr_db=30.0, seed=1)
    s_c, s_in, s_out = sim(zc), sim(inside), sim(outside)
    z_c, z_in, z_out = (R.zone_metrics(s, fs, mics, zone) for s in (s_c, s_in, s_out))
    z_def = R.zone_metrics(s_in, fs)                           # 아무것도 안 주면 지금 배치
    need(np.array_equal(z_def["ratio"], z_in["ratio"]) and np.array_equal(z_def["est_xy"], z_in["est_xy"]),
         "zone_metrics(sig, fs) 가 array_config.json 의 배치를 쓰지 않는다")
    e_c = float(np.median(np.hypot(*(z_c["est_xy"] - zc[:2]).T)))
    e_in = float(np.median(np.hypot(*(z_in["est_xy"] - inside[:2]).T)))
    msg = (f"존 중심: ratio {np.median(z_c['ratio']):.3f} 위치오차 {e_c * 100:.1f}cm | 존 안 {inside[0] * 100:+.0f},{inside[1] * 100:+.0f}cm: "
           f"ratio {np.median(z_in['ratio']):.3f} 오차 {e_in * 100:.1f}cm | 존 밖 {outside[0] * 100:+.0f},{outside[1] * 100:+.0f}cm: "
           f"ratio {np.median(z_out['ratio']):.3f}")
    need(np.median(z_c["ratio"]) > 0.95 and e_c <= 0.01, msg)
    need(np.median(z_in["ratio"]) > 0.9 and e_in <= 0.015, msg)
    need(np.median(z_out["ratio"]) < 0.6 and R.zone_summary(z_out, 0.87)["pass_frac"] < 0.1, msg)
    # 쌍별 지연: 존 중심의 음원이면 기하에서 계산한 값과 한 샘플 안
    d0 = np.linalg.norm(zc[None, :] - mics, axis=1)
    exp = np.array([(d0[i] - d0[j]) / AP.C for i, j in z_c["pairs"]])
    lag_err = float(np.max(np.abs(np.median(z_c["pair_lag_s"], axis=0) - exp)) * fs)
    need(lag_err <= 1.0, f"쌍별 지연이 기하와 {lag_err:.1f} 샘플 다르다")
    # 극성이 뒤집힌 채널: 그 채널이 낀 쌍은 음의 봉우리가 더 크다
    flip = s_c.copy()
    flip[2] *= -1.0
    zf = R.zone_metrics(flip, fs, mics, zone)
    inv = np.mean(-zf["pair_neg"] > zf["pair_peak"], axis=0)
    has2 = np.array([2 in p for p in zf["pairs"]])
    need(inv[has2].min() > 0.9 and inv[~has2].max() < 0.1, f"극성 반대 채널을 쌍 상관의 부호로 가르지 못한다 ({np.round(inv, 2)})")
    # 화면용 위치추정: 탐색 격자가 마이크 정사각 전체, 최대 지연이 대각선보다 길다
    sm = L.SrpMap(mics, fs, z=float(zc[2]))
    need(sm.ms / fs >= dmax / AP.C and abs(sm.half - float(np.max(np.abs(mics[:, :2])))) < 1e-9, "SrpMap 격자 / 최대 지연")
    p_out, _ = sm.locate(s_out[:, 8000:8000 + sm.n])
    e_srp = float(np.hypot(p_out[0] - outside[0], p_out[1] - outside[1]))
    need(e_srp <= 0.02, f"SrpMap 이 존 밖 음원을 {e_srp * 100:.1f}cm 틀리게 찍는다")
    return msg + f" | 쌍별 지연 오차 {lag_err:.1f}샘플, 극성 반대 채널 판별, 화면 위치추정 오차 {e_srp * 100:.1f}cm (격자 {len(sm.grid)}점)"


@check("(l2) array_check: 채널 수치 / 극성 / 시간표 맞추기 / 항목 채점")
def check_array_check():
    import tempfile
    import array_check as A
    fs = FS_ARRAY
    rng = np.random.default_rng(12)
    # 채널 수치: 백색잡음 -60dBFS 의 대역 레벨, 120Hz 험, 펄스
    t = np.arange(fs) / fs
    noise = rng.standard_normal(fs) * 1e-3
    s0 = A.chan_stats(noise, fs)
    exp_band = -60.0 + 10 * np.log10((A.BAND[1] - A.BAND[0]) / (fs / 2.0))
    need(abs(s0["band"] - exp_band) < 0.5 and abs(s0["rms"] + 60.0) < 0.3 and s0["pulse"] == 0,
         f"잡음 창: 대역 {s0['band']:.1f} (기대 {exp_band:.1f}), RMS {s0['rms']:.1f}, 펄스 {s0['pulse']:.0f}")
    s1 = A.chan_stats(noise + 1e-3 * np.sqrt(2) * np.sin(2 * np.pi * 120 * t), fs)
    need(abs(s1["hum"][A.HUM_HZ.index(120.0)] + 60.0) < 0.5 and s1["hum"][0] < -85, f"험 {s1['hum']}")
    pul = noise.copy()
    for k in range(56):
        i = int((k + 0.5) * fs / 56)
        pul[i:i + 30] += 0.02 * np.hanning(30)
    s2 = A.chan_stats(pul, fs)
    need(abs(s2["pulse"] - 56) <= 2 and s2["crest"] > s0["crest"] + 4, f"펄스 {s2['pulse']:.0f}회/초, 파고율 {s2['crest']:.1f}dB (잡음만 {s0['crest']:.1f}dB)")
    # 극성: 존 중심의 음원, ch2 를 뒤집고 ch1 은 잡음만 (죽은 채널)
    arr = R.load_array_config()
    src = rng.standard_normal(6 * fs)
    sig = AP.simulate_array(src, arr["zone"]["center"], arr["mics"], fs=fs, snr_db=30.0, seed=2)
    sig *= 0.05 / np.sqrt(np.mean(sig ** 2))
    sig[2] *= -1.0
    sig[1] = rng.standard_normal(sig.shape[1]) * 1e-4
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "pol.wav")
        sf.write(p, np.clip(np.round(sig.T * 32768), -32768, 32767).astype(np.int16), fs, subtype="PCM_16")
        rec = A.Recording(p)
        need(rec.nch == 4 and abs(rec.dur - 6.0) < 0.01 and rec.win(0, 10).dtype == np.float32, "Recording")
        signs, _, _ = A.detect_polarity(rec, arr)
    need(signs is not None and signs[0] == 1 and signs[3] == 1 and signs[2] == -1 and not np.isfinite(signs[1]),
         f"극성 판별 {signs} (기대: 같음, 판단 불가, 반대, 같음)")
    # 시간표 맞추기: 켜짐/꺼짐 무늬를 7.3초 밀고 바닥 잡음을 얹는다. 다른 무늬와는 맞지 않아야 한다
    def pattern(seed, n=6000):
        r = np.random.default_rng(seed)
        e, i = np.full(n, -90.0), 300
        while i < n - 600:
            d = int(r.integers(60, 500))
            e[i:i + d] = -20.0 + r.normal(0, 3, min(d, n - i))
            i += d + 75
        return e
    ref, other = pattern(1), pattern(2)
    recd = np.r_[np.full(365, -70.0), np.maximum(ref[:3000] - 25.0, -70.0)] + rng.normal(0, 1.0, 3365)
    t0, score, side = A.align(recd, ref)
    _, score_o, side_o = A.align(recd, other)
    need(abs(t0 - 7.3) < 0.03 and score > 0.8 and score >= A.ALIGN_MIN_RATIO * max(side, score_o),
         f"맞추기: {t0:.2f}초 (기대 7.30), 점수 {score:.2f}, 다른 자리 {side:.2f}, 다른 무늬 {score_o:.2f}")
    # 항목 채점: 그 항목에 걸친 창만 본다
    cfg = gate_cfg()
    rules = [R.Rule("x", 0.0, (2, 3))]
    tt = 1.0 + 0.5 * np.arange(60)
    z = np.full(60, -5.0)
    z[[20, 21]] = 3.0                                          # 창 끝 11.0, 11.5초
    ok = np.ones(60, bool)
    hit = A.item_result(cfg, rules, tt, {"x": z}, ok, 9.0, 13.0)
    miss = A.item_result(cfg, rules, tt, {"x": z}, ok, 13.0, 20.0)
    one = A.item_result(cfg, rules, tt, {"x": z}, ok, 11.2, 14.0)      # 검출 하나만 걸친다: 2/3 투표가 안 된다
    need(hit["opened_by"] == "x" and abs(hit["latency"] - 2.5) < 1e-6 and miss["opened_by"] == "" and one["opened_by"] == ""
         and A.item_result(cfg, rules, tt, {"x": z}, ok, 100.0, 110.0) is None, f"항목 채점 {hit} {miss} {one}")
    return (f"잡음 대역 {s0['band']:.1f}dBFS(기대 {exp_band:.1f}), 험 -60dBFS 측정, 펄스 {s2['pulse']:.0f}회/초, "
            f"극성 [같음, ?, 반대, 같음], 시간표 {t0:.2f}초 (점수 {score:.2f}, 다른 무늬 {score_o:.2f}), 항목 채점 3가지")


# ---------------------------------------------------------------- 실행
def main():
    print("=" * 100)
    print("제품 판정 경로 자체 점검  (runtime.py / product_gate.json / masking.py / array_processing.py / live_demo.py)")
    print("=" * 100)
    t_all = time.time()
    n_ok = n_fail = n_skip = 0
    for name, fn in CHECKS:
        t0 = time.time()
        try:
            msg = fn()
            tag = "OK  "
            n_ok += 1
        except Skip as e:
            msg, tag = f"건너뜀: {e}", "SKIP"
            n_skip += 1
        except AssertionError as e:
            msg, tag = str(e), "FAIL"
            n_fail += 1
        except Exception as e:                              # 점검 자체가 죽어도 나머지는 돌린다
            msg, tag = f"예외 {type(e).__name__}: {e}", "FAIL"
            n_fail += 1
        print(f"[{tag}] {name}: {msg}  ({time.time() - t0:.1f}s)", flush=True)
    print("-" * 100)
    for w in WARNINGS:
        print(f"[경고] {w}")
    print(f"통과 {n_ok} / 실패 {n_fail} / 건너뜀 {n_skip}   ({time.time() - t_all:.1f}s)")
    if n_fail:
        print("실패한 항목이 있습니다.")
        sys.exit(1)


if __name__ == "__main__":
    main()
