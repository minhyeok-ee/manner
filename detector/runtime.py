"""
제품 판정 경로 (평가 / 실시간 / 녹음 재생이 함께 쓰는 단 하나의 경로)
======================================================================
[왜] 지금까지는 '수치를 잰 게이트'(stream_eval 의 vote+hold)와 '데모가 쓰는 게이트'
     (masking.SessionGate)가 달랐고, 분류기 입력도 학습과 달랐다(빔 + resample_poly).
     그래서 보고한 수치가 실제 동작을 설명하지 못했다. 판정은 이 파일 한 곳에서만 한다.
     stream_eval.py(평가), live_demo.py(실시간), replay_array.py(녹음 재생)는 여기 함수를 부른다.
     설정도 한 곳이다: product_gate.json.

[창 하나의 흐름]  (hop_s = 0.5초마다)
     4채널 창 (스트림의 '실제' 샘플레이트로 1.000초)
       -> select_channel    채널 하나 고르기. 기본은 RMS 가 가장 큰 채널
                            (빔은 조준이 2cm 만 틀려도 소변 재현율이 76% -> 50% 로 떨어졌다)
       -> to_model_window   16kHz 리샘플(soxr_hq, 학습의 librosa.load 와 같은 필터),
                            피크 0.95 정규화, 무음(RMS < SILENCE_RMS) 판정
       -> features          126차원 (finalize_model.featurize). 한 번 계산해 모든 검출기가 같이 쓴다
       -> score             검출기별 로짓 (각자의 scaler)
       -> ProductGate.step  세션 게이트

[게이트 규칙]  시각 t 는 부르는 쪽이 넘긴다. 이 안에서는 벽시계를 보지 않는다.
               (그래야 저장된 점수를 돌리는 평가와 실시간이 글자 그대로 같은 코드가 된다.)
     검출(hit) : 로짓 >= 임계값
     트리거    : 최근 m개 창 중 n개 이상 검출  또는  (instant_margin 이 있으면) 로짓 >= 임계값 + margin
                 (투표는 지금 창이 검출이 아니어도 성립한다: 앞의 두 창이 검출이면 2/3)
     세션      : 트리거가 세션을 열고 갱신한다. 열려 있는 동안에는 어느 검출기든 검출 1개가 갱신한다.
     켜짐      : (t - 마지막 갱신) <= hangover_s  또는  (t - 세션 시작) < min_session_s
     음량      : 세션을 연 창의 입력 레벨(마스킹 음이 나오기 전)을 세션이 끝날 때까지 기억한다.
                 앞 세션이 끝난 지 LEVEL_CARRY_S 초 안에 다시 열리면 앞 세션의 레벨을 물려받는다
                 (그 창에는 꺼져 가는 마스킹 음이 섞여 있어서, 새로 재면 마스킹 음 자신의 크기를 따라간다).
                 물려받는 것은 그 값을 잰 지 LEVEL_MAX_AGE_S 초 안일 때뿐이다. 세션이 끝나자마자 다시 열리는
                 일이 이어져도 맨 처음 잰 값을 끝없이 쓰지 않는다 (넘으면 그 창에서 새로 잰다).
     hangover 3초 / min_session 0 / 투표 2-of-3 / margin 없음 / 검출기 1개이면
     stream_eval.gate(hit, "vote+hold") 와 완전히 같다 (selfcheck.py 가 확인한다).

     min_session_s 가 있는 이유: 마스킹 음이 켜지면 검출기가 소변을 거의 못 본다
     (마스킹 음이 소변과 같은 크기일 때 재현율 80% -> 약 13%). 검출이 끊겨도 한 번 열린 세션은
     최소 시간만큼 유지한다 (라벨된 소변 길이: 중앙 9.9초, 90% 23.5초).

[존 게이트]  zone.enabled 가 true 이고 4채널 창이 들어오면, '변기 안에서 온 소리인가'를
     zone_metrics 의 ratio 로 판정해서 세션을 '여는 것'만 막는다 (이미 열린 세션의 갱신은 막지 않는다:
     마스킹 음이 나오는 동안에는 ratio 가 흐려진다). 시뮬레이션으로만 정한 값이라 기본은 꺼 둔다.
     존 판정은 '그 창의 검출'에 붙는다. 세션을 여는 투표에는 존 밖으로 판정되지 않은 창의 검출만 세고,
     즉시 트리거도 그 창이 존 밖이면 열지 못한다. 그래서 존 밖 검출 두 개 뒤에 입력이 끊긴 hop 이나
     검출이 아닌 창이 와도 (그 창에는 막을 존 판정이 없지만) 세션이 열리지 않는다.
     존 판정이 없는 창(zone_ok=None: 모노 입력 등)의 검출은 막지 않는다.
     확인된 범위: 시뮬레이션의 '변기 안' 음원은 어레이 중심에서 6cm 안이다. 자유음장 계산으로는 중심에서
     8cm 까지 통과하고 12cm 부터는 그릇 안이어도 떨어진다 (존 격자가 ±ZONE_HALF 이기 때문). 200~1000Hz 에만
     에너지가 있는 소리도 떨어진다. 켜기 전에 실제 림 녹음으로 replay_array.py 의 [4] 를 볼 것.
     (위 숫자는 예전 림 배치(45cm 정사각, 존 = 중심 ±10cm)의 것이다. 2026-11-13 부터 마이크는 1m x 1m 부스의
     네 모서리에 있고, 존은 array_config.json 의 zone(중심 center_m, 반폭 half_m)에서 읽는다. 지금은 소리가
     정중앙에서 난다고 보고 중심을 (0, 0) 으로 둔다. 새 배치의 ratio 기준은 array_check.py 로 실제 녹음을 보고 정한다.)

[쓰는 법]
     eng = DecisionEngine()                       # product_gate.json + 모델 로드
     d = eng.step_audio(sig4, fs, t)              # sig4: (채널, 샘플), t: 창 끝 시각(초)
     d.on, d.opened_now, d.session_level_db ...
     eng.step_audio(None, fs, t)                  # 새 샘플이 없던 hop (스트림 끊김): 시간만 흘려 보낸다
     run_gate(cfg, {"urine": 로짓배열, "fart": 로짓배열})   # 저장된 점수로 같은 게이트를 돈다
     hop_windows(샘플 수, fs, hop_s)              # 녹음 파일을 훑을 때의 창 격자 (도구들이 같이 쓴다)
     apply_gain_cal(sig4)                         # 어레이 녹음의 채널 이득 보정 (도구들이 같이 쓴다)

이 모듈은 serial / pyqtgraph / sounddevice 를 임포트하지 않고 스레드도 만들지 않는다.
ProductGate / DecisionEngine 은 스레드 하나에서만 부른다.
"""

import os
import json
import math
import dataclasses
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import joblib
import librosa

import paths
from build_dataset import SR, WIN, SILENCE_RMS, peak_normalize
from finalize_model import featurize
from array_processing import delay_and_sum, mic_positions, C

HOP_S = 0.5                       # 판정 간격(초). 학습/평가와 같은 값
N_DIM = 126                       # 특징 차원
PEAK_TARGET = 0.95                # 학습 전처리(build_dataset.peak_normalize)의 목표 피크
EPS_T = 1e-6                      # 시간 비교 여유. hop 의 배수가 정수 스텝처럼 동작하게 한다
RES_TYPE = "soxr_hq"              # librosa.load 의 기본 리샘플러 (학습 데이터가 거친 필터)
BEAM_AIM = (0.0, 0.0, 0.15)       # classifier_input "beam" 의 고정 조준점 (어레이 중심 위 15cm)
LEVEL_CARRY_S = 5.0               # 세션이 끝난 뒤 이 시간 안에 다시 열리면 앞 세션의 입력 레벨을 물려받는다
                                  # (마스킹 음 페이드아웃 시상수 2.5초의 두 배)
LEVEL_MAX_AGE_S = 60.0            # 물려받는 레벨은 잰 지 이 시간 안일 때만 쓴다. 넘으면 새로 잰다
                                  # (라벨된 소변 길이의 90% 가 23.5초다. 1분이 넘으면 다른 사건으로 본다)

CONFIG_PATH = os.path.join(paths.ROOT, "product_gate.json")
ARRAY_CONFIG_PATH = os.path.join(paths.ROOT, "array_config.json")

# 존 지표 (펌웨어 firmware/lib/tdoa/tdoa.c 와 같은 방식. 2026-10-02 판 tdoa_zone_sim.analyse 에서 옮겼고,
# selfcheck (f2) 가 그 판의 고정 사본과 비교한다. 지금의 tdoa_zone_sim.py 는 거꾸로 이 모듈을 부른다.)
ZONE_FS_REF = 52082.0             # 아래 창 길이와 지연 격자의 기준 샘플레이트
ZONE_WIN_REF = 2048               # 창 길이 (52kHz 에서 약 39ms). 샘플레이트에 비례해 늘리고 줄인다
ZONE_BAND = (200.0, 8000.0)       # PHAT 대역 (Hz)
ZONE_HALF = 0.10                  # 존 격자 반폭 (m). 예전 림 배치(45cm)의 값. 지금 배치의 값은 array_config.json 의 zone
ZONE_STEP = 0.005                 # 존 격자 간격 (m)
ZONE_MAX_POINTS = 40000           # 존 격자점 수의 상한 (한 변 200점). 넘으면 설정 오류로 본다
ZONE_SKIP_DB = 25.0               # 가장 큰 창보다 이만큼 조용한 창은 건너뛴다
ZONE_LAG_MARGIN = 1.075           # 상관을 보는 최대 지연 = 가장 먼 마이크 쌍의 지연 x 이 값. 45cm 어레이에서
                                  # 약 2.0ms (52,082Hz 에서 104 샘플, 펌웨어 tdoa.c 는 48kHz 에서 96 샘플),
                                  # 1m 부스(대각선 1.41m)에서 약 4.4ms (231 샘플)


class ConfigError(ValueError):
    """product_gate.json 이 잘못됐을 때."""


# ====================================================================== 설정
@dataclass(frozen=True)
class DetectorConfig:
    """검출기 하나의 설정. 임계값은 op(번들의 thresholds_logit 키) 또는 prob_threshold(확률) 중 하나."""
    name: str
    model: str
    op: Optional[str] = None
    prob_threshold: Optional[float] = None
    vote: Tuple[int, int] = (1, 1)             # (n, m): 최근 m개 창 중 n개 이상
    instant_margin: Optional[float] = None     # 로짓이 임계값 + 이 값 이상이면 창 1개로 트리거


@dataclass(frozen=True)
class ZoneConfig:
    enabled: bool = False
    ratio_thr: float = 0.87                    # 창(약 39ms) 하나가 '변기 안'으로 통과하는 ratio
    min_frac: float = 0.5                      # 1초 안의 창 중 이 비율 이상 통과해야 세션을 연다


@dataclass(frozen=True)
class GateConfig:
    hop_s: float
    hangover_s: float
    min_session_s: float
    classifier_input: str
    detectors: Tuple[DetectorConfig, ...]
    zone: ZoneConfig = ZoneConfig()
    tuned: dict = field(default_factory=dict)  # 값의 근거 기록 (동작에는 쓰지 않는다)
    path: Optional[str] = None                 # 읽어 온 파일 (dict 로 만들었으면 None)

    @property
    def names(self):
        return [d.name for d in self.detectors]

    def detector(self, name):
        for d in self.detectors:
            if d.name == name:
                return d
        raise KeyError(f"설정에 '{name}' 검출기가 없습니다 (있는 것: {self.names})")

    def replace(self, **kw):
        """일부 값만 바꾼 새 설정 (평가에서 조건을 바꿔 볼 때)."""
        return _check_config(dataclasses.replace(self, **kw))

    def with_detector(self, name, **kw):
        """검출기 하나의 값만 바꾼 새 설정. 예: cfg.with_detector("fart", prob_threshold=0.98)"""
        self.detector(name)
        dets = tuple(_check_detector(dataclasses.replace(d, **kw)) if d.name == name else d
                     for d in self.detectors)
        return dataclasses.replace(self, detectors=dets)

    def only(self, *names):
        """고른 검출기만 남긴 새 설정. 예: cfg.only("urine")"""
        for n in names:
            self.detector(n)
        return dataclasses.replace(self, detectors=tuple(d for d in self.detectors if d.name in names))

    def to_dict(self):
        dets = {}
        for d in self.detectors:
            e = {"model": d.model}
            if d.op is not None:
                e["op"] = d.op
            if d.prob_threshold is not None:
                e["prob_threshold"] = d.prob_threshold
            e["vote"] = list(d.vote)
            if d.instant_margin is not None:
                e["instant_margin"] = d.instant_margin
            dets[d.name] = e
        return {"hop_s": self.hop_s, "hangover_s": self.hangover_s,
                "min_session_s": self.min_session_s, "classifier_input": self.classifier_input,
                "detectors": dets, "zone": dataclasses.asdict(self.zone), "tuned": dict(self.tuned)}


_TOP_KEYS = ("hop_s", "hangover_s", "min_session_s", "classifier_input", "detectors", "zone", "tuned")
_TOP_REQUIRED = ("hop_s", "hangover_s", "min_session_s", "classifier_input", "detectors")
_DET_KEYS = ("model", "op", "prob_threshold", "vote", "instant_margin")
_ZONE_KEYS = ("enabled", "ratio_thr", "min_frac")


def _strip_comments(d):
    """'_' 로 시작하는 키는 사람이 읽는 메모로 보고 버린다 (array_config.json 과 같은 관례)."""
    return {k: v for k, v in d.items() if not str(k).startswith("_")}


def _num(v, where, lo=None, hi=None, lo_open=False, hi_open=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ConfigError(f"{where}: 숫자여야 합니다 (지금 값: {v!r})")
    v = float(v)
    if lo is not None and (v <= lo if lo_open else v < lo):
        raise ConfigError(f"{where}: {lo} {'보다 커야' if lo_open else '이상이어야'} 합니다 (지금 값: {v})")
    if hi is not None and (v >= hi if hi_open else v > hi):
        raise ConfigError(f"{where}: {hi} {'보다 작아야' if hi_open else '이하여야'} 합니다 (지금 값: {v})")
    return v


def _channel_index(mode):
    """'ch2' -> 2. 그런 꼴이 아니면 None."""
    m = str(mode).lower()
    if m.startswith("ch") and m[2:].isdigit():
        return int(m[2:])
    return None


def _check_mode(mode, where="classifier_input"):
    m = str(mode).lower()
    if m in ("loudest", "mean", "beam") or _channel_index(m) is not None:
        return m
    raise ConfigError(f"{where}: '{mode}' 는 쓸 수 없습니다. "
                      "loudest(가장 큰 채널) / ch0..ch3(고정 채널) / mean(평균) / beam(중심 조준 빔) 중 하나")


def check_channel_mode(mode, n_channels):
    """분류기 입력 mode 를 채널이 n_channels 개인 입력에 쓸 수 있는지 본다. 안 되면 ConfigError.
    (실시간/재생 도구가 시작할 때 부른다. 그러지 않으면 hop 마다 select_channel 이 같은 오류를 낸다.)"""
    m = _check_mode(mode)
    n = int(n_channels)
    idx = _channel_index(m)
    if idx is not None and idx >= n:
        raise ConfigError(f"classifier_input '{m}': 입력 채널이 {n}개뿐입니다 "
                          f"(쓸 수 있는 고정 채널: ch0{'' if n == 1 else '..ch' + str(n - 1)}). 채널 번호는 0 부터 셉니다")
    if m == "beam" and n != len(default_mics()):
        raise ConfigError(f"classifier_input 'beam': 입력 채널 {n}개와 마이크 위치 {len(default_mics())}개가 맞지 않습니다")
    return m


def _check_detector(d):
    w = f"detectors.{d.name}"
    if not isinstance(d.model, str) or not d.model:
        raise ConfigError(f"{w}.model: 모델 파일 이름(문자열)이 필요합니다")
    if d.op is not None and d.prob_threshold is not None:
        raise ConfigError(f"{w}: op 와 prob_threshold 를 함께 줄 수 없습니다. 하나만 남기세요")
    if d.op is not None and not isinstance(d.op, str):
        raise ConfigError(f"{w}.op: 문자열이어야 합니다 (예: recall_80)")
    if d.prob_threshold is not None:
        _num(d.prob_threshold, f"{w}.prob_threshold", 0.0, 1.0, lo_open=True, hi_open=True)
    v = d.vote
    if (not isinstance(v, (tuple, list)) or len(v) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) for x in v) or not 1 <= v[0] <= v[1]):
        raise ConfigError(f"{w}.vote: [n, m] 꼴이어야 합니다 (최근 m개 창 중 n개 이상, 1 <= n <= m). "
                          f"지금 값: {v!r}")
    if d.instant_margin is not None:
        _num(d.instant_margin, f"{w}.instant_margin", 0.0, lo_open=True)
    return d


def _check_config(cfg):
    _num(cfg.hop_s, "hop_s", 0.0, lo_open=True)
    _num(cfg.hangover_s, "hangover_s", 0.0)
    _num(cfg.min_session_s, "min_session_s", 0.0)
    _check_mode(cfg.classifier_input)
    if not cfg.detectors:
        raise ConfigError("detectors: 검출기가 하나 이상 있어야 합니다")
    if len(set(cfg.names)) != len(cfg.names):
        raise ConfigError(f"detectors: 이름이 겹칩니다 ({cfg.names})")
    for d in cfg.detectors:
        _check_detector(d)
    _num(cfg.zone.ratio_thr, "zone.ratio_thr", 0.0)
    _num(cfg.zone.min_frac, "zone.min_frac", 0.0, 1.0)
    if not isinstance(cfg.zone.enabled, bool):
        raise ConfigError(f"zone.enabled: true / false 여야 합니다 (지금 값: {cfg.zone.enabled!r})")
    return cfg


def _config_from_dict(raw, path=None):
    src = f"{path}: " if path else ""
    if not isinstance(raw, dict):
        raise ConfigError(f"{src}설정은 JSON 객체여야 합니다")
    d = _strip_comments(raw)
    unknown = sorted(set(d) - set(_TOP_KEYS))
    if unknown:
        raise ConfigError(f"{src}모르는 키 {unknown}. 쓸 수 있는 키: {list(_TOP_KEYS)}")
    missing = [k for k in _TOP_REQUIRED if k not in d]
    if missing:
        raise ConfigError(f"{src}빠진 키 {missing}. 필요한 키: {list(_TOP_REQUIRED)}")

    dets_raw = d["detectors"]
    if not isinstance(dets_raw, dict) or not dets_raw:
        raise ConfigError(f"{src}detectors: {{이름: {{model, op 또는 prob_threshold, vote, ...}}}} 꼴이어야 합니다")
    dets = []
    for name, e in dets_raw.items():
        if str(name).startswith("_"):
            continue
        if not isinstance(e, dict):
            raise ConfigError(f"{src}detectors.{name}: JSON 객체여야 합니다")
        e = _strip_comments(e)
        unknown = sorted(set(e) - set(_DET_KEYS))
        if unknown:
            raise ConfigError(f"{src}detectors.{name}: 모르는 키 {unknown}. 쓸 수 있는 키: {list(_DET_KEYS)}")
        if "model" not in e:
            raise ConfigError(f"{src}detectors.{name}: model(모델 파일 이름)이 빠졌습니다")
        vote = e.get("vote", [1, 1])
        dets.append(DetectorConfig(
            name=str(name), model=e["model"], op=e.get("op"), prob_threshold=e.get("prob_threshold"),
            vote=tuple(vote) if isinstance(vote, list) else vote,
            instant_margin=e.get("instant_margin")))

    z = d.get("zone", {})
    if not isinstance(z, dict):
        raise ConfigError(f"{src}zone: JSON 객체여야 합니다")
    z = _strip_comments(z)
    unknown = sorted(set(z) - set(_ZONE_KEYS))
    if unknown:
        raise ConfigError(f"{src}zone: 모르는 키 {unknown}. 쓸 수 있는 키: {list(_ZONE_KEYS)}")
    zone = ZoneConfig(**z)
    tuned = d.get("tuned", {})
    if not isinstance(tuned, dict):
        raise ConfigError(f"{src}tuned: JSON 객체여야 합니다")
    try:
        return _check_config(GateConfig(
            hop_s=d["hop_s"], hangover_s=d["hangover_s"], min_session_s=d["min_session_s"],
            classifier_input=_check_mode(d["classifier_input"]), detectors=tuple(dets),
            zone=zone, tuned=tuned, path=path))
    except ConfigError as e:
        raise ConfigError(f"{src}{e}") from None


def load_config(path=None):
    """제품 게이트 설정을 읽는다. path 가 None 이면 detector/product_gate.json.
    dict 를 주면 같은 검사를 거쳐 설정으로 만든다 (평가/시험용). GateConfig 는 그대로 돌려준다."""
    if isinstance(path, GateConfig):
        return path
    if isinstance(path, dict):
        return _config_from_dict(path)
    p = os.fspath(path) if path is not None else CONFIG_PATH
    if not os.path.exists(p):
        raise ConfigError(f"게이트 설정 파일이 없습니다: {p}")
    try:
        with open(p, encoding="utf-8") as fh:
            raw = json.load(fh)
    except json.JSONDecodeError as e:
        raise ConfigError(f"{p}: JSON 문법 오류 ({e})") from None
    return _config_from_dict(raw, p)


def make_zone(center=(0.0, 0.0, 0.0), half=ZONE_HALF, step=ZONE_STEP):
    """존(소리가 나야 하는 자리) = {"center": (3,) m, "half": 반폭 m, "step": 격자 간격 m}.
    center 를 (x, y) 두 값으로 주면 마이크 평면(z=0)으로 본다."""
    c = np.asarray(center, dtype=float).ravel()
    if len(c) == 2:
        c = np.r_[c, 0.0]
    if len(c) != 3 or not np.isfinite(c).all():
        raise ValueError(f"존 중심은 [x, y] 또는 [x, y, z] (m) 여야 합니다 (지금 값: {center!r})")
    half, step = float(half), float(step)
    if not (half > 0 and step > 0 and step <= half):
        raise ValueError(f"존 반폭 {half} / 격자 간격 {step} 이 이상합니다 (0 < 간격 <= 반폭)")
    if (2 * int(round(half / step)) + 1) ** 2 > ZONE_MAX_POINTS:
        raise ValueError(f"존 격자가 너무 촘촘합니다 (반폭 {half}m, 간격 {step}m). 간격을 넓히세요")
    return {"center": c, "half": half, "step": step}


RIM_ZONE = make_zone()            # 예전 림 배치(45cm 정사각)의 존: 어레이 중심 ±10cm, 0.5cm 격자


def load_array_config(path=None):
    """array_config.json -> {"fs": 샘플레이트, "mics": (4,3) 위치(m), "gains": 채널별 곱할 보정값,
                             "polarity": 채널별 +1/-1, "zone": make_zone 의 dict, "axes": 좌표축 설명 글}.
    gains 에는 극성이 이미 곱해져 있다 (극성이 뒤집힌 채널은 음수). 분류기는 극성에 상관없고,
    위치추정 / 존 지표는 극성이 맞아야 하므로 이득 보정을 거는 곳에서 한 번에 바로잡는다."""
    p = os.fspath(path) if path is not None else ARRAY_CONFIG_PATH
    with open(p, encoding="utf-8") as fh:
        c = json.load(fh)
    mics = np.array(c["array"]["positions_m"], dtype=float)
    pol = np.array(c.get("channel_polarity", [1] * len(mics)), dtype=float)
    gdb = np.array(c["gain_calibration_db"], dtype=float)
    if pol.shape != gdb.shape or not np.all(np.abs(pol) == 1.0):
        raise ValueError(f"channel_polarity 는 채널마다 1 또는 -1 이어야 합니다 (지금 값: {pol.tolist()})")
    z = c.get("zone") or {}
    zone = make_zone(z.get("center_m", (0.0, 0.0, 0.0)), z.get("half_m", ZONE_HALF), z.get("step_m", ZONE_STEP))
    return {"fs": float(c["sample_rate_hz"]), "mics": mics,
            "gains": (10 ** (-gdb / 20.0) * pol).astype(np.float32),
            "polarity": pol, "zone": zone, "axes": str(c["array"].get("axes_note", ""))}


_GAINS = None


def apply_gain_cal(sig, gains=None):
    """(채널, 샘플) 어레이 녹음에 채널별 이득 보정(array_config.json 의 gain_calibration_db)을 곱한다.
    채널 수가 보정값 개수와 다르면(모노 파일 등) 그대로 돌려준다. 반환 (신호, 보정을 걸었는가).
    'loudest' 가 고르는 채널이 이 보정에 달려 있으므로, 파일을 읽는 도구(stream_eval --wav-dir,
    replay_array)는 모두 이 함수를 쓰고 실시간(live_demo)도 같은 값을 곱한다."""
    global _GAINS
    a = _as_float(sig)
    if gains is None:
        if _GAINS is None:
            _GAINS = load_array_config()["gains"]
        gains = _GAINS
    g = np.asarray(gains, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] != len(g):
        return a, False
    return a * g[:, None], True


_MICS = None


def default_mics():
    """지금 배치의 마이크 위치 (4,3). array_config.json 의 값, 읽지 못하면 예전 림 배치(45cm 정사각)."""
    global _MICS
    if _MICS is None:
        try:
            _MICS = load_array_config()["mics"]
        except (OSError, KeyError, ValueError):
            _MICS = mic_positions()
    return _MICS


_ZONE = None


def default_zone():
    """지금 배치의 존. array_config.json 의 zone, 없으면 예전 림 배치의 값(RIM_ZONE)."""
    global _ZONE
    if _ZONE is None:
        try:
            _ZONE = load_array_config()["zone"]
        except (OSError, KeyError, ValueError):
            _ZONE = RIM_ZONE
    return _ZONE


# ====================================================================== 검출기
@dataclass
class Rule:
    """게이트가 검출기 하나에 대해 알아야 하는 것 (모델 없이 점수만으로 게이트를 돌릴 때 쓴다)."""
    name: str
    thr_logit: float
    vote: Tuple[int, int] = (1, 1)
    instant_margin: Optional[float] = None


@dataclass
class Detector:
    name: str
    model: object
    scaler: object
    thr_logit: float
    vote: Tuple[int, int] = (1, 1)
    instant_margin: Optional[float] = None
    thr_source: str = ""                       # 임계값을 어디서 가져왔는가 (표시용)
    model_file: str = ""
    feature_spec: Optional[dict] = None

    def logit(self, feat):
        """특징 (126,) 또는 (n,126) -> 로짓 (float 또는 배열)."""
        X = np.asarray(feat, dtype=np.float32)
        one = X.ndim == 1
        s = self.model.decision_function(self.scaler.transform(X.reshape(1, -1) if one else X))
        return float(s[0]) if one else np.asarray(s, dtype=float)


def logit_of(p):
    """확률 -> 로짓."""
    p = float(p)
    if not 0.0 < p < 1.0:
        raise ConfigError(f"확률 임계값은 0 과 1 사이여야 합니다 (지금 값: {p})")
    return math.log(p / (1.0 - p))


def model_path(name):
    """모델 파일 경로. 이름만 주면 models/ 안에서 찾는다."""
    return name if (os.path.isabs(name) or os.path.exists(name)) else paths.model(name)


_BUNDLES = {}


def load_bundle(name):
    """joblib 번들을 읽는다 (같은 파일은 한 번만)."""
    p = model_path(name)
    if not os.path.exists(p):
        raise ConfigError(f"모델 파일이 없습니다: {p}")
    key = (os.path.abspath(p), os.path.getmtime(p), os.path.getsize(p))
    if key not in _BUNDLES:
        _BUNDLES[key] = joblib.load(p)
    return _BUNDLES[key]


def resolve_threshold(dc, bundle):
    """검출기 설정 + 번들 -> (로짓 임계값, 출처 설명).
    op 가 있으면 번들의 thresholds_logit[op], 없으면 prob_threshold 의 로짓,
    둘 다 없으면 번들 default_threshold(확률)의 로짓."""
    if dc.op is not None:
        tl = bundle.get("thresholds_logit") or {}
        if dc.op not in tl:
            raise ConfigError(
                f"detectors.{dc.name}: 모델 {dc.model} 에 운용점 '{dc.op}' 의 로짓 임계값이 없습니다 "
                f"(있는 운용점: {sorted(tl) if tl else '없음'}). op 대신 prob_threshold 를 쓰세요")
        return float(tl[dc.op]), f"번들 운용점 {dc.op}"
    if dc.prob_threshold is not None:
        return logit_of(dc.prob_threshold), "설정 prob_threshold"
    return logit_of(bundle["default_threshold"]), "번들 default_threshold"


def _spec_key(spec):
    return json.dumps(spec, sort_keys=True, default=lambda o: np.asarray(o).tolist())


def load_detectors(cfg):
    """설정의 검출기를 전부 읽는다. 모든 검출기는 같은 특징(126차원)을 써야 한다."""
    cfg = load_config(cfg)
    out = []
    for dc in cfg.detectors:
        b = load_bundle(dc.model)
        thr, src = resolve_threshold(dc, b)
        out.append(Detector(name=dc.name, model=b["model"], scaler=b["scaler"], thr_logit=thr,
                            vote=tuple(dc.vote), instant_margin=dc.instant_margin, thr_source=src,
                            model_file=dc.model, feature_spec=b.get("feature_spec")))
    for d in out:
        n_in = getattr(d.scaler, "n_features_in_", N_DIM)
        if n_in != N_DIM:
            raise ConfigError(f"detectors.{d.name}: 모델 {d.model_file} 의 입력이 {n_in}차원입니다. "
                              f"이 경로의 특징은 {N_DIM}차원입니다")
        s = d.feature_spec
        if s is not None and (s.get("sr") != SR or s.get("n_dim") != N_DIM):
            raise ConfigError(f"detectors.{d.name}: 모델 {d.model_file} 의 특징 사양"
                              f"(sr {s.get('sr')}, {s.get('n_dim')}차원)이 이 경로({SR}Hz, {N_DIM}차원)와 다릅니다")
    specs = {d.name: _spec_key(d.feature_spec) for d in out if d.feature_spec is not None}
    if len(set(specs.values())) > 1:
        raise ConfigError(f"검출기들의 특징 사양(feature_spec)이 서로 다릅니다: {sorted(specs)}. "
                          "특징을 한 번만 계산해 같이 쓰므로 같은 사양으로 학습한 모델이어야 합니다")
    return out


def make_rules(cfg, thr_logit=None):
    """설정의 투표/즉시 규칙에 로짓 임계값을 붙인 Rule 목록.
    thr_logit = {이름: 임계값} 으로 주면 그 값을 쓰고(예: fold 모델마다 다른 임계값),
    안 준 검출기는 모델 번들에서 푼다."""
    cfg = load_config(cfg)
    thr_logit = dict(thr_logit or {})
    unknown = sorted(set(thr_logit) - set(cfg.names))
    if unknown:
        raise KeyError(f"설정에 없는 검출기 이름 {unknown} (있는 것: {cfg.names})")
    out = []
    for dc in cfg.detectors:
        thr = thr_logit[dc.name] if dc.name in thr_logit else resolve_threshold(dc, load_bundle(dc.model))[0]
        out.append(Rule(dc.name, float(thr), tuple(dc.vote), dc.instant_margin))
    return out


def describe(cfg, detectors=None):
    """설정을 사람이 읽는 몇 줄로 (실행할 때 맨 위에 찍는 용도)."""
    cfg = load_config(cfg)
    rules = load_detectors(cfg) if detectors is None else _as_rules(cfg, detectors)
    lines = [f"게이트 설정: {cfg.path or '(직접 만든 설정)'}",
             f"  판정 간격 {cfg.hop_s:g}s, 유지 {cfg.hangover_s:g}s, 최소 세션 {cfg.min_session_s:g}s, "
             f"분류기 입력 {cfg.classifier_input}"]
    for r in rules:
        n, m = r.vote
        src = getattr(r, "thr_source", "")
        line = (f"  [{r.name}] {getattr(r, 'model_file', '') or '-'}  임계 로짓 {r.thr_logit:+.3f}"
                f" = 확률 {1 / (1 + math.exp(-r.thr_logit)):.4f}{' (' + src + ')' if src else ''}"
                f",  투표 {n}/{m}")
        if r.instant_margin is not None:
            line += f",  로짓 {r.thr_logit + r.instant_margin:+.3f} 이상이면 창 1개로 즉시"
        lines.append(line)
    z = cfg.zone
    lines.append(f"  존 게이트 {'켬' if z.enabled else '끔'} (ratio >= {z.ratio_thr:g} 인 창이 {z.min_frac:.0%} 이상)")
    return "\n".join(lines)


# ====================================================================== 입력 만들기
def _as_float(a):
    """정수 PCM 이면 -1..1 로 바꾼다. 실수는 그대로."""
    a = np.asarray(a)
    if a.dtype.kind in "iu":
        return a.astype(np.float32) / float(2 ** (8 * a.dtype.itemsize - 1))
    return a


def _check_layout(a):
    """(샘플, 채널) 방향으로 넘어온 2차원 입력을 잡는다. 이 모듈은 전부 (채널, 샘플) 이다."""
    if a.ndim == 2 and a.shape[0] > 16 and a.shape[0] > a.shape[1]:
        raise ValueError(f"입력 모양 {a.shape} 은 (샘플, 채널)로 보입니다. (채널, 샘플)로 넘겨 주세요 (.T)")


def select_channel(sig, fs, mode="loudest", mics=None, return_index=False):
    """(채널, 샘플) -> 분류기에 넣을 1채널 신호.
    mode: "loudest" 직류를 뺀 RMS 가 가장 큰 채널 / "ch0".."ch3" 고정 채널 /
          "mean" 채널 평균 / "beam" 어레이 중심 위 15cm 를 고정 조준한 지연-합산.
    return_index=True 면 (신호, 고른 채널 번호) 를 돌려준다. mean / beam 은 번호가 -1."""
    a = _as_float(sig)
    if a.ndim == 1:
        return (a, 0) if return_index else a
    if a.ndim != 2:
        raise ValueError(f"입력은 (채널, 샘플) 2차원이어야 합니다 (지금 모양: {a.shape})")
    _check_layout(a)
    mode = _check_mode(mode, "channel_mode")
    idx = -1
    if mode == "loudest":
        x64 = a.astype(np.float64)
        idx = int(np.argmax(np.var(x64, axis=1)))      # 직류 오프셋 때문에 엉뚱한 채널을 고르지 않게
        x = a[idx]
    elif mode == "mean":
        x = a.mean(axis=0)
    elif mode == "beam":
        m = default_mics() if mics is None else np.asarray(mics, dtype=float)
        if len(m) != a.shape[0]:
            raise ValueError(f"beam: 채널 {a.shape[0]}개와 마이크 위치 {len(m)}개가 맞지 않습니다")
        x = delay_and_sum(a.astype(np.float64), m, np.array(BEAM_AIM), fs)
    else:
        idx = _channel_index(mode)
        if idx >= a.shape[0]:
            raise ValueError(f"channel_mode '{mode}': 채널이 {a.shape[0]}개뿐입니다")
        x = a[idx]
    return (x, idx) if return_index else x


def last_second(sig, fs):
    """마지막 round(fs) 샘플(= 스트림 실제 샘플레이트로 1.000초). 모자라면 앞을 0 으로 채운다.
    1차원이면 (샘플,), 2차원이면 (채널, 샘플)."""
    a = np.asarray(sig)
    n = int(round(float(fs)))
    if n <= 0:
        raise ValueError(f"샘플레이트가 이상합니다: {fs}")
    _check_layout(a)                     # (샘플, 채널)을 그대로 채우면 (샘플, 샘플) 배열이 만들어진다
    if a.shape[-1] >= n:
        return a[..., -n:]
    pad = [(0, 0)] * (a.ndim - 1) + [(n - a.shape[-1], 0)]
    return np.pad(a, pad)


def to_model_window(x, fs):
    """1채널 신호 -> (모델 입력 y16, valid, level_db).
      y16      : float32, 정확히 WIN(16000) 샘플, 피크 0.95 정규화
      valid    : 무음(16kHz 창의 RMS < SILENCE_RMS)이거나 값이 깨졌으면 False -> '검출 없음'으로 친다
      level_db : 정규화하기 전 원래 창의 RMS (dBFS)
    x 가 fs 기준 정확히 1초가 아니면 마지막 round(fs) 샘플을 쓴다 (짧으면 앞을 0 으로 채운다).
    리샘플은 librosa.resample(soxr_hq): 학습 데이터가 librosa.load 로 거친 것과 같은 필터다.
    (resample_poly 4/13 은 로짓을 +0.3~0.6 밀었다.)

    [직류와 험] 여기서는 창의 평균(직류)도 120Hz 험도 빼지 않는다. 학습/평가가 그런 처리 없이 만든 특징을
    쓰기 때문이다. 알려진 민감도 (실제 소변 녹음 3개, 창 143개에 얹어 본 값. 크기는 창 RMS 대비):
      직류  -50dB 검출 83% 그대로, -40dB 78%, -25dB 76%   /   120Hz 험  -30dB 81%, -20dB 66%, -10dB 29%
    평균을 빼는 것을 2026-10-06 에 시험했다 (평가 스트림의 특징을 평균을 빼고 다시 뽑아 제품 게이트로 채점).
    소변 구간 검출 94.2 -> 93.4% (구간 1개), 방귀 녹음 검출 92.6 -> 94.3%, 화장실 오작동 26.7 -> 25.9회/시간으로
    좋아지는 것과 나빠지는 것이 섞여 있었다. 학습에 쓰는 실제 소변 녹음 60개의 1초 창 947개 가운데 12.8% 는
    평균이 창 RMS 의 -30dB 를 넘는다. 실행 때만 평균을 빼면 그런 창에서 학습과 다른 입력이 되고, 평가 수치
    (평균을 빼지 않은 특징 캐시)가 제품 경로와 어긋난다. 그래서 넣지 않았다. 넣으려면 학습 전처리
    (build_dataset)와 함께 넣고 다시 학습/평가해야 한다. 보드의 전대역 잡음 바닥이 -80dBFS 이하
    (array_config.json)라 직류가 클 것으로 보지는 않는다. 첫 림 녹음에서 replay_array.py 의 [1]
    (직류 / 120Hz 험 줄)로 확인할 것."""
    a = _as_float(x)
    if a.ndim != 1:
        raise ValueError(f"1채널 신호가 필요합니다 (지금 모양: {a.shape}). select_channel 을 먼저 거치세요")
    w = np.ascontiguousarray(last_second(a, fs), dtype=np.float32)
    finite = bool(np.isfinite(w).all())
    if not finite:
        w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    level_db = float(20.0 * np.log10(np.sqrt(np.mean(w.astype(np.float64) ** 2)) + 1e-12))
    if abs(float(fs) - SR) > 1e-9:
        y = librosa.resample(w, orig_sr=float(fs), target_sr=SR, res_type=RES_TYPE)
    else:
        y = w
    if len(y) > WIN:                     # 샘플레이트가 정수가 아닐 때 1~2 샘플 남거나 모자란다
        y = y[-WIN:]
    elif len(y) < WIN:
        y = np.concatenate([np.zeros(WIN - len(y), dtype=y.dtype), y])
    y = np.asarray(y, dtype=np.float32)
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    valid = finite and rms >= SILENCE_RMS
    y16 = np.asarray(peak_normalize(y, PEAK_TARGET), dtype=np.float32)
    return y16, bool(valid), level_db


def hop_windows(n_samples, fs, hop_s=HOP_S):
    """샘플 n_samples 개짜리 녹음을 훑는 판정 창 목록 [(t, 시작, 끝), ...].
    t = 창 끝 시각(초) = 1.0, 1.0 + hop_s, ...  창 = [round(t*fs) - round(fs), round(t*fs)).
    실시간(live_demo)이 링버퍼에서 꺼내는 창과 같은 식이다. 창의 '끝'을 반올림한다: 시작을 반올림하면
    샘플레이트가 정수가 아닐 때(17,360.667Hz) 창이 한 샘플 어긋나고, 그 한 샘플에 로짓이 중앙 0.1 쯤 달라졌다.
    녹음이 1초보다 짧으면 창 하나 (1.0, 0, n_samples): to_model_window 가 앞을 0 으로 채운다.
    그 밖에는 hop 격자에 온전히 들어가는 창만 낸다 (마지막 hop 에 못 미치는 자투리는 판정하지 않는다)."""
    fs = float(fs)
    w, n = int(round(fs)), int(n_samples)
    if w <= 0:
        raise ValueError(f"샘플레이트가 이상합니다: {fs}")
    if n <= 0:
        return []
    t0 = WIN / SR
    if n < w:
        return [(t0, 0, n)]
    out, k = [], 0
    while True:
        t = t0 + k * float(hop_s)
        e = int(round(t * fs))
        if e > n:
            return out
        out.append((t, e - w, e))
        k += 1


def features(y16):
    """피크 정규화된 16kHz 1초 창 -> 126차원 특징 (float32). 학습/평가 캐시와 같은 계산."""
    y = np.asarray(y16, dtype=np.float32)
    if y.shape != (WIN,):
        raise ValueError(f"1초 창({WIN} 샘플)이 필요합니다 (지금 모양: {y.shape})")
    f = featurize(y)
    if f is None or len(f) != N_DIM:
        raise RuntimeError("특징 계산 실패")
    return np.asarray(f, dtype=np.float32)


def score(detectors, feat):
    """특징 하나 (126,) -> {이름: 로짓}. (n,126) 을 주면 {이름: 로짓 배열}."""
    return {d.name: d.logit(feat) for d in detectors}


# ====================================================================== 게이트
@dataclass
class Decision:
    """한 스텝의 결과. ProductGate.step 과 DecisionEngine.step_* 이 돌려준다."""
    t: float
    on: bool                                   # 지금 마스킹을 켜야 하는가
    opened_now: bool                           # 이번 스텝에 세션이 새로 열렸는가
    closed_now: bool                           # 이번 스텝에 세션이 끝났는가
    opened_by: Optional[str]                   # 지금 세션을 연 검출기 (꺼져 있으면 None)
    hits: dict                                 # {이름: 이번 창 검출}
    triggers: dict                             # {이름: 이번 창 트리거}
    remaining_s: float                         # 더 검출이 없으면 몇 초 뒤에 꺼지는가
    session_level_db: Optional[float]          # 세션을 연 창의 입력 레벨 (마스킹 전). 음량 조절용
    session_elapsed_s: float                   # 세션이 열린 지 몇 초인가
    zone_blocked: bool = False                 # 트리거가 있었지만 존 게이트가 세션 열기를 막았는가
    logits: Optional[dict] = None              # {이름: 로짓}. 입력이 없었으면 None
    level_db: Optional[float] = None           # 이번 창의 입력 레벨
    valid: Optional[bool] = None               # (DecisionEngine) 이번 창이 무음이 아니었는가
    channel: Optional[int] = None              # (DecisionEngine) 고른 채널. mean/beam 은 -1
    zone: Optional[dict] = None                # (DecisionEngine) 존 요약 {median_ratio, pass_frac, n_frames, ok}

    def __getitem__(self, k):
        return getattr(self, k)

    def as_dict(self):
        return dataclasses.asdict(self)


def _as_rules(cfg, detectors):
    """ProductGate 에 넘길 수 있는 여러 꼴을 규칙 목록으로 맞춘다."""
    if detectors is None:
        return make_rules(cfg)
    if isinstance(detectors, dict):                       # {이름: 로짓 임계값} = 임계값만 바꾼다
        return make_rules(cfg, detectors)
    dets = list(detectors)
    if all(isinstance(d, str) for d in dets):             # 이름 목록
        return make_rules(cfg.only(*dets))
    for d in dets:
        if not all(hasattr(d, a) for a in ("name", "thr_logit", "vote", "instant_margin")):
            raise TypeError("detectors 는 Detector/Rule 목록, 이름 목록, {이름: 로짓 임계값} 중 하나여야 합니다")
    return dets


class ProductGate:
    """세션 게이트. step(t, logits) 를 hop 마다 부른다 (규칙은 파일 머리말).

    detectors: None                 설정의 검출기 전부. 임계값은 모델 번들에서 푼다
               {이름: 로짓 임계값}  설정의 검출기 전부. 적어 준 검출기의 임계값만 그 값으로 바꾼다
                                    (fold 모델처럼 임계값이 따로 있을 때. 전부 적으면 모델 파일을 읽지 않는다)
               [이름, ...]          적어 준 검출기만 (cfg.only(...) 와 같다)
               [Detector/Rule, ...] 그 목록 그대로
    hop_s    : 스텝 간격. 투표에 쓰는 '최근 m개 창'이 너무 오래된 창을 세지 않게 하는 데만 쓴다.
               (m - 0.5) * hop_s 보다 오래된 검출은 투표에서 뺀다. 스텝이 hop 의 배수로 오면 아무 영향이 없고,
               스트림이 멈췄다 돌아왔을 때 멈추기 전의 검출과 합쳐 켜지는 일만 막는다.
    """

    def __init__(self, cfg=None, detectors=None, hop_s=None):
        self.cfg = load_config(cfg)
        self.rules = _as_rules(self.cfg, detectors)
        if not self.rules:
            raise ValueError("검출기가 하나도 없습니다")
        names = [r.name for r in self.rules]
        if len(set(names)) != len(names):
            raise ValueError(f"검출기 이름이 겹칩니다: {names}")
        for r in self.rules:
            n, m = r.vote
            if not 1 <= int(n) <= int(m):
                raise ValueError(f"[{r.name}] 투표 {r.vote} 가 이상합니다 (1 <= n <= m)")
        self.names = names
        self.hop_s = float(self.cfg.hop_s if hop_s is None else hop_s)
        self.hangover_s = float(self.cfg.hangover_s)
        self.min_session_s = float(self.cfg.min_session_s)
        self.reset()

    def reset(self):
        """처음 상태로 (녹음 하나를 새로 시작할 때, 스트림을 다시 연결했을 때)."""
        self._hist = {r.name: deque(maxlen=int(r.vote[1])) for r in self.rules}
        self._open = False
        self._t_open = 0.0
        self._t_refresh = 0.0
        self._opened_by = None
        self._level = None
        self._t_last = None
        self._level_t = -math.inf                          # 지금 세션의 레벨을 잰 시각
        self._t_closed = -math.inf                         # 앞 세션이 끝난 시각
        self._level_prev = None                            # 앞 세션의 입력 레벨
        self._level_prev_t = -math.inf                     # 그 레벨을 잰 시각

    def _alive(self, t):
        return ((t - self._t_refresh) <= self.hangover_s + EPS_T
                or (t - self._t_open) < self.min_session_s - EPS_T)

    def step(self, t, logits=None, level_db=None, zone_ok=None, blind=False):
        """창 하나를 반영한다.
        t        : 이 창의 판정 시각(초). 창의 끝. 늘어나기만 해야 한다.
        logits   : {이름: 로짓}. None 이면 '이번 hop 에는 쓸 입력이 없었다'(끊김/무음):
                   이 창은 검출 없음으로 치고 시간만 흐른다. (앞선 두 창이 검출이었다면 투표는 여전히 성립한다.
                   stream_eval 이 무음 창을 다루던 방식과 같다.)
        level_db : 이번 창의 입력 레벨. 세션이 이 창에서 열리면 그 세션의 레벨로 기억한다.
        zone_ok  : 이 창의 존 게이트 판정. 설정에서 zone.enabled 일 때만 본다. False(존 밖)면 이 창의 검출은
                   세션을 '여는' 표로 세지 않는다 (열린 세션의 갱신에는 그대로 쓴다). None 은 판정 없음: 막지 않는다.
        blind    : 평가용. True 면 '마스킹 음에 완전히 가려진 창'으로 친다: 검출도 트리거도 없다
                   (앞선 검출로 성립하는 투표도 인정하지 않는다). 실시간에서는 쓰지 않는다.
        """
        t = float(t)
        if self._t_last is not None and t < self._t_last - EPS_T:
            raise ValueError(f"시각이 거꾸로 갔습니다 ({self._t_last:.3f} -> {t:.3f}). "
                             "새 스트림이면 reset() 을 먼저 부르세요")
        self._t_last = t
        if logits is not None:
            unknown = sorted(set(logits) - set(self.names))
            if unknown:
                raise KeyError(f"모르는 검출기 이름 {unknown} (게이트에 있는 것: {self.names})")

        closed_now = False
        if self._open and not self._alive(t):             # 이번 창을 보기 전에 이미 끝난 세션
            self._t_closed, self._level_prev, self._level_prev_t = t, self._level, self._level_t
            self._open, self._opened_by, self._level = False, None, None
            closed_now = True

        # 존 판정은 이 창의 검출에 붙여서 기억한다. 여는 조건을 볼 때 '지금 창의 존 판정' 하나만 보면,
        # 존 밖 검출 두 개 뒤에 온 입력 없는 hop(존 판정 없음)에서 앞의 두 표로 세션이 열린다.
        veto = bool(self.cfg.zone.enabled and zone_ok is False)
        hits, trig, opens = {}, {}, {}
        for r in self.rules:
            z = None if logits is None else logits.get(r.name)
            ok = (not blind) and z is not None and math.isfinite(z)
            h = bool(ok and z >= r.thr_logit)
            hist = self._hist[r.name]
            hist.append((t, h, h and not veto))            # (시각, 검출, 세션을 여는 표로 셀 수 있는 검출)
            n, m = int(r.vote[0]), int(r.vote[1])
            max_age = (m - 0.5) * self.hop_s
            votes = sum(1 for tt, hh, _ in hist if hh and (t - tt) <= max_age + EPS_T)
            votes_open = sum(1 for tt, _, oo in hist if oo and (t - tt) <= max_age + EPS_T)
            inst = bool(ok and r.instant_margin is not None and z >= r.thr_logit + r.instant_margin)
            hits[r.name] = h
            trig[r.name] = bool((votes >= n or inst) and not blind)
            opens[r.name] = bool((votes_open >= n or (inst and not veto)) and not blind)
        # 존 게이트가 꺼져 있으면 veto 가 늘 False 라서 opens == trig 다

        opened_now = zone_blocked = False
        if any(trig.values()):
            if not self._open:
                if not any(opens.values()):
                    zone_blocked = True
                else:
                    self._open = True
                    self._t_open = t
                    self._opened_by = next(n for n in self.names if opens[n])
                    if (self._level_prev is not None and (t - self._t_closed) <= LEVEL_CARRY_S + EPS_T
                            and (t - self._level_prev_t) <= LEVEL_MAX_AGE_S + EPS_T):
                        # 마스킹 음 꼬리가 섞인 창: 새로 재지 않는다 (잰 지 너무 오래된 값은 버린다)
                        self._level, self._level_t = self._level_prev, self._level_prev_t
                    else:
                        self._level = None if level_db is None else float(level_db)
                        self._level_t = t
                    opened_now = True
                    closed_now = False                    # 끝난 바로 그 창에서 다시 열렸으면 끊긴 것이 아니다
            if self._open:
                self._t_refresh = t
        elif self._open and any(hits.values()):
            self._t_refresh = t

        on = self._open
        remaining = (max(self._t_refresh + self.hangover_s - t, self._t_open + self.min_session_s - t, 0.0)
                     if on else 0.0)
        return Decision(
            t=t, on=on, opened_now=opened_now, closed_now=closed_now, opened_by=self._opened_by,
            hits=hits, triggers=trig, remaining_s=float(remaining),
            session_level_db=self._level if on else None,
            session_elapsed_s=float(t - self._t_open) if on else 0.0,
            zone_blocked=zone_blocked,
            logits=None if logits is None else {k: (None if v is None else float(v))
                                                for k, v in logits.items()},
            level_db=None if level_db is None else float(level_db))


def run_gate(cfg, logit_arrays, hop_s=None, t0=WIN / SR, valid=None, blind_while_on=False,
             detectors=None, level_db=None, zone_ok=None, blind_recover_s=0.0):
    """저장된 로짓 시계열에 게이트를 돌린다. 실시간과 같은 ProductGate.step 을 한 스텝씩 부른다.

    logit_arrays   : {이름: 1차원 로짓 배열}. 길이가 모두 같아야 한다. i번째 값의 시각 = t0 + i*hop_s
    hop_s          : 스텝 간격. None 이면 설정의 hop_s
    valid          : bool 배열. False 인 스텝은 입력 없음(무음/끊김)으로 넘긴다
    blind_while_on : True 면 '마스킹 음이 켜져 있는 동안 검출기를 완전히 가린다'고 가정한다. 바로 앞 스텝에서
                     게이트가 켜져 있었으면 이번 스텝은 검출도 트리거도 없다 -> 꺼질 때까지 갱신이 없다
    blind_recover_s: 꺼진 뒤에도 이 시간 동안은 계속 가려진 것으로 친다 (마스킹 음이 사그라드는 동안. 해제
                     시상수가 2.5초라 -20dB 까지 약 5.8초 걸린다). 기본 0. blind_while_on 과 함께 쓴다
    detectors      : ProductGate 의 detectors 와 같다. 예: {"urine": fold 임계값} (나머지는 설정대로)
    level_db       : 스텝별 배열 (없으면 None)
    zone_ok        : 스텝별 존 판정 배열 (없으면 None). bool 배열, 또는 None(판정 없음)이 섞인 object 배열

    반환 dict: t, on, opened_now, closed_now, opened_by(검출기 번호, 꺼져 있으면 -1), names,
               hits{이름: bool 배열}, triggers{이름: bool 배열}, remaining_s, session_elapsed_s,
               session_level_db(NaN = 없음), blind, zone_blocked,
               n_sessions(세션이 열린 횟수. 끝난 바로 그 스텝에 다시 열리면 on 은 이어져도 따로 센다.
               '켜진 횟수'는 on 이 False -> True 로 바뀐 횟수로 센다)
    """
    cfg = load_config(cfg)
    hop_s = float(cfg.hop_s if hop_s is None else hop_s)
    gate = ProductGate(cfg, detectors, hop_s=hop_s)
    arrays = {}
    for k, v in logit_arrays.items():
        a = np.asarray(v, dtype=float)
        if a.ndim != 1:
            raise ValueError(f"logit_arrays['{k}'] 는 1차원이어야 합니다 (지금 모양: {a.shape})")
        arrays[k] = a
    missing = [n for n in gate.names if n not in arrays]
    if missing:
        raise KeyError(f"logit_arrays 에 {missing} 가 없습니다 (게이트의 검출기: {gate.names}). "
                       "일부 검출기만 돌리려면 detectors=[이름...] 또는 cfg.only(...) 를 쓰세요")
    extra = [k for k in arrays if k not in gate.names]
    if extra:
        raise KeyError(f"logit_arrays 의 {extra} 는 게이트에 없는 검출기입니다 (게이트의 검출기: {gate.names})")
    arrays = {n: arrays[n] for n in gate.names}
    n = len(next(iter(arrays.values())))
    if any(len(a) != n for a in arrays.values()):
        raise ValueError(f"로짓 배열 길이가 다릅니다: { {k: len(a) for k, a in arrays.items()} }")

    def per_step(v, name):
        if v is None:
            return None
        v = np.asarray(v)
        if v.shape != (n,):
            raise ValueError(f"{name} 길이 {v.shape} 가 로짓 배열 길이 {n} 과 다릅니다")
        return v
    valid = per_step(valid, "valid")
    level_db = per_step(level_db, "level_db")
    zone_ok = per_step(zone_ok, "zone_ok")

    out = {"t": t0 + np.arange(n) * hop_s,
           "on": np.zeros(n, bool), "opened_now": np.zeros(n, bool), "closed_now": np.zeros(n, bool),
           "opened_by": np.full(n, -1, np.int8), "names": list(gate.names),
           "hits": {k: np.zeros(n, bool) for k in gate.names},
           "triggers": {k: np.zeros(n, bool) for k in gate.names},
           "remaining_s": np.zeros(n), "session_elapsed_s": np.zeros(n),
           "session_level_db": np.full(n, np.nan), "blind": np.zeros(n, bool),
           "zone_blocked": np.zeros(n, bool)}
    prev_on, t_off = False, -math.inf
    for i in range(n):
        t = float(out["t"][i])
        blind = bool(blind_while_on) and (prev_on or (t - t_off) < float(blind_recover_s) - EPS_T)
        ok = (valid is None or bool(valid[i])) and not blind
        d = gate.step(t,
                      {k: float(a[i]) for k, a in arrays.items()} if ok else None,
                      None if level_db is None else float(level_db[i]),
                      None if (zone_ok is None or zone_ok[i] is None) else bool(zone_ok[i]), blind=blind)
        out["on"][i], out["opened_now"][i], out["closed_now"][i] = d.on, d.opened_now, d.closed_now
        out["blind"][i], out["zone_blocked"][i] = blind, d.zone_blocked
        if d.on:
            out["opened_by"][i] = gate.names.index(d.opened_by)
            if d.session_level_db is not None:
                out["session_level_db"][i] = d.session_level_db
        for k in gate.names:
            out["hits"][k][i], out["triggers"][k][i] = d.hits[k], d.triggers[k]
        out["remaining_s"][i], out["session_elapsed_s"][i] = d.remaining_s, d.session_elapsed_s
        if prev_on and not d.on:
            t_off = t
        prev_on = d.on
    out["n_sessions"] = int(out["opened_now"].sum())
    return out


# ====================================================================== 존 지표
_ZONE_GEO = {}


def _zone_geometry(fs, mics, zone=None):
    zone = RIM_ZONE if zone is None else zone
    zc, half, step = np.asarray(zone["center"], dtype=float), float(zone["half"]), float(zone["step"])
    key = (round(float(fs), 3), mics.tobytes(), zc.tobytes(), half, step)
    g = _ZONE_GEO.get(key)
    if g is not None:
        return g
    fs = float(fs)
    win = max(64, int(round(ZONE_WIN_REF * fs / ZONE_FS_REF)))
    nfft = 1 << int(math.ceil(math.log2(2 * win)))
    pairs = [(i, j) for i in range(len(mics)) for j in range(i + 1, len(mics))]
    dmax = max(float(np.linalg.norm(mics[i] - mics[j])) for i, j in pairs)
    # 샘플레이트가 기준보다 낮으면(펌웨어 RAW_DECIMATION=3 의 17,361Hz) 상관을 up 배 촘촘하게 뽑는다.
    # 지연 한 칸이 19 -> 58 마이크로초로 넓어지면 8kHz 까지 있는 상관의 봉우리를 정수 지연 사이의 선형
    # 보간이 깎아서, 변기 안 소리의 ratio 가 0.98 -> 0.90 으로 떨어졌다 (임계 0.87 까지 여유 0.02).
    # 올려 뽑으면 0.98 로 돌아오고 세면대/먼 음원의 값은 그대로다. 기준 샘플레이트에서는 up=1 이라 예전과 같다.
    up = max(1, int(round(ZONE_FS_REF / fs)))
    max_lag = int(math.ceil(dmax / C * fs * ZONE_LAG_MARGIN)) * up     # 올려 뽑은 상관의 칸 수로
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    band = (f >= ZONE_BAND[0]) & (f <= ZONE_BAND[1])
    # 이론 최댓값: 대역 안 모든 빈의 위상이 맞을 때 irfft 의 0-지연 값. 직류 빈은 한 번만 센다.
    # 나이퀴스트 빈도 한 번만 세지만, 올려 뽑을 때는 더 긴 변환의 보통 빈이 되므로 두 번 센다
    wgt = np.full(len(f), 2.0)
    wgt[0] = 1.0
    if nfft % 2 == 0 and up == 1:
        wgt[-1] = 1.0
    pmax = len(pairs) * float(wgt[band].sum()) / nfft
    # 존 격자: 중심 zc 를 지나는 수평면(마이크 평면과 나란한 z = zc[2])에서 ±half 를 step 간격으로
    gx = np.arange(-half, half + 1e-9, step)
    zx, zy = np.meshgrid(gx, gx, indexing="xy")
    zp = np.stack([zx.ravel(), zy.ravel(), np.zeros(zx.size)], 1) + zc[None, :]
    dz = np.linalg.norm(zp[:, None, :] - mics[None], axis=2)
    tau = np.array([(dz[:, i] - dz[:, j]) / C * fs * up for i, j in pairs]) + max_lag     # 잘라 낸 상관의 인덱스
    i0 = np.clip(np.floor(tau).astype(int), 0, 2 * max_lag - 1)
    fr = np.clip(tau - i0, 0.0, 1.0)
    g = {"win": win, "nfft": nfft, "up": up, "max_lag": max_lag, "band": band, "pmax": pmax,
         "hann": np.hanning(win)[None, :], "zp": zp, "i0": i0, "fr": fr, "pairs": pairs,
         "pi": np.array([p[0] for p in pairs]), "pj": np.array([p[1] for p in pairs]),
         "row": np.arange(len(pairs))[:, None]}
    _ZONE_GEO[key] = g
    return g


def zone_metrics(sig4, fs, mics=None, zone=None):
    """4채널 신호 -> 창(약 39ms, 절반씩 겹침)별 '존(소리가 나야 하는 자리) 안에서 온 소리인가' 지표.

    mics / zone 을 둘 다 주지 않으면 지금 배치(array_config.json 의 마이크 위치와 zone)를 쓴다.
    mics 만 주면 존은 예전 림 배치의 값(RIM_ZONE: 어레이 중심 ±10cm, 0.5cm 격자)이다. 예전 시뮬레이션과
    selfcheck 가 그렇게 부른다. 지금 배치로 부르는 도구는 load_array_config() 의 mics 와 zone 을 함께 넘긴다.

    펌웨어 tdoa.c 와 같은 방식 (2026-10-02 판 tdoa_zone_sim.analyse 에서 옮긴 계산. selfcheck (f2) 가 그 판의
    고정 사본과 비교한다): 200~8000Hz PHAT, 존 평면을 격자로 훑어 6개 쌍의 상관(분수
    지연은 선형 보간)을 더한 값이 가장 큰 점을 찾는다. 가장 큰 창보다 25dB 넘게 조용한 창은 뺀다.
    샘플레이트가 기준(52,082Hz)의 1/2, 1/3 이면 상관을 그 배수만큼 촘촘하게 뽑아 지연 격자를 맞춘다.
    fs 에는 스트림의 '실제' 샘플레이트를 줘야 한다. 1/3 로 줄인 스트림을 52,082 로 넘기면 지연이 1/3 로
    읽혀서 세면대 소리도 ratio 0.95 이상으로 통과한다.

    반환 dict (창마다 한 값):
      ratio     : 존 안 SRP 피크 / (쌍별로 '물리적으로 가능한 모든 지연' 중 최대 상관의 합).
                  1 에 가까우면 가장 센 도달 방향이 존 안이다. 방의 잔향에 덜 흔들린다.
      norm_peak : 존 안 SRP 피크 / 이론 최댓값. 정중앙에서 온 완전히 일관된 소리면 1.0.
                  잔향이 많으면 변기 안 소리도 작아진다 (방마다 임계값이 달라져서 게이트로는 ratio 를 쓴다).
      est_xy    : (창 수, 2) 존 안에서 가장 센 점 (m). 밖에서 온 소리도 존 안 어딘가로 나온다.
      peak      : 정규화하지 않은 존 피크 (펌웨어의 power)
      frame_t   : 창 가운데 시각 (초, 입력의 처음이 0)
      n_total   : 조용해서 뺀 것까지 합친 창 수,  pmax: 이론 최댓값
      pairs     : 마이크 쌍 목록 [(i, j), ...]. 아래 세 값의 열 순서
      pair_lag_s: (창 수, 쌍 수) 쌍마다 상관이 가장 큰 지연(초). 양수면 i 가 j 보다 늦게 받았다
      pair_peak : (창 수, 쌍 수) 그 상관값 (ratio 의 분모에 들어가는 값)
      pair_neg  : (창 수, 쌍 수) 상관의 가장 작은(음의) 값. 크기가 pair_peak 보다 크면 두 채널의 극성이 반대다
    """
    sig = np.asarray(_as_float(sig4), dtype=np.float64)
    if sig.ndim != 2:
        raise ValueError(f"(채널, 샘플) 2차원 신호가 필요합니다 (지금 모양: {sig.shape})")
    if mics is None:
        m = default_mics()
        zone = default_zone() if zone is None else zone
    else:
        m = np.asarray(mics, dtype=float)
    if sig.shape[0] != len(m):
        raise ValueError(f"채널 {sig.shape[0]}개와 마이크 위치 {len(m)}개가 맞지 않습니다")
    g = _zone_geometry(fs, m, zone)
    win, nfft, L, up = g["win"], g["nfft"], g["max_lag"], g["up"]
    npair = len(g["pairs"])
    out = {"ratio": np.zeros(0), "norm_peak": np.zeros(0), "peak": np.zeros(0),
           "est_xy": np.zeros((0, 2)), "frame_t": np.zeros(0), "n_total": 0, "pmax": g["pmax"],
           "pairs": list(g["pairs"]), "pair_lag_s": np.zeros((0, npair)), "pair_peak": np.zeros((0, npair)),
           "pair_neg": np.zeros((0, npair))}
    n = sig.shape[1]
    if n < win:
        return out
    starts = list(range(0, n - win + 1, win // 2))
    rms = np.array([math.sqrt(float(np.mean(sig[:, a:a + win] ** 2))) for a in starts])
    out["n_total"] = len(starts)
    if not np.isfinite(rms).all() or rms.max() <= 0:
        return out
    floor = rms.max() * 10 ** (-ZONE_SKIP_DB / 20.0)
    ratio, npk, pk, xy, ft, plag, ppk, pneg = [], [], [], [], [], [], [], []
    for a, r in zip(starts, rms):
        if r < floor:
            continue
        w = sig[:, a:a + win]
        X = np.fft.rfft((w - w.mean(axis=1, keepdims=True)) * g["hann"], n=nfft, axis=1)
        R = X[g["pi"]] * np.conj(X[g["pj"]])
        R = R / (np.abs(R) + 1e-9) * g["band"]
        # up > 1 이면 스펙트럼 뒤를 0 으로 채워 올려 뽑는다 (크기는 up 을 곱해 원래와 맞춘다)
        cc = np.fft.irfft(R, n=nfft, axis=1) if up == 1 else np.fft.irfft(R, n=nfft * up, axis=1) * up
        cc = np.concatenate([cc[:, -L:], cc[:, :L + 1]], axis=1)          # 지연 -L..+L
        sz = (cc[g["row"], g["i0"]] * (1.0 - g["fr"]) + cc[g["row"], g["i0"] + 1] * g["fr"]).sum(axis=0)
        b = int(np.argmax(sz))
        cmax = cc.max(axis=1)
        tot = float(cmax.sum())
        ratio.append(sz[b] / max(tot, 1e-9))
        npk.append(sz[b] / g["pmax"])
        pk.append(sz[b])
        xy.append(g["zp"][b, :2])
        ft.append((a + win / 2.0) / float(fs))
        plag.append((cc.argmax(axis=1) - L) / (float(fs) * up))
        ppk.append(cmax)
        pneg.append(cc.min(axis=1))
    out.update(ratio=np.array(ratio), norm_peak=np.array(npk), peak=np.array(pk),
               est_xy=np.array(xy).reshape(-1, 2), frame_t=np.array(ft),
               pair_lag_s=np.array(plag).reshape(-1, npair), pair_peak=np.array(ppk).reshape(-1, npair),
               pair_neg=np.array(pneg).reshape(-1, npair))
    return out


def zone_summary(metrics, ratio_thr):
    """zone_metrics 결과 -> {median_ratio, pass_frac(ratio >= ratio_thr 인 창의 비율), n_frames}."""
    r = np.asarray(metrics["ratio"], dtype=float)
    if len(r) == 0:
        return {"median_ratio": float("nan"), "pass_frac": 0.0, "n_frames": 0}
    return {"median_ratio": float(np.median(r)), "pass_frac": float(np.mean(r >= float(ratio_thr))),
            "n_frames": int(len(r))}


# ====================================================================== 엔진
class DecisionEngine:
    """설정 + 모델 + 게이트를 묶은 것. 오디오 창을 넣으면 판정이 나온다.

    시각 t 는 부르는 쪽이 넘긴다 (이 클래스는 시계를 보지 않는다). 실시간에서는 스트림이 멈춰도 계속
    흐르는 시계를 넘기고, 새 샘플이 안 들어온 hop 에는 step_audio(None, fs, t) 로 시간만 흘려 보낸다.
    그래야 스트림이 끊겼을 때 세션이 제때 끝난다 (마지막 1초를 계속 다시 넣으면 마스킹이 켜진 채로 남는다)."""

    def __init__(self, cfg=None, detectors=None, mics=None, zone=None):
        """mics / zone: 존 게이트가 쓰는 마이크 위치와 존. 둘 다 안 주면 지금 배치(array_config.json).
        mics 만 주면 존은 예전 림 배치의 값이다 (zone_metrics 와 같은 규칙)."""
        self.cfg = load_config(cfg)
        self.detectors = load_detectors(self.cfg) if detectors is None else list(detectors)
        self.gate = ProductGate(self.cfg, self.detectors)
        self.mics = None if mics is None else np.asarray(mics, dtype=float)
        self.zone = zone

    def reset(self):
        self.gate.reset()

    def describe(self):
        return describe(self.cfg, self.detectors)

    def warmup(self):
        """특징 계산과 모델을 한 번 돌려 둔다 (처음 한 번은 2초쯤 걸린다). 게이트 상태는 건드리지 않는다."""
        y = np.random.default_rng(0).standard_normal(WIN).astype(np.float32)
        score(self.detectors, features(peak_normalize(y, PEAK_TARGET)))

    def step_audio(self, sig, fs, t, mics=None, channel_mode=None):
        """sig: (채널, 샘플) 또는 1채널 (샘플,). 마지막 1초(round(fs) 샘플)만 쓴다. t: 그 창의 끝 시각(초).
        채널 고르기 -> 16kHz 창 -> 특징(한 번) -> 검출기별 로짓 -> 게이트. sig=None 이면 입력 없음."""
        if sig is None:
            return self.step_logits(t, None)
        a = _as_float(sig)
        m = mics if mics is not None else self.mics
        w = last_second(a, fs)                             # (샘플, 채널)로 넘어온 입력은 여기서 걸린다
        x, ch = select_channel(w, fs, channel_mode or self.cfg.classifier_input, m, return_index=True)
        y16, valid, level_db = to_model_window(x, fs)
        logits = score(self.detectors, features(y16)) if valid else None
        zone, zone_ok = None, None
        # 존 판정은 검출이 나올 수 있는 창에서만 쓴다 (무음 창은 표가 되지 못한다). 무음 창의 ratio 는
        # 마이크 잡음의 방향일 뿐이라 계산하지 않는다
        if self.cfg.zone.enabled and a.ndim == 2 and valid:
            zm = default_mics() if m is None else np.asarray(m, dtype=float)
            zn = self.zone if (self.zone is not None or m is not None) else default_zone()
            if a.shape[0] != len(zm):
                raise ValueError(f"존 게이트: 채널 {a.shape[0]}개와 마이크 위치 {len(zm)}개가 맞지 않습니다")
            zone = zone_summary(zone_metrics(w, fs, zm, zn), self.cfg.zone.ratio_thr)
            if zone["n_frames"] > 0:
                zone_ok = zone["pass_frac"] >= self.cfg.zone.min_frac
            zone["ok"] = zone_ok
        d = self.gate.step(t, logits, level_db, zone_ok)
        d.valid, d.channel, d.zone = valid, ch, zone
        return d

    def step_logits(self, t, logits, level_db=None, zone_ok=None):
        """이미 계산된 로짓으로 한 스텝 (캐시된 특징을 쓸 때). logits=None 이면 입력 없음."""
        d = self.gate.step(t, logits, level_db, zone_ok)
        d.valid = logits is not None
        return d

    def step_features(self, t, feat, level_db=None, zone_ok=None):
        """이미 계산된 126차원 특징으로 한 스텝."""
        return self.step_logits(t, None if feat is None else score(self.detectors, feat), level_db, zone_ok)
