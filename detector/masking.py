"""
마스킹 출력 엔진 (세션 게이트 + 적응형 마스킹 음)
===================================================
[왜 마스킹인가]
  역위상 상쇄로 광대역 용변 소리를 지우는 것은 물리적으로 불가능하다.
  분류에 수백 ms 가 걸리는데 상쇄는 수십 us 안에 일어나야 하고, 열린 공간에서
  상쇄되는 영역은 파장/10 크기(3kHz면 약 1cm)에 불과하다.
  대신 '덮는' 방식은 확실히 동작한다 (일본 오토히메가 같은 원리).
  우리 차별점은 사람이 버튼을 누르는 대신 '자동 탐지 + 적응형 음량'이다.

[심리음향]
  마스킹은 마스커가 대상과 '같은 임계대역'에 에너지를 가질 때 효과가 있다.
  그래서 흰 잡음이 아니라 방귀 대역(150~3000Hz)을 덮도록 성형한다.

[세션 게이트]
  매 0.5초 독립 판정을 그대로 쓰면 마스킹이 깜빡거려 오히려 더 거슬린다.
  - 켤 때는 빠르게(놓치면 의미 없음), 끌 때는 천천히(비대칭 시상수)
  - 히스테리시스(on/off 임계값 분리)로 채터링 방지
  - 행오버: 용변은 한 번으로 끝나지 않으므로 마지막 탐지 후 일정 시간 유지

[게이트를 밖에서 정할 때]
  제품 경로(runtime.ProductGate)는 '켤지 말지'를 이미 정해서 넘긴다. 그때는 update() 대신
  drive(active, level_db) 를 쓴다. level_db 에는 세션이 열린 순간(마스킹 음이 나오기 전)의
  입력 레벨을 넘긴다. 마스킹 중의 레벨을 넘기면 마스킹 음 자신의 크기를 따라가게 된다.

단독 실행(소리만 들어보기):
    python masking.py --demo
"""

import time
import argparse
import threading

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

BLOCK = 1024
ATTACK_S = 0.3          # 켤 때 페이드 시상수 (초)
RELEASE_S = 2.5         # 끌 때 페이드 시상수 (초)
LEVEL_REF_DB = -45.0    # 적응 음량의 기준 레벨 (dBFS)


class SessionGate:
    """확률 시계열 -> '지금 용변 세션인가' 이진 판정.

    on_thr 로 켜지고 off_thr 아래로 내려간 뒤 hangover 초가 지나야 꺼진다.
    """

    def __init__(self, on_thr=0.70, off_thr=0.35, hangover_s=6.0,
                 attack_s=ATTACK_S, release_s=RELEASE_S):
        self.on_thr = on_thr
        self.off_thr = off_thr
        self.hangover = hangover_s
        self.attack = attack_s
        self.release = release_s
        self.active = False
        self.last_hit = 0.0
        self.smooth = 0.0

    def update(self, prob, now=None):
        now = time.time() if now is None else now
        # 비대칭: 올라갈 때는 '즉시'(피크 홀드), 내려갈 때만 천천히.
        # 방귀는 0.5초 창에서 한두 번만 높게 나오므로, 지수 평활로 올리면
        # 임계값에 닿기 전에 사라져 아예 켜지지 않는다 (실제로 그랬다).
        if prob > self.smooth:
            self.smooth = prob
        else:
            self.smooth += 0.15 * (prob - self.smooth)

        if self.smooth >= self.on_thr:
            self.last_hit = now
            self.active = True
        elif self.active:
            if self.smooth < self.off_thr and (now - self.last_hit) > self.hangover:
                self.active = False
        return self.active

    def remaining(self, now=None):
        if not self.active:
            return 0.0
        now = time.time() if now is None else now
        return max(0.0, self.hangover - (now - self.last_hit))


class Masker:
    """방귀 대역을 덮는 물소리 유사 잡음을 블록 단위로 생성.

    미리 만든 버퍼를 반복하면 루프가 귀에 띄므로, 필터 상태를 유지하며
    매 블록 새로 만든다. 느린 무작위 변조가 '흐르는' 느낌을 준다.
    """

    def __init__(self, sr):
        self.sr = sr
        # 방귀 대역(150~3000Hz)을 덮되 위아래로 조금 여유
        self.bp = butter(4, [160 / (sr / 2), 4500 / (sr / 2)],
                         btype="band", output="sos")
        self.zi = sosfilt_zi(self.bp) * 0.0
        # 핑크 성향(1/f)을 주는 완만한 저역 쉘프
        self.pink = butter(1, 800 / (sr / 2), btype="low", output="sos")
        self.zi_p = sosfilt_zi(self.pink) * 0.0
        self.rng = np.random.default_rng()
        self.env = 1.0
        self.scale = 1.0
        self._calibrate()

    def _calibrate(self):
        """필터 통과 후 RMS 가 대략 0.2 가 되도록 고정 스케일을 한 번 정한다."""
        save = (self.zi.copy(), self.zi_p.copy(), self.env)
        y = np.concatenate([self.block(2048) for _ in range(8)])
        r = np.sqrt(np.mean(y ** 2)) + 1e-9
        self.zi, self.zi_p, self.env = save
        self.scale = 0.2 / r

    def block(self, n):
        x = self.rng.standard_normal(n).astype(np.float32)
        # 핑크 성분을 섞어 쉬익 소리가 아니라 물 흐르는 질감을 만든다
        p, self.zi_p = sosfilt(self.pink, x, zi=self.zi_p)
        x = 0.55 * x + 1.6 * p
        y, self.zi = sosfilt(self.bp, x, zi=self.zi)

        # 0.5~3Hz 대역의 느린 변조 (흐르는 느낌)
        tgt = 0.75 + 0.45 * self.rng.random()
        k = np.exp(-n / (self.sr * 0.35))
        e0, self.env = self.env, self.env * k + tgt * (1 - k)
        env = np.linspace(e0, self.env, n, dtype=np.float32)

        # 블록마다 피크 정규화를 하면 느린 변조가 매번 상쇄돼 '흐르는' 느낌이
        # 사라진다. 고정 스케일을 쓰고 변조는 그대로 살린다.
        return (y * env * self.scale).astype(np.float32)


def mask_gain(active, level_db, base, adapt_db):
    """마스킹 목표 이득(선형). 꺼져 있으면 0.
    level_db(탐지된 소리의 레벨, dBFS)가 있으면 기준(-45dBFS)보다 큰 만큼의 절반을
    ±adapt_db 안에서 더한다."""
    if not active:
        return 0.0
    g = base
    if level_db is not None:
        # 기준(-45dBFS) 대비 소리가 크면 마스킹도 키운다 (상한 있음)
        adj = np.clip((level_db - LEVEL_REF_DB) * 0.5, -adapt_db, adapt_db)
        g *= 10 ** (adj / 20.0)
    return float(g)


class MaskingEngine:
    """세션 게이트 결과에 따라 마스킹 음을 페이드 인/아웃 하며 재생.

    게이트는 두 가지로 쓸 수 있다.
      update(prob, level_db)   : 안에 든 SessionGate 가 확률을 보고 정한다 (예전 방식)
      drive(active, level_db)  : 밖에서 정한 결과를 그대로 따른다 (runtime.ProductGate)
    페이드 시상수는 attack_s / release_s 로 준다. 안 주면 gate 를 넘긴 경우 그 gate 의 값,
    아니면 기본값(0.3초 / 2.5초)."""

    def __init__(self, sr=44100, device=None, base_db=-24.0,
                 adapt_db=6.0, gate=None, attack_s=None, release_s=None):
        import sounddevice as sd
        self.sd = sd
        self.sr = sr
        self.base = 10 ** (base_db / 20.0)
        self.adapt_db = adapt_db
        if attack_s is None:
            attack_s = gate.attack if gate is not None else ATTACK_S
        if release_s is None:
            release_s = gate.release if gate is not None else RELEASE_S
        self.attack = float(attack_s)
        self.release = float(release_s)
        self.gate = gate or SessionGate()      # update() 에서만 쓴다
        self.mask = Masker(sr)
        self.gain = 0.0
        self.target = 0.0
        self.lock = threading.Lock()
        # 페이드 계수 (블록당)
        self.k_up = 1 - np.exp(-BLOCK / (sr * self.attack))
        self.k_dn = 1 - np.exp(-BLOCK / (sr * self.release))
        self.stream = self.sd.OutputStream(
            samplerate=sr, channels=2, blocksize=BLOCK,
            dtype="float32", device=device, callback=self._cb)

    def _cb(self, out, frames, t, status):
        with self.lock:
            tgt = self.target
        k = self.k_up if tgt > self.gain else self.k_dn
        g0 = self.gain
        self.gain += k * (tgt - self.gain)
        env = np.linspace(g0, self.gain, frames, dtype=np.float32)
        if self.gain < 1e-4 and tgt < 1e-4:
            out[:] = 0.0
            return
        y = self.mask.block(frames) * env
        out[:, 0] = y
        out[:, 1] = y

    def start(self):
        self.stream.start()

    def stop(self):
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass

    def update(self, prob, level_db=None):
        """분류 결과를 넣으면 게이트를 갱신하고 목표 음량을 정한다.
        level_db: 탐지된 소리의 레벨(dBFS). 있으면 마스킹 음량을 적응시킨다."""
        active = self.gate.update(prob)
        g = mask_gain(active, level_db, self.base, self.adapt_db)
        with self.lock:
            self.target = g
        return active

    def drive(self, active, level_db=None):
        """밖에서 정한 게이트 결과(active)를 그대로 따른다. 안의 SessionGate 는 건드리지 않는다.
        level_db: 세션이 열린 창의 입력 레벨(dBFS, 마스킹 음이 나오기 전). 음량 공식은 update 와 같다.
        세션 동안 같은 값을 계속 넘기면 음량이 마스킹 음 자신을 따라 흔들리지 않는다."""
        active = bool(active)
        g = mask_gain(active, level_db, self.base, self.adapt_db)
        with self.lock:
            self.target = g
        return active


# ------------------------------------------------------------------ 단독 시험
def _demo():
    import sounddevice as sd
    sr = int(sd.query_devices(kind="output")["default_samplerate"])
    print(f"출력 {sr}Hz. 마스킹 음을 켜고 끄며 재생합니다. Ctrl+C 로 중단.")
    eng = MaskingEngine(sr=sr, base_db=-20.0,
                        gate=SessionGate(hangover_s=2.0, release_s=1.5))
    eng.start()
    try:
        for cycle in range(3):
            print(f"  [{cycle+1}] 탐지됨 -> 마스킹 ON (4초)")
            t0 = time.time()
            while time.time() - t0 < 4:
                eng.update(0.95, level_db=-40)
                time.sleep(0.5)
            print("      소리 멎음 -> 행오버 후 서서히 OFF (6초)")
            t0 = time.time()
            while time.time() - t0 < 6:
                eng.update(0.02)
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        eng.stop()
        print("종료")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="마스킹 음만 들어보기")
    a = ap.parse_args()
    if a.demo:
        _demo()
    else:
        ap.print_help()
