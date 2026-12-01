"""자연음 마스킹 클립 만들기: 시냇물 + 새소리 (보드의 SDRAM 에 올려 스피커가 되풀이해 내는 소리)
==========================================================================================
[왜] 700 Hz 아래는 상쇄(B 전용 표)가 맡고, 그 위는 스피커가 B 보다 조금 큰 소리를 내서 B 를 묻는다.
     지금까지 그 소리는 걸러 낸 잡음(BandMask)이었다. 2026-11-24 에 재 보니 1~3 kHz 는 남고 (+14~16 dB)
     700~1000 Hz 와 3 kHz 위는 모자랐다 (4 kHz +3 dB). 스피커가 1.25 kHz 에서 가장 세고 4 kHz 에서 16 dB 약해서다.
     B 와 가장 닮은 소리는 시냇물이다. 그래서 시냇물 소리를 계산으로 만들고, 마이크에서 B 의 스펙트럼을
     대역마다 같은 여유로 덮게 다듬는다. 새소리를 조금 얹는다.

[소리] 전부 이 파일이 계산한다 (녹음을 쓰지 않는다). 같은 --seed 면 같은 파일이 나온다.
     - 방울: 물속 공기 방울 하나 = 음높이가 조금 올라가며 사그라지는 사인. 굵은 방울, 잔 방울, 물보라를 다섯 층으로 뿌린다.
       방울 수는 느리게도 (몇 초에 한 번) 빠르게도 (1초에 3~20번, 졸졸거림) 출렁인다.
     - 바닥: 네 대역으로 나눠 따로 출렁이는 잡음 (물살). 방울 사이의 빈틈을 메워 B 가 새어 나오지 않게 한다.
     - 새: 휘파람, 두 음, 떨림음, 떠는 긴 음. 20초에 여덟 마디쯤. 물소리가 먼저고 새는 장식이다.
     한 바퀴(기본 20초)는 끝과 처음이 맞물린다: 방울도 출렁임도 한 바퀴를 돌아 이어지게 만든다. 자르거나 겹쳐 잇지 않는다.
     걸러 낸 잡음처럼 들리지 않게 하려고 B 의 녹음 (물소리다) 의 짜임을 재서 방울의 값을 맞췄다 (아래 LAYERS).
     화면의 '짜임' 줄이 그 숫자다: 대역 레벨의 2~20 Hz 출렁임이 같은 스펙트럼의 잡음보다 얼마나 큰가.

[대역] 기본 800 Hz ~ 10 kHz. 한 바퀴 전체의 FFT 에서 깎는다: 700 Hz 아래와 10.5 kHz 위는 0 이다.
     700 Hz 아래는 상쇄의 몫이고 보드의 재생별 맞춤이 그 대역의 J2 를 본다: 마스킹이 거기에 소리를 내면 안 된다.
     위쪽 끝은 10 kHz 를 넘지 못한다: 보드가 26 kHz 로 저장된 클립을 두 배로 보간하는데 그 필터가 10 kHz 까지만 평탄하다.

[모양] --shape b (기본): 마이크(J2)에서 '대역마다 B + 여유' 가 되게 한다. 대역마다
         DAC 쪽 목표 = B 의 크기 * 10^(여유/20) / 스피커 응답
       이다. 표는 2026-11-23 의 B 녹음 15개와 2026-11-24 의 스피커 흰 잡음 측정에서 왔다 (아래 B_RMS, SPEAKER_GAIN).
       run_nature_mask.py report --write-eq 가 새로 잰 표를 주면 --eq 로 바꿔 쓴다.
       J2 하나만 본다 (마이크 평균이 아니다): 상쇄도, 귀로 정한 레벨도, 여유를 읽는 자리도 J2 다.
       design_db 는 이 모양을 적는 값이다 (설계표로 모든 대역이 B + 여유가 되는 레벨). 재생 레벨이 아니다.

[레벨] 0 dB = DAC RMS 1000 (BandMask 와 같은 약속. 보드가 저장된 클립의 RMS 를 재서 맞춘다). 한 샘플의 한계는 8000.
       재생 레벨은 +5 dB 다: 2026-11-24 에 사용자가 상쇄와 같이 들어 보고 정했다 (DAC RMS 1778).
       +5 dB 에서 한계에 닿지 않으려면 파고율(봉우리 / RMS)이 4.5 아래여야 한다. 방울 소리는 그대로 두면 6 을 넘는다.
       그래서 DAC 속도에서 가장 큰 2 ms 를 따라가며 이득을 살짝 내린다 (--crest, 기본 3.5). 자르지 않는다:
       파형이 납작해지지 않으므로 배음이 생기지 않고, 이득이 움직이며 대역 밖에 생긴 것은 뒤의 대역 필터가 지운다.
       새소리까지 더한 마지막 신호에 건다.

[낮은 층] --fill (기본은 없음. 주지 않으면 클립은 한 샘플도 달라지지 않는다).
     2026-11-26 에 문(J2 / J3 쪽, 밖의 사람이 듣는 자리)에서 재 보니 상쇄 뒤에도 315~630 Hz 에 B 가 대역마다 10~32 남았고
     마스킹은 거기에 아무것도 없었다 (700 Hz 아래를 잘라서다). 800 Hz 위의 잡음은 그 아래의 울림을 덮지 못한다.
     --fill "400:19,500:25,630:32" 은 그 대역들에 조용한 물소리 층을 더한다. 값은 마이크 J2 에서의 대역 RMS (ADC 값) 목표이고
     --fill-at-db (기본 +4) 에서의 값이다: 상쇄가 남긴 만큼이다. 상쇄 전 B 보다 10 dB 쯤 작고 800~1600 Hz 대역보다 12~20 dB 작다.
     - 스피커 응답: 이 대역은 흰 잡음 측정(--eq)에 없다 (클립이 거기 소리를 내지 않았다). --fill-speaker (기본 speaker_path.npz,
       run_takes_anc.py 의 스피커 경로 측정) 의 g_error (DAC -> J2) 를 쓴다. 대역 안에서 |g| 가 몇 배씩 움직이고 클립의 힘도
       대역 안에서 고르지 않으므로 (아래 끝의 올림 코사인, 모양 곡선), 대역의 값은 만든 클립의 DAC 힘으로 무게를 준 제곱 평균
       sqrt(sum P(f)|g(f)|^2 / sum P(f)) 이다 (대역 끝은 third_octave() 의 것). 처음에는 고르게 평균한 값으로 만들고,
       만든 클립의 스펙트럼으로 무게를 준 값으로 FILL_WEIGHT_ROUNDS 번 다시 만든다. 그래서 --fill 은 --mic J2 에서만 받는다.
       (2026-11-26 보드 측정 VIEW_20261126_162000 의 J2 400/500/630 = 17.2/20.2/27.0 은 고른 평균의 예측 19/25/32 보다
       0.9~1.9 dB 작았고, 무게를 준 예측 17.0/21.7/28.8 과는 0.1~0.6 dB 안이었다.)
     - J4 (추적 마이크): 같은 레벨에서 낮은 층이 J4 에 얼마나 들어가는지 g_ref (DAC -> J4) 로 어림해 json 의 fill.j4 에 적고,
       B_template_spk.npz 의 J4 (150~900 Hz) 에 견준다. 합격 기준이 아니다 (보드에서 추적 신뢰도를 재야 안다):
       FILL_J4_WARN_DB 를 넘으면 화면에 알린다.
     - 소리: 위와 같은 방법이다. 따로 출렁이는 잡음 바닥 하나 (맨 아래 대역의 아래 끝 ~ 600 Hz) 와 굵은 방울의 층 하나
       (음높이 = 맨 아래 대역의 아래 끝 ~ 800 Hz). 난수는 따로 뽑는다 (씨앗 [--seed, 1]): 800 Hz 위의 방울과 바닥은
       --fill 이 없을 때와 같은 난수에서 나온다. 한 바퀴를 돌아 이어지는 것도 같다.
     - 대역: 맨 아래 채움 대역 중심의 0.875 배 아래는 0 이다 (400 Hz 부터면 350 Hz, 315 Hz 부터면 276 Hz).
       채움 대역은 1/3 옥타브로 이어져 있어야 하고 맨 위가 --lower 바로 아래 대역이어야 한다 (사이에 빈 대역이 없게).
       band_hz 와 mask_hp_hz 는 그대로 위쪽 대역 (--lower ~ --upper) 을 적는다: 보드가 KMC 의 <hp> 로 정하는 잡음은 800 Hz 위에 남는다.
       stop_hz 의 아래 끝은 낮은 층의 0 이 되는 곳이다. JSON 의 "fill" 이 이 층을 적는다 (호스트가 이것을 보고 받아들인다).
     - 레벨: 보드는 클립 전체의 RMS 로 맞추므로 낮은 층을 더하면 같은 --mask-db 에서 위쪽 대역이 작아진다.
       --fill-ref <클립.json> (예: nature_mask_ring.json) 을 주면 위쪽 대역의 J2 예측이 '그 클립을 --fill-at-db 로 낼 때' 와
       같아지는 레벨을 셈해 적는다 (fill.play_db_equivalent. --fill-at-db 보다 조금 높다). 여유 / B / 스피커 값이 기준 클립과
       같은 대역만 견준다 (예: 여유를 바꾼 1250 Hz 는 빼고 따로 적는다). --fill-ref 가 없으면 위쪽 대역이 B + 여유 + --fill-at-db
       가 되는 레벨이다 (design_db 기준). 클립을 쓸 때는 그 레벨로 낸다 (demo_scope.py --mask-db <그 값>).
     - 낮은 층의 목표도 그 레벨에서의 값이다: 같은 레벨에서 J2 의 대역 RMS 가 --fill 의 값이 되게 모양을 잡는다.
     - 힘: 낮은 층은 클립 힘의 FILL_POWER_MAX (20 %) 이하가 기본이다. 315 Hz 의 울림까지 덮는 센 층 (2026-11-26 밤의
       nature_mask_low*) 은 스피커가 그 아래에서 약해 이 몫을 넘는다: --fill-power-max (끝 FILL_POWER_HARD_MAX) 로 그 클립만 올린다.
       준 값은 json 의 fill.power_max 에 적히고 nature_clip.load_clip 이 그 값까지 받는다. 주지 않으면 클립도 json 도 그대로다.

[파일] (firmware_anc/trial 에)
     nature_mask.pcm           올리는 클립: int16, 26041.5 Hz (= 52083 / 2), 한 바퀴. 머리말 없음. 최댓값 30000
     nature_mask.json          클립을 적은 것 (샘플 수, crc32, RMS, 대역, 설계표, 잰 값). 호스트가 읽는다
     nature_mask_preview.wav   48 kHz, 한 바퀴 + 처음 4초 (20.0초에 이음매). 보드가 DAC 로 내는 그대로다:
                               4~8 kHz 를 13 dB 까지 올린 소리라 노트북으로 들으면 날카롭다
     nature_mask_preview_room.wav   같은 소리에 스피커 응답을 건 것 (J2 자리에서 들릴 소리의 어림). 물소리 같은지는 이것으로 듣는다

실행 (firmware_anc/trial 에서):
    python host/make_nature_mask.py                                   # nature_mask.pcm / .json / 미리듣기 두 개
    python host/make_nature_mask.py --eq takes/nature_mask_eq.json    # 새로 잰 스피커 표로 모양을 다시 잡는다
    python host/make_nature_mask.py --lower 1000 --name nature_mask_1000
    python host/make_nature_mask.py --margins 800:3                   # 800 Hz 대역만 여유 3 dB (추적이 흔들릴 때)
    python host/make_nature_mask.py --check                           # 있는 클립을 다시 읽어 숫자만 확인한다
    # 낮은 층 (2026-11-26: 문 쪽에서 상쇄가 남긴 400~630 Hz 를 덮는다. nature_mask_ring 과 같은 위쪽, 1250 Hz 여유만 13)
    python host/make_nature_mask.py --eq takes/nature_mask_eq_door.json --name nature_mask_fill --bed 0.6 \\
        --margins "800:12,1000:14,1250:13,1600:10,2000:10,2500:15,3150:15,4000:9,5000:7,6300:8.5,8000:9" \\
        --fill "400:19,500:25,630:32" --fill-at-db 4 --fill-ref nature_mask_ring.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import zlib

import numpy as np
from scipy import ndimage, signal

FOLDER = Path(__file__).resolve().parent.parent
SCHEMA = "nature-mask-clip-v1"
EQ_SCHEMA = "nature-mask-eq-v1"               # run_nature_mask.py report --write-eq 가 쓰는 파일
NATIVE_FS = 52083                             # DAC 와 마이크의 속도
DIVISOR = 2
RATE = NATIVE_FS / DIVISOR                    # 클립을 저장하는 속도 (26041.5 Hz)
SAMPLES_MIN, SAMPLES_MAX = 8192, 524273       # 보드의 KC 가 받는 샘플 수 (버퍼 524288 - 덧붙이는 15)
HALFBAND_Q14 = (10339, -3183, 1624, -902, 492, -249, 110, -39)     # 보드의 2배 보간 필터 (NatureClip.h 와 같은 값)
LIMIT = 8000                                  # DAC 로 가는 한 샘플의 한계 (BandMask 와 같다)
BASE_RMS = 1000.0                             # 0 dB 일 때의 DAC RMS (BandMask 와 같다)
PLAY_DB = 5.0                                 # 재생 레벨: 2026-11-24 에 사용자가 귀로 정했다
STORE_PEAK = 30000                            # 저장하는 샘플의 최댓값
PREVIEW_FS = 48000
PREVIEW_PEAK = 23000
PREVIEW_TAIL_S = 4.0                          # 미리듣기 끝에 한 번 더 붙이는 앞부분 (이음매를 듣는다)
TOP_REQUIRED_HZ = 8000                        # 여유를 지켜야 하는 맨 위 대역
UPPER_ROLL_HZ = 500.0                         # 위쪽 끝에서 0 까지의 폭
LOWER_STOP = 0.875                            # 아래쪽 끝의 이 배에서 0 이 된다 (800 -> 700 Hz)
# 낮은 층 (--fill). 주지 않으면 아래 값은 하나도 쓰이지 않는다
CANCEL_CUTOFF_HZ = 700.0                      # 상쇄가 맡는 위쪽 끝 (run_takes_anc.py --cutoff 의 기본)
FILL_AT_DB = 4.0                              # --fill 의 목표를 적는 레벨 (2026-11-26 현장의 레벨 +4)
FILL_SPEAKER = FOLDER / "speaker_path.npz"    # 낮은 대역의 스피커 응답 (run_takes_anc.py 의 스피커 경로 측정. g_error = DAC -> J2)
FILL_LOWEST_HZ = 250                          # 채움 대역 중심의 아래 한계 (스피커 경로 측정이 100 Hz 부터이고 그 아래는 스피커가 거의 못 낸다)
FILL_SEED_SALT = 1                            # 낮은 층의 난수: [--seed, 이 값]. 위쪽의 난수 순서를 건드리지 않는다
FILL_LAYER = dict(name="gurgle_fill", rate=150.0, f0_top=800.0, swell=(3.0, 20.0, 4.0))   # 낮은 굵은 방울 (아래 끝은 맨 아래 대역의 아래 끝)
FILL_BED_TOP = 600.0                          # 낮은 층의 잡음 바닥: 맨 아래 대역의 아래 끝 ~ 이 값 (그 위는 BED_BANDS 의 첫 대역)
FILL_POWER_MAX = 0.2                          # 낮은 층의 힘은 클립 전체의 이 몫 이하 (넘으면 '조용한 층' 이 아니다: 만들지 않는다)
FILL_POWER_HARD_MAX = 0.5                     # --fill-power-max 로 올릴 수 있는 끝 (울림을 덮는 센 낮은 층. 주지 않으면 FILL_POWER_MAX)
FILL_TOLERANCE_DB = 1.0                       # 같은 레벨에서 낮은 층의 J2 예측이 목표의 이 안
REF_TOLERANCE_DB = 0.3                        # 같은 레벨에서 위쪽 대역이 기준 클립의 이 안
FILL_WEIGHT_ROUNDS = 2                        # 클립 스펙트럼으로 무게를 준 스피커 응답으로 다시 만드는 횟수
FILL_J4_SOUND = FOLDER / "B_template_spk.npz"  # J4 어림의 기준: 소리의 J4 (150~900 Hz, b_start~b_end). 없으면 견주지 않는다
FILL_J4_BAND = (150.0, 900.0)                 # 보드가 J4 로 소리를 따라가는 대역
FILL_J4_WARN_DB = -12.0                       # 낮은 층의 J4 어림이 소리의 J4 보다 이만큼 작지 않으면 알린다 (합격 기준이 아니다)

NOMINAL = {-7: 200, -6: 250, -5: 315, -4: 400, -3: 500, -2: 630, -1: 800, 0: 1000, 1: 1250, 2: 1600, 3: 2000,
           4: 2500, 5: 3150, 6: 4000, 7: 5000, 8: 6300, 9: 8000, 10: 10000}       # 1/3 옥타브 번호 -> 부르는 이름
BAND_OF = {name: n for n, name in NOMINAL.items()}

# 설계표 (대역 800 ... 10000 Hz 순서). --eq 를 주면 그 파일의 값이 대신 쓰인다.
TABLE_CENTRES = (800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000)
EQ_SOURCE = "speaker_white_20261124 (J2/J3/J4), secondary_20261123_214326 (J1)"
B_RMS = {  # takes/B_20261123_191539_*.wav, 15개의 중앙값. 52 kHz 에서의 ADC 값
    "J1": [33.76, 33.13, 70.72, 70.67, 49.76, 41.26, 30.59, 35.22, 28.59, 11.76, 16.34, 19.36],
    "J2": [22.96, 16.46, 31.48, 34.97, 24.06, 21.06, 17.02, 23.16, 30.46, 19.94, 18.93, 23.80],
    "J3": [19.25, 15.01, 38.80, 44.64, 29.92, 21.19, 23.49, 45.43, 34.85, 20.20, 20.47, 33.51],
    "J4": [36.23, 25.32, 44.16, 50.59, 34.05, 29.83, 27.75, 35.08, 32.12, 16.92, 16.76, 19.98]}
SPEAKER_GAIN = {  # 스피커 -> 마이크 (마이크 값 / DAC 값).
    # J2 / J3 / J4: takes/speaker_white_20261124.wav (2026-11-24 의 흰 잡음 10초)
    # J1: takes/secondary_20261123_214326.wav (11-24 에는 J1 을 받지 않았다. 그 녹음의 J2 는 11-24 의 J2 와 0.7 dB 안에서 같다)
    "J1": [0.1137, 0.2060, 0.4527, 0.2441, 0.2610, 0.1858, 0.1158, 0.0814, 0.1063, 0.0397, 0.0513, 0.0643],
    "J2": [0.0913, 0.1924, 0.4051, 0.3006, 0.2317, 0.1334, 0.0933, 0.0660, 0.1443, 0.0635, 0.0675, 0.0550],
    "J3": [0.1212, 0.2180, 0.4801, 0.3375, 0.2374, 0.1081, 0.0912, 0.0908, 0.0966, 0.1096, 0.0660, 0.0649],
    "J4": [0.1222, 0.2045, 0.4411, 0.1922, 0.1805, 0.1157, 0.0892, 0.0831, 0.0816, 0.0470, 0.0583, 0.0537]}

# 방울 하나: x(t) = a * sin(2 pi f0 (t + 0.5 xi d t^2)) * exp(-d t),  d = 0.13 f0 + 0.0072 f0^1.5  (van den Doel)
BUBBLE = dict(damp=(0.13, 0.0072), rise=(0.02, 0.18), size=(0.08, 1.0), size_power=1.5, tail=6.9, longest_s=0.06)
# 방울의 층: 1초에 뿌리는 방울 수 (rate), 음높이 범위 (f0), 방울 수의 빠른 출렁임 (swell: 아래 Hz, 위 Hz, 깊이 dB).
# 굵은 방울(gurgle)과 잔 방울(babble)은 드물게 뿌린다: 한 대역에 1초에 30~60개. 방울 하나하나가 '뽀글' 하고 들려야 물소리다.
# 물보라(spray)는 촘촘히 뿌리고 무리 지어 몰려오게 한다 (빠른 출렁임): 4 kHz 위는 DAC 출력의 대부분이라
# 낱낱의 방울이 튀면 봉우리 누르기가 일을 많이 한다.
# 값은 B (2026-11-23 의 녹음, J2) 의 짜임을 재서 맞췄다: 1~2.5 kHz 대역의 첨도 4.6~5.6, 대역 포락선의 2~20 Hz 변조가
# 같은 스펙트럼의 잡음의 2~4 배. 800 Hz ~ 10 kHz 에 맞춘 값이다 (아래쪽 끝을 내리면 맨 아래 층의 범위도 내려간다).
LAYERS = (dict(name="gurgle_lo", rate=220.0, f0=(450.0, 900.0), swell=(3.0, 20.0, 2.0)),
          dict(name="gurgle_hi", rate=110.0, f0=(900.0, 1800.0), swell=(3.0, 20.0, 5.0)),
          dict(name="babble_lo", rate=160.0, f0=(1400.0, 2700.0), swell=(3.0, 20.0, 6.0)),
          dict(name="babble_hi", rate=500.0, f0=(2700.0, 5200.0), swell=(3.0, 32.0, 8.0)),
          dict(name="spray", rate=12800.0, f0=(4200.0, 12000.0), swell=(3.0, 64.0, 7.0)))
# 방울 수의 느린 출렁임 (아래 Hz, 위 Hz, 깊이 dB): 모든 층에 걸리고 층마다 따로 뽑는다. 출렁임은 사인들의 합이고 힘이 1/f 다.
RATE_SWELL = (0.05, 1.5, 2.5)
SWELL_BOUND = 1.5                             # 출렁임은 표준편차의 이 배를 넘지 않는다 (tanh 로 부드럽게): 방울이 한꺼번에 몰려 봉우리가 되지 않게
BED_BANDS = ((600.0, 1500.0), (1500.0, 3500.0), (3500.0, 7000.0), (7000.0, 13000.0))
BED_SWELL = (0.3, 6.0, 1.5)                   # 바닥 잡음의 출렁임 (아래 Hz, 위 Hz, 깊이 dB). 대역마다 따로 뽑는다
SWELL_POINTS = 16384                          # 출렁임 한 바퀴를 적는 점의 수
BUBBLE_BATCH = 1 << 21                        # 방울을 한꺼번에 그릴 때의 크기 (방울 수 * 샘플 수)
BIRD_ORDER = ("whistle", "trill", "two", "warble", "whistle", "trill", "two", "whistle")
BIRD_FIRST_S, BIRD_GAP_S, BIRD_END_S = 1.3, (1.6, 3.2), 0.8
BIRD_HARMONIC = 10 ** (-24 / 20)              # 둘째 배음의 크기
BIRD_EDGE_S = 0.012
PEAK_WINDOW_S = 0.001                         # 봉우리 누르기가 보는 창의 반쪽 (±1 ms)
PEAK_AIM = 0.96                               # 목표 파고율의 이 배까지 누른다 (대역 필터 뒤에 조금 되살아난다)
PEAK_ROUNDS = 10
SHAPE_ROUNDS, SHAPE_ROUNDS_AFTER_PEAK, SHAPE_DONE_DB = 8, 3, 0.1

# 합격 기준 (명세 5.6)
LOW_STOP_DB, HIGH_STOP_DB = -50.0, -40.0
RMS_TOLERANCE = 0.01
CREST_SLACK = 0.2                             # 마지막 파고율은 --crest + 이 값 이하
SHAPE_ERROR_DB = 0.3
STEADY_P10_DB = -4.0
BIRD_POWER_MAX, BIRD_LEVEL_DB, BIRD_GAP_MIN_S = 0.10, 1.0, 1.2
SEAM_WINDOW, SEAM_OTHERS, SEAM_SLACK_DB = 4096, 32, 3.0
# 짜임을 재는 창 (합격 기준이 아니다. JSON 에 적고, 방울 하나가 튀면 화면에 알린다)
TEXTURE_WINDOW, TEXTURE_HOP = 512, 128        # 20 ms Hann, 5 ms 씩 옮긴다
TEXTURE_MOD_HZ = ((2.0, 8.0), (8.0, 20.0))
TICK_WARN_DB = 3.5                            # 가장 큰 20 ms 가 99.9 백분위보다 이만큼 크면 알린다


# ---------------------------------------------------------------------------------------------------------
# 보드의 재생 산술 (NatureClip.h 와 한 샘플도 다르지 않아야 한다)

def stored_rms(pcm):
    """저장된 샘플의 RMS (보드가 KCJ 에서 재는 값)."""
    x = np.asarray(pcm, dtype=np.int64)
    return float(np.sqrt(float(np.sum(x * x)) / len(x)))


def gain_q16(db, rms):
    """레벨 dB (0 dB = DAC RMS 1000) 와 저장 RMS -> 보드의 정수 이득 (Q16)."""
    return int(round(65536.0 * BASE_RMS * 10.0 ** (db / 20.0) / rms))


def dac_model(pcm, db, frames, start=0, clamp=True):
    """보드가 DAC 로 내는 값 (포락선이 다 올라온 동안). 되감은 뒤의 프레임 j 는 저장 샘플 (start + 7 + j // 2) % N 에서 나온다:
    짝수 프레임 = 저장된 샘플 그대로, 홀수 프레임 = 그 샘플과 다음 샘플 사이를 반대역 필터(8쌍, Q14)로 보간한 값.
    그 뒤 y = clamp((v * gain + 32768) >> 16, ±8000). clamp=False 면 한계를 걸지 않은 값을 돌려준다."""
    x = np.asarray(pcm, dtype=np.int64)
    n = len(x)
    half = (frames + 1) // 2
    p = (start + 7 + np.arange(half, dtype=np.int64)) % n
    acc = np.full(half, 8192, dtype=np.int64)
    for k, c in enumerate(HALFBAND_Q14):
        acc += c * (x[(p - k) % n] + x[(p + 1 + k) % n])
    v = np.empty(2 * half, dtype=np.int64)
    v[0::2] = x[p]
    v[1::2] = acc >> 14                                   # 산술 시프트 (바닥)
    y = (v[:frames] * gain_q16(db, stored_rms(x)) + 32768) >> 16
    return np.clip(y, -LIMIT, LIMIT) if clamp else y


# ---------------------------------------------------------------------------------------------------------
# 재는 법 (클립은 주기 신호다: 창 없이 한 바퀴 통째의 FFT 로 잰다)

def period_power(sig, fs):
    """주기 신호의 한 바퀴 -> (주파수, 칸마다의 힘). sum(힘) == mean(sig ** 2)."""
    sig = np.asarray(sig, dtype=np.float64)
    n = len(sig)
    power = np.abs(np.fft.rfft(sig)) ** 2 / (n * n)
    power[1:] *= 2
    if n % 2 == 0:
        power[-1] /= 2
    return np.fft.rfftfreq(n, 1.0 / fs), power


def band_power(freq, power, lo, hi):
    """[lo, hi) 안의 힘 (값^2)."""
    return float(power[(freq >= lo) & (freq < hi)].sum())


def third_octave(n):
    """n 번째 1/3 옥타브 대역 (n = 0 이 1 kHz): (중심, 아래 끝, 위 끝)."""
    fc = 1000.0 * 10 ** (n / 10)
    return fc, fc * 10 ** (-1 / 20), fc * 10 ** (1 / 20)


def stop_db(freq, power, passband, stop, width):
    """막은 대역이 통과 대역보다 몇 dB 아래인가: stop 을 width Hz 조각으로 나눠 가장 센 조각의 평균 힘 밀도를
    passband 의 평균 힘 밀도와 견준다 (음수일수록 잘 막은 것)."""
    reference = band_power(freq, power, *passband) / (passband[1] - passband[0])
    worst = 0.0
    lo = stop[0]
    while lo < stop[1]:
        hi = min(lo + width, stop[1])
        worst = max(worst, band_power(freq, power, lo, hi) / (hi - lo))
        lo = hi
    return float(10 * np.log10(worst / reference)) if worst > 0 else float("-inf")


# ---------------------------------------------------------------------------------------------------------
# 설계표: 대역마다 DAC 쪽 목표

def default_params():
    """합성에 쓰는 값 전부 (명령줄 옵션 + 소리를 정하는 값). synthesize() 에 고친 사본을 준다."""
    return dict(name="nature_mask", seconds=20.0, lower=800.0, upper=10000.0, shape="b", mic="J2", margin_db=6.0,
                margins={}, eq=None, seed=20261124, birds=True, bird_db=2.0, bed=0.35, crest=3.5,
                layers=[dict(layer, f0=list(layer["f0"]), swell=list(layer["swell"])) for layer in LAYERS],
                rate_swell=list(RATE_SWELL), swell_bound=SWELL_BOUND, bed_swell=list(BED_SWELL), bubble=dict(BUBBLE),
                fill={}, fill_at_db=FILL_AT_DB, fill_speaker=None, fill_ref=None, fill_gain=None)


def load_eq(path, mic):
    """--eq 파일 (run_nature_mask.py report --write-eq) -> (스피커 응답 {대역: 값}, B 의 크기 {대역: 값}, 출처).
    값이 비어 있는(null) 대역은 뺀다: 그 대역은 이 파일 안의 표를 쓴다."""
    path = Path(path)
    try:
        eq = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"EQ 파일 {path} 을 읽지 못했습니다 ({exc})")
    if not isinstance(eq, dict) or eq.get("schema") != EQ_SCHEMA:
        raise ValueError(f"{path.name} 은 {EQ_SCHEMA} 파일이 아닙니다")
    try:
        centres = [int(c) for c in eq["centre_hz"]]
        gain = list(eq["speaker_gain"][mic])
        b = list((eq.get("b_rms") or {}).get(mic) or [None] * len(centres))
        if len(gain) != len(centres) or len(b) != len(centres):
            raise ValueError
        gain = {c: float(v) for c, v in zip(centres, gain) if v is not None}
        b = {c: float(v) for c, v in zip(centres, b) if v is not None}
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{path.name} 에 {mic} 의 스피커 표(centre_hz, speaker_gain)가 없거나 길이가 대역 수와 다릅니다")
    if not gain or not all(np.isfinite(v) and v > 0 for v in list(gain.values()) + list(b.values())):
        raise ValueError(f"{path.name} 의 표가 비었거나 0 이하이거나 숫자가 아닌 값이 있습니다")
    return gain, b, f"{path.name} ({eq.get('stamp', '시각 없음')})"


def design_bands(lower, upper, fill=()):
    """설계 대역: 중심이 아래쪽 끝의 0.99 배 이상이고 대역의 아래 끝이 위쪽 끝보다 낮은 1/3 옥타브들.
    위쪽 끝이 자르는 대역은 cover (덮는 폭의 몫) 가 1 보다 작다. 아래쪽 끝이 자르는 대역은 1 로 둔다:
    그 대역의 여유를 소리가 나는 부분이 다 진다.
    fill (낮은 층의 대역 이름들) 을 주면 그 대역을 앞에 붙인다 (fill=True, required=False: 여유를 따지지 않는다)."""
    bands = []
    fill = set(int(name) for name in fill)
    for n in sorted(NOMINAL):
        fc, lo, hi = third_octave(n)
        if fill and NOMINAL[n] in fill:
            bands.append(dict(n=n, name=NOMINAL[n], centre=fc, lo=lo, hi=hi, cover=1.0, required=False, fill=True))
        elif fc >= 0.99 * lower and lo < upper:
            bands.append(dict(n=n, name=NOMINAL[n], centre=fc, lo=lo, hi=hi,
                              cover=(min(hi, upper) - lo) / (hi - lo), required=NOMINAL[n] <= TOP_REQUIRED_HZ))
    if not bands:
        raise ValueError(f"{lower:g}~{upper:g} Hz 에는 1/3 옥타브 대역이 하나도 들어가지 않습니다")
    if not any(band["required"] for band in bands if not band.get("fill")):
        for band in bands:
            band["required"] = not band.get("fill")
    return bands


def check_fill_bands(fill, lower):
    """--fill 의 대역 이름들을 본다: 1/3 옥타브 이름이고, FILL_LOWEST_HZ 이상이고, 이어져 있고, 맨 위가 --lower 바로 아래 대역이다.
    반환: 오름차순 이름 목록. 어긋나면 ValueError."""
    names = sorted(int(name) for name in fill)
    first_main = min(n for n in NOMINAL if third_octave(n)[0] >= 0.99 * lower)
    want = [NOMINAL[n] for n in range(first_main - len(names), first_main)]
    if any(name not in BAND_OF for name in names) or names != want or names[0] < FILL_LOWEST_HZ:
        raise ValueError(f"--fill 의 대역은 1/3 옥타브 이름이고 이어져 있어야 하며 맨 위가 {NOMINAL[first_main]} Hz 바로 아래 대역이어야 합니다 "
                         f"({FILL_LOWEST_HZ} Hz 이상. 예: 400:19,500:25,630:32). 받은 것: {', '.join(map(str, names))}")
    return names


def edge_lower(p):
    """대역 필터가 올라오기 시작하는 곳의 기준 (그 0.875 배 아래는 0): 낮은 층이 있으면 맨 아래 채움 대역의 중심, 없으면 --lower."""
    return float(min(int(name) for name in p["fill"])) if p.get("fill") else p["lower"]


def fill_speaker_file(path):
    """--fill-speaker 의 경로 (없으면 FILL_SPEAKER). json 에는 firmware_anc/trial 안이면 그 안의 상대 경로로 적는다."""
    path = Path(path) if path else FILL_SPEAKER
    if not path.is_absolute() and not path.is_file() and (FOLDER / path).is_file():
        path = FOLDER / path
    return path


def fill_speaker_curve(path):
    """speaker_path.npz -> dict(freq, g_error, g_ref (없으면 None), lo_ok, hi_ok, stamp, sha256, file, name)."""
    path = fill_speaker_file(path)
    try:
        raw = path.read_bytes()
        with np.load(path, allow_pickle=False) as data:
            freq, g = np.asarray(data["freq"], dtype=np.float64), np.asarray(data["g_error"])
            g_ref = np.asarray(data["g_ref"]) if "g_ref" in data else None
            channel = int(data["error_channel"]) if "error_channel" in data else 2
            lo_ok = float(data["probe_lo"]) if "probe_lo" in data else 100.0
            hi_ok = float(data["probe_hi"]) if "probe_hi" in data else 1500.0
            stamp = str(data["stamp"]) if "stamp" in data else "시각 없음"
    except (OSError, KeyError, ValueError) as exc:
        raise ValueError(f"스피커 경로 파일 {path} 을 읽지 못했습니다 ({exc})")
    if channel != 2:
        raise ValueError(f"{path.name} 은 J{channel} 의 스피커 경로입니다 (--fill 은 J2 의 측정이 있어야 한다)")
    try:
        shown = str(path.resolve().relative_to(FOLDER)).replace("\\", "/")
    except ValueError:
        shown = str(path)
    return dict(freq=freq, g_error=g, g_ref=g_ref, lo_ok=lo_ok, hi_ok=hi_ok, stamp=stamp,
                sha256=hashlib.sha256(raw).hexdigest(), file=shown, name=path.name)


def weighted_gain(freq, power, curve_freq, g, lo, hi):
    """[lo, hi) 안에서 클립의 힘 power(freq) 로 무게를 준 스피커 응답 크기: sqrt(sum P |g|^2 / sum P). 힘이 없으면 고른 평균."""
    k = (freq >= lo) & (freq < hi)
    g2 = np.interp(freq[k], curve_freq, np.abs(g) ** 2)
    weight = power[k]
    if weight.sum() <= 0:
        return float(np.sqrt(np.mean(g2))) if k.any() else 0.0
    return float(np.sqrt(np.sum(weight * g2) / np.sum(weight)))


def load_fill_speaker(path, names):
    """--fill-speaker (speaker_path.npz) -> ({대역: J2 응답 크기}, 출처, 곡선). 대역 끝 (third_octave) 안의 |g_error| 를 고르게
    제곱 평균한다 (첫 만들기에만 쓴다. 그 뒤는 만든 클립의 스펙트럼으로 무게를 준 값: weighted_gain)."""
    curve = fill_speaker_curve(path)
    freq, g = curve["freq"], curve["g_error"]
    gain = {}
    for name in names:
        _, lo, hi = third_octave(BAND_OF[name])
        if lo < curve["lo_ok"] or hi > curve["hi_ok"]:
            raise ValueError(f"{curve['name']} 은 {curve['lo_ok']:g}~{curve['hi_ok']:g} Hz 만 쟀습니다 ({name} Hz 대역은 {lo:.0f}~{hi:.0f} Hz)")
        k = (freq >= lo) & (freq < hi)
        value = float(np.sqrt(np.mean(np.abs(g[k]) ** 2))) if k.any() else 0.0
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{curve['name']} 의 {name} Hz 대역 응답이 0 이거나 숫자가 아닙니다")
        gain[name] = value
    return gain, f"{curve['name']} ({curve['stamp']}, g_error)", curve


def load_fill_ref(path):
    """--fill-ref (기준 클립의 .json) -> 견주는 데 쓰는 값만 담은 dict."""
    path = Path(path)
    if not path.is_file() and not path.is_absolute() and (FOLDER / path).is_file():
        path = FOLDER / path
    try:
        ref = json.loads(path.read_text(encoding="utf-8-sig"))
        design = ref["design"]
        out = dict(name=str(ref["name"]), crc32=str(ref["crc32"]), design_db=float(ref["design_db"]),
                   centre_hz=[int(c) for c in design["centre_hz"]], margins_db=[float(v) for v in design["margins_db"]],
                   b_rms=[float(v) for v in design["b_rms"]], speaker_gain=[float(v) for v in design["speaker_gain"]],
                   required=[bool(v) for v in design["required"]],
                   dac_band_rms_at_0db=[float(v) for v in design["dac_band_rms_at_0db"]])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"--fill-ref {path} 을 읽지 못했습니다 (make_nature_mask.py 가 --shape b 로 만든 클립의 json 이어야 한다: {exc})")
    if ref.get("schema") != SCHEMA or ref.get("fill") or ref.get("design", {}).get("fill_band"):
        raise ValueError(f"--fill-ref {path.name} 은 낮은 층이 없는 자연음 클립의 json 이어야 합니다")
    return out


def make_design(p):
    """옵션 -> 설계표 (대역마다 B, 스피커 응답, 여유, DAC 쪽 목표). JSON 에 그대로 적는 dict 와 대역 목록을 돌려준다."""
    fill = {int(name): float(value) for name, value in dict(p.get("fill") or {}).items()}
    bands = design_bands(p["lower"], p["upper"], fill)
    names = [band["name"] for band in bands]
    margins = {}
    for name, value in dict(p.get("margins") or {}).items():
        if int(name) not in names:
            raise ValueError(f"--margins 의 {name} Hz 는 이 클립의 대역이 아닙니다 (대역: {', '.join(map(str, names))})")
        margins[int(name)] = float(value)
    # 낮은 층의 대역은 여유의 기본이 0 이다 (목표가 곧 --fill 의 값). --margins 로 그 대역을 주면 목표를 그만큼 옮긴다
    margin = [margins.get(name, 0.0 if name in fill else float(p["margin_db"])) for name in names]
    cover = [band["cover"] for band in bands]
    b_rms = gain = None
    source = "표 없음 (--shape flat: 대역마다 같은 DAC 힘)"
    if p["shape"] == "b":
        mic = p["mic"]
        if mic not in B_RMS:
            raise ValueError("--mic 는 J1 ~ J4")
        table_b = dict(zip(TABLE_CENTRES, B_RMS[mic]))
        table_g = dict(zip(TABLE_CENTRES, SPEAKER_GAIN[mic]))
        source = EQ_SOURCE
        if p.get("eq"):
            eq_gain, eq_b, source = load_eq(p["eq"], mic)
            kept = [name for name in names if name not in eq_gain and name in table_g]
            if kept:
                source += f" · {', '.join(map(str, kept))} Hz 는 {EQ_SOURCE}"
            table_g.update(eq_gain)
            table_b.update(eq_b)
        fill_info = None
        if fill:
            # 낮은 층: 스피커 응답은 스피커 경로 측정에서. 'B' 칸에는 목표를 설계표의 틀 (design_db 에서 B + 여유) 로 옮긴 값을 적는다:
            # 위쪽 대역이 B + 여유 + (--fill-at-db - 기준 클립의 design_db) 인 레벨에서 J2 가 --fill 의 값이 되도록
            names_fill = check_fill_bands(fill, p["lower"])
            uniform, fill_source, curve = load_fill_speaker(p.get("fill_speaker"), names_fill)
            # 앞서 만든 클립의 스펙트럼으로 무게를 준 값이 있으면 (synthesize 의 다시 만들기) 그것으로 모양을 잡는다
            weighted = {int(k): float(v) for k, v in dict(p.get("fill_gain") or {}).items()}
            fill_gain = {name: weighted.get(name, uniform[name]) for name in names_fill}
            ref = load_fill_ref(p["fill_ref"]) if p.get("fill_ref") else None
            ref_db = ref["design_db"] if ref else 0.0
            shift = 10 ** (-(float(p["fill_at_db"]) - ref_db) / 20)
            for name in names_fill:
                table_g[name] = fill_gain[name]
                table_b[name] = fill[name] * shift
            fill_info = dict(centre_hz=names_fill, target_j2=[fill[name] for name in names_fill], at_db=float(p["fill_at_db"]),
                             speaker_gain=[fill_gain[name] for name in names_fill],
                             speaker_gain_uniform=[uniform[name] for name in names_fill],
                             speaker_weighted=bool(weighted), speaker_file=curve["file"], speaker_sha256=curve["sha256"],
                             speaker_source=fill_source,
                             frame_db=float(p["fill_at_db"]) - ref_db, ref=ref,
                             note="target_j2 = 같은 레벨에서 J2 의 대역 RMS 목표 (ADC 값). frame_db = 위쪽 대역이 B + 여유보다 "
                                  "몇 dB 큰 레벨에서의 목표인가 (--fill-at-db - 기준 클립의 design_db). speaker_gain = 모양을 잡을 때 쓴 "
                                  "응답 (speaker_weighted 면 앞서 만든 클립의 스펙트럼으로 무게를 준 값), speaker_gain_uniform = 대역 안의 고른 평균")
            if p.get("fill_power_max") is not None:        # --fill-power-max 를 줄 때만 적는다 (주지 않으면 json 이 지금까지와 같다)
                fill_info["power_max"] = float(p["fill_power_max"])
        missing = [name for name in names if name not in table_g or name not in table_b]
        if missing:
            raise ValueError(f"표에 없는 대역: {', '.join(map(str, missing))} Hz (--shape flat 은 표 없이 만든다)")
        b_rms = [table_b[name] for name in names]
        gain = [table_g[name] for name in names]
        target = [b * 10 ** (m / 20) * np.sqrt(c) / g for b, m, c, g in zip(b_rms, margin, cover, gain)]
    elif p["shape"] == "flat":
        target = [float(np.sqrt(c)) for c in cover]
    else:
        raise ValueError("--shape 는 b 또는 flat")
    design = dict(mic=p["mic"], shape=p["shape"], margin_db=float(p["margin_db"]), centre_hz=names, margins_db=margin,
                  b_rms=b_rms, speaker_gain=gain, eq_source=source, cover=[round(c, 4) for c in cover],
                  required=[band["required"] for band in bands], target_dac_rms=[float(t) for t in target])
    if fill:                                               # 낮은 층이 없으면 설계표의 키도 지금까지와 같다
        design["fill_band"] = [bool(band.get("fill")) for band in bands]
        design["fill"] = fill_info
    return design, bands


def bands_of(design, lower, upper):
    """JSON 의 설계표 -> 대역 목록 (--check 가 쓴다)."""
    bands = design_bands(lower, upper, (design.get("fill") or {}).get("centre_hz") or ())
    if [band["name"] for band in bands] != list(design["centre_hz"]):
        raise ValueError("설계표의 대역이 band_hz 와 맞지 않습니다")
    return bands


def smooth_curve(freq, bands, db):
    """대역 중심의 dB 값을 로그 주파수에서 곧게 이은 곡선 (첫 중심 아래와 끝 중심 위는 그 값 그대로). 크기 배수를 돌려준다."""
    logc = np.log([band["centre"] for band in bands])
    return 10 ** (np.interp(np.log(np.maximum(freq, 1.0)), logc, db) / 20)


# ---------------------------------------------------------------------------------------------------------
# 합성

def swell(rng, total_s, f_lo, f_hi, points=SWELL_POINTS):
    """한 바퀴에 꼭 맞는 출렁임 (평균 0, 표준편차 1): 한 바퀴에 정수 번 도는 사인들의 합, 크기 k^-0.5 (힘이 1/f).
    한 바퀴에 points 개의 점으로 돌려준다."""
    first, last = max(1, int(np.ceil(f_lo * total_s - 1e-9))), int(np.floor(f_hi * total_s + 1e-9))
    out = np.zeros(points)
    if last < first:
        return out
    t = np.arange(points) / points
    for k, phase in zip(range(first, last + 1), rng.random(last - first + 1)):
        out += k ** -0.5 * np.sin(2 * np.pi * (k * t + phase))
    return out / out.std()


def swell_db(rng, total_s, parts, bound=None):
    """여러 출렁임 (아래 Hz, 위 Hz, 깊이 dB) 을 더한 dB 곡선. bound 를 주면 출렁임마다 표준편차의 bound 배를 넘지 않게
    부드럽게 누른다 (bound * tanh(값 / bound))."""
    out = np.zeros(SWELL_POINTS)
    for f_lo, f_hi, depth in parts:
        one = swell(rng, total_s, f_lo, f_hi)
        out += depth * (bound * np.tanh(one / bound) if bound else one)
    return out


def bubble_layer(rng, n2, total_s, rate, f_lo, f_hi, swells, bubble, bound=None):
    """한 층의 방울들을 52 kHz 한 바퀴(n2 샘플)에 그린다. 끝을 넘는 방울은 처음으로 돌아가 이어진다.
    시작 시각은 포아송 과정이다: 1초에 rate 개가 출렁임만큼 늘었다 줄었다 한다. 반환 (신호, 방울 수)."""
    density = 10 ** (swell_db(rng, total_s, swells, bound) / 20)
    count = int(rng.poisson(rate * total_s * density.max()))
    starts = rng.random(count) * n2
    keep = rng.random(count) < density[(starts / n2 * SWELL_POINTS).astype(np.int64)] / density.max()
    starts = starts[keep]
    f0 = np.exp(rng.uniform(np.log(f_lo), np.log(f_hi), len(starts)))
    rise = rng.uniform(bubble["rise"][0], bubble["rise"][1], len(starts))
    amp = rng.uniform(bubble["size"][0], bubble["size"][1], len(starts)) ** bubble["size_power"]     # 작은 것이 많고 큰 것은 드물다
    damp = bubble["damp"][0] * f0 + bubble["damp"][1] * f0 ** 1.5
    length = (np.minimum(bubble["tail"] / damp, bubble["longest_s"]) * NATIVE_FS).astype(np.int64) + 1
    first = np.ceil(starts).astype(np.int64)
    lead = (first - starts) / NATIVE_FS                    # 첫 샘플까지의 시간 (시작 시각은 샘플 사이에 있다)
    out = np.zeros(n2)
    order = np.argsort(length, kind="stable")              # 길이가 비슷한 것끼리 묶어 한꺼번에 그린다
    at = 0
    while at < len(order):
        end = min(len(order), at + max(1, BUBBLE_BATCH // int(length[order[at]])))
        while end - at > 1 and (end - at) * int(length[order[end - 1]]) > BUBBLE_BATCH:
            end = at + (end - at) // 2
        pick = order[at:end]
        at = end
        longest = int(length[pick[-1]])
        step = np.arange(longest)
        tau = lead[pick, None] + step[None, :] / NATIVE_FS
        d = damp[pick, None]
        sig = amp[pick, None] * np.sin(2 * np.pi * f0[pick, None] * (tau + 0.5 * rise[pick, None] * d * tau * tau))
        sig *= np.exp(-d * tau)
        sig[step[None, :] >= length[pick, None]] = 0.0
        index = (first[pick, None] + step[None, :]) % n2
        out += np.bincount(index.ravel(), weights=sig.ravel(), minlength=n2)
    return out, len(starts)


def halve(x2, n):
    """52 kHz 한 바퀴 -> 26 kHz 한 바퀴: FFT 의 위쪽 절반을 버린다 (주기 신호라 이음매가 그대로 맞는다)."""
    spec = np.fft.rfft(x2)[:n // 2 + 1].copy()
    if n % 2 == 0:
        spec[-1] = 0
    return np.fft.irfft(spec, n) * 0.5


def double(x):
    """26 kHz 한 바퀴 -> 52 kHz 한 바퀴 (FFT 에 0 을 채운다). 샘플 사이의 봉우리가 보인다."""
    n = len(x)
    spec = np.zeros(n + 1, dtype=complex)
    spec[:n // 2 + 1] = np.fft.rfft(x)
    return np.fft.irfft(spec, 2 * n) * 2.0


def edge_response(freq, lower, upper):
    """대역의 양 끝 (위상을 건드리지 않는다): lower 의 0.875 배 아래는 0, 거기서 lower 까지 올림 코사인, upper 까지 1,
    upper + 500 Hz 까지 내림 코사인, 그 위는 0."""
    lower_stop, upper_stop = LOWER_STOP * lower, upper + UPPER_ROLL_HZ
    a = np.zeros_like(freq)
    a[(freq >= lower) & (freq <= upper)] = 1.0
    k = (freq > lower_stop) & (freq < lower)
    a[k] = 0.5 - 0.5 * np.cos(np.pi * (freq[k] - lower_stop) / (lower - lower_stop))
    k = (freq > upper) & (freq < upper_stop)
    a[k] = 0.5 + 0.5 * np.cos(np.pi * (freq[k] - upper) / (upper_stop - upper))
    return a


class Shaper:
    """한 바퀴(n 샘플, 26 kHz)의 신호를 대역 필터에 걸고 1/3 옥타브 대역의 RMS 가 목표의 '모양' 을 따르게 다듬는다.
    전체 크기는 건드리지 않는다 (오차의 평균을 뺀다)."""

    def __init__(self, n, bands, target, lower, upper):
        self.n, self.bands = n, bands
        self.freq = np.fft.rfftfreq(n, 1.0 / RATE)
        self.edge = edge_response(self.freq, lower, upper)
        self.target = np.asarray(target, dtype=np.float64)
        self.masks = [(self.freq >= band["lo"]) & (self.freq < band["hi"]) for band in bands]

    def band_rms(self, spec):
        """스펙트럼 -> 설계 대역의 RMS (대역의 본디 끝 [lo, hi) 로 잰다)."""
        power = np.abs(spec) ** 2
        return np.array([np.sqrt(power[mask].sum() * 2.0) / self.n for mask in self.masks])

    def filter(self, x):
        """대역의 양 끝만 건다."""
        return np.fft.irfft(np.fft.rfft(x) * self.edge, self.n)

    def apply(self, x, response):
        return np.fft.irfft(np.fft.rfft(x) * response, self.n)

    def shape(self, x, rounds=SHAPE_ROUNDS):
        """반환 (다듬은 신호, 대역마다 남은 오차 dB, 건 주파수 응답)."""
        spec = np.fft.rfft(x) * self.edge
        gain_db = np.zeros(len(self.bands))
        for _ in range(rounds):
            curve = smooth_curve(self.freq, self.bands, gain_db)
            error = 20 * np.log10(np.maximum(self.band_rms(spec * curve), 1e-12) / self.target)
            error -= error.mean()
            if np.max(np.abs(error)) < SHAPE_DONE_DB:
                break
            gain_db -= error
        return np.fft.irfft(spec * curve, self.n), error, self.edge * curve


def note(rng, seconds, f_start, f_end, vibrato=0.0, vibrato_hz=28.0):
    """새의 음 하나 (26 kHz): f_start 에서 f_end 로 미끄러지는 사인 + 둘째 배음, 가운데가 볼록한 크기, 양 끝 12 ms 는 올림 코사인.
    반환 (신호, 평균 주파수)."""
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    f = f_start + (f_end - f_start) * (t / seconds) ** rng.uniform(0.7, 1.4)
    f = f * (1 + vibrato * np.sin(2 * np.pi * vibrato_hz * t + rng.random() * 2 * np.pi))
    phase = 2 * np.pi * np.cumsum(f) / RATE
    env = np.sin(np.pi * np.arange(n) / n) ** 0.7
    edge = max(8, int(BIRD_EDGE_S * RATE))
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(edge) / edge)
    env[:edge] *= ramp
    env[-edge:] *= ramp[::-1]
    return (np.sin(phase) + BIRD_HARMONIC * np.sin(2 * phase)) * env, float(np.mean(f))


def phrase(rng, kind):
    """새소리 한 마디 (26 kHz). 반환 (신호, 중심 주파수)."""
    if kind == "whistle":           # 내려가는 휘파람 한 번
        return note(rng, rng.uniform(0.22, 0.34), rng.uniform(3300, 3900), rng.uniform(2500, 2900), 0.012)
    if kind == "two":               # 높은 음, 쉬고, 낮은 음
        high, f_high = note(rng, 0.13, 4700, 4500)
        low, f_low = note(rng, 0.18, 3700, 3500)
        return np.concatenate([high, np.zeros(int(0.07 * RATE)), low]), 0.5 * (f_high + f_low)
    if kind == "trill":             # 짧게 올라가는 음을 빠르게 되풀이한다
        count, per_second = int(rng.integers(7, 12)), rng.uniform(17, 23)
        base = rng.uniform(3900, 4500)
        out = np.zeros(int(((count - 1) / per_second + 0.032) * RATE) + 2)
        for k in range(count):
            chirp, _ = note(rng, 0.032, base * 0.92, base * 1.12)
            at = int(k / per_second * RATE)
            out[at:at + len(chirp)] += chirp * (0.6 + 0.4 * np.sin(np.pi * (k + 0.5) / count))      # 마디 가운데가 크다
        return out, float(base)
    if kind == "warble":            # 떨리는 긴 음
        return note(rng, rng.uniform(0.38, 0.5), 3100, 3400, 0.07, rng.uniform(11, 15))
    raise ValueError(kind)


def add_birds(rng, p, shaper, bands, design, brook):
    """새소리를 만든다. 마디마다 (1) 스피커 보정 1/G 의 매끈한 곡선을 건다 (마디의 중심 주파수에서 1): 마이크에서 고르게 들린다.
    (2) 마디가 나는 동안의 RMS 가 그 중심 주파수가 든 대역의 물소리보다 bird_db 크게 맞춘다. (3) 제 시각에 더한다.
    반환 (새소리만의 한 바퀴, 마디 목록, 빠진 마디 수)."""
    n = shaper.n
    seconds = n / RATE
    birds = np.zeros(n)
    notes, dropped = [], 0
    brook_bands = shaper.band_rms(np.fft.rfft(brook))
    if design["speaker_gain"]:
        inverse_db = -20 * np.log10(np.asarray(design["speaker_gain"]))
    else:
        inverse_db = np.zeros(len(bands))
    at = BIRD_FIRST_S
    for kind in BIRD_ORDER:
        sig, centre = phrase(rng, kind)
        start, gap = at, rng.uniform(*BIRD_GAP_S)
        at += gap
        inside = [i for i, band in enumerate(bands) if band["lo"] <= centre < band["hi"]]
        if start + len(sig) / RATE > seconds - BIRD_END_S or not inside \
                or not p["lower"] * 1.1 <= centre <= p["upper"] / 1.1:
            dropped += 1                                    # 한 바퀴에 다 들어가지 않거나 대역 밖이다
            continue
        index = (int(start * RATE) + np.arange(len(sig))) % n
        one = np.zeros(n)
        one[index] = sig
        curve = smooth_curve(shaper.freq, bands, inverse_db)
        curve = curve / np.interp(np.log(centre), np.log([band["centre"] for band in bands]), 10 ** (inverse_db / 20))
        one = shaper.apply(one, curve)
        level = brook_bands[inside[0]] * 10 ** (p["bird_db"] / 20)
        one *= level / np.sqrt(np.mean(one[index] ** 2))
        birds += one
        notes.append(dict(kind=kind, start_s=round(start, 3), seconds=round(len(sig) / RATE, 3), centre_hz=int(round(centre)),
                          level_db=round(float(20 * np.log10(np.sqrt(np.mean(one[index] ** 2)) / brook_bands[inside[0]])), 2)))
    return birds, notes, dropped


def press_peaks(total, birds, shaper, crest):
    """봉우리 누르기 (DAC 속도에서). 가장 큰 2 ms 를 따라가는 이득이다: ±1 ms 의 최댓값이 목표를 넘는 곳만 이득을 내리고,
    그 이득을 ±1 ms 의 최솟값 -> ±1 ms 의 평균으로 매끈하게 한다. 자르지 않는다. 그 뒤 대역 필터와 대역 모양을 다시 맞추고,
    파고율이 목표 아래가 될 때까지 되풀이한다. birds (새소리만의 신호) 에도 같은 이득과 필터를 걸어 같이 돌려준다.
    반환 (신호, 새소리, 한 일을 적은 dict)."""
    half = int(PEAK_WINDOW_S * NATIVE_FS)
    size = 2 * half + 1
    history = []
    total_gain = np.ones(2 * len(total))
    for _ in range(PEAK_ROUNDS + 1):
        fast = double(total)
        rms = fast.std()
        history.append(float(np.max(np.abs(fast)) / rms))
        if history[-1] <= crest or len(history) > PEAK_ROUNDS:
            break
        local = ndimage.maximum_filter1d(np.abs(fast), size, mode="wrap")
        gain = np.minimum(1.0, PEAK_AIM * crest * rms / np.maximum(local, 1e-9))
        gain = ndimage.minimum_filter1d(gain, size, mode="wrap")
        gain = ndimage.uniform_filter1d(gain, size, mode="wrap")
        total_gain *= gain
        total, _, response = shaper.shape(halve(fast * gain, len(total)), SHAPE_ROUNDS_AFTER_PEAK)
        birds = shaper.apply(halve(double(birds) * gain, len(birds)), response)
    did = dict(rounds=len(history) - 1, crest_by_round=[round(c, 3) for c in history],
               window_ms=round(1000 * size / NATIVE_FS, 2), aim=PEAK_AIM,
               gain_below_0_9=round(float(np.mean(total_gain < 0.9)), 4),
               gain_below_0_7=round(float(np.mean(total_gain < 0.7)), 4),
               gain_min=round(float(total_gain.min()), 3),
               note="이득 = 모든 회의 이득을 곱한 것. gain_below_* = 그 이득이 0.9 / 0.7 아래인 시간의 몫")
    return total, birds, did


def synthesize(params=None, stems=False):
    """클립 하나를 만든다. params: default_params() 의 키 가운데 바꿀 것 (None 이면 기본).
    반환 (int16 한 바퀴, 클립을 적은 dict = JSON 의 내용). stems=True 면 dict 의 "_stems" 에 물소리 / 새소리를 따로 담는다
    (저장 샘플과 같은 단위. 파일에는 적지 않는다).
    낮은 층(--fill)이 있으면: 대역 안의 고른 평균 응답으로 한 번 만들고, 만든 클립의 스펙트럼으로 무게를 준 응답
    (json 의 fill.speaker_gain_weighted) 으로 FILL_WEIGHT_ROUNDS 번 다시 만든다. 낮은 층이 없으면 한 번만 만든다 (지금까지와 같다)."""
    p = default_params()
    p.update(params or {})
    p = check_params(p)
    pcm, info = synthesize_once(p, stems)
    for _ in range(FILL_WEIGHT_ROUNDS if p["fill"] else 0):
        fill = info["fill"]
        p = dict(p, fill_gain=dict(zip(fill["centre_hz"], fill["speaker_gain_weighted"])))
        pcm, info = synthesize_once(p, stems)
    if p["fill"]:
        info["synthesis"]["fill_layer"]["weight_rounds"] = FILL_WEIGHT_ROUNDS
    return pcm, info


def synthesize_once(p, stems=False):
    """synthesize() 의 한 번 (p 는 check_params() 를 거친 값)."""
    began = time.time()
    n = int(round(p["seconds"] * RATE))
    seconds = n / RATE
    design, bands = make_design(p)
    shaper = Shaper(n, bands, design["target_dac_rms"], edge_lower(p), p["upper"])
    rng = np.random.default_rng(p["seed"])

    # 시냇물: 방울의 층들 (52 kHz 에서 그려 26 kHz 로) + 출렁이는 잡음 바닥
    layers, counts = [], []
    scale_low = min(1.0, p["lower"] / 800.0)               # 아래쪽 끝을 800 Hz 아래로 내리면 굵은 방울과 바닥도 따라 내려간다
    for i, layer in enumerate(p["layers"]):
        f_lo = layer["f0"][0] * (scale_low if i == 0 else 1.0)
        swells = [p["rate_swell"]] + ([layer["swell"]] if layer.get("swell") else [])
        x2, count = bubble_layer(rng, 2 * n, seconds, layer["rate"], f_lo, layer["f0"][1], swells, p["bubble"],
                                 p["swell_bound"])
        x = halve(x2, n)
        layers.append(x / x.std())
        counts.append(count)
    fill_rng = fill_low = None
    if p.get("fill"):
        # 낮은 층: 따로 뽑는 난수로 낮은 굵은 방울을 한 층 더 그린다 (위쪽 층들의 난수 순서는 그대로다)
        fill_rng = np.random.default_rng([p["seed"], FILL_SEED_SALT])
        fill_low = third_octave(BAND_OF[min(int(name) for name in p["fill"])])[1]      # 맨 아래 채움 대역의 아래 끝
        swells = [p["rate_swell"], list(FILL_LAYER["swell"])]
        x2, count = bubble_layer(fill_rng, 2 * n, seconds, FILL_LAYER["rate"], fill_low, FILL_LAYER["f0_top"], swells,
                                 p["bubble"], p["swell_bound"])
        x = halve(x2, n)
        layers.append(x / x.std())
        counts.append(count)
    bubbles, error_bubbles, _ = shaper.shape(sum(layers))
    spec = np.fft.rfft(rng.standard_normal(n))
    bed = np.zeros(n)
    grid = np.arange(SWELL_POINTS + 1) / SWELL_POINTS
    for k, (lo, hi) in enumerate(BED_BANDS):
        lo = lo * scale_low if k == 0 else lo
        part = np.fft.irfft(np.where((shaper.freq >= lo) & (shaper.freq < hi), spec, 0), n)
        curve = 10 ** (swell_db(rng, seconds, [p["bed_swell"]], p["swell_bound"]) / 20)
        bed += part * np.interp(np.arange(n) / n, grid, np.r_[curve, curve[0]])
    if fill_rng is not None:
        # 낮은 층의 잡음 바닥: 제 잡음, 제 출렁임 (맨 아래 채움 대역의 아래 끝의 0.875 배 ~ FILL_BED_TOP)
        low_spec = np.fft.rfft(fill_rng.standard_normal(n))
        part = np.fft.irfft(np.where((shaper.freq >= LOWER_STOP * fill_low) & (shaper.freq < FILL_BED_TOP), low_spec, 0), n)
        curve = 10 ** (swell_db(fill_rng, seconds, [p["bed_swell"]], p["swell_bound"]) / 20)
        bed += part * np.interp(np.arange(n) / n, grid, np.r_[curve, curve[0]])
    bed, error_bed, _ = shaper.shape(bed)
    brook = np.sqrt(1 - p["bed"]) * bubbles / bubbles.std() + np.sqrt(p["bed"]) * bed / bed.std()
    brook, error_brook, _ = shaper.shape(brook)

    # 새소리 (물소리를 다듬은 뒤에 얹는다), 대역 필터, 봉우리 누르기
    birds, notes, dropped = np.zeros(n), [], 0
    if p["birds"]:
        birds, notes, dropped = add_birds(rng, p, shaper, bands, design, brook)
    bird_power = float(np.sum(birds ** 2) / np.sum(brook ** 2))
    birds = shaper.filter(birds)
    total, birds, pressed = press_peaks(shaper.filter(brook) + birds, birds, shaper, p["crest"])
    if not pressed["rounds"]:                              # 누를 것이 없었다: 새소리가 든 대역의 모양만 다시 맞춘다
        total, _, response = shaper.shape(total, SHAPE_ROUNDS_AFTER_PEAK)
        birds = shaper.apply(birds, response)

    if notes:                                              # 봉우리 누르기 뒤에 새소리가 제 대역의 물소리보다 몇 dB 큰가 (적어 두는 값)
        brook_bands = shaper.band_rms(np.fft.rfft(total - birds))
        for one in notes:
            index = (int(one["start_s"] * RATE) + np.arange(int(one["seconds"] * RATE))) % n
            band = [i for i, band in enumerate(bands) if band["lo"] <= one["centre_hz"] < band["hi"]][0]
            one["final_level_db"] = round(float(20 * np.log10(np.sqrt(np.mean(birds[index] ** 2)) / brook_bands[band])), 2)

    # 저장: 최댓값이 30000 이 되게 하고 정수로. 마지막 대역 필터 뒤에는 이것만 한다
    unit = STORE_PEAK / np.max(np.abs(total))
    pcm = np.round(total * unit).astype("<i2")

    info = describe(pcm, p, design, bands)
    info["birds"] = notes
    info["synthesis"] = dict(
        seed=int(p["seed"]), seconds=seconds, lower_hz=float(p["lower"]), upper_hz=float(p["upper"]), shape=p["shape"],
        bed=float(p["bed"]), crest=float(p["crest"]), birds=bool(p["birds"]), bird_db=float(p["bird_db"]),
        bubble=p["bubble"], layers=[dict(layer, bubbles=count) for layer, count in zip(p["layers"], counts)],
        rate_swell_hz_db=p["rate_swell"], swell_bound=p["swell_bound"],
        bed_bands_hz=[list(band) for band in BED_BANDS], bed_swell_hz_db=p["bed_swell"],
        bubble_rate_hz=NATIVE_FS, swell_points=SWELL_POINTS, shape_rounds=[SHAPE_ROUNDS, SHAPE_ROUNDS_AFTER_PEAK, SHAPE_DONE_DB],
        bird_order=list(BIRD_ORDER), bird_first_s=BIRD_FIRST_S, bird_gap_s=list(BIRD_GAP_S), bird_end_s=BIRD_END_S,
        bird_harmonic_db=-24.0, bird_edge_ms=1000 * BIRD_EDGE_S, birds_dropped=dropped, bird_power_ratio=round(bird_power, 4),
        shape_error_db=dict(bubbles=round(float(np.max(np.abs(error_bubbles))), 3),
                            bed=round(float(np.max(np.abs(error_bed))), 3),
                            brook=round(float(np.max(np.abs(error_brook))), 3)),
        peak_control=pressed, numpy=np.__version__, seconds_taken=round(time.time() - began, 1),
        generator=dict(file=Path(__file__).name, sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if fill_rng is not None:
        info["synthesis"]["fill_layer"] = dict(FILL_LAYER, swell=list(FILL_LAYER["swell"]), f0_low=round(float(fill_low), 2),
                                               bubbles=counts[-1], seed=[int(p["seed"]), FILL_SEED_SALT],
                                               bed_hz=[round(float(LOWER_STOP * fill_low), 2), FILL_BED_TOP])
    info["measured"]["accept"].update(accept_birds(info, p))
    info["measured"]["failed"] = [name for name, ok in info["measured"]["accept"].items() if not ok]
    if stems:
        info["_stems"] = dict(brook=(total - birds) * unit, birds=birds * unit)
    return pcm, info


def check_params(p):
    """옵션의 범위를 본다 (어긋나면 ValueError: 명령줄에서는 종료 코드 2)."""
    p = dict(p)
    p["name"] = str(p["name"])
    if not p["name"] or any(c in p["name"] for c in "/\\:*?\"<>|") or p["name"].startswith("."):
        raise ValueError("--name 은 파일 이름으로 쓸 수 있는 글자만")
    for key in ("seconds", "lower", "upper", "margin_db", "bird_db", "bed", "crest"):
        p[key] = float(p[key])
        if not np.isfinite(p[key]):
            raise ValueError(f"--{key.replace('_', '-')} 는 숫자")
    n = int(round(p["seconds"] * RATE))
    if not SAMPLES_MIN <= n <= SAMPLES_MAX:
        raise ValueError(f"--seconds 는 {SAMPLES_MIN / RATE:.2f}~{SAMPLES_MAX / RATE:.2f} 초 ({SAMPLES_MIN}~{SAMPLES_MAX} 샘플)")
    if not 300 <= p["lower"] < p["upper"] <= 10000:
        raise ValueError("--lower / --upper 는 300 <= lower < upper <= 10000 Hz (위쪽은 보드의 보간 필터가 10 kHz 까지다)")
    if not 3.0 <= p["crest"] <= 3.8:
        raise ValueError("--crest 는 3.0~3.8 (+5 dB 에서 한계 8000 에 닿지 않으려면 4.0 을 넘으면 안 된다)")
    if not 0.0 <= p["bed"] <= 0.9:
        raise ValueError("--bed 는 0~0.9")
    if not -20 <= p["bird_db"] <= 12 or not -12 <= p["margin_db"] <= 30:
        raise ValueError("--bird-db 는 -20~12, --margin-db 는 -12~30")
    if p["shape"] not in ("b", "flat"):
        raise ValueError("--shape 는 b 또는 flat")
    if p["mic"] not in B_RMS:
        raise ValueError("--mic 는 J1 ~ J4")
    p["seed"] = int(p["seed"])
    if p["seed"] < 0:
        raise ValueError("--seed 는 0 이상의 정수")
    fill = dict(p.get("fill") or {})
    if fill:
        try:
            fill = {int(name): float(value) for name, value in fill.items()}
        except (TypeError, ValueError):
            raise ValueError("--fill 은 '대역:J2 의 RMS' 를 쉼표로 잇는다 (예: 400:19,500:25,630:32)")
        if not all(np.isfinite(v) and 0 < v <= 200 for v in fill.values()):
            raise ValueError("--fill 의 목표는 0 보다 크고 200 이하 (J2 의 ADC 값 RMS)")
        if p["shape"] != "b" or p["mic"] != "J2":
            raise ValueError("--fill 은 --shape b, --mic J2 에서만 쓴다 (낮은 대역의 스피커 응답이 J2 의 것만 있다)")
        check_fill_bands(fill, p["lower"])
        p["fill_at_db"] = float(p.get("fill_at_db", FILL_AT_DB))
        if not -18 <= p["fill_at_db"] <= 12:
            raise ValueError("--fill-at-db 는 -18~12")
        if p.get("fill_power_max") is not None:
            p["fill_power_max"] = float(p["fill_power_max"])
            if not FILL_POWER_MAX < p["fill_power_max"] <= FILL_POWER_HARD_MAX:
                raise ValueError(f"--fill-power-max 는 {FILL_POWER_MAX:g} 보다 크고 {FILL_POWER_HARD_MAX:g} 이하 (주지 않으면 {FILL_POWER_MAX:g})")
    elif p.get("fill_power_max") is not None:
        raise ValueError("--fill-power-max 는 --fill 과 같이 쓴다")
    p["fill"] = fill
    return p


# ---------------------------------------------------------------------------------------------------------
# 만든 클립을 재고 적는다 (JSON 의 숫자는 모두 저장된 int16 클립을 보드의 산술로 돌려서 얻는다)

def band_levels(x, bands, window, hop):
    """대역마다 짧은 창(Hann, hop 씩 옮긴다. 한 바퀴를 돌아 이어진다)의 RMS: (창 수, 대역 수)."""
    ext = np.concatenate([x, x[:window]])
    starts = np.arange(0, len(x), hop)
    f = np.fft.rfftfreq(window, 1.0 / RATE)
    masks = [(f >= band["lo"]) & (f < band["hi"]) for band in bands]
    out = np.empty((len(starts), len(bands)))
    for at in range(0, len(starts), 512):                  # 창을 512개씩 묶어 FFT 한다 (메모리를 아낀다)
        frames = ext[starts[at:at + 512, None] + np.arange(window)[None, :]] * np.hanning(window)
        power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        out[at:at + 512] = np.sqrt(np.stack([power[:, mask].sum(axis=1) for mask in masks], axis=1))
    return out


def steady_levels(x, bands):
    """대역마다 157 ms 창(4096 샘플, 2048 씩 옮긴다)의 RMS."""
    return band_levels(x, bands, SEAM_WINDOW, SEAM_WINDOW // 2)


def texture(x, bands):
    """물소리의 짜임을 숫자로 (합격 기준이 아니라 적어 두는 값이다). 대역마다 20 ms 레벨의 움직임을 본다:
    - 2~8 Hz 와 8~20 Hz 의 변조 깊이 (레벨의 출렁임 / 평균, %). 같은 스펙트럼의 잡음 (위상만 흩뜨린 것) 의 값과 나란히 적는다:
      물소리는 방울이 무리 지어 오므로 잡음보다 크다. 비슷하면 '걸러 낸 잡음' 처럼 들린다.
    - 가장 큰 20 ms 가 99.9 백분위보다 몇 dB 큰가: 방울 하나가 혼자 튀면 한 바퀴마다 되풀이되는 '똑' 소리로 들린다."""
    def depth(levels):
        spec = np.abs(np.fft.rfft(levels - levels.mean(axis=0), axis=0)) ** 2 * 2 / len(levels) ** 2
        f = np.fft.rfftfreq(len(levels), TEXTURE_HOP / RATE)
        return [[round(float(v), 1) for v in 100 * np.sqrt(spec[(f >= lo) & (f < hi)].sum(axis=0)) / levels.mean(axis=0)]
                for lo, hi in TEXTURE_MOD_HZ]

    levels = band_levels(x, bands, TEXTURE_WINDOW, TEXTURE_HOP)
    spec = np.fft.rfft(x)
    noise = np.fft.irfft(np.abs(spec) * np.exp(2j * np.pi * np.random.default_rng(1).random(len(spec))), len(x))
    loudest = 20 * np.log10(levels.max(axis=0) / np.percentile(levels, 99.9, axis=0))
    return dict(window_ms=round(1000 * TEXTURE_WINDOW / RATE, 1), modulation_hz=[list(band) for band in TEXTURE_MOD_HZ],
                modulation_percent=depth(levels),
                noise_modulation_percent=depth(band_levels(noise, bands, TEXTURE_WINDOW, TEXTURE_HOP)),
                loudest_db=[round(float(v), 2) for v in loudest],
                loudest_s=[round(float(v), 2) for v in levels.argmax(axis=0) * TEXTURE_HOP / RATE])


def seam_check(x, lower, upper):
    """이음매: 클립을 두 번 이어 붙이고 이음매에 놓은 4096 샘플 Hann 창에서 '막은 대역(아래)의 힘 / 통과 대역의 힘' 을 잰다.
    다른 32곳의 창과 견준다 (이음매가 튀면 막은 대역에 힘이 생긴다). 그리고 끝 샘플과 첫 샘플의 차이를 이웃 샘플의 차이들과 견준다."""
    n = len(x)
    twice = np.concatenate([x, x])
    f = np.fft.rfftfreq(SEAM_WINDOW, 1.0 / RATE)
    low, inside = f < LOWER_STOP * lower, (f >= lower) & (f <= upper)
    window = np.hanning(SEAM_WINDOW)

    def ratio(centre):
        power = np.abs(np.fft.rfft(twice[centre - SEAM_WINDOW // 2:centre + SEAM_WINDOW // 2] * window)) ** 2
        return float(10 * np.log10(max(power[low].sum(), 1e-30) / power[inside].sum()))

    others = [ratio(n // 2 + int((k + 0.5) * n / SEAM_OTHERS)) for k in range(SEAM_OTHERS)]
    steps = np.abs(np.diff(x))
    return dict(splatter_db=round(ratio(n), 2), elsewhere_max_db=round(max(others), 2),
                elsewhere_median_db=round(float(np.median(others)), 2),
                step=float(abs(x[0] - x[-1])), step_p999=float(np.percentile(steps, 99.9)))


def describe(pcm, p, design, bands):
    """저장된 클립 -> JSON 의 내용 (파일에 딸린 값, 보드 모델로 잰 값, 설계표의 예측, 합격 여부)."""
    design = dict(design)
    lower, upper = float(p["lower"]), float(p["upper"])
    lower_stop, upper_stop = LOWER_STOP * edge_lower(p), upper + UPPER_ROLL_HZ     # 낮은 층이 있으면 그 아래 끝에서 0
    n = len(pcm)
    raw = np.asarray(pcm, dtype="<i2").tobytes()
    rms, peak = stored_rms(pcm), int(np.max(np.abs(np.asarray(pcm, dtype=np.int64))))
    dac = dac_model(pcm, 0.0, 2 * n).astype(np.float64)
    dac_rms, dac_peak = float(np.sqrt(np.mean(dac ** 2))), float(np.max(np.abs(dac)))
    freq, power = period_power(dac, NATIVE_FS)
    low = stop_db(freq, power, (lower, upper), (20.0, lower_stop), 50.0)
    high = stop_db(freq, power, (lower, upper), (upper_stop + 500.0, 26041.0), 500.0)
    reached = np.array([np.sqrt(band_power(freq, power, band["lo"], band["hi"])) for band in bands])
    target = np.asarray(design["target_dac_rms"])
    required = np.asarray(design["required"], dtype=bool)
    short = 20 * np.log10(target / reached)                 # 대역마다: 목표에 닿으려면 0 dB 에서 몇 dB 더 필요한가
    shape_error = -(short - short.mean())
    margins = np.asarray(design["margins_db"])
    design["dac_band_rms_at_0db"] = [round(float(v), 2) for v in reached]
    design_db = None
    if design["shape"] == "b":
        design_db = float(np.max(short[required]))
        predicted = margins + design_db - short
        design["predicted_margin_db"] = [round(float(v), 2) for v in predicted]
        design["predicted_margin_db_at_5db"] = [round(float(v + PLAY_DB - design_db), 2) for v in predicted]
    else:
        design["predicted_margin_db"] = design["predicted_margin_db_at_5db"] = None

    # 한계: 한계를 걸지 않은 모델이 8000 을 넘지 않는 가장 높은 레벨 (0.1 dB 단위로 내림)
    max_db = np.floor(20 * np.log10(LIMIT / dac_peak) * 10 + 1e-9) / 10
    if np.max(np.abs(dac_model(pcm, max_db, 2 * n, clamp=False))) > LIMIT:
        max_db = round(max_db - 0.1, 1)                     # 정수 반올림이 끝자리에서 한계를 넘긴 드문 경우
    max_db = round(float(max_db), 1)
    over = int(np.max(np.abs(dac_model(pcm, max_db + 0.5, 2 * n, clamp=False))))
    played = dac_model(pcm, PLAY_DB, 2 * n)
    played_peak = int(np.max(np.abs(played)))

    levels = steady_levels(np.asarray(pcm, dtype=np.float64), bands)
    steady = 20 * np.log10(np.percentile(levels, 10, axis=0) / np.sqrt(np.mean(levels ** 2, axis=0)))
    seam = seam_check(np.asarray(pcm, dtype=np.float64), edge_lower(p), upper)

    crest = dac_peak / dac_rms
    accept = {
        "Q1 아래쪽 막은 대역 <= -50 dB": low <= LOW_STOP_DB,
        "Q2 위쪽 막은 대역 <= -40 dB": high <= HIGH_STOP_DB,
        "Q3 0 dB 의 DAC RMS = 1000 ± 1 %": abs(dac_rms / BASE_RMS - 1) <= RMS_TOLERANCE,
        "Q4 파고율 <= --crest + 0.2, +5 dB 에서 한계에 닿지 않는다": (
            crest <= float(p["crest"]) + CREST_SLACK and played_peak < LIMIT and max_db >= PLAY_DB
            and played_peak <= (float(p["crest"]) + CREST_SLACK) * BASE_RMS * 10 ** (PLAY_DB / 20) * (1 + RMS_TOLERANCE)),
        "Q5 max_db_no_limit 에서는 한계 아래, +0.5 dB 에서는 넘는다": over > LIMIT,
        "Q6 대역 모양 ± 0.3 dB": bool(np.max(np.abs(shape_error)) <= SHAPE_ERROR_DB),
        "Q8 대역마다 157 ms 레벨의 10 백분위 >= -4 dB": bool(np.min(steady[required]) >= STEADY_P10_DB),
        "Q9 이음매": (seam["splatter_db"] <= seam["elsewhere_max_db"] + SEAM_SLACK_DB and seam["step"] <= seam["step_p999"]),
    }
    info = dict(
        schema=SCHEMA, name=p["name"], native_fs=NATIVE_FS, divisor=DIVISOR, rate_hz=RATE, samples=n, seconds=n / RATE,
        crc32="%08x" % (zlib.crc32(raw) & 0xFFFFFFFF), sha256=hashlib.sha256(raw).hexdigest(), rms=rms, peak=peak,
        dac_rms_at_0db=round(dac_rms, 3), dac_peak_at_0db=dac_peak, crest=round(crest, 4),
        crest_db=round(float(20 * np.log10(crest)), 2), dac_peak_at_5db=round(dac_peak * 10 ** (PLAY_DB / 20), 1),
        max_db_no_limit=max_db, band_hz=[lower, upper], stop_hz=[lower_stop, upper_stop],
        mask_hp_hz=float(min(3000.0, max(300.0, lower))))
    if design_db is not None:
        info["design_db"] = round(design_db, 3)
    info["design"] = design
    info["measured"] = dict(
        low_stop_db=round(low, 2), high_stop_db=round(high, 2), shape_error_db=[round(float(v), 3) for v in shape_error],
        steady_p10_db=[round(float(v), 2) for v in steady], seam=seam, dac_peak_model_at_5db=played_peak,
        dac_peak_model_over_limit=over, texture=texture(np.asarray(pcm, dtype=np.float64), bands),
        accept={name: bool(ok) for name, ok in accept.items()}, failed=[])
    if design.get("fill"):
        info["fill"] = fill_summary(design, info, dac_rms, freq, power, lower_stop, pcm)
        info["measured"]["accept"].update(info["fill"].pop("_accept"))
    info["measured"]["failed"] = [name for name, ok in info["measured"]["accept"].items() if not ok]
    return info


def fill_summary(design, info, dac_rms, freq, power, lower_stop, pcm):
    """낮은 층을 적는 dict (JSON 의 "fill"): 같은 레벨, 그 레벨에서 대역마다 J2 의 예측, 기준 클립과의 차이, 합격 기준 ("_accept")."""
    fill = design["fill"]
    flags = np.asarray(design["fill_band"], dtype=bool)
    centre = list(design["centre_hz"])
    dac0 = np.asarray(design["dac_band_rms_at_0db"], dtype=np.float64)
    gain = np.asarray(design["speaker_gain"], dtype=np.float64)
    at_db, ref = fill["at_db"], fill.get("ref")
    compared, skipped, diff = [], [], []
    if ref:
        # 같은 레벨: 여유 / B / 스피커 값이 기준 클립과 같은 위쪽 대역에서, 기준 클립을 at_db 로 낼 때와 J2 가 평균으로 같아지는 레벨
        for i, name in enumerate(centre):
            if flags[i] or not design["required"][i]:
                continue
            if name not in ref["centre_hz"]:
                skipped.append(dict(hz=name, why="기준 클립에 없는 대역"))
                continue
            k = ref["centre_hz"].index(name)
            same = (abs(ref["margins_db"][k] - design["margins_db"][i]) < 1e-9
                    and abs(ref["b_rms"][k] / design["b_rms"][i] - 1) < 1e-9
                    and abs(ref["speaker_gain"][k] / gain[i] - 1) < 1e-9)
            if not same:
                skipped.append(dict(hz=name, why=f"여유 {ref['margins_db'][k]:g} -> {design['margins_db'][i]:g} dB"
                                    if abs(ref["margins_db"][k] - design["margins_db"][i]) >= 1e-9 else "B 또는 스피커 값이 다르다"))
                continue
            compared.append(i)
            diff.append(20 * np.log10(ref["dac_band_rms_at_0db"][k] / dac0[i]))
        if not compared:
            raise ValueError(f"기준 클립 {ref['name']} 과 견줄 수 있는 대역이 없습니다 (여유 / B / 스피커 값이 같은 대역)")
        play_db = at_db + float(np.mean(diff))
        rule = f"위쪽 대역 {len(compared)}개의 J2 예측이 {ref['name']} 을 {at_db:+g} dB 로 낼 때와 평균으로 같은 레벨"
    else:
        play_db = at_db + float(info["design_db"])
        rule = f"위쪽 대역이 B + 여유 + {at_db:g} dB 에 닿는 레벨 (design_db 기준)"
    # 낮은 층의 대역: 이 클립의 DAC 힘으로 무게를 준 스피커 응답 (J2 는 g_error, J4 는 g_ref). 위쪽 대역은 설계표의 값 (EQ)
    curve = fill_speaker_curve(fill.get("speaker_file"))
    fill_edges = [third_octave(BAND_OF[name])[1:] for name in fill["centre_hz"]]
    weighted = np.array([weighted_gain(freq, power, curve["freq"], curve["g_error"], lo, hi) for lo, hi in fill_edges])
    gain = gain.copy()
    gain[flags] = weighted
    j2 = dac0 * gain * 10 ** (play_db / 20)                  # 같은 레벨에서 대역마다 J2 의 예측 (ADC 값 RMS)
    j4 = fill_j4(curve, freq, power, fill_edges, dac0[flags], play_db)
    target = np.asarray(fill["target_j2"], dtype=np.float64)
    fill_j2 = j2[flags]
    fill_error = 20 * np.log10(fill_j2 / target)
    fill_power = float(np.sum(dac0[flags] ** 2) / dac_rms ** 2)
    low_lo = third_octave(BAND_OF[min(fill["centre_hz"])])[1]
    vs_ref = [round(float(20 * np.log10(ref["dac_band_rms_at_0db"][ref["centre_hz"].index(centre[i])] / dac0[i]) + at_db - play_db), 3)
              for i in compared] if ref else []
    max_db = info["max_db_no_limit"]
    peak_at_play = int(np.max(np.abs(dac_model(pcm, play_db, 2 * len(pcm), clamp=False))))
    power_max = fill.get("power_max")                       # --fill-power-max 를 준 클립만 있다
    cap = FILL_POWER_MAX if power_max is None else float(power_max)
    accept = {
        f"Q11 낮은 층: 같은 레벨에서 J2 의 예측이 목표 ± {FILL_TOLERANCE_DB:g} dB": bool(np.max(np.abs(fill_error)) <= FILL_TOLERANCE_DB),
        (f"Q12 낮은 층: 힘이 클립의 {100 * FILL_POWER_MAX:g} % 이하 (조용한 층)" if power_max is None else
         f"Q12 낮은 층: 힘이 클립의 {100 * cap:g} % 이하 (--fill-power-max)"): fill_power <= cap,
        "Q13 낮은 층: 같은 레벨에서 한계에 닿지 않는다": bool(max_db >= play_db and peak_at_play < LIMIT),
    }
    if ref:
        accept[f"Q14 낮은 층: 위쪽 대역이 기준 클립과 ± {REF_TOLERANCE_DB:g} dB"] = bool(max(abs(v) for v in vs_ref) <= REF_TOLERANCE_DB)
    summary = dict(
        centre_hz=list(fill["centre_hz"]), band_hz=[round(float(low_lo), 2), float(info["band_hz"][0])],
        stop_hz=round(float(lower_stop), 2), below_cutoff=bool(lower_stop < CANCEL_CUTOFF_HZ), cancel_cutoff_hz=CANCEL_CUTOFF_HZ,
        target_j2=[float(v) for v in target], at_db=float(at_db), speaker_gain=list(fill["speaker_gain"]),
        speaker_gain_uniform=list(fill.get("speaker_gain_uniform") or []),
        speaker_gain_weighted=[round(float(v), 6) for v in weighted], speaker_file=curve["file"], speaker_sha256=curve["sha256"],
        speaker_source=fill["speaker_source"], ref=None if not ref else dict(name=ref["name"], crc32=ref["crc32"], at_db=float(at_db)),
        play_db_equivalent=round(play_db, 2), play_db_rule=rule,
        predicted_j2_at_equivalent=[round(float(v), 2) for v in j2],
        fill_dac_rms_at_0db=[round(float(v), 2) for v in dac0[flags]], fill_error_db=[round(float(v), 2) for v in fill_error],
        power_fraction=round(fill_power, 4), dac_peak_model_at_equivalent=peak_at_play,
        upper_vs_ref_db=[dict(hz=centre[i], db=v) for i, v in zip(compared, vs_ref)], upper_skipped=skipped, j4=j4,
        note="낮은 층: 상쇄 대역(700 Hz 아래) 안에 상쇄가 남긴 만큼만 내는 조용한 물소리. predicted_j2_at_equivalent 는 "
             "design.centre_hz 의 순서, play_db_equivalent 에서의 J2 대역 RMS 예측 (ADC 값). 낮은 층의 대역은 이 클립의 DAC 힘으로 "
             "무게를 준 응답 (speaker_gain_weighted) 으로, 위쪽 대역은 설계표의 응답으로 셈한다",
        _accept=accept)
    if power_max is not None:                               # --fill-power-max 를 준 클립만 (nature_clip.load_clip 이 이 값까지 받는다)
        summary["power_max"] = cap
    return summary


def fill_j4(curve, freq, power, edges, dac0, play_db):
    """낮은 층이 J4 (추적 마이크) 에 얼마나 들어가는가의 어림 (g_ref 로. 합격 기준이 아니다): 대역마다 같은 레벨에서의 J4 대역 RMS,
    그 합, 그리고 FILL_J4_SOUND 의 J4 (FILL_J4_BAND) 에 견준 dB. 측정이 없으면 None 인 칸이 있다."""
    out = dict(band_hz=list(FILL_J4_BAND), warn_db=FILL_J4_WARN_DB, predicted_j4_at_equivalent=None, fill_j4_total=None,
               sound_j4=None, sound_file=None, vs_sound_db=None,
               note="같은 레벨에서 낮은 층의 J4 대역 RMS 어림 (DAC 힘으로 무게를 준 |g_ref|) 과 소리의 J4 (평균 파형, b_start~b_end, "
                    "FILL_J4_BAND). 소리 전체의 평균에 견준 값이라 소리가 작은 구간에서는 차이가 더 좁다. 합격 기준이 아니다")
    if curve.get("g_ref") is None:
        return out
    j4 = np.array([weighted_gain(freq, power, curve["freq"], curve["g_ref"], lo, hi) for lo, hi in edges]) * dac0 * 10 ** (play_db / 20)
    total = float(np.sqrt(np.sum(j4 ** 2)))
    out.update(predicted_j4_at_equivalent=[round(float(v), 2) for v in j4], fill_j4_total=round(total, 2))
    try:
        with np.load(FILL_J4_SOUND, allow_pickle=False) as data:
            seg = np.asarray(data["template"][3, int(data["b_start"]):int(data["b_end"])], dtype=np.float64)
    except (OSError, KeyError, ValueError, IndexError):
        return out
    f, pw = period_power(seg, NATIVE_FS / 4)                 # 평균 파형은 13020.75 Hz
    sound = float(np.sqrt(band_power(f, pw, *FILL_J4_BAND)))
    if sound > 0:
        out.update(sound_j4=round(sound, 2), sound_file=FILL_J4_SOUND.name, vs_sound_db=round(float(20 * np.log10(total / sound)), 2))
    return out


def accept_birds(info, p):
    """새소리의 합격 기준 (물소리가 먼저다): 힘이 물소리의 10 % 이하, 마디 사이 1.2초 이상, 마디의 레벨이 bird_db ± 1 dB."""
    notes = info["birds"]
    starts = [note["start_s"] for note in notes]
    ok = info["synthesis"]["bird_power_ratio"] <= BIRD_POWER_MAX
    ok = ok and all(b - a >= BIRD_GAP_MIN_S for a, b in zip(starts, starts[1:]))
    ok = ok and all(abs(note["level_db"] - p["bird_db"]) <= BIRD_LEVEL_DB for note in notes)
    return {"Q10 새소리는 장식 (힘 <= 10 %, 간격 >= 1.2초, 레벨 ± 1 dB)": bool(ok)}


def room_curve(freq, design):
    """미리듣기에 거는 스피커 응답 (마이크 자리에서 들릴 소리의 어림): 대역마다의 값을 로그 주파수에서 이은 곡선."""
    if design.get("speaker_gain"):
        centres, gain = design["centre_hz"], design["speaker_gain"]
    else:
        centres, gain = TABLE_CENTRES, SPEAKER_GAIN[design["mic"] if design.get("mic") in SPEAKER_GAIN else "J2"]
    logc = np.log([third_octave(BAND_OF[c])[0] for c in centres])
    return 10 ** (np.interp(np.log(np.maximum(freq, 1.0)), logc, 20 * np.log10(gain)) / 20)


def preview(one, seconds):
    """한 바퀴(어느 속도든) -> 48 kHz, 한 바퀴 + 앞부분 4초, 양 끝 30 ms 올림 코사인, 최댓값 23000 의 int16."""
    wav = signal.resample(np.asarray(one, dtype=np.float64), int(round(seconds * PREVIEW_FS)))
    wav = np.concatenate([wav, wav[:int(round(min(PREVIEW_TAIL_S, seconds) * PREVIEW_FS))]])
    fade = int(0.03 * PREVIEW_FS)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    wav[:fade] *= ramp
    wav[-fade:] *= ramp[::-1]
    return np.round(wav / np.max(np.abs(wav)) * PREVIEW_PEAK).astype(np.int16)


def write_clip(folder, pcm, info):
    """클립(.pcm), 설명(.json), 미리듣기 두 개를 folder 에 쓴다. 반환: 쓴 파일들 (dict)."""
    import soundfile as sf
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name, n, seconds = info["name"], info["samples"], info["seconds"]
    paths = dict(pcm=folder / f"{name}.pcm", json=folder / f"{name}.json",
                 as_played=folder / f"{name}_preview.wav", room=folder / f"{name}_preview_room.wav")
    pcm = np.asarray(pcm, dtype="<i2")
    paths["pcm"].write_bytes(pcm.tobytes())
    sf.write(str(paths["as_played"]), preview(dac_model(pcm, 0.0, 2 * n), seconds), PREVIEW_FS, subtype="PCM_16")
    spec = np.fft.rfft(pcm.astype(np.float64))
    room = np.fft.irfft(spec * room_curve(np.fft.rfftfreq(n, 1.0 / RATE), info["design"]), n)
    sf.write(str(paths["room"]), preview(room, seconds), PREVIEW_FS, subtype="PCM_16")
    out = {key: value for key, value in info.items() if not key.startswith("_")}
    out["preview"] = dict(as_played=paths["as_played"].name, room=paths["room"].name, seam_s=round(seconds, 3),
                          rate_hz=PREVIEW_FS)
    out["made"] = time.strftime("%Y-%m-%d %H:%M:%S")
    paths["json"].write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return paths


def check_clip(json_path):
    """있는 클립을 다시 읽어 확인한다 (합성하지 않는다): 파일이 JSON 과 맞는지, 보드 모델로 다시 잰 값이 합격 기준에 드는지.
    반환 dict: ok, failed (어긋난 것의 목록), info (다시 잰 값. describe() 의 반환), stored (파일의 JSON)."""
    json_path = Path(json_path)
    failed = []
    try:
        stored = json.loads(json_path.read_text(encoding="utf-8"))
        if stored.get("schema") != SCHEMA:
            raise ValueError(f"schema 가 {SCHEMA} 가 아닙니다")
        raw = json_path.with_suffix(".pcm").read_bytes()
        samples = int(stored["samples"])
        lower, upper = (float(v) for v in stored["band_hz"])
        design = dict(stored["design"])
        bands = bands_of(design, lower, upper)
        p = dict(name=stored["name"], lower=lower, upper=upper, crest=float(stored["synthesis"]["crest"]),
                 bird_db=float(stored["synthesis"]["bird_db"]))
        if design.get("fill"):                             # 낮은 층: 대역 필터의 아래 끝이 그 층의 것이다
            p["fill"] = dict(zip(design["fill"]["centre_hz"], design["fill"]["target_j2"]))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return dict(ok=False, failed=[f"파일을 읽지 못했습니다: {exc}"], info=None, stored=None)
    if stored.get("native_fs") != NATIVE_FS or stored.get("divisor") != DIVISOR:
        failed.append("native_fs / divisor 가 52083 / 2 가 아니다")
    if not SAMPLES_MIN <= samples <= SAMPLES_MAX or len(raw) != 2 * samples:
        failed.append(f".pcm 의 크기가 맞지 않는다 ({len(raw)} 바이트, JSON 은 {samples} 샘플)")
        return dict(ok=False, failed=failed, info=None, stored=stored)
    if "%08x" % (zlib.crc32(raw) & 0xFFFFFFFF) != stored.get("crc32"):
        failed.append("crc32 가 .pcm 과 다르다")
    if hashlib.sha256(raw).hexdigest() != stored.get("sha256"):
        failed.append("sha256 이 .pcm 과 다르다")
    pcm = np.frombuffer(raw, dtype="<i2")
    try:
        info = describe(pcm, p, design, bands)
    except ValueError as exc:                              # 낮은 층: 스피커 경로 파일이 없거나 읽지 못했다
        return dict(ok=False, failed=failed + [f"다시 재지 못했습니다: {exc}"], info=None, stored=stored)
    info["birds"], info["synthesis"] = stored.get("birds", []), stored["synthesis"]
    info["measured"]["accept"].update(accept_birds(info, p))
    failed += [name for name, ok in info["measured"]["accept"].items() if not ok]
    for key, tolerance in (("rms", 0.1), ("peak", 0), ("dac_peak_at_0db", 0), ("dac_rms_at_0db", 0.01), ("design_db", 0.01),
                           ("max_db_no_limit", 0), ("mask_hp_hz", 0), ("seconds", 1e-9)):
        if (key in info) != (key in stored) or (key in info and abs(float(info[key]) - float(stored[key])) > tolerance):
            failed.append(f"JSON 의 {key} 가 다시 잰 값과 다르다 ({stored.get(key)} / {info.get(key)})")
    if ("fill" in info) != ("fill" in stored):
        failed.append("JSON 의 fill 이 다시 잰 값과 맞지 않는다 (한쪽에만 있다)")
    elif "fill" in info:
        failed += fill_differences(info["fill"], stored["fill"], design["fill"])
    info["measured"]["failed"] = failed
    return dict(ok=not failed, failed=failed, info=info, stored=stored)


FILL_CHECK = (("play_db_equivalent", 0.01, False), ("power_fraction", 0.001, False), ("dac_peak_model_at_equivalent", 0, False),
              ("fill_dac_rms_at_0db", 0.05, False), ("fill_error_db", 0.02, False), ("predicted_j2_at_equivalent", 0.005, True),
              ("speaker_gain_weighted", 1e-4, True), ("stop_hz", 0.01, False))     # (키, 허용오차, 상대 오차인가)


def fill_differences(now, stored, design_fill):
    """--check: json 의 fill 의 숫자들을 다시 잰 값과 견준다. 반환: 어긋난 것의 글 목록."""
    failed = []
    if design_fill.get("speaker_sha256") and design_fill["speaker_sha256"] != now.get("speaker_sha256"):
        failed.append(f"스피커 경로 파일 {now.get('speaker_file')} 이 클립을 만들 때와 다르다 (낮은 대역의 예측을 다시 셈해야 한다)")
    if now.get("power_max") != stored.get("power_max"):     # --fill-power-max 로 만든 클립만 이 키가 있다
        failed.append(f"JSON 의 fill.power_max 가 설계표와 다르다 ({stored.get('power_max')} / {now.get('power_max')})")
    for key, tolerance, relative in FILL_CHECK:
        if key not in stored:
            if key == "speaker_gain_weighted":              # 2026-11-26 16:05 의 첫 클립에는 없다: 견주지 않는다
                continue
            failed.append(f"JSON 의 fill.{key} 가 없다")
            continue
        a, b = np.atleast_1d(np.asarray(now[key], dtype=np.float64)), np.atleast_1d(np.asarray(stored[key], dtype=np.float64))
        bad = a.shape != b.shape or (np.any(np.abs(a - b) > tolerance * (np.abs(b) if relative else 1.0) + 1e-12))
        if bad:
            failed.append(f"JSON 의 fill.{key} 가 다시 잰 값과 다르다 ({stored[key]} / {now[key]})")
    return failed


def report_lines(info):
    """화면에 찍을 줄들: 대역 표, 모양, 재생 레벨, 막은 대역, 잰 값."""
    design, measured = info["design"], info["measured"]
    lo, hi = info["band_hz"]
    shaped = design["shape"] == "b"
    birds = info.get("birds") or []
    lines = [f"자연음 클립 {info['name']}: 시냇물" + (f" + 새소리 {len(birds)}마디" if birds else "")
             + f" · {lo:g}~{hi:g} Hz · {info['seconds']:.3f}초 ({info['samples']} 샘플, {RATE:g} Hz)"]
    if shaped:
        design_db = info["design_db"]
        lines.append(f"  설계표: {design['mic']} 에서 B + {design['margin_db']:g} dB · {design['eq_source']}")
        lines.append(f"  {'대역':>5}  {'B':>6}  {'스피커':>6}  {'목표 DAC':>8}  {'낸 DAC':>7}  {'모양 오차':>7}  "
                     f"{'여유(' + format(design_db, '+.2f') + ')':>10}  {'여유(+5 dB)':>10}")
        for i, name in enumerate(design["centre_hz"]):
            if design.get("fill_band") and design["fill_band"][i]:
                continue                                   # 낮은 층의 대역은 아래에 따로 적는다
            target = design["target_dac_rms"][i]
            mark = "" if design["required"][i] else "  (8 kHz 위: 여유를 따지지 않는다)"
            lines.append(f"  {name:>6}  {design['b_rms'][i]:>6.2f}  {design['speaker_gain'][i]:>8.4f}  {target:>9.0f}  "
                         f"{design['dac_band_rms_at_0db'][i]:>8.1f}  {measured['shape_error_db'][i]:>+9.2f}  "
                         f"{design['predicted_margin_db'][i]:>+11.2f}  {design['predicted_margin_db_at_5db'][i]:>+11.2f}{mark}")
        lines.append("    (목표 DAC = B + 여유를 마이크에서 내는 데 드는 DAC RMS. 낸 DAC = 0 dB 로 틀 때 이 클립의 대역 RMS)")
        lines.append(f"  모양: design_db {design_db:+.2f} dB (설계표로 모든 대역이 B + 여유에 닿는 레벨. 모양을 적는 값이고 재생 레벨이 아니다)"
                     f" · 파고율 {info['crest']:.2f} · 한계에 닿지 않는 최대 {info['max_db_no_limit']:+.1f} dB")
        need = [m for m, required in zip(design["predicted_margin_db_at_5db"], design["required"]) if required]
        lines.append(f"  +5 dB: DAC RMS {BASE_RMS * 10 ** (PLAY_DB / 20):.0f}, 봉우리 {info['dac_peak_at_5db']:.0f} / {LIMIT}, "
                     f"대역마다 B 보다 {min(need):+.1f} ~ {max(need):+.1f} dB (설계표 기준)")
        if info.get("fill"):
            lines.extend(fill_lines(info))
    else:
        lines.append(f"  {'대역':>5}  {'낸 DAC':>7}  {'모양 오차':>7}   (--shape flat: 대역마다 같은 DAC 힘)")
        for i, name in enumerate(design["centre_hz"]):
            lines.append(f"  {name:>6}  {design['dac_band_rms_at_0db'][i]:>8.1f}  {measured['shape_error_db'][i]:>+9.2f}")
        lines.append(f"  모양: 파고율 {info['crest']:.2f} · 한계에 닿지 않는 최대 {info['max_db_no_limit']:+.1f} dB")
        lines.append(f"  +5 dB: DAC RMS {BASE_RMS * 10 ** (PLAY_DB / 20):.0f}, 봉우리 {info['dac_peak_at_5db']:.0f} / {LIMIT}")
    stop_lo, stop_hi = info["stop_hz"]
    lines.append(f"  막은 대역 (DAC 에서, 통과 대역의 평균 밀도 대비): {stop_lo:g} Hz 아래 {measured['low_stop_db']:.1f} dB · "
                 f"{stop_hi + 500:g} Hz 위 {measured['high_stop_db']:.1f} dB")
    required = [v for v, need in zip(measured["steady_p10_db"], design["required"]) if need]
    seam = measured["seam"]
    lines.append(f"  고르기: 157 ms 레벨의 10 백분위가 대역 평균보다 {min(required):+.1f} dB (가장 출렁이는 대역) · "
                 f"이음매: 막은 대역의 힘 {seam['splatter_db']:.1f} dB (다른 곳 최대 {seam['elsewhere_max_db']:.1f} dB), "
                 f"끝-처음 차이 {seam['step']:.0f} (이웃 샘플 차이의 99.9 % 는 {seam['step_p999']:.0f})")
    feel = measured["texture"]
    ratios = [[clip / max(noise, 0.1) for clip, noise in zip(*pair)]
              for pair in zip(feel["modulation_percent"], feel["noise_modulation_percent"])]
    worst = int(np.argmax(feel["loudest_db"]))
    lines.append(f"  짜임: 대역 레벨의 출렁임이 같은 스펙트럼의 잡음의 {min(ratios[0]):.1f}~{max(ratios[0]):.1f} 배 (2~8 Hz), "
                 f"{min(ratios[1]):.1f}~{max(ratios[1]):.1f} 배 (8~20 Hz) · 가장 튀는 20 ms: 99.9 백분위보다 "
                 f"{feel['loudest_db'][worst]:+.1f} dB ({design['centre_hz'][worst]} Hz, {feel['loudest_s'][worst]:.2f}초)")
    if feel["loudest_db"][worst] > TICK_WARN_DB:
        lines.append(f"  주의: {design['centre_hz'][worst]} Hz 대역의 {feel['loudest_s'][worst]:.2f}초에서 방울 하나가 혼자 튄다. "
                     "한 바퀴마다 되풀이되어 들릴 수 있다: 미리듣기로 확인하고, 거슬리면 --seed 를 바꾼다.")
    pressed = (info.get("synthesis") or {}).get("peak_control")
    if pressed:
        lines.append(f"  봉우리 누르기: {pressed['rounds']}회, 파고율 " + " -> ".join(f"{c:.2f}" for c in pressed["crest_by_round"])
                     + f" · 이득이 0.9 아래인 시간 {100 * pressed['gain_below_0_9']:.1f} %, 0.7 아래 {100 * pressed['gain_below_0_7']:.1f} %")
    if birds:
        lines.append("  새소리: " + ", ".join(f"{note['kind']} {note['start_s']:.1f}초" for note in birds)
                     + f" · 힘은 물소리의 {100 * info['synthesis']['bird_power_ratio']:.1f} %")
    return lines


def fill_lines(info):
    """낮은 층을 적는 줄들: 같은 레벨, 대역마다 0 dB 의 DAC RMS 와 같은 레벨에서의 J2 예측 (모든 대역), 기준 클립과의 차이."""
    design, fill = info["design"], info["fill"]
    play = fill["play_db_equivalent"]
    flags = design["fill_band"]
    lines = [f"  낮은 층: {', '.join(map(str, fill['centre_hz']))} Hz 에 조용한 물소리 (상쇄 대역 안. {fill['stop_hz']:.0f} Hz 아래는 0) · "
             f"스피커 응답 {fill['speaker_source']}",
             f"  같은 레벨 {play:+.2f} dB: {fill['play_db_rule']}. 이 클립은 --mask-db {play:.1f} 로 낸다",
             f"  {'대역':>5}  {'DAC(0 dB)':>9}  {'스피커':>6}  {'J2 예측':>7}  {'목표':>6}  {'차이':>6}   (J2 예측 = {play:+.2f} dB 에서 J2 의 대역 RMS, ADC 값)"]
    ref_db = {row["hz"]: row["db"] for row in fill["upper_vs_ref_db"]}
    skipped = {row["hz"]: row["why"] for row in fill["upper_skipped"]}
    k = 0
    weighted = fill.get("speaker_gain_weighted")
    uniform = fill.get("speaker_gain_uniform") or []
    for i, name in enumerate(design["centre_hz"]):
        gain = weighted[k] if flags[i] and weighted else design["speaker_gain"][i]
        cells = (f"  {name:>6}  {design['dac_band_rms_at_0db'][i]:>9.1f}  {gain:>8.4f}  "
                 f"{fill['predicted_j2_at_equivalent'][i]:>8.1f}")
        if flags[i]:
            even = f", 고른 평균 {uniform[k]:.4f}" if k < len(uniform) else ""
            cells += f"  {fill['target_j2'][k]:>6.1f}  {fill['fill_error_db'][k]:>+6.2f}   (낮은 층. 스피커 = 클립의 힘으로 무게를 준 값{even})"
            k += 1
        elif name in ref_db:
            cells += f"  {'':>6}  {ref_db[name]:>+6.2f}   ({fill['ref']['name']} 대비)"
        elif name in skipped:
            cells += f"  {'':>6}  {'':>6}   (견주지 않음: {skipped[name]})"
        lines.append(cells)
    worst = max([abs(v) for v in ref_db.values()], default=None)
    lines.append(f"  낮은 층의 힘: 클립의 {100 * fill['power_fraction']:.1f} % · {play:+.2f} dB 에서 봉우리 {fill['dac_peak_model_at_equivalent']} / {LIMIT}"
                 f" · 한계에 닿지 않는 최대 {info['max_db_no_limit']:+.1f} dB"
                 + (f" · 위쪽 대역과 {fill['ref']['name']} 의 차이 최대 {worst:.2f} dB" if worst is not None else ""))
    j4 = fill.get("j4") or {}
    if j4.get("fill_j4_total") is not None:
        lo, hi = j4["band_hz"]
        line = (f"  J4 (추적 마이크) 어림: 낮은 층 " + "/".join(f"{v:.1f}" for v in j4["predicted_j4_at_equivalent"])
                + f" (합 {j4['fill_j4_total']:.1f}) · {play:+.2f} dB 에서, g_ref 로")
        if j4.get("vs_sound_db") is not None:
            line += f" · 소리의 J4 {lo:g}~{hi:g} Hz {j4['sound_j4']:.1f} 보다 {j4['vs_sound_db']:+.1f} dB ({j4['sound_file']})"
        lines.append(line)
        if j4.get("vs_sound_db") is not None and j4["vs_sound_db"] > j4["warn_db"]:
            lines.append(f"  주의: 낮은 층이 J4 의 추적 대역에서 소리보다 {-j4['warn_db']:g} dB 넘게 작지 않다. 추적 신뢰도가 내려갈 수 있다 "
                         "(2026-11-26 보드: 신뢰도 최소가 nature_mask_door 0.84, nature_mask_fill 0.57 / 0.67). 보드에서 신뢰도를 재고 쓴다.")
    return lines


def parse_margins(text, option="--margins"):
    """'800:3,1250:8' -> {800: 3.0, 1250: 8.0} (--fill 도 같은 꼴이다)"""
    out = {}
    for item in filter(None, (part.strip() for part in (text or "").split(","))):
        name, _, value = item.partition(":")
        try:
            out[int(name)] = float(value)
        except ValueError:
            pair, example = ("대역:J2 의 RMS", "400:19,500:25,630:32") if option == "--fill" else ("대역:dB", "800:3,1250:8")
            raise ValueError(f"{option} 는 '{pair}' 를 쉼표로 잇는다 (예: {example}). 읽지 못한 것: {item}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="자연음 마스킹 클립 만들기 (시냇물 + 새소리. firmware_anc 의 스피커가 되풀이해 낸다)")
    ap.add_argument("--name", default="nature_mask", help="파일 이름 (기본 nature_mask)")
    ap.add_argument("--out", default=str(FOLDER), help="파일을 둘 폴더 (기본 firmware_anc/trial)")
    ap.add_argument("--seconds", type=float, default=20.0, help="한 바퀴의 길이 (기본 20초. 0.32~20.13초)")
    ap.add_argument("--lower", type=float, default=800.0, help="아래쪽 끝 Hz (기본 800. 이 값의 0.875 배 아래는 0)")
    ap.add_argument("--upper", type=float, default=10000.0, help="위쪽 끝 Hz (기본 10000 = 가장 높은 값. 500 Hz 위부터 0)")
    ap.add_argument("--shape", choices=("b", "flat"), default="b",
                    help="b = 마이크에서 B + 여유를 따르는 모양 (기본), flat = 대역마다 같은 DAC 힘 (표를 쓰지 않는다)")
    ap.add_argument("--mic", choices=sorted(B_RMS), default="J2", help="어느 마이크의 표로 모양을 잡는가 (기본 J2)")
    ap.add_argument("--margin-db", type=float, default=6.0, help="대역마다 B 보다 크게 잡는 여유 (기본 6 dB. 모양을 정한다)")
    ap.add_argument("--margins", default="", help="대역별 여유. 예: 800:3,1250:8 (대역 이름:dB)")
    ap.add_argument("--eq", help="run_nature_mask.py report --write-eq 가 쓴 스피커 표 (없으면 이 파일 안의 표)")
    ap.add_argument("--seed", type=int, default=20261124, help="난수의 씨앗 (같은 값이면 같은 클립)")
    ap.add_argument("--no-birds", action="store_true", help="새소리 없이 물소리만")
    ap.add_argument("--bird-db", type=float, default=2.0, help="새소리의 크기: 그 음높이 대역의 물소리보다 몇 dB 큰가 (기본 2)")
    ap.add_argument("--bed", type=float, default=0.35, help="대역마다 잡음 바닥이 맡는 힘의 몫 (기본 0.35. 나머지는 방울)")
    ap.add_argument("--crest", type=float, default=3.5, help="봉우리 누르기의 목표 파고율 (3.0~3.8, 기본 3.5)")
    ap.add_argument("--fill", default="", help="낮은 층 (기본 없음): 대역:J2 의 RMS 목표. 예: 400:19,500:25,630:32 (--fill-at-db 에서의 값)")
    ap.add_argument("--fill-at-db", type=float, default=FILL_AT_DB,
                    help=f"--fill 의 목표를 적는 레벨 (기본 {FILL_AT_DB:g}. --fill-ref 를 그 레벨로 낼 때의 위쪽 대역과 같게 맞춘다)")
    ap.add_argument("--fill-speaker", help="낮은 대역의 스피커 응답 (기본 firmware_anc/trial/speaker_path.npz 의 g_error)")
    ap.add_argument("--fill-ref", help="위쪽 대역을 견줄 클립의 json (예: nature_mask_ring.json). 같은 레벨을 이것으로 셈한다")
    ap.add_argument("--fill-power-max", type=float,
                    help=f"낮은 층의 힘의 몫의 한계를 올린다 (기본 {FILL_POWER_MAX:g}, 끝 {FILL_POWER_HARD_MAX:g}). 울림을 덮는 센 낮은 층에만 쓴다")
    ap.add_argument("--check", action="store_true", help="만들지 않고, 있는 클립(--name, --out)을 다시 읽어 숫자를 확인한다")
    a = ap.parse_args(argv)
    if a.check:
        result = check_clip(Path(a.out) / f"{a.name}.json")
        if result["info"] is not None:
            for line in report_lines(result["info"]):
                print(line)
        if not result["ok"]:
            print("확인 실패:")
            for item in result["failed"]:
                print(f"  - {item}")
            return 1
        print(f"확인 통과: {Path(a.out) / (a.name + '.pcm')} 은 {a.name}.json 과 맞고 합격 기준에 든다.")
        return 0
    try:
        params = dict(name=a.name, seconds=a.seconds, lower=a.lower, upper=a.upper, shape=a.shape, mic=a.mic,
                      margin_db=a.margin_db, margins=parse_margins(a.margins), eq=a.eq, seed=a.seed,
                      birds=not a.no_birds, bird_db=a.bird_db, bed=a.bed, crest=a.crest)
        if a.fill:                                         # 낮은 층은 청할 때만 (주지 않으면 params 가 지금까지와 같다)
            params.update(fill=parse_margins(a.fill, "--fill"), fill_at_db=a.fill_at_db, fill_speaker=a.fill_speaker,
                          fill_ref=a.fill_ref)
            if a.fill_power_max is not None:               # 청할 때만 (주지 않으면 params 가 지금까지와 같다)
                params["fill_power_max"] = a.fill_power_max
        elif a.fill_speaker or a.fill_ref or a.fill_power_max is not None:
            raise ValueError("--fill-speaker / --fill-ref / --fill-power-max 는 --fill 과 같이 쓴다")
        make_design(check_params(dict(default_params(), **params)))       # 옵션이 틀렸으면 만들기 전에 알린다
    except ValueError as exc:
        print(f"옵션이 맞지 않습니다. {exc}", file=sys.stderr)
        return 2
    pcm, info = synthesize(params)
    try:
        paths = write_clip(a.out, pcm, info)
    except OSError as exc:
        print(f"파일을 쓰지 못했습니다. {exc}", file=sys.stderr)
        return 1
    for line in report_lines(info):
        print(line)
    print(f"저장 {paths['pcm']} ({2 * info['samples']} 바이트, crc {info['crc32']}) / {paths['json'].name}")
    print(f"미리듣기 {paths['as_played'].name} (DAC 로 내는 그대로) / {paths['room'].name} (스피커를 거쳐 J2 자리에서 들릴 소리의 어림)"
          f" · 48 kHz, {info['seconds']:.0f}초에 이음매")
    failed = info["measured"]["failed"]
    if failed:
        print("합격 기준에 들지 못한 것 (파일은 썼다):")
        for item in failed:
            print(f"  - {item}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
