"""
시연 화면: 보드가 저역을 상쇄하고 물소리를 내는 동안의 수음 파형 / 줄어든 크기 / TDOA 위치
==============================================================================
[통합 모드] --port 만 주면 이 모드다 (firmware_anc 보드, 2026-11-24). 화면이 보드에 상쇄에 쓸 자료(B_takes700)와
     물소리를 보내고(15초쯤) KNVE 를 시작한다. 그 뒤로 보드는
       J4 로 B 음원을 찾고 -> 찾자마자 물소리(700 Hz 위)를 내고 -> 그 재생에 2.45초 맞춘 뒤 700 Hz 아래를 스피커로 상쇄한다.
     화면은 보드가 같이 보내는 화면용 스트림(4채널, 26 kHz)과 상태 글줄(SD1)을 받아 그린다.
       위        대상 마이크(기본 J2)로 지금 들어오는 소리의 파형
       가운데    160~700 Hz 에서 '상쇄가 없을 때 들어왔을 소리'(분홍)와 '지금 실제로 들어오는 소리'(노랑)
       아래      같은 둘을 주파수와 레벨로
       오른쪽    줄어든 dB, 보드의 상태(B 찾음 / 상쇄 중 / 물소리), 네 마이크의 도착 시간 차이(TDOA)로 찾은 소리 자리
     B 를 다시 틀면 보드가 다시 찾고 다시 맞춘다 (프로그램을 다시 켜지 않는다). B 가 끝나면 물소리는 1.5초쯤 더 나고 잦아든다.
     창을 닫으면 보드를 멈춘다 (X 를 보내고 OK X 를 기다린다).
     찾음 / 상쇄 / 물소리 / 점의 색은 모두 보드가 보낸 상태다. PC 는 평균 파형을 지금 소리에 맞춰 놓는 데만 자기 동기를 쓴다
     (PC 의 동기는 다른 음원에도 잡힌다. 보드의 자리와 200행 넘게 다르면 값을 내지 않고 다시 찾는다).

[줄어든 dB] 대상 마이크, 160~cutoff Hz. 보드가 상쇄를 내는 동안의 최근 2초(1초 넘게 모였을 때)에서
         10 log10( 상쇄가 없을 때의 에너지 / 지금의 에너지 )
     지금 들어오는 소리(a2)를 두 몫으로 나눈다: 평균 파형의 대상 마이크를 지금의 재생 위치에서 읽은 것(x2)과 닮은 몫 p2·x2
     (p2 = <a2, x2> / <x2, x2>), 그리고 닮지 않은 나머지 (방의 다른 소리, 물소리의 저역 누설). J4 에서도 같은 식으로
     닮은 몫의 크기 s4 = <a4, x4> / <x4, x4> 를 구한다 (J4 는 B 를 찾는 마이크이고 스피커가 덜 바꾼다).
         상쇄가 없을 때 = s4·x2 + 나머지        (닮은 몫만 J4 에서 본 크기로 되돌린다. 나머지는 지금 잰 그대로 둔다)
     상쇄가 없는 구간을 따로 쓰지 않는다. 보드가 상쇄를 내지 않는 동안에는 값을 보이지 않는다 (0.5 dB 아래도 숫자로 내걸지 않는다).
     2026-11-24 의 실제 기록: 조용한 방의 넷은 +4.2 / +5.7 / +4.3 / +5.7 dB (기록 안에서 잰 값 +4.0 / +5.3 / +4.0 / +5.9),
     방에 다른 소리가 있던 21:16 의 기록은 +2.5 / +3.2 dB (상쇄 전 구간을 눈금으로 잰 값 +4.1 / +3.3). 상쇄 없는 녹음 13개: 0.0 dB.
     --number-level 은 설계서 2판의 셈이다: 상쇄가 없을 때 = g·x2, g = J4 의 크기 / 평균 파형의 J4 크기. 닮지 않은 소리가
     J2 와 J4 에 평균 파형의 비율대로 들어 있다고 보는 셈이라, 방에 다른 소리가 있으면 낮게 읽는다 (21:16 의 기록에서 +0.9 / +2.3 dB.
     조용한 방의 넷은 +3.6 / +5.7 / +4.0 / +5.7 로 위와 거의 같다).
     한계: (1) 소리가 J2 와 J4 에 닿는 크기의 비율이 평균 파형을 받을 때와 달라졌으면 그만큼 틀린다 (21:16 의 기록에서는 J2 쪽이
     1.2~2.3 dB 커져 있어 값이 그만큼 낮게 나왔다: 상쇄 전에 -1.0 dB 로 읽었다). 자리나 방이 바뀌면 녹음과 설정을 다시 한다.
     (2) 스피커가 상쇄하면서 스스로 만든 '닮지 않은 소리'가 있으면 그것을 방의 소리로 보아 그만큼 높게 읽는다 (조용한 방의 넷에서
     기록 안에서 잰 값보다 -0.2~+0.4 dB). (3) 기록 여섯과 녹음 13개는 모두 하루 저녁, 한 배치의 것이다. 값은 B 의 대목에 따라
     몇 dB 씩 오르내린다.

[스피커 켜기 / 끄기] 통합 모드(보드가 붙어 있을 때)의 오른쪽 위에 단추가 있다. 누르거나 S 키 (스페이스도 같다) 를 치면 보드에
     KS 0 / KS 1 을 보낸다: 끄면 보드가 상쇄 출력과 물소리를 내지 않는다 (찾기와 화면은 그대로 돈다). 시연에서 처리하기 전의
     소리와 처리한 소리를 번갈아 들려줄 때 쓴다. 보드를 다시 시작하면 (포트가 끊겼다 붙으면) 단추의 상태를 다시 보낸다.
     2026-11-30 의 펌웨어 소스부터 있다: 보드의 펌웨어가 모르면 단추에 그렇게 적고 스피커는 켜진 채로 돈다.

[그래프 3개짜리 화면] --simple (통합 모드와 --replay 에서. 2026-11-30). 주지 않으면 지금까지의 화면(그래프 5개) 그대로다.
     왼쪽  ① 수음 파형 (대상 마이크, 최근 6초)
           ② 수음과 역위상 (160~cutoff Hz, 최근 120 ms): 하늘색 = 역위상이 더해지기 전의 수음 (지금 들어오는 소리에서
              역위상 몫을 뺀 것), 분홍 = 스피커의 역위상이 이 마이크에 더한 몫. 둘을 더하면 지금 들어오는 소리다.
              화면은 보드가 낸 신호를 받지 않는다: 역위상은 마이크의 소리에서 어림한 값이다.
           ③ 주파수별 변화 (dB, 100~900 Hz): 스피커가 꺼져 있을 때 이 마이크에 들어왔을 소리를 0 dB 로 놓고,
              아래로 하늘색 = 감소 (상쇄가 소변음을 줄인 만큼. 상쇄 대역 안에서만), 위로 노랑 = 증가 (마스킹 음이 더한 만큼).
              남은 소변음은 '소변음과 닮은 몫' 에 닮지 않게 남는 몫(소변음의 10 %: 11-27 의 기록에서 잰 값)을 더해 구한다.
              소변음이 끝나고 마스킹 음만 나는 꼬리에서 마스킹 음의 크기를 재면, 그 뒤로는 그 10 % 를 그날의 값으로 고친다.
     오른쪽은 같다 (큰 글, 스피커 단추, 상태 줄, 부스 그림). 글만 줄였다: 맨 위의 설명 줄 / 오른쪽 위의 입력원 / 아래의
     설명과 숫자 줄을 내지 않고 (주의는 낸다), 소리 자리 줄은 기타 소음의 자리가 잡혔을 때만 '기타 소음 감지' 라고 적는다.

[준비] 통합 모드는 시연 전에 한 번 돌려 둔 설정을 쓴다: firmware_anc\\trial 에서 python run_takes_anc.py --listen
     (스피커 경로 측정 -> B_takes700.json / .pcm). 그 파일이 없거나, 화면이 쓰는 평균 파형(B_template_spk.npz)으로 만든 것이
     아니면 창을 띄우지 않고 무엇을 돌려야 하는지 알려 준다. 배선, 앰프 볼륨, 스피커나 마이크 자리가 바뀌면 설정을 다시 돌린다.
     통합 모드는 포트의 보드에 X 와 ? 를 보낸다: firmware_anc 보드에만 쓴다 (시연 펌웨어 보드의 포트에는 쓰지 않는다).

[기록과 다시 보기] 통합 모드에 --record 를 붙이면 시작 명령 뒤에 보드가 보낸 바이트를 그대로 남긴다:
     firmware_anc\\trial\\VIEW_<날짜_시각>\\raw.bin (시작 명령의 답, 상태 글줄, 12바이트 프레임이 받은 차례대로) 과
     lines.txt ('그 줄 앞에 받은 프레임 수<TAB>글줄'). 폴더 이름을 주면 거기에 남긴다 (있던 기록은 덮어쓰지 않는다).
     포트가 끊겼다 다시 붙으면 새 폴더에 이어 남긴다. 파일에는 따로 도는 스레드가 쓴다 (받는 쪽은 느려지지 않는다).
     --replay <VIEW 폴더 또는 raw.bin> 은 그 기록을 보드 없이 실제 속도로 다시 본다. 포트를 열지 않고 아무것도 보내지 않는다.
     기록의 바이트는 보드에서 받을 때와 같은 길을 지난다 (프레임 / 글줄 가르기 -> 보드 상태 -> 줄어든 dB -> 모든 그림과 글).
     화면에서 다른 것은 맨 아래 줄의 '기록 다시 보기' 뿐이다. 파일(B_takes700, 평균 파형, 물소리)은 통합 모드처럼 확인한다.
     기록이 끝나면 마지막 그림에 머문다 (--loop 면 처음부터 다시, --quit-at-end 면 창을 닫는다).

[그 밖의 모드] 아래 모드에서는 가운데와 아래의 '더한 뒤'가 계산값이다: 지금 수음한 신호에 B 의 역위상을 PC 에서 더한다
     (J4 로 B 의 재생 위치를 찾고, 직전 2초의 대상 마이크에 맞춘 짧은 필터를 역위상에 걸어 그 뒤의 소리에 더한다).
       --h7-mask 초     보드가 소변을 판정하면(세 창 연속) 물소리를 그 시간만큼 내고, 그동안에도 화면용 스트림과
                        판정 글줄을 같이 보낸다 (LVC 명령. --mask-noise 면 예전의 마스킹 잡음: LV 명령).
                        점의 색과 판정은 보드의 것이다. 나는 시간은 정해진 길이다 (통합 모드의 꼬리와 상관없다).
       --request-stream 화면용 스트림만 받는다 (PV 명령). 판정은 PC 가 한다 (runtime.py 의 모델).
       --raw-stream     원본 스트림 펌웨어(firmware 의 portenta_h7_m7 환경)에서 52 kHz 그대로 받는다 (명령을 보내지 않는다).
       --wav 파일       4채널 녹음을 실제 속도로 다시 본다. 파일 이름은 콘솔에만 적는다 (화면에는 '녹음 다시 보기' 와 길이).
     화면용 스트림은 보드가 두 프레임씩 평균해 절반(26 kHz)만 보낸다. 원본 전부(P 명령, 625 kB/s)는 이 펌웨어의
     USB 가 실시간의 82% 로만 내보내 화면이 점점 밀렸다 (2026-11-23 측정). 절반이면 밀리지 않고, 낮은 대역
     계산(13 kHz)에는 차이가 없으며 위치와 판정에는 8 kHz 까지만 쓰므로 충분하다.
     시연 펌웨어(urine_garden)는 판정 글줄만 보내므로 이 화면에 쓸 수 없다.
     평균 파형은 B_template_spk.npz (2026-11-24, 시연 스피커로 받은 녹음 13개), 없으면 B_template.npz (휴대폰 때),
     그것도 없으면 예전의 표(firmware_anc/trial/B_tracking150_900.pcm, 2026-11-19 측정, J2 만)를 쓴다.

[위치] TDOA 는 array_check.py 와 같은 계산이다 (쌍별 GCC-PHAT 지연 -> 도착 시각 -> 격자). 좌표는 부스 가운데가
     (0, 0), x+ 는 입구에서 의자를 볼 때 오른쪽, y+ 는 의자 쪽. 세 채널 이상이 살아 있어야 자리가 나온다.
     통합 모드: 스피커가 울리는 동안에는 자리를 재지 않는다 (스피커가 섞인다). 물소리는 B 를 찾자마자 나가므로, 보드가
     B 를 찾은 순간 직전의 0.35초를 79 ms 조각으로 훑어 잰 자리를 붙잡아 둔다. 스피커가 0.5초 넘게 조용했던 뒤의 찾음일
     때만 그렇게 잰다 (꼬리 안에서 다시 찾은 것이면 붙잡아 둔 자리를 그대로 둔다). 그 구간에서 자리가 안 나오면 찾기 전
     1초 안에 평소대로 잰 자리만 대신 붙잡고, 그것도 없으면 점을 지운다 (더 전에 잰 자리는 다른 소리의 것이다).
     점은 붙잡아 둔 자리이거나 보드가 B 를 찾은 동안에 잰 자리일 때만 초록이다.
     그 밖의 모드: 자리의 점은 그 소리가 소변으로 판정되면 초록, 그 밖의 소리면 빨강이다. PC 가 판정할 때는
     제품 경로(runtime.py)의 모델과 임계값이다: 최근 5초 안에 소변 창(1초 창, 0.5초 간격)이 두 번 이상이면 소변으로 본다.

실행 (detector 폴더에서):
    python demo_scope.py --port COM6                   # 통합 모드: 보드가 상쇄 + 물소리, 화면은 받아서 그린다
    python demo_scope.py --port COM6 --mask-late       # 물소리를 상쇄가 시작될 때 낸다 (기본: B 를 찾자마자)
    python demo_scope.py --port COM6 --mask-tail 2     # B 가 끝난 뒤 물소리를 2초 더 낸다 (기본 1.5초, 0.3~5초)
    python demo_scope.py --port COM6 --mask-noise      # 물소리 대신 마스킹 잡음 (1000 Hz 위)
    python demo_scope.py --port COM6 --record          # 통합 모드 + 받은 것을 trial\\VIEW_<날짜_시각> 에 남긴다
    python demo_scope.py --port COM6 --search-stagger  # 통합 모드 + 보드에 엇갈려 찾기를 청한다 (기본은 꺼짐. 2026-11-25 의 펌웨어
                                                       # 소스에만 있다: 보드의 펌웨어가 모르면 콘솔에 알리고 그 선택 없이 돈다)
    python demo_scope.py --port COM6 --hold 2          # 통합 모드 + 이어 가기: 주변 소리에 잠깐 놓쳐도 2초 동안 자리를 이어 간다
                                                       # (물소리가 끊기지 않는다. 상쇄는 0.75초까지: --cancel-hold 로 바꾼다.
                                                       # 2026-11-30 의 펌웨어 소스부터: 보드의 펌웨어가 모르면 콘솔에 알리고 그 선택 없이 돈다)
    python demo_scope.py --port COM6 --speaker-off     # 통합 모드를 스피커를 끈 채로 시작한다 (화면의 단추나 S 키로 켠다)
    python demo_scope.py --port COM6 --simple          # 통합 모드를 그래프 3개짜리 화면으로 (아래의 [그래프 3개짜리 화면])
    python demo_scope.py --replay VIEW_20261124_211604 # 받아 둔 기록을 보드 없이 다시 본다 (--loop: 끝나면 처음부터)
    python demo_scope.py --port COM6 --h7-mask 20      # 보드가 소변을 판정하면 물소리 20초 (firmware_anc)
    python demo_scope.py --port COM6 --request-stream  # 화면용 스트림만 (판정은 PC)
    python demo_scope.py --wav rec.wav                 # 4채널 녹음을 실제 속도로
    python demo_scope.py --port COM6 --full            # 전체 화면 (F11)
조건: 마이크 J4(기준)와 대상 마이크, B 를 트는 스피커의 자리와 볼륨이 설정을 돌릴 때와 같아야 B 위치가 잡힌다.

[하나씩 빼고 본 값] 계산으로 보는 모드, 휴대폰으로 틀던 2026-11-23 의 녹음 15개, 낮은 대역 전체가 줄어든 dB 의 중앙값:
     350 Hz 아래: J2 3.2 · J1 5.2 · J4 4.9      500 Hz 아래: J2 4.1 · J1 6.8 · J4 7.3      700 Hz 아래: J2 3.9 · J1 6.6 · J4 7.1
"""
import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRIAL = os.path.join(HERE, "..", "firmware_anc", "trial")
PROFILE = os.path.join(TRIAL, "B_tracking150_900.json")       # 예전의 표 (J2 만)
TEMPLATE = os.path.join(TRIAL, "B_template_spk.npz")          # 시연 스피커로 받은 녹음 13개의 평균 (2026-11-24)
TEMPLATE_OLD = os.path.join(TRIAL, "B_template.npz")          # 휴대폰으로 틀던 때의 평균 (2026-11-23)
LINK_DIR = os.path.join(TRIAL, "host")                        # known_link.py (통합 모드의 보드 준비)가 있는 곳

DECIM = 4                     # 표는 네 프레임마다 한 행 (13 kHz)
SEG = 8192                    # B 위치를 찾을 때 견주는 길이 (0.63초)
COARSE_EVERY_S = 0.3          # 못 찾았을 때 전체를 다시 훑는 간격
R_FIND = 0.45                 # 처음 찾을 때 필요한 상관
R_FIND_MARGIN = 0.10          # 둘째로 높은 자리보다 이만큼은 높아야 한다
R_KEEP = 0.30                 # 따라가는 동안 필요한 상관
MISS_MAX = 6                  # 이만큼 잇달아 놓치면 다시 찾는다
TRACK_RADIUS = 6              # 따라갈 때 살피는 범위 (행)
FIT_S = 2.0                   # 필터를 맞추는 데 쓰는 길이 (보드와 같다)
FIT_EVERY_S = 1.0             # 다시 맞추는 간격
FIT_TRIM_S = 0.05             # 맞출 때 가장 새 구간은 뺀다 (앞뒤로 거르는 필터의 끝 효과)
FIT_LAGS = np.arange(-64, 65) * 8          # 필터 탭 자리 (행). ±39 ms, 129개
FIT_RIDGE = 0.02
HUM_HZ = 100.0                # 이 아래(전원 험, 직류)는 낮은 대역 그림에서 뺀다
KEEP_S = 12.0                 # 13 kHz 로 간직하는 길이
SHOW_WAVE_S = 6.0             # 위 파형에 보이는 길이
SHOW_ZOOM_S = 0.12            # 가운데 확대 그림의 길이
EDGE_S = 0.04                 # 그림은 지금보다 이만큼 앞에서 끝낸다 (필터 끝 효과)
LEVEL_S = 2.0                 # 줄어든 dB 를 재는 길이
HOP_S = 0.5                   # 위치를 다시 재는 간격 (1초 창)
MASK_PRE_S = 3.0              # 마스킹이 시작될 때, 이 시간 안에 잡힌 자리만 소변 자리로 붙잡는다 (더 오래된 자리는 다른 소리)
MASK_TAIL_S = 0.25            # 마스킹이 끝난 뒤 1초 창 + 이만큼은 자리를 재지 않는다 (보드의 soundMaskCleanFrame 과 같다)
MASK_LATE_S = 1.5             # 끝났다는 줄(ACT none)을 놓쳐도, 마스킹 시간이 이만큼 지나면 끝난 것으로 본다
POS_HOLD_S = 4.0              # 찾은 자리를 화면에 두는 시간
URINE_HOLD_S = 5.0            # 소변 창이 이 시간 안에 있었으면 그 소리는 소변으로 본다. 창 하나하나는 들쭉날쭉하다:
                              # 2026-11-19 의 B 녹음에서 소변 창 사이가 3.3초까지 벌어졌다
# ---- 통합 모드 (보드가 실제로 상쇄한다)
SPEC_LO, SPEC_HI = 100.0, 900.0     # --simple 의 ③ 주파수별 변화: 가로축 (Hz)
# --simple 의 ③: 상쇄한 뒤에 '소변음과 닮지 않게' 남는 몫 (소변음 에너지의 몇 배). 닮은 몫만으로 남은 소변음을 구하면 이만큼이
# 빠져 감소가 크게 나온다. 2026-11-27 의 기록(VIEW_20261127_153341)에서 0.115 였다 (닮은 몫으로 -8.3 dB, 꼬리에서 잰 마스킹 음을
# 빼서 구하면 -5.8 dB). 마스킹 음의 크기를 잰 뒤에는 화면이 그날의 값으로 고친다 (draw_change)
UNLIKE = 0.10
LOW_HZ = 160.0                # 줄어든 dB 를 재는 대역의 아래쪽 끝 (보드의 표가 상쇄를 맡는 아래쪽 끝). 위쪽 끝은 cutoff
MIN_S = 1.0                   # 재는 구간에 쓸 수 있는 샘플이 이만큼은 모여야 값을 낸다
GATE_SETTLE_S = 0.1           # 보드가 상쇄를 열고 이만큼 지난 뒤의 샘플부터 센다
GATE_GAP_S = 0.5              # 상쇄가 이보다 짧게 끊겼다 이어지면 한 구간으로 본다
G_LIMIT = (0.5, 2.0)          # J4 로 정한 크기 비율이 이 밖이면 값을 내지 않는다 (J4 가 죽었거나 다른 소리가 훨씬 크다)
POS_AGREE_ROWS = 200          # PC 가 찾은 재생 위치와 보드의 것이 이보다 다르면 값을 내지 않는다 (행, 15 ms)
POS_DISAGREE_S = 1.0          # 그 상태가 이만큼 이어지면 PC 쪽 동기를 풀고 다시 찾는다
SHOW_MIN_DB = 0.5             # 이보다 작은 값은 'dB 감소' 로 내걸지 않는다 (작은 글에 값만 적는다)
NUMBER_RULE = "rest"          # 줄어든 dB 의 셈. "rest": 평균 파형과 닮은 몫만 J4 에서 본 크기로 되돌리고, 닮지 않은 나머지(방의
                              # 다른 소리)는 지금 잰 그대로 둔다. "level": 설계서 2판의 셈 (평균 파형 x J4 크기 비율. --number-level)
PRELOCK_S = 0.35              # 보드가 B 를 찾은 순간 직전의 이 구간으로 소리 자리를 잰다 (스피커가 울리기 전)
PRELOCK_OLD_S = 1.0           # 그 구간에서 자리가 안 나오면, 찾기 전 이 시간 안에 잰 자리만 대신 쓴다
NO_STREAM_S = 3.0             # 시작 명령을 보내고 이만큼 프레임이 없으면 '스트림이 오지 않는다'
CLOSE_JOIN_S = 6.0            # 닫을 때 받는 스레드를 기다리는 시간 (자료를 보내던 중이면 3.3초 쉬고 X, 그 뒤 OK X 까지 1.5초)
REPLAY_PORT = "COM6"          # --replay 에서 오른쪽 위에 적는 포트 이름 (보드가 있을 때의 화면과 같게. 포트는 열지 않는다)
PIP_HINT = "pip install pyserial pyqtgraph PyQt5 scipy soundfile"

# ---- 화면에 내지 않는 낱말 (모든 모드). 앞줄: 소리가 정해져 있다는 내색 (2026-11-24 21:15 사용자 결정. dB / dBFS 의 B 는 뺀다).
# 뒷줄: 무엇을 만들어 두었다는 내색. 이 파일이 화면에 적는 글은 그렇게 골라 썼다. 보드 준비 쪽(known_link, nature_clip)이
# 예외로 내는 말은 그쪽의 낱말 그대로 오므로, 화면에 적기 전에 screen_words 로 한 번 거른다 (2026-11-25).
SCREEN_BAN = re.compile(r"(?<![A-Za-z])B(?![A-Za-z])|음원|재생|평균 파형|템플릿|표"
                        r"|미리|기준 파형|template|\.npz|\.pcm|역위상|계산|녹음|저장|올리는")
# 첫 상태 줄이 요청과 다를 때 known_link 가 적는 필드 이름 / 모드 이름 가운데 위에 걸리는 것 -> 화면의 낱말
SCREEN_SWAP = (("재생별 맞춤", "소리마다 맞춤"), ("known_B", "통합 모드"))


def screen_words(text):
    """보드 준비 쪽이 낸 말 -> 화면에 적을 말. 걸리는 낱말이 없으면 그대로 돌려준다. 바꿔 적을 낱말이 정해진 것(SCREEN_SWAP)은
    바꾸고, 그래도 남으면 ':' 앞의 말(거기에 걸리는 낱말이 없을 때)이나 '보드를 준비하지 못했다' 에 '(콘솔을 본다)' 를 붙인다.
    본래의 말은 부른 쪽(MuxReader._say)이 콘솔에 적는다."""
    if not text or not SCREEN_BAN.search(text):
        return text
    out = text
    for old, new in SCREEN_SWAP:
        out = out.replace(old, new)
    if not SCREEN_BAN.search(out):
        return out
    head = text.split(":", 1)[0].strip() if ":" in text else ""
    if not head or SCREEN_BAN.search(head):
        head = "보드를 준비하지 못했다"
    return head + " (콘솔을 본다)"


# ------------------------------------------------------------------ 미리 구해 둔 B 의 표
class KnownB:
    """B 음원의 표: J4 기준 파형(ref)과, 스피커가 J2 에 만들 역위상 예측(q)."""

    def __init__(self, profile, cutoff):
        from scipy import signal
        with open(profile, encoding="utf-8-sig") as f:
            cfg = json.load(f)
        if cfg.get("columns") != ["ref_off", "ref_correction", "dac", "error_correction"] or cfg.get("divisor") != DECIM:
            raise ValueError("네 열짜리 B 프로필(declared-known-source-adaptive-v2)이 필요합니다")
        raw = np.fromfile(os.path.splitext(profile)[0] + ".pcm", dtype="<i2")
        table = raw.reshape(-1, 4).astype(np.float64)
        if len(table) != cfg["frames"]:
            raise ValueError("표의 길이가 프로필과 다릅니다")
        self.cfg = cfg
        self.source = os.path.basename(profile)
        self.t_mic = self.t_ref = None          # 예전의 표에는 마이크에 닿은 파형 자체가 없다 (통합 모드에 쓸 수 없다)
        band = cfg.get("tracking_calibration", {}).get("band_hz", [150, 900])
        self._setup(table[:, 0], table[:, 3], float(cfg["native_fs"]), int(cfg["reference_channel"]) - 1,
                    int(cfg["target_channel"]) - 1, cutoff, band, origin=0.0)

    @classmethod
    def from_template(cls, path, cutoff, mic=1, ref_ch=3):
        """여러 번 받은 녹음을 맞춰 평균한 파형(firmware_anc/trial/host/make_b_template.py 의 .npz)에서 만든다.
        기준 파형 = J4 의 평균 파형, 역위상 = 대상 마이크의 평균 파형을 뒤집은 것."""
        z = np.load(path, allow_pickle=False)
        template = np.asarray(z["template"], dtype=np.float64)
        if template.ndim != 2 or template.shape[0] != 4:
            raise ValueError("네 마이크의 평균 파형이 든 파일이 아닙니다")
        self = cls.__new__(cls)
        self.cfg = {}
        self.source = os.path.basename(path)
        return self.from_arrays(template, float(z["native_fs"]), cutoff, mic, ref_ch, float(z["b_start"]), self)

    @classmethod
    def from_arrays(cls, template, native_fs, cutoff, mic=1, ref_ch=3, origin=0.0, self=None):
        from scipy import signal
        if self is None:
            self = cls.__new__(cls)
            self.cfg = {}
            self.source = "template"
        band = [150, 900]
        sos = signal.butter(2, band, btype="bandpass", fs=native_fs / DECIM, output="sos")
        # 들어오는 J4 는 같은 필터를 앞에서 뒤로 한 번 거친다 (Scope.push): 기준 파형도 똑같이 거른다
        ref = signal.sosfilt(sos, template[ref_ch] - template[ref_ch].mean())
        # 마이크에 닿은 파형 그대로 (원본 값 단위): 통합 모드에서 '상쇄가 없을 때 들어왔을 소리' 를 여기서 읽는다
        self.t_mic = np.array(template[mic], dtype=np.float64)
        self.t_ref = np.array(template[ref_ch], dtype=np.float64)
        self._setup(ref, -template[mic], native_fs, ref_ch, mic, cutoff, band, origin)
        return self

    def _setup(self, ref, q, native_fs, ref_ch, mic_ch, cutoff, band, origin):
        from scipy import signal
        self.native_fs = float(native_fs)
        self.rate = self.native_fs / DECIM
        self.ref_ch = int(ref_ch)                                # B 위치를 찾는 마이크 (J4)
        self.mic_ch = int(mic_ch)                                # 역위상을 더해 보는 마이크
        self.cutoff = float(cutoff)
        self.origin = float(origin)                              # B 가 시작하는 행 (재생 시각 표시에만 쓴다)
        self.n = len(ref)
        self.ref = np.asarray(ref, dtype=np.float64) - float(np.mean(ref))
        self.track_sos = signal.butter(2, band, btype="bandpass", fs=self.rate, output="sos")   # 보드의 J4 추적 필터와 같다
        self.low_sos = signal.butter(4, self.cutoff, btype="lowpass", fs=self.rate, output="sos")
        self.hum_sos = signal.butter(2, HUM_HZ, btype="highpass", fs=self.rate, output="sos")
        # 줄어든 dB 를 재는 대역 (통합 모드). 보드의 기록을 분석할 때 쓰는 것과 같은 필터다 (compare_hybrid.band)
        self.band_sos = signal.butter(4, [LOW_HZ, self.cutoff], btype="bandpass", fs=self.rate, output="sos")
        self.q_low = self.lowband(q)                             # 역위상 예측의 낮은 대역
        self.grid = np.arange(self.n, dtype=np.float64)
        # 전체를 훑을 때 쓰는 것: 기준 파형의 FFT 와 구간 에너지
        self.nfft = 1 << int(math.ceil(math.log2(self.n + SEG)))
        self.ref_fft = np.fft.rfft(self.ref, self.nfft)
        c1 = np.concatenate([[0.0], np.cumsum(self.ref)])
        c2 = np.concatenate([[0.0], np.cumsum(self.ref ** 2)])
        s1 = c1[SEG:] - c1[:-SEG]
        self.ref_var = np.maximum((c2[SEG:] - c2[:-SEG]) - s1 ** 2 / SEG, 1e-9)       # 시작 자리마다의 SEG 구간 분산 합

    def lowband(self, x):
        """낮은 대역만 (위상 지연 없이 앞뒤로 거른다. 험과 직류는 뺀다)."""
        from scipy import signal
        x = np.asarray(x, dtype=np.float64)
        pad = min(len(x) - 1, int(self.rate * 0.25))
        y = signal.sosfiltfilt(self.low_sos, x, padlen=pad)
        return signal.sosfiltfilt(self.hum_sos, y, padlen=pad)

    def band(self, x):
        """LOW_HZ ~ cutoff 만 (위상 지연 없이 앞뒤로 거른다)."""
        from scipy import signal
        x = np.asarray(x, dtype=np.float64)
        return signal.sosfiltfilt(self.band_sos, x, padlen=min(len(x) - 1, int(self.rate * 0.25)))

    @staticmethod
    def read(wave, pos):
        """wave(13 kHz 파형)를 pos(행 자리, NaN = 없음)에서 곧게 이어 읽는다. 반환 (값, 읽을 수 있었던 샘플). 없는 곳은 0."""
        out = np.zeros(len(pos))
        ok = np.isfinite(pos)
        ok[ok] = (pos[ok] >= 0) & (pos[ok] <= len(wave) - 1.001)
        p = pos[ok]
        i = p.astype(np.intp)
        f = p - i
        out[ok] = wave[i] + f * (wave[i + 1] - wave[i])
        return out, ok

    def taps(self, pos):
        """pos(표의 행 자리)마다 필터 탭 자리의 역위상 값 (행렬: 샘플 x 탭). 표 밖은 0."""
        p = pos[:, None] + FIT_LAGS[None, :]
        inside = (p >= 0) & (p <= self.n - 1)
        p = np.clip(p, 0, self.n - 1.001)
        i = p.astype(np.intp)
        f = p - i
        return np.where(inside, self.q_low[i] + f * (self.q_low[i + 1] - self.q_low[i]), 0.0)

    def anti(self, pos, weights):
        """표의 역위상에 맞춘 필터를 걸어 pos 에서의 값을 낸다."""
        return self.taps(pos) @ weights


class Tracker:
    """J4 로 들어온 소리(13 kHz, 추적 대역)를 표의 기준 파형과 견줘 B 의 재생 위치를 찾고 따라간다."""

    def __init__(self, known):
        self.k = known
        self.locked = False
        self.pos_end = 0.0            # 가장 새 샘플(n_end)의 표 자리
        self.n_end = 0
        self.r = 0.0
        self.miss = 0
        self.last_coarse_n = -10 ** 9
        self.locks = 0

    def _corr(self, seg, start):
        if start < 0 or start + SEG > self.k.n:
            return -2.0
        ref = self.k.ref[start:start + SEG]
        a = seg - seg.mean()
        b = ref - ref.mean()
        den = math.sqrt(float(a @ a) * float(b @ b))
        return float(a @ b) / den if den > 0 else -2.0

    def _coarse(self, seg):
        a = seg - seg.mean()
        e = float(a @ a)
        if e <= 0:
            return None
        cc = np.fft.irfft(self.k.ref_fft * np.conj(np.fft.rfft(a, self.k.nfft)), self.k.nfft)[:self.k.n - SEG + 1]
        r = cc / np.sqrt(self.k.ref_var[:len(cc)] * e)
        best = int(np.argmax(r))
        other = r.copy()
        other[max(0, best - 60):best + 61] = -2.0
        return best, float(r[best]), float(other.max())

    def update(self, seg, n_end):
        """seg: 가장 새 SEG 개 (추적 대역으로 거른 J4). n_end: 그 마지막 샘플의 일련번호."""
        k = self.k
        if self.locked:
            guess = self.pos_end + (n_end - self.n_end) - (SEG - 1)
            if guess + SEG > k.n + TRACK_RADIUS:                 # 표의 끝을 지났다 (B 가 끝났다)
                self.locked = False
                return
            base = int(round(guess))
            scores = [self._corr(seg, base + d) for d in range(-TRACK_RADIUS, TRACK_RADIUS + 1)]
            i = int(np.argmax(scores))
            if scores[i] < R_KEEP:
                self.miss += 1
                self.pos_end, self.n_end = self.pos_end + (n_end - self.n_end), n_end      # 같은 속도로 흘려보낸다
                self.r = max(scores[i], 0.0)
                if self.miss >= MISS_MAX:
                    self.locked = False
                return
            frac = 0.0
            if 0 < i < len(scores) - 1 and scores[i - 1] > -1 and scores[i + 1] > -1:
                den = scores[i - 1] - 2 * scores[i] + scores[i + 1]
                if den < 0:
                    frac = max(-0.5, min(0.5, 0.5 * (scores[i - 1] - scores[i + 1]) / den))
            self.miss = 0
            self.r = scores[i]
            self.pos_end = base + (i - TRACK_RADIUS) + frac + (SEG - 1)
            self.n_end = n_end
            return
        if n_end - self.last_coarse_n < COARSE_EVERY_S * k.rate:
            return
        self.last_coarse_n = n_end
        found = self._coarse(seg)
        if found is None:
            return
        best, r, runner = found
        self.r = max(r, 0.0)
        if r >= R_FIND and r - runner >= R_FIND_MARGIN:
            self.locked = True
            self.locks += 1
            self.miss = 0
            self.pos_end = float(best + SEG - 1)
            self.n_end = n_end


class Scope:
    """들어온 4채널을 13 kHz 로 줄여 간직하고, B 위치 / 역위상 합 / 레벨을 계산한다 (Qt 를 쓰지 않는다)."""

    def __init__(self, known, fs):
        from scipy import signal
        self.k = known
        self.fs = float(fs)
        # 들어오는 프레임 몇 개를 평균해야 표의 13 kHz 가 되는가: 원본(52 kHz)이면 4, 화면용 스트림(26 kHz)이면 2.
        # 화면용 스트림은 보드가 이미 두 프레임씩 평균한 것이라, 여기서 둘을 더 평균하면 원본 넷의 평균과 같다
        self.decim = int(round(self.fs / known.rate))
        if self.decim not in (2, DECIM) or abs(self.fs / self.decim - known.rate) > 0.01 * known.rate:
            raise ValueError(f"샘플레이트 {self.fs:,.0f} Hz 는 표({known.native_fs:,.0f} Hz)의 1배나 1/2배가 아닙니다")
        self.tracker = Tracker(known)
        self.keep = int(KEEP_S * known.rate)
        self.mic = np.zeros(self.keep)            # J2 (13 kHz, 원본 값 단위)
        self.ref = np.zeros(self.keep)            # J4 (13 kHz, 원본 값 단위. 통합 모드에서 크기 비율을 정할 때 쓴다)
        self.pc_fit = True                        # PC 에서 역위상을 맞춰 더해 보는가 (통합 모드에서는 끈다: 보드가 실제로 한다)
        self.rule = NUMBER_RULE                   # 통합 모드에서 줄어든 dB 를 내는 셈 ("rest" 또는 "level")
        self._real = {}                           # real_view 가 한 번 거른 것 (같은 샘플에서 다시 부르면 그대로 쓴다)
        self.pos = np.full(self.keep, np.nan)     # 각 샘플의 표 자리 (B 를 못 찾은 동안은 NaN)
        self.anti = np.zeros(self.keep)           # 그 샘플에 더할 역위상 (맞춘 필터가 있을 때)
        self.have = np.zeros(self.keep, dtype=bool)   # 역위상을 구한 샘플인가
        self.trk = np.zeros(self.keep)            # 추적 대역으로 거른 J4
        self.total = 0                            # 지금까지의 13 kHz 샘플 수
        self.carry = np.zeros((4, 0))             # 4개로 묶고 남은 원본 프레임
        self.zi = signal.sosfilt_zi(known.track_sos) * 0.0
        self.weights = None
        self.fit_total = -10 ** 9                 # 마지막으로 맞춘 때
        self.fit_gain_db = None                   # 맞춘 구간 안에서 줄어든 dB (참고)
        self.fits = 0
        self.lock_total = None                    # 이번 동기가 시작된 때

    def _shift(self, arr, new, fill=None):
        m = len(new)
        if m >= self.keep:
            arr[:] = new[-self.keep:]
        else:
            arr[:-m] = arr[m:]
            arr[-m:] = new

    def push(self, block):
        """block: (채널, 샘플) -1 ~ 1. 새로 들어온 원본 프레임."""
        from scipy import signal
        x = np.concatenate([self.carry, np.asarray(block, dtype=np.float64) * 32768.0], axis=1)
        m = x.shape[1] // self.decim
        self.carry = x[:, m * self.decim:]
        if not m:
            return
        dec = x[:, :m * self.decim].reshape(x.shape[0], m, self.decim).mean(axis=2)   # 13 kHz (보드의 네 프레임 평균과 같다)
        trk, self.zi = signal.sosfilt(self.k.track_sos, dec[self.k.ref_ch], zi=self.zi)
        self._shift(self.mic, dec[self.k.mic_ch])
        self._shift(self.ref, dec[self.k.ref_ch])
        self._shift(self.trk, trk)
        prev_locked, prev_pos, prev_n = self.tracker.locked, self.tracker.pos_end, self.tracker.n_end
        self.total += m
        if self.total >= SEG:
            self.tracker.update(self.trk[-SEG:], self.total - 1)
        t = self.tracker
        new_pos = np.full(m, np.nan)
        if t.locked:
            n = np.arange(self.total - m, self.total, dtype=np.float64)
            if prev_locked and t.n_end > prev_n:
                # 지난번 자리와 이번 자리 사이를 곧게 잇는다 (휴대폰과 보드의 시계 차이를 따라간다)
                new_pos = prev_pos + (n - prev_n) * (t.pos_end - prev_pos) / (t.n_end - prev_n)
            else:
                new_pos = t.pos_end - (t.n_end - n)
                self.lock_total = self.total
                self.weights = None
                self.fit_total = -10 ** 9
            new_pos[(new_pos < 0) | (new_pos > self.k.n - 1)] = np.nan
        elif prev_locked:
            self.weights = None
        self._shift(self.pos, new_pos)
        anti = np.zeros(m)
        have = np.zeros(m, dtype=bool)
        if self.weights is not None and t.locked:
            ok = np.isfinite(new_pos)
            anti[ok] = self.k.anti(new_pos[ok], self.weights)
            have = ok
        self._shift(self.anti, anti)
        self._shift(self.have, have)
        if self.pc_fit and t.locked and self.total - self.fit_total >= FIT_EVERY_S * self.k.rate:
            self._fit()

    def _fit(self):
        """직전 FIT_S 초의 J2 낮은 대역에 표의 역위상을 맞춘다. 이 필터는 그 뒤에 들어오는 샘플에만 쓴다."""
        k = self.k
        n_fit, trim = int(FIT_S * k.rate), int(FIT_TRIM_S * k.rate)
        pad = int(0.25 * k.rate)
        sl = slice(self.keep - n_fit - trim, self.keep - trim)
        pos = self.pos[sl]
        if self.keep < n_fit + trim + pad or not np.all(np.isfinite(pos)):
            return                                               # 아직 2초가 이어지지 않았다
        low = k.lowband(self.mic[self.keep - n_fit - trim - pad:])[pad:pad + n_fit]
        a = k.taps(pos)
        a = a - a.mean(axis=0)
        y = -(low - low.mean())
        r = a.T @ a
        scale = float(np.trace(r)) / len(FIT_LAGS)
        if scale <= 0:
            return
        w = np.linalg.solve(r + FIT_RIDGE * scale * np.eye(len(FIT_LAGS)), a.T @ y)
        if not np.all(np.isfinite(w)):
            return
        before, after = float(np.mean(y ** 2)), float(np.mean((y - a @ w) ** 2))
        self.weights = w
        self.fit_total = self.total
        self.fits += 1
        self.fit_gain_db = 10 * math.log10(before / after) if before > 0 and after > 0 else None

    # ---- 화면에 쓸 것
    def view(self, seconds, edge=EDGE_S):
        """최근 seconds 초의 (시각 축(초, 끝이 -edge), 낮은 대역, 역위상, 합, 역위상이 있는 샘플)."""
        k = self.k
        n, e, pad = int(seconds * k.rate), int(edge * k.rate), int(0.25 * k.rate)
        if self.total < n + e + pad:
            return None
        low = k.lowband(self.mic[self.keep - n - e - pad:])[pad:pad + n]
        sl = slice(self.keep - n - e, self.keep - e)
        anti = np.where(self.have[sl], self.anti[sl], 0.0)
        t = (np.arange(n) - n) / k.rate - edge
        return t, low, anti, low + anti, self.have[sl].copy()

    def reduction_db(self):
        """최근 LEVEL_S 초에서 역위상을 더했을 때 낮은 대역이 줄어든 dB. 역위상이 있는 샘플이 모자라면 None."""
        got = self.view(LEVEL_S)
        if got is None:
            return None
        _, low, _, total, have = got
        if have.mean() < 0.9:
            return None
        before, after = float(np.mean(low[have] ** 2)), float(np.mean(total[have] ** 2))
        if before <= 0 or after <= 0:
            return None
        return 10 * math.log10(before / after), 10 * math.log10(before) - 90.3, 10 * math.log10(after) - 90.3

    def real_view(self, seconds, since=None, edge=EDGE_S):
        """통합 모드: 최근 seconds 초의 '지금 실제로 들어오는 소리' 와 '상쇄가 없을 때 들어왔을 소리' (LOW_HZ ~ cutoff).
        반환 (시각 축(초, 끝이 -edge), 지금, 상쇄가 없을 때, 쓸 수 있는 샘플, g, (줄어든 dB, 없을 때 dBFS, 지금 dBFS) 또는 None,
              (s4, p2) 또는 None).
          a2, a4 = band(대상 마이크), band(J4).  x2, x4 = band(평균 파형의 그 마이크를 PC 가 맞춘 재생 위치에서 읽은 것)
          g      = rms(a4) / rms(x4)                     (J4 가 평균 파형보다 얼마나 큰가. 쓸 수 있는 샘플에서만)
          rule "rest" (기본):  s4 = <a4, x4> / <x4, x4>,  p2 = <a2, x2> / <x2, x2>   (평균 파형과 닮은 몫의 크기)
              상쇄가 없을 때 = a2 + (s4 - p2)·x2 = s4·x2 + (a2 에서 평균 파형과 닮지 않은 나머지)
              줄어든 dB      = 10 log10( (s4²·Σx2² + Σa2² - p2²·Σx2²) / Σa2² )
          rule "level" (설계서 2판):  상쇄가 없을 때 = g·x2,  줄어든 dB = 20 log10( g·rms(x2) / rms(a2) )
        쓸 수 있는 샘플 = 재생 위치가 있는 샘플. since 를 주면 그 번호(total 기준) 뒤의 샘플만 (보드가 상쇄를 연 뒤).
        그런 샘플이 MIN_S 초가 안 되거나 g 가 G_LIMIT 밖이면 (rest 에서는 s4 가 0 아래여도) 값과 (s4, p2) 는 None 이고,
        상쇄가 없을 때는 x2 그대로다. 상쇄가 없는 구간을 따로 쓰지 않는다."""
        k = self.k
        if k.t_mic is None:
            return None
        n, e, pad = int(seconds * k.rate), int(edge * k.rate), int(0.25 * k.rate)
        if self.total < n + e + pad:
            return None
        got = self._real.get((seconds, edge))
        if got is None or got[0] != self.total:
            whole = slice(self.keep - n - e - pad, self.keep)
            cut = slice(pad, pad + n)
            pos = self.pos[whole]
            e2, ok = k.read(k.t_mic, pos)
            e4, _ = k.read(k.t_ref, pos)
            got = (self.total, k.band(self.mic[whole])[cut], k.band(self.ref[whole])[cut], k.band(e2)[cut],
                   k.band(e4)[cut], ok[cut])
            self._real[(seconds, edge)] = got
        _, actual, a4, x2, x4, ok = got
        have = ok.copy()
        if since is not None:
            skip = int(since) - (self.total - e - n)             # 창의 첫 샘플의 번호보다 since 가 얼마나 뒤인가
            if skip > 0:
                have[:min(skip, n)] = False
        t = (np.arange(n) - n) / k.rate - edge
        g, numbers, parts, expected = None, None, None, x2
        count = int(have.sum())
        if count >= MIN_S * k.rate:
            p2, q2 = float(np.sum(actual[have] ** 2)), float(np.sum(x2[have] ** 2))
            p4, q4 = float(np.sum(a4[have] ** 2)), float(np.sum(x4[have] ** 2))
            if p2 > 0 and q2 > 0 and p4 > 0 and q4 > 0:
                ratio = math.sqrt(p4 / q4)
                if G_LIMIT[0] <= ratio <= G_LIMIT[1]:
                    g = ratio
                    if self.rule == "level":
                        expected = x2 * g
                        numbers = (10 * math.log10(q2 / p2) + 20 * math.log10(g),
                                   10 * math.log10(q2 / count) + 20 * math.log10(g) - 90.3,
                                   10 * math.log10(p2 / count) - 90.3)
                    else:
                        c2, c4 = float(actual[have] @ x2[have]), float(a4[have] @ x4[have])
                        s4, b2 = c4 / q4, c2 / q2
                        if s4 > 0:                              # J4 가 평균 파형과 거꾸로면 (동기가 틀렸다) 값을 내지 않는다
                            full = s4 * s4 * q2 + max(p2 - c2 * c2 / q2, 0.0)
                            parts = (s4, b2)
                            expected = actual + (s4 - b2) * x2
                            numbers = (10 * math.log10(full / p2), 10 * math.log10(full / count) - 90.3,
                                       10 * math.log10(p2 / count) - 90.3)
        return t, actual, expected, have, g, numbers, parts

    def b_seconds(self):
        return (self.tracker.pos_end - self.k.origin) / self.k.rate if self.tracker.locked else None


class BoardFollower:
    """통합 모드: 보드가 보낸 글줄로 상태를 따라가고, Scope 의 실제 신호로 줄어든 dB 를 정한다 (Qt 를 쓰지 않는다).
    찾음 / 상쇄 / 물소리는 보드의 상태 줄에서만 온다. PC 의 동기(Scope.tracker)는 평균 파형을 지금 소리에 맞춰 놓는 데만
    쓰고 (다른 음원에도 잡힌다), 그 자리가 보드의 자리와 POS_AGREE_ROWS 넘게 다르면 값을 내지 않는다.
    K: known_link 모듈 (parse, KnownState)."""

    def __init__(self, K, scope, fs):
        self.K, self.scope, self.fs = K, scope, float(fs)
        self.reset(None)

    def reset(self, session):
        """보드를 새로 시작했다 (포트를 다시 열었다): 앞 세션의 상태는 버린다."""
        self.session = session
        self.state = self.K.KnownState()
        self.gate_ring = None                 # 보드가 상쇄를 연 프레임이 받은 스트림 샘플로는 몇 번인가
        self.gate_off_ring = None
        self.disagree_t = None
        self.locked = self.gate = self.masking = self.playing = False
        self.phase = "search"

    def feed(self, lines, session, now):
        """lines: MuxReader.lines 에서 꺼낸 (받은 시각, 글줄, 받은 샘플 수, 마지막 프레임의 이어 붙인 번호) 들.
        반환: 그 줄들로 생긴 사건 [(이름, 받은 시각)] (KnownState.feed 의 이름: lock unlock gate_on gate_off mask_on ...)."""
        if session != self.session:
            self.reset(session)
        state, events = self.state, []
        for t_line, text, total, no in lines:
            for name in state.feed(self.K.parse(text), t_line, total, no):
                if name == "gate_on":
                    off, new = self.gate_off_ring, state.gate_ring
                    brief = (self.gate_ring is not None and off is not None and new is not None
                             and new - off < GATE_GAP_S * self.fs)
                    if not brief:               # 잠깐 끊겼다 이어진 것이면 앞의 시작을 그대로 둔다
                        self.gate_ring = new
                elif name == "gate_off":
                    self.gate_off_ring = state.ring_rx
                events.append((name, t_line))
        fresh = state.fresh(now)                # 보드는 1초마다 상태 줄을 보낸다. 끊기면 '찾지 못함' 으로 본다
        self.locked = bool(fresh and state.lock)
        self.gate = bool(fresh and state.gate)
        self.masking = bool(fresh and state.mask_on)
        self.playing = self.gate or self.masking
        self.phase = state.phase() if fresh else "search"
        return events

    def measure(self, now, ring_end):
        """ring_end: Scope 에 넣은 데까지의 받은 샘플 수. PC 가 맞춘 재생 위치가 보드의 것과 맞으면 '상쇄가 없을 때 / 지금'
        (view = 최근 LEVEL_S, zoom = 최근 SHOW_ZOOM_S)을 내고, 보드가 상쇄를 내는 동안이면 줄어든 dB 도 낸다:
        number = (줄어든 dB, 없을 때 dBFS, 지금 dBFS). 상쇄를 연 뒤 GATE_SETTLE_S 가 지난 샘플만 센다."""
        out = dict(agree=False, view=None, zoom=None, number=None, g=None, since=None, parts=None)
        scope = self.scope
        if ring_end is None:
            return out
        tracker = scope.tracker
        r_new = ring_end - scope.carry.shape[1] - 1             # 가장 새 13 kHz 샘플이 끝나는 받은 샘플 번호
        board_pos = self.state.pos_at(r_new) if self.locked else None
        pc_pos = float(scope.pos[-1])
        agree = (board_pos is not None and tracker.locked and math.isfinite(pc_pos)
                 and abs(pc_pos - board_pos) <= POS_AGREE_ROWS)
        if board_pos is not None and tracker.locked and not agree:
            if self.disagree_t is None:
                self.disagree_t = now
            elif now - self.disagree_t >= POS_DISAGREE_S:       # PC 가 엉뚱한 자리를 잡고 있다: 풀고 다시 찾게 한다
                tracker.locked = False
                self.disagree_t = None
        else:
            self.disagree_t = None
        out["agree"] = agree
        if not agree:
            return out
        out["view"] = scope.real_view(LEVEL_S)
        out["zoom"] = scope.real_view(SHOW_ZOOM_S)
        if self.gate and self.gate_ring is not None:
            # 보드가 상쇄를 연 프레임의 13 kHz 샘플 번호. 그 프레임을 아직 받지 못했으면 total 보다 크다 (값이 나오지 않는다)
            n_gate = scope.total - (r_new - self.gate_ring) // scope.decim
            since = n_gate + int(GATE_SETTLE_S * scope.k.rate)
            got = scope.real_view(LEVEL_S, since=since)
            if got is not None and got[5] is not None:
                out.update(number=got[5], g=got[4], since=since, parts=got[6])
        return out


# ------------------------------------------------------------------ 받은 것을 남기기 (--record) 와 다시 보기 (--replay)
def replay_index(data):
    """기록의 바이트를 프레임 줄(12바이트 프레임이 이어진 곳)과 글줄로 가른다. 내용은 보지 않는다 (내줄 박자를 정하는 데만 쓴다).
    반환 (프레임 줄마다의 첫 바이트 자리, 그 줄의 첫 프레임 번호, 프레임 수, 온전한 데까지의 바이트 수, 글줄 수)."""
    a = np.frombuffer(data, dtype=np.uint8)
    n = len(a)
    starts, firsts = [], []
    i = frames = texts = 0
    while i < n:
        if a[i] == 0xA5:
            k = 0
            while True:                                         # 12바이트마다 A5 5A 가 이어지는 동안 (8192개씩 본다)
                m = min(8192, (n - i) // 12 - k)
                if m <= 0:
                    break
                head = a[i + 12 * k:i + 12 * (k + m)].reshape(m, 12)
                bad = np.flatnonzero((head[:, 0] != 0xA5) | (head[:, 1] != 0x5A))
                if len(bad):
                    k += int(bad[0])
                    break
                k += m
            if k:
                starts.append(i)
                firsts.append(frames)
                i += 12 * k
                frames += k
                continue
            if n - i < 12:
                break                                           # 끝이 잘린 프레임
        j = data.find(b"\n", i)
        if j < 0:
            break                                               # 끝이 잘린 글줄
        texts += 1
        i = j + 1
    return np.array(starts, dtype=np.int64), np.array(firsts, dtype=np.int64), frames, i, texts


class Replay:
    """--replay: 통합 모드에서 받아 둔 기록 하나 (raw.bin = 시작 명령 뒤에 보드가 보낸 바이트 그대로: 시작 명령의 답,
    상태 글줄, 12바이트 프레임). open() 이 내주는 ReplayPort 가 시리얼 포트 자리에 들어가므로, 받은 바이트는 보드에서
    받을 때와 같은 길(MuxReader -> BoardFollower -> 그림)을 지난다. fs: 스트림의 프레임 속도 (프레임/초)."""

    def __init__(self, path, fs):
        import mmap
        self.path, self.fs = path, float(fs)
        with open(path, "rb") as f:
            try:                                # 긴 기록(한 시간이면 1 GB)도 통째로 읽어 들이지 않는다
                self.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            except (ValueError, OSError):       # 빈 파일 등: 그냥 읽는다
                self.data = f.read()
        self.starts, self.firsts, self.frames, self.end, self.texts = replay_index(self.data)

    def offset(self, frames):
        """프레임 frames 개가 나갔을 때까지 내줄 바이트 수: 그다음 프레임의 첫 바이트 자리 (그 앞의 글줄까지 든다)."""
        if frames >= self.frames:
            return self.end
        r = int(np.searchsorted(self.firsts, frames, side="right")) - 1
        return int(self.starts[r]) + 12 * (int(frames) - int(self.firsts[r]))

    def head_lines(self):
        """첫 프레임 앞의 글줄들 (시작 명령의 답과 첫 상태 줄)."""
        return [raw.decode("ascii", "replace").strip() for raw in self.data[:self.offset(0)].split(b"\n") if raw.strip()]

    def open(self, timeout):
        return ReplayPort(self, timeout)


class ReplayPort:
    """--replay 에서 시리얼 포트 자리에 들어가는 것. 기록의 바이트를 실제 속도로 내준다: 프레임 k 는 시작 명령을 받고
    k / fs 초 뒤에 나오고, 글줄은 그 바로 뒤의 프레임과 같이 나온다 (보드도 글줄을 프레임 묶음보다 먼저 보낸다).
    받은 것(시작 명령)은 버린다: 어디에도 보내지 않는다. read 는 pyserial 처럼 n 바이트가 모이거나 timeout 이 지나면 돌아온다."""

    def __init__(self, record, timeout):
        self.record, self.timeout = record, float(timeout or 0.0)
        self.pos = 0
        self.t0 = None                # 시작 명령을 받은 때. 그 전에는 아무것도 내주지 않는다
        self.ended = False            # 기록을 끝까지 내줬다

    def set_buffer_size(self, rx_size=0, tx_size=0):
        pass

    def reset_input_buffer(self):
        pass

    def close(self):
        pass

    def write(self, data):
        if self.t0 is None:
            self.t0 = time.monotonic()
        return len(data)

    def _ready(self):
        if self.t0 is None:
            return 0
        return self.record.offset(int((time.monotonic() - self.t0) * self.record.fs)) - self.pos

    @property
    def in_waiting(self):
        return self._ready()

    def read(self, n=1):
        ready = self._ready()
        if ready < n:
            time.sleep(self.timeout)
            ready = self._ready()
        out = self.record.data[self.pos:self.pos + max(0, min(int(n), ready))]
        self.pos += len(out)
        if not out and self.t0 is not None and self.pos >= self.record.end:
            self.ended = True
        return out


def find_replay(path):
    """--replay 에 준 것(VIEW 폴더 또는 raw.bin) -> raw.bin 의 경로. 이름만 적으면 지금 폴더, 그다음 trial 폴더에서 찾는다."""
    if not os.path.exists(path) and not os.path.isabs(path) and os.path.exists(os.path.join(TRIAL, path)):
        path = os.path.join(TRIAL, path)
    if os.path.isdir(path):
        path = os.path.join(path, "raw.bin")
    return os.path.normpath(path)


class StreamRecord:
    """--record: 통합 모드에서 시작 명령 뒤에 보드가 보낸 바이트를 그대로 raw.bin 에, 글줄을 lines.txt 에 남긴다
    (lines.txt 의 한 줄 = '그 줄 앞에 받은 프레임 수<TAB>글줄'). 그 폴더를 --replay 에 주면 다시 볼 수 있다.
    받는 스레드는 큐에 넣기만 하고 파일에는 따로 도는 스레드가 쓴다 (디스크가 느려도 받는 쪽이 밀리지 않는다).
    포트를 다시 열 때마다(시작 명령을 보낼 때마다) 새 폴더에 남긴다. 있던 파일은 덮어쓰지 않는다.
    디스크 오류가 나도 화면은 그대로 돈다 (error 에 적고 그 뒤로는 남기지 않는다)."""

    def __init__(self, folder=None):
        self.given = folder           # 사용자가 준 폴더. 없으면 firmware_anc/trial/VIEW_<날짜_시각>
        self.folder = None            # 지금 (또는 마지막으로) 남기는 폴더
        self.active = False
        self.bytes = 0
        self.error = None
        self._q = self._thread = None

    def _pick(self):
        base = self.given or os.path.join(TRIAL, time.strftime("VIEW_%Y%m%d_%H%M%S"))
        base = os.path.normpath(os.path.abspath(base))
        folder, k = base, 1
        while os.path.exists(os.path.join(folder, "raw.bin")) or os.path.exists(os.path.join(folder, "lines.txt")):
            k += 1
            folder = f"{base}_{k}"
        return folder

    def begin(self):
        """새 세션: 폴더와 파일을 만든다. 이 뒤로 data / line 에 준 것이 그 파일에 간다."""
        import queue
        import threading
        self.end()
        try:
            folder = self._pick()
            os.makedirs(folder, exist_ok=True)
            raw = open(os.path.join(folder, "raw.bin"), "xb")
            try:
                log = open(os.path.join(folder, "lines.txt"), "x", encoding="utf-8")
            except OSError:
                raw.close()
                raise
        except OSError as e:
            self.error = f"{type(e).__name__}: {e}"
            print(f"[주의] 기록 파일을 만들지 못했습니다 ({self.error}). 화면은 그대로 돕니다.", flush=True)
            return
        self.folder, self.bytes, self.error = folder, 0, None
        self._q = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._run, args=(self._q, raw, log), daemon=True)
        self._thread.start()
        self.active = True
        print(f"[기록] 보드에서 받는 것을 남긴다: {folder}", flush=True)

    def data(self, chunk):
        if self.active:
            self._q.put(chunk)

    def line(self, frames, text):
        if self.active:
            self._q.put((int(frames), text))

    def _run(self, q, raw, log):
        flushed = time.monotonic()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                if isinstance(item, tuple):
                    log.write("%d\t%s\n" % item)
                else:
                    raw.write(item)
                    self.bytes += len(item)
                now = time.monotonic()
                if now - flushed >= 1.0:        # 프로그램이 죽어도 1초 전까지는 파일에 남는다
                    flushed = now
                    raw.flush()
                    log.flush()
        except Exception as e:                  # 디스크 오류로 시연 화면이 죽으면 안 된다
            self.error = f"{type(e).__name__}: {e}"
            self.active = False
            print(f"[주의] 기록을 쓰지 못했습니다 ({self.error}). 화면은 그대로 돕니다.", flush=True)
        finally:
            for f in (raw, log):
                try:
                    f.close()
                except Exception:
                    pass

    def end(self):
        """이 세션의 기록을 닫는다 (큐에 남은 것을 다 쓴 뒤에)."""
        if self._thread is None:
            return
        was = self.active
        self.active = False
        self._q.put(None)
        self._thread.join(timeout=5.0)
        self._q = self._thread = None
        if was:
            print(f"[기록] {self.folder} · raw.bin {self.bytes:,} 바이트", flush=True)


# ------------------------------------------------------------------ 보드에서 받기 (글줄 + 프레임이 한 통로)
def load_link():
    """통합 모드의 보드 준비와 글줄 읽기를 맡는 known_link 모듈 (firmware_anc/trial/host). 없으면 None.
    경로는 뒤에 붙인다: detector 에도 anc_link / known_source / mcu_sound 라는 이름의 (다른) 파일이 있고 그쪽이 먼저여야 한다."""
    path = os.path.normpath(LINK_DIR)
    if path not in sys.path:
        sys.path.append(path)
    try:
        import known_link
    except ImportError:
        return None
    return known_link


def mux_reader_class(L, K=None):
    """firmware_anc 의 화면용 스트림을 받는 Source. live_demo 를 늦게 불러오므로 클래스를 여기서 만든다.
    통로의 규칙: 12바이트 프레임(A5 5A, 일련번호, 4채널)이 이어지고, 프레임 묶음 사이에만 글줄이 낀다
    (글줄은 ASCII 이고 줄바꿈으로 끝난다). 경계에서 첫 바이트가 A5 면 프레임, 아니면 줄바꿈까지 글줄이다.
    K: known_link 모듈. setup 을 주는 모드(통합 모드, 물소리를 쓰는 --h7-mask)에서만 쓴다."""
    import collections
    import queue
    import re
    import threading

    class MuxReader(L.Source):
        kind = "serial"
        FRAME = 12
        LINE = re.compile(rb"(?:(?:SD1|DET|ACT|AUDIO_FAULT|METER|OK|ERR)(?: [ -~]*)?)?\r?")
        REPLY = re.compile(rb"(?:^|\n)((?:OK|ERR) [ -~]{1,40})\r?\n")
        REFUSED = {"ERR LV": "값이 범위 밖이다",
                   "ERR IDLE": "보드가 앞의 모드에서 나오지 않았다 (RESET 을 한 번 누른다)",
                   "ERR AUDIO": "보드 오디오 오류 (RESET 을 한 번 누른다)",
                   "ERR MODE": "보드에 ANC 발진기 설정이 남아 있다 (RESET 을 한 번 누른다)",
                   "ERR CMD": "이 명령이 없는 펌웨어다 (firmware_anc 를 새로 올린다)"}

        @staticmethod
        def _after(buf, off):
            """프레임 뒤에 오는 것. True = 다음 프레임의 머리 또는 온전한 글줄, False = 어긋났다, None = 아직 덜 왔다."""
            if len(buf) < off + 2:
                return None
            if buf[off] == 0xA5:
                return buf[off + 1] == 0x5A
            j = buf.find(b"\n", off)
            if j < 0:
                return None if len(buf) - off <= 2048 else False
            return MuxReader.LINE.fullmatch(bytes(buf[off:j])) is not None

        def __init__(self, port, nominal_fs, command, setup=None, first_status=None, replay=None, loop=False, record=None):
            """setup(ser, report, stopped) -> 보낼 명령: 포트를 열 때마다 명령 앞에 할 일 (보드 확인, 자료 / 물소리 전송).
                 report(stage, done, total) 로 진행을 알리고 stopped() 가 참이면 그만둔다. 없으면 command 를 그대로 보낸다.
            first_status(글줄): 시작 뒤 첫 SD1 줄을 받으면 한 번 부른다 (요청과 다르면 예외를 낸다).
            replay: Replay (--replay). 주면 포트를 열지 않고 그 기록을 실제 속도로 받는다 (X 도 보내지 않는다).
                 기록이 끝나면 ended 가 서고 받기를 끝낸다. loop 가 참이면 새 세션으로 처음부터 다시 받는다.
            record: StreamRecord (--record). 시작 명령 뒤에 받은 바이트와 글줄을 그대로 넘긴다."""
            super().__init__(L.NCH, nominal_fs, nominal_fs)
            self.port = port
            self.command = command              # 포트를 열 때마다 보낼 명령 (예: b"PV\n", b"LV 1000 0.0 20\n")
            self.setup = setup
            self.first_status = first_status
            self.replay, self.loop, self.record = replay, bool(loop), record
            self._rec = None                    # 이 세션에서 받은 것을 남기는 중이면 record
            self.n_open = 0
            self.corrupt = 0                    # 경계가 어긋나 다시 맞춘 횟수
            self.backlog_bytes = 0
            # (받은 시각, 글줄, 그때까지 받은 샘플 수 = ring.total, 마지막으로 받은 프레임의 이어 붙인 번호 또는 None)
            self.lines = collections.deque(maxlen=4000)
            self.stage = None                   # 준비 중이면 (화면에 적을 말, 한 것, 전체)
            self.fatal = None                   # 다시 해도 안 되는 거절: 적을 말. 이것이 서면 포트를 다시 열지 않는다
            self.session = 0                    # 시작 명령을 보낸 횟수
            self.no_last = None                 # 이 세션에서 마지막으로 받은 프레임의 이어 붙인 번호 (첫 프레임 전에는 None)
            self.rx_session = 0                 # 이 세션에서 받은 프레임 수
            self.t_command = None               # 이 세션의 시작 명령을 보낸 시각 (준비 중에는 None)
            self._first = False
            self._said = set()
            self._tx = queue.Queue()

        def describe(self):
            return f"시리얼 {self.port}"

        def send(self, data):
            self._tx.put(bytes(data))

        def close(self):
            """받는 스레드가 X 를 보내고 OK X 를 받은 뒤 포트를 닫을 때까지 기다린다 (스피커가 꺼진 뒤에 끝낸다)."""
            self.stop.set()
            if self._thread is not None and self._thread is not threading.current_thread():
                self._thread.join(timeout=CLOSE_JOIN_S)

        def _say(self, text, detail=""):
            """보드 준비 쪽(known_link, nature_clip)이 낸 말 -> 화면에 적을 말 (screen_words: 화면에 내지 않는 낱말을 바꾸거나
            줄인다). 그렇게 달라졌거나, 화면에 내지 않는 자세한 글(BoardRefused.detail)이 딸려 왔으면 본래의 말을 콘솔에 적는다
            (2초마다 다시 열므로 같은 말은 한 번만)."""
            shown = screen_words(text)
            raw = f"{text} · {detail}" if detail else text
            if (shown != text or detail) and raw not in self._said:
                self._said.add(raw)
                print(f"[보드] {raw}", flush=True)
            return shown

        def _setup_error(self, serial, e):
            """setup 을 쓰는 모드에서 화면에 적을 말. 예외의 이름이나 영어 문장은 콘솔에만 적는다."""
            if K is not None and isinstance(e, K.BoardRefused):
                return self._say(str(e), getattr(e, "detail", ""))
            port_error = getattr(serial, "SerialException", None)
            if isinstance(e, OSError) and e.errno is None and not (port_error and isinstance(e, port_error)):
                return self._say(str(e))        # 이 클래스나 보드 준비 쪽이 낸 말 (명령에 답이 없다 / 데이터가 없다 / 프레임이 없다)
            if isinstance(e, OSError):
                text = f"포트 {self.port} 를 열 수 없거나 연결이 끊겼다 (케이블과 포트 이름을 확인한다)"
            else:
                text = "프로그램 오류 (콘솔을 본다)"
            raw = f"{type(e).__name__}: {e}"
            if raw not in self._said:           # 2초마다 다시 열므로 같은 말은 한 번만 적는다
                self._said.add(raw)
                print(f"[시리얼] {raw}", flush=True)
            return text

        def run(self):
            serial = None
            if self.replay is None:
                import serial
            sys.setswitchinterval(min(sys.getswitchinterval(), 0.001))
            while not self.stop.is_set():
                try:
                    self._session(serial)
                    if self.replay is not None:
                        if self.ended:
                            break               # 기록이 끝났다: 화면은 마지막 그림을 그대로 둔다
                        continue                # --loop: 기다리지 않고 처음부터 다시 받는다 (닫는 중이면 여기서 끝난다)
                except Exception as e:          # 포트 없음 / 뽑힘 / 읽기 오류: 표시만 하고 다시 연다
                    if self.setup is None:
                        self.error = f"{type(e).__name__}: {e}"
                    elif K is not None and isinstance(e, K.Stopped):
                        break                   # 닫는 중이다
                    elif K is not None and isinstance(e, K.BoardRefused) and e.fatal:
                        # 다른 펌웨어, 예전 펌웨어, 맞지 않는 자료: 다시 해도 같다
                        self.fatal = self._say(str(e), getattr(e, "detail", ""))
                        self.connected = False
                        self.stage = None
                        break
                    else:
                        self.error = self._setup_error(serial, e)
                self.connected = False
                self.stage = None
                if self.stop.wait(L.REOPEN_S):
                    break

        def _line(self, now, text):
            self.lines.append((now, text, self.ring.total, self.no_last))
            if self._rec is not None:
                self._rec.line(self.rx_session, text)
            if self._first and text.startswith("SD1 "):
                self._first = False
                if self.first_status is not None:
                    self.first_status(text)

        @staticmethod
        def _sync(b):
            n = MuxReader.FRAME
            for i in range(0, max(0, len(b) - n * 3)):
                if (b[i] == 0xA5 and b[i + 1] == 0x5A and b[i + n] == 0xA5 and b[i + n + 1] == 0x5A
                        and b[i + 2 * n] == 0xA5 and b[i + 2 * n + 1] == 0x5A):
                    return i
            return -1

        def _session(self, serial):
            replay = self.replay is not None     # 기록을 다시 본다: 포트 대신 ReplayPort. 보드에는 아무것도 가지 않는다
            ser = (self.replay.open(L.READ_TIMEOUT_S) if replay else
                   serial.Serial(self.port, 2000000, timeout=L.READ_TIMEOUT_S, write_timeout=1.0))
            rec = None
            try:
                try:
                    ser.set_buffer_size(rx_size=L.RX_BUFFER_BYTES)
                except Exception:
                    pass
                self.no_last, self.rx_session, self.t_command, self._first = None, 0, None, False
                if not replay:
                    if self.stop.wait(0.3):
                        return
                    ser.write(b"X\n")            # 하던 일을 멈추고 대기 상태로 (그 뒤의 답과 남은 바이트는 버린다)
                    if self.stop.wait(0.5):
                        return                   # 닫는 중: 명령은 보내지 않는다 (finally 가 X 를 보낸다)
                    ser.reset_input_buffer()
                command = self.command
                if self.setup is not None:
                    # 명령 앞의 준비 (통합 모드: 보드 확인 -> 설정 -> 자료 -> 물소리, 15초쯤). 그동안 화면은 진행을 보인다
                    labels = getattr(K, "STAGE_LABEL", {})

                    def report(stage, done, total):
                        self.stage = (labels.get(stage, "보드 준비 중"), int(done), int(total))

                    report("board", 0, 1)
                    self.connected = True
                    command = self.setup(ser, report, self.stop.is_set)
                    self.lines.clear()           # 앞 세션의 글줄이 남아 있으면 버린다 (새 세션의 상태에 섞이지 않게)
                    self.error = None
                if self.record is not None:
                    self.record.begin()          # 시작 명령 뒤에 받는 바이트부터 남긴다 (실패해도 예외를 내지 않는다)
                    rec = self._rec = self.record
                ser.write(command)
                self.t_command = time.monotonic()
                self._first = True
                self.session += 1
                self.n_open += 1
                self.connected = True
                self.stage = None
                reply = None                     # 명령에 대한 보드의 답 (프레임보다 먼저 온다)
                name = command.split()[0].decode("ascii", "replace")
                self.rate = ("measuring", None, None)
                meter = L.RateMeter()
                buf = bytearray()
                prev = None
                synced = False
                t_data = t_frame = time.monotonic()
                n = self.FRAME
                while not self.stop.is_set():
                    try:
                        waiting = int(ser.in_waiting)
                    except Exception:
                        waiting = 0
                    self.backlog_bytes = waiting
                    c = ser.read(max(L.READ_MIN_BYTES, min(waiting, L.RX_BUFFER_BYTES)))
                    now = time.monotonic()
                    while True:
                        try:
                            ser.write(self._tx.get_nowait())
                        except queue.Empty:
                            break
                    if c:
                        buf.extend(c)
                        t_data = now
                        if rec is not None:
                            rec.data(c)
                    elif replay and ser.ended:
                        self.ended = not self.loop       # 기록이 끝났다 (connected 는 그대로 둔다: 화면이 마지막 그림에 머문다)
                        return
                    elif now - t_data > L.REOPEN_S:
                        if not synced:
                            raise IOError(f"보드가 {name} 에 답하지 않는다 (firmware_anc 의 {name} 가 있는 빌드인지, 포트가 맞는지 확인)")
                        raise IOError(f"{L.REOPEN_S:g}초 동안 데이터가 오지 않았습니다")
                    if now - t_frame > L.NO_FRAME_S:
                        raise IOError("데이터는 오는데 프레임이 없습니다 (화면용 스트림 명령이 있는 firmware_anc 빌드인지 확인)")
                    while True:
                        if not synced:
                            i = self._sync(buf)
                            if reply is None:
                                m = self.REPLY.search(bytes(buf[:i] if i >= 0 else buf[:4096]))
                                if m:
                                    reply = m.group(1).decode("ascii")
                                    if reply.startswith("ERR"):
                                        if self.setup is not None and K is not None:
                                            text, fatal = K.describe_refusal(reply)
                                            raise K.BoardRefused(text, reply, fatal)
                                        raise IOError(f"보드가 {name} 를 거절했다: {reply} · "
                                                      + self.REFUSED.get(reply, "보드의 RESET 을 한 번 누른다"))
                            if i < 0:
                                if len(buf) > (1 << 16):
                                    del buf[:len(buf) - n * 4]
                                break
                            # 프레임 앞에 온 글줄도 넘긴다 (시작 명령의 답 바로 뒤에 보드가 첫 상태 줄을 보낸다)
                            for raw in bytes(buf[:i]).split(b"\n")[:-1]:
                                if raw.strip() and self.LINE.fullmatch(raw):
                                    self._line(now, raw.decode("ascii").strip())
                            del buf[:i]
                            synced = True
                            self.error = None
                        if len(buf) < 2:
                            break
                        if buf[0] != 0xA5:
                            j = buf.find(b"\n")
                            if j < 0:
                                if len(buf) > 2048:                 # 줄바꿈 없는 긴 덩어리: 경계를 놓쳤다
                                    self.corrupt += 1
                                    synced = False
                                    del buf[:1]
                                    continue
                                break
                            raw = bytes(buf[:j])
                            del buf[:j + 1]
                            text = raw.decode("ascii", "replace").strip()
                            if text and text.isascii() and text.isprintable():
                                self._line(now, text)
                            elif text:
                                self.corrupt += 1
                                synced = False
                            continue
                        k = len(buf) // n
                        if k == 0:
                            break
                        b = np.frombuffer(bytes(buf[:k * n]), dtype=np.uint8).reshape(-1, n)
                        ok = (b[:, 0] == 0xA5) & (b[:, 1] == 0x5A)
                        good = k if ok.all() else int(np.argmin(ok))
                        if good == 0:                               # A5 로 시작했지만 프레임이 아니다
                            self.corrupt += 1
                            synced = False
                            del buf[:1]
                            continue
                        # 마지막 프레임은 그 뒤가 다음 프레임의 머리이거나 온전한 글줄일 때만 받는다 (live_demo.Reader 와 같은
                        # 까닭: 바이트가 빠지면 잘린 프레임이 자기 머리는 멀쩡한 채 뒤 프레임의 앞부분으로 채워진다)
                        after = self._after(buf, good * n)
                        take = good if after else good - 1
                        if take > 0:
                            a = b[:take]
                            seq = a[:, 2].astype(np.int32) | (a[:, 3].astype(np.int32) << 8)
                            gone = 0
                            if prev is not None:
                                d = (np.diff(np.r_[prev, seq]) - 1) & 0xFFFF
                                gone = int(d[d != 0].sum())
                                self.lost += gone
                                # 이어 붙인 번호: 앞 프레임과의 seq 차이(16비트)만큼 는다 (놓친 프레임도 센다)
                                no_last = self.no_last + int((np.diff(np.r_[prev, seq]) & 0xFFFF).sum())
                            else:
                                no_last = int(seq[0]) + int((np.diff(seq) & 0xFFFF).sum())
                            prev = int(seq[-1])
                            pcm = a[:, 4:].copy().view("<i2").reshape(-1, L.NCH)
                            self.ring.push(pcm.astype(np.float32) / 32768.0)
                            self.no_last = no_last
                            self.rx += take
                            self.rx_session += take
                            t_frame = now
                            r = meter.add(now, take + gone)
                            if r is not None:
                                self.rate_latest = r
                                if self.rate[0] in ("measuring", "bad"):
                                    status, fs_eff = L.judge_rate(r, self.nominal_fs)
                                    self.rate = (status, fs_eff, r)
                        if after is None:                           # 뒤가 덜 왔다: 마지막 프레임은 남겨 두고 더 받는다
                            del buf[:take * n]
                            break
                        if not after:                               # 어긋났다: 마지막 프레임을 버리고 머리를 다시 찾는다
                            self.corrupt += 1
                            synced = False
                            del buf[:take * n + 2]
                            continue
                        del buf[:good * n]
            finally:
                self._rec = None
                if not replay:
                    self.connected = False
                    try:
                        ser.write(b"X\n")        # 끝낼 때 보드를 대기 상태로 돌려놓는다 (스피커도 멈춘다)
                        # 보드가 'OK X' 로 답할 때까지 기다린 뒤에 닫는다. LV 에서는 보드가 판정 계산(약 0.3초)을
                        # 마친 뒤에야 X 를 읽는다: 그 전에 닫으면 스트림 도중에 끊긴 것이 된다.
                        tail, t_stop = b"", time.monotonic()
                        while time.monotonic() - t_stop < 1.5:
                            tail = (tail + ser.read(65536))[-16:]
                            if b"OK X" in tail:
                                break
                    except Exception:
                        pass
                try:
                    ser.close()
                except Exception:
                    pass
                if rec is not None:
                    rec.end()                    # X 를 보내고 포트를 닫은 뒤에: 큐에 남은 것을 다 쓰고 파일을 닫는다

    return MuxReader


# ------------------------------------------------------------------ 그래프 화면
# 한 축에 겹쳐 그리는 선은 서로 멀리 떨어진 색으로: 수음 = 하늘색, 역위상 = 분홍, 더한 뒤 = 노랑.
# 초록 / 빨강은 소리 자리 점(소변 / 기타 소음)에만 쓴다.
COLORS = dict(bg="#0d1014", panel="#1d2129", line="#5c6470", text="#f2f4f7", dim="#c3cad3",
              mic="#35c9ff", low="#35c9ff", anti="#ff4fd8", total="#ffe94d",
              urine="#2fe36b", other="#ff4040", unknown="#f2f4f7",
              wait="#3a4049", ok="#1e5aa8", lost="#b23b3b", dead="#6b7480", hot="#ffffff")


def envelope(y, bins):
    """긴 파형을 화면 폭에 맞게: 구간마다 최솟값 / 최댓값을 번갈아 둔다."""
    n = len(y) // bins * bins
    if n == 0:
        return np.arange(len(y)), y
    z = y[len(y) - n:].reshape(bins, -1)
    out = np.empty(2 * bins)
    out[0::2], out[1::2] = z.min(axis=1), z.max(axis=1)
    idx = np.repeat(np.arange(bins), 2) * (n // bins) + (len(y) - n)
    return idx, out


def spectrum_db(x, rate, seg=4096):
    """평균 스펙트럼 (dBFS / 칸). x 는 원본 값 단위."""
    n = (len(x) - seg) // (seg // 2) + 1
    if n < 1:
        return None, None
    win = np.hanning(seg)
    acc = np.zeros(seg // 2 + 1)
    for i in range(n):
        s = x[i * seg // 2:i * seg // 2 + seg]
        acc += np.abs(np.fft.rfft((s - s.mean()) * win)) ** 2
    amp = np.sqrt(acc / n) / (win.sum() / 2) / 32768.0
    return np.fft.rfftfreq(seg, 1.0 / rate), 20 * np.log10(amp + 1e-12)


def spectrum_pair(x, y, rate, seg=4096, smooth=9):
    """x, y 의 평균 스펙트럼과 둘 사이의 교차 스펙트럼 (칸마다, smooth 칸 폭으로 고르게 한 것).
    반환 (f, Sxx, Syy, Sxy) 또는 (None, None, None, None). 크기의 단위는 견주는 데만 쓴다 (비율만 뜻이 있다)."""
    n = (len(x) - seg) // (seg // 2) + 1
    if n < 1:
        return None, None, None, None
    win = np.hanning(seg)
    sxx, syy, sxy = np.zeros(seg // 2 + 1), np.zeros(seg // 2 + 1), np.zeros(seg // 2 + 1, dtype=complex)
    for i in range(n):
        a = x[i * seg // 2:i * seg // 2 + seg]
        b = y[i * seg // 2:i * seg // 2 + seg]
        fa, fb = np.fft.rfft((a - a.mean()) * win), np.fft.rfft((b - b.mean()) * win)
        sxx += np.abs(fa) ** 2
        syy += np.abs(fb) ** 2
        sxy += fb * np.conj(fa)
    box = np.ones(smooth) / smooth
    return (np.fft.rfftfreq(seg, 1.0 / rate), np.convolve(sxx, box, mode="same"), np.convolve(syy, box, mode="same"),
            np.convolve(sxy, box, mode="same"))


def run_gui(a, src, scope, arr, engine=None, hidden=False, link=None, plan=None, watch=None):
    """그래프 화면. 돌려주는 값: 0 정상, 2 화면을 띄우지 못했다. hidden 은 시험용 (창을 화면에 내놓지 않는다).
    engine: runtime.DecisionEngine (소변 판정. 없으면 소리 자리 점을 흰색으로 둔다).
    link, plan: 통합 모드일 때 known_link 모듈과 그 load_plan 의 결과. 주면 상태 / 줄어든 dB / 점의 색을 보드가 보낸
    글줄에서 정한다 (src 는 setup 을 준 MuxReader). watch: 시험용. 한 번 그릴 때마다 안의 값들을 넘겨받는다."""
    try:
        import pyqtgraph as pg
        from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
        import live_demo as L
        import array_check as A
    except ImportError as e:
        print(f"그래프 화면에 필요한 패키지가 없습니다 ({e}).  {PIP_HINT}")
        return 2

    K = link
    integrated = K is not None and plan is not None
    # 그래프 3개짜리 화면 (--simple, 2026-11-30): ① 수음 파형 ② 수음과 역위상 ③ 주파수별 변화. 글도 줄인다. 통합 모드에서만
    simple = integrated and bool(getattr(a, "simple", False))
    # 소변음이 끝난 뒤 마스킹 음을 더 내는 시간 (그동안의 소리로 마스킹 음의 크기를 잰다: draw_change)
    tail_s = float(getattr(plan, "tail_ms", 1500) or 1500) / 1000.0 if integrated else 1.5
    known = scope.k
    rate = known.rate
    fs = scope.fs
    mics = np.asarray(arr["mics"], dtype=float)
    srp = L.SrpMap(mics, fs, z=float(arr["zone"]["center"][2]))
    pol = arr["polarity"]
    mic_no, ref_no = known.mic_ch + 1, known.ref_ch + 1
    # 통합 모드에서 스피커가 700 Hz 위로 내는 것의 이름 (화면에 적는 말)
    masker = ("물소리" if getattr(plan, "clip", None) is not None else "마스킹 잡음") if integrated else ""

    pg.setConfigOptions(antialias=True, background=COLORS["bg"], foreground=COLORS["dim"])
    app = pg.mkQApp("매너 변기 시연" if integrated else "매너 변기 시연 파형")
    scr = app.primaryScreen().availableGeometry() if app.primaryScreen() else None
    sw, sh = (scr.width(), scr.height()) if scr else (1280, 720)
    W, H = min(1600, int(0.96 * sw)), min(940, int(0.92 * sh))
    if a.window:
        W, H = a.window
    pt = max(9, min(15, round(min(H / 64, W / 104))))
    family = "Malgun Gothic" if sys.platform == "win32" else app.font().family()

    def font(scale=1.0, bold=False):
        f = QtGui.QFont(family)
        f.setPointSizeF(pt * scale)
        f.setBold(bold)
        return f

    app.setFont(font())

    def label(text="", scale=1.0, bold=False, color="text", wrap=False):
        w = QtWidgets.QLabel(text)
        w.setTextFormat(QtCore.Qt.PlainText)
        w.setFont(font(scale, bold))
        w.setStyleSheet(f"color:{COLORS[color]};")
        w.setWordWrap(wrap)
        w.setMinimumWidth(10)
        return w

    root = QtWidgets.QWidget()
    root.setWindowTitle("매너 변기 · 수음 파형과 저역 상쇄, 소리 자리" if integrated
                        else "매너 변기 · 수음 파형과 저역 역위상, 소리 자리")
    root.setStyleSheet(f"background:{COLORS['bg']}; color:{COLORS['text']};")
    grid = QtWidgets.QGridLayout(root)
    grid.setContentsMargins(14, 10, 14, 8)
    grid.setHorizontalSpacing(14)
    grid.setVerticalSpacing(6)
    top = QtWidgets.QHBoxLayout()
    top.setSpacing(14)
    if integrated:
        top.addWidget(label("매너 변기 · 수음 파형과 저역 상쇄", 1.3, True))
        if not simple:
            top.addWidget(label(f"대상 마이크 J{mic_no} · 소변음은 J{ref_no} 로 찾는다 · {known.cutoff:g} Hz 아래는 상쇄, "
                                f"그 위는 {masker}", 0.9, False, "dim"))
    else:
        top.addWidget(label("매너 변기 · 수음 파형과 저역 역위상", 1.3, True))
        top.addWidget(label(f"대상 마이크 J{known.mic_ch + 1} · 소변음은 J{known.ref_ch + 1} 로 찾는다 · {known.cutoff:g} Hz 아래",
                            0.9, False, "dim"))
    top.addStretch(1)
    link = label("", 1.0, True)
    link.setVisible(not simple)             # --simple: 오른쪽 위의 입력원('● 시리얼 COM6')을 내지 않는다
    top.addWidget(link)
    grid.addLayout(top, 0, 0, 1, 2)

    plots = pg.GraphicsLayoutWidget()
    plots.ci.layout.setContentsMargins(0, 0, 0, 0)
    plots.ci.layout.setSpacing(4)

    def make(row, col, title, colspan=1):
        p = plots.addPlot(row=row, col=col, colspan=colspan)
        p.setMouseEnabled(False, False)
        p.setMenuEnabled(False)
        p.hideButtons()
        p.disableAutoRange()
        p.showGrid(x=True, y=True, alpha=0.12)
        p.setTitle(title, color=COLORS["text"], size=f"{pt * 0.95:.1f}pt")
        for ax in ("left", "bottom"):
            p.getAxis(ax).setStyle(tickFont=font(0.8))
            p.getAxis(ax).setTextPen(COLORS["dim"])
        p.getAxis("left").setWidth(int(pt * 5.2))
        return p

    p_wave = make(0, 0, "① 수음 파형" if simple else
                  f"① 수음 파형 (J{known.mic_ch + 1}, 전 대역) · 최근 {SHOW_WAVE_S:g}초", 2)
    if simple:
        def ghost():
            """화면에 올리지 않는 그림: 지금까지의 ③ ⑤ 를 다루는 코드가 그대로 돌게 자리만 둔다."""
            p = pg.PlotItem()
            p.disableAutoRange()
            return p

        p_pair = make(1, 0, f"② 수음과 역위상 · {LOW_HZ:g}~{known.cutoff:g} Hz", 2)
        p_spec = make(2, 0, "③ 주파수별 변화 (dB)", 2)
        p_zoom, p_level = ghost(), ghost()
        for p in (p_pair, p_spec):                  # 범례: 제목 줄의 오른쪽 끝에 둔다 (선을 가리지 않게)
            legend = p.addLegend(colCount=2, horSpacing=14, labelTextSize=f"{pt * 0.9:.1f}pt",
                                 labelTextColor=COLORS["text"], brush=pg.mkBrush(0, 0, 0, 0), pen=pg.mkPen(None))
            legend.setParentItem(p)
            legend.anchor((1, 0), (1, 0), offset=(-2, -6))
    elif integrated:
        # 분홍 = 상쇄가 없을 때 들어왔을 소리, 노랑 = 지금 실제로 들어오는 소리 (둘 다 실제 신호에서 구한다)
        p_pair = make(1, 0, f"② {LOW_HZ:g}~{known.cutoff:g} Hz: 상쇄가 없을 때(분홍)와 지금 들어오는 소리(노랑)"
                            f" · 최근 {1000 * SHOW_ZOOM_S:.0f} ms", 2)
        p_zoom = make(2, 0, f"③ 같은 두 소리의 크기 · 최근 {LEVEL_S:g}초", 2)
        p_spec = make(3, 0, "주파수별로 줄어든 크기 (dB, 최근 2초)")
        p_level = make(3, 1, f"{LOW_HZ:g}~{known.cutoff:g} Hz 의 크기 (dBFS): 상쇄가 없을 때(분홍) / 지금(노랑)")
    else:
        p_pair = make(1, 0, f"② {known.cutoff:g} Hz 아래만: 수음(하늘색)과 역위상(분홍)"
                            f" · 최근 {1000 * SHOW_ZOOM_S:.0f} ms", 2)
        p_zoom = make(2, 0, "③ 둘을 더한 뒤(노랑, 계산) · 하늘색은 더하기 전", 2)
        p_spec = make(3, 0, "주파수별로 줄어든 크기 (dB, 최근 2초)")
        p_level = make(3, 1, f"{known.cutoff:g} Hz 아래의 크기 (dBFS): 더하기 전(하늘색) / 더한 뒤(노랑)")
    for row, weight in enumerate((4, 6, 6) if simple else (5, 6, 6, 5)):
        plots.ci.layout.setRowStretchFactor(row, weight)
    p_wave.setXRange(-SHOW_WAVE_S, 0, padding=0)
    if integrated:
        p_pair.setXRange(-1000 * (SHOW_ZOOM_S + EDGE_S), -1000 * EDGE_S, padding=0)
        p_pair.setLabel("bottom", "ms" if simple else "ms (오른쪽 끝이 지금)")
        p_pair.getAxis("bottom").label.setFont(font(0.8))
        p_zoom.setXRange(-(LEVEL_S + EDGE_S), -EDGE_S, padding=0)
        p_zoom.setLabel("bottom", "초 (오른쪽 끝이 지금)")
        # 줄어든 크기는 상쇄하는 대역까지만 그린다: 그 위에서는 '지금' 에 물소리가 들어 있어 (B 보다 크게 낸다) 뜻이 없다
        if simple:
            p_spec.setXRange(SPEC_LO - 10, SPEC_HI + 10, padding=0)
        else:
            p_spec.setXRange(50, known.cutoff + 50, padding=0)
    else:
        for p in (p_pair, p_zoom):
            p.setXRange(-1000 * (SHOW_ZOOM_S + EDGE_S), -1000 * EDGE_S, padding=0)
        p_pair.getAxis("bottom").setStyle(showValues=False)
        p_zoom.setLabel("bottom", "ms (오른쪽 끝이 지금)")
        p_spec.setXRange(60, min(1000, max(700, 2 * known.cutoff)), padding=0)
    p_spec.setYRange(-3, 9, padding=0)
    p_spec.setLabel("bottom", "Hz")
    p_level.setXRange(-30, 0, padding=0)
    p_level.setYRange(-90, -50, padding=0)
    p_level.setLabel("bottom", "초 (오른쪽 끝이 지금)")
    for p in (p_zoom, p_spec, p_level):
        p.getAxis("bottom").label.setFont(font(0.8))

    def curve(p, color, width=1.5, dash=False, name=None, fast=False):
        pen = pg.mkPen(COLORS[color], width=width, style=QtCore.Qt.DashLine if dash else QtCore.Qt.SolidLine)
        c = pg.PlotCurveItem(pen=pen, connect="finite", name=name)
        if fast and hasattr(c, "setSegmentedLineMode"):
            # 굵은 선(1 px 초과)을 한 줄로 이어 그리면 이 화면에서 선 하나에 50 ms 가 든다 (1562점, 2 px). 토막으로
            # 나눠 그리면 같은 모양에 7 ms 다 (2026-11-24 에 재 봄)
            c.setSegmentedLineMode("on")
        p.addItem(c)
        return c

    c_wave = curve(p_wave, "mic", 1.0)
    if simple:
        c_act = curve(p_pair, "mic", 2.0, name="수음", fast=True)        # 역위상이 더해지기 전의 소리
        c_exp = curve(p_pair, "anti", 2.0, name="역위상", fast=True)     # 스피커가 이 마이크에 더한 몫 (어림)
    elif integrated:
        c_exp = curve(p_pair, "anti", 2.0, fast=True)
        c_act = curve(p_pair, "total", 2.0, fast=True)
    if integrated:
        # 2초의 크기(구간마다 최소 / 최대를 오가는 선)는 1 px 로 그린다: 굵게 그리면 선 하나에 0.4초가 든다
        e_exp = curve(p_zoom, "anti", 1.0)          # 분홍을 먼저 (아래에) 그리고 노랑을 그 위에
        e_act = curve(p_zoom, "total", 1.0)
    else:
        c_low = curve(p_pair, "low", 2.0)
        c_anti = curve(p_pair, "anti", 2.0)
        c_ghost = curve(p_zoom, "low", 1.4)
        c_sum = curve(p_zoom, "total", 3.0)
    spec_tags = []
    if simple:
        # ③ 주파수별 변화: 0 dB 를 가운데 두고 아래로 감소(하늘색), 위로 증가(노랑). 두 선과 0 사이를 칠한다
        p_spec.addItem(pg.LinearRegionItem([LOW_HZ, known.cutoff], movable=False,
                                           brush=pg.mkBrush(53, 201, 255, 22), pen=pg.mkPen(None)))
        tag = pg.TextItem("상쇄 대역", color=COLORS["dim"], anchor=(0.5, 0))
        tag.setFont(font(0.85))
        p_spec.addItem(tag)
        spec_tags.append((tag, 0.5 * (LOW_HZ + known.cutoff)))
        spec_zero = pg.PlotCurveItem(pen=pg.mkPen(COLORS["dim"], width=1))       # 0 dB 의 선 (증가의 칠이 닿는 곳)
        spec_zero_in = pg.PlotCurveItem(pen=pg.mkPen(None))                       # 감소의 칠이 닿는 0 dB (상쇄 대역 안에서만)
        p_spec.addItem(spec_zero)
        p_spec.addItem(spec_zero_in)
        s_ref = curve(p_spec, "mic", 2.6, name="감소 (상쇄)")
        s_sum = curve(p_spec, "total", 2.6, name="증가 (마스킹 음)")
        p_spec.addItem(pg.FillBetweenItem(s_ref, spec_zero_in, brush=pg.mkBrush(53, 201, 255, 95)))
        p_spec.addItem(pg.FillBetweenItem(s_sum, spec_zero, brush=pg.mkBrush(255, 233, 77, 80)))
    else:
        p_spec.addItem(pg.LinearRegionItem([LOW_HZ if integrated else 60, known.cutoff], movable=False,
                                           brush=pg.mkBrush(255, 233, 77, 34), pen=pg.mkPen(None)))
        p_spec.addItem(pg.InfiniteLine(0, angle=0, pen=pg.mkPen(COLORS["dim"], width=1)))
        s_sum = curve(p_spec, "total", 2.6, fast=integrated)
    l_low = curve(p_level, "anti" if integrated else "low", 2.2, fast=integrated)
    l_sum = curve(p_level, "total", 2.8, fast=integrated)
    grid.addWidget(plots, 1, 0)

    # ---- 오른쪽: 상태와 부스 그림
    side = QtWidgets.QVBoxLayout()
    side.setSpacing(6)
    big = label("", 1.9, True)
    big.setAlignment(QtCore.Qt.AlignCenter)
    big.setFixedHeight(int(pt * 5.6))
    small = label("", 1.0, False, "text", True)
    small.setAlignment(QtCore.Qt.AlignCenter)
    small.setMinimumHeight(int(pt * 3.6))
    side.addWidget(big)
    side.addWidget(small)
    # 보드가 판정하는 모드(--h7-mask): 보드가 보낸 판정 글줄을 여기에 그대로 옮긴다
    h7 = None
    h7_label = label("", 1.15, True)
    h7_label.setAlignment(QtCore.Qt.AlignCenter)
    h7_label.setFixedHeight(int(pt * 3.0))
    h7_seconds = float(round(getattr(a, "h7_mask", 0) or 0))       # 보드에 보낸 값과 같게 (main 의 round)
    h7_clip = bool(h7_seconds) and not getattr(a, "mask_noise", True)     # 물소리를 청한 --h7-mask 인가
    # 스피커 켜기 / 끄기 (통합 모드, 보드가 붙어 있을 때만): 시연에서 처리 전과 후를 견줘 들려준다
    speaker = dict(want=not getattr(a, "speaker_off", False), board=None, session=None, sent_t=0.0, missing=False)
    speaker_button = None
    if integrated and getattr(src, "replay", None) is None and hasattr(src, "send"):
        speaker_button = QtWidgets.QPushButton()
        speaker_button.setFont(font(1.1, True))
        speaker_button.setFixedHeight(int(pt * 3.4))
        speaker_button.setFocusPolicy(QtCore.Qt.NoFocus)        # 스페이스 / 엔터가 단추로 가지 않게 (단축키만 쓴다)
        speaker_button.setCursor(QtCore.Qt.PointingHandCursor)
        side.addWidget(speaker_button)
    if integrated:
        side.addWidget(h7_label)            # 통합 모드: 보드의 상태 줄 (B 찾음 / 상쇄 중 / 물소리)
    elif h7_seconds:
        import demo_view
        h7 = demo_view.BoardState(60.0, live=False)
        side.addWidget(h7_label)
    V = 0.88
    pm = pg.PlotWidget()
    pm.setAspectLocked(True)
    pm.setMouseEnabled(False, False)
    pm.setMenuEnabled(False)
    pm.hideButtons()
    pm.hideAxis("left")
    pm.hideAxis("bottom")
    pm.setXRange(-V, V, padding=0)
    pm.setYRange(-V, V, padding=0)
    order = np.argsort(np.arctan2(mics[:, 1], mics[:, 0]))
    ring_xy = mics[np.r_[order, order[0]], :2]
    pm.addItem(pg.PlotCurveItem(ring_xy[:, 0], ring_xy[:, 1], pen=pg.mkPen(COLORS["line"], width=2)))
    seat_xy = arr["zone"]["center"][:2]
    seat = QtWidgets.QGraphicsEllipseItem(seat_xy[0] - 0.17, seat_xy[1] - 0.21, 0.34, 0.42)
    seat.setPen(pg.mkPen(COLORS["line"], width=1, style=QtCore.Qt.DotLine))
    pm.addItem(seat)

    def map_text(text, x, y, color="dim", scale=0.9, anchor=(0.5, 0.5)):
        item = pg.TextItem(text, color=COLORS[color], anchor=anchor)
        item.setFont(font(scale))
        item.setPos(x, y)
        pm.addItem(item)
        return item

    map_text("의자 쪽 (뒤)", 0, 0.76)
    map_text("출입문 쪽", 0, -0.76)
    for i, (x, y) in enumerate(mics[:, :2]):
        map_text(f"J{i + 1}", x + (0.13 if x > 0 else -0.13), y + (0.11 if y > 0 else -0.11), "text", 1.0)
    mic_item = pg.ScatterPlotItem(pxMode=True)
    trail_item = pg.ScatterPlotItem(pxMode=True)
    dot_item = pg.ScatterPlotItem(pxMode=True)
    for item in (mic_item, trail_item, dot_item):
        pm.addItem(item)
    pm.setMinimumSize(int(H * 0.34), int(H * 0.34))
    side.addWidget(pm, 1)
    where = label("", 1.0, False, "text", True)
    where.setMinimumHeight(int(pt * 3.4))
    side.addWidget(where)
    side_box = QtWidgets.QWidget()
    side_box.setLayout(side)
    side_box.setFixedWidth(int(W * 0.31))
    grid.addWidget(side_box, 1, 1)
    if integrated:
        note = label("분홍 선은 상쇄가 없을 때 이 마이크에 들어왔을 소리를 어림한 것이고, 노란 선은 지금 실제로 들어오는 소리다. "
                     "소리 자리의 점은 보드가 소변음을 찾은 동안 초록이다.", 0.85, False, "dim", True)
    else:
        note = label("노란 선은 계산값이다: 수음한 소리에 역위상을 더했다. "
                     "소리 자리의 점은 소변으로 판정되면 초록, 그 밖의 소리면 빨강이다.", 0.85, False, "dim", True)
    status = label("", 0.8, False, "dim", True)
    if simple:                              # --simple: 아래의 설명 줄을 내지 않는다
        note.setText("")
        note.setVisible(False)
    grid.addWidget(note, 2, 0, 1, 2)
    grid.addWidget(status, 3, 0, 1, 2)
    grid.setColumnStretch(0, 1)
    grid.setRowStretch(1, 1)

    shown = {}

    def put(widget, text):
        if shown.get(widget) != text:
            shown[widget] = text
            widget.setText(text)

    def source_text():
        """오른쪽 위(와 연결이 없을 때의 작은 글)에 적는 입력원. --wav 에서는 파일 이름을 적지 않는다: 이름에는 무엇을 받은
        것인지가 들어 있다 (예: B_2026....wav. 2026-11-24 21:15 사용자 결정: 소리가 정해져 있다는 내색을 화면에 내지 않는다).
        이름은 시작할 때 콘솔에 적는다 (main)."""
        if getattr(src, "kind", "") == "wav":
            return f"녹음 다시 보기 ({src.nch}채널, {src.fs:,.0f} Hz, {src.frames / src.fs:.1f}초)"
        return src.describe()

    def paint_big(kind, head, sub):
        if shown.get(big) != (kind, head):
            shown[big] = (kind, head)
            big.setStyleSheet(f"background:{COLORS[kind]}; color:{COLORS['text']}; border-radius:10px; padding:4px;")
            big.setText(head)
        put(small, sub)

    st = dict(consumed=None, gaps=0, hop_at=0, floors=[[] for _ in range(4)], hv=None, trail=[], pos=None, pos_t=0.0,
              pos_kind="unknown", playing=False, mask_on=False, held=False, clean_at=0,
              kind="unknown", urine_hits=[], urine_p=None,
              level=[], level_at=0.0, spec_at=0.0, zoom_peak=4.0, wave_peak=50.0, t0=time.monotonic(),
              stream_asked=0, errors=0,
              # 통합 모드: 보드의 상태(BoardFollower 에서 옮겨 적는다)와 소리 자리에 쓰는 것들
              state=None, locked=False, gate=False, masking=False, phase="search",
              scan=None, lock_wall=0.0, reg_t=-1e9, pos_b=False, env_peak=4.0, g=None, parts=None, number=None, dot=None,
              row="", frozen=False)
    t_end = time.monotonic() + a.seconds if a.seconds > 0 else None
    replay = getattr(src, "replay", None)       # --replay: 받아 둔 기록을 다시 보는 중 (Replay). 그 밖에는 None
    record = getattr(src, "record", None)       # --record: 받는 것을 파일에 남기는 중 (StreamRecord). 그 밖에는 None

    def take():
        """링버퍼에서 새로 들어온 프레임만 꺼내 넣는다."""
        ring = src.ring
        total = ring.total
        if st["consumed"] is None:
            st["consumed"] = total
            return
        new = total - st["consumed"]
        if new <= 0:
            return
        if new > ring.n:                       # 화면이 오래 멈췄다: 지나간 것은 버린다
            st["gaps"] += 1
            new = ring.n
        block = ring.ending_at(total, new)
        st["consumed"] = total
        if block is not None and block.shape[0] >= 4:
            scope.push(block[:4])

    # ---- 통합 모드: 보드가 보낸 상태를 따라가고, 실제 신호로 줄어든 크기를 잰다
    board = BoardFollower(K, scope, fs) if integrated else None

    def speaker_paint():
        """단추의 글과 색: 보드가 답한 상태를 적는다 (아직 답이 없으면 '바꾸는 중')."""
        if speaker_button is None:
            return
        if speaker["missing"]:
            text, tone, back = "스피커 켜짐 (이 보드는 끄기를 받지 않는다)", COLORS["dim"], COLORS["bg"]
        elif speaker["board"] is None or speaker["board"] != speaker["want"]:
            text, tone, back = ("스피커 켜는 중 …" if speaker["want"] else "스피커 끄는 중 …"), COLORS["dim"], COLORS["bg"]
        elif speaker["want"]:
            text, tone, back = "스피커 켜짐  ·  끄려면 S", COLORS["bg"], COLORS["urine"]
        else:
            text, tone, back = "스피커 꺼짐  ·  켜려면 S", COLORS["bg"], COLORS["other"]
        if shown.get(speaker_button) != (text, tone, back):
            shown[speaker_button] = (text, tone, back)
            speaker_button.setText(text)
            speaker_button.setStyleSheet(f"QPushButton {{ color:{tone}; background:{back}; border:1px solid {COLORS['line']}; "
                                         f"border-radius:6px; }}")

    def speaker_toggle():
        """단추 / S 키: 바라는 상태를 뒤집는다. 보내는 일은 speaker_step 이 한다."""
        if speaker_button is None or speaker["missing"]:
            return
        speaker["want"] = not speaker["want"]
        speaker["sent_t"] = 0.0                 # 곧바로 보낸다
        speaker_paint()

    def speaker_step(now, got):
        """보드의 답(OK KS 0 / 1, ERR MODE)을 읽고, 바라는 상태와 다르면 KS 를 보낸다 (답이 없으면 1초마다 다시).
        보드를 새로 시작하면 (포트가 끊겼다 붙음) 보드는 켜진 상태로 돌아간다: 꺼 둔 상태였으면 다시 보낸다."""
        if speaker_button is None:
            return
        if src.session != speaker["session"]:
            speaker["session"] = src.session
            speaker["board"] = True             # 시작 명령은 늘 켠 상태로 시작한다
            speaker["sent_t"] = 0.0
        for _t, text, _total, _no in got:
            if text == K.KS_ON:
                speaker["board"] = True
            elif text == K.KS_OFF:
                speaker["board"] = False
            elif text in K.KS_UNKNOWN and speaker["board"] != speaker["want"] and now - speaker["sent_t"] < 2.0:
                # 끄기를 모르는 펌웨어다 (통합 모드에서 다른 명령은 보내지 않으므로 이 답은 KS 의 것이다)
                speaker["missing"], speaker["want"], speaker["board"] = True, True, True
                print(f"[보드] {K.NO_SPEAKER_SWITCH}", flush=True)
        started = getattr(src, "t_command", None) is not None       # 시작 명령을 보낸 뒤에만 (준비 중에는 보내지 않는다)
        if (started and src.connected and not speaker["missing"] and speaker["board"] != speaker["want"]
                and now - speaker["sent_t"] >= 1.0):
            src.send((K.ks_command(speaker["want"]) + "\n").encode("ascii"))
            speaker["sent_t"] = now
        speaker_paint()

    def board_step(now):
        """보드의 글줄로 상태를 따라간다. 찾음 / 상쇄 / 물소리 / 점의 색은 여기서 나온 것만 쓴다."""
        got = []
        while True:
            try:
                got.append(src.lines.popleft())
            except IndexError:
                break
        speaker_step(now, got)
        if src.session != board.session:
            st["scan"] = None                   # 보드를 새로 시작했다: 걸어 둔 자리 재기도 버린다
        for name, t_line in board.feed(got, src.session, now):
            if name == "lock":
                # 찾은 순간 직전의 소리로 자리를 잰다. 그 직전에 스피커가 울리고 있었으면 (꼬리 안에서 다시 찾음,
                # 재생 도중에 잠깐 놓침) 재지 않는다: 스피커의 자리가 잡힌다. 그때는 붙잡아 둔 자리를 그대로 둔다
                st["lock_wall"] = t_line
                st["scan"] = board.state.lock_ring if board.state.lock_quiet else None
        st.update(state=board.state, locked=board.locked, gate=board.gate, masking=board.masking,
                  playing=board.playing, phase=board.phase)

    def scan_lock(now):
        """보드가 B 를 찾은 프레임 직전의 PRELOCK_S 를 짧은 조각으로 훑어 소리 자리를 잰다 (크기 문턱 없이).
        물소리는 B 를 찾자마자 나가므로 평소의 1초 창으로는 B 만 든 구간을 얻지 못한다. 조각 둘 이상이 맞으면 그 중앙을 쓴다."""
        r = st["scan"]
        if r is None or src.ring.total <= r:    # 글줄은 프레임보다 먼저 온다: 그 프레임이 올 때까지 기다린다
            return
        st["scan"] = None
        w = src.ring.ending_at(r + 1, int(PRELOCK_S * fs))
        found = []
        if w is not None and w.shape[0] >= 4:
            wp = w[:4].astype(np.float64) * np.asarray(pol, dtype=np.float64)[:, None]
            locator = A.locator_for(srp)
            for b in range(0, wp.shape[1] - srp.n + 1, max(1, srp.n // 4)):
                t_arr, _ = A.arrival_times(wp[:, b:b + srp.n], fs, [0, 1, 2, 3], srp.mics)
                if int(np.isfinite(t_arr).sum()) >= 3:
                    g = locator.locate(t_arr)
                    if g is not None and g[3] <= A.POS_RMS_MAX_S:
                        found.append((g[0], g[1]))
        if len(found) >= 2:
            x, y = np.median(np.array(found), axis=0)
            st["pos"], st["pos_t"], st["pos_kind"] = (float(x), float(y)), now, "urine"
            st["held"] = st["pos_b"] = True
            st["trail"] = (st["trail"] + [(now, st["pos"], "urine")])[-20:]
        elif st["pos"] is not None and 0.0 <= st["lock_wall"] - st["reg_t"] <= PRELOCK_OLD_S:
            st["pos_t"], st["pos_kind"] = now, "urine"      # 찾기 바로 전에 평소대로 잰 자리가 있다: 그것을 붙잡는다
            st["held"] = st["pos_b"] = True
        else:
            # 이번에 찾은 소리의 자리를 얻지 못했다. 앞에서 붙잡아 둔 자리도, 찾기 1초보다 전에 잰 자리(다른 소리의 것)도
            # 이번 소리의 자리로 두지 않는다: 남겨 두면 보드가 찾은 동안 그 자리가 초록 점으로 보인다 (2026-11-25 에 고침)
            st["pos"] = None
            st["held"] = st["pos_b"] = False

    def locate(now):
        if src.ring.total - st["hop_at"] < HOP_S * fs:
            return
        w = src.ring.latest(int(fs))
        if w is None or w.shape[0] < 4:
            return
        st["hop_at"] = src.ring.total
        floors = [float(np.min(h)) if len(h) else None for h in st["floors"]]
        hv = A.hop_view(w[:4], fs, floors, srp, pol)
        for c in range(4):
            if hv["ch"][c]["live"]:
                st["floors"][c] = (st["floors"][c] + [hv["ch"][c]["band"]])[-120:]
        st["hv"] = hv
        if integrated:
            # 스피커가 울리는 동안(물소리 또는 상쇄)과 그 뒤 1초 창 + 여유 동안은 재지 않는다. 보드의 mask_on 은 물소리가
            # 다 잦아들 때까지 1 이므로 B 가 끝난 뒤의 꼬리도 여기에 든다
            playing = st["playing"]
            if st["mask_on"] and not playing:
                st["clean_at"] = src.ring.total + int((1.0 + MASK_TAIL_S) * fs)
            if playing and not st["mask_on"] and not st["held"]:
                # 물소리를 늦게 내는 모드(--mask-late): B 를 찾은 뒤 스피커가 울리기 전까지 평소대로 잰 자리를 붙잡는다
                st["held"] = st["pos"] is not None and st["pos_b"] and now - st["pos_t"] <= MASK_PRE_S
            st["mask_on"] = playing
            if playing or src.ring.total < st["clean_at"]:
                return
            if not st["locked"] and st["held"]:
                st["held"], st["pos"] = False, None         # 재생과 그 뒤의 여유가 끝났다: 붙잡아 둔 자리를 내려놓는다
            ev = hv["event"]
            if ev is not None and ev["pos"] is not None:
                kind = "urine" if st["locked"] else "other"
                st["pos"], st["pos_t"], st["reg_t"], st["pos_kind"], st["pos_b"] = ev["pos"], now, now, kind, st["locked"]
                st["trail"] = (st["trail"] + [(now, ev["pos"], kind)])[-20:]
            return
        playing = h7 is not None and st["playing"]
        if playing and not st["mask_on"]:
            # 마스킹이 시작된 첫 hop: 소변을 확인하던 동안(직전 MASK_PRE_S)에 잡힌 자리만 소변 자리로 붙잡는다.
            # 그보다 오래된 자리는 다른 소리의 것이다 (되살리지 않는다)
            st["held"] = st["pos"] is not None and now - st["pos_t"] <= MASK_PRE_S
            if st["held"]:
                st["pos_kind"] = "urine"
                if st["trail"]:
                    st["trail"][-1] = st["trail"][-1][:2] + ("urine",)
        elif st["mask_on"] and not playing:
            # 끝난 뒤에도 1초 창에서 마스킹 음이 빠질 때까지는 재지 않는다 (보드의 soundMaskCleanFrame 과 같은 규칙)
            st["clean_at"] = src.ring.total + int((1.0 + MASK_TAIL_S) * fs)
        st["mask_on"] = playing
        if playing or src.ring.total < st["clean_at"]:
            if st["held"]:
                st["pos_t"] = now
            return
        st["held"] = False
        if engine is not None:
            # 같은 1초 창을 분류기에 넣는다 (제품 경로: runtime.py 의 모델과 임계값). 창 하나하나의 소변 판정은
            # 들쭉날쭉하므로 최근 URINE_HOLD_S 안에 소변 창이 두 번 이상이면 소변으로 본다 (한 번은 우연일 수 있다).
            # 게이트의 세션은 쓰지 않는다: 세션은 먼저 걸린 검출기 이름으로 열려, 방귀 오검출로 열린 뒤에는
            # 소변이 이어져도 '소변으로 열린 세션'이 되지 않는다
            d = engine.step_audio(w[:4], fs, src.ring.total / fs)
            st["urine_hits"] = [t for t in st["urine_hits"] if now - t <= URINE_HOLD_S]
            if d.hits.get("urine"):
                st["urine_hits"].append(now)
            st["urine_p"] = None if d.logits is None or "urine" not in d.logits else 1 / (1 + math.exp(-d.logits["urine"]))
            st["kind"] = "urine" if len(st["urine_hits"]) >= 2 else "other"
        ev = hv["event"]
        if ev is not None and ev["pos"] is not None:
            st["pos"], st["pos_t"], st["pos_kind"] = ev["pos"], now, st["kind"]
            st["trail"] = (st["trail"] + [(now, ev["pos"], st["kind"])])[-20:]

    def draw_map(now):
        hv = st["hv"]
        spots, dead = [], []
        for i, (x, y) in enumerate(mics[:, :2]):
            ch = None if hv is None else hv["ch"][i]
            if ch is None or not ch["live"]:
                if ch is not None:
                    dead.append(i)
                spots.append(dict(pos=(x, y), size=16, brush=pg.mkBrush(COLORS["bg"]),
                                  pen=pg.mkPen(COLORS["dead"], width=2)))
            else:
                over = min(1.0, max(0.0, ch["over"] / 25.0))
                spots.append(dict(pos=(x, y), size=16 + 22 * over,
                                  brush=pg.mkBrush(COLORS["hot"] if over > 0.25 else COLORS["dim"]),
                                  pen=pg.mkPen(COLORS["bg"], width=2)))
        mic_item.setData(spots=spots)
        lim = V - 0.05
        trail = []
        for t, (x, y), kind in st["trail"][:-1]:
            age = now - t
            if age < 30:
                c = QtGui.QColor(COLORS[kind])
                c.setAlphaF(max(0.1, 0.5 * (1 - age / 30)))
                trail.append(dict(pos=(max(-lim, min(lim, x)), max(-lim, min(lim, y))), size=9,
                                  brush=pg.mkBrush(c), pen=pg.mkPen(None)))
        trail_item.setData(spots=trail) if trail else trail_item.clear()
        text = "소리 자리(TDOA)  –"
        if hv is not None:
            if len(dead) >= 2:
                text = ("소리 자리(TDOA)  구할 수 없다: " + " ".join(f"J{i + 1}" for i in dead)
                        + " 에 신호가 없다 (세 채널 이상 필요)")
            elif hv["event"] is None:
                text = "소리 자리(TDOA)  조용하다"
            elif hv["event"]["pos"] is None:
                text = "소리 자리(TDOA)  미확정 (도착 시간 차이가 서로 맞지 않는다)"
        if integrated:
            if st["playing"] and not st["held"]:
                text = "소리 자리(TDOA)  스피커가 울리는 동안에는 재지 않는다"
        elif st["mask_on"] and not st["held"]:
            text = "소리 자리(TDOA)  마스킹 중에는 재지 않는다 (직전에 잡힌 자리 없음)"
        if st["pos"] is not None and now - st["pos_t"] < POS_HOLD_S:
            x, y = st["pos"]
            fresh = now - st["pos_t"] < 1.0
            if integrated:
                # 점은 보드가 찾은 소리의 자리일 때만 초록이다: 붙잡아 둔 자리(물소리의 꼬리까지), 또는 보드가 찾은 동안에
                # 잰 자리 (pos_b). 찾기 전에 다른 소리로 잰 자리는 보드가 찾았다고 해서 초록으로 바꾸지 않는다
                # (찾은 순간 직전의 자리를 재려고 그 프레임을 기다리는 동안에도 그렇다)
                kind = "urine" if (st["held"] or (st["locked"] and st["pos_b"])) else "other"
            else:
                # 보드가 판정하는 모드에서는 붙잡아 둔 점도 지금의 판정 색으로 (자리를 찍은 뒤에 소변으로 확정된다)
                kind = st["pos_kind"] if h7 is not None else (st["trail"][-1][2] if st["trail"] else st["kind"])
            c = QtGui.QColor(COLORS[kind])
            c.setAlphaF(1.0 if fresh else 0.45)
            dot_item.setData(spots=[dict(pos=(max(-lim, min(lim, x)), max(-lim, min(lim, y))), size=30,
                                         brush=pg.mkBrush(c), pen=pg.mkPen(COLORS["text"], width=2))])
            st["dot"] = kind
            if fresh and integrated:
                verdict = " · 기타 소음"
                if st["held"] and (st["playing"] or st["mask_on"] or src.ring.total < st["clean_at"]):
                    verdict = " · 보드가 찾은 소변음 · 스피커가 울리기 직전의 자리"
                elif kind == "urine":
                    verdict = " · 보드가 찾은 소변음"      # 스피커가 아직 울리지 않았다 (물소리를 늦게 내는 모드): 평소대로 재는 중
                text = f"소리 자리(TDOA)  x {100 * x:+.0f} cm · y {100 * y:+.0f} cm{verdict}"
            elif fresh:
                verdict = {"urine": " · 소변으로 판정", "other": " · 기타 소음"}.get(kind, "")
                if st["held"]:
                    verdict += " · 마스킹 전에 잡은 자리"
                if st["urine_p"] is not None and kind != "unknown":
                    verdict += f" (소변 확률 {100 * st['urine_p']:.0f}%)"
                text = f"소리 자리(TDOA)  x {100 * x:+.0f} cm · y {100 * y:+.0f} cm{verdict}"
        else:
            dot_item.clear()
            st["dot"] = None
        if simple:
            # 조용할 때와 소변음일 때는 적지 않는다 (점의 색이 말한다). 기타 소음의 자리가 잡혔을 때만 한마디
            other = st["dot"] == "other" and st["pos"] is not None and now - st["pos_t"] < 1.0
            text = "기타 소음 감지" if other else ""
            if hv is not None and len(dead) >= 2:
                text = " ".join(f"J{i + 1}" for i in dead) + " 신호 없음"
        put(where, text)

    def draw_wave():
        n = int(SHOW_WAVE_S * rate)
        if scope.total >= n:
            y = scope.mic[-n:]
            idx, env = envelope(y - np.mean(y), 900)
            c_wave.setData((idx - n) / rate, env)
            peak = float(np.max(np.abs(env))) if len(env) else 1.0
            if peak > st["wave_peak"] or peak < 0.35 * st["wave_peak"]:
                st["wave_peak"] = max(50.0, 1.3 * peak)
                p_wave.setYRange(-st["wave_peak"], st["wave_peak"], padding=0)

    def draw_change(now, m):
        """--simple 의 ③ 주파수별 변화 (dB, 최근 2초, 1/6 옥타브 폭, 몇 초에 걸쳐 고르게 한 것).
        스피커가 꺼져 있을 때 이 마이크에 들어왔을 소리를 0 dB 로 놓는다:
            기준 = 소변음 (닮은 몫을 J4 에서 본 크기로 되돌린 것) + 주변 소음 (찾기 전, 스피커가 조용할 때 재 둔 것)
            감소 = (남은 소변음 + 주변 소음) / 기준          상쇄만 했을 때의 변화 (아래로, 상쇄 대역 안에서만 그린다)
            증가 = (기준 + 마스킹 음이 더한 몫) / 기준        마스킹 음만 더했을 때의 변화 (위로)
        남은 소변음 = 지금의 소리에서 소변음과 닮은 몫 (교차 스펙트럼으로 가른다) + 닮지 않게 남은 몫 (소변음의 UNLIKE 배).
        닮은 몫만 쓰면 감소가 2~3 dB 크게 나온다 (2026-11-27 의 기록: 160~700 Hz 에서 8.3 dB, 마스킹 음을 빼서 구하면 5.8 dB).
        마스킹 음의 크기는 소변음이 끝나고 마스킹 음만 나는 꼬리에서 잰다 (st["mask_ref"]). 잰 뒤에는 그 값으로 UNLIKE 를
        그날의 값으로 고치고 (st["unlike"]), 증가도 그 값으로 그린다. 재기 전의 증가는 (지금 - 남은 소변음 - 주변 소음) 이다.
        대역마다 (지금 - 마스킹 음) 을 바로 쓰지 않는 까닭: 마스킹 음이 소변음만큼 커서 창마다 몇 dB 씩 출렁인다."""
        if now - st["spec_at"] < 0.4:
            return
        st["spec_at"] = now
        n, e = int(LEVEL_S * rate), int(EDGE_S * rate)
        centers = np.geomspace(SPEC_LO, SPEC_HI, 56)

        def bands(f, power):
            out = np.empty(len(centers))
            for i, c in enumerate(centers):
                keep = (f >= c / 2 ** (1 / 12)) & (f < c * 2 ** (1 / 12))
                out[i] = power[keep].sum() if keep.any() else np.nan
            return out

        def level(y):
            """y 의 대역별 크기 (조각 하나의 평균. 견주는 데만 쓴다)."""
            f, _, syy, _ = spectrum_pair(y, y, rate)
            return None if f is None else bands(f, syy) / ((len(y) - 4096) // 2048 + 1)

        phase, parts = st.get("phase", "search"), st.get("parts")
        lock_wall = st.get("lock_wall") or 0.0
        if phase != "tail":
            st["tail_t0"] = None
        dec = inc = None
        if scope.total >= n + e:
            if phase == "search" and not st.get("playing") and not st.get("masking"):
                # 스피커가 조용하고 소변음도 없다: 주변 소음의 크기를 적어 둔다 (찾기 직전의 것은 쓰지 않는다: 아래)
                got = level(scope.mic[scope.keep - n - e:scope.keep - e])
                if got is not None:
                    st["amb_hist"] = [h for h in st.get("amb_hist", []) if now - h[0] <= 20.0] + [(now, got)]
            elif phase == "tail":
                # 소변음이 끝나고 마스킹 음만 난다: 그 크기 (마스킹 음 + 주변 소음) 를 잰다. 꼬리가 시작하고 0.8초 뒤부터
                # (0.7초 창에 소변음의 끝이 들지 않게), 마스킹 음이 내려가기 전까지만
                if st.get("tail_t0") is None:
                    st["tail_t0"] = now
                since = now - st["tail_t0"]
                if 0.8 <= since <= max(0.9, tail_s):
                    got = level(scope.mic[scope.keep - int(0.7 * rate) - e:scope.keep - e])
                    if got is not None:
                        old = st.get("mask_ref")
                        st["mask_ref"] = got if old is None else 0.7 * old + 0.3 * got
            elif parts is not None:
                since = m.get("since") if m["number"] is not None else None
                skip = 0 if since is None else max(0, min(n, since - (scope.total - e - n)))
                sl = slice(scope.keep - n - e + skip, scope.keep - e)
                expected, ok = known.read(known.t_mic, scope.pos[sl])
                count = (len(expected) - 4096) // 2048 + 1
                if ok.mean() > 0.9 and count >= 1:
                    f, sxx, syy, sxy = spectrum_pair(expected, scope.mic[sl], rate)
                    if f is not None:
                        # 주변 소음: 찾기 1.5초보다 전에 재 둔 것 (그 뒤의 것에는 찾기 전의 소변음이 들어 있다)
                        if st.get("amb_lock") != lock_wall:
                            st["amb_lock"] = lock_wall
                            hist = [h[1] for h in st.get("amb_hist", []) if h[0] <= lock_wall - 1.5][-5:]
                            st["amb"] = np.mean(hist, axis=0) if hist else None
                        amb = st.get("amb")
                        amb = np.zeros(len(centers)) if amb is None else amb
                        like = np.minimum(np.abs(sxy) ** 2 / np.maximum(sxx, 1e-30), syy)
                        sound = bands(f, parts[0] ** 2 * sxx) / count
                        now_b = bands(f, syy) / count
                        like = bands(f, like) / count           # 지금의 소리 가운데 소변음과 닮은 몫
                        # 남은 소변음 = 닮은 몫 + 닮지 않게 남은 몫 (소변음의 unlike 배). 닮은 몫만 쓰면 감소가 크게 나온다
                        ref, unlike = st.get("mask_ref"), st.get("unlike", UNLIKE)
                        if ref is not None:
                            # 마스킹 음의 크기를 쟀다: 상쇄 대역 전체에서 (지금 - 마스킹 음 - 닮은 몫) 이 소변음의 몇 배인지로
                            # unlike 를 그날의 값으로 천천히 고친다 (대역마다 빼면 창마다 크게 출렁인다: 전체의 비율만 쓴다)
                            band = (centers >= LOW_HZ) & (centers <= known.cutoff)
                            got = float(np.nansum((now_b - ref - like)[band]) / max(float(np.nansum(sound[band])), 1e-30))
                            unlike = st["unlike"] = 0.9 * unlike + 0.1 * min(max(got, 0.0), 0.5)
                            added = np.maximum(ref - amb, 0.0)
                        else:
                            added = np.maximum(now_b - like - unlike * sound - amb, 0.0)
                        left = like + unlike * sound
                        base = sound + amb
                        # 2초 창의 값은 그릴 때마다 출렁인다: 에너지로 몇 초에 걸쳐 고르게 한 뒤 dB 로 바꾼다
                        mix = np.array([base, left + amb, base + added])
                        old = st.get("spec_ema")
                        mix = st["spec_ema"] = mix if old is None else 0.75 * old + 0.25 * mix
                        dec = 10 * np.log10((mix[1] + 1e-30) / (mix[0] + 1e-30))
                        inc = 10 * np.log10((mix[2] + 1e-30) / (mix[0] + 1e-30))
        if dec is None and parts is None:
            st["spec_ema"] = None                   # 소변음을 놓쳤다: 다음에는 처음부터 다시 고른다
        if dec is not None:
            inside = (centers >= LOW_HZ * 0.95) & (centers <= known.cutoff * 1.02)
            s_ref.setData(centers[inside], dec[inside])
            spec_zero_in.setData(centers[inside], np.zeros(int(inside.sum())))
            s_sum.setData(centers, inc)
            spec_zero.setData(centers, np.zeros(len(centers)))
            lo = min(-6, 3 * math.floor((np.nanmin(dec[inside]) - 1) / 3))
            hi = max(6, 3 * math.ceil((np.nanmax(inc) + 2) / 3))
        else:
            s_ref.setData([], [])
            s_sum.setData([], [])
            spec_zero_in.setData([], [])
            spec_zero.setData(np.array([SPEC_LO, SPEC_HI]), np.zeros(2))
            lo, hi = -6, 6
        old = st.get("spec_range")
        if old is None or lo < old[0] or hi > old[1] or (old[1] - old[0]) - (hi - lo) >= 9:
            st["spec_range"] = (lo, hi)
            p_spec.setYRange(lo, hi, padding=0)
            for tag, at in spec_tags:
                tag.setPos(at, hi)
        st["spec_values"] = None if dec is None else (centers, dec, inc)

    def draw_real(now, m):
        """통합 모드의 그림: ② ③ 은 '상쇄가 없을 때'(분홍)와 '지금'(노랑), 아래는 그 둘의 주파수별 차이와 레벨.
        보드가 B 를 찾았고 PC 가 맞춘 재생 위치가 보드의 것과 맞는 동안만 그린다 (m = measure 의 결과)."""
        draw_wave()
        view, zoom = m["view"], m["zoom"]
        st["g"] = None if view is None else view[4]
        st["parts"] = None if view is None else view[6]
        if zoom is not None and zoom[3].any():
            t, actual, expected, have, g, _, _ = zoom
            # 120 ms 로는 크기 비율을 정하지 못한다 (expected 는 평균 파형을 읽은 것 그대로다): 2초 창에서 정한 것을 쓴다
            if scope.rule == "level":
                if g is None and st["g"] is not None:
                    expected = expected * st["g"]
            elif st["parts"] is not None:
                expected = actual + (st["parts"][0] - st["parts"][1]) * expected
            ms = 1000 * t
            if simple:
                # 수음 = 지금 들어오는 소리에서 역위상 몫을 뺀 것 (= 상쇄가 없을 때), 역위상 = 그 차이
                scaled = scope.rule == "level" or st["parts"] is not None
                before = expected if scaled else actual      # 크기를 아직 못 정했으면 들어오는 소리 그대로
                anti = (actual - expected) if scaled else np.full(len(actual), np.nan)
                c_act.setData(ms, np.where(have, before, np.nan))
                c_exp.setData(ms, np.where(have, anti, np.nan))
                peak = float(np.max(np.abs(before[have])))
            else:
                c_exp.setData(ms, np.where(have, expected, np.nan))
                c_act.setData(ms, np.where(have, actual, np.nan))
                peak = float(max(np.max(np.abs(actual[have])), np.max(np.abs(expected[have]))))
            st["zoom_peak"] = max(peak, 0.97 * st["zoom_peak"], 4.0)
            p_pair.setYRange(-1.15 * st["zoom_peak"], 1.15 * st["zoom_peak"], padding=0)
        else:
            c_exp.setData([], [])
            c_act.setData([], [])
        if simple:                              # 지금까지의 ③ ④ ⑤ 대신 주파수별 변화 하나를 그린다
            draw_change(now, m)
            return
        if view is not None and view[3].any():
            t, actual, expected, have = view[:4]
            idx, env_e = envelope(np.where(have, expected, np.nan), 600)
            _, env_a = envelope(np.where(have, actual, np.nan), 600)
            e_exp.setData(t[idx], env_e)
            e_act.setData(t[idx], env_a)
            peak = float(max(np.max(np.abs(actual[have])), np.max(np.abs(expected[have]))))
            st["env_peak"] = max(peak, 0.97 * st["env_peak"], 4.0)
            p_zoom.setYRange(-1.15 * st["env_peak"], 1.15 * st["env_peak"], padding=0)
        else:
            e_exp.setData([], [])
            e_act.setData([], [])
        if now - st["level_at"] >= 0.25:
            st["level_at"] = now
            levels = None if view is None else view[5]
            entry = (now, None, None) if levels is None else (now, levels[1], levels[2])
            st["level"] = [e for e in st["level"] + [entry] if now - e[0] <= 31]
            xs = np.array([e[0] - now for e in st["level"]])
            l_low.setData(xs, np.array([np.nan if e[1] is None else e[1] for e in st["level"]], dtype=float))
            l_sum.setData(xs, np.array([np.nan if e[2] is None else e[2] for e in st["level"]], dtype=float))
            vals = [v for e in st["level"] for v in e[1:] if v is not None]
            if vals:
                p_level.setYRange(5 * math.floor((min(vals) - 3) / 5), 5 * math.ceil((max(vals) + 3) / 5), padding=0)
        if now - st["spec_at"] >= 0.4:
            st["spec_at"] = now
            drawn = False
            if m["number"] is not None:
                # 줄어든 dB 를 잰 바로 그 샘플들(보드가 상쇄를 연 뒤)의 스펙트럼을 견준다: 거르지 않은 신호로
                n, e = int(LEVEL_S * rate), int(EDGE_S * rate)
                skip = max(0, min(n, m["since"] - (scope.total - e - n)))
                sl = slice(scope.keep - n - e + skip, scope.keep - e)
                expected, ok = known.read(known.t_mic, scope.pos[sl])
                gain = None
                if ok.mean() <= 0.9:
                    f = None
                elif scope.rule == "level":
                    f, s1 = spectrum_db(scope.mic[sl], rate)
                    if f is not None:
                        _, s0 = spectrum_db(m["g"] * expected, rate)
                        box = np.ones(9) / 9           # 칸(3.2 Hz)마다의 값은 들쭉날쭉하다: 약 30 Hz 폭으로 고르게 한 뒤 견준다
                        e0 = np.convolve(10 ** (s0 / 10), box, mode="same")
                        e1 = np.convolve(10 ** (s1 / 10), box, mode="same")
                        gain = 10 * np.log10(e0 / e1)
                else:
                    # 줄어든 dB 와 같은 셈을 칸마다: 지금의 소리에서 평균 파형과 닮은 몫(교차 스펙트럼으로 가른다)만 J4 에서 본
                    # 크기 s4 로 되돌린 것 / 지금의 소리. 약 30 Hz 폭으로 고르게 한 스펙트럼으로 견준다
                    f, sxx, syy, sxy = spectrum_pair(expected, scope.mic[sl], rate)
                    if f is not None:
                        rest = np.maximum(syy - np.abs(sxy) ** 2 / np.maximum(sxx, 1e-30), 0.0)
                        gain = 10 * np.log10((m["parts"][0] ** 2 * sxx + rest + 1e-30) / (syy + 1e-30))
                if gain is not None:
                    keep = (f >= 60) & (f <= known.cutoff)
                    s_sum.setData(f[keep], gain[keep])
                    top_db = float(np.max(gain[keep]))
                    p_spec.setYRange(-3, max(9.0, 3 * math.ceil((top_db + 1) / 3)), padding=0)
                    drawn = True
            if not drawn:
                s_sum.setData([], [])

    def draw_banner_board(now, m):
        """통합 모드의 큰 글과 상태 줄. 위에서부터 처음 맞는 것 하나. 찾음 / 상쇄 / 물소리는 보드가 보낸 상태다."""
        state = st["state"]

        def paint(row, kind, head, sub):
            st["row"] = row
            # --simple (2026-11-30 사용자): 큰 글과 스피커 단추 사이에는 글을 넣지 않는다. 문제가 생겼을 때 (시작하지 못했다 /
            # 연결 없음 / 스트림 없음 / 마이크 신호 없음 / 오디오 오류) 무엇을 볼지 알려 주는 글만 남긴다
            if simple and row not in ("1", "2", "4", "5", "6"):
                sub = ""
            paint_big(kind, head, sub)

        ready = bool(src.connected and not src.stage and src.t_command is not None and not src.fatal)
        phase, locked = st["phase"], st["locked"]
        # 스피커를 꺼 두었다 (보드가 'OK KS 0' 으로 답한 뒤): 보드는 찾기만 하고 물소리와 상쇄를 내지 않는다
        speaker_off = speaker_button is not None and speaker["board"] is False
        line, tone = "", COLORS["mic"]
        if ready:                               # 보드가 통합 모드로 돌고 있을 때만 상태 줄을 적는다
            word = "물소리" if state.mask_clip else "마스킹 잡음"
            if simple:
                parts = ["소변음 감지" if locked else "소변음 찾는 중"]
            else:
                parts = ["보드: 소변음 감지" if locked else "보드: 소변음 찾는 중"]
            if phase == "cancel":
                parts.append("상쇄 중")
            if st["masking"] and not simple:
                parts.append(word)
            if speaker_off:
                if not simple:                  # --simple: 끈 것은 단추가 말한다 (상태 줄과 큰 글 아래에는 적지 않는다)
                    parts.append("스피커 꺼짐")
            elif phase in ("found", "fitting"):
                parts.append("상쇄 준비")
            elif phase == "rejected":
                parts.append("상쇄 없음")
            line, tone = " · ".join(parts), COLORS["urine"] if locked else COLORS["mic"]
            if simple and parts == ["소변음 찾는 중"]:
                line = ""                       # 큰 글이 이미 같은 말을 한다
        if shown.get(h7_label) != (line, tone):
            shown[h7_label] = (line, tone)
            h7_label.setStyleSheet(f"color:{tone};")
            h7_label.setText(line)
        st["number"] = None
        if src.fatal:
            return paint("1", "lost", "시작하지 못했다", str(src.fatal))
        if not src.connected:
            return paint("2", "lost", "보드 연결 없음", str(src.error or source_text()))
        stage = src.stage
        if stage or src.t_command is None:
            text, done, total = stage or ("", 0, 1)
            return paint("3", "wait", f"보드 준비 중 {100 * done // max(1, total)}%", text)
        if src.rx_session == 0 and now - src.t_command > NO_STREAM_S:
            return paint("4", "lost", "스트림이 오지 않는다",
                         str(src.error) if src.error else "보드의 RESET 을 한 번 누르고 다시 시작한다")
        hv = st["hv"]
        if hv is not None and (not hv["ch"][known.mic_ch]["live"] or not hv["ch"][known.ref_ch]["live"]):
            lost = [f"J{c + 1}" for c in (known.ref_ch, known.mic_ch) if not hv["ch"][c]["live"]]
            return paint("5", "lost", " ".join(lost) + " 신호 없음",
                         f"소변음은 J{ref_no} 로 찾고 J{mic_no} 에서 줄인다. 마이크 연결과 전원을 확인한다")
        if state.fault:
            return paint("6", "lost", "보드 오디오 오류", "보드의 RESET 을 한 번 누른다")
        # 화면에 적는 말 (2026-11-24 21:15 사용자 결정): 'B', '음원', '재생' 처럼 소리가 정해져 있다는 뜻의 낱말을 쓰지 않는다.
        # 찾는 것은 '소변음' 이라고만 적는다 ("소변음 찾는 중", "소변음 감지"). 이 낱말들을 되돌리지 않는다 (시험 쪽을 고친다).
        if speaker_off and simple:              # 2026-11-30 사용자: '스피커를 꺼 두었다' 를 적지 않는다 (단추가 말한다)
            if locked:
                return paint("9s", "ok", "소변음 감지", "")
            return paint("7", "wait", "소변음 찾는 중", "")
        if simple and phase == "search":
            return paint("7", "wait", "소변음 찾는 중", "")
        if simple and phase == "tail":
            return paint("8", "wait", "소변음 찾는 중", "마스킹 음이 나는 중")
        if speaker_off:                         # 찾은 것은 그대로 보이고, 소리를 내지 않는다는 것만 적는다
            if locked:
                return paint("9s", "ok", "소변음 감지", "스피커를 꺼 두었다: 물소리와 상쇄를 내지 않는다")
            return paint("7", "wait", "소변음 찾는 중",
                         f"보드가 J{ref_no} 로 듣고 있다. 스피커를 꺼 두었다: 소변음을 찾아도 소리를 내지 않는다")
        if phase == "search":
            return paint("7", "wait", "소변음 찾는 중",
                         f"보드가 J{ref_no} 로 듣고 있다. 소변음을 찾으면 "
                         + ("물소리와" if masker == "물소리" else "마스킹 잡음과") + " 상쇄가 시작된다")
        if phase == "tail":                     # B 가 끝났다는 말은 하지 않는다 (끝이 눈에 띄지 않게 하려는 꼬리다)
            return paint("8", "wait", "소변음 찾는 중",
                         "물소리가 나는 중" if state.mask_clip else "마스킹 잡음이 나는 중")
        if phase == "found":
            return paint("9", "ok", "소변음 감지", f"상쇄 준비 {min(99, 100 * state.n // K.FIT_SAMPLES)}%")
        if phase == "fitting":
            return paint("9", "ok", "소변음 감지", "상쇄 준비 마무리")
        if phase == "rejected":
            return paint("10", "wait", "소변음 감지", "이번 소리는 상쇄하지 않는다 (보드가 상쇄하기에 맞지 않는 소리로 봤다)")
        number = m["number"]
        if number is None:
            return paint("11", "ok", "상쇄 시작", "줄어든 크기를 재는 중")
        st["number"] = number[0]                # 잰 그대로 (고르게 하거나 자르지 않는다)
        if number[0] >= SHOW_MIN_DB:
            return paint("12", "ok", "%.1f dB 감소" % number[0],
                         f"{LOW_HZ:g}~{known.cutoff:g} Hz · {number[1]:.0f} → {number[2]:.0f} dBFS"
                         f" · 소변음 {scope.b_seconds():.1f}초째")
        # 보드는 상쇄하는데 잰 값이 거의 없다 (방이 설정 때와 다르다, 무엇이 옮겨졌다, 주변이 시끄럽다): 음수를 '감소' 로 내걸지 않는다
        return paint("12b", "wait", "상쇄 중", f"{LOW_HZ:g}~{known.cutoff:g} Hz 에서 줄어든 것이 거의 없다 ({number[0]:+.1f} dB)")

    def draw_scope(now):
        draw_wave()
        got = scope.view(SHOW_ZOOM_S)
        if got is not None:
            t, low, anti, total, have = got
            ms = 1000 * t
            c_low.setData(ms, low)
            c_ghost.setData(ms, low)
            if have.any():
                c_anti.setData(ms, np.where(have, anti, np.nan))
                c_sum.setData(ms, np.where(have, total, np.nan))
            else:
                c_anti.setData([], [])
                c_sum.setData([], [])
            peak = float(np.max(np.abs(low))) if len(low) else 1.0
            st["zoom_peak"] = max(peak, 0.97 * st["zoom_peak"], 4.0)
            for p in (p_pair, p_zoom):                 # 두 그림의 세로 눈금을 같게: 더한 뒤가 얼마나 작아졌는지 그대로 보인다
                p.setYRange(-1.15 * st["zoom_peak"], 1.15 * st["zoom_peak"], padding=0)
        if now - st["level_at"] >= 0.25:
            st["level_at"] = now
            r = scope.reduction_db()
            view = scope.view(LEVEL_S)
            before = None if view is None else 10 * math.log10(float(np.mean(view[1] ** 2)) + 1e-9) - 90.3
            st["level"] = [e for e in st["level"] + [(now, before, None if r is None else r[2])] if now - e[0] <= 31]
            xs = np.array([e[0] - now for e in st["level"]])
            l_low.setData(xs, np.array([np.nan if e[1] is None else e[1] for e in st["level"]], dtype=float))
            l_sum.setData(xs, np.array([np.nan if e[2] is None else e[2] for e in st["level"]], dtype=float))
            vals = [v for e in st["level"] for v in e[1:] if v is not None]
            if vals:
                p_level.setYRange(5 * math.floor((min(vals) - 3) / 5), 5 * math.ceil((max(vals) + 3) / 5), padding=0)
        if now - st["spec_at"] >= 0.4 and scope.total >= int(2.2 * rate):
            st["spec_at"] = now
            m, e = int(2.0 * rate), int(EDGE_S * rate)
            sl = slice(scope.keep - m - e, scope.keep - e)
            if scope.have[sl].mean() > 0.9:
                f, s0 = spectrum_db(scope.mic[sl], rate)
                _, s1 = spectrum_db(scope.mic[sl] + scope.anti[sl], rate)
                keep = (f >= 50) & (f <= 1100)
                # 칸(3.2 Hz)마다의 값은 들쭉날쭉하다: 에너지를 약 30 Hz 폭으로 고르게 한 뒤 견준다
                box = np.ones(9) / 9
                e0 = np.convolve(10 ** (s0 / 10), box, mode="same")
                e1 = np.convolve(10 ** (s1 / 10), box, mode="same")
                gain = 10 * np.log10(e0 / e1)
                s_sum.setData(f[keep], gain[keep])
                top_db = float(np.max(gain[keep]))
                p_spec.setYRange(-3, max(9.0, 3 * math.ceil((top_db + 1) / 3)), padding=0)
            else:
                s_sum.setData([], [])

    def draw_banner():
        t = scope.tracker
        if getattr(src, "fatal", None):         # 물소리를 쓰는 --h7-mask: 다시 해도 안 되는 거절 (다른 펌웨어 등)
            paint_big("lost", "시작하지 못했다", str(src.fatal))
            return
        if not src.connected and not getattr(src, "ended", False):
            paint_big("lost", "보드 연결 없음", str(src.error or source_text()))
            return
        if getattr(src, "setup", None) is not None and (src.stage or src.t_command is None):
            text, done, total = src.stage or ("", 0, 1)     # 물소리를 보드에 보내는 중 (처음 한 번, 8초쯤)
            paint_big("wait", f"보드 준비 중 {100 * done // max(1, total)}%", text)
            return
        if getattr(src, "setup", None) is not None:         # 준비가 길다: 시작 명령을 보낸 때부터 센다
            silent = src.rx_session == 0 and time.monotonic() - src.t_command > NO_STREAM_S
        else:
            silent = src.rx == 0 and time.monotonic() - st["t0"] > 3.0
        if silent:
            paint_big("lost", "스트림이 오지 않는다", str(src.error) if src.error else
                      "보드가 4채널을 보내는 펌웨어여야 한다 (firmware_anc 면 --request-stream 또는 --h7-mask)")
            return
        hv = st["hv"]
        if hv is not None and (not hv["ch"][known.mic_ch]["live"] or not hv["ch"][known.ref_ch]["live"]):
            lost = [f"J{c + 1}" for c in (known.ref_ch, known.mic_ch) if not hv["ch"][c]["live"]]
            paint_big("lost", " ".join(lost) + " 신호 없음",
                      "소변음은 J%d 로 찾고, 역위상 합은 J%d 로 본다. 마이크 연결과 전원을 확인한다"
                      % (known.ref_ch + 1, known.mic_ch + 1))
            return
        if not t.locked:
            paint_big("wait", "소변음 찾는 중",
                      f"J{known.ref_ch + 1} 의 소리에서 소변음을 찾는다 (상관 {t.r:.2f}, {R_FIND:.2f} 넘으면 잡는다)")
            return
        b = scope.b_seconds()
        r = scope.reduction_db()
        if scope.weights is None or r is None:
            paint_big("wait", "소변음 %.1f초째 · 맞추는 중" % b,
                      f"직전 {FIT_S:g}초의 J{known.mic_ch + 1} 에 역위상을 맞춘다 (상관 {t.r:.2f})")
            return
        paint_big("ok", "%.1f dB 감소" % r[0],
                  f"{known.cutoff:g} Hz 아래 · {r[1]:.0f} → {r[2]:.0f} dBFS · 소변음 {b:.1f}초째 · J{known.ref_ch + 1} 상관 {t.r:.2f}")

    def tick():
        try:
            now = time.monotonic()
            if st["frozen"]:                    # --replay 의 기록이 끝났다: 마지막 그림을 그대로 둔다
                if t_end is not None and now >= t_end:
                    app.quit()
                return
            measured = None
            if integrated:
                board_step(now)
            elif h7 is not None:
                lines = getattr(src, "lines", None)
                while lines:
                    try:
                        entry = lines.popleft()     # (받은 시각, 글줄, ...)
                    except IndexError:              # 받는 쪽이 새 세션을 시작하며 비웠다
                        break
                    h7.feed(entry[0], entry[1])
                board_now = h7.now(now)
                kind_h7, head, _sub = h7.banner(board_now, now, True, "")
                d = h7.last_det
                fresh = d is not None and board_now - d.t < 1.6
                left = h7_seconds - (board_now - h7.action_t)
                # ACT none 줄을 놓쳐도 마스킹 시간이 지나면 끝난 것으로 본다
                playing = st["playing"] = h7.action != "none" and left > -MASK_LATE_S
                # 점의 색은 보드의 판정이다: 소변 확정(세 창 연속) 또는 그 판정으로 마스킹이 나가는 동안 초록
                st["kind"] = "urine" if (playing or (fresh and d.urine)) else "other"
                line = "H7 판정: " + head
                if playing and kind_h7 == "mask":
                    line += " · 남은 %d초" % max(0, math.ceil(left - 0.05))
                tone = {"mask": COLORS["urine"], "urine": COLORS["urine"], "check": COLORS["mic"],
                        "fart": COLORS["anti"], "lost": COLORS["other"]}.get(kind_h7, COLORS["text"])
                if shown.get(h7_label) != (line, tone):
                    shown[h7_label] = (line, tone)
                    h7_label.setStyleSheet(f"color:{tone};")
                    h7_label.setText(line)
            take()
            if integrated:
                scan_lock(now)
                locate(now)
                if st["held"] and (st["playing"] or st["locked"] or src.ring.total < st["clean_at"]):
                    st["pos_t"] = now               # 붙잡아 둔 자리는 스피커가 울리는 동안과 그 뒤의 여유 동안 그대로 둔다
                measured = board.measure(now, st["consumed"])
                draw_real(now, measured)
                draw_map(now)
                draw_banner_board(now, measured)
            else:
                locate(now)
                draw_scope(now)
                draw_map(now)
                draw_banner()
            tone = COLORS["mic"] if src.connected else COLORS["lost"]
            text = ("● " if src.connected else "○ ") + source_text()
            if shown.get(link) != (text, tone):
                shown[link] = (text, tone)
                link.setStyleSheet(f"color:{tone};")
                link.setText(text)
            lost = getattr(src, "lost", 0)
            # 다시 보던 기록을 끝까지 그렸는가 (--replay, --loop 없이): 이번 그림이 마지막이다
            done = replay is not None and src.ended and src.ring.total == st["consumed"]
            if integrated:
                state = st["state"]
                parts = [f"받은 프레임 {src.rx:,}", f"놓친 프레임 {lost:,}" if lost else "",
                         f"화면 멈춤 {st['gaps']}번" if st["gaps"] else "",
                         f"소변음을 찾은 횟수 {state.plays}", f"보드 상태 줄 {state.lines}",
                         f"프레임 번호 다시 맞춤 {state.anchors - 1}번" if state.anchors > 1 else "",
                         f"[주의] 보드가 글줄 {state.log_drops}개를 버렸다" if state.log_drops else ""]
                if replay is not None:          # 보드에서 받는 것이 아니라는 표시는 이 줄뿐이다 (그 밖의 화면은 보드가 있을 때와 같다)
                    parts.insert(0, f"기록 다시 보기 {src.rx_session / fs:.0f} / {replay.frames / fs:.0f}초"
                                    + (" (끝)" if done else ""))
                elif record is not None:
                    parts.append("[주의] 받는 것을 기록하지 못하고 있다" if record.error else
                                 "기록 중" if record.active else "")
            else:
                parts = [f"받은 프레임 {src.rx:,}", f"놓친 프레임 {lost:,}" if lost else "",
                         f"화면 멈춤 {st['gaps']}번" if st["gaps"] else "",
                         f"소변음을 잡은 횟수 {scope.tracker.locks}", f"필터 맞춘 횟수 {scope.fits}",
                         f"{known.cutoff:g} Hz 아래"]
                if h7_clip and h7.sd.get("mask_clip") == "0":
                    parts.append("[주의] 보드가 물소리 대신 잡음을 낸다")
            if simple:                          # --simple: 숫자들은 내지 않는다. 주의와 '기록 다시 보기' 만 남긴다
                parts = [p for p in parts if p.startswith("[주의]") or p.startswith("기록 다시 보기")]
            rate_now = getattr(src, "rate_latest", None)
            if rate_now and rate_now < 0.95 * fs:
                parts.insert(0, f"[주의] 수신 {rate_now:,.0f} 프레임/초: 실시간({fs:,.0f})보다 느리다. 화면이 점점 늦어진다")
            put(status, " · ".join(p for p in parts if p))
            if watch is not None:
                watch(dict(now=now, st=st, src=src, scope=scope, board=board, measured=measured, root=root,
                           plots=plots, map=pm, dot=dot_item, spec=s_sum, level=(l_low, l_sum),
                           text=dict(head=big.text(), sub=small.text(), state=h7_label.text(), where=where.text(),
                                     status=status.text(), link=link.text(), note=note.text())))
            if t_end is not None and now >= t_end:
                app.quit()
            if a.quit_at_end and getattr(src, "ended", False) and src.ring.total == st["consumed"]:
                app.quit()
            st["frozen"] = done
        except Exception as e:          # Qt 슬롯 밖으로 예외가 나가면 프로그램이 그냥 죽는다
            st["errors"] += 1
            status.setText(f"[오류 {st['errors']}번] {type(e).__name__}: {e}")
            if st["errors"] >= 20:
                import traceback
                traceback.print_exc()
                app.quit()

    def toggle_full():
        root.showNormal() if root.isFullScreen() else root.showFullScreen()

    shortcut = getattr(QtWidgets, "QShortcut", None) or QtGui.QShortcut
    keys = [shortcut(QtGui.QKeySequence("F11"), root, toggle_full),
            shortcut(QtGui.QKeySequence("Esc"), root, lambda: root.showNormal() if root.isFullScreen() else None)]
    if speaker_button is not None:
        speaker_button.clicked.connect(speaker_toggle)
        keys += [shortcut(QtGui.QKeySequence("S"), root, speaker_toggle),
                 shortcut(QtGui.QKeySequence("Space"), root, speaker_toggle)]
        speaker_paint()
    root.resize(W, H)
    if scr and not a.window:
        root.move(scr.x() + (sw - W) // 2, scr.y() + (sh - H) // 2)
    if hidden:
        root.setAttribute(QtCore.Qt.WA_DontShowOnScreen, True)
    if a.full and not hidden:
        root.showFullScreen()
    else:
        root.show()
    timer = QtCore.QTimer()
    timer.timeout.connect(tick)
    timer.start(100)
    src.start()                          # 창을 다 만든 뒤에 받기 시작한다
    try:
        import signal
        signal.signal(signal.SIGINT, lambda *_: app.quit())
    except Exception:
        pass
    (getattr(app, "exec", None) or app.exec_)()
    timer.stop()
    if a.shot:
        ok = root.grab().save(a.shot)
        print(f"[기록] 화면 그림 {a.shot}" if ok else f"[주의] 화면 그림을 저장하지 못했습니다: {a.shot}")
    del keys
    return 2 if st["errors"] >= 20 else 0


# ------------------------------------------------------------------ 실행
def main(argv=None, watch=None):
    """watch: 시험용 (run_gui 에 그대로 넘긴다)."""
    ap = argparse.ArgumentParser(description="시연 화면: 보드가 저역을 상쇄하고 물소리를 내는 동안의 수음 파형 / 줄어든 크기 / "
                                             "TDOA 위치. --port 만 주면 통합 모드 (firmware_anc 보드)")
    ap.add_argument("--port", help="보드 포트 (예: COM6). 다른 모드 옵션이 없으면 통합 모드: firmware_anc 보드가 B 를 찾아 "
                                   "저역을 상쇄하고 물소리를 내며, 화면은 스트림과 상태를 받아 그린다")
    ap.add_argument("--wav", help="4채널 녹음을 실제 속도로 다시 본다 (보드 없이)")
    ap.add_argument("--replay", metavar="기록", help="통합 모드에서 받아 둔 기록(VIEW_... 폴더 또는 그 안의 raw.bin)을 실제 속도로 "
                    "다시 본다. 보드가 없어도 되고 아무것도 보내지 않는다. 화면은 보드에서 받을 때와 같은 길로 그린다")
    ap.add_argument("--loop", action="store_true", help="--replay: 기록이 끝나면 처음부터 다시 본다 (기본: 마지막 그림에서 멈춘다)")
    ap.add_argument("--record", nargs="?", const="", metavar="폴더",
                    help="통합 모드: 시작 명령 뒤에 보드에서 받은 것을 그대로 남긴다 (raw.bin, lines.txt). 폴더를 안 주면 "
                         "firmware_anc/trial/VIEW_<날짜_시각>. 남긴 폴더는 --replay 로 다시 볼 수 있다")
    ap.add_argument("--rate", type=float, help="--wav 의 샘플레이트를 헤더 대신 이 값으로 본다")
    ap.add_argument("--cutoff", type=float, default=700.0,
                    help="상쇄하는 대역의 위쪽 끝 (Hz, 기본 700). 통합 모드에서는 보드에 보낼 자료를 만든 값과 같아야 한다")
    ap.add_argument("--profile", help="예전의 B 표 (.json, 같은 이름의 .pcm. J2 만 된다). 주면 평균 파형 대신 이것을 쓴다 "
                                      "(통합 모드에서는 쓰지 않는다)")
    ap.add_argument("--template", metavar="NPZ", help="여러 번 받은 녹음으로 만든 B 전용 파형 "
                    "(firmware_anc/trial/host/make_b_template.py). 기본: firmware_anc/trial/B_template_spk.npz")
    ap.add_argument("--mic", type=int, default=2, choices=(1, 2, 3, 4),
                    help="대상 마이크 (기본 J2. 통합 모드에서는 자료를 만든 마이크와 같아야 하고, 예전의 표는 J2 만 된다)")
    ap.add_argument("--table", metavar="JSON", help="통합 모드에서 보드에 보낼 자료 (같은 이름의 .pcm). "
                    "기본: firmware_anc/trial/B_takes700.json (run_takes_anc.py --listen 이 만든다)")
    ap.add_argument("--mask-late", action="store_true",
                    help="통합 모드: 물소리를 상쇄가 시작될 때 낸다 (KNV). 기본은 B 를 찾자마자 (KNVE)")
    ap.add_argument("--mask-tail", type=float, metavar="초",
                    help="통합 모드: B 가 끝난 뒤 물소리를 이만큼 더 내고 잦아들게 한다 (기본 1.5초, 0.3~5초)")
    ap.add_argument("--mask-fade-long", action="store_true", help="통합 모드: 물소리가 잦아드는 시간을 두 배로 (629 ms)")
    ap.add_argument("--number-level", action="store_true",
                    help="통합 모드: 줄어든 dB 를 설계서 2판의 셈으로 낸다 (상쇄가 없을 때 = 평균 파형 x J4 크기 비율). "
                         "방에 다른 소리가 있으면 낮게 읽는다. 기본은 평균 파형과 닮은 몫만 되돌려 견주는 셈")
    ap.add_argument("--cancel-at-lock", action="store_true",
                    help="통합 모드: 상쇄도 B 를 찾자마자 시작한다 (그렇게 만든 자료가 있어야 한다. 보드에서 확인하기 전에는 쓰지 않는다)")
    ap.add_argument("--simple", action="store_true",
                    help="통합 모드 / --replay: 그래프 3개짜리 화면 (① 수음 파형 ② 수음과 역위상 ③ 주파수별 변화: 상쇄로 줄어든 "
                         "만큼과 마스킹 음으로 늘어난 만큼). 화면의 글도 줄인다. 주지 않으면 지금까지의 화면 그대로다")
    ap.add_argument("--speaker-off", action="store_true",
                    help="통합 모드: 스피커를 끈 채로 시작한다 (화면의 단추나 S 키로 켠다. KS 0. 2026-11-30 의 펌웨어 소스부터)")
    ap.add_argument("--hold", type=float, metavar="초",
                    help="통합 모드: 이어 가기. 보드가 소변음을 놓쳐도 이 시간 동안 자리를 이어 간다 (0.25~5초. 주변 소리에 잠깐 덮여도 "
                         "물소리가 끊기지 않는다. KH. 2026-11-30 의 펌웨어 소스부터: 보드의 펌웨어가 모르면 콘솔에 알리고 이 선택 없이 돈다)")
    ap.add_argument("--cancel-hold", type=float, metavar="초",
                    help="통합 모드: --hold 가운데 상쇄 출력까지 이어 내는 시간 (기본 0.75초 또는 --hold, 0.25초 ~ --hold)")
    ap.add_argument("--search-stagger", action="store_true",
                    help="통합 모드: 보드에 엇갈려 찾기를 청한다 (KO 의 flags 4: 못 찾은 동안 훑는 자리를 한 번 걸러 4행 옮긴다. "
                         "2026-11-25 의 펌웨어 소스에만 있다. 보드의 펌웨어가 모르면 콘솔에 알리고 이 선택 없이 돈다. "
                         "화면은 달라지지 않는다. 보드에서 확인하기 전에는 쓰지 않는다)")
    ap.add_argument("--request-stream", action="store_true",
                    help="firmware_anc 에 화면용 스트림만 청한다 (X, PV 를 보낸다: 4채널을 절반 속도 26 kHz 로. "
                         "판정은 PC. 시연 펌웨어에는 쓰지 않는다)")
    ap.add_argument("--raw-stream", action="store_true",
                    help="원본 스트림 펌웨어(firmware 의 portenta_h7_m7)에서 52 kHz 그대로 받는다 (명령을 보내지 않는다)")
    ap.add_argument("--h7-mask", type=float, default=0.0, metavar="초",
                    help="firmware_anc 의 LVC 모드: 보드가 소변을 판정하면 이 시간 동안 스피커로 물소리를 낸다 "
                         "(--mask-noise 면 마스킹 잡음: LV). 판정은 보드가 하고 화면은 그 결과와 파형을 같이 보여 준다 (2~60초)")
    ap.add_argument("--mask-noise", action="store_true", help="물소리 대신 마스킹 잡음을 낸다 (통합 모드, --h7-mask)")
    ap.add_argument("--mask-clip", metavar="JSON", help="물소리 파일 (기본: firmware_anc/trial/nature_mask_spk.json)")
    ap.add_argument("--mask-hp", type=float, default=1000.0, help="마스킹 잡음의 아래쪽 끝 (Hz, 300~3000. --mask-noise 일 때만)")
    ap.add_argument("--mask-db", type=float, default=2.0, help="물소리 / 마스킹 잡음의 레벨 (dB, -18~12, 기본 2)")
    ap.add_argument("--seconds", type=float, default=0.0, help="이 시간이 지나면 끝낸다 (0 = 끌 때까지)")
    ap.add_argument("--quit-at-end", action="store_true", help="--wav / --replay 가 끝나면 창을 닫는다")
    ap.add_argument("--window", metavar="가로x세로", help="창 크기 (예: 1280x720). 안 주면 화면에 맞춘다")
    ap.add_argument("--full", action="store_true", help="전체 화면으로 시작 (F11 로 바꾼다)")
    ap.add_argument("--shot", metavar="PNG", help="끝낼 때 화면을 그림 파일로 남긴다")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    if a.replay and (a.port or a.wav):
        ap.error("--replay 는 --port, --wav 와 같이 쓰지 않는다 (받아 둔 기록만 다시 본다)")
    if not a.replay and bool(a.port) == bool(a.wav):
        ap.error("--port 와 --wav 가운데 하나를 고른다")
    if not 200 <= a.cutoff <= 1000:
        ap.error("--cutoff 는 200 ~ 1000 Hz")
    modes = [name for name, on in (("--h7-mask", a.h7_mask), ("--request-stream", a.request_stream),
                                   ("--raw-stream", a.raw_stream)) if on]
    if len(modes) > 1:
        ap.error("--h7-mask, --request-stream, --raw-stream 가운데 하나만 고른다")
    if modes and (a.wav or a.replay):
        ap.error(f"{modes[0]} 은 보드에서 받을 때만 쓴다 (--port)")
    # --port 만: 보드가 상쇄하고 물소리를 내는 통합 모드. --replay: 그 모드로 받아 둔 기록을 같은 화면으로 다시 본다
    integrated = (bool(a.port) and not modes) or bool(a.replay)
    if a.loop and not a.replay:
        ap.error("--loop 는 --replay 와 같이 쓴다")
    if a.simple and not integrated:
        ap.error("--simple 은 통합 모드(--port 만 줄 때)와 --replay 에서만 쓴다")
    if a.record is not None and not (a.port and integrated):
        ap.error("--record 는 통합 모드(--port 만 줄 때)에서만 쓴다")
    if a.search_stagger and not (a.port and integrated):    # 보드에 보내는 선택이다: 기록 다시 보기와 다른 모드에서는 받지 않는다
        ap.error("--search-stagger 는 통합 모드(--port 만 줄 때)에서만 쓴다")
    if a.speaker_off and not (a.port and integrated):
        ap.error("--speaker-off 는 통합 모드(--port 만 줄 때)에서만 쓴다")
    if (a.hold is not None or a.cancel_hold is not None) and not (a.port and integrated):
        ap.error("--hold / --cancel-hold 는 통합 모드(--port 만 줄 때)에서만 쓴다")
    if a.cancel_hold is not None and a.hold is None:
        ap.error("--cancel-hold 는 --hold 와 같이 쓴다")
    if a.hold is not None and not 0.25 <= a.hold <= 5.0:
        ap.error("--hold 는 0.25~5초")
    if a.cancel_hold is not None and not 0.25 <= a.cancel_hold <= a.hold:
        ap.error("--cancel-hold 는 0.25초 ~ --hold")
    only = [name for name, on in (("--mask-late", a.mask_late), ("--mask-tail", a.mask_tail is not None),
                                  ("--mask-fade-long", a.mask_fade_long), ("--cancel-at-lock", a.cancel_at_lock),
                                  ("--table", a.table), ("--number-level", a.number_level)) if on]
    if only and not integrated:
        ap.error(f"{', '.join(only)} 은 통합 모드(--port 만 줄 때)에서만 쓴다")
    if integrated and a.profile:
        ap.error("--profile 은 통합 모드에서 쓰지 않는다 (--wav 나 다른 모드 옵션과 같이 쓴다)")
    if a.mask_tail is not None and not 0.3 <= a.mask_tail <= 5.0:
        ap.error("--mask-tail 은 0.3~5초")
    if integrated and not -18 <= a.mask_db <= 12:
        ap.error("--mask-db 는 -18~12 dB")
    if a.mask_noise and a.mask_clip:
        ap.error("--mask-noise 와 --mask-clip 가운데 하나만 준다")
    if a.h7_mask and not (2 <= a.h7_mask <= 60 and 300 <= a.mask_hp <= 3000 and -18 <= a.mask_db <= 12):
        ap.error("--h7-mask 는 2~60초, --mask-hp 는 300~3000 Hz, --mask-db 는 -18~12 dB")
    if a.window:
        try:
            w, h = a.window.lower().split("x")
            a.window = (int(w), int(h))
            if a.window[0] < 1024 or a.window[1] < 640:
                raise ValueError
        except ValueError:
            ap.error("--window 는 가로x세로 (예: 1280x720). 1024x640 보다 작으면 글이 들어가지 않는다")
    try:
        import live_demo as L
        import runtime as R
    except ImportError as e:
        print(f"필요한 패키지가 없습니다 ({e}).  {PIP_HINT}")
        return 2
    if a.template and a.profile:
        ap.error("--template 과 --profile 가운데 하나만 준다")
    K = plan = clip = None
    h7_clip = bool(a.h7_mask) and not a.mask_noise          # 보드가 판정하는 모드도 기본은 물소리다
    if integrated or h7_clip:
        K = load_link()
        if K is None:
            print("통합 모드에 필요한 파일이 없습니다 (firmware_anc\\trial\\host\\known_link.py)." if integrated else
                  "물소리를 보내는 데 필요한 파일이 없습니다 (firmware_anc\\trial\\host\\known_link.py). "
                  "마스킹 잡음으로 하려면 --mask-noise")
            return 2
    if integrated:
        # 보드에 보낼 것을 창을 띄우기 전에 파일만으로 확인한다: 없거나 서로 맞지 않으면 무엇을 돌려야 하는지 알리고 끝낸다
        # 엇갈려 찾기(--search-stagger)는 청했을 때만 넘긴다: 청하지 않으면 load_plan 을 부르는 꼴이 지금까지와 같다
        more = {"search_stagger": True} if a.search_stagger else {}
        if a.hold is not None:                              # 이어 가기도 청했을 때만 넘긴다
            more["hold_s"] = a.hold
            if a.cancel_hold is not None:
                more["cancel_hold_s"] = a.cancel_hold
        try:
            plan = K.load_plan(a.table, a.template, a.mask_clip, noise=a.mask_noise, mask_db=a.mask_db,
                               mask_hp=a.mask_hp, cutoff=a.cutoff, mic=a.mic, early=not a.mask_late,
                               tail_s=K.DEFAULT_TAIL_S if a.mask_tail is None else a.mask_tail,
                               long_fade=a.mask_fade_long, cancel_at_lock=True if a.cancel_at_lock else None, **more)
        except K.PlanError as e:
            print(e)
            return 2
        for line in plan.info:
            print(line)
        if a.record:                                # 준 폴더에 이미 기록이 있으면 창을 띄우기 전에 알린다 (덮어쓰지 않는다)
            taken = [name for name in ("raw.bin", "lines.txt") if os.path.exists(os.path.join(a.record, name))]
            if taken:
                print(f"기록 폴더에 이미 {' / '.join(taken)} 이 있습니다: {os.path.abspath(a.record)}  (다른 폴더를 준다)")
                return 2
        if not a.replay:
            print("보드 준비에 15초쯤 걸린다 (물소리를 처음 보낼 때는 25초쯤).", flush=True)
        a.template = str(plan.template_path)
    else:
        if h7_clip:
            try:
                clip = K.load_clip(a.mask_clip)
            except K.PlanError as e:
                print(e)
                return 2
        if not a.template and not a.profile:
            # 기본: 시연 스피커로 받은 녹음의 평균. 없으면 휴대폰 때의 평균, 그것도 없으면 예전의 표
            a.template = next((path for path in (TEMPLATE, TEMPLATE_OLD) if os.path.isfile(path)), None)
    try:
        if a.template:
            known = KnownB.from_template(a.template, a.cutoff, a.mic - 1)
        else:
            if a.mic != 2:
                ap.error("--mic 은 평균 파형(--template)을 쓸 때만 고른다 (예전의 표에는 J2 의 역위상만 있다)")
            known = KnownB(a.profile or PROFILE, a.cutoff)
    except (OSError, ValueError, KeyError) as e:
        print(f"B 의 표를 읽지 못했습니다: {e}")
        return 2
    arr = R.load_array_config()
    if a.wav:
        if not os.path.isfile(a.wav):
            print(f"녹음 파일이 없습니다: {a.wav}")
            return 2
        src = L.WavSource(a.wav, gains=None, rate=a.rate, realtime=True)
        if src.nch != 4:
            print("4채널 녹음이 필요합니다 (J4 로 B 위치를 찾고 J2 에 역위상을 더한다).")
            return 2
        fs = src.fs
        # 파일 이름은 콘솔에만 적는다. 화면의 오른쪽 위에는 '녹음 다시 보기' 와 길이만 나온다 (run_gui 의 source_text)
        print(f"녹음 다시 보기: {os.path.abspath(a.wav)} ({src.nch}채널, {fs:,.0f} Hz, {src.frames / fs:.1f}초)", flush=True)
    else:
        # 화면용 스트림(PV)은 보드가 두 프레임씩 평균해 절반만 보낸다: 원본 전부(625 kB/s)는 이 펌웨어의 USB 가
        # 실시간의 82% 로만 내보내 화면이 점점 밀린다 (2026-11-23). 절반(312 kB/s)이면 밀리지 않는다
        fs = float(arr["fs"]) / (1.0 if a.raw_stream else 2.0)
        if a.replay:
            # 받아 둔 기록을 다시 본다. 보드에서 받을 때와 같은 MuxReader 가 포트 대신 그 기록을 실제 속도로 받는다
            path = find_replay(a.replay)
            if not os.path.isfile(path):
                print(f"기록 파일이 없습니다: {path}")
                return 2
            try:
                replay = Replay(path, fs)
            except OSError as e:
                print(f"기록 파일을 읽지 못했습니다: {path} ({e})")
                return 2
            if not replay.frames:
                print(f"이 파일에는 화면용 스트림의 프레임이 없습니다: {path}  (통합 모드에서 --record 로 남긴 raw.bin 이어야 한다)")
                return 2
            print(f"기록 다시 보기: {path} · {replay.frames / fs:.1f}초 (프레임 {replay.frames:,}개, 글줄 {replay.texts}개). "
                  "보드에는 아무것도 보내지 않는다.", flush=True)
            for text in replay.head_lines():
                if text.startswith("SD1 "):         # 그 기록을 받을 때의 설정이 지금의 파일과 같은가 (다르면 알리기만 한다)
                    try:
                        K.check_first_status(text, plan)
                    except K.BoardRefused as e:
                        print(f"[주의] 이 기록은 지금과 다른 설정으로 받은 것이다 ({e})", flush=True)
                    break
            start = (plan.start_command + "\n").encode("ascii")
            src = mux_reader_class(L, K)(REPLAY_PORT, fs, start, setup=lambda ser, report, stopped: start,
                                         replay=replay, loop=a.loop)
        elif integrated:
            start = (plan.start_command + "\n").encode("ascii")
            told = set()                            # 엇갈려 찾기에 대해 콘솔에 이미 적은 말 (포트를 다시 열어도 한 번만)

            def setup(ser, report, stopped):
                """포트를 열 때마다: 보드 확인 -> 설정 -> 자료 -> 물소리 (X 와 USB 끊김이 보드의 자료를 지운다).
                엇갈려 찾기를 청했으면 보드가 받았는지를 콘솔에만 적는다 (화면의 글은 그대로다)."""
                result = K.upload(ser, plan, report, stopped)
                if a.hold is not None:
                    on = isinstance(result, dict) and bool(result.get("hold"))
                    note = (f"이어 가기를 켰다 (보드가 KH {plan.hold_ms} {plan.cancel_ms} 를 받았다)" if on
                            else getattr(K, "NO_HOLD", "보드의 펌웨어에 이어 가기가 없다: 이 선택 없이 그대로 돈다"))
                    if note not in told:
                        told.add(note)
                        print(f"[보드] {note}", flush=True)
                if a.search_stagger:
                    on = isinstance(result, dict) and bool(result.get("search_stagger"))
                    note = ("엇갈려 찾기를 켰다 (보드가 KO 의 flags 4 를 받았다)" if on
                            else getattr(K, "NO_STAGGER", "보드의 펌웨어에 엇갈려 찾기가 없다: 이 선택 없이 그대로 돈다"))
                    if note not in told:
                        told.add(note)
                        print(f"[보드] {note}", flush=True)
                return start

            record = None if a.record is None else StreamRecord(a.record or None)
            src = mux_reader_class(L, K)(a.port, fs, start, setup=setup,
                                         first_status=lambda text: K.check_first_status(text, plan), record=record)
        elif h7_clip:
            command = K.lv_command(clip, a.mask_db, a.h7_mask)

            def setup(ser, report, stopped):
                """포트를 열 때마다: 보드에 이 물소리가 있는지 보고 없으면 보낸다 (처음 한 번, 8초쯤)."""
                K.select_clip(ser, clip, a.mask_db, report, stopped)
                return command

            src = mux_reader_class(L, K)(a.port, fs, command, setup=setup)
        elif a.h7_mask:
            command = b"LV %d %.1f %d\n" % (round(a.mask_hp), a.mask_db, round(a.h7_mask))
            src = mux_reader_class(L)(a.port, fs, command)
        elif a.request_stream:
            src = mux_reader_class(L)(a.port, fs, b"PV\n")
        else:
            src = L.Reader(a.port, 2000000, np.ones(4, dtype=np.float32), fs)
    try:
        scope = Scope(known, fs)
    except ValueError as e:
        print(f"[오류] {e}")
        return 2
    scope.pc_fit = not integrated       # 통합 모드에서는 PC 가 역위상을 맞춰 더해 보지 않는다 (보드가 실제로 한다)
    scope.rule = "level" if a.number_level else NUMBER_RULE
    engine = None
    try:
        if a.h7_mask or integrated:
            raise RuntimeError("보드가 판정한다")
        cfg = R.load_config(None)
        engine = R.DecisionEngine(cfg, R.load_detectors(cfg), mics=arr["mics"], zone=arr["zone"])
        print("판정 모델을 준비하는 중 (몇 초 걸린다)", flush=True)
        engine.warmup()
    except Exception as e:              # 모델이 없어도 파형과 자리는 본다
        engine = None
        if not (a.h7_mask or integrated):
            print(f"[주의] 소변 판정 모델을 읽지 못했습니다 ({e}). 소리 자리 점은 흰색으로 둡니다.")
    try:
        return run_gui(a, src, scope, arr, engine, link=K if integrated else None, plan=plan, watch=watch)
    finally:
        src.close()                     # 보드에서 받던 것이면 닫을 때 X 를 보내 대기 상태로 돌려놓는다


if __name__ == "__main__":
    sys.exit(main())
