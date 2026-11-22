# 문밖 한 지점에서 소변음 감쇠를 시험하는 방법

Portenta H7에 `urine_anc` 펌웨어를 올리고, PC에서 기존 소변 분류기를 실행한다. PC는 소변 판정의 지속 시간을 확인하고 H7에 켜기·끄기만 보낸다. H7은 음원 가까이에 둔 마이크의 **현재** 신호에 보정 필터를 적용해 PCM5102로 보낸다. 보정값은 스피커와 문밖 측정 지점의 실제 배치에서 구한다.

## 배치

- J1을 변기 커버의 테스트 음원 가까이에 두고, J2를 문밖에서 줄이고 싶은 한 사람의 귀 위치에 둔다. 이 예에서 J1은 기준 마이크, J2는 줄어든 소리를 확인할 마이크다. 다른 채널을 쓰면 아래 두 채널 번호도 함께 바꾼다.
- 시연용 블루투스 스피커를 변기 쪽에 두고 준비한 소변음과 비교음을 재생한다. 상쇄음은 H7 → PCM5102 → 앰프에 유선 연결한 별도 스피커가 낸다. 분류기는 마이크에 소리가 도착한 시점부터 듣는다.
- 커버 아래와 높이 2 m 배치를 비교할 때는 유선 스피커만 옮긴다. 블루투스 스피커의 위치와 재생 볼륨, 마이크 위치, 앰프 볼륨, 문 열림 정도는 한 배치를 시험하는 동안 고정한다.
- 소리가 문틈이나 개구부를 주로 통과한다면 그 근처도 스피커 위치 후보가 된다. 문밖 한 점의 감쇠와 여러 사람 위치의 감쇠를 각각 확인한다.

## 1. 펌웨어 준비

기존 저지연 모니터와 별도의 PlatformIO 빌드다. 준비한 배치에서 측정을 시작할 때 H7에 올린다. 아래 명령은 이 PC의 PowerShell 기준이다.

```powershell
Set-Location "$env:USERPROFILE\manner\firmware"
& "$env:USERPROFILE\.platformio\penv\Scripts\pio.exe" run -e urine_anc
```

보드를 USB로 연결하고 RESET을 두 번 눌러 초록 LED가 천천히 깜빡이면 실행한다.

```powershell
$dfu = "$env:USERPROFILE\.platformio\packages\tool-dfuutil-arduino\dfu-util.exe"
& $dfu -d 2341:035b -a 0 -s 0x08040000:leave -D ".pio\build\urine_anc\firmware.bin"
```

## 2. 두 소리 경로 측정

시리얼 모니터를 닫고 프로젝트 검출기 폴더에서 실행한다. 여기서는 커버 아래 스피커 배치를 `under`로 부른다. 실제 COM 포트가 바뀌면 `COM6`를 바꾼다.

```powershell
Set-Location "$env:USERPROFILE\manner\detector"
$py = "$env:USERPROFILE\.venvs\manner\Scripts\python.exe"
```

**첫 번째 측정**은 변기 쪽에서 물소리 녹음을 연속해서 재생하면서 시작한다. H7 스피커는 조용하고 J1·J2가 같은 시간을 기준으로 원음을 받는다. 중간 이후에도 물소리가 있어야 별도 검증 구간으로 쓸 수 있다.

```powershell
& $py anc_measure.py primary under-primary.wav --port COM6 --ref 1 --error 2 --seconds 10
```

**두 번째 측정**은 물소리 재생기를 끄고 같은 위치에서 시작한다. 이 명령이 H7 스피커로 작은 시험 잡음을 내보낸다. J2로 전달되는 소리와 J1로 되돌아오는 소리를 함께 잰다. 측정마다 생기는 WAV와 같은 이름의 `.wav.json`을 함께 둔다.

```powershell
& $py anc_measure.py secondary under-secondary.wav --port COM6 --ref 1 --error 2 --seconds 10
& $py anc_fit.py under-primary.wav under-secondary.wav --output under-filter.json
```

필터를 만드는 데 쓴 구간과 별도의 구간에서 예상 감쇠와 스피커 소리가 기준 마이크로 돌아오는 정도를 검증한다. 예상 감쇠가 충분한 배치의 필터만 저장한다. 출력되는 예상 dB는 컴퓨터에서 계산한 값이다. 높이 2 m 배치에서는 파일명 앞의 `under-`를 `high-`로 바꾸고 두 측정을 다시 한다.

## 3. 판별과 실제 비교

선택한 필터와 같은 배치에서 실행한다.

```powershell
& $py live_demo.py --port COM6 --headless --mask-out anc --anc-filter under-filter.json
```

PC는 기존 모델의 소변 판정을 연속된 입력 창에서 확인한다. 0.5초 간격의 양성 판정 세 번이 1초에 걸쳐 이어져야 출력을 허용한다. 소변이 아닌 것으로 판정하거나 수음 누락이나 연결 끊김이 있으면 연속 시간을 다시 센다. 프로그램을 처음 켜면 첫 1초 창을 채우므로, 첫 창부터 양성이어도 가장 이른 활성화는 수음 시작 약 2초 뒤다. 3초 이상 이어지는 시연 음원으로 확인할 수 있다.

실제 효과를 확인할 때는 같은 물소리 녹음의 같은 부분을 같은 볼륨으로 반복 재생한다. 문밖 고정 위치에서 스피커가 꺼진 경우와 ANC가 켜진 경우의 같은 구간을 음압계나 고정 이득 녹음기로 비교한다. 가능하면 출입문 양옆과 다른 귀 높이에서도 비교한다. 문이나 스피커, 앰프 볼륨을 바꾸면 다시 측정한다.

## H7에서 소변과 방귀 직접 판별

`sound_detect` 빌드 또는 배포한 `SoundDetect.bin`을 사용한다. 보드가 켜지면 4채널을 수음하고, 1초 창에서 신호 변화가 가장 큰 마이크 하나를 골라 소변·방귀 모델을 각각 계산한다. 새 판정은 0.5초마다 나온다. 소변은 세 번 연속, 방귀는 한 번 임계값을 넘으면 표시한다. 소변은 초록 LED, 방귀는 파랑 LED다.

같은 detector 폴더에서 다음 명령 중 시험할 모드를 하나 실행한다.

```powershell
# 판정만 보기
& $py mcu_sound.py --port COM6

# 감지 중 J1의 현재 원음 듣기. +3 dB는 디지털 이득이다.
& $py mcu_sound.py --port COM6 --listen 1 --gain 3

# 2단계에서 얻은 실제 배치의 계수를 H7에 보내고 두 검출기로 상쇄를 제어하기
& $py mcu_sound.py --port COM6 --filter under-filter.json
```

실행 창을 바꿀 때 앞의 창은 Ctrl+C로 종료한다. 상쇄 모드에서는 기준 마이크와 스피커 볼륨을 보정 당시와 똑같이 유지한다. 필터는 RAM에 올라가므로 보드를 재시작하면 다시 보낸다. 순간적인 방귀는 검출할 때 음원이 이미 끝날 수 있다. 문밖 효과는 실제 같은 위치에서, 같은 음원을 같은 볼륨으로 틀고 상쇄를 켠 경우와 끈 경우를 측정해 확인한다.

## 소변을 1초 감지한 뒤 예측 역위상 출력하기

중앙 휴대폰과 고정된 네 마이크에서 시험한 프로필은 J1의 현재·과거 샘플로 16개 주파수 성분의 위상과 크기를 추적한다. J2까지 실측한 스피커 경로에는 96프레임의 디지털 출력 지연이 포함되어 있다. 소변 판정이 0.5초 간격으로 세 번 이어지면 H7은 보정한 위상과 크기로 PCM5102에 신호를 보낸다. 다음 판정이 음성이면 출력을 페이드아웃한다. MP3 재생 시점이나 내용은 H7에 전달할 필요가 없다.

```powershell
Set-Location "$env:USERPROFILE\manner\detector"
$py = "$env:USERPROFILE\.venvs\manner\Scripts\python.exe"
$dir = "$env:USERPROFILE\OneDrive\문서\ChatGPT\켑스톤\output\UrineANC\center_J2_1118"
& $py mcu_sound.py --port COM6 --urine-predict "$dir\urine_osc_anc.json"
```

위 명령으로 계수를 한 번 보내면 수음·분류·예측·스피커 출력은 모두 H7에서 실행된다. 보드를 재부팅한 뒤에는 같은 명령으로 RAM에 계수를 다시 올린다. 이 프로필은 소변 A와 현재 스피커·마이크 배치에서 얻은 실험값이다. 다른 배치에서 시험하려면 바뀐 배치의 원음 및 스피커 경로를 다시 녹음하고 `phase_calibration.py --help`에 표시된 방식으로 보정한다. 프로필에 기록한 감쇠량은 녹음을 이용한 예측치다.

같은 휴대폰 음원을 같은 위치·볼륨에서 두 번 재생하여 J2 음압을 비교할 수 있다. 첫 번째 실행에는 `--quiet-reference --log "$dir\off.txt"`, 두 번째 실행에는 `--log "$dir\on.txt"`를 붙인다. 각 실행이 끝나면 Ctrl+C로 무음 소변 판정에 돌아간다. 로그 파일은 새 이름을 쓴다. `METER`에는 0.25초마다 J1·J2의 대역별 RMS와 실제 디지털 출력 횟수 비율이 기록된다. 무음 기준 측정에서도 소변 판정은 켜질 수 있으며 이때 DAC 피크는 0이다. 이 측정이 설명하는 위치는 정사각형 모서리 J2다.

이번 소변 B 측정은 실제 기준 녹음과 예측 ANC 실행 로그를 아래처럼 비교한다. 파일에는 같은 음원·같은 볼륨으로 녹음한 기준·출력 구간이 필요하다. 두 재생의 시간 정렬 품질, 실제 DAC 출력 비율, 무음 구간의 차이를 함께 확인한다.

```powershell
& $py compare_meter.py "$dir\primary_B_take_150626.wav" "$dir\predictive_151803.txt"
```

## SoundHybrid에서 소변 ANC와 방귀 마스킹 사용

기존 배포 파일 `SoundDetect.bin`은 앞 절의 직접 판별 기능을 제공한다. 현재 프로젝트의 `sound_detect` 환경을 빌드하면 아래 하이브리드 펌웨어가 만들어진다. 배포 파일은 `SoundHybrid.bin`이다. H7이 소변·방귀 분류와 스피커 출력을 처리하고 PC는 설정과 결과 표시를 맡는다.

휴대폰을 1 m × 1 m 정사각형 중앙에 두고 시험한다. 마스킹 기준 레벨에 +3 dB를 적용하는 명령은 다음과 같다.

```powershell
Set-Location "$env:USERPROFILE\manner\detector"
$py = "$env:USERPROFILE\.venvs\manner\Scripts\python.exe"
& $py mcu_sound.py --port COM6 --hybrid --mask-gain 3 --zone-target center
```

소변은 0.5초 간격의 양성 판정 세 번이 이어졌을 때 보정된 ANC를 허용한다. **실제 배치에서 얻은 보정 파일을 불러오기 전에는 소변 판정 시 스피커가 무음이다.** 앞의 두 경로 측정과 검증으로 만든 파일이 준비되면 명령 끝에 `--filter under-filter.json`을 붙인다. 문밖의 감쇠량은 고정한 측정점에서 같은 음원·볼륨으로 ANC 전후를 실제 측정해 확인한다.

소변 ANC만 쓰려면 `& $py mcu_sound.py --port COM6 --urine-anc`로 실행한다. 이번 중앙 휴대폰 시험에서는 네 마이크를 모서리에 고정하고 J1을 기준, J2를 감쇠 측정점으로 사용한다. J2에서 검증된 보정 파일이 있을 때 `--filter`로 파일을 지정한다. 보정 파일 없이 실행하면 판정만 표시하고 스피커는 무음이다.

같은 마이크·스피커 배치와 볼륨에서 소변 검출에 연동된 역위상 출력을 재시험하려면 아래 명령을 쓴다. 두 실측 녹음으로 계수를 다시 계산해 H7의 RAM에 올린다. 판정 창에서 `action=anc`는 출력 요청, `output=1`은 출력 이득이 올라간 상태를 뜻한다. 이 배치의 직전 J2 비교에서 150~3,000 Hz 레벨은 출력을 켰을 때 0.35 dB 높았다.

```powershell
$trialDir = "$env:USERPROFILE\OneDrive\문서\ChatGPT\켑스톤\output\UrineANC\center_J2_1118"
& $py mcu_sound.py --port COM6 --urine-anc --sensitivity playback --zone-target center --trial-captures "$trialDir\primary_A.wav" "$trialDir\secondary.wav"
```

창을 닫은 뒤에도 H7은 소변 판정을 계속한다. 시험을 끝내고 무음 판정으로 돌아가려면 창에서 Ctrl+C를 누른 뒤 `& $py mcu_sound.py --port COM6 --urine-anc`를 실행한다. 보드를 재부팅하면 RAM의 시험 계수가 지워진다.

부팅 시 휴대폰·노트북 재생용 판정 기준을 사용한다. 모델의 소변 점수 기준은 약 45.1%에서 40.1%로, 방귀 점수 기준은 96%에서 94%로 조정했다. 소변의 3회 연속 조건은 두 기준에서 같다. 기존 기준을 쓰려면 `--sensitivity standard`, 재생용 기준으로 돌아가려면 `--sensitivity playback`을 붙인다.

방귀 판정은 약 0.8초의 마스킹 잡음을 재생한다. 소변과 방귀가 겹치면 마스킹을 우선한다. 출력 표시에서 `역위상`, `마스킹`, `무음`을 확인할 수 있다. 위 명령에 `--tone-test`를 붙이면 660 Hz와 880 Hz 시험음을 각각 0.25초 재생한다. `--speaker-test`를 붙이면 실제 방귀 검출 때와 같은 마스킹 잡음을 한 번 재생한다.

위치에 따라 제외하는 기능은 선택 사항이다. 아래 명령은 TDOA가 **확실하게 목표 구역 밖**으로 판단한 이벤트를 제외한다. 위치가 미확정이거나 신뢰도가 부족하면 소리 분류 결과로 진행한다.

```powershell
& $py mcu_sound.py --port COM6 --hybrid --mask-gain 3 --zone-gate --zone-target center
```

XY 좌표는 네 마이크가 `J1 J4 / J2 J3` 순서로 1 m 정사각형의 네 모서리에 있다는 전제를 쓴다. 정중앙이 `(0, 0)`이고, 입구에서 의자를 볼 때 오른쪽이 x+, 의자 쪽이 y+다. `center`는 `(0, 0)`, `cover`는 `(0, +20 cm)`를 중심으로 각각 ±15 cm 구역을 사용한다. 음원 높이는 마이크 평면 위 45 cm로 가정하며, 화면 XY는 이 높이와 채널 배치에 따른 추정값이다. 높이는 별도로 측정해 배치와 맞춰야 한다. 마이크를 문밖 측정 위치로 옮긴 경우에는 이 네 모서리 좌표 전제도 함께 확인한다.
