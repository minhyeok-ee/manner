# Portenta H7 시연 펌웨어 · 2026-11-20

> 저장소 배치: `firmware/` = 마스킹(기본, 소변 감지 후 정원음), `firmware_anc/` = ANC 실험, `firmware_manual/` = 수동 마스킹 시험. 세 프로젝트는 `firmware/lib` 의 라이브러리를 같이 쓴다.
> 빌드한 `.bin`, 시험 음원(mp3), 큰 녹음(wav / trace) 은 저장소에 넣지 않았다 (원본 보관: 2026-11-20 패키지). `.bin` 은 아래 빌드 명령으로 다시 만든다. `SHA256SUMS.txt` 도 그 패키지에만 있다.

현재 H7에 올린 파일은 `firmware/UrineGardenStandalone.bin`이다. 전원을 넣으면 네 마이크로 수음을 시작한다. 소변을 세 번 연속 판정하면 PCM5102에 연결한 유선 스피커로 빗소리와 새소리를 20초간 재생한다. 재생을 마치고 0.25초가 지나면 새 입력부터 판정을 다시 시작한다. 노트북이나 휴대폰의 재생 시작 신호는 필요 없다.

| 용도 | 올릴 펌웨어 | 수정할 소스와 다시 시작할 곳 |
| --- | --- | --- |
| 현재 시연 · 소변 감지 후 자동 마스킹 | [UrineGardenStandalone.bin](firmware/UrineGardenStandalone.bin) | [마이크·스피커 초기화](firmware/src/main.cpp) · [판정과 재생 연결](firmware/src/SoundTransport.inc) · [정원음 재생](firmware/src/GardenPlayer.h) |
| `02_urine_B.mp3` 동기식 ANC · 50% 출력 교차 시험 | [J4CrossoverTest.bin](firmware_anc/J4CrossoverTest.bin) | [ANC 소스](firmware_anc/src/) · [J4 보정값](firmware_anc/src/J4Calibration.h) · [교차 시험 실행기](firmware_anc/trial/run_anc.py) |
| 스피커만 점검하거나 같은 음량으로 수동 OFF/ON 비교 | [NatureMaskAudition.bin](firmware_manual/NatureMaskAudition.bin) | [수동 마스킹 소스](firmware_manual/src/) · [정원음 시험 실행기](firmware_manual/run_garden_mask.py) |

**마지막으로 보드에서 확인한 상태**는 `mode=urine_garden`, `garden_listening=1`, `fault=0`이었다. 업로드 후 관찰한 45초 동안 검출 횟수와 재생 프레임은 모두 0이었다. 이 버전에서 실제 소변 감지 직후 스피커로 정원음이 들리는지는 다음 시연에서 확인할 항목이다. 이전 수동 시험에서는 같은 레벨의 정원음이 마이크에 잡혔다. [내장 음원 검증](firmware/validation/garden_asset.json) · [기존 수음 데이터로 확인한 소변 판정](firmware/validation/detector_replay.json)

**보드가 무엇을 판정했는지 노트북에서 보려면** `detector/demo_view.py`를 쓴다. 보드가 USB로 내보내는 판정 줄을 받아 부스 평면도(TDOA 위치), 소변·방귀 확률, 정원음 재생 상태를 그린다. 보드로는 아무것도 보내지 않으므로 시연 중에 켜 두어도 된다. `mcu_sound.py` 같은 예전 PC 도구는 `X`·`L` 명령을 보내 보드를 시연 모드에서 빼내므로 이 펌웨어에는 쓰지 않는다. 화면에 아무것도 오지 않으면 H7의 RESET을 한 번만 누른다.

```powershell
$python = "$env:USERPROFILE\.venvs\manner\Scripts\python.exe"
& $python .\detector\demo_view.py --port COM6
```

## ANC를 다시 시도할 때

네 마이크는 부스 안에서 `J1  J4`가 뒤쪽, `J2  J3`가 문 쪽인 1 m 정사각형이었다. 휴대폰 음원은 중앙에 두었다. 아래 두 ANC 방식은 사용하는 기준 마이크와 보정값이 다르다.

1. **같은 B 음원으로 교차 시험을 이어갈 때**는 `firmware_anc/J4CrossoverTest.bin`을 사용한다. J4로 파일의 재생 위치를 찾고 J2에서 원음과 상쇄음을 합친 결과를 측정한다. 보정 당시의 배치·스피커 볼륨에서 비교하며, `READY A`와 `READY B`가 뜰 때마다 `audio/02_urine_B.mp3`를 0초부터 한 번씩 재생한다. 각 회차 안에서 무음과 50% 상쇄 출력을 교대한다. 두 회차에 공통으로 동기화된 구간이 짧으면 감쇠 판정을 보류한다.
2. **미리 아는 MP3 없이 마이크 입력을 예측하는 ANC**도 보존했다. 앞선 실험에서는 J1을 기준 마이크, J2를 측정 지점으로 사용했다. 같은 ANC 프로젝트의 [예측 제어 코드](firmware_anc/src/CausalResonators.h), [실측 보정 프로필](firmware_anc/predictive/urine_osc_anc.json), [당시 B 시험 결과](firmware_anc/predictive/predictive_B_comparison.json)를 함께 보관했다. 이 프로필은 당시 배치에서 얻은 값이고, 문밖에서 반복 가능한 감쇠는 확인되지 않았다.

다음 명령은 **나중에 시험할 때** 보관 폴더에서 여는 PowerShell용이다. 현재 PC의 Python 환경에는 시험 라이브러리가 설치되어 있다. 교차 시험 실행기의 포트는 COM6이다.

```powershell
$python = "$env:USERPROFILE\.venvs\manner\Scripts\python.exe"
& $python -B -u .\firmware_anc\trial\run_anc.py --crossover
```

J1/J2 예측 ANC를 선택한 경우에는 해당 프로필을 아래 명령으로 보드에 전송한다. 두 명령은 각각 독립된 시험이다.

```powershell
& $python -B -u .\firmware_anc\trial\host\mcu_sound.py --port COM6 --urine-predict .\firmware_anc\predictive\urine_osc_anc.json
```

스피커 위치나 볼륨이 달라져 J1/J2 예측 ANC를 다시 보정할 때는 [수음 도구](firmware_anc/trial/host/anc_measure.py)로 원음만 담은 `primary`와 스피커 시험음만 담은 `secondary`를 같은 배치에서 기록한다. [위상 보정 코드](firmware_anc/trial/host/phase_calibration.py)는 이 두 녹음으로 새 프로필을 계산한다.

## 다시 빌드하거나 현재 시연으로 돌아가기

보관 폴더에서 아래 명령을 실행하면 각 프로젝트의 `.pio/build/sound_detect/firmware.bin`이 생성된다. 세 프로젝트 모두 같은 `firmware/lib`의 검출 모델·CMSIS-DSP·TDOA 코드를 사용한다. 빌드 환경은 PlatformIO Core 6.2.0, `ststm32@20.0.0`, Arduino Mbed 4.6.0이다. PC 시험에는 Python 3.11과 [시험에 사용한 라이브러리](requirements.txt)를 썼다. 휴대폰 시험 음원의 이용 조건은 [음원 출처](firmware/AUDIO_CREDITS.txt)에 있다.

```powershell
$pio = "$env:USERPROFILE\.platformio\penv\Scripts\pio.exe"
& $pio run -d .\firmware -e sound_detect
& $pio run -d .\firmware_anc -e sound_detect
& $pio run -d .\firmware_manual -e sound_detect
```

빌드 없이 자동 마스킹 시연으로 복귀할 때는 H7의 RESET을 두 번 빠르게 눌러 부트로더에 진입한 뒤, 현재 PC에서 다음 명령으로 보관한 이미지를 올린다. ANC 교차 시험으로 바꾸려면 같은 명령의 마지막 파일만 `.\firmware_anc\J4CrossoverTest.bin`으로 바꾼다.

```powershell
$dfu = "$env:USERPROFILE\.platformio\packages\tool-dfuutil-arduino\dfu-util.exe"
& $dfu -d 2341:035b -a 0 -s 0x08040000:leave -D .\firmware\UrineGardenStandalone.bin
```

정원음은 `firmware/src/GardenClip.inc`에 들어 있다. 같은 기준 음원을 다시 인코딩할 때는 `firmware/tools/make_garden_asset.py`를 사용한다. 기존 시험과 동일한 전체 출력 +3 dB를 적용하며 자동 음량 조절은 사용하지 않는다. 보관본의 파일별 해시는 [SHA256SUMS.txt](SHA256SUMS.txt)에 있다.
