# 현장 도구 (firmware_anc\trial\onsite)

총통합본(통합 화면 `detector\demo_scope.py` + 보드의 상쇄 / 물소리)을 보드에서 점검할 때 쓰는 도구와 점검표다.
2026-11-25 새벽에 작업용 임시 폴더에 있던 것을 여기로 옮겼다 (PC 를 다시 켜도 남는다). 차례와 통과 기준은 `CHECKLIST.md` 에 있다.

PowerShell 창을 새로 열 때마다 먼저:
```
Set-Alias python C:\Users\sinda\.venvs\manner\Scripts\python.exe
$O = "C:\Users\sinda\manner\firmware_anc\trial\onsite"
```
그 뒤로는 어느 폴더에서나 `python $O\view_check.py VIEW_20261124_211604` 처럼 친다. 기록 폴더와 파일은 경로로 주거나 이름만 준다:
이름만 주면 `firmware_anc\trial` (스피커 경로 파일은 `trial\takes` 도) 에서 찾는다.

## 도구 (점검표의 차례대로)

| 점검표 | 도구 | 포트 | 하는 일 |
|---|---|---|---|
| 1번 | `silent_check.py [COM6] [초]` | **연다** | 소리 없이 보드 확인: `X`, `?`, `S`, `KO`, 표와 물소리 올리기, `KNVE` 로 N초 듣기, 프레임 번호 / 글줄 / `SD1` 값, `X` 로 끝내기 |
| 2번, 부록 B | `listen_check.py [TAKES 폴더] [경로.npz] [평균 파형.npz]` | 열지 않는다 | `run_takes_anc.py --listen` 이 남긴 기록에서 J2 의 저역이 몇 dB 줄었나. 인자가 없으면 가장 최근의 기록 |
| 3번 | `path_shift.py <앞.npz> <뒤.npz>` | 열지 않는다 | 잰 스피커 경로 둘이 몇 프레임, 몇 dB 다른가 (리셋 앞뒤) |
| (점검표에 없다) | `view_record.py [COM6] [초]` | **연다** | 화면 없이 통합 모드를 켜고 N초를 `trial\VIEW_<시각>` 에 남긴다. 11-24 21:16 의 기록을 만든 도구다. 화면(`demo_scope.py --record`)을 쓸 수 없을 때만 쓴다 |
| 8번 | `view_check.py <VIEW 폴더> [평균 파형.npz]` | 열지 않는다 | 재생마다 찾은 때 / 물소리 / 상쇄 / 꼬리, J2 의 대역별 감소 (상쇄 전 구간이 눈금) |
| 8번 | `view_number.py [VIEW 폴더] [셈]` | 열지 않는다 | 화면이 내는 "줄어든 dB" 를 화면 없이 다시 셈하고 `view_check.py` 의 값과 견준다 (`detector\demo_scope.py` 의 셈을 그대로 부른다) |
| 8번 | `view_path_check.py <VIEW 폴더> [경로.npz] [클립 이름]` | 열지 않는다 | 기록 속의 물소리로 "잰 스피커 경로가 아직 맞는가" 를 본다 |
| 8번, 9번 | `view_align.py <VIEW 폴더>` | 열지 않는다 | 재생마다 찾은 때와, 찾는 격자(8행)에서 어긋난 행 수 |
| 9번 | `view_onset.py <VIEW 폴더> <찾은 초> ...` | 열지 않는다 | 찾은 때 앞뒤의 J4 / J2 크기를 0.25초씩 (그때 방이 조용했나) |

- 포트를 여는 것은 `silent_check.py` 와 `view_record.py` 둘뿐이다. 보드에서는 리드만 돌린다. firmware_anc 가 올라간 보드의 포트에만 쓴다.
  (점검표의 다른 명령 가운데 포트를 여는 것: `trial\run_takes_anc.py`, `detector\demo_scope.py --port`. 이 폴더의 것이 아니다.)
- 나머지는 파일만 읽는다. `trial\host` 나 `detector` 의 모듈을 부르는 도구(`view_check`, `view_number`, `view_path_check`, `view_align`, `listen_check`)는
  시작할 때 그 프로세스에서 진짜 포트를 막아 둔다 (`onsite_common.block_port`): 통합 화면이 포트를 쓰는 동안에 돌려도 된다.
- 같이 쓰는 모듈: `onsite_common.py` (자리, 포트 막기, 이름 찾기), `lockdata.py` (기록 읽기), `masker.py` (보드가 낸 물소리 되살리기).
  자리는 모두 파일의 자리에서 구한다: 어느 폴더에서 돌려도 같다. numba 의 캐시는 `%TEMP%\manner_onsite_numba` 에 생긴다.
- `silent_check.py` 와 `view_record.py` 에는 `--search-stagger` 가 없다 (늘 지금까지와 같은 값만 보낸다). 그 선택은 `demo_scope.py` 와 `run_takes_anc.py --listen` 에 있다 (점검표 부록 A).

## 펌웨어 이미지 (firmware\)

`firmware\flashed_20261124_2107.bin` 은 2026-11-24 20:19 에 빌드해 21:07 에 보드에 올린 firmware_anc (env `sound_detect`) 의 이미지다
(747,256 바이트, sha256 은 옆의 `flashed_20261124_2107.sha256.txt`). 보드에서 돌려 본 통합 모드의 이미지는 이것 하나다 (조용한 점검, 기록 `VIEW_20261124_211604`).
`firmware_anc\.pio\build\sound_detect\firmware.bin` 은 이제 이 이미지가 아니다: 2026-11-25 04:10 에 빌드한 새 이미지이고
(747,496 바이트, sha256 863fb697…), "엇갈려 찾기"(`KO` 의 flags 4)가 더해졌으며 보드에서 한 번도 돌지 않았다. 지금 `pio run -t upload` 를 하면 그 새 이미지가 올라간다.
두 소스의 차이는 `firmware\new_source_since_flashed.diff` 에 있다 (세 파일. 저장소 맨 위에서 Git Bash 로 `patch -R -p1 --binary < firmware_anc/trial/onsite/firmware/new_source_since_flashed.diff`
하면 올라가 있는 이미지의 소스가 된다. 임시 사본에서 해 보고 바이트까지 같은 것을 봤다. 저장소의 소스는 건드리지 않았다).
`.gitignore` 의 `*.bin` 때문에 이 .bin 은 git 에 잡히지 않는다 (디스크에는 있다. 저장소에 넣으려면 `git add -f`).

**2026-11-30 에 덧붙임.** `firmware_anc\.pio\build\sound_detect\firmware.bin` 은 이제 2026-11-30 16:52 에 빌드한 이미지다
(748,480 바이트, sha256 512de506…, 사본 `firmware\built_20261130.bin` 과 `built_20261130.sha256.txt`). 11-25 의 것에 "이어 가기"(`KH`)와
"스피커 끄기 / 켜기"(`KS`)가 더해졌다 (`CHECKLIST.md` 부록 D). **2026-11-30 17:15 에 이 이미지를 보드에 올렸다** (소리 없는 점검만 통과했다.
소리를 틀어서는 아직 보지 않았다). 11-25 04:10 의 이미지와 그때의 소스 세 파일,
PC 쪽 세 파일은 `before_hold\` 에 있다 (`firmware_20261125_0410.bin`, `KnownSourceSync.h`, `KnownSourcePlayer.h`, `SoundTransport.inc`,
`known_link.py`, `sim_board.py`, `demo_scope.py`). 그 전까지 보드에 올라가 있던 것은 11-24 21:07 의 이미지다 (아래의 차례로 되돌린다).

**2026-11-30 18:00 에 덧붙임. 지금 보드에 올라가 있는 것은 `firmware\built_20261130c.bin` 이다** (749,728 바이트, sha256 2c07a09f…).
17:15 의 이미지에 SDRAM 읽기 타이밍 고침 (켤 때 RPIPE 1), 클립 확인의 두 번 읽기, 진단 명령 `KR` / `KCP` 가 더해졌다 (`CHECKLIST.md` 부록 E).
그날 저녁 "보드 연결이 안 된다" (`ERR KCJ`) 의 원인이 SDRAM 읽기였고 11-24 의 이미지도 같았다: **11-24 의 이미지로 되돌리면 그 문제가 다시 난다.**
되돌리는 것은 `pio run -t nobuild -t upload` 로도 된다 (빌드 폴더의 `firmware.bin` 을 올릴 파일로 바꿔 놓고. 11-30 에 이 방법으로 두 이미지를 오갔다).
고치기 전의 소스 두 파일은 `before_reread\` 에 있다.

올라가 있던 이미지로 되돌리는 차례 (리드만 한다. 이 명령은 적어만 두었고 돌려 본 적이 없다):

1. 통합 화면 등 포트를 쓰는 프로그램을 모두 끈다.
2. 파일 확인: `(Get-FileHash -Algorithm SHA256 $O\firmware\flashed_20261124_2107.bin).Hash` 가 `B0CCC9E141EB87593AAE5FF551EEFCB908F2F5A6ED2C2CAAB18BE9130DACF6C3` 이어야 한다.
3. 보드를 부트로더로 넣는다: RESET 을 빠르게 두 번 누른다 (초록 LED 가 천천히 밝아졌다 어두워졌다 한다. Arduino 문서의 방법이다).
4. 올린다:
   ```
   & "C:\Users\sinda\.platformio\packages\tool-dfuutil-arduino\dfu-util.exe" -d 0x2341:0x035b -a 0 -s 0x08040000:leave -D "C:\Users\sinda\manner\firmware_anc\trial\onsite\firmware\flashed_20261124_2107.bin"
   ```
5. 끝나면 보드가 스스로 다시 켜진다 (`:leave`). 점검표 1번부터 다시 한다.

이 명령은 `pio run -e sound_detect -t upload` 가 이 보드에 하는 일에서 파일만 바꾼 것이다. 근거: `firmware_anc\platformio.ini`
(`sound_detect` -> `portenta_h7_m7`, `platform = ststm32@20.0.0`, `upload_protocol = dfu`), 보드 정의(`hwids` 0x2341:0x035b, `offset_address` 0x08040000),
그리고 플랫폼의 `builder\main.py`: 올리기 전에 COM 포트를 1200 bps 로 한 번 열어 부트로더로 넣고 (`use_1200bps_touch`),
`tool-dfuutil-arduino\dfu-util -d 0x2341:0x035b -a 0 -s 0x08040000:leave -D <firmware.bin>` 을 부른다. 손으로 할 때는 1200 bps 대신 RESET 두 번이다.
실제로 찍히는 줄을 보고 싶으면 `pio run -e sound_detect -t upload -v` 의 출력에 있다 (단, 그것은 새 이미지를 올린다).

## 확인한 것과 하지 않은 것 (2026-11-25 05:40, 07:20 에 다시, 보드 없이)

- 파일만 읽는 도구 일곱은 원본과 같은 입력(`VIEW_20261124_211604`, `takes\speaker_path_*.npz`, `TAKES_20261124_180018`)으로 원본과 같은 출력을 냈다.
  `listen_check.py` 만 (3)번 표의 머리글 낱말이 다르고 수는 같다. `view_number.py` 는 `detector\demo_scope.py` 를 부르므로 그 파일이 바뀌면 값도 따라 바뀐다.
- 포트를 여는 두 도구는 포트를 막아 놓고 돌려, 보낼 자료를 읽고 포트를 여는 줄에서 멈추는 것까지만 봤다. **이 폴더의 파일로 보드에서 돌려 본 것은 하나도 없다.**
- 원본과 달라진 것: 자리를 파일의 자리에서 구한다 / 이름만 줘도 `trial` 에서 찾는다 / 인자가 없으면 쓰는 법을 적는다 / 콘솔 글의 "B" 를 "소변음" 으로 /
  `view_record.py` 는 기록 폴더를 포트가 열린 뒤에 만든다 (포트 이름이 틀려도 빈 `VIEW_*` 폴더가 남지 않는다) / `listen_check.py` 의 인자에 기본값.
