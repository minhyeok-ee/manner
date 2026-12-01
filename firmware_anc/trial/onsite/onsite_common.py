"""이 폴더(firmware_anc\\trial\\onsite)의 파일만 읽는 도구들이 함께 쓰는 것. 포트를 열지 않는다.
 - 자리: TRIAL (firmware_anc\\trial), HOST (trial\\host), DETECTOR (detector). 모두 이 파일의 자리에서 구한다:
   어느 폴더에서 돌려도 같다.
 - block_port(): 파일만 읽는 도구가 맨 먼저 부른다. 그 뒤로 그 프로세스는 진짜 포트를 열 수 없다 (열려고 하면 예외로 멈춘다).
   통합 화면이 포트를 쓰고 있는 동안에 돌려도 된다.
 - view_folder(이름), trial_file(이름, 폴더 ...): 인자로 받은 이름을 찾는다. 있는 경로면 그대로 쓰고, 없으면 trial 아래에서 찾는다.
 - numba 의 캐시는 임시 폴더로 보낸다 (저장소 안에 캐시 파일이 생기지 않는다. NUMBA_CACHE_DIR 를 정해 두었으면 그것을 쓴다)."""
import os
import tempfile
from pathlib import Path

ONSITE = Path(__file__).resolve().parent
TRIAL = ONSITE.parent
HOST = TRIAL / "host"
DETECTOR = TRIAL.parent.parent / "detector"

# numba 를 import 하기 전에 정해야 한다: 이 모듈을 맨 먼저 import 한다
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "manner_onsite_numba"))


def block_port():
    """pyserial 의 Serial 을 열자마자 예외를 내는 것으로 바꾼다."""
    import serial
    import serial.serialwin32

    class Blocked:
        def __init__(self, *args, **kwargs):
            raise RuntimeError(f"진짜 포트를 열려고 했다 (막아 두었다): {args[:1]}")

    serial.Serial = Blocked
    serial.serialwin32.Serial = Blocked
    serial.serial_for_url = Blocked


def view_folder(name):
    """기록 폴더(VIEW_* ...): 있는 경로면 그대로, 아니면 trial 아래의 그 이름."""
    path = Path(name)
    return path if path.exists() else TRIAL / name


def trial_file(name, *folders):
    """파일 하나: 있는 경로면 그대로, 아니면 trial 아래, 그다음 trial 아래의 folders 에서 찾는다. 없으면 받은 이름 그대로."""
    path = Path(name)
    if path.exists():
        return path
    for base in (TRIAL, *(TRIAL / f for f in folders)):
        if (base / name).exists():
            return base / name
    return path
