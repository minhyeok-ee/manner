"""자연음 마스킹 클립 (시냇물 + 새소리) 을 읽고, 보드에 올리고, 마스킹으로 고른다
==========================================================================
[클립] host/make_nature_mask.py 가 만든 <이름>.pcm / <이름>.json. 26041.5 Hz (보드 속도의 절반), int16, 한 바퀴.
     보드(firmware_anc)는 이것을 SDRAM 에 받아 두고 되풀이해 낸다: BandMask 잡음이 나가던 자리 (하이브리드의 마스킹, LV).
[레벨] BandMask 와 같은 약속이다: 0 dB = DAC RMS 1000, 한 샘플의 한계 8000. 저장된 샘플의 RMS 는 보드가 직접 재서 맞춘다.
     기본 레벨은 +2 dB (DEFAULT_DB): 2026-11-24 저녁에 시연용 음원 스피커와 nature_mask_spk 로 상쇄와 같이 틀어 정한 값이다.
[올리기] 보드는 X 로는 클립을 지우지 않는다. 그래서 먼저 'KMC <hp> <dB> <crc>' 로 고르기만 해 보고,
     보드에 그 클립이 없을 때(ERR KMC)만 올린다: KC <샘플 수> <crc> -> 바이트 -> KCJ -> 다시 KMC.
     KCJ 의 답(n, crc, rms, peak)은 보드가 SDRAM 에 저장된 것을 다시 읽어 셈한 값이다: 파일의 값과 견준다.
     보드는 KMC 를 받을 때마다 저장된 클립을 다시 확인한다. 그사이 달라졌으면 ERR KMC 로 답하고, 그러면 여기서 다시 올린다.
[낮은 층] 클립은 700 Hz (상쇄의 위쪽 끝) 아래에 소리를 내지 않는 것이 원칙이다. 2026-11-26 부터는 make_nature_mask.py --fill 로
     만든 클립만 예외다: 상쇄 대역 안에 상쇄가 남긴 만큼의 조용한 물소리 층이 있다. json 의 "fill" 이 그것을 적고
     (대역, 같은 레벨, 클립에서의 힘의 몫), load_clip 은 그것이 맞을 때만 그런 클립을 받는다. 적혀 있지 않은데 700 Hz 아래에
     소리가 있는 클립 (예: --lower 를 낮춘 큰 클립) 은 받지 않는다. json 만 믿지 않고 pcm 의 700 Hz 아래 힘도 직접 잰다
     (fill 이 없으면 -50 dB 이하, 있으면 fill.power_fraction 안). 보드에 보내는 것 (KMC / KC / 바이트 / KCJ) 은 그대로다:
     KMC 의 <hp> 는 위쪽 대역의 아래 끝 (mask_hp_hz, 800) 이고 보드가 그 값으로 정하는 잡음은 쓰이지 않는다.
이 파일은 포트를 열지 않는다 (열려 있는 serial.Serial 을 받아 쓴다).
"""
import hashlib
import json
import math
from pathlib import Path
import time
import zlib

SCHEMA = "nature-mask-clip-v1"
DEFAULT_DB = 2.0                 # 사용자가 귀로 정한 마스킹 레벨 (run_takes_anc.py 의 DEFAULT_MASK_DB 와 같은 값. 2026-11-24 저녁: +2)
LIMIT = 8000                     # 보드가 한 샘플에 두는 한계 (BandMask 와 같다)
NATIVE_FS = 52083
SAMPLES = (8192, 524273)         # 보드가 받는 샘플 수의 범위 (KC)
TOP_REQUIRED = 8000              # 여유를 보는 대역의 위쪽 끝 (1/3 옥타브 중심, Hz)
CANCEL_CUTOFF = 700.0            # 상쇄가 맡는 위쪽 끝 (Hz). 이 아래에 소리를 내는 클립은 낮은 층(fill)이 적혀 있어야 한다
FILL_POWER_MAX = 0.2             # 낮은 층의 힘은 클립 전체의 이 몫 이하 (make_nature_mask.py 의 FILL_POWER_MAX 와 같다)
FILL_POWER_HARD_MAX = 0.5        # json 의 fill.power_max (make_nature_mask.py --fill-power-max) 가 있으면 그 값까지. 그 끝 (FILL_POWER_HARD_MAX 와 같다)
LOW_POWER_MAX = 1e-5             # 낮은 층이 없는 클립: pcm 의 700 Hz 아래 힘은 전체의 -50 dB 이하 (지금 클립들은 -102 dB)
FILL_POWER_SLACK = 0.01          # 낮은 층이 있는 클립: pcm 의 700 Hz 아래 힘의 몫은 fill.power_fraction + 이 값 이하
NO_COMMAND = "이 펌웨어에는 자연음 마스킹 명령(KMC)이 없습니다. 새 firmware_anc 를 올리세요."


def json_path(path):
    """클립의 .json 경로. path 는 .json, .pcm, 또는 확장자 없는 이름이다."""
    path = Path(path)
    if path.suffix.lower() == ".pcm":
        return path.with_suffix(".json")
    if path.suffix.lower() != ".json":
        return path.with_name(path.name + ".json")
    return path


def find_clip(text, folder):
    """명령줄에 적은 클립 이름을 찾는다: 지금 폴더에서 먼저, 없으면 folder 에서. 반환: .json 경로 (없어도 첫 후보를 돌려준다)."""
    candidates = [json_path(Path(text)), json_path(Path(folder) / text)]
    return next((p for p in candidates if p.is_file()), candidates[0])


def load_clip(path):
    """클립의 .json 과 .pcm 을 읽고 검사한다. 반환: json 의 키 + pcm (바이트), json_path, pcm_path.
    무엇이든 맞지 않으면 ValueError."""
    where = json_path(path)
    try:
        clip = json.loads(where.read_text(encoding="utf-8-sig"))
        pcm_path = where.with_suffix(".pcm")
        pcm = pcm_path.read_bytes()
    except OSError as exc:
        raise ValueError(f"자연음 클립 {where.name} (과 같은 이름의 .pcm) 을 읽지 못했습니다. "
                         "먼저 python host/make_nature_mask.py 를 실행하세요.") from exc
    except ValueError as exc:
        raise ValueError(f"{where.name}: 클립의 json 을 읽지 못했습니다 ({exc}).") from exc

    def number(key):
        value = clip.get(key) if isinstance(clip, dict) else None
        return value if type(value) in (int, float) else None

    if not isinstance(clip, dict) or clip.get("schema") != SCHEMA:
        raise ValueError(f"{where.name}: 자연음 클립의 json 이 아닙니다 (schema 가 {SCHEMA} 가 아니다).")
    samples = clip.get("samples")
    if clip.get("native_fs") != NATIVE_FS or clip.get("divisor") != 2:
        raise ValueError(f"{where.name}: 클립은 {NATIVE_FS} Hz 의 절반 속도(divisor 2)여야 합니다.")
    if type(samples) is not int or not SAMPLES[0] <= samples <= SAMPLES[1]:
        raise ValueError(f"{where.name}: 샘플 수는 {SAMPLES[0]}~{SAMPLES[1]} 입니다.")
    if len(pcm) != 2 * samples:
        raise ValueError(f"{pcm_path.name}: 크기가 json 의 샘플 수와 다릅니다 ({len(pcm)} 바이트, {2 * samples} 이어야 한다).")
    if (clip.get("crc32") != f"{zlib.crc32(pcm) & 0xffffffff:08x}"
            or clip.get("sha256") != hashlib.sha256(pcm).hexdigest()):
        raise ValueError(f"{pcm_path.name}: CRC 또는 SHA-256 이 json 과 다릅니다 (클립을 다시 만드세요).")
    hp, rms, peak0 = number("mask_hp_hz"), number("rms"), number("dac_peak_at_0db")
    band = clip.get("band_hz")
    if hp is None or not 300 <= hp <= 3000:
        raise ValueError(f"{where.name}: mask_hp_hz 는 300~3000 Hz 입니다.")
    if rms is None or not rms > 256 or peak0 is None or not peak0 > 0 or type(clip.get("peak")) is not int:
        raise ValueError(f"{where.name}: 클립의 크기(rms, peak, dac_peak_at_0db)가 잘못됐습니다.")
    if (not isinstance(band, list) or len(band) != 2 or any(type(v) not in (int, float) for v in band)
            or not 0 < band[0] < band[1]):
        raise ValueError(f"{where.name}: band_hz 는 [아래 끝, 위 끝] 입니다.")
    if not isinstance(clip.get("name"), str) or number("seconds") is None:
        raise ValueError(f"{where.name}: name 또는 seconds 가 없습니다.")
    # 상쇄 대역 (700 Hz 아래): 소리가 0 이 되는 곳 (stop_hz 의 아래 끝. 없으면 band_hz 아래 끝의 0.875 배) 이 그 아래면
    # 낮은 층(fill)이 적혀 있고 조용한 클립만 받는다
    stop = clip.get("stop_hz")
    lowest = (float(stop[0]) if isinstance(stop, list) and len(stop) == 2 and type(stop[0]) in (int, float)
              else 0.875 * float(band[0]))
    fill = clip.get("fill")
    if fill is not None or lowest < CANCEL_CUTOFF:
        if not fill_ok(clip) and lowest >= CANCEL_CUTOFF:
            raise ValueError(f"{where.name}: json 의 낮은 층(fill)이 맞게 적혀 있지 않습니다 (make_nature_mask.py --fill 로 다시 만드세요).")
        if not fill_ok(clip):
            raise ValueError(f"{where.name}: 이 클립은 상쇄 대역({CANCEL_CUTOFF:g} Hz 아래, {lowest:.0f} Hz 부터)에도 소리를 내는데 "
                             "조용한 낮은 층(fill)으로 적혀 있지 않습니다 (make_nature_mask.py --fill 로 다시 만드세요).")
        if lowest < float(fill["stop_hz"]) - 1.0:
            raise ValueError(f"{where.name}: 소리가 0 이 되는 곳({lowest:.0f} Hz)이 낮은 층의 아래 끝({fill['stop_hz']:g} Hz)보다 낮습니다.")
    # json 이 적은 것만 믿지 않는다: pcm 의 700 Hz 아래 힘을 직접 잰다 (crc / sha 는 pcm 만 지키고 json 의 stop_hz / fill 은 지키지 않는다)
    low = low_power_fraction(pcm, samples)
    if fill is None and low > LOW_POWER_MAX:
        raise ValueError(f"{where.name}: pcm 에 상쇄 대역({CANCEL_CUTOFF:g} Hz 아래)의 소리가 있습니다 (힘의 몫 {10 * math.log10(low):.1f} dB, "
                         f"{10 * math.log10(LOW_POWER_MAX):g} dB 이하여야 한다). json 에 낮은 층(fill)이 적혀 있지 않습니다.")
    if fill is not None and low > float(fill["power_fraction"]) + FILL_POWER_SLACK:
        raise ValueError(f"{where.name}: pcm 의 {CANCEL_CUTOFF:g} Hz 아래 힘의 몫({low:.3f})이 json 의 낮은 층 "
                         f"(fill.power_fraction {float(fill['power_fraction']):.3f})보다 큽니다.")
    return dict(clip, pcm=pcm, json_path=where, pcm_path=pcm_path)


def low_power_fraction(pcm, samples):
    """저장된 클립 (int16, 26041.5 Hz, 한 바퀴) 에서 CANCEL_CUTOFF 아래 힘이 전체 힘의 몇 몫인가 (한 바퀴 통째의 FFT 한 번)."""
    import numpy as np
    x = np.frombuffer(pcm, dtype="<i2", count=samples).astype(np.float64)
    power = np.abs(np.fft.rfft(x)) ** 2
    power[1:] *= 2
    freq = np.fft.rfftfreq(samples, 2.0 / NATIVE_FS)
    total = float(power.sum())
    return float(power[freq < CANCEL_CUTOFF].sum()) / total if total > 0 else 0.0


def fill_ok(clip):
    """json 의 "fill" (make_nature_mask.py --fill) 이 낮은 층을 제대로 적었는가: 대역이 위쪽 대역 아래이고, 같은 레벨이 숫자이고,
    힘이 클립의 FILL_POWER_MAX 이하이고, 설계표가 그 대역들을 낮은 층으로 적었다."""
    fill, design, band = clip.get("fill"), clip.get("design"), clip.get("band_hz")
    if not isinstance(fill, dict) or not isinstance(design, dict):
        return False
    centre, flags = fill.get("centre_hz"), design.get("fill_band")
    numbers = [fill.get(key) for key in ("play_db_equivalent", "power_fraction", "stop_hz")]
    if (not isinstance(centre, list) or not centre or any(type(c) not in (int, float) for c in centre)
            or any(type(v) not in (int, float) for v in numbers)):
        return False
    play, power, stop = numbers
    cap = FILL_POWER_MAX                    # make_nature_mask.py --fill-power-max 로 만든 클립만 json 의 fill.power_max 까지 받는다
    if "power_max" in fill:
        cap = fill["power_max"]
        if type(cap) not in (int, float) or not FILL_POWER_MAX < cap <= FILL_POWER_HARD_MAX:
            return False
    listed = design.get("centre_hz")
    if (not isinstance(flags, list) or not isinstance(listed, list) or len(flags) != len(listed)
            or [c for c, f in zip(listed, flags) if f is True] != centre):
        return False
    return (max(centre) < float(band[0]) and -18 <= play <= 12 and 0 < power <= cap and 0 < stop < min(centre))


def fill_line(clip):
    """낮은 층이 있는 클립이면 콘솔에 적을 한 줄, 없으면 None."""
    fill = clip.get("fill")
    if not isinstance(fill, dict) or not fill_ok(clip):
        return None
    ref = fill.get("ref") if isinstance(fill.get("ref"), dict) else None
    same = (f" · 위쪽 대역이 {ref.get('name')} 을 {float(ref.get('at_db', 0)):+.1f} dB 로 낼 때와 같은 레벨은 "
            f"{float(fill['play_db_equivalent']):+.1f} dB") if ref else f" · 같은 레벨 {float(fill['play_db_equivalent']):+.1f} dB"
    return (f"  이 클립은 상쇄 대역({CANCEL_CUTOFF:g} Hz 아래) 안에도 조용한 낮은 물소리 층을 함께 낸다 "
            f"({'/'.join(f'{c:g}' for c in fill['centre_hz'])} Hz, 상쇄가 남긴 만큼){same}")


def max_db_no_limit(clip):
    """봉우리가 한계에 닿지 않는 가장 높은 레벨 (dB)."""
    value = clip.get("max_db_no_limit")
    if type(value) in (int, float):
        return float(value)
    return math.floor(200 * math.log10(LIMIT / clip["dac_peak_at_0db"])) / 10


def design_margin(clip, db):
    """설계표로 본 여유 (dB): 레벨 db 에서, 여유를 보는 대역 가운데 가장 작은 것. 설계표가 없는 클립이면 None."""
    design, design_db = clip.get("design"), clip.get("design_db")
    if type(design_db) not in (int, float) or not isinstance(design, dict):
        return None
    worst = design.get("margin_db")
    centre, predicted = design.get("centre_hz"), design.get("predicted_margin_db")
    if (isinstance(centre, list) and isinstance(predicted, list) and len(centre) == len(predicted)
            and all(type(v) in (int, float) for v in centre + predicted)):
        # 낮은 층의 대역 (design.fill_band) 은 여유를 따지는 대역이 아니다: 빼고 본다 (낮은 층이 없는 클립은 지금까지와 같다)
        flags = design.get("fill_band") if isinstance(design.get("fill_band"), list) else []
        low = {c for c, f in zip(centre, flags) if f is True}
        required = [m for c, m in zip(centre, predicted) if c <= TOP_REQUIRED and c not in low]
        if required:
            worst = min(required)        # 대역마다 여유를 달리 준 클립(--margins)은 가장 작은 대역으로 적는다
    if type(worst) not in (int, float):
        return None
    return worst + db - design_db


def level_lines(clip, db):
    """재생하기 전에 화면에 적을 글: 어떤 클립을 어떤 레벨로 내는가, 그 레벨에서 봉우리가 한계에 닿는가."""
    lo, hi = clip["band_hz"]
    peak = clip["dac_peak_at_0db"] * 10 ** (db / 20)
    lines = [f"마스킹: 자연음 클립 {clip['name']} ({lo:g}~{hi:g} Hz, {clip['seconds']:g}초) · 레벨 {db:+.1f} dB · "
             f"봉우리 {peak:.0f} / {LIMIT}"]
    low = fill_line(clip)
    if low:                              # 낮은 층: 한 줄 (마지막 줄은 늘 여유의 줄이다. known_link 가 그 줄을 바꿔 적는다)
        lines.append(low)
    if peak > LIMIT:
        lines.append(f"경고: 이 레벨에서는 클립의 봉우리가 한계 {LIMIT} 에 닿아 잘린다 "
                     f"(잘리지 않는 최대 {max_db_no_limit(clip):+.1f} dB). 잘린 소리는 700 Hz 아래에도 생긴다.")
    margin = design_margin(clip, db)
    if margin is not None:
        lines.append(f"  설계표로 보면 이 레벨에서 대역마다 B 보다 {margin:+.1f} dB 이상 크다")
    return lines


def _ask(board, text, accept, wait=5.0):
    """한 줄을 보내고 답을 기다린다. accept(줄) 이 참인 줄이나 ERR 로 시작하는 줄을 돌려준다."""
    board.write((text + "\n").encode("ascii"))
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        line = board.readline().decode("ascii", "replace").strip()
        if line.startswith("ERR") or accept(line):
            return line
    raise TimeoutError(f"H7이 {text.split()[0]} 명령을 확인하지 않았습니다.")


def _fields(line):
    return dict(piece.split("=", 1) for piece in line.split()[2:] if "=" in piece)


# 보드는 KCJ / KMC 마다 저장된 클립(SDRAM, 1 MB)을 처음부터 다시 읽어 CRC 를 셈한다. 2026-11-30 에 보드에서 그 다시 읽기가
# 가끔 틀렸다 (같은 바이트를 두고 KCJ 를 되풀이하면 통과와 ERR KCJ 가 섞여 나온다: 저장된 값은 그대로이고 읽을 때 잠깐 틀린다.
# 한 번 읽을 때 10~70 %, 11-24 의 펌웨어 이미지와 11-30 의 이미지가 같다). 그래서 틀리면 다시 읽게 한다: 한 번에 50 ms 다.
# 같은 때에 통합 모드의 스트림 12.5 MB (같은 SDRAM 의 큐를 거친다) 에는 틀린 값이 하나도 없었다: 1 MB 를 50 ms 에 몰아 읽는
# 이 확인에서만 틀린다. 70 % 가 틀려도 30번 안에는 통과한다 (0.7^30 = 0.00002).
READ_TRIES = 30


def _commit(board, tries=READ_TRIES):
    """KCJ 를 보내 보드가 저장된 클립을 다시 읽어 확인하게 한다. ERR KCJ 면 tries 번까지 다시 보낸다 (올린 바이트는 그대로 있다).
    반환: (마지막 답, 보낸 횟수). 첫 번에 통과하면 지금까지와 같은 한 줄만 오간다."""
    reply = "ERR KCJ"
    for count in range(1, tries + 1):
        reply = _ask(board, "KCJ", lambda line: line.startswith("OK KCJ "))
        if reply != "ERR KCJ":
            return reply, count
    return reply, tries


def select(board, clip, hp, db, show=print):
    """보드(Idle)가 이 클립을 마스킹으로 쓰게 한다. 보드에 없으면 올린다.
    board: 열려 있는 포트, hp: KMC 에 적을 <hp> (클립의 mask_hp_hz), db: 레벨 (-18~12).
    반환: dict(uploaded, board_rms, board_peak, verify_ms). 안 되면 ValueError / TimeoutError / OSError."""
    hp, db = float(hp), float(db)
    if not -18 <= db <= 12 or not 300 <= hp <= 3000:
        raise ValueError("자연음 클립의 레벨은 -18~12 dB, 아래쪽 끝은 300~3000 Hz 입니다 (마스킹 없음 -99 와는 같이 쓸 수 없다).")
    crc, samples, pcm = clip["crc32"], clip["samples"], clip["pcm"]
    pick = f"KMC {hp:.0f} {db:.1f} {crc}"
    head = f"자연음 클립 {clip['name']} · {samples} 샘플 · crc {crc} · "
    reply = _ask(board, pick, lambda line: line == "OK KMC")
    if reply == "OK KMC":
        show(head + "보드에 있던 것을 쓴다")
        return dict(uploaded=False, board_rms=None, board_peak=None, verify_ms=None)
    if reply in ("ERR K", "ERR CMD"):
        raise ValueError(NO_COMMAND)
    if reply != "ERR KMC":
        raise ValueError(f"H7 명령 KMC 응답 {reply}")
    # 보드에 이 클립이 없다 (또는 저장된 것이 달라졌다): 올린다
    reply = _ask(board, f"KC {samples} {crc}", lambda line: line == "OK KC")
    if reply != "OK KC":
        raise ValueError(f"보드가 자연음 클립을 받지 않았습니다 ({reply})")
    bulk = True
    try:
        for start in range(0, len(pcm), 8192):
            chunk = pcm[start:start + 8192]
            if board.write(chunk) != len(chunk):
                raise OSError("시리얼 클립 전송이 중단됐습니다.")
        deadline = time.monotonic() + 15.0
        while True:
            line = board.readline().decode("ascii", "replace").strip()
            if line == "OK DATA":
                break
            if line.startswith("ERR"):
                raise ValueError(f"보드가 자연음 클립을 다 받지 못했습니다 ({line})")
            if time.monotonic() >= deadline:
                raise TimeoutError("H7 응답 시간 초과 (OK DATA)")
        bulk = False
    finally:
        if bulk:
            # 보드는 3초 동안 바이트가 오지 않을 때까지 모든 것을 클립 데이터로 삼킨다: 글줄로 돌아올 때까지 기다린다
            time.sleep(3.3)
    reply, reads = _commit(board)
    if not reply.startswith("OK KCJ "):
        raise ValueError(f"보드에 저장된 클립이 파일과 다릅니다 ({reply})")
    try:
        got = _fields(reply)
        stored = dict(n=int(got["n"]), crc=got["crc"].lower(), rms=float(got["rms"]), peak=int(got["peak"]),
                      ms=int(got["ms"]))
    except (KeyError, ValueError) as exc:
        raise ValueError(f"보드에 저장된 클립이 파일과 다릅니다 (KCJ 의 답을 읽지 못했다: {reply})") from exc
    if (stored["n"] != samples or stored["crc"] != crc or abs(stored["rms"] - clip["rms"]) > 1.0
            or stored["peak"] != clip["peak"]):
        raise ValueError(f"보드에 저장된 클립이 파일과 다릅니다 (보드 n={stored['n']} crc={stored['crc']} "
                         f"rms={stored['rms']:.1f} peak={stored['peak']}, 파일 n={samples} crc={crc} "
                         f"rms={clip['rms']:.1f} peak={clip['peak']})")
    # KMC 도 저장된 것을 다시 읽는다. 그때 틀리게 읽히면 보드는 ERR KMC 로 답하고 클립을 버린 것으로 친다 (바이트는 그대로다):
    # KCJ 로 다시 확인시키고 KMC 를 다시 보낸다 (READ_TRIES 번까지). 그래도 안 되면 지금까지와 같은 예외다.
    for _ in range(READ_TRIES):
        reply = _ask(board, pick, lambda line: line == "OK KMC")
        if reply != "ERR KMC":
            break
        again, more = _commit(board)
        reads += more + 1
        if not again.startswith("OK KCJ "):
            break
    if reply != "OK KMC":
        raise ValueError(f"보드가 자연음 클립을 받지 않았습니다 ({reply})")
    note = "" if reads == 1 else f" · 보드가 저장된 것을 다시 읽는 확인이 {reads - 1}번 틀려 다시 시켰다 (보드의 메모리 읽기가 가끔 틀린다)"
    show(head + f"전송함 (보드가 잰 RMS {stored['rms']:.1f}, 최대 {stored['peak']}, 확인 {stored['ms']} ms)" + note)
    return dict(uploaded=True, board_rms=stored["rms"], board_peak=stored["peak"], verify_ms=stored["ms"], reads=reads)
