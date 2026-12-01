"""Load the measured, source-locked B demonstration into a Portenta H7."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import zlib

import numpy as np
import serial

from anc_link import identify, stop_stream
from mcu_sound import command, fields


def wait_reply(board, prefix, wait=8.0):
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        line = board.readline().decode("ascii", "replace").strip()
        if line == prefix:
            return
        if line.startswith("ERR"):
            raise ValueError(line)
    raise TimeoutError(f"H7 응답 시간 초과 ({prefix})")


def optional_command(board, text, ack):
    """새 펌웨어에만 있는 명령(KWD, KF)을 보낸다. 그 명령을 모르는 옛 펌웨어는 ERR K (또는 ERR CMD) 로 답한다:
    그때는 False 를 돌려준다 (올린 탭도 맞춤 규칙도 없는 펌웨어이므로 되돌릴 것이 없다)."""
    board.write((text + "\n").encode("ascii"))
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        line = board.readline().decode("ascii", "replace").strip()
        if line == ack:
            return True
        if line in ("ERR K", "ERR CMD"):
            return False
        if line.startswith("ERR"):
            raise ValueError(f"H7 명령 {text} 응답 {line}")
    raise TimeoutError(f"H7이 {text} 명령을 확인하지 않았습니다.")


# 엇갈려 찾기 (KO 의 flags 4, 2026-11-25 의 펌웨어 소스부터 있다) 를 청했는데 보드의 펌웨어가 그 값을 모를 때 적는 한 줄
NO_STAGGER = "이 펌웨어에는 엇갈려 찾기(KO 의 flags 4)가 아직 없다: 그 선택 없이 그대로 돈다"


def options_command(board, tail_ms, flags, show):
    """'KO <tail_ms> <flags>' 를 보낸다. 반환: 보드가 받은 flags. KO 를 모르는 옛 펌웨어(ERR K)면 None.
    엇갈려 찾기(flags 4)를 넣지 않은 줄은 지금까지와 똑같이 한 번 오간다 (optional_command).
    넣은 줄에 보드가 ERR KO 로 답하면 (flags 0~3 만 아는 펌웨어. 거절한 줄로는 아무것도 바꾸지 않는다) NO_STAGGER 를 적고
    그 값만 뺀 KO 를 다시 보낸다. 그 밖의 ERR 는 지금까지처럼 ValueError 다."""
    ko = f"KO {tail_ms} {flags}"
    if not flags & 4:
        return flags if optional_command(board, ko, "OK " + ko) else None
    board.write((ko + "\n").encode("ascii"))
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        line = board.readline().decode("ascii", "replace").strip()
        if line == "OK " + ko:
            return flags
        if line in ("ERR K", "ERR CMD"):
            return None
        if line == "ERR KO":
            show(NO_STAGGER)
            flags &= ~4
            ko = f"KO {tail_ms} {flags}"
            return flags if optional_command(board, ko, "OK " + ko) else None
        if line.startswith("ERR"):
            raise ValueError(f"H7 명령 {ko} 응답 {line}")
    raise TimeoutError(f"H7이 {ko} 명령을 확인하지 않았습니다.")


def j4_tap_commands(taps):
    """프로필의 j4_taps (make_takes_asset.py 가 쓴 것) 를 검사하고 보드에 보낼 명령을 만든다.
    반환 ([(KW 줄, 그 답)], KWU 의 합). 값은 탭 * 2^24 의 정수 744개 (지연 24~767행), 한 줄에 32개씩 보낸다."""
    values = taps.get("values") if isinstance(taps, dict) else None
    if (values is None or taps.get("first") != 24 or taps.get("end") != 768 or taps.get("scale_log2") != 24
            or not isinstance(values, list) or len(values) != 744
            or any(type(v) is not int or not -2**31 <= v < 2**31 for v in values)):
        raise ValueError("프로필의 J4 탭(j4_taps)이 잘못됐습니다.")
    total = sum((v & 0xffffffff) * (i + 1) for i, v in enumerate(values)) & 0xffffffff
    if taps.get("sum") != total:
        raise ValueError("프로필의 J4 탭 합(sum)이 값과 맞지 않습니다.")
    lines = []
    for first in range(0, len(values), 32):
        part = values[first:first + 32]
        lines.append((f"KW {first} " + " ".join(map(str, part)), f"OK KW {first} {len(part)}"))
    return lines, total


def download_trace(board, dest, fs, ref, error, digest, requested_output_percent=100,
                   known_output_percent=None, known_band_spill=None, crossover_metadata=None):
    board.write(b"KT\n")
    header = None
    until = time.monotonic() + 5
    while time.monotonic() < until:
        line = board.readline().decode("ascii", "replace").strip()
        if line.startswith("OK KT "):
            header = {k: int(v) for k, v in fields(line).items()}
            break
        if line.startswith("ERR"):
            raise ValueError(line)
    if (header is None or header.get("stride") != 4 or header.get("bytes") != 12
            or not 0 < header.get("count", 0) <= 400000 or header.get("delay") != 96):
        raise ValueError(f"측정 파형 헤더를 확인할 수 없습니다 ({header}).")
    length = header["count"] * header["bytes"]
    trace = bytearray()
    until = time.monotonic() + 45
    while len(trace) < length and time.monotonic() < until:
        trace.extend(board.read(min(length - len(trace), 32768)))
    if len(trace) != length:
        raise TimeoutError("J2 실측 파형 다운로드가 중단됐습니다.")
    wait_reply(board, "OK END")
    meta = dict(**header, native_fs=fs, ref=ref, error=error, asset_sha256=digest,
                requested_output_percent=requested_output_percent,
                trace_sha256=hashlib.sha256(trace).hexdigest(),
                layout="little-endian: ref:i16 error:i16 dac:i16 gate_count:u16 source_index_q8:i32")
    if known_output_percent is not None:
        meta["known_output_percent"] = known_output_percent
    if known_band_spill is not None:
        meta["known_band_spill"] = known_band_spill
    if crossover_metadata:
        meta.update(crossover_metadata)
    with dest.open("xb") as handle:
        handle.write(trace)
    with Path(str(dest) + ".json").open("x", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)


def capture_progress(line):
    """Return the H7 native frame counter and any evidence of a lock this run."""
    if line.startswith("SD1 "):
        values = fields(line)
        if values.get("mode") == "known_B":
            # A lock can start and end between two one-second status reports.
            matched = (values["known_lock"] == "1" or int(values["known_n"]) > 0
                       or int(values["known_driven"]) > 0)
            return int(values["rx"]), matched
    elif line.startswith("METER "):
        values = fields(line)
        return int(values["end"]), float(values["gate_fraction"]) > 0
    return None, False


def wait_for_capture(board, initial_status, fs, seconds, capture, show):
    began = last_data = time.monotonic()
    first_frame, matched = capture_progress(initial_status)
    if not capture or not matched:
        first_frame = None
    first_seen = began
    while first_frame is not None or seconds is None or time.monotonic() - began < seconds:
        line = board.readline().decode("ascii", "replace").strip()
        now = time.monotonic()
        if line:
            last_data = now
            show(line, verbose=line.startswith("METER "))
            if line.startswith(("ERR", "AUDIO_FAULT")) or (line.startswith("SD1 ") and fields(line).get("fault") == "1"):
                raise RuntimeError(line)
            if capture:
                frame, matched = capture_progress(line)
                if first_frame is None and matched:
                    first_frame, first_seen = frame, now
                if first_frame is not None and frame is not None:
                    # KnownSourceCapture records for up to 18 s from its first
                    # lock, even across subsequent loss of lock. Its native u32
                    # clock can wrap; queued meter blocks can also arrive late.
                    elapsed_frames = (frame - first_frame) & 0xffffffff
                    if 18 * fs <= elapsed_frames < 0x80000000:
                        return True
        if now - last_data > 6:
            raise TimeoutError("H7 측정 수신이 중단됐습니다.")
        if first_frame is not None and now - first_seen > 35:
            raise TimeoutError("H7 오디오 카운터가 18초 측정 구간을 완료하지 못했습니다.")
    return False


def run(args, log):
    active_ab = None
    def show(line, verbose=False):
        if not verbose or args.raw:
            print(line, flush=True)
        if log is not None:
            print(line, file=log, flush=True)
        if active_ab is not None and line.startswith("SD1 "):
            state = fields(line)
            if any(state.get(key) != value for key, value in active_ab.items()):
                raise RuntimeError("측정 도중 H7의 교차 시험 설정이 달라졌습니다.")

    config_bytes = args.profile.read_bytes()
    config = json.loads(config_bytes.decode("utf-8-sig"))
    if config.get("schema") != "declared-known-source-adaptive-v2" or config.get("columns") != ["ref_off", "ref_correction", "dac", "error_correction"]:
        raise ValueError("B 동기 시험의 네 채널 적응 보정 프로필이 필요합니다.")
    tracker = config.get("tracking_mode", "standard")
    if tracker not in ("standard", "j4_band_spill_v1", "j4_band_spill_v2"):
        raise ValueError(f"지원하지 않는 B 추적 모드입니다 ({tracker}).")
    # v2 (make_takes_asset.py): J4 로 새는 몫의 탭과 맞춤 규칙이 프로필에 들어 있다. 시작 전에 보드에 올린다.
    v2 = tracker == "j4_band_spill_v2"
    band_spill = tracker in ("j4_band_spill_v1", "j4_band_spill_v2")
    arm = getattr(args, "crossover_arm", None)
    if arm not in (None, "A", "B") or (arm and args.quiet_reference):
        raise ValueError("교차 시험은 스피커를 활성화한 A 또는 B 설정이 필요합니다.")
    # 하이브리드 시험: 낮은 대역은 상쇄(100%), 그 위는 마스킹 잡음. hybrid = dict(hp=고역 통과 Hz, db=레벨 dB)
    # db = -99 는 마스킹 잡음 없이 상쇄만 낸다 (KM <hp> -99.0).
    hybrid = getattr(args, "hybrid", None)
    if hybrid and (not band_spill or args.quiet_reference or "hybrid" not in config):
        raise ValueError("하이브리드 시험에는 make_hybrid_asset.py 또는 make_takes_asset.py 로 만든 J4 보정 프로필이 필요합니다.")
    tap_commands, tap_sum, fit_rule = [], None, 0
    if v2:
        if not hybrid:
            raise ValueError("이 프로필(j4_band_spill_v2)은 하이브리드 길(KNH)로만 씁니다. "
                             "run_hybrid.py --profile <이름> --no-mask 또는 run_takes_anc.py 로 실행하세요.")
        fit_rule = config.get("fit_rule")
        if type(fit_rule) is not int or fit_rule not in (0, 1):
            raise ValueError("프로필의 맞춤 규칙(fit_rule)은 0 또는 1 입니다.")
        tap_commands, tap_sum = j4_tap_commands(config.get("j4_taps"))
        if (config.get("reference_channel") != 4 or config.get("target_channel") == 4
                or config.get("native_fs") != 52083 or config.get("digital_delay_frames") != 96):
            raise ValueError("올린 J4 탭을 쓰는 프로필은 J4 기준, 52083 Hz, 출력 지연 96 프레임이어야 합니다.")
    # 자연음 마스킹: hybrid 에 clip (클립 json 의 경로) 이 있으면 마스킹 잡음 대신 그 클립을 낸다 (host/nature_clip.py).
    # early (참) 이면 보드가 맞춤을 기다리지 않고 B 를 찾자마자 마스킹을 시작한다 (KNHE). 둘 다 없으면 전과 같다.
    clip = None
    early = bool(hybrid and hybrid.get("early"))
    if hybrid and hybrid.get("clip"):
        import nature_clip
        if float(hybrid["db"]) <= -99:
            raise ValueError("자연음 클립은 마스킹 없음(--no-mask / -99)과 같이 쓸 수 없습니다")
        clip = nature_clip.load_clip(hybrid["clip"])
    if early and (arm or not v2 or fit_rule != 1):
        raise ValueError("--mask-early 는 맞춤 규칙 1 의 표(make_takes_asset.py)와 한 번 재생(--listen)에서만 씁니다")
    # 꼬리와 찾자마자 상쇄 (2026-11-24 저녁): hybrid 에 tail_ms (B 가 끝난 뒤에도 마스킹을 더 내는 시간, 300~5000 ms) 나
    # flags (bit 0 = B 를 찾자마자 상쇄, bit 1 = 클립을 0.6초에 걸쳐 내린다, bit 2 (값 4) = 엇갈려 찾기: 2026-11-25) 가 있으면
    # 시작 명령 바로 앞에 'KO <tail_ms> <flags>' 를 보낸다. 둘 다 없으면 보내지 않는다: 보드는 전과 같이 B 가 끝나고 0.3초 뒤에
    # 마스킹을 끈다. 엇갈려 찾기를 모르는 펌웨어(ERR KO)에는 그 값만 빼고 다시 보낸다 (options_command).
    options = None
    if hybrid and ("tail_ms" in hybrid or "flags" in hybrid):
        options = (hybrid.get("tail_ms", 300), hybrid.get("flags", 0))
        if any(type(v) is not int for v in options) or not 300 <= options[0] <= 5000 or not 0 <= options[1] <= 7:
            raise ValueError("마스킹의 꼬리(tail_ms)는 300~5000 ms, flags 는 0~7 입니다.")
        if arm:
            raise ValueError("꼬리 / 찾자마자 상쇄 설정(KO)은 한 번 재생(--listen)에서만 씁니다 (A / B 측정은 전과 같이 잰다).")
        takes = config.get("takes") if isinstance(config.get("takes"), dict) else {}
        if options[1] & 1 and takes.get("ref_correction") != "drive_at_error":
            raise ValueError(f"{args.profile.name} 로는 찾자마자 상쇄할 수 없다 (설정을 새로 돌려 만든 것이어야 한다). "
                             "firmware_anc\\trial 에서 python run_takes_anc.py --listen 을 먼저 돌린다")
    half_drive = (getattr(args, "half_drive", False) or bool(arm)) and not hybrid
    if half_drive and not band_spill:
        raise ValueError("50% 출력에는 J4 스피커 유입 보정 프로필이 필요합니다.")
    requested_output_percent = 50 if half_drive else 100
    asset = args.profile.with_suffix(".pcm").read_bytes()
    digest = hashlib.sha256(asset).hexdigest()
    if digest != config["sha256"] or len(asset) % 8:
        raise ValueError("보정 파형의 크기 또는 SHA-256이 일치하지 않습니다.")
    table = np.frombuffer(asset, dtype="<i2").reshape(-1, 4)
    if not 2 <= len(table) <= 300000 or len(table) != config["frames"] or np.max(np.abs(table[:, 2].astype(np.int32))) > 4096:
        raise ValueError("파형 길이 또는 스피커 출력 범위가 잘못됐습니다.")
    if config["reference_audio_sha256"] != "616f9475900f91d630d04c21d637a3b97a5b27b104c971bd7cd8ff6275a0ff65":
        raise ValueError("이 시험에는 원본 02_urine_B.mp3의 보정 파형이 필요합니다.")
    fs, delay = config["native_fs"], config["digital_delay_frames"]
    ref, error = config["reference_channel"], config["target_channel"]
    if ref == error or ref not in range(1, 5) or error not in range(1, 5):
        raise ValueError("마이크 채널을 확인하세요.")
    if config["divisor"] != 4:
        raise ValueError("H7 데모 파형은 네 샘플마다 한 행을 사용합니다.")
    quiet = int(args.quiet_reference)
    if args.capture and (args.capture.exists() or Path(str(args.capture) + ".json").exists()):
        raise ValueError("측정 자료를 저장할 새 파일 이름이 필요합니다.")
    ab_meta = {}
    if arm:
        ab_meta = dict(requested_ab={"A": 1, "B": 2}[arm], profile_sha256=hashlib.sha256(config_bytes).hexdigest(),
                       source_sha256=config["reference_audio_sha256"],
                       crossover_pair_id=args.capture.parent.resolve().name if args.capture else None)
    if hybrid:
        ab_meta.update(hybrid_mask_hp_hz=float(hybrid["hp"]), hybrid_mask_db=float(hybrid["db"]),
                       hybrid_anc_lowpass_hz=float(config["hybrid"]["lowpass_hz"]),
                       profile_sha256=hashlib.sha256(config_bytes).hexdigest())
        if clip:                                  # 보드에는 클립의 아래쪽 끝을 <hp> 로 보낸다
            ab_meta.update(hybrid_mask_hp_hz=float(clip["mask_hp_hz"]), hybrid_mask_clip=clip["name"],
                           hybrid_mask_clip_crc=clip["crc32"])
        if early:
            ab_meta["hybrid_mask_early"] = True
        if "tail_ms" in hybrid:
            ab_meta["hybrid_tail_ms"] = options[0]
        if "flags" in hybrid:
            ab_meta["hybrid_flags"] = options[1]
    if v2:
        ab_meta.update(j4_taps_sum=tap_sum, fit_rule=fit_rule,
                       speaker_path_stamp=(config.get("speaker_path") or {}).get("stamp"))
    show("KNOWN_B " + json.dumps(dict(asset_sha256=digest, source_sha256=config["reference_audio_sha256"],
         quiet_reference=bool(quiet), fs=fs, digital_delay_frames=delay, frames=len(table),
         ref=ref, error=error, tracker=tracker, requested_output_percent=requested_output_percent) | ab_meta, ensure_ascii=False))
    with serial.Serial(args.port, 2000000, timeout=.1, write_timeout=12) as board:
        info = identify(board)
        if fs != info["sample_rate_hz"] or delay != info["digital_delay_frames"]:
            raise ValueError("보정과 H7의 샘플레이트 또는 출력 지연이 다릅니다.")
        bulk = False
        try:
            if v2:
                # J4 로 새는 몫의 탭 744개와 맞춤 규칙을 올린다 (보드가 Idle 일 때만 받는다. X 로는 지워지지 않는다).
                try:
                    for text, ack in tap_commands:
                        command(board, text, ack)
                    command(board, f"KWU {tap_sum}", "OK KWU")
                    command(board, f"KF {fit_rule}", f"OK KF {fit_rule}")
                except (ValueError, TimeoutError) as exc:
                    reply = str(exc).rsplit("응답 ", 1)[-1] if isinstance(exc, ValueError) else "답 없음"
                    raise ValueError(f"H7이 J4 탭 또는 맞춤 규칙을 받지 않았습니다 ({reply}). "
                                     "KW / KWU / KF 명령이 있는 firmware_anc 를 올렸는지 확인하세요.") from exc
                show(f"J4 탭 744개 전송 · 합 {tap_sum} · 맞춤 규칙 {fit_rule}")
            else:
                # 앞선 v2 실행의 설정(올린 탭, 맞춤 규칙)이 남지 않게 기본으로 되돌린다.
                # 이 명령이 없는 옛 펌웨어에는 되돌릴 것도 없으므로 그냥 넘어간다.
                if optional_command(board, "KWD", "OK KWD"):
                    optional_command(board, "KF 0", "OK KF 0")
            crc = zlib.crc32(asset) & 0xffffffff
            command(board, f"KB4 {ref} {error} {len(table)} {crc:08x} {quiet}", "OK KB4")
            bulk = True
            for start in range(0, len(asset), 8192):
                chunk = asset[start:start + 8192]
                if board.write(chunk) != len(chunk):
                    raise OSError("시리얼 보정 파형 전송이 중단됐습니다.")
            wait_reply(board, "OK DATA", 15.0)
            bulk = False
            command(board, "KJ", "OK KJ")
            start_command = "KNL" if band_spill else "KN"
            if half_drive:
                start_command = "KNL50"
            if arm:
                start_command = "KNL" + arm
            if hybrid:
                if clip:
                    # KM 대신: 보드에 그 클립이 없으면 올리고 (KC, 바이트, KCJ), 마스킹으로 고른다 (KMC)
                    nature_clip.select(board, clip, clip["mask_hp_hz"], float(hybrid["db"]), show)
                else:
                    command(board, f"KM {float(hybrid['hp']):.0f} {float(hybrid['db']):.1f}", "OK KM")
                start_command = "KNH" + (arm or "")
            if options:
                # 다음 시작 한 번에만 쓰인다 (그 시작과 X 가 지운다). 이 명령이 없는 펌웨어는 ERR K 로 답한다.
                accepted = options_command(board, options[0], options[1], show)
                if accepted is None:
                    if options[1] & 1:
                        raise ValueError("이 펌웨어에는 찾자마자 상쇄하는 설정(KO)이 없습니다. 새 firmware_anc 를 올리세요.")
                    show("이 펌웨어에는 꼬리 설정(KO)이 없다: 마스킹은 B 가 끝나고 0.3초 뒤에 꺼진다")
                    if options[1] & 4:
                        show(NO_STAGGER)
                    ab_meta.pop("hybrid_tail_ms", None)     # 곁 파일에는 보드가 실제로 쓴 것만 남긴다
                    ab_meta.pop("hybrid_flags", None)
                elif accepted != options[1] and "hybrid_flags" in ab_meta:
                    ab_meta["hybrid_flags"] = accepted      # 엇갈려 찾기를 뺀 값 (보드가 실제로 받은 것)
            if early:
                if not optional_command(board, "KNHE", "OK KNHE"):
                    raise ValueError("이 펌웨어에는 마스킹을 먼저 시작하는 명령(KNHE)이 없습니다. 새 firmware_anc 를 올리세요.")
            else:
                command(board, start_command, "OK " + start_command)
            expected = dict(ready="1", fault="0", mode="known_B", controller="preview",
                            known_ref=str(ref), known_error=str(error), known_frames=str(len(table)),
                            known_quiet=str(quiet), known_adaptive="1")
            if band_spill:
                expected["known_band_spill"] = "1"
            if v2:
                expected.update(known_taps="1", known_fit_rule=str(fit_rule))
            if half_drive:
                expected["known_output_percent"] = "50"
            if hybrid:
                expected.update(known_output_percent="100", known_mask="1", mask_hp=f"{float(hybrid['hp']):.0f}",
                                mask_db=f"{float(hybrid['db']):.1f}")
            if clip:
                expected.update(mask_hp=f"{float(clip['mask_hp_hz']):.0f}", mask_clip="1")
            if arm:
                expected["known_ab"] = str(ab_meta["requested_ab"])
            known_output_percent = None
            configured = False
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                line = board.readline().decode("ascii", "replace").strip()
                if line.startswith("ERR"):
                    raise ValueError(line)
                if line.startswith("SD1 "):
                    show(line)
                    values = fields(line)
                    if "known_output_percent" in values:
                        known_output_percent = int(values["known_output_percent"])
                        if known_output_percent != requested_output_percent:
                            raise RuntimeError(f"H7 출력 설정이 요청한 {requested_output_percent}%와 다릅니다.")
                    if not arm and values.get("known_ab", "0") != "0":
                        raise RuntimeError("H7이 일반 재생 대신 교차 시험 모드로 설정됐습니다.")
                    if not v2 and (values.get("known_taps", "0") != "0" or values.get("known_fit_rule", "0") != "0"):
                        raise RuntimeError("H7에 앞선 시험의 J4 탭 또는 맞춤 규칙이 남아 있습니다. 보드를 리셋하세요.")
                    if hybrid and not clip and values.get("mask_clip", "0") != "0":
                        raise RuntimeError("H7이 마스킹 잡음 대신 자연음 클립을 고른 상태입니다. 보드를 리셋하세요.")
                    configured = all(values.get(k) == v for k, v in expected.items())
                    break
            if not configured:
                raise RuntimeError("H7에서 B 동기 시험 설정을 확인하지 못했습니다.")
            if arm:
                active_ab = expected
                ab_meta.update(known_ab=int(values["known_ab"]), armed_at_utc=datetime.now(timezone.utc).isoformat())
                show("CROSSOVER_ARMED " + json.dumps(ab_meta))
            mode = "무음 기준" if quiet else "동기 상쇄"
            if half_drive and not quiet:
                mode += " 50%"
            if hybrid:
                mode = f"하이브리드 (상쇄 {config['hybrid']['lowpass_hz']:g} Hz 아래 + 마스킹 {float(hybrid['hp']):g} Hz 위)"
                if float(hybrid["db"]) <= -99:
                    mode = f"상쇄 {config['hybrid']['lowpass_hz']:g} Hz 아래 (마스킹 없음)"
                if clip:
                    mode = (f"하이브리드 (상쇄 {config['hybrid']['lowpass_hz']:g} Hz 아래 + "
                            f"자연음 마스킹 {clip['band_hz'][0]:g}~{clip['band_hz'][1]:g} Hz)")
                    if clip.get("fill"):            # 낮은 층 (nature_clip.load_clip 이 확인한 것): 상쇄 대역 안의 조용한 물소리
                        low = clip["fill"]["centre_hz"]
                        mode = mode[:-1] + f" + 상쇄 대역 안의 낮은 층 {min(low):g}~{max(low):g} Hz 대역)"
                if early and float(hybrid["db"]) > -99:
                    mode += " · 마스킹 먼저"
            show(f"B 재생 대기 · J{ref}에서 파형 확인 · J{error} {mode} 측정")
            if wait_for_capture(board, line, fs, args.seconds, bool(args.capture), show):
                band_spill = int(values["known_band_spill"]) if "known_band_spill" in values else None
                download_trace(board, args.capture, fs, ref, error, digest, requested_output_percent,
                               known_output_percent, band_spill, ab_meta)
                show(f"J{error} 실측 파형 저장 · {args.capture}")
        finally:
            if bulk and board.is_open:
                # Allow the binary parser to return to ASCII before X.
                time.sleep(3.3)
            if board.is_open:
                stop_stream(board)
                if arm:
                    show("교차 측정 종료 · 스피커 정지 · H7 대기")
                else:
                    command(board, "U", "OK U calibrated=0")
                    show("종료 · 스피커 정지 · 무음 소변 판정")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--port", default="COM6")
    parser.add_argument("--quiet-reference", action="store_true")
    parser.add_argument("--half-drive", action="store_true", help="J4 보정 프로필의 스피커 출력을 50%%로 설정")
    parser.add_argument("--crossover-arm", choices=["A", "B"], help="원본 B 음원에 적용할 50%% 교차 출력 순서")
    parser.add_argument("--capture", type=Path, help="마지막 동기 구간 뒤 실측 파형을 다운로드하고 측정 종료")
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    try:
        with args.log.open("x", encoding="utf-8") if args.log else nullcontext() as log:
            run(args, log)
    except KeyboardInterrupt:
        pass
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"B 동기 시험을 시작하거나 유지하지 못했습니다. {exc}\n")


if __name__ == "__main__":
    main()
