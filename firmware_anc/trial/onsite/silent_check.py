"""[포트를 연다] firmware_anc (통합 모드 KNVE) 가 올라간 보드에서 소리 없이 볼 수 있는 것만 본다. 소변음을 틀지 않는다:
방이 조용하면 보드는 소변음을 찾지 못하고 스피커는 조용하다 (찾았다면 그 사실을 적는다).
 1) 보드 확인 + KO, 2) 표 / 물소리 올리기, 3) KNVE 로 N초 듣기: 프레임 번호가 이어지는가, 글줄이 묶음 사이에만 오는가,
 SD1 의 값, 4) X 로 끝내고 상태.   python silent_check.py [COM6] [초]
 보드에 보내는 것: X, ?, S, KO, 표와 물소리, KNVE.
 2026-11-24 에 보드에서 돌린 점검 스크립트(hw_view_check.py)를 옮긴 것이다. 옮긴 이 파일로는 보드에서 아직 돌려 보지 않았다."""
import sys
import time
from pathlib import Path

import serial

TRIAL = Path(__file__).resolve().parents[1]          # firmware_anc\trial
sys.path.insert(0, str(TRIAL / "host"))
import known_link as K          # noqa: E402

port = sys.argv[1] if len(sys.argv) > 1 else "COM6"
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 25.0

plan = K.load_plan()
for line in plan.info:
    print("  " + line)


def status(board, tag):
    board.reset_input_buffer()
    board.write(b"S\n")
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        line = board.readline().decode("ascii", "replace").strip()
        if line.startswith("SD1 "):
            f = K.fields(line)
            keep = ("ready", "fault", "mode", "output", "irq_max_us", "log_drops", "drops", "mask_clip")
            print(f"[{tag}] " + " ".join(f"{k}={f[k]}" for k in keep if k in f))
            return f
    print(f"[{tag}] 상태 줄이 오지 않았다")
    return {}


with serial.Serial(port, 2000000, timeout=.1, write_timeout=12) as board:
    K._identify(board)
    print("보드 확인: firmware_anc, 52083 Hz, 지연 96")
    status(board, "올린 직후")
    last = {}

    def say(stage, done, total):
        if last.get("stage") != stage:
            last["stage"] = stage
            print(f"  .. {K.STAGE_LABEL.get(stage, stage)}")

    result = K.upload(board, plan, progress=say)
    print(f"준비 끝: {result['seconds']:.1f}초 · 물소리를 새로 올렸나 {result['clip_uploaded']}")
    for line in result["lines"]:
        print("  " + line)

    board.reset_input_buffer()
    K.start(board, plan)
    began, data = time.monotonic(), bytearray()
    while time.monotonic() - began < seconds:
        data += board.read(65536)
    got_s = time.monotonic() - began

    # 끝내기: X 의 답은 스트림 뒤에 온다
    board.write(b"X\n")
    deadline, tail, ok_x = time.monotonic() + 3.0, bytearray(), False
    while time.monotonic() < deadline:
        tail += board.read(4096)
        if b"OK X" in tail:
            ok_x = True
            break
    print(f"X 의 답: {'OK X' if ok_x else '오지 않았다'} (끝낸 뒤에 받은 {len(tail)} 바이트)")
    time.sleep(0.3)
    end = status(board, "X 뒤")
    board.write(b"?\n")
    time.sleep(0.2)
    print("? 의 답:", board.read(200).decode("ascii", "replace").strip()[:80])

# ---- 받은 것 풀기
head = data.find(b"\xa5\x5a")
first_text = bytes(data[:max(head, 0)]).decode("ascii", "replace")
print(f"\n{got_s:.1f}초 동안 {len(data)} 바이트")
print("시작의 답:", [t[:60] for t in first_text.splitlines() if t.strip()][:4])
try:
    items, rest = K.demux(bytes(data))
except ValueError as exc:
    print("가르기 실패:", exc)
    sys.exit(1)
frames = [it for it in items if it[0] == "frame"]
lines = [it[1] for it in items if it[0] == "line" and it[1]]
jumps = sum(1 for a, b in zip(frames, frames[1:]) if (b[1] - a[1]) & 0xFFFF != 1)
bad = K.check_interleave(items[items.index(frames[0]):] if frames else [])
print(f"프레임 {len(frames)} ({len(frames) / K.VIEW_FS:.2f}초 분량, 받은 시간의 {100 * len(frames) / K.VIEW_FS / got_s:.1f} %) · "
      f"번호가 끊긴 곳 {jumps} · 묶음 가운데에 낀 글줄 {len(bad)} · 남은 바이트 {len(rest)}")
kinds = {}
for t in lines:
    kinds[t.split(" ", 1)[0]] = kinds.get(t.split(" ", 1)[0], 0) + 1
print("글줄:", kinds)
sd = [p for p in (K.parse(t) for t in lines) if p and p["tag"] == "SD1"]
other = [t for t in lines if t.split(" ", 1)[0] in ("OK", "ERR", "AUDIO_FAULT", "ACT", "DET")]
print("OK / ERR / ACT / DET / FAULT 줄:", [t[:70] for t in other][:12])
if sd:
    wrong = K.status_mismatch(sd[0]["raw"], plan.expected)
    print("첫 SD1 이 요청과 같은가:", "같다" if not wrong else K.mismatch_text(wrong))
    known = [s for s in sd if s.get("known")]
    print(f"SD1 {len(sd)}줄 (known 모드 {len(known)}) · 찾은 줄 {sum(s['lock'] for s in known)} · 상쇄가 열린 줄 {sum(s['gate'] for s in known)} · "
          f"물소리가 난 줄 {sum(s['mask_on'] for s in known)} · fault {sum(s['fault'] for s in sd)}")
    if known:
        print(f"  irq_max_us 최대 {max(s['irq_max_us'] for s in known)} · log_drops 마지막 {known[-1]['log_drops']} · "
              f"drops {known[-1]['raw'].get('drops')} · 단계 {sorted({s['stage'] for s in known})} · conf 최대 {max(s['conf'] for s in known):.3f}")
import numpy as np      # noqa: E402
if frames:
    pcm = np.array([f[2] for f in frames], dtype=np.float64)
    pcm -= pcm.mean(axis=0)
    print("마이크 RMS (J1..J4, 평균을 뺀 값):", " ".join(f"{v:.1f}" for v in np.sqrt((pcm ** 2).mean(axis=0))),
          "· 최대", " ".join(f"{v:.0f}" for v in np.abs(pcm).max(axis=0)))
print("끝. 소변음은 틀지 않았다.")
