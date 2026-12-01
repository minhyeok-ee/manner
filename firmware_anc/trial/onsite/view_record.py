"""[포트를 연다] 통합 모드(KNVE)를 켜고 N초 동안 보드가 보낸 것을 그대로 파일에 남긴다. 그 사이에 소변음을 틀면 보드가 물소리와 상쇄를 낸다.
 화면 없이 도는 기록용이다 (demo_scope.py --port 와 같은 명령을 보낸다).
 python view_record.py [COM6] [초]   ->  firmware_anc\\trial\\VIEW_<시각>\\raw.bin, lines.txt
 2026-11-24 에 보드에서 돌린 기록 스크립트(hw_view_record.py)를 옮긴 것이다. 옮긴 이 파일로는 보드에서 아직 돌려 보지 않았다.
 달라진 것은 하나: 기록 폴더를 포트가 열린 뒤에 만든다 (포트 이름이 틀렸을 때 빈 폴더가 남지 않는다)."""
import sys
import time
from pathlib import Path

import serial

TRIAL = Path(__file__).resolve().parents[1]          # firmware_anc\trial
sys.path.insert(0, str(TRIAL / "host"))
import known_link as K          # noqa: E402

port = sys.argv[1] if len(sys.argv) > 1 else "COM6"
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 75.0
FS = K.NATIVE_FS

plan = K.load_plan()
for line in plan.info:
    print("  " + line)
folder = TRIAL / time.strftime("VIEW_%Y%m%d_%H%M%S")

state = dict(frames=0, last_seq=None, jumps=0, key=None, rx0=None, events=[], sd=0, lines=0, bad=0)
STAGE = ("듣는 중", "맞추는 중", "확인 중", "상쇄 준비", "상쇄 중", "이번 소리는 상쇄하지 않음")


def handle(text, log):
    state["lines"] += 1
    log.write(f"{state['frames']}\t{text}\n")
    p = K.parse(text)
    if p is None:
        state["bad"] += 1
        return
    if p["tag"] in ("OK", "ERR", "AUDIO_FAULT"):
        print(f"   [{p['tag']}] {text[:90]}")
        return
    if p["tag"] != "SD1" or not p.get("known"):
        return
    state["sd"] += 1
    if state["rx0"] is None:
        state["rx0"] = p["rx"]
    t = ((p["rx"] - state["rx0"]) & 0xFFFFFFFF) / FS
    key = (p["lock"], p["gate"], p["mask_on"], p["stage"])
    if key != state["key"]:
        old = state["key"] or (False, False, False, 0)
        what = []
        if key[0] != old[0]:
            what.append("소변음을 찾았다" if key[0] else "소변음이 끝났다 (놓쳤다)")
        if key[2] != old[2]:
            what.append("물소리 켜짐" if key[2] else "물소리 꺼짐")
        if key[1] != old[1]:
            what.append("상쇄 켜짐" if key[1] else "상쇄 꺼짐")
        if key[3] != old[3]:
            what.append(f"단계 {STAGE[key[3]]}")
        if state["key"] is not None:
            print(f"   {t:6.2f}초  " + " · ".join(what) + f"   (conf {p['conf']:.2f}, proj {p['proj']:.3f}, 행 {p['index']:.0f})")
        state["events"].append((t, key, p["conf"], p["proj"], p["index"], p["irq_max_us"], p["log_drops"]))
        state["key"] = key
    state["last"] = p


def feed(buf, log):
    i, n = 0, len(buf)
    while i < n:
        if buf[i] == 0xA5:
            if n - i < 12:
                break
            seq = buf[i + 2] | (buf[i + 3] << 8)
            if state["last_seq"] is not None and (seq - state["last_seq"]) & 0xFFFF != 1:
                state["jumps"] += 1
            state["last_seq"] = seq
            state["frames"] += 1
            i += 12
            continue
        j = buf.find(b"\n", i)
        if j < 0:
            break
        text = bytes(buf[i:j]).decode("ascii", "replace").strip()
        i = j + 1
        if text:
            handle(text, log)
    del buf[:i]


with serial.Serial(port, 2000000, timeout=.05, write_timeout=12) as board:
    folder.mkdir()
    with open(folder / "raw.bin", "wb") as raw, open(folder / "lines.txt", "w", encoding="utf-8") as log:
        print("보드에 보내는 중 (15초쯤) ...")
        result = K.upload(board, plan)
        print(f"준비 끝 ({result['seconds']:.0f}초).")
        board.reset_input_buffer()
        K.start(board, plan)
        print(f"\n=== 지금부터 {seconds:.0f}초 동안 기록한다. 소변음을 처음부터 끝까지 튼다. 물소리가 다 꺼지면 5초 쉬고 한 번 더 튼다. ===\n")
        began, buf = time.monotonic(), bytearray()
        try:
            while time.monotonic() - began < seconds:
                data = board.read(65536)
                if data:
                    raw.write(data)
                    buf += data
                    feed(buf, log)
        except KeyboardInterrupt:
            print("  (Ctrl+C: 여기서 끝낸다)")
        got_s = time.monotonic() - began
        board.write(b"X\n")
        deadline, tail, ok_x = time.monotonic() + 3.0, bytearray(), False
        while time.monotonic() < deadline:
            tail += board.read(4096)
            if b"OK X" in tail:
                ok_x = True
                break
        time.sleep(0.3)
        board.reset_input_buffer()
        board.write(b"S\n")
        end, deadline = "", time.monotonic() + 2
        while time.monotonic() < deadline:
            line = board.readline().decode("ascii", "replace").strip()
            if line.startswith("SD1 "):
                end = line
                break

f = K.fields(end) if end else {}
print(f"\n기록 {got_s:.1f}초 · 프레임 {state['frames']} ({state['frames'] / K.VIEW_FS:.1f}초 분량) · 번호가 끊긴 곳 {state['jumps']} · "
      f"글줄 {state['lines']} (읽지 못한 것 {state['bad']}) · SD1 {state['sd']}")
print(f"X 의 답: {'OK X' if ok_x else '오지 않았다'} · 끝난 뒤 상태: mode={f.get('mode')} fault={f.get('fault')} output={f.get('output')} "
      f"irq_max_us={f.get('irq_max_us')} log_drops={f.get('log_drops')}")

# 소리마다: 찾은 때, 물소리, 상쇄, 끝, 꼬리
ev, plays, cur = state["events"], [], None
prev = (False, False, False, 0)
for t, key, conf, proj, index, irq, drops in ev:
    lock, gate, mask, stage = key
    if lock and not prev[0]:
        cur = dict(lock=t, row=index, stages=[stage])
        plays.append(cur)
    if cur is not None:
        if stage not in cur["stages"]:
            cur["stages"].append(stage)
        if mask and not prev[2] and "mask_on" not in cur:
            cur["mask_on"] = t
        if gate and not prev[1] and "gate_on" not in cur:
            cur["gate_on"], cur["proj"] = t, proj
        if not gate and prev[1]:
            cur["gate_off"] = t
        if not lock and prev[0]:
            cur["unlock"] = t
        if not mask and prev[2]:
            cur["mask_off"] = t
    prev = key
print(f"\n찾은 횟수 {len(plays)}")
for k, p in enumerate(plays, 1):
    g = lambda name: f"{p[name]:.2f}" if name in p else "-"      # noqa: E731
    d = lambda a, b: f"{p[b] - p[a]:+.2f}초" if a in p and b in p else "-"      # noqa: E731
    print(f" 재생 {k}: 찾음 {g('lock')}초 (표의 {p['row']:.0f}행 = 음원 {p['row'] / K.ROW_RATE:.2f}초) · 물소리 켜짐 {d('lock', 'mask_on')} · "
          f"상쇄 켜짐 {d('lock', 'gate_on')} (proj {p.get('proj', 0):.3f}) · 단계 {p['stages']} · 끝 {g('unlock')}초 · "
          f"상쇄 꺼짐 {d('unlock', 'gate_off')} · 물소리 꺼짐 {d('unlock', 'mask_off')}")
if ev:
    print(f"irq_max_us 최대 {max(e[5] for e in ev)} · log_drops 마지막 {ev[-1][6]}")
print(f"\n기록 폴더: {folder}")
