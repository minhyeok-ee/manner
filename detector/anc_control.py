"""Urine-only recognition for the calibrated, board-side feedforward controller."""
import threading
import time

from anc_link import identify, load_filter, start_stream, upload_filter


FRESH_S = 0.25


class UrineGate:
    def __init__(self):
        self.reset()

    def reset(self):
        self.first = self.last = None
        self.count = 0

    def update(self, end, fs, valid, urine_hit):
        if not valid or not urine_hit:
            self.reset()
            return False
        if self.last is None or abs((end - self.last) - fs / 2) > 1:
            self.first, self.count = end, 0
        self.last, self.count = end, self.count + 1
        return self.count >= 3 and end - self.first >= fs


class Controller:
    """Only the acquisition thread touches the port. Epochs fence old inference."""
    def __init__(self, profile):
        self.profile = profile
        self.lock = threading.Lock()
        self.epoch = 0
        self.fs = 0
        self.clean = self.total = 0
        self.at = None
        self.pending = None
        self.backlogged = False

    def open(self, ser, total):
        info = identify(ser)
        upload_filter(ser, self.profile, info)
        start_stream(ser)
        with self.lock:
            self._reset(total)
            self.fs = info["sample_rate_hz"]
            self.backlogged = False
        print(f"ANC 연결 완료 ({self.fs} Hz). 보정된 기준 마이크 J{self.profile['ref_channel']}.",
              flush=True)

    def _reset(self, total):
        self.epoch += 1
        self.at = self.pending = None
        self.clean = self.total = total

    def check_input(self, ser, waiting, total):
        with self.lock:
            self.backlogged = waiting > self.fs * 12 * FRESH_S
            stalled = self.at is not None and time.monotonic() - self.at > FRESH_S
            if self.backlogged or stalled:
                self._reset(total)
                ser.write(b"-\n")

    def frames(self, ser, total, at, arrived, gap):
        with self.lock:
            stalled = self.at is not None and at - self.at > FRESH_S
            if self.backlogged or gap or stalled:
                self._reset(total)
                ser.write(b"-\n")
            elif arrived:
                self.total, self.at = total, at
                if self.pending is not None:
                    on, expires = self.pending
                    ser.write(b"+\n" if on and time.monotonic() <= expires else b"-\n")
                    self.pending = None

    def snapshot(self):
        with self.lock:
            return self.epoch, self.fs, self.clean, self.total, self.at

    def offer(self, epoch, end, on):
        with self.lock:
            if epoch != self.epoch or self.at is None or not self.fs:
                return False
            expires = self.at - (self.total - end) / self.fs + FRESH_S
            fresh = end <= self.total and time.monotonic() <= expires
            self.pending = (on and fresh, expires)
            return fresh

    def close(self, ser):
        with self.lock:
            active = bool(self.fs)
            self.fs = 0
            self._reset(self.total)
        if active:
            try:
                ser.write(b"-\nX\n")
            except OSError:
                pass  # The board expires its enable heartbeat after 800 ms.


def monitor(source, engine, seconds, quiet):
    controller = source.anc
    deadline = float("inf") if seconds is None else time.monotonic() + seconds
    generation = None
    while time.monotonic() < deadline:
        epoch, fs, clean, total, at = controller.snapshot()
        if epoch != generation:
            generation, index = epoch, 0
            gate = UrineGate()
            engine.reset()
            was_on = False
        if not fs or at is None or time.monotonic() - at > FRESH_S:
            time.sleep(0.01)
            continue
        end = clean + fs + index * fs // 2
        if total < end:
            time.sleep(0.01)
            continue
        if total - end > FRESH_S * fs:
            # A late model or a paused process may have missed entire hops. Skip
            # the queue and requalify on the next fixed sample endpoint.
            controller.offer(epoch, end, False)
            gate = UrineGate()
            index += max(1, int((total - end) * 2 / fs))
            continue
        sig = source.ring.ending_at(end, fs)
        index += 1
        if sig is None:
            controller.offer(epoch, end, False)
            gate = UrineGate()
            continue
        decision = engine.step_audio(sig, fs, end / fs)
        hit = bool(decision.valid and decision.hits.get("urine", False))
        on = gate.update(end, fs, decision.valid, hit)
        if not controller.offer(epoch, end, on):
            gate = UrineGate()
            on = False
        if not quiet or was_on != on:
            print(f"{(end-clean)/fs:7.2f}s  소변 판정 {int(hit)}  연속 {gate.count}  "
                  f"ANC {'ON' if on else 'OFF'}", flush=True)
        was_on = on


def run(args, reader_type, runtime):
    try:
        import serial  # noqa: F401 -- check before starting the acquisition thread
        profile = load_filter(args.anc_filter)
        arr = runtime.load_array_config()
        channel = profile["ref_channel"] - 1
        cfg = runtime.load_config(args.config).only("urine").replace(classifier_input=f"ch{channel}")
        engine = runtime.DecisionEngine(cfg, mics=arr["mics"], zone=arr["zone"])
        engine.warmup()
    except (ImportError, OSError, ValueError, KeyError, runtime.ConfigError) as exc:
        print(f"ANC 설정 오류: {exc}", flush=True)
        return 2
    source = reader_type(args.port, args.baud, arr["polarity"] if args.no_gain_cal else arr["gains"],
                         arr["fs"])
    source.anc = Controller(profile)
    print(f"{args.port} 연결 대기. 기준 마이크 J{channel + 1}, 0.5초 간격 소변 양성 3회에 출력. "
          "종료 Ctrl+C.", flush=True)
    source.start()
    try:
        monitor(source, engine, args.seconds, args.quiet)
    except KeyboardInterrupt:
        pass
    finally:
        source.close()
    return 0
