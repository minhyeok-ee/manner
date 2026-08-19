"""
Portenta H7 4채널 바이너리 스트림 수신기 (PC측)
================================================
manner_toilet_199x/src/main.cpp 의 STREAM_BINARY 포맷을 그대로 받는다.

  프레임 12바이트 (Little-Endian):
    [0xA5][0x5A]   magic
    [seq  u16]     프레임 시퀀스 (0~65535 wrap)
    [ch0..ch3 i16] 각 채널 샘플

핵심 기능:
  - seq 불연속으로 '샘플 드롭'을 직접 검출 (펌웨어가 이미 심어둔 장치)
  - 수신 프레임율을 공칭 샘플레이트와 비교 -> 링크 병목 여부 판정
  - 4채널 WAV로 저장 -> hw_check.py 로 바로 검사 가능

대역폭 주의:
  48kHz 무데시메이션이면 12바이트 x 48000 = 576 kB/s (4.6 Mbps).
  Portenta 의 Serial 은 USB CDC 라 UART baud 와 무관하지만, mbed CDC 의
  실효 처리량이 대략 0.5~1 MB/s 라서 이 값은 한계에 가깝다.
  드롭이 나오면 RAW_DECIMATION 을 3(=16kHz)으로 올리거나 버스트 녹음으로 전환.

사용:
  python capture.py --list
  python capture.py --port COM7 --seconds 10 --out rec.wav
  python capture.py --port COM7 --seconds 10 --out rec.wav --rate 16000   # decim=3
"""

import sys
import time
import argparse
import numpy as np

MAGIC0, MAGIC1 = 0xA5, 0x5A
FRAME = 12
NCH = 4


def list_ports():
    from serial.tools import list_ports as lp
    ports = list(lp.comports())
    if not ports:
        print("시리얼 포트를 찾지 못했습니다. USB 연결과 드라이버를 확인하세요.")
        return
    print("사용 가능한 포트:")
    for p in ports:
        print(f"  {p.device:12s}  {p.description}")


def find_sync(buf, start=0):
    """magic 이 12바이트 간격으로 3번 연속 나오는 지점을 찾아 오정렬을 피한다."""
    n = len(buf)
    for i in range(start, n - FRAME * 3):
        if (buf[i] == MAGIC0 and buf[i + 1] == MAGIC1 and
                buf[i + FRAME] == MAGIC0 and buf[i + FRAME + 1] == MAGIC1 and
                buf[i + 2 * FRAME] == MAGIC0 and buf[i + 2 * FRAME + 1] == MAGIC1):
            return i
    return -1


def capture(port, seconds, out, rate, baud=2000000):
    import serial
    import soundfile as sf

    ser = serial.Serial(port, baud, timeout=0.2)
    time.sleep(0.3)
    ser.reset_input_buffer()

    print(f"포트 {port} 열림. {seconds}초 수신 시작...")
    print("(펌웨어의 STREAM_BINARY 가 true 여야 합니다)\n")

    buf = bytearray()
    samples = []
    prev_seq = None
    drops = 0          # 손실된 프레임 수 (안정화 구간 이후)
    gaps = 0           # 불연속 발생 횟수
    startup_drops = 0  # 안정화 구간에서 버린 손실 (접속 전 밀린 분)
    resyncs = 0
    synced = False

    # 보드는 PC가 접속하기 전에도 계속 스트리밍하므로, 포트를 여는 순간
    # 그동안 밀린 손실이 한꺼번에 보고된다. 이는 링크 성능과 무관하므로
    # 초기 구간의 드롭은 따로 집계해 판정에서 제외한다.
    SETTLE_SEC = 1.0

    t0 = time.time()
    last_report = t0
    while time.time() - t0 < seconds:
        chunk = ser.read(65536)
        if chunk:
            buf.extend(chunk)

        if not synced:
            i = find_sync(buf)
            if i < 0:
                if len(buf) > 1 << 20:
                    del buf[:len(buf) - FRAME * 4]
                continue
            del buf[:i]
            synced = True

        # 정렬된 상태에서 프레임 단위로 소비
        n = (len(buf) // FRAME) * FRAME
        if n == 0:
            continue
        # bytes()로 복사해서 쓴다. memoryview를 그대로 넘기면 numpy가 bytearray에
        # 대한 export를 유지해서, 아래 del buf[:consumed] 가 BufferError 로 실패한다.
        arr = np.frombuffer(bytes(buf[:n]), dtype=np.uint8).reshape(-1, FRAME)

        ok = (arr[:, 0] == MAGIC0) & (arr[:, 1] == MAGIC1)
        if not ok.all():
            # 스트림이 깨졌으면 첫 불량 지점까지만 쓰고 재동기
            bad = int(np.argmax(~ok))
            arr = arr[:bad]
            resyncs += 1
            synced = False
            consumed = (bad + 1) * FRAME
        else:
            consumed = n

        if len(arr):
            seq = arr[:, 2].astype(np.uint16) | (arr[:, 3].astype(np.uint16) << 8)
            pcm = arr[:, 4:].copy().view(np.int16).reshape(-1, NCH)
            samples.append(pcm)

            s = seq.astype(np.int32)
            if prev_seq is not None:
                s = np.concatenate([[prev_seq], s])
            d = (np.diff(s) - 1) & 0xFFFF
            miss = d[d != 0]
            if len(miss):
                if time.time() - t0 < SETTLE_SEC:
                    startup_drops += int(miss.sum())
                else:
                    gaps += int(len(miss))
                    drops += int(miss.sum())
            prev_seq = int(seq[-1])

        del buf[:consumed]

        now = time.time()
        if now - last_report >= 1.0:
            got = sum(len(x) for x in samples)
            tag = "  (안정화중)" if now - t0 < SETTLE_SEC else ""
            print(f"  {now-t0:5.1f}s   수신 {got:8d}프레임  "
                  f"실효 {got/(now-t0):8.0f} f/s  드롭 {drops}  "
                  f"재동기 {resyncs}{tag}", flush=True)
            last_report = now

    ser.close()
    if not samples:
        print("\n프레임을 하나도 받지 못했습니다.")
        print("  - 펌웨어 STREAM_BINARY 가 true 인지")
        print("  - 포트가 맞는지 (--list 로 확인)")
        print("  - 보드가 리셋 직후라면 몇 초 기다렸다 재시도")
        return

    pcm = np.vstack(samples)
    dur = time.time() - t0
    eff = len(pcm) / dur
    total = len(pcm) + drops

    print("\n" + "=" * 68)
    print("수신 결과")
    print("=" * 68)
    print(f"  수신 프레임      {len(pcm):,}")
    print(f"  손실 프레임      {drops:,}  ({drops/max(total,1)*100:.3f}%)"
          f"   불연속 {gaps}회   [안정화 구간 제외 {startup_drops:,}]")
    print(f"  재동기           {resyncs}회")
    print(f"  실효 프레임율    {eff:,.0f} f/s   (공칭 {rate:,})")
    print(f"  실효 대역폭      {eff*FRAME/1000:,.0f} kB/s")
    print()

    # 링크(드롭)와 클럭(프레임율)은 서로 다른 문제다. 분리해서 판정한다.
    if drops == 0:
        print("  [링크]   통과 — 안정화 이후 손실 없음.")
        if startup_drops:
            print(f"           시작 시 {startup_drops:,}프레임은 PC 접속 전 밀린 분으로")
            print("           링크 성능과 무관합니다.")
    else:
        print(f"  [링크]   실패 — 손실 {drops:,}프레임, 불연속 {gaps}회.")
        print("           a) RAW_DECIMATION 을 3 으로 (48k -> 16k)")
        print("           b) SDRAM 버스트 녹음 (48kHz 유지)")
        print("           c) USB 허브 제거 / 다른 프로그램 종료")

    ratio = eff / rate
    if abs(ratio - 1.0) <= 0.01:
        print(f"  [클럭]   통과 — 실측이 공칭의 {ratio*100:.1f}%.")
    else:
        print(f"  [클럭]   실패 — 실측 {eff:,.0f} f/s 는 공칭 {rate:,} 의 "
              f"{ratio*100:.1f}%.")
        print("           SAI 커널 클럭이 오디오용으로 나누어떨어지지 않아")
        print("           HAL 이 계산한 분주비가 어긋난 것으로 보입니다.")
        print("           PCM1840 은 슬레이브라 오디오 자체는 정상이지만,")
        print(f"           실제 샘플레이트가 약 {eff:,.0f}Hz 이므로 이후 모든")
        print("           처리에 이 값을 써야 합니다.")
        print("           정밀 측정: 1kHz 톤을 녹음한 뒤")
        print(f"             python hw_check.py <파일> --rate --tone 1000")
    print()

    sf.write(out, pcm, int(rate), subtype="PCM_16")
    print(f"\n  저장: {out}  ({len(pcm)/rate:.2f}초, {NCH}채널 @ {rate}Hz)")
    print(f"  다음: python hw_check.py {out} --all")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="시리얼 포트 목록")
    ap.add_argument("--port")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--out", default="rec.wav")
    ap.add_argument("--rate", type=int, default=48000,
                    help="펌웨어 실효 샘플레이트 (48000/RAW_DECIMATION)")
    ap.add_argument("--baud", type=int, default=2000000)
    a = ap.parse_args()

    if a.list:
        list_ports()
        return
    if not a.port:
        ap.print_help()
        return
    capture(a.port, a.seconds, a.out, a.rate, a.baud)


if __name__ == "__main__":
    main()
