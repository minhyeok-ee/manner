#include <Arduino.h>
#include <math.h>
#include <string.h>   // memmove

#include "stm32h7xx_hal.h"
#include "stm32h7xx_hal_sai.h"

#include <arm_math.h>   // CMSIS-DSP (lib/CMSIS-DSP)

#include "tdoa.h"          // 온디바이스 TDOA (lib/tdoa)
#include "tdoa_testvec.h"  // 검증용 테스트벡터 (gen_tdoa_testvec.py 생성)

#ifdef TDOA_MIC_REPLAY
#include "MicReplay.h"
#endif
#if defined(TDOA_MIC_REPLAY) || defined(CALIBRATED_ANC)
#include "ReplayClock.h"
#endif
#ifdef CALIBRATED_ANC
#include "USB/PluggableUSBSerial.h"
#include "AncOutput.h"
#endif
#ifdef SOUND_DETECT
#include "SoundDetect.h"
#include "HybridMasker.h"
#include <SDRAM.h>
#endif

// ======================================================
// Portenta H7 + PCM1840 SAI TDM 4CH Test
//
// Portenta H7 : SAI Master RX
// PCM1840     : TDM 4CH Slave
// Sample rate : 48 kHz
// Word size   : 32-bit
//
// Expected:
// FSYNC = 48 kHz
// BCLK  = 48,000 * 4ch * 32bit = 6.144 MHz
// ======================================================

static SAI_HandleTypeDef hsai2a;

// -------------------- Test settings --------------------
static constexpr uint32_t SAMPLE_RATE = 48000;
static constexpr uint32_t CHANNEL_COUNT = 4;
static constexpr uint32_t BITS_PER_SAMPLE = 32;

// 한 번에 읽을 프레임 수
static constexpr uint16_t FRAMES_PER_BLOCK = 64;

// SAI에서 읽는 32-bit word 개수
static constexpr uint16_t WORDS_PER_BLOCK = FRAMES_PER_BLOCK * CHANNEL_COUNT;

// Serial 출력 속도 조절
static constexpr uint32_t PRINT_STATS_EVERY_N_BLOCKS = 20;

// RAW 출력은 파형 확인용.
// 너무 많이 출력하면 Serial이 밀릴 수 있으므로 적게 출력.
static constexpr bool PRINT_RAW_SAMPLES = true;
static constexpr uint32_t PRINT_RAW_EVERY_N_BLOCKS = 50;
static constexpr uint16_t RAW_FRAMES_TO_PRINT = 8;

// ======================================================
// 바이너리 스트리밍 모드 (FFT 시각화용)
//
// true  : 48kHz를 RAW_DECIMATION 배수로 연속 데시메이션하여
//         12바이트 바이너리 프레임으로 끊김 없이 스트리밍.
//         (STAT / RAW ASCII 출력은 비활성화 -> 스트림이 깨끗해짐)
// false : 기존 STAT / RAW ASCII 디버그 출력 동작.
//
// 프레임 포맷 (Little-Endian, 12 byte):
//   [0xA5][0x5A]  magic (2)
//   [seq  u16]    프레임 시퀀스, 0~65535 wrap (2)
//   [ch0  i16]
//   [ch1  i16]
//   [ch2  i16]
//   [ch3  i16]    각 채널 샘플 (8)
//
// RAW_DECIMATION = 6  -> 48000 / 6  = 8000 Hz  (관측 가능 ~4000 Hz)
// RAW_DECIMATION = 3  -> 48000 / 3  = 16000 Hz (관측 가능 ~8000 Hz)
// RAW_DECIMATION = 12 -> 48000 / 12 = 4000 Hz  (관측 가능 ~2000 Hz)
//
// 주의: 단순 평균(boxcar) 데시메이션이라 안티앨리어싱은 약함.
//       정밀 측정이 필요하면 별도 저역통과 필터를 둘 것.
// ======================================================
static constexpr bool STREAM_BINARY = true;
// TDOA: 시간분해능을 위해 데시메이션 없이 48kHz 풀레이트 스트리밍.
// (스펙트로그램 뷰는 PC 쪽에서 표시 대역만 잘라 보면 됨)
// 1 = 데시메이션 없음 (실측 약 52,082Hz 로 그대로 송출). 지금 보드에 올라가 있는 펌웨어와 PC 도구
// (detector/array_config.json 의 sample_rate_hz 52082) 가 이 값을 기준으로 한다. 저장소에는 3 으로
// 남아 있었지만 보드는 1 로 돌고 있었다 (2026-10-12 실측: 52,104 프레임/초).
static constexpr uint16_t RAW_DECIMATION = 1;
static constexpr uint8_t FRAME_BYTES = 4 + CHANNEL_COUNT * 2; // magic+seq + 4*i16 = 12

// 수신 버퍼 (레거시 블로킹 모드용)
static uint32_t rxBuffer[WORDS_PER_BLOCK];

static uint32_t blockSeq = 0;
static uint32_t rawSeq = 0;

// ------------------------------------------------------
// DMA 순환버퍼 (STREAM_BINARY 모드)
//
// 핑퐁: DMA가 한 절반을 채우는 동안 CPU는 반대 절반을 처리.
// IRQ를 쓰지 않고 메인루프에서 NDTR 카운터를 폴링해 완성 절반을 감지
// -> mbed 코어가 선점한 DMA IRQ 핸들러와 충돌하지 않음.
//
// 캐시: dmaBuf 는 캐시 가능한 AXI SRAM 에 잡히므로, 각 절반을 읽기 전
//       SCB_InvalidateDCache_by_Addr 로 무효화해야 DMA 최신값을 읽는다.
//       이를 위해 32바이트 정렬 + 절반 크기를 32바이트 배수로 둔다.
// ------------------------------------------------------
#ifdef MIC_LIVE_MONITOR
static constexpr uint16_t HALF_FRAMES = 128;
#else
static constexpr uint16_t HALF_FRAMES = 256;                       // 절반당 프레임
#endif
static constexpr uint16_t HALF_WORDS = HALF_FRAMES * CHANNEL_COUNT; // 1024 word
static constexpr uint16_t DMA_TOTAL_WORDS = HALF_WORDS * 2;         // 2048 word

// HALF_WORDS*4 = 4096 byte 는 32 의 배수여야 캐시라인 단위로 정확히 무효화됨
static_assert((HALF_WORDS * sizeof(uint32_t)) % 32 == 0,
              "DMA half size must be a multiple of 32 bytes for cache ops");

static uint32_t dmaBuf[DMA_TOTAL_WORDS] __attribute__((aligned(32)));
static DMA_HandleTypeDef hdma_sai2_rx;

// ------------------------------------------------------
// Portenta H7 High Density Connector 기준
//
// J2-49 SAI CK  -> PI5 -> PCM1840 BCLK
// J2-51 SAI FS  -> PI7 -> PCM1840 FSYNC
// J2-53 SAI D0  -> PI6 -> PCM1840 SDOUT
//
// STM32H747 기준 SAI2 Block A 사용
// ------------------------------------------------------
extern "C" void HAL_SAI_MspInit(SAI_HandleTypeDef *hsai) {
    GPIO_InitTypeDef GPIO_InitStruct = {0};

    if (hsai->Instance == SAI2_Block_A) {
        __HAL_RCC_GPIOI_CLK_ENABLE();
        __HAL_RCC_SAI2_CLK_ENABLE();

        GPIO_InitStruct.Pin = GPIO_PIN_5 | GPIO_PIN_6 | GPIO_PIN_7;
        GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
        GPIO_InitStruct.Pull = GPIO_NOPULL;
        GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
        GPIO_InitStruct.Alternate = GPIO_AF10_SAI2;

        HAL_GPIO_Init(GPIOI, &GPIO_InitStruct);

        // -------- SAI2_A RX DMA (순환, 폴링) --------
        // DMA1/DMA2 는 D2 도메인 마스터라 SAI2 와 AXI SRAM 모두 접근 가능.
        // NVIC IRQ 는 일부러 켜지 않음: 메인루프에서 NDTR 폴링으로 처리.
        __HAL_RCC_DMA1_CLK_ENABLE();

        hdma_sai2_rx.Instance = DMA1_Stream0;
        hdma_sai2_rx.Init.Request = DMA_REQUEST_SAI2_A;
        hdma_sai2_rx.Init.Direction = DMA_PERIPH_TO_MEMORY;
        hdma_sai2_rx.Init.PeriphInc = DMA_PINC_DISABLE;
        hdma_sai2_rx.Init.MemInc = DMA_MINC_ENABLE;
        hdma_sai2_rx.Init.PeriphDataAlignment = DMA_PDATAALIGN_WORD;
        hdma_sai2_rx.Init.MemDataAlignment = DMA_MDATAALIGN_WORD;
        hdma_sai2_rx.Init.Mode = DMA_CIRCULAR;
        hdma_sai2_rx.Init.Priority = DMA_PRIORITY_HIGH;
        hdma_sai2_rx.Init.FIFOMode = DMA_FIFOMODE_DISABLE;

        HAL_DMA_Init(&hdma_sai2_rx);

        __HAL_LINKDMA(hsai, hdmarx, hdma_sai2_rx);
    }
}

static bool initSAI2_TDM_RX() {
    hsai2a.Instance = SAI2_Block_A;

    hsai2a.Init.Protocol = SAI_FREE_PROTOCOL;
    hsai2a.Init.AudioMode = SAI_MODEMASTER_RX;
    hsai2a.Init.DataSize = SAI_DATASIZE_32;
    hsai2a.Init.FirstBit = SAI_FIRSTBIT_MSB;

    // PCM1840 TDM 데이터는 BCLK 기준으로 출력됨.
    // 수신 측은 반대 엣지에서 샘플링하는 것이 안전함.
    hsai2a.Init.ClockStrobing = SAI_CLOCKSTROBING_FALLINGEDGE;

    hsai2a.Init.Synchro = SAI_ASYNCHRONOUS;
    hsai2a.Init.OutputDrive = SAI_OUTPUTDRIVE_ENABLE;
    hsai2a.Init.NoDivider = SAI_MASTERDIVIDER_ENABLE;
    hsai2a.Init.FIFOThreshold = SAI_FIFOTHRESHOLD_1QF;
    hsai2a.Init.AudioFrequency = SAI_AUDIO_FREQUENCY_48K;
    hsai2a.Init.SynchroExt = SAI_SYNCEXT_DISABLE;
    hsai2a.Init.MonoStereoMode = SAI_STEREOMODE;
    hsai2a.Init.CompandingMode = SAI_NOCOMPANDING;
    hsai2a.Init.TriState = SAI_OUTPUT_NOTRELEASED;

    // TDM 4채널:
    // 4ch * 32bit = 128 BCLK per frame
    hsai2a.FrameInit.FrameLength = CHANNEL_COUNT * BITS_PER_SAMPLE; // 128
    hsai2a.FrameInit.ActiveFrameLength = 1;                         // 1 BCLK pulse
    hsai2a.FrameInit.FSDefinition = SAI_FS_STARTFRAME;
    hsai2a.FrameInit.FSPolarity = SAI_FS_ACTIVE_HIGH;
    hsai2a.FrameInit.FSOffset = SAI_FS_FIRSTBIT;

    hsai2a.SlotInit.FirstBitOffset = 0;
    hsai2a.SlotInit.SlotSize = SAI_SLOTSIZE_32B;
    hsai2a.SlotInit.SlotNumber = CHANNEL_COUNT;
    hsai2a.SlotInit.SlotActive =
        SAI_SLOTACTIVE_0 |
        SAI_SLOTACTIVE_1 |
        SAI_SLOTACTIVE_2 |
        SAI_SLOTACTIVE_3;

    HAL_StatusTypeDef result = HAL_SAI_Init(&hsai2a);

    return result == HAL_OK;
}

static int32_t abs32(int32_t value) {
    return value < 0 ? -value : value;
}

// 32-bit PCM을 테스트용 16-bit 크기로 줄임.
// RMS/Peak 확인에는 이 정도면 충분함.
static int32_t toTestSample(uint32_t raw) {
    int32_t signed32 = static_cast<int32_t>(raw);
    return signed32 >> 16;
}

static void printStats() {
    int64_t sum[CHANNEL_COUNT] = {0};
    int64_t sumSq[CHANNEL_COUNT] = {0};
    int32_t peak[CHANNEL_COUNT] = {0};

    for (uint16_t frame = 0; frame < FRAMES_PER_BLOCK; frame++) {
        for (uint8_t ch = 0; ch < CHANNEL_COUNT; ch++) {
            uint32_t raw = rxBuffer[frame * CHANNEL_COUNT + ch];
            int32_t sample = toTestSample(raw);

            sum[ch] += sample;
            sumSq[ch] += static_cast<int64_t>(sample) * sample;

            int32_t a = abs32(sample);
            if (a > peak[ch]) {
                peak[ch] = a;
            }
        }
    }

    int32_t mean[CHANNEL_COUNT];
    int32_t rms[CHANNEL_COUNT];

    for (uint8_t ch = 0; ch < CHANNEL_COUNT; ch++) {
        mean[ch] = static_cast<int32_t>(sum[ch] / FRAMES_PER_BLOCK);
        rms[ch] = static_cast<int32_t>(
            sqrt(static_cast<double>(sumSq[ch]) / FRAMES_PER_BLOCK)
        );
    }

    Serial.print("STAT,");
    Serial.print(blockSeq);

    for (uint8_t ch = 0; ch < CHANNEL_COUNT; ch++) {
        Serial.print(',');
        Serial.print(rms[ch]);
    }

    for (uint8_t ch = 0; ch < CHANNEL_COUNT; ch++) {
        Serial.print(',');
        Serial.print(peak[ch]);
    }

    for (uint8_t ch = 0; ch < CHANNEL_COUNT; ch++) {
        Serial.print(',');
        Serial.print(mean[ch]);
    }

    Serial.println();
}

// ------------------------------------------------------
// 바이너리 스트리밍: 블록을 연속 데시메이션하여 전송
// ------------------------------------------------------
static int32_t decimAcc[CHANNEL_COUNT] = {0};
static uint16_t decimCount = 0;
static uint16_t streamSeq = 0;

// ------------------------------------------------------
// DMA 오버런 검출
//
// streamSeq 는 'CPU가 내보낸' 프레임을 센다. DMA가 받은 프레임이 아니다.
// 따라서 Serial.write 가 절반 주기(5.33ms)보다 오래 막혀 DMA가 아직 읽지
// 않은 절반을 덮어써도, seq 는 연속이라 PC 는 손실을 알아채지 못한다.
// -> 침묵 실패. TDOA 를 정확히 파괴한다.
//
// 대책: 절반 처리 간격을 시간으로 재서 한 주기 이상 건너뛴 것을 감지하고,
//       그만큼 streamSeq 를 건너뛴다. 그러면 PC(capture.py)의 기존 seq
//       불연속 검출이 실제 손실을 그대로 잡아낸다.
// ------------------------------------------------------
static constexpr uint32_t HALF_PERIOD_US =
    (uint32_t)HALF_FRAMES * 1000000UL / SAMPLE_RATE;   // 256/48000 = 5333us

static uint32_t lastHalfUs = 0;
static uint32_t overrunHalves = 0;
static uint32_t saiOverruns = 0;

// 절반을 처리하기 직전에 호출. 건너뛴 절반 수를 반환한다.
static uint32_t detectOverrun() {
    uint32_t nowUs = micros();
    uint32_t missed = 0;
    if (lastHalfUs != 0) {
        uint32_t dt = nowUs - lastHalfUs;              // unsigned: 래핑 안전
        if (dt > HALF_PERIOD_US + HALF_PERIOD_US / 2) {
            missed = (dt + HALF_PERIOD_US / 2) / HALF_PERIOD_US - 1;
        }
    }
    lastHalfUs = nowUs;

    // SAI FIFO 오버런(=DMA가 SAI를 못 따라감)도 별도로 확인
    if (__HAL_SAI_GET_FLAG(&hsai2a, SAI_FLAG_OVRUDR)) {
        __HAL_SAI_CLEAR_FLAG(&hsai2a, SAI_FLAG_OVRUDR);
        saiOverruns++;
    }

    if (missed) {
        overrunHalves += missed;
        digitalWrite(LEDR, LOW);      // 오버런 발생 표시 (적색 점등)
    }
    return missed;
}

static inline void putLE16(uint8_t *p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFF);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
}

// 임의 버퍼(frames 프레임)를 연속 데시메이션하여 바이너리 프레임으로 송출.
// decimAcc / decimCount 가 static 이라 호출 간(=DMA 절반 간) 데시메이션이 이어짐.
static void streamBinaryFrames(const uint32_t *buf, uint16_t frames) {
    // 최대 frames/RAW_DECIMATION (+여유 2) 프레임 발생.
    static uint8_t txBuf[(HALF_FRAMES / RAW_DECIMATION + 2) * FRAME_BYTES];
    uint16_t len = 0;

    for (uint16_t frame = 0; frame < frames; frame++) {
        for (uint8_t ch = 0; ch < CHANNEL_COUNT; ch++) {
            decimAcc[ch] += toTestSample(buf[frame * CHANNEL_COUNT + ch]);
        }

        if (++decimCount >= RAW_DECIMATION) {
            uint8_t *p = &txBuf[len];

            p[0] = 0xA5;
            p[1] = 0x5A;
            putLE16(&p[2], streamSeq++);

            for (uint8_t ch = 0; ch < CHANNEL_COUNT; ch++) {
                int16_t s = static_cast<int16_t>(decimAcc[ch] / RAW_DECIMATION);
                putLE16(&p[4 + ch * 2], static_cast<uint16_t>(s));
                decimAcc[ch] = 0;
            }

            len += FRAME_BYTES;
            decimCount = 0;
        }
    }

    if (len > 0) {
        Serial.write(txBuf, len);
    }
}

// DMA 순환버퍼에서 완성된 절반을 폴링으로 감지 -> 캐시 무효화 -> 송출.
static void pollAndStreamDMA() {
    // lastDone: 마지막으로 처리한 절반(0=앞, 1=뒤). 시작값 1 -> 첫 처리는
    // DMA 가 앞 절반을 다 채우고 뒤로 넘어간 시점의 '앞 절반'(진짜 완성본)부터.
    static int lastDone = 1;

    uint16_t ndtr = __HAL_DMA_GET_COUNTER(&hdma_sai2_rx);
    bool writingFirstHalf = (ndtr > HALF_WORDS);

    uint32_t *half = nullptr;
    if (writingFirstHalf && lastDone != 1) {
        half = &dmaBuf[HALF_WORDS];
        lastDone = 1;
    } else if (!writingFirstHalf && lastDone != 0) {
        half = &dmaBuf[0];
        lastDone = 0;
    }
    if (half == nullptr) {
        return;
    }

    // 건너뛴 절반이 있으면 그만큼 seq 를 띄워 PC 가 손실을 검출하게 한다
    uint32_t missed = detectOverrun();
    if (missed) {
        streamSeq += (uint16_t)(missed * HALF_FRAMES / RAW_DECIMATION);
    }

    SCB_InvalidateDCache_by_Addr(half, HALF_WORDS * sizeof(uint32_t));
    streamBinaryFrames(half, HALF_FRAMES);

    blockSeq++;
    if (blockSeq % 50 == 0) {
        digitalWrite(LEDB, !digitalRead(LEDB));
    }
}

// ======================================================
// 라이브 TDOA: 온디바이스 위치추정 결과를 PC로 송출
//
// LIVE_TDOA=true 면 raw 스트리밍 대신, DMA 윈도우로 tdoa_localize 를 돌려
// 결과 패킷(12B)을 보낸다. PC(tdoa_live.py)는 받아서 마커만 그린다.
//
// 결과 패킷 (Little-Endian, 12B):
//   [0xC3][0x3C] magic
//   [seq   u16]
//   [x_mm  i16]  음원 x [mm]
//   [y_mm  i16]  음원 y [mm]
//   [rms   u16]  윈도우 RMS
//   [pwr   u16]  SRP 피크 * 100 (0 = 무음/게이트 차단)
// ======================================================
// ======================================================
// 동작 모드 (loop() 에서 이 순서로 우선 적용)
//
//   LIVE_TDOA=true   -> 온디바이스 위치추정 결과만 송출 (0xC3 0x3C)
//                       raw 오디오는 나가지 않는다.
//   STREAM_BINARY    -> 4채널 raw 오디오 송출 (0xA5 0x5A)
//                       tools/capture.py + hw_check.py 로 검사할 때 필요.
//   (둘 다 false)    -> 레거시 ASCII 디버그
//
// 하드웨어 검증 실험(슬롯순서/샘플레이트/이득·지연/잡음)에는
// raw 오디오가 필요하므로 LIVE_TDOA=false 로 두어야 한다.
// ======================================================
static constexpr bool LIVE_TDOA = false;
static constexpr uint16_t LOCALIZE_EVERY_HALVES = 4;  // 4 half(~21ms) -> ~46Hz

static float winbuf[TDOA_WINDOW * CHANNEL_COUNT];      // 시간순 윈도우 (32KB)
static uint16_t resultSeq = 0;

// 결과 패킷 (Little-Endian, 12B):
//   [C3 3C][seq u16][x_mm i16][y_mm i16][rms u16][pwr u16(SRP피크*100)]
static void sendTdoaResult(int16_t x_mm, int16_t y_mm, uint16_t rms, uint16_t pwr) {
    uint8_t pkt[12];
    pkt[0] = 0xC3;
    pkt[1] = 0x3C;
    putLE16(&pkt[2], resultSeq++);
    putLE16(&pkt[4], static_cast<uint16_t>(x_mm));
    putLE16(&pkt[6], static_cast<uint16_t>(y_mm));
    putLE16(&pkt[8], rms);
    putLE16(&pkt[10], pwr);
    Serial.write(pkt, sizeof(pkt));
}

// DMA 절반(frames)을 float 로 변환해 시간순 윈도우 뒤에 덧붙임(앞쪽 밀어냄).
static void appendHalfToWindow(const uint32_t *half, uint16_t frames) {
    const uint16_t shift = frames * CHANNEL_COUNT;
    const uint16_t total = TDOA_WINDOW * CHANNEL_COUNT;
    memmove(winbuf, winbuf + shift, (total - shift) * sizeof(float));
    float *dst = winbuf + (total - shift);
    for (uint16_t f = 0; f < frames; f++) {
        for (uint8_t ch = 0; ch < CHANNEL_COUNT; ch++) {
            dst[f * CHANNEL_COUNT + ch] =
                static_cast<float>(toTestSample(half[f * CHANNEL_COUNT + ch]));
        }
    }
}

// 완성된 DMA 절반을 윈도우에 모으고, 주기마다 위치추정+송출.
static void pollAndLocalize() {
    static int lastDone = 1;
    static uint16_t halfCount = 0;

    uint16_t ndtr = __HAL_DMA_GET_COUNTER(&hdma_sai2_rx);
    bool writingFirstHalf = (ndtr > HALF_WORDS);

    uint32_t *half = nullptr;
    if (writingFirstHalf && lastDone != 1) {
        half = &dmaBuf[HALF_WORDS];
        lastDone = 1;
    } else if (!writingFirstHalf && lastDone != 0) {
        half = &dmaBuf[0];
        lastDone = 0;
    }
    if (half == nullptr) {
        return;
    }

    detectOverrun();   // 윈도우가 오염됐는지 판단 근거 (LEDR 로 표시)

    SCB_InvalidateDCache_by_Addr(half, HALF_WORDS * sizeof(uint32_t));
    appendHalfToWindow(half, HALF_FRAMES);

    if (++blockSeq % 50 == 0) {
        digitalWrite(LEDB, !digitalRead(LEDB));
    }

    if (++halfCount < LOCALIZE_EVERY_HALVES) {
        return;
    }
    halfCount = 0;

    // 윈도우 RMS (PC 표시/감도용; 하드 게이트는 PC 측에서)
    const uint32_t N = TDOA_WINDOW * CHANNEL_COUNT;
    float ms = 0.0f;
    for (uint32_t i = 0; i < N; i++) {
        ms += winbuf[i] * winbuf[i];
    }
    float rms = sqrtf(ms / (float)N);
    uint16_t rms_u = (rms > 65535.0f) ? 65535u : static_cast<uint16_t>(rms);

    // 위치추정 (SRP 맵 불필요 -> NULL). 포물선 보간으로 격자보다 정밀.
    tdoa_result_t r = tdoa_localize(winbuf, nullptr);

    int16_t xm = static_cast<int16_t>(lroundf(r.x * 1000.0f));
    int16_t ym = static_cast<int16_t>(lroundf(r.y * 1000.0f));
    float pf = r.power * 100.0f;
    uint16_t pu = (pf < 0.0f) ? 0u
                : (pf > 65535.0f ? 65535u : static_cast<uint16_t>(pf));
    sendTdoaResult(xm, ym, rms_u, pu);
}

static void printRawSamples() {
    for (uint16_t frame = 0; frame < RAW_FRAMES_TO_PRINT; frame++) {
        Serial.print("RAW,");
        Serial.print(rawSeq++);

        for (uint8_t ch = 0; ch < CHANNEL_COUNT; ch++) {
            uint32_t raw = rxBuffer[frame * CHANNEL_COUNT + ch];
            int32_t sample = toTestSample(raw);

            Serial.print(',');
            Serial.print(sample);
        }

        Serial.println();
    }
}

// ======================================================
// 마스킹 음 출력 (I2S2 -> PCM5102 DAC)
//
// 배선 (Portenta Breakout 의 "I2S" 묶음):
//   PCM5102 BCK  <- I2S CK  = PD3 (I2S2_CK)
//   PCM5102 LRCK <- I2S WS  = PB9 (I2S2_WS)      (모듈 인쇄: WSEL / LCK)
//   PCM5102 DIN  <- I2S SDO = PI3 (I2S2_SDO)     (SDI = PI2 는 쓰지 않는다)
//   GND 공통, VIN 5V.
//   PCM5102 모듈 쪽 확인: SCK 는 GND 에 묶여 있어야 한다 (모듈 앞면 납땜 점퍼. 이러면 DAC 가 BCK 에서
//   내부 클럭을 만든다: 마스터 클럭을 따로 보내지 않는다). XSMT 는 3.3V (H) 여야 소리가 난다
//   (뒷면 점퍼 H3L 을 H 쪽으로. L 이면 음소거), FMT 는 L (I2S 형식).
//
// 형식: I2S(Philips) 마스터 송신, 16비트 데이터를 32비트 채널 길이에 실어 보낸다 (BCK = 64 x fs).
//       fs 는 SPI1/2/3 커널 클럭을 정수로 나눈 값이라 48kHz 근처의 값이 된다 (정확한 값은 시작할 때 찍는다).
//       잡음을 내보내는 것이라 fs 가 조금 달라도 상관없다.
//
// 구현: SAI 수신과 같은 방식이다. 순환 DMA 가 버퍼를 계속 읽어 가고, 메인 루프가 DMA 의 위치를
//       폴링해서 '지금 읽고 있지 않은 절반'을 새 잡음으로 채운다. IRQ 는 쓰지 않는다 (mbed 코어의 DMA
//       IRQ 핸들러와 부딪히지 않게). 메인 루프가 늦으면 DMA 가 지난 절반을 한 번 더 내보낼 뿐이다.
//       HAL 의 I2S 모듈은 쓰지 않고 SPI2 레지스터를 직접 쓴다 (코어에 그 모듈이 빠져 있어도 링크된다).
//
// 판정 -> 마스킹: 어디서 판정했든 maskingRequest() 하나로 들어온다.
//   MASK_SRC_PC     : PC 가 시리얼로 보낸 명령 (detector/live_demo.py --mask-out h7).
//                     'M' = 켜기 (0.5초마다 다시 보내야 유지된다), 'm' = 끄기,
//                     '0'~'9' = 음량, 'T' = 2초 시험음.
//   MASK_SRC_DEVICE : 보드 안의 판정기. 특징 계산과 모델을 펌웨어로 옮긴 뒤 그 결과를 여기에 넣는다
//                     (지금은 판정을 PC 가 한다).
// ======================================================
static constexpr bool MASK_OUTPUT = true;
static constexpr uint32_t MASK_FS_TARGET = 48000;
#ifdef CALIBRATED_ANC
static constexpr uint16_t MASK_HALF_FRAMES = 32;
#elif defined(MIC_LIVE_MONITOR)
static constexpr uint16_t MASK_HALF_FRAMES = HALF_FRAMES;
#else
static constexpr uint16_t MASK_HALF_FRAMES = 512;                       // 절반당 스테레오 프레임 (약 10.7ms)
#endif
static constexpr uint16_t MASK_HALF_SAMPLES = MASK_HALF_FRAMES * 2;     // 왼쪽, 오른쪽
static constexpr uint16_t MASK_TOTAL_SAMPLES = MASK_HALF_SAMPLES * 2;
static constexpr uint32_t MASK_CMD_TIMEOUT_MS = 3000;   // PC 의 '켜기' 가 이 시간 동안 다시 오지 않으면 끈다
static constexpr uint32_t MASK_BOOT_TEST_MS = 1500;     // 켤 때 한 번 내보내는 시험음 (0 이면 끔)
static constexpr float MASK_ATTACK_S = 0.3f;            // 켤 때 / 끌 때의 시상수 (detector/masking.py 와 같다)
static constexpr float MASK_RELEASE_S = 2.5f;
static constexpr uint8_t MASK_VOLUME_DEFAULT = 6;       // 0~9. 9 = -6dBFS(RMS), 한 칸에 3dB

static_assert((MASK_HALF_SAMPLES * sizeof(int16_t)) % 32 == 0,
              "mask half size must be a multiple of 32 bytes for cache ops");

static int16_t maskBuf[MASK_TOTAL_SAMPLES] __attribute__((aligned(32)));
static DMA_HandleTypeDef hdma_spi2_tx;

enum MaskSource : uint8_t { MASK_SRC_PC = 0, MASK_SRC_DEVICE = 1, MASK_SRC_COUNT = 2 };

static bool maskReady = false;            // I2S 출력이 시작됐는가
static float maskFs = 0.0f;               // 실제 fs (Hz)
static uint32_t maskKernelHz = 0;         // SPI1/2/3 커널 클럭 (Hz)
static bool maskReq[MASK_SRC_COUNT] = {false, false};
static uint32_t maskReqMs[MASK_SRC_COUNT] = {0, 0};
static uint32_t maskTestUntilMs = 0;      // 이 시각까지 시험음
static uint8_t maskVolume = MASK_VOLUME_DEFAULT;
static float maskGain = 0.0f;             // 지금 이득 (0~1, 켜고 끌 때 서서히 움직인다)
static float maskKUp = 1.0f, maskKDn = 1.0f;
static float maskNorm = 1.0f;             // 성형한 잡음의 RMS 를 1 로 맞추는 값

// 잡음 성형: 흰 잡음 -> 1차 저역(800Hz, 낮은 쪽을 두껍게) -> 2차 고역(160Hz) -> 2차 저역(4500Hz).
// 방귀 / 소변 소리가 있는 대역(160~4500Hz)을 덮는다 (detector/masking.py 의 Masker 와 같은 생각).
struct MaskBiquad {
    float b0, b1, b2, a1, a2, z1, z2;
};
static MaskBiquad maskHp, maskLp;
static float maskPinkK = 1.0f, maskPinkZ = 0.0f;
static uint32_t maskRng = 0x2545F491u;

static void maskDesignBiquad(MaskBiquad &q, bool highpass, float f0, float fs) {
    const float w0 = 2.0f * PI * f0 / fs;
    const float cw = cosf(w0);
    const float alpha = sinf(w0) / (2.0f * 0.70710678f);
    const float a0 = 1.0f + alpha;
    if (highpass) {
        q.b0 = (1.0f + cw) * 0.5f / a0;
        q.b1 = -(1.0f + cw) / a0;
        q.b2 = q.b0;
    } else {
        q.b0 = (1.0f - cw) * 0.5f / a0;
        q.b1 = (1.0f - cw) / a0;
        q.b2 = q.b0;
    }
    q.a1 = -2.0f * cw / a0;
    q.a2 = (1.0f - alpha) / a0;
    q.z1 = 0.0f;
    q.z2 = 0.0f;
}

static inline float maskBiquadStep(MaskBiquad &q, float x) {
    const float y = q.b0 * x + q.z1;
    q.z1 = q.b1 * x - q.a1 * y + q.z2;
    q.z2 = q.b2 * x - q.a2 * y;
    return y;
}

// 성형한 잡음 한 샘플 (정규화 전)
static inline float maskNoiseSample() {
    maskRng ^= maskRng << 13;
    maskRng ^= maskRng >> 17;
    maskRng ^= maskRng << 5;
    const float white = static_cast<float>(static_cast<int32_t>(maskRng)) * (1.0f / 2147483648.0f);
    maskPinkZ += maskPinkK * (white - maskPinkZ);
    return maskBiquadStep(maskLp, maskBiquadStep(maskHp, maskPinkZ));
}

// 판정 결과를 넣는 곳. on=true 는 계속 다시 불러야 유지된다 (PC 명령은 MASK_CMD_TIMEOUT_MS 뒤에 꺼진다).
static void maskingRequest(MaskSource src, bool on) {
    maskReq[src] = on;
    maskReqMs[src] = millis();
}

static bool maskingWanted() {
    const uint32_t now = millis();
    if (maskReq[MASK_SRC_PC] && now - maskReqMs[MASK_SRC_PC] > MASK_CMD_TIMEOUT_MS) {
        maskReq[MASK_SRC_PC] = false;         // PC 가 멈췄다: 켜 둔 채로 두지 않는다
    }
    const bool test = (maskTestUntilMs != 0) && (static_cast<int32_t>(maskTestUntilMs - now) > 0);
    return maskReq[MASK_SRC_PC] || maskReq[MASK_SRC_DEVICE] || test;
}

// 절반 하나를 새 잡음으로 채운다. 이득은 절반 안에서 직선으로 움직인다 (딸깍 소리가 나지 않게).
static void maskFillHalf(int16_t *dst) {
    const float target = maskingWanted() ? 1.0f : 0.0f;
    const float k = (target > maskGain) ? maskKUp : maskKDn;
    const float g0 = maskGain;
    maskGain += k * (target - maskGain);
    const float g1 = maskGain;

    if (g0 < 1.0e-4f && g1 < 1.0e-4f) {
        maskGain = (target > 0.0f) ? g1 : 0.0f;
        memset(dst, 0, MASK_HALF_SAMPLES * sizeof(int16_t));
    } else {
        // 음량: 9 = -6dBFS(RMS), 한 칸 내려갈 때마다 3dB 작게
        const float level = powf(10.0f, (-6.0f - 3.0f * static_cast<float>(9 - maskVolume)) / 20.0f);
        const float scale = maskNorm * level * 32767.0f;
        const float dg = (g1 - g0) / static_cast<float>(MASK_HALF_FRAMES);
        float g = g0;
        for (uint16_t i = 0; i < MASK_HALF_FRAMES; i++) {
            float v = maskNoiseSample() * scale * g;
            g += dg;
            if (v > 32767.0f) {
                v = 32767.0f;
            } else if (v < -32768.0f) {
                v = -32768.0f;
            }
            const int16_t s = static_cast<int16_t>(v);
            dst[2 * i] = s;           // 왼쪽
            dst[2 * i + 1] = s;       // 오른쪽 (같은 소리)
        }
    }
    // DMA 는 메모리에서 읽는다: 캐시에만 있는 값을 메모리로 내려 보낸다
    SCB_CleanDCache_by_Addr(reinterpret_cast<uint32_t *>(dst), MASK_HALF_SAMPLES * sizeof(int16_t));
    digitalWrite(LEDG, (g1 > 0.05f) ? LOW : HIGH);    // 마스킹 음이 나가는 동안 녹색 LED
}

// DMA 가 지금 읽고 있지 않은 절반을 채운다. 메인 루프에서 계속 부른다.
static void pollMaskOutput() {
    if (!maskReady) {
        return;
    }
    // DMA 는 앞 절반부터 읽는다. 처음에는 버퍼가 0 으로 차 있으므로 '뒤 절반은 채워 둔 것'으로 시작한다.
    static int lastFilled = 1;
    const uint32_t ndtr = __HAL_DMA_GET_COUNTER(&hdma_spi2_tx);    // 버퍼 끝까지 남은 샘플 수
    const bool readingFirstHalf = (ndtr > MASK_HALF_SAMPLES);
    if (readingFirstHalf && lastFilled != 1) {
        maskFillHalf(&maskBuf[MASK_HALF_SAMPLES]);
        lastFilled = 1;
    } else if (!readingFirstHalf && lastFilled != 0) {
        maskFillHalf(&maskBuf[0]);
        lastFilled = 0;
    }
}

// PC 가 보낸 한 글자 명령
static void pollSerialCommands() {
    while (Serial.available() > 0) {
        const int c = Serial.read();
        if (c == 'M') {
            maskingRequest(MASK_SRC_PC, true);
        } else if (c == 'm') {
            maskingRequest(MASK_SRC_PC, false);
        } else if (c >= '0' && c <= '9') {
            maskVolume = static_cast<uint8_t>(c - '0');
        } else if (c == 'T') {
            maskTestUntilMs = millis() + 2000;
            if (maskTestUntilMs == 0) {
                maskTestUntilMs = 1;
            }
        }
    }
}

// I2S2 를 켜고 순환 DMA 송신을 시작한다. 실패하면 false (마스킹 음 없이 나머지는 그대로 동작한다).
#ifdef CALIBRATED_ANC
static void ancTxHalf(DMA_HandleTypeDef *);
static void ancTxFull(DMA_HandleTypeDef *);
static void ancTxError(DMA_HandleTypeDef *);
static void ancTxIrq() { HAL_DMA_IRQHandler(&hdma_spi2_tx); }
#endif
static bool initMaskI2S() {
    // 1) 핀: PD3 = CK, PB9 = WS, PI3 = SDO (모두 AF5)
    __HAL_RCC_GPIOB_CLK_ENABLE();
    __HAL_RCC_GPIOD_CLK_ENABLE();
    __HAL_RCC_GPIOI_CLK_ENABLE();

    GPIO_InitTypeDef gpio = {0};
    gpio.Mode = GPIO_MODE_AF_PP;
    gpio.Pull = GPIO_NOPULL;
    gpio.Speed = GPIO_SPEED_FREQ_MEDIUM;
    gpio.Alternate = GPIO_AF5_SPI2;
    gpio.Pin = GPIO_PIN_3;
    HAL_GPIO_Init(GPIOD, &gpio);
    gpio.Pin = GPIO_PIN_9;
    HAL_GPIO_Init(GPIOB, &gpio);
    gpio.Pin = GPIO_PIN_3;
    HAL_GPIO_Init(GPIOI, &gpio);

    // 2) 커널 클럭: SPI1/2/3 은 PLL1 의 Q 출력 (리셋 기본값과 같다. 다른 코드가 바꿔 놓았을 때를 대비해 다시 고른다)
#if defined(TDOA_MIC_REPLAY) || defined(CALIBRATED_ANC)
    uint32_t t = 0;
    if (!matchReplayClock(maskKernelHz, t, maskFs)) return false;
#else
    RCC_PeriphCLKInitTypeDef pclk = {0};
    pclk.PeriphClockSelection = RCC_PERIPHCLK_SPI123;
    pclk.Spi123ClockSelection = RCC_SPI123CLKSOURCE_PLL;
    if (HAL_RCCEx_PeriphCLKConfig(&pclk) != HAL_OK) {
        return false;
    }
    maskKernelHz = HAL_RCCEx_GetPeriphCLKFreq(RCC_PERIPHCLK_SPI123);
    if (maskKernelHz == 0) {
        return false;
    }

    // 3) 분주: fs = 커널 클럭 / (64 x (2 x I2SDIV + ODD))   (채널 길이 32비트, 마스터 클럭 출력 없음)
    uint32_t t = (maskKernelHz + 32UL * MASK_FS_TARGET) / (64UL * MASK_FS_TARGET);   // 반올림
    if (t < 2) {
        t = 2;
    } else if (t > 511) {
        t = 511;
    }
    maskFs = static_cast<float>(maskKernelHz) / (64.0f * static_cast<float>(t));

    // 4) 잡음 성형 필터와 이득 시상수 (실제 fs 로 계산)
    maskDesignBiquad(maskHp, true, 160.0f, maskFs);
    maskDesignBiquad(maskLp, false, 4500.0f, maskFs);
    maskPinkK = 1.0f - expf(-2.0f * PI * 800.0f / maskFs);
    const float halfS = static_cast<float>(MASK_HALF_FRAMES) / maskFs;
    maskKUp = 1.0f - expf(-halfS / MASK_ATTACK_S);
    maskKDn = 1.0f - expf(-halfS / MASK_RELEASE_S);
    double acc = 0.0;                                  // 성형한 잡음의 RMS 를 재서 1 로 맞춘다
    for (int i = 0; i < 2000; i++) {
        (void)maskNoiseSample();                       // 필터가 자리 잡을 때까지
    }
    for (int i = 0; i < 16000; i++) {
        const float v = maskNoiseSample();
        acc += static_cast<double>(v) * v;
    }
    const float rms = sqrtf(static_cast<float>(acc / 16000.0));
    maskNorm = (rms > 1.0e-6f) ? (1.0f / rms) : 1.0f;
#endif
    __HAL_RCC_SPI2_CLK_ENABLE();
    __HAL_RCC_SPI2_FORCE_RESET();
    __HAL_RCC_SPI2_RELEASE_RESET();
    const uint32_t odd = t & 1UL;
    const uint32_t div = t >> 1;

    // 5) I2S: 마스터 송신, Philips, 데이터 16비트, 채널 길이 32비트
    SPI2->CR1 = 0;
    SPI2->IFCR = 0x0FF8UL;
    SPI2->I2SCFGR = SPI_I2SCFGR_I2SMOD
                  | SPI_I2SCFGR_I2SCFG_1                    // 010 = 마스터 송신
                  | SPI_I2SCFGR_CHLEN                       // 채널 길이 32비트 (BCK = 64 fs)
                  | (div << SPI_I2SCFGR_I2SDIV_Pos)
                  | (odd << SPI_I2SCFGR_ODD_Pos);

    // 6) 순환 DMA (메모리 -> SPI2 TXDR, 16비트씩). IRQ 는 켜지 않는다.
    __HAL_RCC_DMA1_CLK_ENABLE();
    hdma_spi2_tx.Instance = DMA1_Stream1;
    hdma_spi2_tx.Init.Request = DMA_REQUEST_SPI2_TX;
    hdma_spi2_tx.Init.Direction = DMA_MEMORY_TO_PERIPH;
    hdma_spi2_tx.Init.PeriphInc = DMA_PINC_DISABLE;
    hdma_spi2_tx.Init.MemInc = DMA_MINC_ENABLE;
    hdma_spi2_tx.Init.PeriphDataAlignment = DMA_PDATAALIGN_HALFWORD;
    hdma_spi2_tx.Init.MemDataAlignment = DMA_MDATAALIGN_HALFWORD;
    hdma_spi2_tx.Init.Mode = DMA_CIRCULAR;
    hdma_spi2_tx.Init.Priority = DMA_PRIORITY_MEDIUM;
    hdma_spi2_tx.Init.FIFOMode = DMA_FIFOMODE_DISABLE;
    if (HAL_DMA_Init(&hdma_spi2_tx) != HAL_OK) {
        return false;
    }

    memset(maskBuf, 0, sizeof(maskBuf));
    SCB_CleanDCache_by_Addr(reinterpret_cast<uint32_t *>(maskBuf), sizeof(maskBuf));

#ifdef CALIBRATED_ANC
    hdma_spi2_tx.XferHalfCpltCallback = ancTxHalf;
    hdma_spi2_tx.XferCpltCallback = ancTxFull;
    hdma_spi2_tx.XferErrorCallback = ancTxError;
    NVIC_SetVector(DMA1_Stream1_IRQn, reinterpret_cast<uint32_t>(ancTxIrq));
    HAL_NVIC_SetPriority(DMA1_Stream1_IRQn, 5, 0);
    HAL_NVIC_ClearPendingIRQ(DMA1_Stream1_IRQn);
    HAL_NVIC_EnableIRQ(DMA1_Stream1_IRQn);
    if (HAL_DMA_Start_IT(&hdma_spi2_tx,
#else
    if (HAL_DMA_Start(&hdma_spi2_tx,
#endif
                      reinterpret_cast<uint32_t>(maskBuf),
                      reinterpret_cast<uint32_t>(&SPI2->TXDR),
                      MASK_TOTAL_SAMPLES) != HAL_OK) {
        return false;
    }

    // HAL_I2S_Transmit_DMA 와 같은 순서: DMA 시작 -> 송신 DMA 요청 켜기 -> SPI 켜기 -> 전송 시작
    SPI2->CFG1 |= SPI_CFG1_TXDMAEN;
#ifndef CALIBRATED_ANC
    SPI2->CR1 |= SPI_CR1_SPE;
    SPI2->CR1 |= SPI_CR1_CSTART;
#endif

    maskReady = true;
    return true;
}

// CMSIS-DSP 링크/동작 자가진단 (FFT + LMS 에코필터 + 복소/통계 함수)
static constexpr bool CMSIS_SELFTEST = true;

// 온디바이스 TDOA 자가진단: 임베드된 테스트벡터로 위치추정 -> Python 기대값과 대조
static constexpr bool TDOA_SELFTEST = true;

static void tdoaSelfTest() {
    tdoa_init();
    tdoa_result_t r = tdoa_localize(tdoa_testvec, nullptr);

    float ex = TV_EXP_X, ey = TV_EXP_Y;
    float dx = r.x - ex, dy = r.y - ey;
    float errcm = sqrtf(dx * dx + dy * dy) * 100.0f;

    Serial.print("TDOA selftest: est=(");
    Serial.print(r.x * 100.0f, 1);
    Serial.print(", ");
    Serial.print(r.y * 100.0f, 1);
    Serial.print(") cm, expected=(");
    Serial.print(ex * 100.0f, 1);
    Serial.print(", ");
    Serial.print(ey * 100.0f, 1);
    Serial.print(") cm, err=");
    Serial.print(errcm, 2);
    Serial.print("cm -> ");
    Serial.println(errcm <= 1.5f ? "PASS" : "FAIL");
}

static void cmsisDspSelfTest() {
    // 1) 실수 FFT (TDOA용)
    static float32_t fin[256];
    static float32_t fout[256];
    for (int i = 0; i < 256; i++) {
        fin[i] = arm_sin_f32(2.0f * PI * 10.0f * i / 256.0f);  // FastMath
    }
    arm_rfft_fast_instance_f32 S;
    arm_status st = arm_rfft_fast_init_f32(&S, 256);
    arm_rfft_fast_f32(&S, fin, fout, 0);

    static float32_t mag[129];
    arm_cmplx_mag_f32(fout, mag, 128);        // ComplexMath

    float32_t peak;
    uint32_t peakIdx;
    arm_max_f32(mag + 1, 128, &peak, &peakIdx); // Statistics (DC 제외)

    // 2) 정규화 LMS (AEC 에코필터)
    static float32_t lmsCoeff[32] = {0};
    static float32_t lmsState[32 + 1] = {0};
    arm_lms_norm_instance_f32 L;
    arm_lms_norm_init_f32(&L, 32, lmsCoeff, lmsState, 0.1f, 1);  // Filtering

    Serial.print("CMSIS-DSP selftest: rfft_init=");
    Serial.print(static_cast<int>(st));
    Serial.print(", peak_bin=");
    Serial.print(static_cast<int>(peakIdx + 1));
    Serial.print(" (expect 10), peak_mag=");
    Serial.println(peak);
}

#ifdef TDOA_MIC_REPLAY
static MicReplay replay;
static volatile uint32_t receivedHalves = 0;
static uint32_t consumedHalves = 0;
static uint32_t delayFrames = 0;
static bool replayRunning = false;
#ifdef MIC_LIVE_MONITOR
static uint32_t monitorTxHalves = 0;
static uint32_t monitorLostHalves = 0;
static void pollMonitorStatus() {
    if (Serial.available() <= 0 || Serial.read() != '?') return;
    char line[112];
    snprintf(line, sizeof(line), "MIC_MONITOR ok=%u fs=%lu delay=%lu rx=%lu tx=%lu lost=%lu\r\n",
             unsigned(replayRunning), (unsigned long)lroundf(maskFs), (unsigned long)delayFrames,
             (unsigned long)receivedHalves, (unsigned long)monitorTxHalves, (unsigned long)monitorLostHalves);
    Serial.print(line);
}
#endif

// Existing SAI2 DMA buffer and PCM conversion; count every completed half even
// when the foreground is busy. Callbacks only count, DSP runs in loop().
extern "C" void HAL_SAI_RxHalfCpltCallback(SAI_HandleTypeDef *sai) {
    if (sai == &hsai2a) receivedHalves += (receivedHalves & 1U) ? 2U : 1U;
}
extern "C" void HAL_SAI_RxCpltCallback(SAI_HandleTypeDef *sai) {
    if (sai == &hsai2a) receivedHalves += (receivedHalves & 1U) ? 1U : 2U;
}
static void replayRxDmaIrq() { HAL_DMA_IRQHandler(&hdma_sai2_rx); }

static bool startMicReplay() {
    if (!initSAI2_TDM_RX() || !initMaskI2S()) return false;
    const uint32_t rateHz = static_cast<uint32_t>(lroundf(maskFs));
    if (rateHz < 32000 || rateHz > 64000) return false;
    replay.begin(rateHz);
#ifdef MIC_LIVE_MONITOR
    // Allow for the array's propagation time, both TX halves and two RX halves.
    // Both peripherals use the same sample clock, so the delay stays fixed.
    delayFrames = replay.lookaheadFrames() + 2U * MASK_HALF_FRAMES + 2U * HALF_FRAMES;
#else
    delayFrames = rateHz;
#endif
    // The DMA writes to cacheable AXI SRAM. Discard even dirty startup zeros.
    SCB_CleanInvalidateDCache_by_Addr(dmaBuf, sizeof(dmaBuf));
    NVIC_SetVector(DMA1_Stream0_IRQn, reinterpret_cast<uint32_t>(replayRxDmaIrq));
    HAL_NVIC_SetPriority(DMA1_Stream0_IRQn, 6, 0);
    HAL_NVIC_ClearPendingIRQ(DMA1_Stream0_IRQn);
    HAL_NVIC_EnableIRQ(DMA1_Stream0_IRQn);
    return HAL_SAI_Receive_DMA(&hsai2a, reinterpret_cast<uint8_t *>(dmaBuf),
                               DMA_TOTAL_WORDS) == HAL_OK;
}

static void processReplayInput() {
    const uint32_t count = receivedHalves;
    if (count == consumedHalves) return;
    const size_t halfIndex = (count - 1U) & 1U;
    uint32_t *half = dmaBuf + halfIndex * HALF_WORDS;
    static uint32_t snapshot[HALF_WORDS];
    SCB_InvalidateDCache_by_Addr(half, HALF_WORDS * sizeof(uint32_t));
    memcpy(snapshot, half, sizeof(snapshot));
    // If DMA crossed into this half during the copy, take the next complete one.
    const uint32_t left = __HAL_DMA_GET_COUNTER(&hdma_sai2_rx);
    if (receivedHalves != count || ((left > HALF_WORDS) ? 0U : 1U) == halfIndex) return;
    const uint32_t missed = count - consumedHalves - 1U;
#ifdef MIC_LIVE_MONITOR
    monitorLostHalves += missed;
#endif
    if (missed) replay.skip(missed * HALF_FRAMES);
    consumedHalves = count;
    for (unsigned i = 0; i < HALF_FRAMES; ++i) {
        int16_t channels[CHANNEL_COUNT];
        for (unsigned ch = 0; ch < CHANNEL_COUNT; ++ch) {
            channels[ch] = static_cast<int16_t>(toTestSample(snapshot[i * CHANNEL_COUNT + ch]));
        }
        replay.push(channels);
    }
}

static void fillReplayOutput() {
    // Start from the true input frame corresponding to the next DAC half.
    // Once anchored, the shared hardware clock keeps both frame counters in step.
    static int lastHalf = 1;
    static bool anchored = false;
    static uint32_t nextPlayFrame = 0;
    const uint32_t count = receivedHalves;
    const uint32_t rxLeft = __HAL_DMA_GET_COUNTER(&hdma_sai2_rx);
    const uint32_t txLeft = __HAL_DMA_GET_COUNTER(&hdma_spi2_tx);
    if (!rxLeft || !txLeft || count != receivedHalves) return;
    const uint32_t rxOffset = (DMA_TOTAL_WORDS - rxLeft) / CHANNEL_COUNT;
    if (rxOffset / HALF_FRAMES != (count & 1U)) return; // pending boundary IRQ
    const int freeHalf = (txLeft > MASK_HALF_SAMPLES) ? 1 : 0;
    if (freeHalf == lastHalf) return;
    const uint32_t untilPlay = (txLeft - freeHalf * MASK_HALF_SAMPLES) / 2U;
    // Leave enough time to finish the cache write before DMA reaches this half.
    if (untilPlay < 32U) return;
    const uint32_t observed = count * HALF_FRAMES + rxOffset % HALF_FRAMES + untilPlay;
    const int32_t slip = static_cast<int32_t>(observed - nextPlayFrame);
    if (!anchored || slip > 8 || slip < -8) nextPlayFrame = observed;
    anchored = true;
    int16_t *dst = maskBuf + freeHalf * MASK_HALF_SAMPLES;
    replay.render(dst, MASK_HALF_FRAMES, nextPlayFrame - delayFrames + replay.lookaheadFrames());
    SCB_CleanDCache_by_Addr(reinterpret_cast<uint32_t *>(dst), MASK_HALF_SAMPLES * sizeof(int16_t));
    nextPlayFrame += MASK_HALF_FRAMES;
    lastHalf = freeHalf;
#ifdef MIC_LIVE_MONITOR
    ++monitorTxHalves;
#endif
}
#endif

#ifdef CALIBRATED_ANC
#ifdef SOUND_DETECT
static volatile bool soundLocalMode = false;
static void soundPublishFrame(const int16_t channels[4], uint32_t frameIndex);
static int16_t soundAudioStep(int16_t original, uint32_t sourceFrame, int16_t channels[4]);
static bool soundPrepare(uint32_t rate);
static void soundOnStop();
static bool soundCommand(const char *line);
#endif
#include "AncTransport.inc"
#ifdef SOUND_DETECT
#include "SoundTransport.inc"
#endif
#endif

void setup() {
    Serial.begin(2000000);

#ifndef SOUND_DETECT
    uint32_t startTime = millis();
    while (!Serial && millis() - startTime < 3000) {
        delay(10);
    }
#endif

    pinMode(LEDB, OUTPUT);
    digitalWrite(LEDB, HIGH);
    pinMode(LEDR, OUTPUT);
    digitalWrite(LEDR, HIGH);        // 소등 (Portenta LED는 LOW가 점등)
    pinMode(LEDG, OUTPUT);
    digitalWrite(LEDG, HIGH);        // 마스킹 음이 나가는 동안 점등

#ifdef CALIBRATED_ANC
    ancReady = startAnc();
    digitalWrite(LEDR, ancReady ? HIGH : LOW);
    digitalWrite(LEDG, ancReady ? LOW : HIGH);
#ifdef SOUND_DETECT
    startSoundDetect();
#endif
    return;
#endif

#ifdef TDOA_MIC_REPLAY
    replayRunning = startMicReplay();
    digitalWrite(LEDR, replayRunning ? HIGH : LOW);
    digitalWrite(LEDG, replayRunning ? LOW : HIGH);
    Serial.print(replayRunning ? "Mic replay ready, sample rate Hz: " : "Mic replay init failed, rate Hz: ");
    Serial.println(maskFs, 2);
    return;
#endif

    Serial.println("Portenta H7 + PCM1840 SAI TDM 4CH test start");
    Serial.println("Expected FSYNC: 48000 Hz");
    Serial.println("Expected BCLK : 6144000 Hz");

    if (LIVE_TDOA) {
        Serial.println("MODE: LIVE TDOA (on-device, 15cm zone, parabolic)");
        Serial.println("Result: [C3 3C][seq u16][x_mm i16][y_mm i16][rms u16][pwr u16] LE, 12 bytes");
    } else if (STREAM_BINARY) {
        Serial.print("MODE: BINARY STREAM, decim=");
        Serial.print(RAW_DECIMATION);
        Serial.print(", out_rate=");
        Serial.print(SAMPLE_RATE / RAW_DECIMATION);
        Serial.println(" Hz");
        Serial.println("Frame: [A5 5A][seq u16][ch0..3 i16] LE, 12 bytes");
    } else {
        Serial.println("STAT format:");
        Serial.println("STAT,seq,rms1,rms2,rms3,rms4,peak1,peak2,peak3,peak4,mean1,mean2,mean3,mean4");
        Serial.println("RAW format:");
        Serial.println("RAW,seq,ch1,ch2,ch3,ch4");
    }

    if (CMSIS_SELFTEST) {
        cmsisDspSelfTest();
    }

    if (TDOA_SELFTEST) {
        tdoaSelfTest();
    }

    if (!initSAI2_TDM_RX()) {
        Serial.println("ERROR: SAI2 init failed");

        while (true) {
            digitalWrite(LEDB, LOW);
            delay(100);
            digitalWrite(LEDB, HIGH);
            delay(100);
        }
    }

    Serial.println("SAI2 init OK");

    if (MASK_OUTPUT) {
        if (initMaskI2S()) {
            Serial.print("MASK I2S OK: kernel=");
            Serial.print(maskKernelHz);
            Serial.print(" Hz, fs=");
            Serial.print(maskFs, 1);
            Serial.println(" Hz, pins CK=PD3 WS=PB9 SDO=PI3, cmd: M=on m=off 0-9=volume T=test");
            if (MASK_BOOT_TEST_MS > 0) {
                maskTestUntilMs = millis() + MASK_BOOT_TEST_MS;   // 켤 때 시험음: 스피커 경로 확인용
            }
        } else {
            Serial.print("ERROR: MASK I2S init failed (kernel=");
            Serial.print(maskKernelHz);
            Serial.println(" Hz). Masking output disabled, capture continues");
        }
    }

    if (STREAM_BINARY || LIVE_TDOA) {
        // 순환 DMA 시작 (한 번만 호출, 이후 하드웨어가 계속 채움)
        HAL_StatusTypeDef dmaStatus = HAL_SAI_Receive_DMA(
            &hsai2a,
            reinterpret_cast<uint8_t *>(dmaBuf),
            DMA_TOTAL_WORDS
        );

        if (dmaStatus != HAL_OK) {
            Serial.print("ERROR: SAI DMA start failed, status=");
            Serial.println(static_cast<int>(dmaStatus));
        } else {
            Serial.println("SAI DMA streaming started");
        }
    }
}

void loop() {
#ifdef CALIBRATED_ANC
    serviceAncHost();
#ifdef SOUND_DETECT
    serviceSoundDetect();
#endif
    return;
#endif
#ifdef TDOA_MIC_REPLAY
    if (replayRunning) {
        fillReplayOutput();
        processReplayInput();
    }
#ifdef MIC_LIVE_MONITOR
    pollMonitorStatus();
#endif
    return;
#endif
    // 마스킹: PC 명령을 읽고, 내보낼 절반을 채운다 (아래 수신 처리와 같은 루프에서 폴링)
    if (MASK_OUTPUT) {
        pollSerialCommands();
        pollMaskOutput();
    }

    if (LIVE_TDOA) {
        // 온디바이스 위치추정: DMA 윈도우 수집 -> 주기적 tdoa_localize -> 결과 송출
        pollAndLocalize();
        return;
    }

    if (STREAM_BINARY) {
        // 순환 DMA + 캐시 무효화 기반 스트리밍 (블로킹 수신 없음).
        // 절반(256 frame @48k ≈ 5.3ms)보다 빠르게만 폴링하면 손실 없음.
        pollAndStreamDMA();
        return;
    }

    // ---- 레거시 ASCII 디버그 모드 (블로킹 폴링 수신) ----
    HAL_StatusTypeDef status = HAL_SAI_Receive(
        &hsai2a,
        reinterpret_cast<uint8_t *>(rxBuffer),
        WORDS_PER_BLOCK,
        1000
    );

    if (status == HAL_OK) {
        blockSeq++;

        // LED 토글: 데이터 수신 중인지 눈으로 확인
        if (blockSeq % 100 == 0) {
            digitalWrite(LEDB, !digitalRead(LEDB));
        }

        if (blockSeq % PRINT_STATS_EVERY_N_BLOCKS == 0) {
            printStats();
        }

        if (PRINT_RAW_SAMPLES && blockSeq % PRINT_RAW_EVERY_N_BLOCKS == 0) {
            printRawSamples();
        }
    } else {
        Serial.print("ERROR: HAL_SAI_Receive failed, status=");
        Serial.print(static_cast<int>(status));
        Serial.print(", hal_error=");
        Serial.println(HAL_SAI_GetError(&hsai2a));

        delay(500);
    }
}
