// Included after the existing Portenta SAI2 RX / SPI2 TX setup functions.
// One TX DMA interrupt per half. The audio ISR never calls USB or allocates.
#include "AncTiming.h"
#ifdef SOUND_DETECT
static bool soundReceivingKnownData();
static void soundReadKnownData();
static bool soundSendingKnownData();
static void soundSendKnownData();
static void soundSendText();
static bool soundTextPending();
#endif
static_assert(MASK_HALF_FRAMES == 32, "ANC timing assumes 32 stereo frames per half");
static constexpr unsigned ancDelayTarget = 96;
static constexpr unsigned ancInternalQueueBlocks = 256;
struct AncWireBlock {
    uint32_t firstFrame;
    int16_t pcm[MASK_HALF_FRAMES][4];
};
#ifdef SOUND_DETECT
// Optional calibrated raw-stream backlog storage. Only the CPU accesses this
// queue; SAI/SPI DMA buffers stay in their original internal SRAM. Zero opts
// out at build time. Allocation failure preserves the original small queue.
#ifndef ANC_RAW_SDRAM_BLOCKS
#define ANC_RAW_SDRAM_BLOCKS 16384
#endif
static_assert(ANC_RAW_SDRAM_BLOCKS == 0 ||
              (ANC_RAW_SDRAM_BLOCKS >= 256 && ANC_RAW_SDRAM_BLOCKS <= 24576 &&
               ANC_RAW_SDRAM_BLOCKS % 8 == 0),
              "ANC raw SDRAM queue must be zero or 256..24576 blocks in multiples of eight");
static AncWireBlock ancInternalQueue[ancInternalQueueBlocks];
static AncWireBlock *ancQueue = ancInternalQueue;
static unsigned ancQueueBlocks = ancInternalQueueBlocks;
#else
static constexpr unsigned ancQueueBlocks = ancInternalQueueBlocks;
static AncWireBlock ancQueue[ancQueueBlocks];
#endif
static volatile uint32_t ancWrite = 0, ancRead = 0;
static AncOutput anc;
static volatile bool ancReady = false;
static volatile bool ancFault = false;
static uint32_t ancRate = 0;
static volatile unsigned ancDelay = 0;
static uint32_t ancFrame = 0;
// A 32-frame block is only 384 bytes: sending it immediately creates a short
// high-speed USB packet, completing the host transfer every block. Windows
// then sustained only ~384 kB/s, below the required 625 kB/s. Batch eight
// blocks into six full 512-byte packets without changing the ISR timeline.
static constexpr unsigned ancWireBatchBlocks = 8;
static uint8_t ancPending[ancWireBatchBlocks * MASK_HALF_FRAMES * FRAME_BYTES];
static_assert(sizeof(ancPending) % 512U == 0, "Raw USB batches must have no short packet tail");
static unsigned ancPendingPos = 0, ancPendingSize = 0;
// PV (화면용 스트림): P 와 같은 무음 수음이지만 보낼 때 두 프레임을 평균해 절반(26 kHz)만 보낸다.
// 이 빌드의 USB 는 원본 전부(625 kB/s)를 실시간의 82% 로만 내보내 노트북 화면이 점점 밀렸다 (2026-11-23).
// 수음, 필터, DAC 는 그대로다: 바뀌는 것은 전경에서 프레임을 싸는 이 한 곳뿐이다.
static bool ancViewStream = false;
// LV: 보드가 판정하고 스피커를 내는 동안(로컬 모드)에도 화면용 스트림을 보낸다.
// 판정 글줄(SD1 / DET / ACT)과 프레임이 한 통로를 같이 쓴다: 글줄은 프레임 묶음 사이에만 끼운다.
// KNV / KNVE (알려진 음원의 상쇄 + 마스킹을 내면서 화면용 스트림을 보낸다)도 이 표시를 켠다.
static volatile bool ancViewLocal = false;
// 연결이 끊긴 것을 봤다 (오디오 인터럽트가 0.6 ms 마다 본다): 전경 루프가 보기 전에 다시 이어졌어도 정리하게 한다.
// ancTxReopened = 그 끊김에 대해 송신 통로를 이미 다시 열었다 (판정 계산 도중에는 mannerYield 쪽이 먼저 연다).
static volatile bool ancSawDisconnect = false;
static volatile bool ancTxReopened = false;
static AncPhaseGuard ancPhase;
static uint32_t ancLastFillCycles = 0, ancFrameCycles = 0;
static bool ancHaveFillCycles = false;
enum AncFaultReason : uint32_t {
    AncDmaFault = 1, AncPeripheralFault, AncSnapshotFault,
    AncDeadlineFault, AncPhaseHardFault, AncPhaseMeanFault
};
static volatile uint32_t faultReason = 0;
#ifdef SOUND_DETECT
static volatile uint32_t soundMaxIrqCycles = 0;
static volatile uint32_t faultSpi = 0, faultSai = 0, faultLead = 0, faultSlip = 0;
#endif

static void ancTxError(DMA_HandleTypeDef *) {
    if (ancFault) return; // Preserve the first fault snapshot.
    if (!faultReason) faultReason = AncDmaFault;
#ifdef SOUND_DETECT
    faultSpi = SPI2->SR;
    faultSai = SAI2_Block_A->SR;
#endif
    ancFault = true;
    ancReady = false;
    // SPI no longer requests new audio; the converter mutes on clock loss.
    CLEAR_BIT(SPI2->CR1, SPI_CR1_SPE);
    // No DMA requests remain after SPE is cleared. Erase both halves so no
    // old waveform can repeat if a future explicit recovery restarts clocks.
    memset(maskBuf, 0, sizeof(maskBuf));
    SCB_CleanDCache_by_Addr(reinterpret_cast<uint32_t *>(maskBuf), sizeof(maskBuf));
}

static void ancTimingFault(AncFaultReason reason) {
    faultReason = reason;
    ancTxError(nullptr);
}

// TX -> RX -> TX brackets the RX observation. Matching TX counters and a
// sub-frame CPU-time bound reject snapshots straddling a DMA transfer or a
// preemption. Bounded retries; no spin waiting for a peripheral transition.
static bool ancSnapshot(unsigned &rxLeft, unsigned &txLeft) {
    for (unsigned attempt = 0; attempt < 4; ++attempt) {
        const uint32_t start = DWT->CYCCNT;
        const unsigned before = __HAL_DMA_GET_COUNTER(&hdma_spi2_tx);
        const unsigned rx = __HAL_DMA_GET_COUNTER(&hdma_sai2_rx);
        const unsigned after = __HAL_DMA_GET_COUNTER(&hdma_spi2_tx);
        const uint32_t elapsed = DWT->CYCCNT - start;
        if (before && before == after && before <= MASK_TOTAL_SAMPLES &&
            rx && rx <= DMA_TOTAL_WORDS && elapsed < ancFrameCycles) {
            rxLeft = rx; txLeft = after;
            return true;
        }
    }
    return false;
}

static void ancFill(unsigned halfIndex) {
    const uint32_t beginCycles = DWT->CYCCNT;
    if (!ancReady) return; // pre-cleared silence until both clocks are started
    unsigned rxLeft = 0, txLeft = 0;
    if (!ancSnapshot(rxLeft, txLeft)) { ancTimingFault(AncSnapshotFault); return; }
    const unsigned lead = ancWritableLead(halfIndex, txLeft, MASK_HALF_SAMPLES);
    // Already close to reuse (e.g. debug pause): stop instead of modifying
    // active audio or replaying an old block indefinitely.
    if (ancFault || (SAI2_Block_A->SR & (SAI_xSR_OVRUDR | SAI_xSR_WCKCFG)) ||
        (SPI2->SR & SPI_SR_UDR)) {
#ifdef SOUND_DETECT
        faultLead = lead;
#endif
        ancTimingFault(AncPeripheralFault);
        return;
    }
    // Also detect full ring/callback cycles missed while a higher-priority
    // handler blocked us: modulo-512 phase alone cannot detect those gaps.
    if (lead < 4 || (ancHaveFillCycles &&
        beginCycles - ancLastFillCycles > 2U * MASK_HALF_FRAMES * ancFrameCycles)) {
#ifdef SOUND_DETECT
        faultLead = lead;
#endif
        ancTimingFault(AncDeadlineFault);
        return;
    }
    ancLastFillCycles = beginCycles;
    ancHaveFillCycles = true;
    const unsigned rxAt = (DMA_TOTAL_WORDS - rxLeft) / CHANNEL_COUNT;
    // Choose a fixed 96-frame timeline, independent of boot-time RX/TX phase.
    // Thereafter step by one block. NEVER re-anchor to a jittery observation.
    constexpr unsigned ringFrames = DMA_TOTAL_WORDS / CHANNEL_COUNT;
    const unsigned observed = (rxAt + lead + ringFrames - ancDelayTarget) % ringFrames;
    static unsigned next = 0;
    if (!ancDelay) {
        next = observed;
        ancDelay = ancDelayTarget;
    }
    const unsigned slip = (observed + ringFrames - next) % ringFrames;
    const AncPhaseGuard::Result phase = ancPhase.observe(observed, next, ringFrames);
    if (phase != AncPhaseGuard::Accept) {
#ifdef SOUND_DETECT
        faultSlip = slip;
        faultLead = lead;
#endif
        ancTimingFault(phase == AncPhaseGuard::HardSlip ? AncPhaseHardFault : AncPhaseMeanFault);
        return;
    }
    const unsigned first = next;
    next = (first + MASK_HALF_FRAMES) % ringFrames;
    // Each frame occupies 16 bytes; align both ends to whole cache lines.
    // Read wrapped spans separately so invalidation cannot touch adjacent objects.
    const unsigned end = first + MASK_HALF_FRAMES;
    const unsigned firstEnd = end < ringFrames ? end : ringFrames;
    const unsigned alignedFirst = first & ~1U;
    SCB_InvalidateDCache_by_Addr(dmaBuf + alignedFirst * CHANNEL_COUNT,
        (((firstEnd + 1U) & ~1U) - alignedFirst) * CHANNEL_COUNT * sizeof(uint32_t));
    if (end > ringFrames)
        SCB_InvalidateDCache_by_Addr(dmaBuf, ((end - ringFrames + 1U) & ~1U)
                                     * CHANNEL_COUNT * sizeof(uint32_t));
    // Work in CPU scratch. A preemption during filtering must never let us
    // write a DMA half that has already become active by the time we resume.
    int16_t pendingDac[MASK_HALF_SAMPLES];
    // The foreground consumes finished blocks. If USB falls behind, sequence
    // numbers still represent real acquisition time; local control continues.
    AncWireBlock *out = nullptr;
    {
        // 끊기는 순간을 놓치지 않는다: 전경 루프는 판정 계산(0.3초) 동안 연결 상태를 보지 못한다.
        static bool hostWasConnected = false;
        const bool hostConnected = _SerialUSB.connected();
        if (hostWasConnected && !hostConnected) ancSawDisconnect = true;
        hostWasConnected = hostConnected;
    }
    // KNV / KNVE (알려진 음원 + 화면용 스트림)는 Idle 인 채로 스트림을 낸다: 그때는 ancViewLocal 이 켜져 있다.
    // 다른 모드에서는 ancViewLocal 이 LV(Run) 에서만 참이므로 이 조건의 값은 지금까지와 같다.
    if ((anc.mode != AncOutput::Idle || ancViewLocal)
#ifdef SOUND_DETECT
        && (!soundLocalMode || ancViewLocal)
#endif
        && ancWrite - ancRead < ancQueueBlocks) {
        out = &ancQueue[ancWrite % ancQueueBlocks];
        out->firstFrame = ancFrame;
    }
    for (unsigned i = 0; i < MASK_HALF_FRAMES; ++i) {
        const uint32_t *adc = dmaBuf + ((first + i) % ringFrames) * CHANNEL_COUNT;
        int16_t channels[4];
        for (unsigned ch = 0; ch < 4; ++ch) channels[ch] = int16_t(toTestSample(*adc++));
#ifdef SOUND_DETECT
        soundPublishFrame(channels, ancFrame + i);
#endif
        int16_t drive = anc.process(channels);
#ifdef SOUND_DETECT
        drive = soundAudioStep(drive, ancFrame + i);
#endif
        pendingDac[2*i] = pendingDac[2*i + 1] = drive;
        if (out) memcpy(out->pcm[i], channels, sizeof(channels));
    }
    const uint32_t priorMask = __get_PRIMASK();
    __disable_irq();
    const unsigned commitLead = ancWritableLead(halfIndex,
        __HAL_DMA_GET_COUNTER(&hdma_spi2_tx), MASK_HALF_SAMPLES);
    // Only this bounded 128-byte copy + cache clean is uninterruptible. Four
    // frames reserve ~77us at 52kHz; filtering/SDRAM copies remain preemptible.
    if (commitLead < 4 || DWT->CYCCNT - beginCycles >= MASK_HALF_FRAMES * ancFrameCycles) {
        __set_PRIMASK(priorMask);
#ifdef SOUND_DETECT
        faultLead = commitLead;
#endif
        ancTimingFault(AncDeadlineFault);
        return;
    }
    int16_t *dac = maskBuf + halfIndex * MASK_HALF_SAMPLES;
    memcpy(dac, pendingDac, sizeof(pendingDac));
    SCB_CleanDCache_by_Addr(reinterpret_cast<uint32_t *>(dac), sizeof(pendingDac));
    __set_PRIMASK(priorMask);
    if (out) { __DMB(); ++ancWrite; }
    ancFrame += MASK_HALF_FRAMES;
#ifdef SOUND_DETECT
    const uint32_t elapsed = DWT->CYCCNT - beginCycles;
    if (elapsed > soundMaxIrqCycles) soundMaxIrqCycles = elapsed;
#endif
}
static void ancTxHalf(DMA_HandleTypeDef *) { ancFill(0); }
static void ancTxFull(DMA_HandleTypeDef *) { ancFill(1); }

static bool startAnc() {
    if (!initSAI2_TDM_RX() || !initMaskI2S()) return false;
    ancRate = uint32_t(lroundf(maskFs));
    if (ancRate < 32000 || ancRate > 64000) return false;
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    ancFrameCycles = SystemCoreClock / ancRate;
#ifdef SOUND_DETECT
    if (!soundPrepare(ancRate)) return false;
#if ANC_RAW_SDRAM_BLOCKS > 0
    // soundPrepare already initializes SDRAM and reserves detector/TDOA
    // storage. Do not call SDRAM.begin again (it re-adds the same heap arena).
    // Each record is 260 B: 16384 blocks hold 524288 frames in 4160 KiB.
    if (ancQueue == ancInternalQueue) {
        AncWireBlock *large = static_cast<AncWireBlock *>(
            SDRAM.malloc(size_t(ANC_RAW_SDRAM_BLOCKS) * sizeof(AncWireBlock)));
        if (large) { ancQueue = large; ancQueueBlocks = ANC_RAW_SDRAM_BLOCKS; }
    }
#endif
#endif
    anc.begin(ancRate);
    SCB_CleanInvalidateDCache_by_Addr(dmaBuf, sizeof(dmaBuf));
    if (HAL_SAI_Receive_DMA(&hsai2a, reinterpret_cast<uint8_t *>(dmaBuf), DMA_TOTAL_WORDS) != HAL_OK)
        return false;
    // Prime the ADC history so the first serviced TX half reads complete data.
    delay(4);
    ancReady = true;
    SET_BIT(SPI2->CR1, SPI_CR1_SPE);
    SET_BIT(SPI2->CR1, SPI_CR1_CSTART);
    return true;
}

static void ancResetQueue() {
    ancRead = ancWrite;
    ancPendingPos = ancPendingSize = 0;
}
// 화면용 표시 둘은 인터럽트를 막은 동안에 끈다: KNV / KNVE 에서는 Idle 이어도 ancViewLocal 이 참이면 고리에 블록이
// 들어가므로, 고리를 비운 뒤에 끄면 그 사이의 인터럽트가 한 블록을 남긴다.
// KNV / KNVE 는 고리를 앞쪽 절반(8192블록)만 쓴다: 끝날 때 원래 크기로 되돌린다 (KT 기록의 자리가 줄지 않게).
static void ancStop() {
    NVIC_DisableIRQ(DMA1_Stream1_IRQn);
    anc.changeMode(AncOutput::Idle);
    ancViewStream = false;
    ancViewLocal = false;
#ifdef SOUND_DETECT
    ancQueueBlocks = ancQueue == ancInternalQueue ? ancInternalQueueBlocks : unsigned(ANC_RAW_SDRAM_BLOCKS);
#endif
    ancResetQueue();
    NVIC_EnableIRQ(DMA1_Stream1_IRQn);
#ifdef SOUND_DETECT
    soundOnStop();
#endif
}
static bool ancNumber(const char *&p, long lo, long hi, int &n) {
    if (*p != ' ') return false;
    while (*p == ' ') ++p;
    char *end = nullptr;
    const long v = strtol(p, &end, 10);
    if (p == end || v < lo || v > hi) return false;
    p = end;
    n = int(v);
    return true;
}
static void ancUsbCommand(const char *line);
static void ancCommand(const char *line) {
    if (line[0] == '!') { ancUsbCommand(line); return; }
#ifdef SOUND_DETECT
    if (soundCommand(line)) return;
#endif
    if (!strcmp(line, "X")) {
        ancStop();
        // 빈 줄을 먼저 보낸다: 보내다 만 글줄이 버려졌을 수 있고, 끊겼다가 송신 통로를 다시 연 뒤의
        // 첫 패킷은 PC 가 버릴 수 있다 (데이터 토글이 어긋난다). 빈 줄이 그 자리를 맡는다.
        Serial.print("\n");
        Serial.print("OK X\n"); return;
    }
    if (!strcmp(line, "?") && anc.mode == AncOutput::Idle) {
        if (!ancReady || ancFault || !ancDelay) { Serial.print("ERR AUDIO\n"); return; }
        char status[64];
        snprintf(status, sizeof(status), "ANC1 fs=%lu delay=%u taps=64\n", (unsigned long)ancRate, ancDelay);
        Serial.print(status);
        return;
    }
    if (!ancReady || ancFault) return;
    if (!strcmp(line, "+") || !strcmp(line, "-") || !strcmp(line, ".")) {
        NVIC_DisableIRQ(DMA1_Stream1_IRQn);
        if (line[0] == '-') anc.mute();
#ifdef SOUND_DETECT
        else if (line[0] == '.' && anc.mode == AncOutput::Monitor) anc.monitorHeartbeat();
#endif
        else if ((line[0] == '+' && anc.mode == AncOutput::Run && anc.configured) ||
                 (line[0] == '.' && anc.mode == AncOutput::Probe)) anc.renew();
        NVIC_EnableIRQ(DMA1_Stream1_IRQn);
        return;
    }
    // Begin each command transaction with X. No ASCII crosses the data stream.
    if (anc.mode != AncOutput::Idle) return;
    const char *p = line + 1;
    int ref = 0, error = 0;
    if (line[0] == 'F') {
        int16_t coefs[AncOutput::taps];
        bool ok = ancNumber(p, 1, 4, ref);
        for (unsigned i = 0; ok && i < AncOutput::taps; ++i) {
            int value = 0;
            ok = ancNumber(p, -32768, 32767, value);
            coefs[i] = int16_t(value);
        }
        NVIC_DisableIRQ(DMA1_Stream1_IRQn);
        anc.configured = false;
        ok = ok && *p == 0 && anc.setFilter(ref - 1, coefs);
        NVIC_EnableIRQ(DMA1_Stream1_IRQn);
        Serial.print(ok ? "OK F\n" : "ERR F\n");
        return;
    }
    bool pro = line[0] == 'C' && ancNumber(p, 1, 4, ref) && ancNumber(p, 1, 4, error)
               && ref != error && *p == 0;
    bool run = !strcmp(line, "R") && anc.configured;
    const bool view = !strcmp(line, "PV");
    bool primary = view || !strcmp(line, "P");
    if (!pro && !run && !primary) { Serial.print("ERR CMD\n"); return; }
    NVIC_DisableIRQ(DMA1_Stream1_IRQn);
    ancResetQueue();
    ancViewStream = view;
    if (pro) anc.setProbe(ref - 1, error - 1);
    else anc.changeMode(run ? AncOutput::Run : AncOutput::Primary);
    NVIC_EnableIRQ(DMA1_Stream1_IRQn);
    Serial.print(pro ? "OK C\n" : (run ? "OK R\n" : (view ? "OK PV\n" : "OK P\n")));
}

static void ancSendAudio() {
    if (ancPendingPos == ancPendingSize) {
        // Continuous capture makes a full batch every ~4.9 ms. Never flush a
        // partial batch: X intentionally discards it before the stop ACK.
        if (ancWrite - ancRead < ancWireBatchBlocks) return;
        __DMB();
        // 화면용이면 한 블록(32프레임)을 16프레임으로: 일련번호는 줄인 뒤의 프레임 번호라 받는 쪽에서 이어진다.
        // 8블록 = 1536바이트 = 512바이트 패킷 3개 (짧은 꼬리 패킷이 없다).
        const unsigned step = ancViewStream ? 2U : 1U;
        const unsigned perBlock = MASK_HALF_FRAMES / step;
        for (unsigned b = 0; b < ancWireBatchBlocks; ++b) {
            const AncWireBlock &block = ancQueue[ancRead % ancQueueBlocks];
            for (unsigned i = 0; i < perBlock; ++i) {
                uint8_t *p = ancPending + FRAME_BYTES * (b * perBlock + i);
                p[0] = 0xA5; p[1] = 0x5A;
                if (step == 1U) {
                    putLE16(p + 2, uint16_t(block.firstFrame + i));
                    for (unsigned j = 0; j < 4; ++j) putLE16(p + 4 + 2*j, uint16_t(block.pcm[i][j]));
                } else {
                    putLE16(p + 2, uint16_t((block.firstFrame >> 1) + i));
                    for (unsigned j = 0; j < 4; ++j) {
                        const int32_t pair = int32_t(block.pcm[2*i][j]) + int32_t(block.pcm[2*i + 1][j]);
                        putLE16(p + 4 + 2*j, uint16_t(int16_t(pair >> 1)));
                    }
                }
            }
            // Release each fully copied slot; the ISR never waits for USB.
            __DMB();
            ++ancRead;
        }
        ancPendingPos = 0;
        ancPendingSize = FRAME_BYTES * ancWireBatchBlocks * perBlock;
    }
    uint32_t sent = 0;
    _SerialUSB.send_nb(ancPending + ancPendingPos, ancPendingSize - ancPendingPos, &sent, true);
    ancPendingPos += sent;
}

#ifdef SOUND_DETECT
// LV 에서 USB 로 내보내는 단 하나의 길. 전경 루프와, 판정 계산 도중의 mannerYield 가 부른다 (같은 스레드).
// 프레임 묶음을 보내는 도중에는 글줄을 시작하지 않고, 글줄을 보내는 도중에는 묶음을 시작하지 않는다:
// 받는 쪽은 경계에서 첫 바이트(A5 = 프레임, 그 밖 = 줄바꿈까지 글줄)만 보고 가른다.
static void ancPumpView() {
    if (ancPendingPos != ancPendingSize) {
        uint32_t sent = 0;
        _SerialUSB.send_nb(ancPending + ancPendingPos, ancPendingSize - ancPendingPos, &sent, true);
        ancPendingPos += sent;
        return;
    }
    if (soundTextPending()) { soundSendText(); return; }
    ancSendAudio();
}
#endif

// USB 송신 통로 되살리기.
// 이 코어(arduino-mbed, STM32)는 터미널이 끊길 때(DTR 이 내려갈 때) 보내던 전송이 있으면 그것을 중단하는데,
// 그 중단이 엔드포인트를 닫아 버린다 (USBPhyHw::endpoint_abort 가 HAL_PCD_EP_Close 를 부른다). 닫힌 엔드포인트는
// USB 가 다시 구성될 때까지 열리지 않는다: 그 뒤로는 프로그램은 돌지만 PC 로 아무것도 가지 않는다 (RESET 을 눌러야 했다).
// 스트림 도중에 포트가 닫히면 (창을 그냥 닫음, 프로그램이 죽음, X 가 처리되기 전에 닫힘) 이렇게 된다. 2026-11-23 실측:
// P / PV / LV 모두, 닫은 뒤 다시 열면 X 와 ? 에 답이 없었다.
// 그래서 끊긴 것을 보면 송신 엔드포인트를 지우고, 송신 FIFO 를 비우고, 같은 설정으로 다시 연다 (USB 가 구성된
// 상태일 때만. 케이블이 빠진 경우에는 스택이 엔드포인트를 스스로 지우고 다시 만든다). 다시 연 뒤의 첫 패킷은
// PC 가 버릴 수 있다 (데이터 토글이 어긋날 수 있다): 도구들은 X 부터 보내고, X 의 답은 빈 줄 하나를 먼저 보낸다.
// 반드시 끊긴 직후에만 한다. PC 가 읽고 있는 도중에 (예: X 를 받았을 때) 하면 송신이 아예 죽는다
// (2026-11-23: 그렇게 해 봤더니 수십 번 뒤에 RESET 을 눌러야 하는 상태가 됐다).
struct AncCdcAccess : public arduino::USBSerial {
    static void reopenTx(arduino::USBSerial &s) {
        core_util_critical_section_enter();          // USB 인터럽트와 섞이지 않게 (기다리는 고리는 수십 us 로 묶었다)
        if (PluggableUSBD().configured()) {
            const usb_ep_t in = s.*(&AncCdcAccess::_bulk_in);
            const unsigned number = in & 0x7FU;
            USB_OTG_GlobalTypeDef *usb = USB_OTG_HS;
            USB_OTG_INEndpointTypeDef *ep = (USB_OTG_INEndpointTypeDef *)
                (uint32_t(usb) + USB_OTG_IN_ENDPOINT_BASE + number * USB_OTG_EP_REG_SIZE);
            PluggableUSBD().endpoint_remove(in);     // 걸려 있던 전송을 멈추고 엔드포인트를 닫는다
            // 송신 FIFO 를 비운다. 중단된 전송의 데이터가 FIFO 에 남아 있으면 그 뒤의 전송이 끝나지 않는다
            // (막힌 상태에서 읽은 값: DTXFSTS 5 = 빈 자리 5워드, 정상은 129. DIEPTSIZ 는 다음 전송 5바이트에서 멈춰 있었다).
            for (unsigned i = 0; i < 2000U && (ep->DIEPCTL & USB_OTG_DIEPCTL_EPENA); ++i) {}
            for (unsigned i = 0; i < 2000U && !(usb->GRSTCTL & USB_OTG_GRSTCTL_AHBIDL); ++i) {}
            usb->GRSTCTL = USB_OTG_GRSTCTL_TXFFLSH | (number << USB_OTG_GRSTCTL_TXFNUM_Pos);
            for (unsigned i = 0; i < 2000U && (usb->GRSTCTL & USB_OTG_GRSTCTL_TXFFLSH); ++i) {}
            PluggableUSBD().endpoint_add(in, CDC_MAX_PACKET_SIZE, USB_EP_TYPE_BULK,
                mbed::callback(static_cast<arduino::USBCDC *>(&s), &AncCdcAccess::_send_isr));
            s.*(&AncCdcAccess::_tx_in_progress) = false;
            s.*(&AncCdcAccess::_tx_size) = 0;
            s.*(&AncCdcAccess::_tx_buf) = s.*(&AncCdcAccess::_tx_buffer);
        }
        core_util_critical_section_exit();
    }
};

static void ancReopenUsbTx() { AncCdcAccess::reopenTx(_SerialUSB); }

// 진단: !N 은 지금의 USB 송신 상태를 잡아 둔다. !R 로 읽는다.
static uint32_t ancUsbDiag[16];
struct AncCdcDiag : public arduino::USBSerial {
    static void capture(arduino::USBSerial &s, uint32_t *d) {
        const unsigned ep = (s.*(&AncCdcDiag::_bulk_in)) & 0x7FU;
        USB_OTG_GlobalTypeDef *usb = USB_OTG_HS;
        const uint32_t base = uint32_t(usb);
        USB_OTG_DeviceTypeDef *dev = (USB_OTG_DeviceTypeDef *)(base + USB_OTG_DEVICE_BASE);
        USB_OTG_INEndpointTypeDef *in = (USB_OTG_INEndpointTypeDef *)(base + USB_OTG_IN_ENDPOINT_BASE + ep * USB_OTG_EP_REG_SIZE);
        d[0] = 0x55AA0001u; d[1] = millis(); d[2] = ep;
        d[3] = (uint32_t(s.*(&AncCdcDiag::_terminal_connected)) << 0) | (uint32_t(s.*(&AncCdcDiag::_tx_in_progress)) << 1) |
               (uint32_t(s.*(&AncCdcDiag::_rx_in_progress)) << 2) | (uint32_t(PluggableUSBD().configured()) << 3);
        d[4] = s.*(&AncCdcDiag::_tx_size);
        d[5] = in->DIEPCTL; d[6] = in->DIEPINT; d[7] = in->DIEPTSIZ; d[8] = in->DTXFSTS;
        d[9] = dev->DAINT; d[10] = dev->DAINTMSK; d[11] = dev->DIEPMSK; d[12] = dev->DIEPEMPMSK; d[13] = dev->DSTS;
        d[14] = usb->GINTSTS; d[15] = usb->GINTMSK;
    }
};
static void ancUsbCommand(const char *line) {
    if (!strcmp(line, "!R")) {
        char text[320];
        unsigned n = snprintf(text, sizeof(text), "USBDIAG");
        for (unsigned i = 0; i < 16; ++i) n += snprintf(text + n, sizeof(text) - n, " %08lx", (unsigned long)ancUsbDiag[i]);
        snprintf(text + n, sizeof(text) - n, "\n");
        Serial.print(text);
    } else if (!strcmp(line, "!N")) {       // 지금 상태 (막히지 않았을 때 견줄 값)
        AncCdcDiag::capture(_SerialUSB, ancUsbDiag);
        Serial.print("OK !N\n");
    }
}

static void serviceAncHost() {
    static bool wasConnected = false;
    static char command[560];
    static unsigned length = 0;
    static bool overflow = false;
    const bool connected = Serial;
    if (!connected || ancSawDisconnect) {
        if (wasConnected || ancSawDisconnect) {
#ifdef SOUND_DETECT
            // LV 는 노트북 화면이 있어야 뜻이 있는 모드다: 끊기면 같이 끝낸다 (큐와 마스킹이 남지 않게)
            if (!soundLocalMode || anc.mode == AncOutput::Monitor || ancViewLocal) ancStop();
#else
            ancStop();
#endif
            length = 0; overflow = false;
            if (!ancTxReopened) ancReopenUsbTx();
            ancSawDisconnect = false;
            ancTxReopened = false;
        }
        wasConnected = false;
        if (!connected) return;
    }
    wasConnected = true;
#ifdef SOUND_DETECT
    if (soundReceivingKnownData()) { soundReadKnownData(); return; }
    if (soundSendingKnownData()) { soundSendKnownData(); return; }
#endif
    for (unsigned i = 0; i < 128 && Serial.available() > 0; ++i) {
        const int c = Serial.read();
        if (c == '\n') {
            command[length] = 0;
            if (!overflow && length) ancCommand(command);
            if (overflow) { ancStop(); Serial.print("ERR LENGTH\n"); }
            length = 0; overflow = false;
#ifdef SOUND_DETECT
            if (soundReceivingKnownData() || soundSendingKnownData()) break;
#endif
        } else if (c != '\r') {
            if (c < ' ' || c > '~' || length >= sizeof(command) - 1) overflow = true;
            else command[length++] = char(c);
        }
    }
#ifdef SOUND_DETECT
    // LV 는 오디오 오류가 난 뒤에도 내보낸다: 오류를 알리는 글줄이 ancPumpView 로만 나간다
    if (soundLocalMode && ancViewLocal) ancPumpView();
    else if (ancReady && !ancFault && anc.mode != AncOutput::Idle && !soundLocalMode) ancSendAudio();
#else
    if (ancReady && !ancFault && anc.mode != AncOutput::Idle) ancSendAudio();
#endif
}
