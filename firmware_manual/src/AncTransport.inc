// Included after the existing Portenta SAI2 RX / SPI2 TX setup functions.
// One TX DMA interrupt per half. The audio ISR never calls USB or allocates.
#include "AncTiming.h"
#ifdef SOUND_DETECT
static bool soundReceivingKnownData();
static void soundReadKnownData();
static bool soundSendingKnownData();
static void soundSendKnownData();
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
    if (anc.mode != AncOutput::Idle
#ifdef SOUND_DETECT
        && !soundLocalMode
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
        drive = soundAudioStep(drive, ancFrame + i, channels);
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
static void ancStop() {
    NVIC_DisableIRQ(DMA1_Stream1_IRQn);
    anc.changeMode(AncOutput::Idle);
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
static void ancCommand(const char *line) {
#ifdef SOUND_DETECT
    if (soundCommand(line)) return;
#endif
    if (!strcmp(line, "X")) {
        ancStop();
#ifdef SOUND_DETECT
        // A partially transmitted local status line may have been discarded.
        Serial.print("\n");
#endif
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
    bool primary = !strcmp(line, "P");
    if (!pro && !run && !primary) { Serial.print("ERR CMD\n"); return; }
    NVIC_DisableIRQ(DMA1_Stream1_IRQn);
    ancResetQueue();
    if (pro) anc.setProbe(ref - 1, error - 1);
    else anc.changeMode(run ? AncOutput::Run : AncOutput::Primary);
    NVIC_EnableIRQ(DMA1_Stream1_IRQn);
    Serial.print(pro ? "OK C\n" : (run ? "OK R\n" : "OK P\n"));
}

static void ancSendAudio() {
    if (ancPendingPos == ancPendingSize) {
        // Continuous capture makes a full batch every ~4.9 ms. Never flush a
        // partial batch: X intentionally discards it before the stop ACK.
        if (ancWrite - ancRead < ancWireBatchBlocks) return;
        __DMB();
        for (unsigned b = 0; b < ancWireBatchBlocks; ++b) {
            const AncWireBlock &block = ancQueue[ancRead % ancQueueBlocks];
            for (unsigned i = 0; i < MASK_HALF_FRAMES; ++i) {
                uint8_t *p = ancPending + FRAME_BYTES * (b * MASK_HALF_FRAMES + i);
                p[0] = 0xA5; p[1] = 0x5A;
                putLE16(p + 2, uint16_t(block.firstFrame + i));
                for (unsigned j = 0; j < 4; ++j) putLE16(p + 4 + 2*j, uint16_t(block.pcm[i][j]));
            }
            // Release each fully copied slot; the ISR never waits for USB.
            __DMB();
            ++ancRead;
        }
        ancPendingPos = 0;
        ancPendingSize = sizeof(ancPending);
    }
    uint32_t sent = 0;
    _SerialUSB.send_nb(ancPending + ancPendingPos, ancPendingSize - ancPendingPos, &sent, true);
    ancPendingPos += sent;
}

static void serviceAncHost() {
    static bool wasConnected = false;
    static char command[560];
    static unsigned length = 0;
    static bool overflow = false;
    if (!Serial) {
        if (wasConnected) {
#ifdef SOUND_DETECT
            if (!soundLocalMode || anc.mode == AncOutput::Monitor) ancStop();
#else
            ancStop();
#endif
            length = 0; overflow = false;
        }
        wasConnected = false;
        return;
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
    if (ancReady && !ancFault && anc.mode != AncOutput::Idle
#ifdef SOUND_DETECT
        && !soundLocalMode
#endif
    ) ancSendAudio();
}
