// Local inference consumes a CPU-only SPSC queue. The original ANC ISR and
// calibrated 96-frame reference -> DAC path never wait for inference or USB.
// Included after AncTransport.inc; SOUND_DETECT only.
#include "PredictiveMeter.h"
#include "KnownSourcePlayer.h"
#include "KnownSourceCapture.h"
#include "GardenPlayer.h"
#include <new>
static constexpr unsigned soundInputBlocks = 1024; // More than half a second of 4-channel capture.
struct SoundInputBlock {
    uint32_t firstFrame;
    int16_t channels[MASK_HALF_FRAMES][4];
};
static SoundInputBlock *soundInput = nullptr;
static volatile uint32_t soundWrite = 0, soundRead = 0, soundDrops = 0;
static volatile bool soundCaptureEnabled = false;
static bool soundInitialized = false;
static float soundMonitorGainDb = 3.0f;
static float soundMaskGainDb = 3.0f;
static volatile bool soundHybridMode = false;
static bool soundUrineOnly = false;
static PredictiveMeter soundPredictiveMeter;
// Construct the legacy host-controlled ANC player once in zero-initialized
// storage. Its scratch arrays need RAM but need no copy in flash.
alignas(KnownSourcePlayer) static uint8_t soundKnownStorage[sizeof(KnownSourcePlayer)];
static KnownSourcePlayer *soundKnownPlayer = nullptr;
static GardenPlayer soundGarden;
static volatile bool soundGardenMode = false;
static bool soundGardenWaitClean = false;
static KnownSourceFrame *soundKnownFrames = nullptr;
static volatile bool soundKnownMode = false;
static volatile bool soundAuditionRaw = false;
static uint32_t soundAuditionFrame = 0;
static bool soundKnownLoaded = false, soundKnownQuiet = false, soundKnownReceiving = false;
static bool soundKnownAdaptive = false, soundKnownUnpacked = false;
static unsigned soundKnownRef = 0, soundKnownError = 1, soundKnownCount = 0;
static size_t soundKnownBytes = 0;
static uint32_t soundKnownCrc = ~0u, soundKnownExpectedCrc = 0, soundKnownLastRxMs = 0;
static KnownSourceCapture soundKnownCapture;
static int16_t soundKnownMicRef = 0, soundKnownMicError = 0;
static bool soundKnownDownloading = false;
static size_t soundKnownSent = 0, soundKnownChunkSize = 0, soundKnownChunkOffset = 0;
alignas(4) static uint8_t soundKnownChunk[1024];
static HybridMasker soundMasker;
static volatile unsigned soundMaskPeak = 0;
static bool soundMaskArmed = true;
static bool soundToneGuard = false;
static bool soundZoneVeto = false, soundZoneCenter = false;
static sounddetect::Result soundLast = {};
static uint32_t soundLastInferenceUs = 0, soundMaxInferenceUs = 0;
static uint32_t soundLastStatusMs = 0;
static bool soundFaultReported = false;
static uint32_t soundExpectedFrame = 0;
static bool soundHaveExpectedFrame = false;

// Complete lines only; a slow/absent USB host cannot block acquisition.
static constexpr unsigned soundTextSlots = 8, soundTextBytes = 896;
static char soundText[soundTextSlots][soundTextBytes];
static uint16_t soundTextLengths[soundTextSlots];
static uint32_t soundTextWrite = 0, soundTextRead = 0, soundTextDrops = 0;
static unsigned soundTextOffset = 0;

static int16_t soundAudioStep(int16_t original, uint32_t sourceFrame, int16_t channels[4]) {
    if (soundGardenMode) return soundGarden.sample(sourceFrame + ancDelay, ancRate);
    if (soundAuditionRaw && anc.mode == AncOutput::Primary) {
        int16_t out = 0;
        if (soundAuditionFrame < soundKnownCount * 4U) {
            const unsigned i = soundAuditionFrame / 4U;
            const int fraction = int(soundAuditionFrame % 4U);
            const int a = soundKnownFrames[i].drive;
            const int b = i + 1 < soundKnownCount ? soundKnownFrames[i + 1].drive : 0;
            out = int16_t(((4 - fraction) * a + fraction * b) / 4);
            ++soundAuditionFrame;
        }
        // Same raw channel mapping as the C 4 2 probe. Record the actual command,
        // including the silent tail, while preserving the J2/J3 microphones.
        channels[0] = channels[3];
        channels[3] = out;
        return out;
    }
    if (soundKnownMode) {
        const int16_t out = soundKnownPlayer->sample(sourceFrame);
        soundPredictiveMeter.emitted(out, soundKnownPlayer->gate(), sourceFrame);
        soundKnownCapture.record(sourceFrame, soundKnownMicRef, soundKnownMicError, out,
                                 soundKnownPlayer->gate(), soundKnownPlayer->sourceIndex());
        return out;
    }
    static unsigned blockPeak = 0;
    if (sourceFrame % MASK_HALF_FRAMES == 0) blockPeak = 0;
    const int16_t drive = soundMasker.process(original, sourceFrame + ancDelay);
    const int32_t mask = soundMasker.maskSample();
    const unsigned peak = unsigned(mask < 0 ? -mask : mask);
    if (peak > blockPeak) blockPeak = peak;
    if (sourceFrame % MASK_HALF_FRAMES == MASK_HALF_FRAMES - 1) soundMaskPeak = blockPeak;
    if (soundLocalMode && soundUrineOnly && anc.usesOscillator())
        soundPredictiveMeter.emitted(drive, anc.frameRequested(), sourceFrame);
    return drive;
}

static void soundPublishFrame(const int16_t channels[4], uint32_t frameIndex) {
    static SoundInputBlock *block = nullptr;
    if (soundKnownMode) {
        soundKnownMicRef = channels[soundKnownRef]; soundKnownMicError = channels[soundKnownError];
        soundKnownPlayer->push(channels[soundKnownRef], channels[soundKnownError], frameIndex);
        soundPredictiveMeter.observe(channels, frameIndex);
        return;
    }
    if (soundLocalMode && soundUrineOnly && anc.usesOscillator()) soundPredictiveMeter.observe(channels, frameIndex);
    if (!soundCaptureEnabled) return;
    const unsigned offset = frameIndex % MASK_HALF_FRAMES;
    if (!offset) {
        block = nullptr;
        if (soundWrite - soundRead < soundInputBlocks) {
            block = &soundInput[soundWrite % soundInputBlocks];
            block->firstFrame = frameIndex;
        } else {
            soundDrops += MASK_HALF_FRAMES;
        }
    }
    if (!block) return;
    memcpy(block->channels[offset], channels, sizeof(block->channels[offset]));
    if (offset + 1 == MASK_HALF_FRAMES) { __DMB(); ++soundWrite; }
}

static void soundClearText() {
    soundTextRead = soundTextWrite;
    soundTextOffset = 0;
}
static void soundQueueText(const char *line) {
    if (!Serial) return;
    if (soundTextWrite - soundTextRead >= soundTextSlots) { ++soundTextDrops; return; }
    const unsigned slot = soundTextWrite % soundTextSlots;
    const unsigned size = strlen(line);
    if (size >= soundTextBytes) { ++soundTextDrops; return; }
    memcpy(soundText[slot], line, size);
    soundTextLengths[slot] = size;
    ++soundTextWrite;
}
static void soundSendText() {
    if (!Serial) { soundClearText(); return; }
    if (soundTextRead == soundTextWrite) return;
    const unsigned slot = soundTextRead % soundTextSlots;
    uint32_t sent = 0;
    _SerialUSB.send_nb(reinterpret_cast<uint8_t *>(soundText[slot]) + soundTextOffset,
        soundTextLengths[slot] - soundTextOffset, &sent, true);
    soundTextOffset += sent;
    if (soundTextOffset == soundTextLengths[slot]) {
        ++soundTextRead;
        soundTextOffset = 0;
    }
}
static bool soundOutputEnabled() {
    if (soundGardenMode) return ancReady && !ancFault && soundGarden.playing();
    if (soundKnownMode) return ancReady && !ancFault && soundKnownPlayer->driving();
    return ancReady && !ancFault && (anc.outputEnabled() || soundMasker.audible());
}
static double soundAncGainDb(bool target = false) {
    const int32_t q15 = target ? anc.trialGainTargetQ15() : anc.trialGainQ15();
    return 20.0 * log10(double(q15) / 32768.0); // Foreground reporting only.
}
// Requested physical action, intentionally independent of the preceding gain
// ramp. For example ACT mask appears before its first audible DAC sample.
static unsigned soundAction() {
    if (!ancReady || ancFault) return 0;
    if (soundGardenMode) return soundGarden.playing() ? 5 : 0;
    if (soundKnownMode) return soundKnownPlayer->gate() && !soundKnownQuiet ? 1 : 0;
    if (anc.usesOscillator() && !anc.oscillatorReady() && anc.mode == AncOutput::Run) return 0;
    if (soundMasker.toneRequested()) return 4;
    if (soundMasker.requested()) return 2;
    if (anc.monitorRequested()) return 3;
    if (anc.mode == AncOutput::Run && anc.configured && anc.requested()) return 1;
    return 0;
}
static const char *soundActionName() {
    const unsigned action = soundAction();
    if (action == 5) return "garden";
    return action == 4 ? "tone" : (action == 2 ? "mask" : (action == 1 ? "anc" : (action == 3 ? "monitor" : "none")));
}
static void soundReportAction() {
    if (!soundLocalMode) return; // X/?/F/C/P calibration handshakes require quiet Idle.
    static unsigned previous = 99;
    const unsigned action = soundAction();
    if (previous == action) return;
    previous = action;
    char text[224];
    snprintf(text, sizeof(text),
        "ACT frame=%lu action=%s calibrated=%u mask_gain_db=%.1f mask_peak=%u mask_peak_max=%u mask_frames=%lu tone_frames=%lu\n",
        (unsigned long)ancFrame, soundActionName(), unsigned(anc.configured), double(soundMaskGainDb),
        unsigned(soundMaskPeak), soundMasker.peakMax(), (unsigned long)soundMasker.emittedFrames(),
        (unsigned long)soundMasker.toneFrames());
    soundQueueText(text);
}
static const char *soundModeName() {
    if (soundGardenMode) return "urine_garden";
    if (soundKnownMode) return "known_B";
    if (anc.mode == AncOutput::Idle) return "idle";
    if (anc.mode == AncOutput::Probe) return "probe";
    if (anc.mode == AncOutput::Primary) return "primary";
    if (anc.mode == AncOutput::Monitor) return "monitor";
    return soundLocalMode ? (soundUrineOnly ? "urine_anc" : (soundHybridMode ? "hybrid" : "local")) : "external";
}
static void soundAppendController(char *text, unsigned capacity) {
    unsigned used = strlen(text);
    if (used && text[used - 1] == '\n') --used;
    if (used >= capacity) return;
    if (soundGardenMode) {
        snprintf(text + used, capacity - used,
            " controller=garden garden_count=%u garden_frames=%u garden_peak=%u garden_listening=%u garden_asset_db=3\n",
            soundGarden.triggers(), soundGarden.frames(), soundGarden.peak(), unsigned(!soundGardenWaitClean));
        return;
    }
    if (soundKnownMode) {
        snprintf(text + used, capacity - used,
            " controller=preview known_ref=%u known_error=%u known_frames=%u known_quiet=%u known_lock=%u known_index=%.3f known_conf=%.4f known_ppm=%.3f known_peak=%u known_peak_max=%u known_driven=%lu known_adaptive=%u known_fit=%u known_gate=%u known_stage=%u known_n=%u known_quality=%.3f known_band_spill=%u known_output_percent=%u known_ab=%u\n",
            soundKnownRef + 1, soundKnownError + 1, soundKnownCount, unsigned(soundKnownQuiet),
            unsigned(soundKnownPlayer->locked()), double(soundKnownPlayer->sourceIndex()),
            double(soundKnownPlayer->confidence()), double(soundKnownPlayer->ratePpm()),
            soundKnownPlayer->peak(), soundKnownPlayer->peakMax(), (unsigned long)soundKnownPlayer->drivenFrames(),
            unsigned(soundKnownAdaptive), unsigned(soundKnownPlayer->fitReady()), unsigned(soundKnownPlayer->gate()),
            soundKnownPlayer->fitStage(), soundKnownPlayer->fitSamples(), double(soundKnownPlayer->fitQualityDb()),
            unsigned(soundKnownPlayer->bandSpill()), soundKnownPlayer->outputPercent(), soundKnownPlayer->abPass());
        return;
    }
    const char *name = !anc.configured ? "none" : (anc.usesOscillator() ? "osc" : "fir");
    snprintf(text + used, capacity - used,
        " controller=%s osc_count=%u osc_ref=%u osc_error=%u osc_ready=%u osc_fault=%u\n",
        name, anc.usesOscillator() ? anc.oscillatorCount() : 0,
        anc.oscillatorReference() + 1, anc.oscillatorError() + 1,
        unsigned(anc.oscillatorReady()), unsigned(anc.oscillatorFault()));
}
static void soundStatus() {
    char text[soundTextBytes];
    const uint32_t cyclesPerUs = SystemCoreClock / 1000000U;
    snprintf(text, sizeof(text),
        "SD1 fs=%lu ready=%u fault=%u mode=%s calibrated=%u output=%u action=%s ref=%u gain_db=%.1f mask_gain_db=%.1f mask_peak=%u mask_peak_max=%u mask_frames=%lu tone_frames=%lu mask_armed=%u zone_veto=%u zone_target=%s delay=%u rx=%lu drops=%lu irq_max_us=%lu infer_max_us=%lu log_drops=%lu profile=%s urine_min=%.6f fart_min=%.6f anc_gain_db=%.2f anc_gain_target_db=%.2f anc_peak=%u anc_peak_max=%u\n",
        (unsigned long)ancRate, unsigned(ancReady), unsigned(ancFault), soundModeName(),
        unsigned(anc.configured), unsigned(soundOutputEnabled()), soundActionName(), anc.reference + 1,
        double(soundMonitorGainDb), double(soundMaskGainDb), unsigned(soundMaskPeak), soundMasker.peakMax(),
        (unsigned long)soundMasker.emittedFrames(), (unsigned long)soundMasker.toneFrames(),
        unsigned(soundMaskArmed), unsigned(soundZoneVeto),
        soundZoneCenter ? "center" : "cover", ancDelay, (unsigned long)ancFrame, (unsigned long)soundDrops,
        (unsigned long)(cyclesPerUs ? soundMaxIrqCycles / cyclesPerUs : 0),
        (unsigned long)soundMaxInferenceUs, (unsigned long)soundTextDrops,
        sounddetect::playbackProfile() ? "playback" : "standard",
        sounddetect::urineThreshold(), sounddetect::fartThreshold(),
        soundAncGainDb(), soundAncGainDb(true), anc.firPeak(), anc.firPeakMax());
    soundAppendController(text, sizeof(text));
    soundQueueText(text);
    if (ancFault) {
        snprintf(text, sizeof(text), "AUDIO_FAULT reason=%lu spi=%lx sai=%lx lead=%lu slip=%lu phase_max=%u phase_sum=%d\n",
            (unsigned long)faultReason, (unsigned long)faultSpi, (unsigned long)faultSai,
            (unsigned long)faultLead, (unsigned long)faultSlip, ancPhase.maxAbs(), ancPhase.sum());
        soundQueueText(text);
    }
}
static void soundReport(const sounddetect::Result &r) {
    char text[soundTextBytes];
    snprintf(text, sizeof(text),
        "DET end=%lu valid=%u urine=%u fart=%u audio_u=%u audio_f=%u urine_logit=%.6f fart_logit=%.6f level_db=%.2f channel=%u output=%u action=%s calibrated=%u gain_db=%.1f mask_gain_db=%.1f x=%.3f y=%.3f loc=%u zone=%d conf=%.3f infer_us=%lu prep_us=%lu feat_us=%lu anc_gain_db=%.2f anc_gain_target_db=%.2f anc_peak=%u anc_peak_max=%u\n",
        (unsigned long)r.endFrame, unsigned(r.valid), unsigned(r.urine), unsigned(r.fart),
        unsigned(r.audioUrine), unsigned(r.audioFart),
        double(r.urineLogit), double(r.fartLogit), double(r.levelDb), unsigned(r.channel) + 1,
        unsigned(soundOutputEnabled()), soundActionName(), unsigned(anc.configured), double(soundMonitorGainDb),
        double(soundMaskGainDb), double(r.xMeters), double(r.yMeters), unsigned(r.localized), int(r.inZone),
        double(r.tdoaConfidence), (unsigned long)soundLastInferenceUs,
        (unsigned long)r.preprocessUs, (unsigned long)r.featuresUs,
        soundAncGainDb(), soundAncGainDb(true), anc.firPeak(), anc.firPeakMax());
    soundAppendController(text, sizeof(text));
    soundQueueText(text);
}
static void soundReportMeter() {
    if (!soundKnownMode && (!soundLocalMode || !soundUrineOnly || !anc.usesOscillator())) return;
    PredictiveMeter::Result r;
    if (!soundPredictiveMeter.pop(r) || !r.count) return;
    char text[384];
    snprintf(text, sizeof(text),
        "METER end=%lu n=%lu ref=%u error=%u lo=%.1f hi=%.1f ref_rms=%.4f error_rms=%.4f ref_wide_rms=%.4f error_wide_rms=%.4f gate_fraction=%.6f drive_fraction=%.6f drive_peak=%u mixed=%u dropped=%lu\n",
        (unsigned long)r.end, (unsigned long)r.count, soundPredictiveMeter.reference() + 1,
        soundPredictiveMeter.error() + 1, double(soundPredictiveMeter.low()), double(soundPredictiveMeter.high()),
        double(sqrtf(r.refPower / r.count)), double(sqrtf(r.errorPower / r.count)),
        double(sqrtf(r.refWidePower / r.count)), double(sqrtf(r.errorWidePower / r.count)),
        double(r.gateCount) / r.count, double(r.driveCount) / r.count, r.peak,
        unsigned(r.gateCount != 0 && r.gateCount != r.count), (unsigned long)soundPredictiveMeter.dropped());
    soundQueueText(text);
}

static void soundOnStop() {
    // Disable IRQ hooks before invalidating their SDRAM table. The ADC and
    // DAC continue running throughout allocation, CRC checking and model setup.
    NVIC_DisableIRQ(DMA1_Stream1_IRQn);
    soundKnownMode = false;
    soundGardenMode = false;
    soundGarden.stop();
    soundGardenWaitClean = false;
    soundAuditionRaw = false;
    NVIC_EnableIRQ(DMA1_Stream1_IRQn);
    soundKnownReceiving = soundKnownLoaded = soundKnownDownloading = false;
    if (soundKnownFrames) { SDRAM.free(soundKnownFrames); soundKnownFrames = nullptr; }
    soundPredictiveMeter.disable();
    soundCaptureEnabled = false;
    soundLocalMode = false;
    soundHybridMode = false;
    soundUrineOnly = false;
    NVIC_DisableIRQ(DMA1_Stream1_IRQn);
    soundMasker.stop(ancFrame + ancDelay);
    NVIC_EnableIRQ(DMA1_Stream1_IRQn);
    soundMaskArmed = true;
    soundToneGuard = false;
    __DMB();
    soundRead = soundWrite;
    soundClearText();
    if (soundInitialized) sounddetect::reset();
    soundLast = {};
    soundHaveExpectedFrame = false;
}
static void soundStartLocal(bool monitor, unsigned reference = 0, bool hybrid = false, bool urineOnly = false,
                            bool garden = false) {
    soundPredictiveMeter.disable();
    soundCaptureEnabled = false;
    sounddetect::reset(); // Foreground only, with audio IRQ still running.
    soundRead = soundWrite;
    soundLast = {};
    soundHaveExpectedFrame = false;
    soundClearText();
    NVIC_DisableIRQ(DMA1_Stream1_IRQn);
    ancResetQueue();
    soundGarden.stop();
    soundGardenWaitClean = false;
    soundGardenMode = garden;
    soundMasker.stop(ancFrame + ancDelay);
    if (monitor) anc.setMonitor(reference);
    else anc.changeMode(AncOutput::Run);
    if (urineOnly && anc.usesOscillator()) {
        anc.enableOscillatorForUrine();
        soundPredictiveMeter.start();
    }
    soundLocalMode = true;
    soundHybridMode = hybrid;
    soundUrineOnly = urineOnly;
    soundMaskArmed = true;
    soundToneGuard = false;
    soundCaptureEnabled = true;
    NVIC_EnableIRQ(DMA1_Stream1_IRQn);
    soundLastStatusMs = millis();
}

static bool soundFloat(const char *&p, float &value) {
    if (*p != ' ') return false;
    while (*p == ' ') ++p;
    char *end = nullptr;
    value = strtof(p, &end);
    if (!end || end == p || !isfinite(value)) return false;
    p = end;
    return true;
}
static bool soundReceivingKnownData() { return soundKnownReceiving; }
static bool soundSendingKnownData() { return soundKnownDownloading; }

static void soundSendKnownData() {
    const size_t total = size_t(soundKnownCapture.count()) * sizeof(KnownSourceCapture::Row);
    if (soundKnownChunkOffset == soundKnownChunkSize) {
        if (soundKnownSent == total) {
            soundKnownDownloading = false;
            Serial.print("OK END\n");
            return;
        }
        soundKnownChunkSize = total - soundKnownSent;
        if (soundKnownChunkSize > sizeof(soundKnownChunk)) soundKnownChunkSize = sizeof(soundKnownChunk);
        memcpy(soundKnownChunk, soundKnownCapture.data() + soundKnownSent, soundKnownChunkSize);
        soundKnownChunkOffset = 0;
    }
    uint32_t sent = 0;
    _SerialUSB.send_nb(soundKnownChunk + soundKnownChunkOffset, soundKnownChunkSize - soundKnownChunkOffset, &sent, true);
    soundKnownChunkOffset += sent; soundKnownSent += sent;
}

static void soundReadKnownData() {
    const size_t limit = size_t(soundKnownCount) * (soundKnownAdaptive ? 8U : 6U);
    uint8_t *target = reinterpret_cast<uint8_t *>(soundKnownFrames);
    unsigned available = unsigned(Serial.available());
    if (available > 2048) available = 2048;
    if (available > limit - soundKnownBytes) available = unsigned(limit - soundKnownBytes);
    if (available) soundKnownLastRxMs = millis();
    for (unsigned i = 0; i < available; ++i) {
        const int value = Serial.read();
        if (value < 0) break;
        target[soundKnownBytes++] = uint8_t(value);
        soundKnownCrc ^= uint8_t(value);
        for (unsigned bit = 0; bit < 8; ++bit)
            soundKnownCrc = (soundKnownCrc >> 1) ^ (0xEDB88320u & (0u - (soundKnownCrc & 1u)));
    }
    if (soundKnownBytes == limit) {
        soundKnownReceiving = false;
        soundQueueText("OK DATA\n");
    } else if (!available && millis() - soundKnownLastRxMs > 3000U) {
        soundKnownReceiving = false;
        soundKnownBytes = 0;
        soundQueueText("ERR DATA_TIMEOUT\n");
    }
}
static bool soundBeginKnown(const char *p, bool adaptive) {
    int ref = 0, error = 0, count = 0, quiet = 0;
    if (!ancNumber(p, 1, 4, ref) || !ancNumber(p, 1, 4, error) || ref == error ||
        !ancNumber(p, 8192, 262144, count) || *p != ' ') return false;
    ++p;
    uint32_t crc = 0;
    for (unsigned i = 0; i < 8; ++i) {
        const char c = *p++;
        if (c >= '0' && c <= '9') crc = crc * 16u + c - '0';
        else if (c >= 'a' && c <= 'f') crc = crc * 16u + c - 'a' + 10u;
        else if (c >= 'A' && c <= 'F') crc = crc * 16u + c - 'A' + 10u;
        else return false;
    }
    if (!ancNumber(p, 0, 1, quiet) || *p) return false;
    if (soundKnownFrames) { SDRAM.free(soundKnownFrames); soundKnownFrames = nullptr; }
    soundKnownLoaded = false;
    soundKnownFrames = static_cast<KnownSourceFrame *>(SDRAM.malloc(size_t(count) * sizeof(KnownSourceFrame)));
    if (!soundKnownFrames) return false;
    soundKnownCount = unsigned(count); soundKnownRef = unsigned(ref - 1);
    soundKnownError = unsigned(error - 1); soundKnownQuiet = quiet != 0;
    soundKnownAdaptive = adaptive; soundKnownUnpacked = false;
    soundKnownBytes = 0; soundKnownCrc = ~0u; soundKnownExpectedCrc = crc;
    soundKnownLastRxMs = millis(); soundKnownReceiving = true;
    return true;
}
static bool soundCommitKnown() {
    if (!soundKnownFrames || soundKnownBytes != size_t(soundKnownCount) * (soundKnownAdaptive ? 8U : 6U) ||
        (soundKnownCrc ^ ~0u) != soundKnownExpectedCrc) return false;
    if (!soundKnownAdaptive && !soundKnownUnpacked) {
        const uint8_t *packed = reinterpret_cast<const uint8_t *>(soundKnownFrames);
        for (size_t i = soundKnownCount; i-- > 0;) {
            KnownSourceFrame row = {};
            memcpy(&row, packed + i * 6, 6);
            soundKnownFrames[i] = row;
        }
        soundKnownUnpacked = true;
    }
    bool nonzero = false;
    for (unsigned i = 0; i < soundKnownCount; ++i) {
        const int drive = soundKnownFrames[i].drive;
        if (drive < -4096 || drive > 4096) return false;
        if (drive) nonzero = true;
    }
    return nonzero && soundKnownPlayer->prepare(soundKnownFrames, soundKnownCount, ancRate, soundKnownQuiet, soundKnownAdaptive);
}

static bool soundCommand(const char *line) {
    // Preserve clean A55A calibration/raw streams. X first returns to ASCII.
    const bool asciiMode = soundLocalMode || anc.mode == AncOutput::Idle;
    if (!strcmp(line, "GA")) {
        if (!asciiMode) return true;
        if (!soundInitialized || !ancReady || ancFault || ancRate != 52083) {
            soundQueueText("ERR AUDIO\n");
            return true;
        }
        sounddetect::setPlaybackProfile(true);
        soundStartLocal(false, 0, false, false, true);
        soundQueueText("OK GA\n");
        soundStatus();
        return true;
    }
    if (!strcmp(line, "KP?")) {
        if (asciiMode) soundQueueText("OK KP1\n");
        return true;
    }
    if (!strcmp(line, "KP")) {
        if (!asciiMode) return true;
        if (soundLocalMode || anc.mode != AncOutput::Idle) { soundQueueText("ERR IDLE\n"); return true; }
        if (!soundInitialized || !ancReady || ancFault || ancRate != 52083) {
            soundQueueText("ERR AUDIO\n"); return true;
        }
        if (!soundKnownLoaded || soundKnownAdaptive || soundKnownQuiet ||
                soundKnownRef != 3 || soundKnownError != 1) {
            soundQueueText("ERR KP_PROFILE\n"); return true;
        }
        soundClearText();
        NVIC_DisableIRQ(DMA1_Stream1_IRQn);
        ancResetQueue();
        anc.changeMode(AncOutput::Primary);
        soundAuditionFrame = 0;
        soundAuditionRaw = true;
        NVIC_EnableIRQ(DMA1_Stream1_IRQn);
        char ack[64];
        snprintf(ack, sizeof(ack), "OK KP frames=%u crc=%08lx\n", soundKnownCount,
                 (unsigned long)soundKnownExpectedCrc);
        Serial.print(ack); // First binary packet follows this complete line, as with P.
        return true;
    }
    const unsigned abPass = !strcmp(line, "KNLA") ? 1U : (!strcmp(line, "KNLB") ? 2U : 0U);
    const bool halfOutput = abPass || !strcmp(line, "KNL50");
    const bool bandSpill = halfOutput || !strcmp(line, "KNL");
    if (!strncmp(line, "KB ", 3) || !strncmp(line, "KB4 ", 4) || !strcmp(line, "KJ") || !strcmp(line, "KN") || bandSpill) {
        if (!asciiMode) return true;
        if (soundLocalMode || anc.mode != AncOutput::Idle) { soundQueueText("ERR IDLE\n"); return true; }
        if (!soundInitialized || !ancReady || ancFault) { soundQueueText("ERR AUDIO\n"); return true; }
        if (line[1] == 'B') {
            const bool adaptive = line[2] == '4';
            const bool accepted = soundBeginKnown(line + (adaptive ? 3 : 2), adaptive);
            soundQueueText(accepted ? (adaptive ? "OK KB4\n" : "OK KB\n") : "ERR KB\n");
        } else if (line[1] == 'J') {
            soundKnownLoaded = soundCommitKnown();
            soundQueueText(soundKnownLoaded ? "OK KJ\n" : "ERR KJ\n");
        } else {
            const bool bandAsset = soundKnownExpectedCrc == j4cal::crc;
            if (bandSpill != bandAsset || (bandSpill &&
                    (!soundKnownAdaptive || soundKnownCount != j4cal::frameCount ||
                     soundKnownRef != 3 || soundKnownError != 1 || ancRate != 52083 || ancDelay != 96 ||
                     (abPass && soundKnownQuiet)))) {
                soundQueueText("ERR KN_PROFILE\n"); return true;
            }
            if (!soundKnownLoaded || !soundPredictiveMeter.configure(ancRate, ancDelay, soundKnownRef, soundKnownError, 150.f, 3000.f)) {
                soundQueueText("ERR KN\n"); return true;
            }
            soundKnownPlayer->reset(bandSpill, halfOutput, abPass);
            soundPredictiveMeter.start();
            soundKnownCapture.start(ancQueue, size_t(ancQueueBlocks) * sizeof(AncWireBlock), ancRate);
            const size_t start = (soundKnownCapture.reservedBytes() + 7U) & ~size_t(7U);
            const size_t total = size_t(ancQueueBlocks) * sizeof(AncWireBlock);
            if (start > total || !soundKnownPlayer->setupAdaptive(reinterpret_cast<uint8_t *>(ancQueue) + start, total - start)) {
                soundPredictiveMeter.disable(); soundQueueText("ERR KN_RAM\n"); return true;
            }
            soundClearText();
            NVIC_DisableIRQ(DMA1_Stream1_IRQn);
            anc.changeMode(AncOutput::Idle); // No FIR, generated mask, or detector lease.
            anc.reference = soundKnownRef; anc.error = soundKnownError;
            soundMasker.stop(ancFrame + ancDelay);
            soundCaptureEnabled = false; soundRead = soundWrite;
            soundLocalMode = true; soundHybridMode = false; soundUrineOnly = true;
            soundKnownMode = true;
            NVIC_EnableIRQ(DMA1_Stream1_IRQn);
            soundLastStatusMs = millis();
            char ack[16];
            snprintf(ack, sizeof(ack), "OK %s\n", line);
            soundQueueText(ack); soundStatus();
        }
        return true;
    }
    if (!strcmp(line, "KT")) {
        if (!asciiMode) return true;
        if (!soundKnownMode) { soundQueueText("ERR MODE\n"); return true; }
        NVIC_DisableIRQ(DMA1_Stream1_IRQn);
        soundKnownMode = soundLocalMode = false;
        NVIC_EnableIRQ(DMA1_Stream1_IRQn);
        soundPredictiveMeter.disable();
        soundClearText();
        soundKnownSent = soundKnownChunkOffset = soundKnownChunkSize = 0;
        char header[104];
        snprintf(header, sizeof(header), "\nOK KT count=%u first=%lu stride=4 delay=%u bytes=12\n",
                 soundKnownCapture.count(), (unsigned long)soundKnownCapture.first(), ancDelay);
        Serial.print(header);
        soundKnownDownloading = true;
        return true;
    }
    if (soundKnownMode && strcmp(line, "X") && strcmp(line, "S")) {
        soundQueueText("ERR MODE\n"); return true;
    }
    if (!strcmp(line, "S")) {
        if (asciiMode) soundStatus();
        return true;
    }
    if (line[0] == 'O' || line[0] == 'I' || !strcmp(line, "J")) {
        if (!asciiMode) return true;
        if (soundLocalMode || anc.mode != AncOutput::Idle) { soundQueueText("ERR IDLE\n"); return true; }
        if (!ancReady || ancFault) { soundQueueText("ERR AUDIO\n"); return true; }
        const char *p = line + 1;
        if (line[0] == 'O') {
            int ref = 0, error = 0, count = 0;
            float low = 0, high = 0;
            bool ok = ancNumber(p, 1, 4, ref) && ancNumber(p, 1, 4, error) &&
                ancNumber(p, 1, 16, count) && soundFloat(p, low) && soundFloat(p, high) && !*p;
            soundPredictiveMeter.disable();
            NVIC_DisableIRQ(DMA1_Stream1_IRQn);
            ok = ok && anc.beginOscillator(ref - 1, error - 1, count, low, high);
            NVIC_EnableIRQ(DMA1_Stream1_IRQn);
            soundQueueText(ok ? "OK O\n" : "ERR O\n");
        } else if (line[0] == 'I') {
            int index = 0;
            CausalResonators::Row row = {};
            bool ok = ancNumber(p, 0, 15, index) && soundFloat(p, row.pr) && soundFloat(p, row.pi) &&
                soundFloat(p, row.input) && soundFloat(p, row.wr) && soundFloat(p, row.wi) && !*p;
            NVIC_DisableIRQ(DMA1_Stream1_IRQn);
            ok = ok && anc.setOscillatorRow(index, row);
            NVIC_EnableIRQ(DMA1_Stream1_IRQn);
            soundQueueText(ok ? "OK I\n" : "ERR I\n");
        } else {
            NVIC_DisableIRQ(DMA1_Stream1_IRQn);
            bool ok = anc.commitOscillator();
            NVIC_EnableIRQ(DMA1_Stream1_IRQn);
            // Foreground only: coefficient design does not mask audio IRQs.
            ok = ok && soundPredictiveMeter.configure(ancRate, ancDelay,
                anc.oscillatorReference(), anc.oscillatorError(), anc.oscillatorLow(), anc.oscillatorHigh());
            soundQueueText(ok ? "OK J\n" : "ERR J\n");
        }
        return true;
    }
    if (!strcmp(line, "R") && anc.usesOscillator()) {
        if (asciiMode) soundQueueText("ERR MODE\n");
        return true;
    }
    if (line[0] == 'A') {
        if (!asciiMode) return true; // Preserve raw capture framing.
        if (!soundLocalMode || !soundUrineOnly || anc.mode != AncOutput::Run || !anc.configured || anc.usesOscillator()) {
            soundQueueText("ERR MODE\n"); return true;
        }
        if (!ancReady || ancFault) { soundQueueText("ERR AUDIO\n"); return true; }
        char *end = nullptr;
        const float db = line[1] == ' ' ? strtof(line + 2, &end) : NAN;
        if (!end || end == line + 2 || *end || !isfinite(db) || db < 0.f || db > 18.f) {
            soundQueueText("ERR A\n"); return true;
        }
        const int32_t q15 = int32_t(lroundf(powf(10.f, db / 20.f) * 32768.f));
        NVIC_DisableIRQ(DMA1_Stream1_IRQn);
        const bool accepted = anc.setTrialGainQ15(q15);
        NVIC_EnableIRQ(DMA1_Stream1_IRQn);
        soundQueueText(accepted ? "OK A\n" : "ERR A\n");
        soundStatus();
        return true;
    }
    if (line[0] == 'K') {
        if (!asciiMode) return true; // Never inject ASCII into calibrated raw capture.
        const bool playback = !strcmp(line, "K playback");
        if (!playback && strcmp(line, "K standard")) {
            soundQueueText("ERR K\n"); return true;
        }
        if (playback != sounddetect::playbackProfile()) {
            const bool capture = soundCaptureEnabled;
            soundCaptureEnabled = false;
            NVIC_DisableIRQ(DMA1_Stream1_IRQn);
            anc.mute();
            soundMasker.stop(ancFrame + ancDelay);
            NVIC_EnableIRQ(DMA1_Stream1_IRQn);
            sounddetect::setPlaybackProfile(playback);
            soundRead = soundWrite;
            soundHaveExpectedFrame = false;
            soundLast = {};
            soundToneGuard = false;
            soundMaskArmed = false; // Requalify after a clean post-output window.
            soundCaptureEnabled = capture;
        }
        soundQueueText("OK K\n");
        soundStatus();
        return true;
    }
    // A host cannot bypass the local detector's gate with external '+' commands.
    if (!strcmp(line, "+") && soundLocalMode) return true;
    if (!strcmp(line, "L") || !strcmp(line, "H") || !strcmp(line, "U") || line[0] == 'M') {
        if (!asciiMode) return true;
        if (!soundInitialized || !ancReady || ancFault) { soundQueueText("ERR AUDIO\n"); return true; }
        if (anc.mode != AncOutput::Idle && !soundLocalMode) { soundQueueText("ERR IDLE\n"); return true; }
        const bool monitor = line[0] == 'M';
        const bool hybrid = line[0] == 'H';
        const bool urineOnly = line[0] == 'U';
        if (anc.usesOscillator() && ((!urineOnly && !monitor) || (urineOnly && !anc.oscillatorReady()))) {
            soundQueueText("ERR MODE\n"); return true;
        }
        int ref = 1;
        if (monitor) {
            const char *p = line + 1;
            if (!ancNumber(p, 1, 4, ref) || *p) { soundQueueText("ERR M\n"); return true; }
        }
        soundStartLocal(monitor, unsigned(ref - 1), hybrid, urineOnly);
        if (monitor) soundQueueText("OK M\n");
        else if (hybrid) soundQueueText(anc.configured ? "OK H calibrated=1\n" : "OK H calibrated=0\n");
        else if (urineOnly) soundQueueText(anc.configured ? "OK U calibrated=1\n" : "OK U calibrated=0\n");
        else soundQueueText(anc.configured ? "OK L calibrated=1\n" : "OK L calibrated=0\n");
        soundStatus();
        return true;
    }
    if (!strcmp(line, "T") || !strcmp(line, "B")) {
        if (!asciiMode) return true;
        if (!soundHybridMode || !soundLocalMode) { soundQueueText("ERR MODE\n"); return true; }
        if (!ancReady || ancFault) { soundQueueText("ERR AUDIO\n"); return true; }
        NVIC_DisableIRQ(DMA1_Stream1_IRQn);
        const bool tone = line[0] == 'B';
        const bool started = tone ? soundMasker.beep() : soundMasker.trigger();
        if (started && tone) {
            anc.mute();
            soundToneGuard = true;
        }
        NVIC_EnableIRQ(DMA1_Stream1_IRQn);
        if (started) soundMaskArmed = false;
        soundQueueText(started ? (tone ? "OK B\n" : "OK T ms=800\n") : "ERR BUSY\n");
        soundReportAction();
        return true;
    }
    if (line[0] == 'Z') {
        if (!asciiMode) return true;
        const char *p = line + 1;
        int enabled = 0;
        if (!ancNumber(p, 0, 1, enabled) || (*p && strcmp(p, " center") && strcmp(p, " cover"))) {
            soundQueueText("ERR Z\n"); return true;
        }
        if (*p) {
            soundZoneCenter = !strcmp(p, " center");
            sounddetect::setZoneTarget(soundZoneCenter);
        }
        soundZoneVeto = enabled != 0;
        sounddetect::setZoneVeto(soundZoneVeto);
        soundQueueText("OK Z\n");
        soundStatus();
        return true;
    }
    if (line[0] == 'G' || line[0] == 'V') {
        if (!asciiMode) return true;
        if (soundGardenMode && line[0] == 'V') {
            soundQueueText("ERR GARDEN_LEVEL_FIXED\n");
            return true;
        }
        char *end = nullptr;
        const float db = line[1] == ' ' ? strtof(line + 2, &end) : NAN;
        if (!end || end == line + 2 || *end || !isfinite(db) || db < -18.0f || db > 6.0f) {
            soundQueueText(line[0] == 'V' ? "ERR V\n" : "ERR G\n"); return true;
        }
        if (line[0] == 'V') {
            soundMaskGainDb = db;
            // powf belongs to the foreground; only the final float assignment
            // is shared with the audio IRQ, and is naturally word-atomic.
            soundMasker.setGainDb(db);
        } else {
            soundMonitorGainDb = db;
            const int32_t q15 = int32_t(lroundf(powf(10.0f, db / 20.0f) * 32768.0f));
            NVIC_DisableIRQ(DMA1_Stream1_IRQn);
            anc.setMonitorGain(q15);
            NVIC_EnableIRQ(DMA1_Stream1_IRQn);
        }
        soundQueueText(line[0] == 'V' ? "OK V\n" : "OK G\n");
        soundStatus();
        return true;
    }
    return false;
}

static bool soundPrepare(uint32_t rate) {
    soundKnownPlayer = new (soundKnownStorage) KnownSourcePlayer;
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    soundMaxIrqCycles = 0;
    soundMasker.begin(rate);
    sounddetect::begin(rate); // Complete SDRAM initialization before starting audio DMA.
    if (sounddetect::ready())
        soundInput = static_cast<SoundInputBlock*>(SDRAM.malloc(soundInputBlocks * sizeof(SoundInputBlock)));
    if (!soundInput) {
        soundQueueText("ERR DETECTOR\n");
        return false;
    }
    soundInitialized = true;
    return true;
}
static void startSoundDetect() {
    if (!ancReady || ancFault || !soundInitialized) return;
    soundZoneCenter = true;
    sounddetect::setZoneTarget(true);
    if (ancRate != 52083) return; // The embedded asset uses this DAC sample rate.
    sounddetect::setPlaybackProfile(true);
    soundStartLocal(false, 0, false, false, true);
    soundStatus();
}

static void serviceSoundDetect() {
    // KT has exclusive wire ownership until its final text terminator. Even a
    // newly reported hardware fault must not inject ASCII into PCM bytes.
    if (soundKnownDownloading) return;
    if (soundKnownMode && ancReady && !ancFault) soundKnownPlayer->update(ancFrame);
    if (soundLocalMode && soundInitialized && ancReady && !ancFault) {
        // Bound foreground work between USB command checks. Inference itself
        // may take longer; the SDRAM queue absorbs it and the ISR keeps playing.
        for (unsigned n = 0; n < 32 && soundRead != soundWrite; ++n) {
            __DMB();
            const SoundInputBlock &block = soundInput[soundRead % soundInputBlocks];
            if (soundGardenMode && soundGardenWaitClean) {
                if (!soundGarden.cleanBlock(block.firstFrame)) {
                    __DMB();
                    ++soundRead;
                    continue;
                }
                // Throw away all pre-trigger windows and all microphone data
                // captured during garden playback or the 250 ms room tail.
                sounddetect::reset();
                soundLast = {};
                soundHaveExpectedFrame = false;
                soundGardenWaitClean = false;
            }
            if (soundHaveExpectedFrame && block.firstFrame != soundExpectedFrame) {
                // A gap must revoke the previous local gate immediately; push()
                // also resets the classifier's own history and temporal gates.
                NVIC_DisableIRQ(DMA1_Stream1_IRQn);
                anc.mute();
                soundMasker.stop(ancFrame + ancDelay);
                NVIC_EnableIRQ(DMA1_Stream1_IRQn);
                soundMaskArmed = false;
            }
            soundExpectedFrame = block.firstFrame + MASK_HALF_FRAMES;
            soundHaveExpectedFrame = true;
            for (unsigned i = 0; i < MASK_HALF_FRAMES; ++i)
                sounddetect::push(block.channels[i], block.firstFrame + i);
            __DMB();
            ++soundRead;
            sounddetect::Result result = {};
            const uint32_t started = micros();
            const bool finished = sounddetect::poll(result);
            const uint32_t elapsed = micros() - started;
            if (finished) {
                soundLastInferenceUs = elapsed;
                if (elapsed > soundMaxInferenceUs) soundMaxInferenceUs = elapsed;
                soundLast = result;
                const bool fresh = (ancFrame - result.endFrame) < ancRate / 2;
                if (soundGardenMode) {
                    if (fresh && result.valid && result.urine) {
                        NVIC_DisableIRQ(DMA1_Stream1_IRQn);
                        soundGarden.start();
                        soundGardenWaitClean = true;
                        NVIC_EnableIRQ(DMA1_Stream1_IRQn);
                    }
                    soundReportAction();
                    soundReport(result);
                    continue;
                }
                NVIC_DisableIRQ(DMA1_Stream1_IRQn);
                if (soundToneGuard && !soundMasker.toneRequested() &&
                    int32_t(result.endFrame - soundMasker.lastStopFrame()) >= int32_t(ancRate + ancRate / 5U))
                    soundToneGuard = false;
                const bool hit = result.urine || (!soundHybridMode && !soundUrineOnly && result.fart);
                // U permits only the temporally confirmed urine gate and an
                // installed calibration. It never requests a generated cue.
                if (fresh && result.valid && hit && !soundToneGuard && (!soundUrineOnly || anc.configured)) anc.renew();
                else anc.mute();
                if (soundHybridMode && fresh && !soundToneGuard) {
                    if (!soundMaskArmed && !soundMasker.requested() && !soundMasker.audible() &&
                        int32_t(result.endFrame - soundMasker.lastStopFrame()) >= int32_t(ancRate + ancRate / 5U) &&
                        (!result.valid || !result.audioFart)) {
                        // The complete 1 s analysis window must start after
                        // the mask stopped plus 200 ms of room settling time.
                        soundMaskArmed = true;
                    }
                    if (result.valid && result.fart && soundMaskArmed && soundMasker.trigger()) soundMaskArmed = false;
                }
                NVIC_EnableIRQ(DMA1_Stream1_IRQn);
                soundReportAction();
                soundReport(result);
            }
        }
    }
    if (ancFault && !soundFaultReported) {
        soundFaultReported = true;
        soundCaptureEnabled = false;
        soundStatus();
    }
    if (soundLocalMode && millis() - soundLastStatusMs >= 1000U) {
        soundLastStatusMs = millis();
        soundStatus();
    }
    if (soundLocalMode || anc.mode == AncOutput::Idle) soundSendText();
    soundReportMeter();
    if (soundLocalMode || anc.mode == AncOutput::Idle) soundReportAction();
    // Visible recognition during standalone tests, even before ANC calibration.
    const bool current = soundLocalMode && ancReady && !ancFault && soundLast.valid &&
                         ancFrame - soundLast.endFrame < ancRate;
    const bool green = soundGardenMode ? soundOutputEnabled() :
                       (current && soundLast.urine) || (!soundLocalMode && soundOutputEnabled());
    digitalWrite(LEDG, green ? LOW : HIGH);
    digitalWrite(LEDB, current && !soundUrineOnly && soundLast.fart ? LOW : HIGH);
    digitalWrite(LEDR, ancReady && !ancFault ? HIGH : LOW);
}
