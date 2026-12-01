// Local inference consumes a CPU-only SPSC queue. The original ANC ISR and
// calibrated 96-frame reference -> DAC path never wait for inference or USB.
// Included after AncTransport.inc; SOUND_DETECT only.
#include "PredictiveMeter.h"
#include "KnownSourcePlayer.h"
#include "KnownSourceCapture.h"
#include "BandMask.h"
#include "NatureClip.h"
#include "MannerYield.h"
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
static KnownSourcePlayer soundKnownPlayer;
static KnownSourceFrame *soundKnownFrames = nullptr;
static volatile bool soundKnownMode = false;
// 하이브리드 시험: 알려진 B 의 낮은 대역은 상쇄, 그 위는 마스킹 잡음을 같은 스피커로 같이 낸다.
static BandMask soundBandMask;
static volatile bool soundHybridMask = false;
// 자연음 마스킹 클립 (시냇물 + 새소리): PC 가 KC / KCJ 로 SDRAM 에 올리고, KMC / LVC 로 고른 재생에서만 잡음 대신 낸다.
// 고르지 않으면 지금까지와 똑같이 BandMask 잡음이 나간다 (KM / LV 는 늘 잡음이고, 앞서 고른 것을 푼다).
// 클립과 그 선택은 X 로는 지워지지 않는다 (보드를 리셋할 때까지 남는다). soundClipUse 가 참이면 클립은 늘 확인된 것이다.
static NatureClip soundClip;
static volatile bool soundClipUse = false;      // 이번 마스킹을 클립으로 낸다 (KMC / LVC 가 켜고 KM / LV / KC 가 끈다)
static bool soundClipReceiving = false;         // KC 뒤의 원시 바이트를 받는 중
static size_t soundClipBytes = 0;               // 받은 바이트 수 (표 올리기의 soundKnownBytes 와 따로 센다)
static uint32_t soundClipLastRxMs = 0;
// KMP: B 도 상쇄도 없이 마스킹만 내면서 네 마이크의 원본 스트림(P 와 같은 형식)을 보낸다. 끝나는 프레임은 soundMaskEndFrame.
static volatile bool soundSoloMask = false;
// LV: 보드가 소변을 판정하면(세 창 연속) 마스킹 잡음을 정해진 시간 동안 낸다. 재생하는 동안과 그 뒤 0.25초의
// 마이크 입력은 판정에 넣지 않는다 (자기 소리를 판정하지 않게. 시연 펌웨어의 정원음과 같은 규칙).
static volatile bool soundViewMask = false;
static volatile bool soundMaskPlaying = false;
static volatile uint32_t soundMaskEndFrame = 0;
static uint32_t soundMaskCleanFrame = 0, soundMaskFrames = 0;
static bool soundMaskWaitClean = false;
static unsigned soundMaskCount = 0;
static bool soundKnownLoaded = false, soundKnownQuiet = false, soundKnownReceiving = false;
static bool soundKnownAdaptive = false, soundKnownUnpacked = false;
static unsigned soundKnownRef = 0, soundKnownError = 1, soundKnownCount = 0;
static size_t soundKnownBytes = 0;
static uint32_t soundKnownCrc = ~0u, soundKnownExpectedCrc = 0, soundKnownLastRxMs = 0;
static KnownSourceCapture soundKnownCapture;
static int16_t soundKnownMicRef = 0, soundKnownMicError = 0;
static bool soundKnownDownloading = false;
// KNV / KNVE: 알려진 음원 모드(KNH / KNHE 와 같은 상쇄 + 마스킹)를 돌리면서 화면용 스트림과 글줄을 LV 처럼 같이 보낸다.
// 큰 큐(16384블록)의 앞쪽 8192블록이 스트림의 고리(5.03초)이고, 뒤쪽 절반이 재생별 맞춤의 자리다. KT 기록은 남기지 않는다.
static constexpr unsigned soundViewRingBlocks = 8192;
// KO <꼬리 ms> <flags>: 바로 다음 시작 명령(KN* / KNP) 한 번에만 쓰이는 선택. 그 시작과 X 가 지운다 (보내지 않으면 지금까지와 같다).
//   꼬리 = 추적기가 B 를 놓친 뒤에도 마스킹을 이어 내는 시간. flags 1 = 찾자마자 상쇄 (표의 둘째 열이 J2 에서의 drive 소리일 때만),
//   flags 2 = 클립을 629 ms 에 걸쳐 내린다, flags 4 = 엇갈려 찾기 (못 찾은 동안 표를 훑는 시도를 한 번 걸러 4행 옮겨 뜬다:
//   KnownSourceSync::setSearchStagger).
static uint16_t soundKnownTailMs;
static uint8_t soundKnownFlags;
static bool soundKnownOptions;
// KH <이어 가기 ms> <상쇄 ms>: KO 처럼 바로 다음 시작 명령 한 번에만 쓰이는 선택. 그 시작과 X 가 지운다 (보내지 않으면 지금까지와 같다).
//   이어 가기 = 추적기가 확인이 끊겨도 자리를 이어 가는 시간 (KnownSourceSync::setHold. 그동안 마스킹이 끊기지 않는다),
//   상쇄 = 그 가운데 상쇄 출력까지 이어 내는 시간 (KnownSourcePlayer::setHold). 2026-11-30: 주변 소리에 자주 놓치던 것의 대책.
static uint16_t soundKnownHoldMs, soundKnownCancelMs;
static bool soundKnownHold;
// KNV / KNVE 에서 상태 줄을 바로 한 번 더 보내게 하는 값: 찾음 / 상쇄 / 마스킹 소리 / 맞춤 단계 가운데 하나가 바뀌면 달라진다.
static uint32_t soundKnownEventKey;
// KW / KWU: PC 가 올린 J4 탭 (스피커가 J4 로 새는 몫, 지금 배치에서 다시 잰 것). 보드를 리셋할 때까지 남는다
// (X 로는 지워지지 않는다). 올린 탭을 쓰는지는 soundKnownPlayer.customFeedbackTaps() 가 안다.
static constexpr unsigned soundJ4Count = J4Feedback::tapCount, soundJ4LineMax = 40;
static float soundJ4Taps[soundJ4Count];
static unsigned soundJ4Next = 0;    // 다음 KW 줄이 시작해야 할 자리 (순서대로, 빈틈 없이만 받는다)
static uint32_t soundJ4Sum = 0;     // 받은 값들의 합: Σ uint32(v_i) * (i + 1)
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
// 한 줄의 한도는 1024바이트: 알려진 음원 모드의 상태 줄이 마스킹 필드까지 붙어 840자쯤 되고, 거기에
// known_open / known_taps / known_fit_rule / known_proj (60자쯤)을 더하면 896 을 넘는다 (넘치면 줄 끝과 줄바꿈이 잘린다).
static constexpr unsigned soundTextSlots = 8, soundTextBytes = 1024;
static char soundText[soundTextSlots][soundTextBytes];
static uint16_t soundTextLengths[soundTextSlots];
static uint32_t soundTextWrite = 0, soundTextRead = 0, soundTextDrops = 0;
static unsigned soundTextOffset = 0;

// 마스킹 한 샘플: 고른 쪽 하나만 돈다 (한 프레임에 잡음과 클립을 같이 만들지 않는다).
// 세 곳(하이브리드 / LV / KMP)에서 부르므로 펼쳐 넣지 않는다: 펼치면 두 생성기가 세 벌씩 들어가 플래시를 더 쓴다.
static __attribute__((noinline)) int16_t soundMaskSample(bool clip, bool wanted) {
    return clip ? soundClip.sample(wanted) : soundBandMask.sample(wanted);
}
static int16_t soundAudioStep(int16_t original, uint32_t sourceFrame) {
    // 클립을 고른 것은 Idle 에서만 바뀐다 (LV 에서는 마스킹이 꺼져 있는 동안 잡음으로 돌아갈 수 있다).
    const bool clip = soundClipUse;
    if (soundKnownMode) {
        // 마스킹을 낼지는 직전 프레임의 동기 상태로 정한다 (한 프레임 늦는 것은 10 ms 램프에 묻힌다).
        const int16_t mask = soundHybridMask ? soundMaskSample(clip, soundKnownPlayer.maskWanted()) : 0;
        const int16_t out = soundKnownPlayer.sample(sourceFrame, mask);
        soundPredictiveMeter.emitted(out, soundKnownPlayer.gate(), sourceFrame);
        // 기록(KT)의 dac 열은 상쇄 출력만 남긴다: ON / OFF 구간을 그 열로 가른다.
        // 소리 없는 마스킹(KM <hp> -99)은 샘플이 늘 0 이므로 포락선이 올라와 있는 동안을 '나갔다' 고 적는다.
        // 클립도 포락선으로 적는다 (자연음에는 값이 0 인 샘플이 섞여 있다).
        soundKnownCapture.record(sourceFrame, soundKnownMicRef, soundKnownMicError, out,
                                 soundKnownPlayer.gate(), soundKnownPlayer.sourceIndex(),
                                 clip ? (soundHybridMask && soundClip.audible())
                                      : (mask != 0 || (soundHybridMask && soundBandMask.silentActive())));
        return int16_t(out + mask);   // 상쇄는 4096, 마스킹은 BandMask::limit(8000) 안이다
    }
    // 클립은 315 ms 에 걸쳐 내려간다: 그만큼 먼저 내리기 시작해 soundMaskEndFrame 에 딱 끝낸다
    // (LV 가 그 프레임부터 다시 듣기까지의 여유를 그대로 둔다).
    const uint32_t lead = clip ? NatureClip::fadeOutFrames : 0U;
    if (soundViewMask)
        return soundMaskSample(clip, soundMaskPlaying && int32_t(soundMaskEndFrame - lead - sourceFrame) > 0);
    if (soundSoloMask) {
        const bool wanted = int32_t(soundMaskEndFrame - lead - sourceFrame) > 0;
        const int16_t mask = soundMaskSample(clip, wanted);
        // 다 내려간 뒤에는 스스로 끈다: 스트림은 X 까지 조용히 이어진다 (프레임 번호가 한 바퀴 돌아도 다시 켜지지 않는다).
        if (!wanted && !(clip ? soundClip.audible() : soundBandMask.audible())) soundSoloMask = false;
        return mask;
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
        soundKnownPlayer.push(channels[soundKnownRef], channels[soundKnownError], frameIndex);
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
// 연결 확인은 _SerialUSB.connected() 로 한다. `if (!Serial)` 은 안에서 delay(1) 을 부른다 (PluggableUSBSerial.h 의
// operator bool): 판정 계산 도중에 수백 번 불리는 길에서는 한 번에 1 ms 씩 잠들어 판정이 실시간을 놓친다.
static void soundQueueText(const char *line) {
    if (!_SerialUSB.connected()) return;
    if (soundTextWrite - soundTextRead >= soundTextSlots) { ++soundTextDrops; return; }
    const unsigned slot = soundTextWrite % soundTextSlots;
    const unsigned size = strlen(line);
    if (size >= soundTextBytes) { ++soundTextDrops; return; }
    memcpy(soundText[slot], line, size);
    soundTextLengths[slot] = size;
    ++soundTextWrite;
}
static void soundSendText() {
    if (!_SerialUSB.connected()) { soundClearText(); return; }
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
static bool soundTextPending() { return soundTextRead != soundTextWrite; }
static bool soundOutputEnabled() {
    if (soundKnownMode) return ancReady && !ancFault && soundKnownPlayer.driving();
    if (soundViewMask) return ancReady && !ancFault && (soundClipUse ? soundClip.audible() : soundBandMask.audible());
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
    if (soundKnownMode) return soundKnownPlayer.gate() && !soundKnownQuiet ? 1 : 0;
    if (soundViewMask) return soundMaskPlaying && int32_t(soundMaskEndFrame - ancFrame) > 0 ? 2 : 0;
    if (anc.usesOscillator() && !anc.oscillatorReady() && anc.mode == AncOutput::Run) return 0;
    if (soundMasker.toneRequested()) return 4;
    if (soundMasker.requested()) return 2;
    if (anc.monitorRequested()) return 3;
    if (anc.mode == AncOutput::Run && anc.configured && anc.requested()) return 1;
    return 0;
}
static const char *soundActionName() {
    const unsigned action = soundAction();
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
    if (soundKnownMode) return "known_B";
    if (soundViewMask) return "view_mask";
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
    if (soundKnownMode) {
        snprintf(text + used, capacity - used,
            " controller=preview known_ref=%u known_error=%u known_frames=%u known_quiet=%u known_lock=%u known_index=%.3f known_conf=%.4f known_ppm=%.3f known_peak=%u known_peak_max=%u known_driven=%lu known_adaptive=%u known_fit=%u known_gate=%u known_stage=%u known_n=%u known_quality=%.3f known_band_spill=%u known_output_percent=%u known_ab=%u\n",
            soundKnownRef + 1, soundKnownError + 1, soundKnownCount, unsigned(soundKnownQuiet),
            unsigned(soundKnownPlayer.locked()), double(soundKnownPlayer.sourceIndex()),
            double(soundKnownPlayer.confidence()), double(soundKnownPlayer.ratePpm()),
            soundKnownPlayer.peak(), soundKnownPlayer.peakMax(), (unsigned long)soundKnownPlayer.drivenFrames(),
            unsigned(soundKnownAdaptive), unsigned(soundKnownPlayer.fitReady()), unsigned(soundKnownPlayer.gate()),
            soundKnownPlayer.fitStage(), soundKnownPlayer.fitSamples(), double(soundKnownPlayer.fitQualityDb()),
            unsigned(soundKnownPlayer.bandSpill()), soundKnownPlayer.outputPercent(), soundKnownPlayer.abPass());
        // mask_on / mask_frames / mask_peak_max 는 이번에 고른 쪽(잡음 또는 클립)의 값이다. mask_hp / mask_db 는 받은 그대로.
        const bool clip = soundClipUse;
        used = strlen(text);
        if (used && text[used - 1] == '\n') --used;
        if (used < capacity)
            snprintf(text + used, capacity - used,
                " known_mask=%u mask_on=%u mask_hp=%.0f mask_db=%.1f mask_frames=%lu mask_peak_max=%u\n",
                unsigned(soundHybridMask), unsigned(clip ? soundClip.audible() : soundBandMask.audible()),
                double(soundBandMask.hpHz()), double(soundBandMask.gainDb()),
                (unsigned long)(clip ? soundClip.frames() : soundBandMask.frames()),
                clip ? soundClip.peakMax() : soundBandMask.peakMax());
        // known_open = 열린 고리 재생(KNP), known_taps = 올린 J4 탭(KWU)을 쓴다, known_fit_rule / known_proj = KF 의 규칙과 투영 g
        // mask_clip = 이번 재생의 마스킹이 자연음 클립이다 (KMC 로 골랐다)
        used = strlen(text);
        if (used && text[used - 1] == '\n') --used;
        if (used < capacity)
            snprintf(text + used, capacity - used,
                " known_open=%u known_taps=%u known_fit_rule=%u known_proj=%.3f mask_clip=%u\n",
                unsigned(soundKnownPlayer.open()), unsigned(soundKnownPlayer.customFeedbackTaps()),
                soundKnownPlayer.fitRule(), double(soundKnownPlayer.fitProjection()), unsigned(soundHybridMask && clip));
        return;
    }
    if (soundViewMask) {
        const int32_t left = soundMaskPlaying ? int32_t(soundMaskEndFrame - ancFrame) : 0;
        // mask_clip = 마스킹을 자연음 클립으로 낸다 (LVC. 클립이 SDRAM 에서 달라져 잡음으로 돌아갔으면 0)
        snprintf(text + used, capacity - used,
            " controller=view_mask mask_count=%u mask_left_s=%.1f mask_hp=%.0f mask_db=%.1f mask_listening=%u mask_clip=%u\n",
            soundMaskCount, left > 0 ? double(left) / double(ancRate) : 0.0, double(soundBandMask.hpHz()),
            double(soundBandMask.gainDb()), unsigned(!soundMaskWaitClean), unsigned(soundClipUse));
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
    soundHybridMask = false;
    soundViewMask = false;
    soundMaskPlaying = false;
    soundSoloMask = false;
    NVIC_EnableIRQ(DMA1_Stream1_IRQn);
    soundMaskWaitClean = false;
#ifdef MANNER_YIELD
    mannerYieldHook = nullptr;
#endif
    soundKnownReceiving = soundKnownLoaded = soundKnownDownloading = false;
    soundKnownOptions = false;    // 쓰이지 않은 KO 는 버린다 (그 뒤의 시작은 지금까지의 값으로 돈다)
    soundKnownHold = false;       // 쓰이지 않은 KH 도 버린다
    soundClipReceiving = false;   // 받던 클립은 버린다 (KCJ 가 받지 않는다). 다 올린 클립과 그 선택은 그대로 둔다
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
static void soundStartLocal(bool monitor, unsigned reference = 0, bool hybrid = false, bool urineOnly = false) {
    soundPredictiveMeter.disable();
    soundCaptureEnabled = false;
    sounddetect::reset(); // Foreground only, with audio IRQ still running.
    soundRead = soundWrite;
    soundLast = {};
    soundHaveExpectedFrame = false;
    soundClearText();
    NVIC_DisableIRQ(DMA1_Stream1_IRQn);
    ancResetQueue();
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
// 10진 자릿수 열 하나 (0 .. limit). strtol / strtoul 은 범위를 넘는 값을 끝값으로 바꿔 받아 버리므로 직접 읽는다.
static bool soundDigits(const char *&p, uint32_t limit, uint32_t &value) {
    if (*p < '0' || *p > '9') return false;
    uint32_t v = 0;
    for (; *p >= '0' && *p <= '9'; ++p) {
        const uint32_t digit = uint32_t(*p - '0');
        if (v > (limit - digit) / 10u) return false;
        v = v * 10u + digit;
    }
    value = v;
    return true;
}
// 빈칸 뒤의 10진 정수 하나 (-2^31 .. 2^31-1).
static bool soundInt32(const char *&p, int32_t &value) {
    if (*p != ' ') return false;
    while (*p == ' ') ++p;
    const bool negative = *p == '-';
    if (negative) ++p;
    uint32_t magnitude = 0;
    if (!soundDigits(p, negative ? 2147483648u : 2147483647u, magnitude)) return false;
    value = int32_t(negative ? 0u - magnitude : magnitude);
    return true;
}
// 빈칸 하나 뒤의 16진 여덟 자리 (CRC-32).
static bool soundHex8(const char *&p, uint32_t &value) {
    if (*p != ' ') return false;
    const char *q = p + 1;
    uint32_t v = 0;
    for (unsigned i = 0; i < 8; ++i) {
        const char c = *q++;
        if (c >= '0' && c <= '9') v = v * 16u + uint32_t(c - '0');
        else if (c >= 'a' && c <= 'f') v = v * 16u + uint32_t(c - 'a') + 10u;
        else if (c >= 'A' && c <= 'F') v = v * 16u + uint32_t(c - 'A') + 10u;
        else return false;
    }
    p = q;
    value = v;
    return true;
}
// 줄의 첫 낱말이 word 인가 (바로 뒤가 줄 끝이거나 빈칸).
static bool soundWord(const char *line, const char *word) {
    const size_t n = strlen(word);
    return !strncmp(line, word, n) && (!line[n] || line[n] == ' ');
}
// 클립을 메모리에서 다시 읽기 전에: SDRAM 은 캐시를 거치므로, 방금 쓴 값이 캐시에서만 답하지 않게 버퍼의 캐시를
// 내보내고 비운다 (전경에서만, 인터럽트가 클립을 읽지 않는 동안).
static void soundClipSync() {
    if (soundClip.attached())
        SCB_CleanInvalidateDCache_by_Addr(soundClip.bytes(), int32_t(soundClip.storedBytes()));
}
// 클립의 한 토막을 SDRAM 에서 다시 읽게 한다 (NatureClip::scan 이 토막마다 두 번 읽어 견준다). 내보내고 비우므로
// 그 줄에 걸친 이웃의 값도 잃지 않는다.
static void soundClipFlush(void *address, size_t bytes) {
    SCB_CleanInvalidateDCache_by_Addr(reinterpret_cast<uint32_t *>(address), int32_t(bytes));
}
static void soundClipPause(unsigned us) { delayMicroseconds(us); }
// SDRAM 의 읽기 파이프 지연 (FMC SDCR1 의 RPIPE, 0..2 HCLK). SDRAM 을 건드리는 것이 없는 순간에 바꾼다 (인터럽트를 잠깐 막는다).
static void soundSdramReadPipe(unsigned pipe) {
    __disable_irq();
    __DSB();
    MODIFY_REG(FMC_Bank5_6_R->SDCR[0], FMC_SDCRx_RPIPE, (uint32_t(pipe) << FMC_SDCRx_RPIPE_Pos) & FMC_SDCRx_RPIPE);
    __DSB();
    __enable_irq();
}
// 저장된 클립이 아직 올린 그대로인가 (SDRAM 을 다시 읽는다, 0.1~0.2초). 달라졌으면 클립을 버리고 선택도 푼다:
// 그 뒤의 마스킹은 BandMask 잡음으로 나간다.
static bool soundClipVerify() {
    soundClipSync();
    if (soundClip.verify()) return true;
    soundClipUse = false;
    return false;
}
// crc 의 클립이 올라와 있고 지금도 그대로인가.
static bool soundClipReady(uint32_t crc) {
    return soundClip.valid() && soundClip.crc() == crc && soundClipVerify();
}
// 표나 클립의 원시 바이트를 받는 중인가 (그동안에는 명령 줄을 읽지 않는다: AncTransport.inc 가 이 답만 본다).
static bool soundReceivingKnownData() { return soundKnownReceiving || soundClipReceiving; }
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

// KC 뒤의 클립 바이트를 받는다 (표 받기와 같은 방식: 한 번에 2048바이트까지, 3초 동안 끊기면 그만둔다).
// 표 쪽 상태(soundKnownBytes / soundKnownCrc / 표 메모리)는 건드리지 않는다. CRC 는 여기서 세지 않는다:
// KCJ 가 저장된 것을 메모리에서 다시 읽어 구한다.
static void soundReadClipData() {
    const size_t limit = soundClip.byteCount();
    uint8_t *target = soundClip.bytes();
    unsigned available = unsigned(Serial.available());
    if (available > 2048) available = 2048;
    if (available > limit - soundClipBytes) available = unsigned(limit - soundClipBytes);
    if (available) soundClipLastRxMs = millis();
    for (unsigned i = 0; i < available; ++i) {
        const int value = Serial.read();
        if (value < 0) break;
        target[soundClipBytes++] = uint8_t(value);
    }
    if (soundClipBytes == limit) {
        soundClipReceiving = false;
        soundQueueText("OK DATA\n");
    } else if (!available && millis() - soundClipLastRxMs > 3000U) {
        soundClipReceiving = false;
        soundClipBytes = 0;
        soundQueueText("ERR DATA_TIMEOUT\n");
    }
}
static void soundReadKnownData() {
    if (soundClipReceiving) { soundReadClipData(); return; }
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
    return nonzero && soundKnownPlayer.prepare(soundKnownFrames, soundKnownCount, ancRate, soundKnownQuiet, soundKnownAdaptive);
}

#ifdef MANNER_YIELD
// 판정 계산 도중에 불린다 (전경, 같은 스레드): 그 사이에도 화면용 스트림과 글줄을 계속 내보낸다.
// 오디오 오류가 난 뒤에도 부른다: 오류를 알리는 글줄이 이 길로만 나간다.
static void soundYieldPump() {
    if (!ancViewLocal) return;
    if (ancSawDisconnect) {
        // 끊겼다: 더 보내지 않는다 (곧바로 다시 이어졌더라도). 송신 통로는 여기서 바로 다시 열고,
        // 모드를 끝내는 일은 계산이 끝난 뒤 전경 루프(serviceAncHost)가 한다.
        if (!ancTxReopened) { ancReopenUsbTx(); ancTxReopened = true; }
        return;
    }
    if (_SerialUSB.connected()) ancPumpView();
}
#endif

static bool soundCommand(const char *line) {
    // Preserve clean A55A calibration/raw streams. X first returns to ASCII.
    const bool asciiMode = soundLocalMode || anc.mode == AncOutput::Idle;
    // LV <고역 통과 Hz> <dB> <초>: 보드가 소변을 판정하면(세 창 연속) 마스킹 잡음을 <초> 동안 낸다.
    // 그동안에도 화면용 스트림(26 kHz 4채널)과 판정 글줄을 한 통로로 같이 보낸다 (X 로 끝낸다).
    // LVC <고역 통과 Hz> <dB> <초> <클립 CRC 16진 8자리>: 같은 일을 하되 잡음 대신 올려 둔 자연음 클립을 낸다.
    // 그 CRC 의 클립이 없거나 SDRAM 에서 달라졌으면 ERR LVC 이고 아무것도 시작하지 않는다. LV 는 늘 잡음이다.
    const bool viewClip = soundWord(line, "LVC");
    if (!strncmp(line, "LV ", 3) || viewClip) {
        if (!asciiMode) return true;
        if (soundLocalMode || anc.mode != AncOutput::Idle) { soundQueueText("ERR IDLE\n"); return true; }
        if (!soundInitialized || !ancReady || ancFault) { soundQueueText("ERR AUDIO\n"); return true; }
        if (anc.usesOscillator()) { soundQueueText("ERR MODE\n"); return true; }
        const char *p = line + (viewClip ? 3 : 2);
        float hp = 0, db = 0, seconds = 0;
        uint32_t crc = 0;
        if (!soundFloat(p, hp) || !soundFloat(p, db) || !soundFloat(p, seconds) || (viewClip && !soundHex8(p, crc)) || *p ||
                !(seconds >= 2.f && seconds <= 60.f) || (viewClip && !soundClipReady(crc)) || !soundBandMask.configure(hp, db)) {
            soundQueueText(viewClip ? "ERR LVC\n" : "ERR LV\n"); return true;
        }
        soundClipUse = viewClip && soundClip.setLevel(db);
        soundClip.rewind();
        soundStartLocal(false);
        NVIC_DisableIRQ(DMA1_Stream1_IRQn);
        anc.mute();
        soundMaskFrames = uint32_t(seconds * float(ancRate));
        soundMaskPlaying = false;
        soundMaskWaitClean = false;
        soundMaskCount = 0;
        soundViewMask = true;
        ancViewStream = true;
        ancViewLocal = true;
        NVIC_EnableIRQ(DMA1_Stream1_IRQn);
#ifdef MANNER_YIELD
        mannerYieldHook = soundYieldPump;
#endif
        soundQueueText(viewClip ? "OK LVC\n" : "OK LV\n");
        soundStatus();
        return true;
    }
    // KM <고역 통과 Hz> <dB>: 하이브리드 마스킹 잡음을 정한다 (KNH 앞에 한 번). 0 dB = DAC RMS 1000.
    if (!strncmp(line, "KM ", 3)) {
        if (!asciiMode) return true;
        if (soundLocalMode || anc.mode != AncOutput::Idle) { soundQueueText("ERR IDLE\n"); return true; }
        const char *p = line + 2;
        float hp = 0, db = 0;
        // dB 는 -18..12, 또는 -99 (소리 없는 마스킹: 상쇄만 볼 때. KNH / KNHA / KNHB 는 그대로 돈다)
        if (!soundFloat(p, hp) || !soundFloat(p, db) || *p || !soundBandMask.configure(hp, db, true)) {
            soundQueueText("ERR KM\n"); return true;
        }
        soundClipUse = false;   // KM 은 늘 잡음이다: 앞서 KMC 로 고른 클립을 푼다
        soundQueueText("OK KM\n");
        return true;
    }
    // 자연음 마스킹 클립. 모두 Idle 에서만 받는다 (인터럽트가 클립을 읽지 않는 동안).
    // KC <샘플 수> <CRC 16진 8자리>: 클립 올리기 시작. 이어서 샘플 수 x 2 바이트(int16, 26041.5 Hz, 한 바퀴)를 그대로 보낸다
    //   (다 오면 OK DATA, 3초 동안 끊기면 ERR DATA_TIMEOUT). 받는 줄은 앞서 올린 클립과 그 선택을 버린다.
    // KCJ: 다 받은 클립을 SDRAM 에서 다시 읽어 CRC / RMS / 최댓값을 구한다. CRC 가 KC 의 값과 같아야 클립이 쓸 수 있게 된다.
    // KMC <고역 통과 Hz> <dB> <CRC>: KM 처럼 마스킹을 정하되, 그 CRC 의 클립이 올라와 있고 지금도 그대로이면 잡음 대신
    //   클립을 고른다 (dB 의 뜻은 같다: 0 dB = DAC RMS 1000). 아니면 ERR KMC 이고 고른 것도 풀린다 (PC 가 올리고 다시 보낸다).
    // KR [0|1|2]: SDRAM 읽기 타이밍 (2026-11-30). 인자가 없으면 FMC 의 설정을 적는다. 인자가 있으면 읽기 파이프 지연
    //   (RPIPE: CAS 지연 뒤 데이터를 몇 HCLK 늦게 받는가) 을 그 값으로 바꾼다. Idle 에서만.
    if (soundWord(line, "KR")) {
        if (!asciiMode) return true;
        if (soundLocalMode || anc.mode != AncOutput::Idle) { soundQueueText("ERR IDLE\n"); return true; }
        const char *p = line + 2;
        int pipe = -1;
        if (*p && (!ancNumber(p, 0, 2, pipe) || *p)) { soundQueueText("ERR KR\n"); return true; }
        if (pipe >= 0) soundSdramReadPipe(unsigned(pipe));
        char ack[120];
        snprintf(ack, sizeof(ack), "OK KR sdcr=%08lx,%08lx sdtr=%08lx,%08lx sdrtr=%08lx hclk=%lu\n",
                 (unsigned long)FMC_Bank5_6_R->SDCR[0], (unsigned long)FMC_Bank5_6_R->SDCR[1],
                 (unsigned long)FMC_Bank5_6_R->SDTR[0], (unsigned long)FMC_Bank5_6_R->SDTR[1],
                 (unsigned long)FMC_Bank5_6_R->SDRTR, (unsigned long)HAL_RCC_GetHCLKFreq());
        soundQueueText(ack);
        return true;
    }
    // KCP <쉬는 us 1..200>: KCJ 와 같은 일을 하되 캐시 한 줄(16 샘플)을 읽을 때마다 그만큼 쉰다 (다시 읽기가 틀리는 것이
    //   몰아 읽을 때만인지 보는 시험. 2026-11-30). 답 'OK KCP ... rr=<다시 읽은 토막 수>' / 'ERR KCP rr=..'.
    //   KCJ 의 답에도 rr= 이 붙는다 (0 이면 두 번 읽은 것이 모두 같았다).
    if (soundWord(line, "KC") || soundWord(line, "KCJ") || soundWord(line, "KCP") || soundWord(line, "KMC")) {
        if (!asciiMode) return true;
        if (soundLocalMode || anc.mode != AncOutput::Idle) { soundQueueText("ERR IDLE\n"); return true; }
        if (line[1] == 'M') {
            const char *p = line + 3;
            float hp = 0, db = 0;
            uint32_t crc = 0;
            // 잡음 설정(mask_hp / mask_db 로 보이는 값)은 클립이 없어도 남는다. -99 (소리 없는 마스킹)는 받지 않는다.
            const bool ok = soundFloat(p, hp) && soundFloat(p, db) && soundHex8(p, crc) && !*p &&
                            soundBandMask.configure(hp, db) && soundClipReady(crc) && soundClip.setLevel(db);
            soundClipUse = ok;
            soundQueueText(ok ? "OK KMC\n" : "ERR KMC\n");
        } else if (line[2] == 'J' || line[2] == 'P') {
            char ack[104];
            const bool paced = line[2] == 'P';
            const char *p = line + 3;
            int gap = 0;
            bool ok = (paced ? ancNumber(p, 1, 200, gap) : true) && !*p &&
                      soundClipBytes && soundClipBytes == soundClip.byteCount();
            const bool scanned = ok;
            const uint32_t started = millis();
            if (ok) {
                soundClipSync();
                ok = soundClip.commit(unsigned(gap));
                if (!ok) soundClipUse = false;   // 다시 읽은 값이 달라졌다: 클립을 버린다
            }
            if (ok)
                snprintf(ack, sizeof(ack), "OK %s n=%u crc=%08lx rms=%.1f peak=%u ms=%lu rr=%u\n", paced ? "KCP" : "KCJ",
                         soundClip.samples(), (unsigned long)soundClip.crc(), double(soundClip.rms()), soundClip.peak(),
                         (unsigned long)(millis() - started), soundClip.rereads());
            else if (paced)
                snprintf(ack, sizeof(ack), "ERR KCP rr=%u ms=%lu\n", scanned ? soundClip.rereads() : 0U,
                         (unsigned long)(millis() - started));
            soundQueueText(ok || paced ? ack : "ERR KCJ\n");
        } else {
            const char *p = line + 2;
            int samples = 0;
            uint32_t crc = 0;
            if (!ancNumber(p, long(NatureClip::minSamples), long(NatureClip::maxSamples), samples) || !soundHex8(p, crc) ||
                    *p || !soundClip.attached()) {
                soundQueueText("ERR KC\n"); return true;   // 받지 않은 줄은 아무것도 바꾸지 않는다
            }
            soundClipUse = false;
            soundClip.begin(unsigned(samples), crc);
            soundClipBytes = 0;
            soundClipLastRxMs = millis();
            soundClipReceiving = true;
            soundQueueText("OK KC\n");
        }
        return true;
    }
    // KMP <초>: 지금 정해 둔 마스킹(KM 의 잡음, 또는 KMC 로 고른 클립)만 <초> 동안 내면서 네 마이크의 원본 스트림을 보낸다
    // (P 와 같은 형식이고, 첫 프레임이 마스킹의 첫 프레임이다). 마스킹이 마이크에 얼마나 크게 닿는지 잴 때 쓴다.
    // 시간이 지나면 마스킹은 꺼지고 스트림은 X 까지 조용히 이어진다. 도중에는 글줄을 보내지 않는다.
    if (soundWord(line, "KMP")) {
        if (!asciiMode) return true;
        if (soundLocalMode || anc.mode != AncOutput::Idle) { soundQueueText("ERR IDLE\n"); return true; }
        if (!soundInitialized || !ancReady || ancFault) { soundQueueText("ERR AUDIO\n"); return true; }
        const char *p = line + 3;
        int seconds = 0;
        if (!ancNumber(p, 1, 40, seconds) || *p || !soundBandMask.configured() ||
                soundBandMask.gainDb() == BandMask::silentDb) {
            soundQueueText("ERR KMP\n"); return true;
        }
        soundBandMask.reset();
        soundClip.rewind();
        soundClearText();
        NVIC_DisableIRQ(DMA1_Stream1_IRQn);
        ancResetQueue();
        ancViewStream = false;
        anc.changeMode(AncOutput::Primary);
        soundMaskEndFrame = ancFrame + uint32_t(seconds) * ancRate;
        soundSoloMask = true;
        NVIC_EnableIRQ(DMA1_Stream1_IRQn);
        Serial.print("OK KMP\n");
        return true;
    }
    // KW <first> <v0> ... <vn-1>: J4 로 새는 몫의 탭을 PC 가 올린다. 한 줄에 정수 1~40개, 탭 = 값 / 2^24.
    //   KW 0 ... 이 새로 올리기의 시작이고, 그 뒤로는 순서대로(빈틈 없이) 이어져야 한다.
    // KWU <합>: 744개가 다 왔고 합(Σ uint32(v_i) * (i+1), mod 2^32)이 맞으면 올린 탭을 쓰기 시작한다.
    // KWD: 컴파일된 기본 탭으로 돌아간다.
    // Idle 에서만 받는다. 알려진 음원 모드(인터럽트가 탭을 읽는 동안)는 늘 soundLocalMode 이므로 그동안에는 탭이 바뀌지 않는다.
    if (!strncmp(line, "KW ", 3) || !strncmp(line, "KWU", 3) || !strcmp(line, "KWD")) {
        if (!asciiMode) return true;
        if (soundLocalMode || anc.mode != AncOutput::Idle) { soundQueueText("ERR IDLE\n"); return true; }
        if (line[2] == ' ') {
            const char *p = line + 2;
            int first = 0;
            int32_t values[soundJ4LineMax];
            unsigned n = 0;
            bool ok = ancNumber(p, 0, long(soundJ4Count) - 1, first);
            while (ok && *p) {
                ok = n < soundJ4LineMax && soundInt32(p, values[n]);
                if (ok) ++n;
            }
            if (!ok || !n || unsigned(first) + n > soundJ4Count || (first && unsigned(first) != soundJ4Next)) {
                soundQueueText("ERR KW\n"); return true;   // 받지 않은 줄은 아무것도 바꾸지 않는다
            }
            if (!first) {
                // 새로 올리기 시작: 다 받아 KWU 로 확인할 때까지는 기본 탭을 쓴다 (반쯤 바뀐 탭이 쓰이지 않게)
                soundKnownPlayer.setFeedbackTaps(nullptr);
                soundJ4Sum = 0;
            }
            for (unsigned i = 0; i < n; ++i) {
                soundJ4Taps[unsigned(first) + i] = float(values[i]) * (1.f / 16777216.f);
                soundJ4Sum += uint32_t(values[i]) * (uint32_t(first) + i + 1u);
            }
            soundJ4Next = unsigned(first) + n;
            char ack[32];
            snprintf(ack, sizeof(ack), "OK KW %u %u\n", unsigned(first), n);
            soundQueueText(ack);
        } else if (line[2] == 'U') {
            const char *p = line + 3;
            uint32_t sum = 0;
            bool ok = *p == ' ';
            while (*p == ' ') ++p;
            ok = ok && soundDigits(p, 0xFFFFFFFFu, sum) && !*p && soundJ4Next == soundJ4Count && sum == soundJ4Sum;
            soundKnownPlayer.setFeedbackTaps(ok ? soundJ4Taps : nullptr);   // 맞지 않으면 기본 탭으로 돌아간다
            soundQueueText(ok ? "OK KWU\n" : "ERR KWU\n");
        } else {
            soundKnownPlayer.setFeedbackTaps(nullptr);
            soundQueueText("OK KWD\n");
        }
        return true;
    }
    // KF <0|1>: 재생별 맞춤을 받아들이는 규칙. 0 = 확인 구간의 전대역 감소 0.6 dB 이상 (기본),
    // 1 = 투영 g 0.6 이상 (낮은 대역만 든 표). 보드를 리셋할 때까지 남는다 (X 로는 지워지지 않는다).
    if (!strncmp(line, "KF ", 3)) {
        if (!asciiMode) return true;
        if (soundLocalMode || anc.mode != AncOutput::Idle) { soundQueueText("ERR IDLE\n"); return true; }
        const char *p = line + 2;
        int rule = 0;
        if (!ancNumber(p, 0, 1, rule) || *p) { soundQueueText("ERR KF\n"); return true; }
        soundKnownPlayer.setFitRule(unsigned(rule));
        soundQueueText(rule ? "OK KF 1\n" : "OK KF 0\n");
        return true;
    }
    // KO <꼬리 ms 300..5000> <flags 0..7>: 다음 시작 명령 한 번에만 쓰이는 선택 (위의 soundKnownOptions 설명).
    // Idle 에서만 받는다. 받지 않은 줄은 아무것도 바꾸지 않는다.
    if (soundWord(line, "KO")) {
        if (!asciiMode) return true;
        if (soundLocalMode || anc.mode != AncOutput::Idle) { soundQueueText("ERR IDLE\n"); return true; }
        const char *p = line + 2;
        int tail = 0, flags = 0;
        if (!ancNumber(p, 300, 5000, tail) || !ancNumber(p, 0, 7, flags) || *p) { soundQueueText("ERR KO\n"); return true; }
        soundKnownTailMs = uint16_t(tail);
        soundKnownFlags = uint8_t(flags);
        soundKnownOptions = true;
        char ack[24];
        snprintf(ack, sizeof(ack), "OK KO %d %d\n", tail, flags);
        soundQueueText(ack);
        return true;
    }
    // KH <이어 가기 ms 250..5000> <상쇄 ms 250..이어 가기>: 다음 시작 명령 한 번에만 쓰이는 선택 (위의 soundKnownHold 설명).
    // Idle 에서만 받는다. 받지 않은 줄은 아무것도 바꾸지 않는다. 250 은 지금까지의 값이다 (보내지 않은 것과 같다).
    if (soundWord(line, "KH")) {
        if (!asciiMode) return true;
        if (soundLocalMode || anc.mode != AncOutput::Idle) { soundQueueText("ERR IDLE\n"); return true; }
        const char *p = line + 2;
        int hold = 0, cancel = 0;
        if (!ancNumber(p, 250, 5000, hold) || !ancNumber(p, 250, 5000, cancel) || cancel > hold || *p) {
            soundQueueText("ERR KH\n"); return true;
        }
        soundKnownHoldMs = uint16_t(hold);
        soundKnownCancelMs = uint16_t(cancel);
        soundKnownHold = true;
        char ack[24];
        snprintf(ack, sizeof(ack), "OK KH %d %d\n", hold, cancel);
        soundQueueText(ack);
        return true;
    }
    // KS <0|1>: 스피커 끄기 / 켜기 (시연에서 처리 전과 후를 견줘 들려줄 때. KnownSourcePlayer::setMuted).
    //   알려진 음원 모드가 도는 동안에만 받는다 (그 밖에는 ERR MODE). 0 = 상쇄 출력과 마스킹을 내지 않는다. 추적, 재생별 맞춤,
    //   화면용 스트림과 상태 줄은 그대로 돈다. 1 = 다시 낸다 (잠겨 있으면 바로). 시작 명령(KN*)은 늘 켠 상태로 시작한다.
    //   답은 글줄 통로로 나간다 (KNV / KNVE 에서는 프레임 묶음 사이에 끼워 보낸다).
    if (soundWord(line, "KS")) {
        if (!asciiMode) return true;
        if (!soundKnownMode) { soundQueueText("ERR MODE\n"); return true; }
        const char *p = line + 2;
        int on = 0;
        if (!ancNumber(p, 0, 1, on) || *p) { soundQueueText("ERR KS\n"); return true; }
        soundKnownPlayer.setMuted(!on);
        soundQueueText(on ? "OK KS 1\n" : "OK KS 0\n");
        return true;
    }
    // KNH / KNHA / KNHB: KNL 과 같은 J4 추적에 상쇄 출력 100% + 마스킹 잡음 (A / B 는 2초씩 번갈아 상쇄).
    // KNHE: KNH 와 같되 마스킹을 재생별 맞춤이 끝나기 전, 추적기가 B 를 찾자마자 낸다.
    // KNV / KNVE: KNH / KNHE 와 같은 재생에 화면용 스트림(26 kHz 4채널)과 글줄을 LV 처럼 한 통로로 같이 보낸다.
    //   X 까지 돈다: B 를 다시 틀면 표를 다시 올리지 않아도 다시 찾고, 재생마다 다시 맞춘다. KT 기록은 남기지 않는다.
    const bool view = !strcmp(line, "KNV") || !strcmp(line, "KNVE");
    const bool maskEarly = !strcmp(line, "KNHE") || !strcmp(line, "KNVE");
    const bool hybrid = !strcmp(line, "KNH") || !strcmp(line, "KNHA") || !strcmp(line, "KNHB") || maskEarly || view;
    const unsigned abPass = (!strcmp(line, "KNLA") || !strcmp(line, "KNHA")) ? 1U
                          : ((!strcmp(line, "KNLB") || !strcmp(line, "KNHB")) ? 2U : 0U);
    const bool halfOutput = !hybrid && (abPass || !strcmp(line, "KNL50"));
    const bool bandSpill = hybrid || halfOutput || !strcmp(line, "KNL");
    // KNP: 올린 표의 drive 열을 열린 고리로 (J4 추적 없이, 프레임 수로 세어) 재생하며 기록한다. 스피커 경로를 잴 때 쓴다.
    const bool openLoop = !strcmp(line, "KNP");
    if (!strncmp(line, "KB ", 3) || !strncmp(line, "KB4 ", 4) || !strcmp(line, "KJ") || !strcmp(line, "KN") || bandSpill || openLoop) {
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
            const bool bandAsset = soundKnownExpectedCrc == j4cal::crc || j4cal::isHybrid(soundKnownExpectedCrc);
            // 올린 J4 탭(KWU)을 쓰는 동안의 J4 보정 추적: 표를 CRC 목록과 길이로 가리지 않는다 (그 탭과 같이 만든 표를
            // PC 가 올린다). 대상 마이크도 J2 로 묶지 않는다. 기본 탭일 때의 검사는 그대로다.
            const bool uploadedTaps = bandSpill && soundKnownPlayer.customFeedbackTaps();
            const bool rejected = uploadedTaps
                ? (!soundKnownAdaptive || soundKnownRef != 3 || soundKnownError == 3 ||
                   ancRate != 52083 || ancDelay != 96 || (abPass && soundKnownQuiet))
                : (bandSpill != bandAsset || (bandSpill &&
                    (!soundKnownAdaptive || soundKnownCount != j4cal::frameCount ||
                     soundKnownRef != 3 || soundKnownError != 1 || ancRate != 52083 || ancDelay != 96 ||
                     (abPass && soundKnownQuiet))));
            if (!openLoop && rejected) {
                soundQueueText("ERR KN_PROFILE\n"); return true;
            }
            if (hybrid && (!soundBandMask.configured() || soundKnownQuiet)) {
                soundQueueText("ERR KM\n"); return true;
            }
            if (!soundKnownLoaded || !soundPredictiveMeter.configure(ancRate, ancDelay, soundKnownRef, soundKnownError, 150.f, 3000.f)) {
                soundQueueText("ERR KN\n"); return true;
            }
            if (openLoop) soundKnownPlayer.startOpen();
            else soundKnownPlayer.reset(bandSpill, halfOutput, abPass);
            if (maskEarly) soundKnownPlayer.setMaskEarly(true);
            soundBandMask.reset();
            soundClip.rewind();   // 클립은 재생마다 처음부터 (A / B 두 재생이 같은 대목을 낸다)
            // KO 로 받은 선택은 이 한 곳에서 쓰고 지운다 (reset() / rewind() 뒤, 재생을 켜기 전).
            // 찾자마자 상쇄는 하이브리드 재생에서만 켠다 (A / B 교차 시험과 그 밖의 재생에서는 그 비트를 보지 않는다).
            if (soundKnownOptions) {
                soundKnownOptions = false;
                soundKnownPlayer.setMaskTail(uint32_t(soundKnownTailMs) * ancRate / 1000U);
                if ((soundKnownFlags & 1U) && hybrid && !abPass) soundKnownPlayer.setProvisional(true);
                if (soundKnownFlags & 2U) soundClip.setLongFade(true);
                if (soundKnownFlags & 4U) soundKnownPlayer.setSearchStagger(true);
            }
            // KH 로 받은 선택도 여기서 쓰고 지운다. 열린 고리 재생(KNP)은 추적기를 쓰지 않으므로 보지 않는다.
            if (soundKnownHold) {
                soundKnownHold = false;
                if (!openLoop) soundKnownPlayer.setHold(uint32_t(soundKnownHoldMs) * ancRate / 1000U,
                                                        uint32_t(soundKnownCancelMs) * ancRate / 1000U);
            }
            soundPredictiveMeter.start();
            // 큰 큐를 나눠 쓴다. 지금까지의 재생: 앞에 KT 기록(18초), 그 뒤에 재생별 맞춤.
            // KNV / KNVE: 앞쪽 8192블록은 스트림의 고리, 그 뒤가 재생별 맞춤 (KT 기록은 0바이트: 남기지 않는다).
            // 여기의 ancQueueBlocks 는 늘 큐 전체의 크기다 (고리를 줄인 모드는 반드시 ancStop 으로 끝나고, 거기서 되돌린다).
            const size_t total = size_t(ancQueueBlocks) * sizeof(AncWireBlock);
            soundKnownCapture.start(ancQueue, view ? 0U : total, ancRate);
            const size_t start = view ? size_t(soundViewRingBlocks) * sizeof(AncWireBlock)
                                      : ((soundKnownCapture.reservedBytes() + 7U) & ~size_t(7U));
            // 열린 고리에서는 재생별 맞춤을 쓰지 않는다 (그 저장소도 잡지 않는다).
            // KNV / KNVE 는 큰 SDRAM 큐가 있어야 한다 (켤 때 잡지 못했으면 256블록뿐이다).
            if ((view && ancQueueBlocks < 2U * soundViewRingBlocks) ||
                    (!openLoop && (start > total || !soundKnownPlayer.setupAdaptive(reinterpret_cast<uint8_t *>(ancQueue) + start, total - start)))) {
                soundPredictiveMeter.disable(); soundQueueText("ERR KN_RAM\n"); return true;
            }
            soundClearText();
            NVIC_DisableIRQ(DMA1_Stream1_IRQn);
            anc.changeMode(AncOutput::Idle); // No FIR, generated mask, or detector lease.
            anc.reference = soundKnownRef; anc.error = soundKnownError;
            soundMasker.stop(ancFrame + ancDelay);
            soundCaptureEnabled = false; soundRead = soundWrite;
            soundLocalMode = true; soundHybridMode = false; soundUrineOnly = true;
            soundHybridMask = hybrid;
            soundKnownMode = true;
            if (view) {
                // 고리를 비우고 앞쪽 절반만 쓰게 한 뒤에 스트림을 켠다 (ancStop 이 크기를 되돌린다)
                ancQueueBlocks = soundViewRingBlocks;
                ancResetQueue();
                ancViewStream = true;
                ancViewLocal = true;
            }
            NVIC_EnableIRQ(DMA1_Stream1_IRQn);
            if (view) {
#ifdef MANNER_YIELD
                // 찾는 계산(한 번에 0.1초쯤)과 재생별 맞춤 도중에도 스트림과 글줄을 내보낸다 (soundOnStop 이 푼다)
                mannerYieldHook = soundYieldPump;
#endif
                soundKnownEventKey = 0;
            }
            soundLastStatusMs = millis();
            char ack[16];
            snprintf(ack, sizeof(ack), "OK %s\n", line);
            soundQueueText(ack); soundStatus();
        }
        return true;
    }
    if (!strcmp(line, "KT")) {
        if (!asciiMode) return true;
        // KNV / KNVE 에는 기록이 없다. 그리고 KT 의 머리 줄은 곧바로 나가므로 프레임 묶음 속에 섞인다: 받지 않는다.
        if (ancViewLocal || !soundKnownMode) { soundQueueText("ERR MODE\n"); return true; }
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
        // LV 도중에는 받지 않는다 (화면용 스트림과 마스킹 상태가 반쯤 남는다). X 로 끝낸 뒤에 보낸다.
        if (soundViewMask) { soundQueueText("ERR IDLE\n"); return true; }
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
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    soundMaxIrqCycles = 0;
    soundMasker.begin(rate);
    soundBandMask.begin(rate);
    sounddetect::begin(rate); // Complete SDRAM initialization before starting audio DMA.
    // 2026-11-30: Portenta_SDRAM 의 기본 설정 (CAS 2, 읽기 파이프 지연 0, SD 클록 100 MHz) 으로는 이 보드에서 SDRAM 읽기가
    // 가끔 틀렸다 (저장된 값은 그대로인데 읽은 값이 다르다. 1 MB 를 다시 읽는 클립 확인이 10~90 % 실패, 11-24 의 이미지도 같다).
    // 같은 바이트를 두고 지연만 바꿔 견줬다 (42 MB 씩, 번갈아 두 번): 지연 0 = 두 번 읽은 값이 달랐던 토막 32 / 159,
    // 지연 1 = 0 / 0, 지연 2 = 0 / 0. 그래서 켤 때 1 로 둔다 (KR 로 보고 바꿀 수 있다).
    soundSdramReadPipe(1);
    if (sounddetect::ready())
        soundInput = static_cast<SoundInputBlock*>(SDRAM.malloc(soundInputBlocks * sizeof(SoundInputBlock)));
    if (!soundInput) {
        soundQueueText("ERR DETECTOR\n");
        return false;
    }
    // 자연음 클립이 들어갈 자리. 여기서 한 번 잡고 다시는 풀지 않는다: 표는 X 마다 풀렸다 다시 잡히므로, 나중에 잡으면
    // 빈 곳이 갈라져 큰 표가 들어가지 못한다. 잡지 못해도 켜지는 데는 지장이 없다 (KC 가 ERR KC 로 답한다).
    soundClip.attach(static_cast<int16_t *>(SDRAM.malloc(NatureClip::capacity * sizeof(int16_t))));
    soundClip.setHelpers(soundClipFlush, soundClipPause);   // 다시 읽기: 토막마다 두 번 읽어 견준다 (NatureClip::scan)
    soundInitialized = true;
    return true;
}
static void startSoundDetect() {
    if (!ancReady || ancFault || !soundInitialized) return;
    soundZoneCenter = true;
    sounddetect::setZoneTarget(true);
    soundStartLocal(false, 0, true); // Fart masking works even without an ANC profile.
    soundStatus();
}

static void serviceSoundDetect() {
    // KT has exclusive wire ownership until its final text terminator. Even a
    // newly reported hardware fault must not inject ASCII into PCM bytes.
    if (soundKnownDownloading) return;
    if (soundKnownMode && ancReady && !ancFault) soundKnownPlayer.update(ancFrame);
    if (soundLocalMode && soundInitialized && ancReady && !ancFault) {
        // Bound foreground work between USB command checks. Inference itself
        // may take longer; the SDRAM queue absorbs it and the ISR keeps playing.
        for (unsigned n = 0; n < 32 && soundRead != soundWrite; ++n) {
            __DMB();
            const SoundInputBlock &block = soundInput[soundRead % soundInputBlocks];
            if (soundViewMask && soundMaskWaitClean) {
                // 마스킹이 나가는 동안과 그 뒤 0.25초의 입력은 버린다. 그 뒤에는 새 창부터 다시 판정한다.
                if (int32_t(block.firstFrame - soundMaskCleanFrame) < 0) {
                    __DMB();
                    ++soundRead;
                    continue;
                }
                sounddetect::reset();
                soundLast = {};
                soundHaveExpectedFrame = false;
                soundMaskWaitClean = false;
                soundMaskPlaying = false;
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
                if (soundViewMask) {
                    const bool recent = (ancFrame - result.endFrame) < ancRate / 2;
                    if (recent && result.valid && result.urine && !soundMaskWaitClean) {
                        // 클립이 SDRAM 에서 달라졌으면 이번부터는 같은 dB 의 잡음으로 낸다 (상태 줄: mask_clip=0).
                        // 지금은 마스킹이 꺼져 있다 (포락선 0): 인터럽트가 클립을 읽지 않는다.
                        if (soundClipUse) soundClipVerify();
                        NVIC_DisableIRQ(DMA1_Stream1_IRQn);
                        soundMaskEndFrame = ancFrame + soundMaskFrames;
                        soundMaskPlaying = true;
                        NVIC_EnableIRQ(DMA1_Stream1_IRQn);
                        soundMaskCleanFrame = soundMaskEndFrame + ancRate / 4U + ancDelay + 1U;
                        soundMaskWaitClean = true;
                        ++soundMaskCount;
                    }
                    soundReportAction();
                    soundReport(result);
                    continue;
                }
                NVIC_DisableIRQ(DMA1_Stream1_IRQn);
                const bool fresh = (ancFrame - result.endFrame) < ancRate / 2;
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
    // KNV / KNVE: 화면이 보는 네 가지(찾음, 상쇄, 마스킹 소리, 맞춤 단계) 가운데 하나가 바뀌면 1초를 기다리지 않고
    // 상태 줄을 바로 보낸다 (줄의 모양은 그대로다). 50 ms 안에 잇달아 바뀐 것은 한 줄로 묶인다.
    // 마스킹 항은 상태 줄의 mask_on 과 같은 식이다: 내려가는 포락선이 0 이 될 때까지 1 이다.
    if (soundKnownMode && ancViewLocal && ancReady && !ancFault) {
        const uint32_t key = uint32_t(soundKnownPlayer.locked()) | (uint32_t(soundKnownPlayer.gate()) << 1) |
            (uint32_t(soundClipUse ? soundClip.audible() : soundBandMask.audible()) << 2) |
            (uint32_t(soundKnownPlayer.fitStage()) << 3);
        if (key != soundKnownEventKey && millis() - soundLastStatusMs >= 50U) {
            soundKnownEventKey = key;
            soundLastStatusMs = millis();
            soundStatus();
        }
    }
    if (soundLocalMode && millis() - soundLastStatusMs >= 1000U) {
        soundLastStatusMs = millis();
        soundStatus();
    }
    // LV 와 KNV / KNVE 에서는 글줄도 ancPumpView 가 프레임 묶음 사이에 끼워 보낸다 (여기서 따로 보내면 프레임 안에 섞인다).
    // KNV / KNVE 는 Idle 인 채로 스트림을 내므로 Idle 인지보다 화면용 표시를 먼저 본다.
    if (!ancViewLocal && (soundLocalMode || anc.mode == AncOutput::Idle)) soundSendText();
    soundReportMeter();
    if (soundLocalMode || anc.mode == AncOutput::Idle) soundReportAction();
    // Visible recognition during standalone tests, even before ANC calibration.
    const bool current = soundLocalMode && ancReady && !ancFault && soundLast.valid &&
                         ancFrame - soundLast.endFrame < ancRate;
    // LV: 소변으로 판정했을 때와 마스킹이 나가는 동안 초록 (마스킹 중에는 판정을 쉬므로 출력으로 본다)
    digitalWrite(LEDG, (current && soundLast.urine) || ((!soundLocalMode || soundViewMask) && soundOutputEnabled()) ? LOW : HIGH);
    digitalWrite(LEDB, current && !soundUrineOnly && soundLast.fart ? LOW : HIGH);
    digitalWrite(LEDR, ancReady && !ancFault ? HIGH : LOW);
}
