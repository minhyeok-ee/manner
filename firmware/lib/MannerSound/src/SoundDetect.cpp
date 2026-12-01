#include "SoundDetect.h"
#include "MannerFeatures.h"
#include "MannerTdoa.h"
#include "manner_model.h"
#include "MannerYield.h"
#include <math.h>
#include <string.h>
#ifdef ARDUINO
#include <Arduino.h>
#include <SDRAM.h>
#endif

#ifdef MANNER_YIELD
void (*mannerYieldHook)() = nullptr;
#endif

namespace sounddetect {
namespace {
constexpr unsigned capacity = 65536;
constexpr unsigned taps = 480;
constexpr unsigned modelRate = 16000;
constexpr unsigned maxRate = 52500;
alignas(4) const int16_t coefficients[65][taps] = {
#include "SoundResampleTable.inc"
};
using Channel = int16_t[capacity];
Channel *history = nullptr;
alignas(4) int16_t padded[maxRate + taps] = {};
float window[modelRate], features[126];
unsigned rate, writePos, pendingEndPos, untilWindow, halfRemainder;
uint32_t nextFrame, pendingEndFrame;
unsigned consecutiveUrine;
bool contiguous, pending;
bool useZoneVeto = false;
// Playback thresholds are independently tunable against recorded positives
// and negatives. Standard always uses the original exported model thresholds.
constexpr double playbackUrineThreshold = -0.4; // About 40.1%, with three consecutive positives.
constexpr double playbackFartThreshold = 2.751535313041949; // logit(0.94).
bool usePlaybackProfile = true;

void channelStats(unsigned ch, unsigned start, double& sum, double& energy) {
    int64_t total = 0, squares = 0;
    for (unsigned i = 0; i < rate; ++i) {
        int val = history[ch][(start + i) & (capacity - 1)];
        total += val;
        squares += val * val;
    }
    sum = double(total);
    energy = double(squares);
}

float resample(const int16_t *samples, const int16_t *weights) {
    int64_t accum = 0;
#if defined(__ARM_FEATURE_DSP)
    for (unsigned j = 0; j < taps; j += 2) {
        uint32_t x, h;
        memcpy(&x, samples + j, sizeof(x));
        memcpy(&h, weights + j, sizeof(h));
        accum = __SMLALD(x, h, accum);
    }
#else
    for (unsigned j = 0; j < taps; ++j) accum += int32_t(samples[j]) * weights[j];
#endif
    return float(accum) / (32768.f * 32768.f);
}
}

void reset() {
    writePos = 0;
    untilWindow = rate;
    halfRemainder = 0;
    consecutiveUrine = 0;
    contiguous = pending = false;
}
void begin(uint32_t captureHz) {
    rate = captureHz;
    if (!history && rate >= 51500 && rate <= maxRate) {
#ifdef ARDUINO
        if (SDRAM.begin()) history = static_cast<Channel*>(SDRAM.malloc(4 * sizeof(Channel)));
#else
        static Channel hostHistory[4];
        history = hostHistory;
#endif
    }
    if (history) mannertdoa::begin(rate);
    reset();
}
void setZoneVeto(bool enabled) {
    if (enabled != useZoneVeto) consecutiveUrine = 0;
    useZoneVeto = enabled;
}
void setZoneTarget(bool center) {
    consecutiveUrine = 0;
    mannertdoa::setZoneCenter(0.f, center ? 0.f : 0.2f);
}
void setPlaybackProfile(bool enabled) {
    if (enabled == usePlaybackProfile) return;
    usePlaybackProfile = enabled;
    reset(); // Never carry a positive streak across a threshold change.
}
bool playbackProfile() { return usePlaybackProfile; }
double urineThreshold() {
    return usePlaybackProfile ? playbackUrineThreshold : MANNER_URINE_THRESHOLD;
}
double fartThreshold() {
    return usePlaybackProfile ? playbackFartThreshold : MANNER_FART_THRESHOLD;
}
bool ready() { return history && rate >= 51500 && rate <= maxRate; }

void push(const int16_t channels[4], uint32_t frameIndex) {
    if (!ready()) return;
    if (contiguous && frameIndex != nextFrame) reset();
    for (unsigned ch = 0; ch < 4; ++ch) history[ch][writePos] = channels[ch];
    writePos = (writePos + 1) & (capacity - 1);
    nextFrame = frameIndex + 1;
    contiguous = true;
    if (--untilWindow == 0) {
        if (pending) consecutiveUrine = 0;
        pending = true;
        pendingEndFrame = nextFrame;
        pendingEndPos = writePos;
        untilWindow = (rate + halfRemainder) / 2;
        halfRemainder = (rate + halfRemainder) & 1;
    }
}

bool poll(Result& out) {
    if (!pending) return false;
    pending = false;
    out = {};
    out.inZone = -1;
    out.xMeters = out.yMeters = NAN;
#ifdef ARDUINO
    const uint32_t started = micros();
#endif
    out.endFrame = pendingEndFrame;
    out.urineLogit = out.fartLogit = -INFINITY;
    if (nextFrame - pendingEndFrame > capacity - rate) {
        consecutiveUrine = 0;
        return true;
    }
    const unsigned start = (pendingEndPos + capacity - rate) & (capacity - 1);
    double best = -1, selectedEnergy = 0;
    for (unsigned ch = 0; ch < 4; ++ch) {
        double sum, energy;
        channelStats(ch, start, sum, energy);
        const double varianceSum = energy - sum * sum / rate;
        if (varianceSum > best) {
            best = varianceSum;
            out.channel = ch;
            selectedEnergy = energy;
        }
    }
    out.levelDb = 20.f * log10f(float(sqrt(selectedEnergy / rate) / 32768.) + 1.e-12f);
    const unsigned first = rate < capacity - start ? rate : capacity - start;
    int16_t *signal = padded + taps / 2 - 1;
    memcpy(signal, history[out.channel] + start, first * sizeof(int16_t));
    memcpy(signal + first, history[out.channel], (rate - first) * sizeof(int16_t));
    memset(signal + rate, 0, taps / 2 * sizeof(int16_t));
    unsigned position = 0, remainder = 0;
    float peak = 0;
    double energy16 = 0;
    for (unsigned i = 0; i < modelRate; ++i) {
        unsigned phase = (remainder * 64 + modelRate / 2) / modelRate;
        const float y = resample(padded + position, coefficients[phase]);
        window[i] = y;
        energy16 += double(y) * y;
        peak = fmaxf(peak, fabsf(y));
        remainder += rate;
        position += remainder / modelRate;
        remainder %= modelRate;
        if ((i & 255U) == 255U) mannerYield();
    }
    if (energy16 >= modelRate * 1.e-8 && peak > 0) {
        const float scale = 0.95f / peak;
        for (float& value : window) value *= scale;
        double urine, fart;
#ifdef ARDUINO
        out.preprocessUs = micros() - started;
#endif
        const bool extracted = mannerFeatures(window, features);
#ifdef ARDUINO
        out.featuresUs = micros() - started - out.preprocessUs;
#endif
        mannerYield();
        if (extracted && mannerModelScores(features, &urine, &fart)) {
            out.valid = true;
            out.urineLogit = float(urine);
            out.fartLogit = float(fart);
            mannerYield();
            const int16_t *planes[4] = {history[0],history[1],history[2],history[3]};
            const auto location = mannertdoa::locate(planes, capacity, start, rate, useZoneVeto);
            mannerYield();
            out.localized = location.valid && location.reliable;
            out.tdoaConfidence = location.confidence;
            if (out.localized) {
                out.xMeters = location.x;
                out.yMeters = location.y;
                out.inZone = location.inZone ? 1 : 0;
            }
            out.audioUrine = urine >= urineThreshold();
            out.audioFart = fart >= fartThreshold();
            if (out.audioUrine && !location.veto) {
                if (consecutiveUrine < 3) ++consecutiveUrine;
            } else {
                consecutiveUrine = 0;
            }
            out.urine = consecutiveUrine >= 3;
            out.fart = out.audioFart && !location.veto;
            return true;
        }
    }
    consecutiveUrine = 0;
    return true;
}
}
