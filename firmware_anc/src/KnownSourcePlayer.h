#pragma once
#include "KnownSourceFrame.h"
#include "KnownSourceSync.h"
#include "KnownSourceAdapt.h"
#include <algorithm>
#include <math.h>
#include <stdint.h>

class KnownSourcePlayer {
public:
    bool prepare(const KnownSourceFrame *frames, unsigned count, unsigned fs, bool quiet, bool adaptive) {
        if (count < 2 || !frames || !sync_.configure(frames, count, fs)) return false;
        frames_ = frames;
        count_ = count;
        quiet_ = quiet;
        adaptive_ = adaptive;
        return true;
    }
    bool setupAdaptive(void *storage, size_t bytes) {
        return !adaptive_ || adapt_.setup(frames_, count_, storage, bytes);
    }
    // Only touched from foreground when playback and its IRQ hooks are disabled.
    void reset(bool bandSpill = false, bool halfOutput = false, unsigned abPass = 0) {
        sync_.reset(bandSpill);
        halfOutput_ = halfOutput;
        abPass_ = abPass;
        lastValue_ = 0;
        lastSample_ = 0;
        gain_ = peak_ = peakMax_ = blockPeak_ = 0;
        gate_ = false;
        locked_ = false;
        index_ = -1.f;
        drivenFrames_ = 0;
    }
    void push(int16_t input, int16_t error, uint32_t adcFrame) {
        float position = -1.f;
        const bool locked = sync_.position(adcFrame, position);
        const bool adjusted = adaptive_ && adapt_.ready();
        float spill = 0;
        if (!sync_.bandSpill() && adjusted && locked && !(adcFrame & 3U)) {
            const unsigned i = unsigned(position);
            const float a = adapt_.correctionAt(i);
            spill = a + (position - float(i)) * (float(adapt_.correctionAt(i+1)) - a);
        }
        sync_.push(input, adcFrame, quiet_ ? 0 : gain_, adjusted, spill);
        if (adaptive_) adapt_.observe(adcFrame, locked, position, error);
    }
    void update(uint32_t newestFrame) {
        sync_.update(newestFrame);
        if (adaptive_) adapt_.advance();
    }
    int16_t sample(uint32_t frame) {
        float position = 0;
        locked_ = sync_.position(frame, position) && isfinite(position) &&
                  position >= 0 && position < float(count_ - 1);
        index_ = locked_ ? position : -1.f;
        const float envelope = abPass_ ? crossoverEnvelope(index_) : 1.f;
        gate_ = locked_ && (!adaptive_ || adapt_.ready()) && envelope > 0.f;
        if (gate_) {
            const unsigned i = unsigned(position);
            const float frac = position - float(i);
            const float a = adaptive_ ? adapt_.driveAt(i) : frames_[i].drive;
            const float b = adaptive_ ? adapt_.driveAt(i+1) : frames_[i+1].drive;
            lastValue_ = a + frac * (b-a);
            if (gain_ < 32768) gain_ += 256;
        } else {
            // No stored source progression during lock loss. Fade the final
            // sample for at most 2.5 ms, then remain silent until reacquired.
            if (gain_) gain_ -= 256;
        }
        int output = quiet_ ? 0 : int(lrintf(lastValue_ * (gain_ * (1.f / 32768.f))));
        if (output > 4096) output = 4096;
        if (output < -4096) output = -4096;
        // Scale the final bounded DAC command so the J4 path, trace and DAC agree.
        if (halfOutput_) output /= 2;
        if (abPass_) output = int(lrintf(float(output) * envelope));
        lastSample_ = int16_t(output);
        sync_.recordDrive(lastSample_, frame);
        unsigned magnitude = unsigned(output < 0 ? -output : output);
        if (magnitude > blockPeak_) blockPeak_ = magnitude;
        if (magnitude > peakMax_) peakMax_ = magnitude;
        if (output) ++drivenFrames_;
        if ((frame & 31) == 31) { peak_ = blockPeak_; blockPeak_ = 0; }
        return lastSample_;
    }
    bool bandSpill() const { return sync_.bandSpill(); }
    unsigned outputPercent() const { return halfOutput_ ? 50U : 100U; }
    unsigned abPass() const { return abPass_; }
    bool gate() const { return gate_; }
    bool locked() const { return locked_; }
    bool fitReady() const { return !adaptive_ || adapt_.ready(); }
    unsigned fitStage() const { return adaptive_ ? adapt_.stage() : 0; }
    unsigned fitSamples() const { return adaptive_ ? adapt_.collected() : 0; }
    float fitQualityDb() const { return adaptive_ ? adapt_.qualityDb() : 0.f; }
    bool driving() const { return !quiet_ && gain_ > 0 && (!abPass_ || gate_); }
    unsigned peak() const { return peak_; }
    unsigned peakMax() const { return peakMax_; }
    uint32_t drivenFrames() const { return drivenFrames_; }
    float sourceIndex() const { return index_; }
    float confidence() const { return sync_.confidence(); }
    float ratePpm() const { return sync_.ratePpm(); }
private:
    float crossoverEnvelope(float index) const {
        // This exact B profile uses a 52083 Hz ADC and a quarter-rate source bank.
        // Taper inside the selected source interval. Outside it the DAC is exactly zero.
        constexpr float rate = 52083.f / 4.f, width = 2.f * rate;
        if (index < 6.f * rate || index >= 14.f * rate) return 0.f;
        const float elapsed = index - 6.f * rate;
        const unsigned bin = unsigned(elapsed / width);
        if ((bin & 1U) != abPass_ - 1U) return 0.f;
        const float within = elapsed - float(bin) * width;
        const float edge = std::min(within, width - within);
        return std::min(1.f, edge / (.010f * rate));
    }
    KnownSourceSync sync_;
    KnownSourceAdapt adapt_;
    const KnownSourceFrame *frames_ = nullptr;
    unsigned count_ = 0;
    bool quiet_ = false, adaptive_ = false, halfOutput_ = false;
    unsigned abPass_ = 0;
    float lastValue_ = 0;
    int16_t lastSample_ = 0;
    uint16_t gain_ = 0;
    unsigned blockPeak_ = 0;
    volatile unsigned peak_ = 0, peakMax_ = 0;
    volatile uint32_t drivenFrames_ = 0;
    volatile float index_ = -1.f;
    volatile bool gate_ = false, locked_ = false;
};
