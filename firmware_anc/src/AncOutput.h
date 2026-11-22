#pragma once
#include <stdint.h>
#include <string.h>
#ifdef SOUND_DETECT
#include "CausalResonators.h"
#endif

// Signed, calibrated feedforward coefficients. Tap zero acts on the current
// physical reference. A positive coefficient is positive acoustic-drive polarity.
class AncOutput {
public:
    enum Mode { Idle, Primary, Probe, Run
#ifdef SOUND_DETECT
        , Monitor
#endif
    };
    static constexpr unsigned taps = 64;
    Mode mode = Idle;
    bool configured = false;
    unsigned reference = 0;
    unsigned error = 1;
    unsigned spare = 2;

    void begin(unsigned fs) {
        leaseFrames_ = (fs * 8U) / 10U;
#ifdef SOUND_DETECT
        trialRampFrames_ = fs / 100U; // Approximately 10 ms, in hardware sample time.
        if (!trialRampFrames_) trialRampFrames_ = 1;
#endif
    }
    void changeMode(Mode next) {
        mode = next;
        lease_ = 0;
#ifdef SOUND_DETECT
        monitorLease_ = 0;
        resetTrialGain();
        oscillatorEnabled_ = false;
        frameRequested_ = false;
        oscillator_.reset();
        if (next == Idle) { oscillator_.clear(); oscillatorSelected_ = false; }
        if (next == Run && configured) reference = filterReference_;
#endif
        gain_ = 0;
        index_ = 0;
        memset(history_, 0, sizeof(history_));
        if (next == Idle) configured = false;
        if (next == Probe) {
            random_ = 0x52f6ae39;
            renew();
        }
    }
    bool setFilter(unsigned ref, const int16_t *coeffs) {
#ifdef SOUND_DETECT
        resetTrialGain(); // A new coefficient transaction never inherits trial gain.
        if (oscillatorSelected_) configured = false;
        oscillator_.clear(); oscillatorSelected_ = oscillatorEnabled_ = false;
#endif
        int total = 0;
        for (unsigned j = 0; j < taps; ++j) {
            int c = coeffs[j];
            total += c < 0 ? -c : c;
        }
        if (ref >= 4 || total > 16384) return false;
        memcpy(coeffs_, coeffs, sizeof(coeffs_));
        reference = ref;
#ifdef SOUND_DETECT
        filterReference_ = ref;
#endif
        configured = true;
        return true;
    }
    void setProbe(unsigned ref, unsigned err) {
        reference = ref;
        error = err;
        for (spare = 0; spare == reference || spare == error; ++spare) {}
        changeMode(Probe);
    }
    void renew() { lease_ = leaseFrames_; }
    void mute() { lease_ = 0; }
#ifdef SOUND_DETECT
    // Positive-polarity listening mode only, never part of the calibrated FIR.
    void setMonitor(unsigned ref) {
        reference = ref;
        changeMode(Monitor);
        monitorHeartbeat();
    }
    void monitorHeartbeat() { monitorLease_ = leaseFrames_; }
    void setMonitorGain(int32_t q15) { monitorTargetQ15_ = q15; }
    bool requested() const { return lease_ != 0; }
    bool frameRequested() const { return frameRequested_; }
    bool monitorRequested() const { return mode == Monitor && lease_ && monitorLease_; }
    bool outputEnabled() const {
        return gain_ > 0 && (mode == Probe || (mode == Run && configured &&
            (!oscillatorSelected_ || (oscillatorEnabled_ && oscillator_.ready()))) || mode == Monitor);
    }
    // Only the explicit configured U command can call this from transport.
    // This multiplier is independent of monitor and masker gains.
    bool setTrialGainQ15(int32_t target) {
        if (mode != Run || !configured || target < 32768 || target > 260285 ||
            (oscillatorSelected_ && target != 32768)) return false;
        if (target != trialTargetQ15_) {
            trialTargetQ15_ = target;
            trialRampRemaining_ = trialRampFrames_;
        }
        return true;
    }
    int32_t trialGainQ15() const { return trialGainQ15_; }
    int32_t trialGainTargetQ15() const { return trialTargetQ15_; }
    unsigned firPeak() const { return firRecentPeak_; }
    unsigned firPeakMax() const { return firPeakMax_; }
    bool beginOscillator(unsigned ref, unsigned err, unsigned count, float low, float high) {
        if (mode != Idle || ref >= 4 || err >= 4 || ref == err ||
            !isfinite(low) || !isfinite(high) || low < 20.f || high > 10000.f || low >= high) return false;
        configured = false;
        oscillatorSelected_ = oscillatorEnabled_ = false;
        resetTrialGain();
        oscillatorReference_ = ref; oscillatorError_ = err;
        oscillatorLow_ = low; oscillatorHigh_ = high;
        return oscillator_.beginLoad(count);
    }
    bool setOscillatorRow(unsigned index, const CausalResonators::Row &row) {
        return mode == Idle && oscillator_.setRow(index, row);
    }
    bool commitOscillator() {
        if (mode != Idle || !oscillator_.commit()) return false;
        reference = filterReference_ = oscillatorReference_;
        error = oscillatorError_;
        oscillatorSelected_ = configured = true;
        return true;
    }
    void enableOscillatorForUrine() {
        oscillatorEnabled_ = mode == Run && configured && usesOscillator();
    }
    bool usesOscillator() const { return oscillatorSelected_; }
    bool oscillatorReady() const { return oscillatorSelected_ && oscillator_.ready(); }
    bool oscillatorFault() const { return oscillator_.fault(); }
    unsigned oscillatorCount() const { return oscillator_.count(); }
    unsigned oscillatorReference() const { return oscillatorReference_; }
    unsigned oscillatorError() const { return oscillatorError_; }
    float oscillatorLow() const { return oscillatorLow_; }
    float oscillatorHigh() const { return oscillatorHigh_; }
#endif

    // Substitute the actual bounded DAC command in the reference slot during
    // identification. The physically recorded reference is preserved in spare.
    int16_t process(int16_t channels[4]) {
        if (mode != Run && mode != Probe
#ifdef SOUND_DETECT
            && mode != Monitor
#endif
        ) return 0;
        bool requested = lease_ != 0;
        if (lease_) --lease_;
#ifdef SOUND_DETECT
        if (mode == Monitor) {
            requested = requested && monitorLease_ != 0;
            if (monitorLease_) --monitorLease_;
        }
        frameRequested_ = requested;
#endif
        if (requested && gain_ < 32768) gain_ += 128;
        if (!requested && gain_ > 0) gain_ -= 128;

        int32_t drive = 0;
        if (mode == Probe) {
            random_ ^= random_ << 13;
            random_ ^= random_ >> 17;
            random_ ^= random_ << 5;
            drive = (random_ & 1U) ? 1024 : -1024;
        }
#ifdef SOUND_DETECT
        else if (mode == Monitor) {
            int32_t delta = monitorTargetQ15_ - monitorGainQ15_;
            if (delta > 64) delta = 64;
            if (delta < -64) delta = -64;
            monitorGainQ15_ += delta;
            drive = int32_t((int64_t(channels[reference]) * monitorGainQ15_) / 32768);
        }
#endif
        else {
#ifdef SOUND_DETECT
            if (trialRampRemaining_) {
                trialGainQ15_ += (trialTargetQ15_ - trialGainQ15_) / int32_t(trialRampRemaining_);
                --trialRampRemaining_;
            }
            if (oscillatorSelected_) {
                // Keep causal states warm while the classifier gate is silent.
                const float predicted = oscillator_.process(float(channels[reference]) / 32768.f);
                if (oscillatorEnabled_ && oscillator_.ready() && gain_ && configured)
                    drive = int32_t(predicted * 32768.f);
            } else
#endif
            {
            history_[index_] = channels[reference];
            if (gain_ && configured) {
                int32_t acc = 0;
                for (unsigned j = 0; j < taps; ++j)
                    acc += int32_t(coeffs_[j]) * history_[(index_ - j) & (taps - 1)];
                drive = acc / 32768;
#ifdef SOUND_DETECT
                // Unity reproduces the old integer result exactly. A maximum
                // 7.943x trial multiplier fits comfortably in this int64 product.
                drive = int32_t((int64_t(drive) * trialGainQ15_) / 32768);
#endif
            }
            index_ = (index_ + 1U) & (taps - 1);
            }
        }
        drive = int32_t((int64_t(drive) * gain_) / 32768);
        int32_t limit = 4096;
#ifdef SOUND_DETECT
        if (mode == Monitor) limit = 16384;
#endif
        if (drive > limit) drive = limit;
        if (drive < -limit) drive = -limit;
#ifdef SOUND_DETECT
        if (mode == Run) {
            const unsigned absolute = unsigned(drive < 0 ? -drive : drive);
            if (absolute > firBlockPeak_) firBlockPeak_ = absolute;
            if (absolute > firPeakMax_) firPeakMax_ = absolute;
            if (++firBlockCount_ == 32U) {
                firRecentPeak_ = firBlockPeak_;
                firBlockPeak_ = firBlockCount_ = 0;
            }
        }
#endif
        if (mode == Probe) {
            channels[spare] = channels[reference];
            channels[reference] = int16_t(drive);
        }
        return int16_t(drive);
    }
private:
    uint32_t leaseFrames_ = 0, lease_ = 0, random_ = 1;
    int gain_ = 0;
#ifdef SOUND_DETECT
    CausalResonators oscillator_;
    bool oscillatorSelected_ = false, oscillatorEnabled_ = false, frameRequested_ = false;
    unsigned oscillatorReference_ = 0, oscillatorError_ = 1;
    float oscillatorLow_ = 150.f, oscillatorHigh_ = 3000.f;
    void resetTrialGain() {
        trialGainQ15_ = trialTargetQ15_ = 32768;
        trialRampRemaining_ = 0;
        firRecentPeak_ = firPeakMax_ = 0;
        firBlockPeak_ = firBlockCount_ = 0;
    }
    volatile int32_t trialGainQ15_ = 32768, trialTargetQ15_ = 32768;
    unsigned trialRampFrames_ = 520, trialRampRemaining_ = 0;
    volatile unsigned firRecentPeak_ = 0, firPeakMax_ = 0;
    unsigned firBlockPeak_ = 0, firBlockCount_ = 0;
    uint32_t monitorLease_ = 0;
    unsigned filterReference_ = 0;
    int32_t monitorGainQ15_ = 46286; // +3 dB; only explicit Monitor mode uses it.
    int32_t monitorTargetQ15_ = 46286;
#endif
    unsigned index_ = 0;
    int16_t coeffs_[taps] = {}, history_[taps] = {};
};
