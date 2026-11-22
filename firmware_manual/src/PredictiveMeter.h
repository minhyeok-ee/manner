#pragma once
#include <stdint.h>
#include <math.h>

// CPU-only meter. ADC sample windows are paired with nominal DAC commands
// scheduled delay frames earlier, not with delayed USB arrival times.
class PredictiveMeter {
public:
    struct Result {
        uint32_t end, count, gateCount, driveCount;
        float refPower, errorPower, refWidePower, errorWidePower;
        unsigned peak;
    };
    bool configure(unsigned fs, unsigned delay, unsigned ref, unsigned error, float low, float high) {
        enabled_ = false;
        if (!fs || !delay || delay >= historySize || ref >= 4 || error >= 4 || ref == error ||
            !isfinite(low) || !isfinite(high) || low < 20 || high >= .45f * fs || low >= high) return false;
        rate_ = fs; delay_ = delay; reference_ = ref; error_ = error;
        low_ = low; high_ = high;
        sameBands_ = low == 150.f && high == 3000.f;
        for (unsigned ch = 0; ch < 2; ++ch) {
            design(hp_[ch][0], true, low); design(lp_[ch][0], false, high);
            design(hp_[ch][1], true, 150.); design(lp_[ch][1], false, 3000.);
        }
        reset(); enabled_ = true;
        return true;
    }
    void reset() {
        for (unsigned ch = 0; ch < 2; ++ch) for (unsigned band = 0; band < 2; ++band) {
            hp_[ch][band].z1 = hp_[ch][band].z2 = lp_[ch][band].z1 = lp_[ch][band].z2 = 0;
        }
        for (unsigned i = 0; i < historySize; ++i) { driveHistory_[i] = 0; gateHistory_[i] = false; }
        result_ = {};
        read_ = write_ = dropped_ = 0;
        warmup_ = (rate_ + 10U) / 20U;
        blockFrames_ = (rate_ + 2U) / 4U;
    }
    void disable() { enabled_ = false; }
    void start() { reset(); enabled_ = rate_ != 0; }
    bool enabled() const { return enabled_; }
    void observe(const int16_t channels[4], uint32_t sourceFrame) {
        if (!enabled_) return;
        float values[2][2];
        const float input[2] = {float(channels[reference_]), float(channels[error_])};
        for (unsigned ch = 0; ch < 2; ++ch) {
            values[ch][0] = step(lp_[ch][0], step(hp_[ch][0], input[ch]));
            values[ch][1] = sameBands_ ? values[ch][0] : step(lp_[ch][1], step(hp_[ch][1], input[ch]));
        }
        if (warmup_) { --warmup_; return; }
        result_.refPower += values[0][0] * values[0][0];
        result_.errorPower += values[1][0] * values[1][0];
        result_.refWidePower += values[0][1] * values[0][1];
        result_.errorWidePower += values[1][1] * values[1][1];
        const unsigned slot = sourceFrame & (historySize - 1);
        const int value = driveHistory_[slot];
        const unsigned absolute = unsigned(value < 0 ? -value : value);
        result_.gateCount += gateHistory_[slot] ? 1U : 0U;
        result_.driveCount += value != 0 ? 1U : 0U;
        if (absolute > result_.peak) result_.peak = absolute;
        if (++result_.count == blockFrames_) {
            result_.end = sourceFrame + 1;
            if (write_ - read_ < queueSize) {
                queue_[write_ % queueSize] = result_;
                barrier(); ++write_;
            } else ++dropped_;
            result_ = {};
        }
    }
    void emitted(int16_t actualCommand, bool requestedGate, uint32_t sourceFrame) {
        if (!enabled_) return;
        const unsigned slot = (sourceFrame + delay_) & (historySize - 1);
        driveHistory_[slot] = actualCommand;
        gateHistory_[slot] = requestedGate;
    }
    bool pop(Result &result) {
        if (read_ == write_) return false;
        barrier(); result = queue_[read_ % queueSize];
        barrier(); ++read_; return true;
    }
    unsigned reference() const { return reference_; }
    unsigned error() const { return error_; }
    float low() const { return low_; }
    float high() const { return high_; }
    uint32_t dropped() const { return dropped_; }
private:
    static constexpr unsigned historySize = 128, queueSize = 8;
    struct Biquad { float b0, b1, b2, a1, a2, z1 = 0, z2 = 0; };
    void design(Biquad &q, bool highpass, double frequency) {
        const double w = 6.2831853071795864769 * frequency / rate_;
        const double c = cos(w), alpha = sin(w) / 1.4142135623730950488;
        const double den = 1. + alpha;
        q.b0 = float((1. + (highpass ? c : -c)) * .5 / den);
        q.b1 = highpass ? -2.f * q.b0 : 2.f * q.b0;
        q.b2 = q.b0; q.a1 = float(-2. * c / den); q.a2 = float((1. - alpha) / den);
    }
    static float step(Biquad &q, float x) {
        const float y = q.b0 * x + q.z1;
        q.z1 = q.b1 * x - q.a1 * y + q.z2; q.z2 = q.b2 * x - q.a2 * y;
        return y;
    }
    static void barrier() {
#if defined(__arm__) || defined(__thumb__)
        __asm volatile("dmb" ::: "memory");
#else
        __asm volatile("" ::: "memory");
#endif
    }
    Biquad hp_[2][2] = {}, lp_[2][2] = {};
    unsigned rate_ = 0, delay_ = 96, reference_ = 0, error_ = 1, warmup_ = 0, blockFrames_ = 0;
    float low_ = 150, high_ = 3000;
    bool sameBands_ = true;
    volatile bool enabled_ = false;
    int16_t driveHistory_[historySize] = {};
    bool gateHistory_[historySize] = {};
    Result result_ = {}, queue_[queueSize] = {};
    volatile uint32_t read_ = 0, write_ = 0, dropped_ = 0;
};
