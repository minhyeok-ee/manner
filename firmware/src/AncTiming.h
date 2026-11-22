#pragma once
#include <stdint.h>

// NDTR counts memory transfers, not physical LRCK edges. Bounded FIFO/bus
// occupancy and sampling jitter can change the observation without changing
// the fixed source -> DAC schedule. Never use observations to re-anchor it.
class AncPhaseGuard {
public:
    enum Result { Accept, HardSlip, SustainedDrift };
    static constexpr unsigned window = 64;
    static constexpr int hardLimit = 8;
    static constexpr int meanLimit = 3;

    Result observe(unsigned observed, unsigned expected, unsigned ringFrames) {
        const unsigned wrapped = (observed + ringFrames - expected) % ringFrames;
        last_ = wrapped > ringFrames / 2 ? int(wrapped) - int(ringFrames) : int(wrapped);
        const unsigned absolute = unsigned(last_ < 0 ? -last_ : last_);
        if (absolute > maxAbs_) maxAbs_ = absolute;
        if (absolute > unsigned(meanLimit)) ++outliers_;
        if (absolute > unsigned(hardLimit)) return HardSlip;
        // Sliding, not disjoint batches: drift straddling a window boundary
        // cannot disappear. The initially zero history delays mean detection
        // by at most 64 blocks; the absolute hard bound applies immediately.
        sum_ -= history_[at_];
        history_[at_] = int16_t(last_);
        sum_ += last_;
        at_ = (at_ + 1U) % window;
        if (sum_ > meanLimit * int(window) || sum_ < -meanLimit * int(window))
            return SustainedDrift;
        return Accept;
    }
    int last() const { return last_; }
    int sum() const { return sum_; }
    unsigned maxAbs() const { return maxAbs_; }
    uint32_t outliers() const { return outliers_; }
private:
    int16_t history_[window] = {};
    unsigned at_ = 0, maxAbs_ = 0;
    int sum_ = 0, last_ = 0;
    uint32_t outliers_ = 0;
};

// Complete stereo frames left until the requested inactive half is reused.
// A zero/reloading NDTR or active-half callback is not a writable buffer.
static inline unsigned ancWritableLead(unsigned half, unsigned txLeft,
                                       unsigned halfSamples) {
    if (!txLeft || txLeft > 2U * halfSamples) return 0;
    const unsigned active = txLeft > halfSamples ? 0U : 1U;
    if (half == active) return 0;
    return (txLeft - (1U - active) * halfSamples) / 2U;
}
