#pragma once
#include "J4Calibration.h"
#include <algorithm>

// H7 command and microphone are timestamped on the same ADC clock.
// When push() consumes mic frame 4*k, sample() has committed drive only
// through frame 4*k-1. Lag 1 is the most recent complete four-frame group.
class J4Feedback {
public:
    void reset() {
        std::fill(history_, history_ + 2 * j4cal::tapEnd, 0.f);
        for (auto &section : state_) section[0] = section[1] = 0.f;
        head_ = 0;
        sum_ = count_ = 0;
    }
    void record(int16_t drive, uint32_t frame) {
        sum_ += drive;
        ++count_;
        if (frame & 3U) return;
        head_ = head_ == 0 ? j4cal::tapEnd - 1 : head_ - 1;
        history_[head_] = history_[head_ + j4cal::tapEnd] = float(sum_) / count_;
        sum_ = count_ = 0;
    }
    float extract(float observed) {
        const float *past = history_ + head_ + j4cal::firstTap - 1;
        const unsigned n = j4cal::tapEnd - j4cal::firstTap;
        // Four independent accumulators keep the 13 kHz audio interrupt bounded.
        static_assert(n % 4 == 0, "unroll requires a multiple of four taps");
        float a = 0, b = 0, c = 0, d = 0;
        for (unsigned i = 0; i < n; i += 4) {
            a += past[i] * j4cal::taps[i];
            b += past[i+1] * j4cal::taps[i+1];
            c += past[i+2] * j4cal::taps[i+2];
            d += past[i+3] * j4cal::taps[i+3];
        }
        float x = observed - ((a + b) + (c + d));
        for (unsigned i = 0; i < 2; ++i) {
            const float *s = j4cal::sos[i];
            const float y = s[0] * x + state_[i][0];
            state_[i][0] = s[1] * x + state_[i][1] - s[3] * y;
            state_[i][1] = s[2] * x - s[4] * y;
            x = y;
        }
        return x;
    }
private:
    float history_[2 * j4cal::tapEnd]{};
    float state_[2][2]{};
    unsigned head_ = 0;
    int sum_ = 0, count_ = 0;
};
