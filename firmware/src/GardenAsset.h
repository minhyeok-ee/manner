#pragma once
#include <cstdint>

// Four-bit predictive encoding of the tested +3 dB garden clip. The predictor
// and 256-sample block scales reduce flash use without needing external storage.
namespace gardenasset {
#include "GardenClip.inc"

class Decoder {
public:
    void reset() {
        position_ = 0;
        for (auto &value : history_) value = 0;
    }

    int16_t next() {
        if (position_ == count) return 0;
        const unsigned i = position_++;
        const unsigned code = (encoded[i / 2] >> (4 * (i & 1U))) & 15U;
        int32_t predicted = 0;
        for (unsigned k = 0; k < 4; ++k) predicted += coefficients[k] * history_[k];
        predicted = (predicted + 2048) >> 12;
        const int32_t delta = (centers[code & 7U] * scales[i / 256] + 2048) >> 12;
        const int32_t sample = predicted + ((code & 8U) ? -delta : delta);
        for (unsigned k = 3; k > 0; --k) history_[k] = history_[k-1];
        history_[0] = static_cast<int16_t>(sample > 4096 ? 4096 : sample < -4096 ? -4096 : sample);
        return history_[0];
    }

private:
    unsigned position_ = 0;
    int16_t history_[4] = {};
};
}
