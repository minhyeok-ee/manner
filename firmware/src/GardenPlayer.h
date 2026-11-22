#pragma once
#include <stdint.h>
#include "GardenAsset.h"

// start/stop are called with the audio DMA interrupt disabled. Only the
// audio interrupt advances the decoder. The last sample fades back to zero.
class GardenPlayer {
public:
    void start() {
        decoder_.reset();
        left_ = decoder_.next();
        right_ = decoder_.next();
        frame_ = 0;
        peak_ = 0;
        ++triggers_;
        playing_ = true;
    }
    void stop() { playing_ = false; }
    bool playing() const { return playing_; }
    unsigned triggers() const { return triggers_; }
    unsigned frames() const { return frame_; }
    unsigned peak() const { return peak_; }
    bool cleanBlock(uint32_t firstFrame) const {
        return !playing_ && int32_t(firstFrame - firstCleanFrame_) >= 0;
    }
    int16_t sample(uint32_t dacFrame, uint32_t rate) {
        if (!playing_) return 0;
        const int fraction = frame_ & 3U;
        const int value = ((4 - fraction) * left_ + fraction * right_) / 4;
        const unsigned magnitude = value < 0 ? -value : value;
        if (magnitude > peak_) peak_ = magnitude;
        if (++frame_ == 4U * gardenasset::count) {
            firstCleanFrame_ = dacFrame + 1U + rate / 4U;
            playing_ = false;
        } else if (fraction == 3) {
            left_ = right_;
            right_ = decoder_.next();
        }
        return int16_t(value);
    }
private:
    gardenasset::Decoder decoder_;
    int left_ = 0, right_ = 0;
    unsigned triggers_ = 0;
    volatile unsigned frame_ = 0, peak_ = 0;
    volatile uint32_t firstCleanFrame_ = 0;
    volatile bool playing_ = false;
};
