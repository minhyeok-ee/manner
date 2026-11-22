#pragma once

#include <stddef.h>
#include <stdint.h>
#include "MicBeamformer.h"

// Single-threaded audio history for the H7 capture / speaker polling loop.
class MicReplay {
 public:
  void begin(uint32_t sampleRateHz) {
    sampleRate_ = sampleRateHz;
    writePosition_ = 0;
    validFrames_ = 0;
    resetBeamformer();
  }

  void push(const int16_t channels[4]) {
    mono_[writePosition_ % kCapacity] = beamformer_.processFrame(channels);
    ++writePosition_;
    if (validFrames_ < kCapacity) ++validFrames_;
  }

  void skip(uint32_t missedFrames) {
    if (!missedFrames) return;
#ifdef MIC_LIVE_MONITOR
    // One or two late DMA callbacks should cost only their missing input.
    // Keep already mixed audio and the learned arrival times on the timeline.
    if (missedFrames <= 512U) {
      const int16_t silence[4] = {};
      for (uint32_t i = 0; i < missedFrames; ++i) push(silence);
      return;
    }
#endif
    writePosition_ += missedFrames;
    validFrames_ = 0;
    resetBeamformer();
  }

  // The stored value for capture frame n represents CH1 at n - lookahead.
  // To emit CH1 time t, request its feed index t + lookahead.
  // Unavailable history produces silence on both speaker channels.
  void render(int16_t *stereo, size_t frames, uint32_t firstMonoFrame) const {
    for (size_t i = 0; i < frames; ++i, ++firstMonoFrame) {
      const uint32_t age = writePosition_ - firstMonoFrame;
      const int16_t value = (age != 0 && age <= validFrames_)
                          ? mono_[firstMonoFrame % kCapacity] : 0;
      stereo[2 * i] = value;
      stereo[2 * i + 1] = value;
    }
  }

  uint32_t writePosition() const { return writePosition_; }  // Next capture frame.
  uint16_t lookaheadFrames() const { return beamformer_.lookaheadFrames(); }

 private:
  void resetBeamformer() {
    // Distances from J1 to J2, J3, J4 in the project's 1 m square microphone array.
    beamformer_.begin(sampleRate_, 1.0f, 1.41421356f, 1.0f);
  }

#ifdef MIC_LIVE_MONITOR
  static constexpr uint32_t kCapacity = 2048;  // DMA scheduling history for live playback.
#else
  static constexpr uint32_t kCapacity = 65536;
#endif
  uint32_t sampleRate_ = 0;
  uint32_t writePosition_ = 0;
  uint32_t validFrames_ = 0;
  MicBeamformer beamformer_;
  int16_t mono_[kCapacity];
};
