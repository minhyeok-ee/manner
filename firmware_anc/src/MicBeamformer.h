#pragma once

#include <stdint.h>

// PCM16 in ADC slot order. Channel 0 is the time reference.
class MicBeamformer {
 public:
  void begin(uint32_t sampleRateHz, float distanceToCh2M, float distanceToCh3M,
             float distanceToCh4M);
  int16_t processFrame(const int16_t channels[4]);
  // Output refers to J1 time n-lookaheadFrames(). The live monitor uses the
  // latest steering; its only DSP delay is the maximum possible arrival lag.
#ifdef MIC_LIVE_MONITOR
  uint16_t lookaheadFrames() const { return maxLag_; }
#else
  uint16_t lookaheadFrames() const { return analysisLead_ + maxLag_; }
#endif
  // Positive means this microphone received the signal after channel 0.
  int lagSamples(unsigned channel) const { return channel < 4 ? lag_[channel] : 0; }

 private:
  static constexpr int kChannels = 4;
  static constexpr int kLagCap = 256;
  static constexpr int kWindow = 384;
  static constexpr int kHistory = 12288;
  static constexpr int kFadeFrames = 64;

  void updateEstimate(int16_t reference);
  float correlation(int channel, int lag) const;
  void selectLag();

  int radius_[kChannels] = {};
  int maxLag_ = 0;
  int analysisLead_ = 0;
  int lag_[kChannels] = {};
  int oldLag_[kChannels] = {};
  int fadeLeft_[kChannels] = {};
  int16_t history_[kChannels][kHistory] = {};
  int writeIndex_ = 0;

  int32_t micDcQ8_ = 0;
  bool dcInitialized_ = false;
  int waitFrames_ = -1;
  int referenceStart_ = 0;
  int16_t reference_[kWindow] = {};
  int32_t refSum_ = 0;
  float refVariance_ = 0.0f;
  int scanChannel_ = 0;    // 0 while collecting, 1..3 during the search
  int scanLag_ = 0;
  unsigned scanCountdown_ = 0;
  float scores_[2 * kLagCap + 1] = {};
};
