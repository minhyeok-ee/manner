#include "MicBeamformer.h"

#include <math.h>
#include <string.h>

namespace {
constexpr float kSoundSpeed = 343.0f;   // m/s near room temperature
constexpr int kMinRms = 24;             // signed PCM16 counts, after centering
constexpr int kTriggerAmplitude = 48;   // reference excursion from its DC level
constexpr int kPretrigger = 96;
constexpr float kMinCorrelation = 0.55f;
constexpr float kPeakMargin = 0.06f;
constexpr int kScanStride = 6;
}

void MicBeamformer::begin(uint32_t sampleRateHz, float distanceToCh2M,
                          float distanceToCh3M, float distanceToCh4M) {
  const float distances[] = {0.0f, distanceToCh2M, distanceToCh3M, distanceToCh4M};
  maxLag_ = 0;
  int candidates = 0;
  for (int ch = 0; ch < kChannels; ++ch) {
    const float lag = fmaxf(0.0f, distances[ch]) * sampleRateHz / kSoundSpeed;
    radius_[ch] = static_cast<int>(ceilf(fminf(lag, kLagCap)));
    if (radius_[ch] > maxLag_) maxLag_ = radius_[ch];
    lag_[ch] = 0;
    oldLag_[ch] = 0;
    fadeLeft_[ch] = 0;
    if (ch != 0) candidates += 2 * radius_[ch] + 1;
  }
  // Space for the reference window, all lag scores, and the mixing crossfade.
  // A fixed part of the user's one-second delay backs this look-ahead.
  analysisLead_ = kWindow + candidates * kScanStride + kFadeFrames;
  const int preferredLead = int(fminf(float(sampleRateHz) * 0.18f, kHistory - 2 * maxLag_ - 1));
  if (preferredLead > analysisLead_) analysisLead_ = preferredLead;
  static_assert(kWindow + 3 * (2 * kLagCap + 1) * kScanStride +
                kFadeFrames + 2 * kLagCap < kHistory, "Audio history too short");
  memset(history_, 0, sizeof(history_));
  writeIndex_ = 0;
  dcInitialized_ = false;
  waitFrames_ = -1;
  scanChannel_ = 0;
}

float MicBeamformer::correlation(int channel, int lag) const {
  int32_t sum = 0;
  int64_t squares = 0;
  int64_t cross = 0;
  int pos = referenceStart_ + lag;
  if (pos < 0) pos += kHistory;
  if (pos >= kHistory) pos -= kHistory;
  // Each candidate visits at most two contiguous spans of the channel ring.
  for (int done = 0; done < kWindow;) {
    int count = kWindow - done;
    if (count > kHistory - pos) count = kHistory - pos;
    const int16_t *other = &history_[channel][pos];
    for (int i = 0; i < count; ++i) {
      const int32_t sample = other[i];
      sum += sample;
      squares += sample * sample;
      cross += sample * reference_[done + i];
    }
    done += count;
    pos = 0;
  }
  // Use integer centering before converting to float to retain precision
  // even for microphones with different DC offsets.
  const int64_t variance = squares * kWindow - int64_t(sum) * sum;
  if (variance < int64_t(kWindow * kMinRms) * (kWindow * kMinRms)) return -1.0f;
  const int64_t covariance = cross * kWindow - int64_t(refSum_) * sum;
  return float(covariance) / sqrtf(refVariance_ * float(variance));
}

void MicBeamformer::selectLag() {
  const int radius = radius_[scanChannel_];
  const int count = 2 * radius + 1;
  int best = 0;
  for (int i = 1; i < count; ++i) {
    if (scores_[i] > scores_[best]) best = i;
  }
  if (scores_[best] < kMinCorrelation) return;

  // Reject ambiguous periodic signals. Count distinct competing maxima,
  // allowing the shoulders of a single broad peak from voiced speech.
  for (int i = 0; i < count; ++i) {
    if (i >= best - 2 && i <= best + 2) continue;
    const bool leftPeak = i == 0 || scores_[i] >= scores_[i - 1];
    const bool rightPeak = i + 1 == count || scores_[i] >= scores_[i + 1];
    if (leftPeak && rightPeak && scores_[i] >= scores_[best] - kPeakMargin) return;
  }
  const int newLag = best - radius;
  if (lag_[scanChannel_] != newLag) {
    oldLag_[scanChannel_] = lag_[scanChannel_];
    lag_[scanChannel_] = newLag;
    fadeLeft_[scanChannel_] = kFadeFrames;
  }
}

void MicBeamformer::updateEstimate(int16_t reference) {
  if (!dcInitialized_) {
    micDcQ8_ = int32_t(reference) * 256;
    dcInitialized_ = true;
  }
  const int excursion = reference - micDcQ8_ / 256;
  micDcQ8_ += excursion;
  if (scanChannel_ == 0 && waitFrames_ < 0) {
    if (excursion < kTriggerAmplitude && excursion > -kTriggerAmplitude) return;
    // Anchor the window on sound instead of sampling fixed wall-clock windows.
    // Earlier arrivals on other channels are already present in history.
    referenceStart_ = writeIndex_ - kPretrigger;
    if (referenceStart_ < 0) referenceStart_ += kHistory;
    waitFrames_ = kWindow - 1 - kPretrigger + maxLag_;
    return;
  }
  if (scanChannel_ == 0) {
    if (--waitFrames_ > 0) return;
    waitFrames_ = -1;
    int pos = referenceStart_;
    refSum_ = 0;
    int64_t squares = 0;
    for (int i = 0; i < kWindow; ++i) {
      const int32_t x = history_[0][pos];
      reference_[i] = int16_t(x);
      refSum_ += x;
      squares += x * x;
      if (++pos == kHistory) pos = 0;
    }
    refVariance_ = float(squares * kWindow - int64_t(refSum_) * refSum_);
    if (refVariance_ >= float(kWindow * kMinRms) * (kWindow * kMinRms)) {
      scanChannel_ = 1;
      scanLag_ = -radius_[1];
      scanCountdown_ = 0;
    }
    return;
  }

  // Interleave individual candidate calculations with audio frames so a
  // complete TDOA search never blocks one DMA transfer.
  if (scanCountdown_ != 0) {
    --scanCountdown_;
    return;
  }
  scanCountdown_ = kScanStride - 1;
  scores_[scanLag_ + radius_[scanChannel_]] = correlation(scanChannel_, scanLag_);
  if (++scanLag_ <= radius_[scanChannel_]) return;
  selectLag();
  if (++scanChannel_ < kChannels) {
    scanLag_ = -radius_[scanChannel_];
  } else {
    scanChannel_ = 0;
  }
}

int16_t MicBeamformer::processFrame(const int16_t channels[4]) {
  for (int ch = 0; ch < kChannels; ++ch) history_[ch][writeIndex_] = channels[ch];
  updateEstimate(channels[0]);
  const int refPos = writeIndex_ - lookaheadFrames();
  int32_t sum = 0;
  for (int ch = 0; ch < kChannels; ++ch) {
    // For a late microphone, read a more recent sample of its own channel.
    int pos = refPos + lag_[ch];
    if (pos < 0) pos += kHistory;
    const int32_t sample = history_[ch][pos];
    if (fadeLeft_[ch] == 0) {
      sum += sample * kFadeFrames;
    } else {
      int oldPos = refPos + oldLag_[ch];
      if (oldPos < 0) oldPos += kHistory;
      sum += history_[ch][oldPos] * fadeLeft_[ch] + sample * (kFadeFrames - fadeLeft_[ch]);
      --fadeLeft_[ch];
    }
  }
  if (++writeIndex_ == kHistory) writeIndex_ = 0;
  return static_cast<int16_t>(sum / (kChannels * kFadeFrames));
}
