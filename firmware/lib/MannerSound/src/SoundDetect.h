#pragma once
#include <stdint.h>

namespace sounddetect {
struct Result {
    bool valid, urine, fart;
    float urineLogit, fartLogit, levelDb;
    uint8_t channel;  // Zero-based J1..J4.
    uint32_t endFrame;
    uint32_t preprocessUs, featuresUs;
    bool localized, audioUrine, audioFart;
    int8_t inZone;  // -1: uncertain, 0: outside, 1: inside the cover region.
    float xMeters, yMeters, tdoaConfidence;
};
void begin(uint32_t captureHz);
bool ready();
void setZoneVeto(bool enabled);
void setZoneTarget(bool center);
// Decision thresholds only; model coefficients and returned logits are unchanged.
// Playback is the boot default. A change resets windows and temporal gates.
void setPlaybackProfile(bool enabled);
bool playbackProfile();
double urineThreshold();
double fartThreshold();
void reset();
void push(const int16_t channels[4], uint32_t frameIndex);
bool poll(Result& result);
}
