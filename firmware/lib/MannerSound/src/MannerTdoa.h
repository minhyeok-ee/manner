#pragma once
#include <stdint.h>

// Four simultaneous channels, viewed from the entrance towards the chair.
// J1 (-.5,+.5), J2 (-.5,-.5), J3 (+.5,-.5), J4 (+.5,+.5), in metres.
// Coordinates use the existing assumed source plane z=.45 m. Height is not measured.
namespace mannertdoa {
struct Result {
    bool valid, reliable, insideArray, inZone, veto;
    float x, y, confidence, residualSamples, zoneRatio;
    // Pair order 12,13,14,23,24,34. Positive means the first mic receives later.
    float lagSamples[6];
    uint32_t blockOffset;
};

// Call after the application's SDRAM initialization. Allocates workspace once.
void begin(uint32_t sampleRateHz);
// Cover default (0,.2); square centre (0,0). Zone half-width is .15 m.
void setZoneCenter(float x, float y);
// Each pointer addresses a separate PCM16 circular channel buffer.
// count normally equals the actual one-second sample count. capacity is a power of 2.
// valid describes a conditional plane estimate; reliable also checks plausible
// height variation. If reliable is false, insideArray/inZone are unknown.
// confidence is a signal/geometry quality score, not a calibrated probability.
Result locate(const int16_t *const channels[4], unsigned capacity,
              unsigned start, unsigned count, bool enableZoneVeto = false);
}
