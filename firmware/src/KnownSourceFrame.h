#pragma once
#include <stdint.h>

// File and native Portenta H7 memory representation. Time is on the original
// ADC/command timeline in units of four native frames. The measured acoustic
// paths used by the exporter already include the fixed DMA scheduling delay.
struct KnownSourceFrame {
    int16_t reference;
    int16_t correction;
    int16_t drive;
    int16_t errorCorrection;
};
static_assert(sizeof(KnownSourceFrame) == 8, "KB4 uses packed PCM16 quadruples");
