#pragma once

// Input is exactly one second at 16 kHz, peak-normalized to 0.95 as in runtime.py.
// Output is the existing model's 74 base + 52 modulation features.
// Uses one private static workspace. Call from one foreground task, never an IRQ.
bool mannerFeatures(const float *normalized16000, float out126[126]);
