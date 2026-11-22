#pragma once
#include <stdint.h>
#include <math.h>

// Bounded, finite masking burst. This is generated sound, not anti-noise.
// Shape matches the project's masker: 800 Hz low-passed white noise, followed
// by a 160 Hz high-pass and 4500 Hz low-pass. All design/normalization is startup
// work. process() does no allocation, USB, trigonometry, or logarithms.
class HybridMasker {
public:
    void begin(unsigned rate) {
        rate_ = rate;
        rampStep_ = (32768U + rate / 100U - 1U) / (rate / 100U); // ~10 ms
        pinkK_ = 1.f - expf(-6.28318530718f * 800.f / rate);
        design(hp_, true, 160.f);
        design(lp_, false, 4500.f);
        for (unsigned i = 0; i < 2000; ++i) noise();
        double power = 0;
        for (unsigned i = 0; i < 16000; ++i) { const float x = noise(); power += double(x) * x; }
        norm_ = 512.f / sqrtf(float(power / 16000.)); // Base = 512 PCM RMS (-36.1 dBFS).
        setGainDb(3.f);
        scale_ = targetScale_;
        toneOnFrames_ = rate / 4U;
        toneGapFrames_ = rate * 3U / 20U;
        toneRampFrames_ = rate / 200U;
        if (!toneRampFrames_) toneRampFrames_ = 1;
        toneStep_[0] = uint32_t((uint64_t(660) << 32) / rate);
        toneStep_[1] = uint32_t((uint64_t(880) << 32) / rate);
        for (unsigned i = 0; i < 256; ++i)
            toneTable_[i] = int16_t(lroundf(3200.f * sinf(6.28318530718f * i / 256.f)));
    }
    void setGainDb(float db) { targetScale_ = norm_ * powf(10.f, db / 20.f); }
    // No automatic or manual request can extend an in-progress burst.
    bool trigger() {
        if (remaining_ || envelope_ || toneRemaining_) return false;
        remaining_ = (rate_ * 8U) / 10U;
        return true;
    }
    // Explicit speaker test only: two 250 ms tones with a 150 ms silent gap.
    // Peak 3200 PCM matches the previously working PortentaSpeakerTest sketch.
    bool beep() {
        if (remaining_ || envelope_ || toneRemaining_) return false;
        toneRemaining_ = 2U * toneOnFrames_ + toneGapFrames_;
        tonePhase_ = 0;
        return true;
    }
    void stop(uint32_t dacFrame) {
        if (remaining_ || envelope_ || toneRemaining_) lastStopFrame_ = dacFrame;
        remaining_ = 0;
        toneRemaining_ = 0;
        envelope_ = 0;
        lastMaskSample_ = 0;
    }
    bool requested() const { return remaining_ != 0; }
    bool audible() const { return envelope_ != 0 || toneRemaining_ != 0; }
    bool toneRequested() const { return toneRemaining_ != 0; }
    uint32_t toneFrames() const { return toneFrames_; }
    uint32_t lastStopFrame() const { return lastStopFrame_; }
    uint32_t emittedFrames() const { return emittedFrames_; }
    unsigned peakMax() const { return peakMax_; }
    int16_t maskSample() const { return lastMaskSample_; }

    // sourceFrame+delay identifies when this command reaches the DAC. During
    // ramps the previous ANC and new mask cross-fade; mask has full priority
    // once the attack completes. Inactive processing is bit-identical pass-through.
    int16_t process(int16_t anc, uint32_t dacFrame) {
        if (toneRemaining_) return toneSample(anc, dacFrame);
        const bool wanted = remaining_ != 0;
        if (wanted) --remaining_;
        const unsigned oldEnvelope = envelope_;
        if (wanted) {
            const unsigned next = oldEnvelope + rampStep_;
            envelope_ = next > 32768U ? 32768U : next;
        } else {
            envelope_ = oldEnvelope > rampStep_ ? oldEnvelope - rampStep_ : 0;
        }
        if (!envelope_) {
            if (oldEnvelope) lastStopFrame_ = dacFrame;
            lastMaskSample_ = 0;
            return anc;
        }
        // Smooth gain changes as well as onset/offset; ~10 ms time constant.
        scale_ += (targetScale_ - scale_) * gainSlew_;
        float x = noise() * scale_;
        if (x > 4096.f) x = 4096.f;
        if (x < -4096.f) x = -4096.f;
        const int32_t mask = (int32_t(x) * int32_t(envelope_)) / 32768;
        lastMaskSample_ = int16_t(mask);
        const unsigned peak = unsigned(mask < 0 ? -mask : mask);
        if (peak > peakMax_) peakMax_ = peak;
        ++emittedFrames_;
        return int16_t(mask + (int32_t(anc) * int32_t(32768U - envelope_)) / 32768);
    }
private:
    unsigned toneEnvelope(unsigned at, unsigned length) const {
        unsigned ramp = at + 1U;
        if (length - at < ramp) ramp = length - at;
        if (ramp >= toneRampFrames_) return 32768U;
        return ramp * 32768U / toneRampFrames_;
    }
    int16_t toneSample(int16_t anc, uint32_t dacFrame) {
        const unsigned total = 2U * toneOnFrames_ + toneGapFrames_;
        const unsigned at = total - toneRemaining_;
        const unsigned second = toneOnFrames_ + toneGapFrames_;
        int32_t sample = 0;
        if (at < toneOnFrames_ || at >= second) {
            const unsigned local = at < toneOnFrames_ ? at : at - second;
            if (!local) tonePhase_ = 0;
            const unsigned index = tonePhase_ >> 24;
            const unsigned fraction = (tonePhase_ >> 8) & 65535U;
            const int32_t first = toneTable_[index], next = toneTable_[(index+1U) & 255U];
            const int32_t sine = first + (next-first) * int32_t(fraction) / 65536;
            sample = sine * int32_t(toneEnvelope(local, toneOnFrames_)) / 32768;
            tonePhase_ += toneStep_[at < toneOnFrames_ ? 0 : 1];
        }
        const unsigned blend = toneEnvelope(at, total);
        lastMaskSample_ = int16_t(sample);
        const unsigned peak = unsigned(sample < 0 ? -sample : sample);
        if (peak > peakMax_) peakMax_ = peak;
        ++toneFrames_;
        if (!--toneRemaining_) lastStopFrame_ = dacFrame;
        return int16_t(sample + int32_t(anc) * int32_t(32768U-blend) / 32768);
    }
    struct Biquad { float b0=0, b1=0, b2=0, a1=0, a2=0, z1=0, z2=0; } hp_, lp_;
    void design(Biquad &q, bool highpass, float f) {
        const float w = 6.28318530718f * f / rate_;
        const float c = cosf(w), alpha = sinf(w) / 1.41421356237f, a0 = 1.f + alpha;
        q.b0 = (highpass ? (1.f + c) : (1.f - c)) * 0.5f / a0;
        q.b1 = (highpass ? -(1.f + c) : (1.f - c)) / a0;
        q.b2 = q.b0; q.a1 = -2.f * c / a0; q.a2 = (1.f - alpha) / a0;
        gainSlew_ = 1.f - expf(-1.f / (rate_ * .01f));
    }
    static float step(Biquad &q, float x) {
        const float y = q.b0*x + q.z1;
        q.z1 = q.b1*x - q.a1*y + q.z2;
        q.z2 = q.b2*x - q.a2*y;
        return y;
    }
    float noise() {
        rng_ ^= rng_ << 13; rng_ ^= rng_ >> 17; rng_ ^= rng_ << 5;
        const float white = float(int32_t(rng_)) * (1.f / 2147483648.f);
        pink_ += pinkK_ * (white - pink_);
        return step(lp_, step(hp_, pink_));
    }
    unsigned rate_ = 52083, rampStep_ = 63;
    volatile unsigned remaining_ = 0, envelope_ = 0;
    volatile uint32_t lastStopFrame_ = 0, emittedFrames_ = 0;
    volatile unsigned peakMax_ = 0;
    volatile int16_t lastMaskSample_ = 0;
    unsigned toneOnFrames_ = 0, toneGapFrames_ = 0, toneRampFrames_ = 1;
    volatile unsigned toneRemaining_ = 0;
    volatile uint32_t toneFrames_ = 0;
    uint32_t tonePhase_ = 0, toneStep_[2] = {};
    int16_t toneTable_[256] = {};
    uint32_t rng_ = 0x2545F491U;
    float pinkK_ = 0, pink_ = 0, norm_ = 0, scale_ = 0, targetScale_ = 0, gainSlew_ = 0;
};
