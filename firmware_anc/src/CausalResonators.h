#pragma once
#include <stdint.h>
#include <math.h>

// Full-rate current/past-only complex resonators. No prerecorded waveform,
// lookahead, resampling or extra block delay. Signed calibrated weights include
// any offline phase advance and scale; S already includes the 96-frame launch.
class CausalResonators {
public:
    static constexpr unsigned maximum = 16;
    struct Row { float pr, pi, input, wr, wi; };
    void clear() { count_ = mask_ = 0; ready_ = fault_ = false; reset(); }
    void reset() {
        for (unsigned i = 0; i < maximum; ++i) real_[i] = imag_[i] = 0.f;
    }
    bool beginLoad(unsigned count) {
        clear();
        if (!count || count > maximum) return false;
        count_ = count;
        return true;
    }
    bool setRow(unsigned index, const Row &row) {
        if (ready_ || index >= count_ || !isfinite(row.pr) || !isfinite(row.pi) ||
            !isfinite(row.input) || !isfinite(row.wr) || !isfinite(row.wi)) return false;
        const double radius = sqrt(double(row.pr) * row.pr + double(row.pi) * row.pi);
        // A bounded stable pole and its matching 1-r input normalization keep
        // each state near the normalized microphone range, including at DC.
        if (radius < .5 || radius > .99999 || row.input <= 0.f ||
            fabs(double(row.input) - (1. - radius)) > fmax(1.e-7, (1. - radius) * .001) ||
            fabsf(row.wr) > 128.f || fabsf(row.wi) > 128.f) return false;
        rows_[index] = row;
        mask_ |= uint32_t(1) << index;
        return true;
    }
    bool commit() {
        if (!count_ || mask_ != ((uint32_t(1) << count_) - 1U)) return false;
        double sum = 0;
        for (unsigned i = 0; i < count_; ++i) sum += fabsf(rows_[i].wr) + fabsf(rows_[i].wi);
        if (sum > 256.) return false;
        reset(); ready_ = true; fault_ = false;
        return true; // All-zero weights are a valid measurement-only OFF bank.
    }
    float process(float input) {
        if (!ready_ || fault_) return 0.f;
        float output = 0.f;
        for (unsigned i = 0; i < count_; ++i) {
            const Row &q = rows_[i];
            const float previousReal = real_[i], previousImag = imag_[i];
            const float nextReal = q.pr * previousReal - q.pi * previousImag + q.input * input;
            const float nextImag = q.pi * previousReal + q.pr * previousImag;
            real_[i] = nextReal; imag_[i] = nextImag;
            output += q.wr * nextReal + q.wi * nextImag;
        }
        if (!isfinite(output) || fabsf(output) > 300.f) {
            fault_ = true; reset(); return 0.f;
        }
        return output;
    }
    bool ready() const { return ready_ && !fault_; }
    bool fault() const { return fault_; }
    unsigned count() const { return count_; }
private:
    Row rows_[maximum] = {};
    float real_[maximum] = {}, imag_[maximum] = {};
    unsigned count_ = 0;
    uint32_t mask_ = 0;
    bool ready_ = false, fault_ = false;
};
