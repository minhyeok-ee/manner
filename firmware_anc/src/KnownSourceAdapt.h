#pragma once
#include "KnownSourceFrame.h"
#include "MannerYield.h"
#include <cmath>
#include <cstddef>
#include <cstdint>

// Identify the current phone-to-J2 path from a silent prefix of this replay.
// The known q track is the measured speaker path applied to the candidate DAC.
// Applying the same FIR to q, DAC and reference pickup preserves phase.
class KnownSourceAdapt {
public:
    static constexpr unsigned tapCount = 257;
    static constexpr unsigned trainingCount = 26042;    // Two seconds at Fs/4.
    static constexpr unsigned validationCount = 5860;   // The following 450 ms.

    bool setup(const KnownSourceFrame *frames, unsigned count, void *storage, size_t bytes) {
        const size_t required = sizeof(Snapshot) * (trainingCount + validationCount) + size_t(count) * 4;
        if (!frames || !storage || count < 4096 || bytes < required ||
            (reinterpret_cast<uintptr_t>(storage) & 3U)) return false;
        frames_ = frames;
        count_ = count;
        samples_ = static_cast<Snapshot *>(storage);
        drives_ = reinterpret_cast<int16_t *>(samples_ + trainingCount + validationCount);
        pickups_ = drives_ + count;
        reset();
        return true;
    }

    void reset() {
        state_ = Collect;
        used_ = cursor_ = rendered_ = renderStart_ = 0;
        restart_ = false;
        lastPosition_ = -1.f;
        previousFrame_ = boxSum_ = boxCount_ = 0;
        qSum_ = micSum_ = qMean_ = micMean_ = 0;
        before_ = correctionPower_ = cross_ = 0;
        valMicSum_ = valPredSum_ = 0;
        quality_ = -100.f;
        projection_ = 0.f;
        peak_ = 0;
        for (unsigned i = 0; i < tapCount; ++i) autocorr_[i] = rhs_[i] = 0;
    }

    // Called at native rate by the audio ISR. Only commit samples while clean.
    // mode (찾자마자 상쇄를 켠 재생에서만 0 이 아니다. KnownSourcePlayer::fitMode):
    //   0 = 표본은 오차 마이크 그대로 (지금까지와 같다),
    //   1 = 스피커가 표의 drive 를 그대로 내는 중이다: 표의 둘째 열(그 drive 가 오차 마이크에서 내는 소리)을 그 자리에서
    //       직선으로 이어 읽어 뺀 값을 표본으로 쓴다 (빼지 않으면 맞춤이 남은 소리만 보고 배운다),
    //   2 = 이 표본은 모으지 않는다 (자리와 새 재생의 판단은 지금처럼 갱신한다).
    void observe(uint32_t frame, bool lock, float position, int16_t error, unsigned mode = 0) {
        if (!frames_) return;
        boxSum_ += error;
        ++boxCount_;
        if (frame & 3U) return;
        const int sum = boxSum_;
        const unsigned n = boxCount_;
        boxSum_ = 0;
        boxCount_ = 0;
        if (!lock || !std::isfinite(position) || position < 512 || position + 132 >= count_) return;
        if (lastPosition_ >= 0.f && (position < lastPosition_ - 64.f ||
                uint32_t(frame - previousFrame_) > 2U * 52083U)) {
            restart_ = true;
        }
        lastPosition_ = position;
        previousFrame_ = frame;
        if (restart_ || state_ != Collect || n != 4 || used_ >= trainingCount + validationCount) return;
        if (mode == 2) return;
        const unsigned i = used_;
        float mic = float(sum) * .25f;
        if (mode == 1) {
            const int base = int(position);
            const float frac = position - base;
            const float c0 = frames_[base].correction, c1 = frames_[base+1].correction;
            mic -= c0 + frac * (c1 - c0);
        }
        samples_[i] = {position, mic};
        if (i < trainingCount) {
            qSum_ += qAt(position);
            micSum_ += samples_[i].mic;
        }
        barrier();
        used_ = i + 1;
    }

    // Work between DMA callbacks, in small batches so the tracker stays current.
    void advance() {
        if (!frames_) return;
        if (restart_) { reset(); return; }
        if (state_ == Collect) {
            if (used_ != trainingCount + validationCount) return;
            barrier();
            qMean_ = float(qSum_ / trainingCount);
            micMean_ = float(micSum_ / trainingCount);
            cursor_ = 0;
            state_ = Fit;
        }
        if (state_ == Fit) {
            for (unsigned work = 0; work < 96 && cursor_ < trainingCount; ++work, ++cursor_) {
                const Snapshot s = samples_[cursor_];
                const int base = int(s.index);
                const float frac = s.index - base;
                const float center = interpQ(base, frac) - qMean_;
                const float negativeMic = micMean_ - s.mic;
                for (unsigned k = 0; k < tapCount; ++k) {
                    const int lag = int(k * 2);
                    autocorr_[k] += center * (interpQ(base - lag, frac) - qMean_);
                    rhs_[k] += negativeMic * (interpQ(base + 128 - lag, frac) - qMean_);
                }
                // 계산 도중에도 USB 를 내보낼 자리 (KNV / KNVE 에서만 걸려 있다. 셈은 바뀌지 않는다)
                if ((work & 7U) == 7U) mannerYield();
            }
            if (cursor_ == trainingCount) state_ = solve() ? Validate : Rejected;
            return;
        }
        if (state_ == Validate) {
            for (unsigned work = 0; work < 128 && cursor_ < trainingCount + validationCount; ++work, ++cursor_) {
                const Snapshot s = samples_[cursor_];
                const int base = int(s.index);
                const float frac = s.index - base;
                float p = 0;
                for (unsigned k = 0; k < tapCount; ++k) p += weights_[k] * interpQ(base + 128 - int(2*k), frac);
                before_ += s.mic * s.mic;
                cross_ += s.mic * p;
                correctionPower_ += p*p;
                valMicSum_ += s.mic;
                valPredSum_ += p;
                if ((work & 15U) == 15U) mannerYield();
            }
            if (cursor_ == trainingCount + validationCount) {
                before_ -= valMicSum_ * valMicSum_ / validationCount;
                cross_ -= valMicSum_ * valPredSum_ / validationCount;
                correctionPower_ -= valPredSum_ * valPredSum_ / validationCount;
                const double after = before_ + 2.*cross_ + correctionPower_;
                if (before_ > 4.*validationCount && after > 0)
                    quality_ = float(10.*std::log10(before_ / after));
                // 투영 g = -cross / correctionPower (평균을 뺀 값): 예측한 스피커 소리가 그 대역의 마이크 신호와
                // 얼마나 맞는가 (1 = 꼭 맞음). 대역 밖의 소리는 cross 에 거의 들지 않는다. 알릴 때는 +-999 로 묶는다.
                double g = correctionPower_ > 0 ? -cross_ / correctionPower_ : 0.;
                if (!std::isfinite(g)) g = 0.;
                projection_ = float(g > 999. ? 999. : (g < -999. ? -999. : g));
                // No DAC if independent quiet frames do not support this fit.
                // 규칙 0: 확인 구간의 전대역 감소 0.6 dB 이상. 규칙 1: 투영 g 0.6 이상 (낮은 대역만 든 q 에 쓴다).
                const bool accepted = rule_ == 1
                    ? (before_ > 4.*validationCount && correctionPower_ > 0 && g >= .6)
                    : (quality_ >= .6f);
                if (!accepted) { state_ = Rejected; return; }
                const unsigned position = unsigned(lastPosition_);
                renderStart_ = position > 3000 ? position - 3000 : 0;
                rendered_ = renderStart_;
                state_ = Render;
            }
            return;
        }
        if (state_ == Render) {
            unsigned end = rendered_ + 128;
            if (end > count_) end = count_;
            for (unsigned i = rendered_; i < end; ++i) {
                float drive = 0, pickup = 0;
                for (unsigned k = 0; k < tapCount; ++k) {
                    const int j = int(i) + 128 - int(2*k);
                    if (unsigned(j) >= count_) continue;
                    drive += weights_[k] * frames_[j].drive;
                    pickup += weights_[k] * frames_[j].correction;
                }
                drives_[i] = bounded(drive, 3900);
                pickups_[i] = bounded(pickup, 32767);
                const int value = drives_[i];
                const unsigned a = unsigned(value < 0 ? -value : value);
                if (a > peak_) peak_ = a;
                if ((i & 15U) == 15U) mannerYield();
            }
            barrier();
            rendered_ = end;
            if (end == count_) state_ = Done;
        }
    }
    bool ready() const {
        if (restart_ || (state_ != Render && state_ != Done)) return false;
        return lastPosition_ >= renderStart_ && lastPosition_ + 8 < rendered_;
    }
    // 이번 재생의 맞춤이 탈락했다 (새 재생이 시작돼 다시 모으기로 한 뒤에는 거짓).
    bool rejected() const { return !restart_ && state_ == Rejected; }
    int16_t driveAt(unsigned i) const { return i < rendered_ && i >= renderStart_ ? drives_[i] : 0; }
    int16_t correctionAt(unsigned i) const { return i < rendered_ && i >= renderStart_ ? pickups_[i] : 0; }
    float qualityDb() const { return quality_; }
    // 맞춤을 받아들이는 규칙 (0 또는 1). 전경에서, 재생이 꺼져 있을 때만 바꾼다. reset() 은 이 값을 건드리지 않는다.
    void setRule(unsigned rule) { rule_ = rule == 1 ? 1U : 0U; }
    unsigned rule() const { return rule_; }
    // 확인 구간에서 구한 투영 g (확인이 끝나기 전에는 0).
    float projection() const { return projection_; }
    unsigned peak() const { return peak_; }
    unsigned taps() const { return tapCount; }
    unsigned stage() const { return state_; }
    unsigned collected() const { return used_; }
private:
    enum Stage { Collect, Fit, Validate, Render, Done, Rejected };
    struct Snapshot { float index, mic; };
    static void barrier() { __asm__ volatile("" ::: "memory"); }
    static int16_t bounded(float v, int limit) {
        if (v > limit) return int16_t(limit);
        if (v < -limit) return int16_t(-limit);
        return int16_t(std::lrint(v));
    }
    float interpQ(int i, float f) const {
        const int a = frames_[i].errorCorrection;
        return float(a) + f * (int(frames_[i+1].errorCorrection) - a);
    }
    float qAt(float p) const { return interpQ(int(p), p - int(p)); }
    bool solve() {
        // Symmetric Toeplitz solve by Levinson recursion, with a 20% diagonal ridge.
        if (!(autocorr_[0] > trainingCount)) return false;
        float energy = autocorr_[0] * 1.2f;
        predictor_[0] = 1.f;
        weights_[0] = rhs_[0] / energy;
        for (unsigned m = 1; m < tapCount; ++m) {
            float yz = autocorr_[m], residual = rhs_[m];
            for (unsigned j = 1; j < m; ++j) yz += predictor_[j] * autocorr_[m-j];
            for (unsigned j = 0; j < m; ++j) residual -= weights_[j] * autocorr_[m-j];
            const float reflection = -yz / energy;
            if (!std::isfinite(reflection) || std::fabs(reflection) >= 1.f) return false;
            for (unsigned j = 1; j < m; ++j) work_[j] = predictor_[j] + reflection * predictor_[m-j];
            for (unsigned j = 1; j < m; ++j) predictor_[j] = work_[j];
            predictor_[m] = reflection;
            energy *= 1.f - reflection * reflection;
            const float last = residual / energy;
            if (!std::isfinite(last)) return false;
            for (unsigned j = 0; j < m; ++j) weights_[j] += last * predictor_[m-j];
            weights_[m] = last;
            if ((m & 31U) == 31U) mannerYield();
        }
        float norm = 0;
        for (float w : weights_) norm += std::fabs(w);
        return norm > 0 && norm <= 100.f;
    }
    const KnownSourceFrame *frames_ = nullptr;
    unsigned count_ = 0;
    Snapshot *samples_ = nullptr;
    int16_t *drives_ = nullptr, *pickups_ = nullptr;
    volatile Stage state_ = Collect;
    volatile bool restart_ = false;
    volatile unsigned used_ = 0, rendered_ = 0;
    unsigned cursor_ = 0, renderStart_ = 0, peak_ = 0;
    volatile float lastPosition_ = -1.f;
    uint32_t previousFrame_ = 0;
    unsigned boxCount_ = 0;
    int boxSum_ = 0;
    double qSum_ = 0, micSum_ = 0;
    double before_ = 0, correctionPower_ = 0, cross_ = 0, valMicSum_ = 0, valPredSum_ = 0;
    float qMean_ = 0, micMean_ = 0, quality_ = -100, projection_ = 0;
    unsigned rule_ = 0;
    float autocorr_[tapCount]{}, rhs_[tapCount]{}, weights_[tapCount]{}, predictor_[tapCount]{}, work_[tapCount]{};
};
