#pragma once
#include "KnownSourceFrame.h"
#include "J4Feedback.h"
#include <cmath>
#include <cstdint>

// Match the actual microphone to the stored acoustic reference for one recording.
// ADC sample 4*k denotes the average of samples [4*k-3,4*k]. A template index
// is in quarter-rate samples. An ISR may preempt update(), never the reverse.
class KnownSourceSync {
public:
    bool configure(const KnownSourceFrame *frames, unsigned count, unsigned fs) {
        reset();
        frames_ = nullptr;
        if (!frames || fs < 50000 || fs > 54000 || count < 8192 || count > 262144) return false;
        count_ = count;
        rate_ = fs;
        frames_ = frames;
        return true;
    }
    void reset(bool bandSpill = false) {
        bandSpill_ = bandSpill;
        if (bandSpill_) feedback_.reset();
        states_[0] = states_[1] = State{};
        active_ = 0;
        readySamples_ = 0;
        rollingN_ = 0;
        rollingSum_ = 0;
        ringEnd_ = lastAttempt_ = 0;
        muted_ = false;
        coarseReady_ = 0;
        pending_ = false;
        observationCount_ = 0;
        badBlocks_ = healthN_ = 0;
        health_ = Moments{};
    }
    void push(int16_t mic, uint32_t adcFrame, uint16_t gainQ15,
              bool overrideSpill=false, float spillInterpolated=0.f) {
        if (!frames_) return;
        rollingSum_ += int(mic);
        ++rollingN_;
        if (adcFrame & 3U) return;
        const float observed = float(rollingSum_) / float(rollingN_);
        rollingN_ = 0;
        rollingSum_ = 0;
        float cleaned = bandSpill_ ? feedback_.extract(observed) : observed, index;
        if (position(adcFrame, index)) {
            const int i = int(index);
            const float frac = index - i;
            const auto &a = frames_[i];
            const auto &b = frames_[i+1];
            const float reference = a.reference + frac * (b.reference - a.reference);
            if (!bandSpill_) {
                const float spill = overrideSpill ? spillInterpolated :
                    a.correction + frac * (b.correction - a.correction);
                cleaned -= spill * (float(gainQ15) / 32768.f);
            }
            health_.add(reference, cleaned);
            if (++healthN_ == 384) {
                // Require actual source after subtraction of predicted speaker pickup.
                const bool healthy = health_.score(.35f, 2.8f) >= .29f;
                badBlocks_ = healthy ? 0 : badBlocks_ + 1;
                if (badBlocks_ >= 2) muted_ = true;
                health_ = Moments{}; healthN_ = 0;
            }
        } else {
            health_ = Moments{}; healthN_ = badBlocks_ = 0;
        }
        if (cleaned < -32768.f) cleaned = -32768.f;
        if (cleaned > 32767.f) cleaned = 32767.f;
        ring_[(adcFrame >> 2) & (ringSize - 1)] = int16_t(std::lround(cleaned));
        fence();
        ringEnd_ = adcFrame;
        if (readySamples_ < ringSize) ++readySamples_;
    }
    void update(uint32_t newestAdcFrame) {
        if (!frames_ || readySamples_ < 2400) return;
        // Construct coarse reference incrementally to avoid a startup IRQ stall.
        if (coarseReady_ < count_ / coarseStep) {
            const unsigned limit = (count_ / coarseStep - coarseReady_ > 2048)
                ? coarseReady_ + 2048 : count_ / coarseStep;
            for (; coarseReady_ < limit; ++coarseReady_) {
                int sum = 0;
                for (unsigned k = 0; k < coarseStep; ++k)
                    sum += frames_[coarseReady_ * coarseStep + k].reference;
                coarse_[coarseReady_] = int16_t(sum / int(coarseStep));
            }
            return;
        }
        const uint32_t stamp = ringEnd_;
        if (uint32_t(newestAdcFrame - stamp) > rate_ / 10 || uint32_t(stamp - lastAttempt_) < rate_ / 16) return;
        lastAttempt_ = stamp;
        const State prior = states_[active_];
        const bool tracking = prior.valid && !muted_ && uint32_t(stamp - prior.stamp) <= rate_/4;
        if (prior.valid && !tracking) {
            publish(State{});
            pending_ = false;
            observationCount_ = 0;
        }
        const float elapsed = int32_t(stamp - previousStamp_) * .25f;
        const float speed = tracking ? prior.speed : 1.f;
        float base = 0;
        if (tracking) base = project(prior, stamp);
        else if (pending_ && elapsed > 0 && elapsed < rate_ * .12f) base = previousPosition_ + elapsed;
        else {
            pending_ = false;
            if (!coarseSearch(stamp, base)) return;
        }
        const int radius = tracking ? 4 : (pending_ ? 8 : 18);
        const Peak fit = fineSearch(stamp, base, radius, speed);
        if (fit.score < (tracking ? .49f : .62f)) {
            if (!tracking) pending_ = false;
            return;
        }
        if (!tracking) {
            if (!pending_) {
                previousStamp_ = stamp;
                previousPosition_ = fit.index;
                pending_ = true;
                return;
            }
            if (std::fabs(fit.index - base) > 2.4f) { pending_ = false; return; }
            observationCount_ = 0;
            addObservation(previousStamp_, previousPosition_);
        } else if (std::fabs(fit.index - base) > 3.1f) {
            return;
        }
        addObservation(stamp, fit.index);
        State next;
        next.valid = true; next.stamp = stamp; next.quality = fit.score;
        next.index = fit.index;
        next.speed = speed;
        if (observationCount_ >= 3) fitClock(next);
        // Re-arm only after two independently qualified acoustic observations.
        if (!tracking) muted_ = false;
        publish(next);
        pending_ = false;
    }
    bool position(uint32_t frame, float &index) const {
        const State &s = states_[active_];
        if (!s.valid || muted_ || uint32_t(frame - s.stamp) > rate_/4) return false;
        index = project(s, frame);
        return index >= 0 && index < float(count_ - 1);
    }
    bool bandSpill() const { return bandSpill_; }
    void recordDrive(int16_t drive, uint32_t frame) {
        if (bandSpill_) feedback_.record(drive, frame);
    }
    bool locked(uint32_t frame) const { float index; return position(frame, index); }
    float confidence() const { return states_[active_].quality; }
    float ratePpm() const { return (states_[active_].speed - 1.f) * 1000000.f; }
private:
    static constexpr unsigned coarseStep = 8, ringSize = 4096, maxObs = 12;
    struct Moments {
        float sx=0, sy=0, xx=0, yy=0, xy=0, n=0;
        void add(float x, float y) { sx+=x; sy+=y; xx+=x*x; yy+=y*y; xy+=x*y; n+=1; }
        float score(float minLevel=.2f,float maxLevel=4.f) const {
            if (n < 2) return -2.f;
            const float vx=xx-sx*sx/n, vy=yy-sy*sy/n;
            if (vx < 3.f*n || vy < 3.f*n) return -2.f;
            if (vy < vx*minLevel*minLevel || vy > vx*maxLevel*maxLevel) return -2.f;
            return (xy-sx*sy/n) / std::sqrt(vx*vy);
        }
    };
    J4Feedback feedback_;
    bool bandSpill_ = false;
    struct State { bool valid=false; uint32_t stamp=0; float index=0,speed=1,quality=0; };
    struct Peak { float index=0, score=-2; };
    struct Observation { uint32_t stamp; float index; };
    static void fence() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
    static float project(const State &s,uint32_t frame) {
        return s.index + float(int32_t(frame-s.stamp))*(.25f*s.speed);
    }
    void publish(const State &s) {
        const unsigned slot=active_^1U;
        states_[slot]=s;
        fence();
        active_=slot;
    }
    bool coarseSearch(uint32_t stamp,float &base) const {
        // A sparse set of 96 low-rate observations over about 176 ms. Evaluate all
        // possible times, rejecting a runner-up beyond the same correlation lobe.
        constexpr unsigned pts=96, skip=3, span=(pts-1)*skip+1;
        const uint32_t first=(stamp>>2) + 1U - span*coarseStep;
        float samples[pts];
        float sumY=0.f, sumYY=0.f;
        for (unsigned i=0;i<pts;++i) {
            int sum=0;
            for (unsigned k=0;k<coarseStep;++k) sum+=ring_[(first+i*skip*coarseStep+k)&(ringSize-1)];
            samples[i]=float(sum)/coarseStep;
            sumY+=samples[i]; sumYY+=samples[i]*samples[i];
        }
        const float varianceY=sumYY-sumY*sumY/pts;
        if(varianceY<3.f*pts) return false;
        Peak best; float runner=-2;
        for (unsigned j=0;j+span<=coarseReady_;++j) {
            float sumX=0.f, sumXX=0.f, sumXY=0.f;
            for (unsigned i=0;i<pts;++i) {
                const float x=coarse_[j+i*skip];
                sumX+=x; sumXX+=x*x; sumXY+=x*samples[i];
            }
            const float varianceX=sumXX-sumX*sumX/pts;
            if(varianceX<3.f*pts || varianceY<.04f*varianceX || varianceY>16.f*varianceX) continue;
            const float score=(sumXY-sumX*sumY/pts)/std::sqrt(varianceX*varianceY);
            if (score>best.score) {
                if (float(j)-best.index>10) runner=std::fmax(runner,best.score);
                best.index=float(j); best.score=score;
            } else if (float(j)-best.index>10) runner=std::fmax(runner,score);
        }
        base=(best.index+span)*coarseStep-1.f;
        return best.score>=.48f && best.score-runner>=.08f;
    }
    float fineScore(uint32_t stamp,float end,float speed) const {
        constexpr unsigned span=1024;
        if (end - (span-1)*speed < 0.f || end>=float(count_-1)) return -2;
        Moments m;
        for (unsigned ago=0;ago<span;ago+=3) {
            const float t=end-float(ago)*speed;
            const unsigned i=unsigned(t);
            const float v=frames_[i].reference+(t-float(i))*(frames_[i+1].reference-frames_[i].reference);
            m.add(v,float(ring_[((stamp>>2)-ago)&(ringSize-1)]));
        }
        return m.score(.35f,2.8f);
    }
    Peak fineSearch(uint32_t stamp,float base,int radius,float speed) const {
        Peak best;
        const float center=std::round(base);
        for(int lag=-radius;lag<=radius;++lag) {
            const float pos=center+lag, quality=fineScore(stamp,pos,speed);
            if(quality>best.score) { best.index=pos; best.score=quality; }
        }
        const float coarse=best.index;
        for (int sub=-7;sub<=7;++sub) {
            const float pos=coarse+sub*.125f,quality=fineScore(stamp,pos,speed);
            if(quality>best.score) { best.index=pos; best.score=quality; }
        }
        return best;
    }
    void addObservation(uint32_t frame,float index) {
        if(observationCount_==maxObs) {
            for(unsigned i=1;i<maxObs;++i) observations_[i-1]=observations_[i];
            --observationCount_;
        }
        observations_[observationCount_++]={frame,index};
    }
    void fitClock(State &next) const {
        float sx=0,sy=0,xx=0,xy=0;
        for(unsigned i=0;i<observationCount_;++i) {
            const float x=int32_t(observations_[i].stamp-next.stamp)*.25f;
            const float y=observations_[i].index-next.index-x;
            sx+=x;sy+=y;xx+=x*x;xy+=x*y;
        }
        const float n=float(observationCount_),variance=xx-sx*sx/n;
        if(variance<1) return;
        float drift=(xy-sx*sy/n)/variance;
        if(drift<-.001f) drift=-.001f;
        if(drift>.001f) drift=.001f;
        next.speed=1.f+drift;
        const float adjustment=(sy-drift*sx)/n;
        if(std::fabs(adjustment)<.7f) next.index+=adjustment;
    }
    const KnownSourceFrame *frames_=nullptr;
    unsigned count_=0, rate_=52083, coarseReady_=0, observationCount_=0;
    State states_[2];
    volatile unsigned active_=0, readySamples_=0;
    volatile uint32_t ringEnd_=0;
    volatile bool muted_=false;
    volatile int16_t ring_[ringSize]{};
    int16_t coarse_[262144/coarseStep]{};
    Observation observations_[maxObs]{};
    int rollingSum_=0;
    unsigned rollingN_=0,badBlocks_=0,healthN_=0;
    Moments health_{};
    uint32_t lastAttempt_=0, previousStamp_=0;
    float previousPosition_=0;
    bool pending_=false;
};
