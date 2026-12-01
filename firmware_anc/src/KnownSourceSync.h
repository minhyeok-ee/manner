#pragma once
#include "KnownSourceFrame.h"
#include "J4Feedback.h"
#include "MannerYield.h"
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
        stagger_ = false;
        searches_ = 0;
        hold_ = 0;
        badLimit_ = 2;
        widen_ = 0.f;
    }
    // 이어 가기 (KH). 한 번 찾은 뒤에는 확인이 끊겨도 holdFrames 동안 자리를 이어 간다: 표는 정해진 빠르기(fitClock 이 잰 값)로
    // 흐르므로, 주변 소리가 잠깐 덮어 견줄 수 없어도 자리는 알 수 있다. 꺼져 있으면(0) 지금까지와 같다: 0.25초 안에 다시
    // 확인하지 못하면 놓고 처음부터 찾는다 (2026-11-30 사용자의 보고: 주변 소리에 자주 놓쳐 소리가 끊긴다).
    // 켜면 바뀌는 것은 셋이다. (1) position() 과 update() 가 마지막 확인을 믿는 시간이 0.25초에서 holdFrames 가 된다.
    // (2) 건강 점검(384행 = 29.5 ms 묶음)이 그 시간 내내 나빠야 놓는다 (지금까지는 두 묶음 = 59 ms).
    // (3) 확인이 끊긴 시간 1초마다 살피는 범위를 4행씩 넓힌다 (빠르기가 300 ppm 틀렸을 때 1초에 밀리는 양).
    // 확인의 문턱값(0.49)과 처음 찾을 때의 조건(0.48 / 0.62 두 번)은 그대로다: 다른 소리에 더 쉽게 잠기지 않는다.
    // 소리가 정말 끝나면 확인이 다시 오지 않으므로 holdFrames 뒤에 놓는다.
    // reset() 이 끈다. reset() 뒤에, 재생을 켜기 전에 전경에서 부른다 (configure() 뒤여야 rate_ 가 맞다).
    void setHold(unsigned holdFrames) {
        hold_ = holdFrames > rate_ / 4 ? holdFrames : 0;
        badLimit_ = hold_ ? hold_ / (384U * 4U) : 2U;
        if (badLimit_ < 2U) badLimit_ = 2U;
        widen_ = hold_ ? 4.f : 0.f;
    }
    // 마지막으로 확인한 뒤 지난 프레임 수 (찾지 못했으면 가장 큰 값). 오디오 인터럽트가 읽는다.
    uint32_t age(uint32_t frame) const {
        const State &s = states_[active_];
        return s.valid ? uint32_t(frame - s.stamp) : 0xFFFFFFFFu;
    }
    // 엇갈려 찾기 (KO 의 flags 4). 못 찾은 동안 표 전체를 훑는 계산(coarseSearch)은 고리를 8행 묶음으로 떠서 표의 8행 묶음과
    // 견준다. 오디오 블록(32프레임 = 8행)이 그 묶음과 같아서 뜨는 자리가 시도마다 같은 격자에 온다: 소리의 자리가 그 격자에서
    // 4행쯤 어긋나 있으면 그 재생 내내 어긋난 채로 견주게 되어 늦게 찾거나 옆 봉우리에 잠깐 잠긴다
    // (2026-11-24 21:16 의 첫 재생이 그랬다: +3.5행 어긋나 있었고 첫 소리부터 4초 뒤에야 찾았다).
    // 켜면 훑는 시도를 한 번 걸러 4행 앞에서 끝나는 고리로 뜬다: 두 번에 한 번은 어긋남이 2행 안이다.
    // 그 뒤의 fineSearch, 둘째 관측, 추적, 문턱값은 그대로다. reset() 이 끈다 (보내지 않으면 지금까지와 같다).
    // reset() 뒤에, 재생을 켜기 전에 전경에서 부른다.
    void setSearchStagger(bool on) { stagger_ = on; }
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
                if (badBlocks_ >= badLimit_) muted_ = true;   // badLimit_ 는 2 (이어 가기를 켜면 그 시간만큼: setHold)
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
        const bool tracking = prior.valid && !muted_ && uint32_t(stamp - prior.stamp) <= holdFrames();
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
            // 엇갈려 찾기: 홀수 번째 시도는 4행(16프레임) 앞에서 끝나는 고리로 훑고, 찾은 자리를 지금(stamp)의 자리로 옮긴다.
            // 꺼져 있으면 back 은 늘 0 이고 셈은 지금까지와 같다.
            const uint32_t back = (stagger_ && (searches_++ & 1U)) ? 4U : 0U;
            if (!coarseSearch(stamp - 4U * back, base)) return;
            base += float(back);
        }
        int radius = tracking ? 4 : (pending_ ? 8 : 18);
        // 이어 가기: 확인이 끊긴 시간만큼 살피는 범위를 넓힌다 (꺼져 있으면 widen_ 이 0 이라 extra 는 늘 0 이다).
        int extra = 0;
        if (tracking && widen_ > 0.f) {
            extra = int(widen_ * float(uint32_t(stamp - prior.stamp)) / float(rate_));
            radius += extra;
        }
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
        } else if (std::fabs(fit.index - base) > 3.1f + float(extra)) {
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
        if (!s.valid || muted_ || uint32_t(frame - s.stamp) > holdFrames()) return false;
        index = project(s, frame);
        return index >= 0 && index < float(count_ - 1);
    }
    bool bandSpill() const { return bandSpill_; }
    // J4 로 새는 몫의 탭을 고른다 (nullptr = 컴파일된 기본 탭). 알려진 음원 모드 밖(Idle)에서만 부른다.
    // configure() / reset() 은 이 선택을 건드리지 않는다.
    void setFeedbackTaps(const float *taps) { feedback_.setTaps(taps); }
    bool customFeedbackTaps() const { return feedback_.customTaps(); }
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
    // 마지막 확인을 믿는 프레임 수: 0.25초, 이어 가기를 켜면 그 값 (setHold).
    unsigned holdFrames() const { return hold_ ? hold_ : rate_ / 4; }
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
            // 표 전체를 훑는 데 0.1초쯤 걸린다: 그 사이에도 USB 를 내보낼 자리 (KNV / KNVE 에서만 걸려 있다. 셈은 바뀌지 않는다)
            if ((j & 63U) == 63U) mannerYield();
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
    // 엇갈려 찾기: 전경만 쓴다 (stagger_ 는 재생을 켜기 전에 정하고, searches_ 는 update() 가 훑을 때마다 센다: 홀짝만 본다).
    // 두 바이트라 pending_ 뒤의 빈 자리에 들어간다: 이 객체와 KnownSourcePlayer 의 크기, 다른 멤버의 자리가 그대로다.
    bool stagger_=false;
    uint8_t searches_=0;
    // 이어 가기 (setHold): 전경이 재생을 켜기 전에 정하고 인터럽트는 읽기만 한다. 0 / 2 / 0 이면 지금까지와 같은 셈이다.
    unsigned hold_=0, badLimit_=2;
    float widen_=0.f;
};
