#pragma once
#include <math.h>
#include <stdint.h>

// 하이브리드 시험(KNH)에서 상쇄 출력과 같이 내보내는 마스킹 잡음.
// 상쇄가 맡는 낮은 대역과 J4 추적 대역(150~900 Hz)을 비워 두려고 hpHz 위만 낸다:
//   흰 잡음 -> 4차 고역 통과(hpHz) -> 1차 저역 통과(2.5 kHz, 물소리처럼 높은 쪽을 눕힌다) -> 4차 저역 통과(5 kHz).
// 5 kHz 위를 막는 까닭: 추적기는 스피커 출력을 4프레임 평균(13 kHz)으로 적어 두고 J4 로 되돌아온 몫을 뺀다.
// 6.5 kHz 위의 성분은 그 평균에서 접혀 들어와 예측과 실제가 어긋난다.
// 설계와 정규화는 전경(명령 처리)에서 하고, sample() 은 오디오 인터럽트에서 부른다 (할당 / 삼각함수 / 로그 없음).
class BandMask {
public:
    static constexpr float baseRms = 1000.f;        // 0 dB 일 때의 DAC RMS (-30.3 dBFS)
    static constexpr int limit = 8000;              // 마스킹 한 샘플의 상한 (정원음 최대 6200 과 비슷한 크기)
    static constexpr float silentDb = -99.f;        // 이 값을 주면 소리 없는 마스킹 (크기 0). allowSilent 일 때만 받는다

    void begin(unsigned rate) {
        rate_ = rate;
        rampStep_ = (32768U + rate / 100U - 1U) / (rate / 100U);   // 약 10 ms
    }
    // 인터럽트가 sample() 을 부르지 않는 동안(알려진 음원 모드 밖)에만 부른다.
    // allowSilent (KM 만 켠다): gainDb 가 silentDb(-99) 이면 크기 0 으로 정한다. 마스킹 없이 상쇄만 볼 때 하이브리드 길(KNH)을
    // 그대로 돌리려는 것이다: 포락선과 구간 표시는 그대로 돌고 스피커로는 아무것도 나가지 않는다.
    bool configure(float hpHz, float gainDb, bool allowSilent = false) {
        const bool silent = allowSilent && gainDb == silentDb;
        if (!rate_ || !(hpHz >= 300.f && hpHz <= 3000.f) || !(silent || (gainDb >= -18.f && gainDb <= 12.f))) return false;
        Chain chain;
        design(chain.hp[0], true, hpHz, .54119610f);
        design(chain.hp[1], true, hpHz, 1.30656296f);
        design(chain.lp[0], false, 5000.f, .54119610f);
        design(chain.lp[1], false, 5000.f, 1.30656296f);
        chain.tilt = 1.f - expf(-6.28318530718f * 2500.f / rate_);
        // 정규화는 사본으로 한다 (실제로 쓸 상태는 건드리지 않는다).
        Chain trial = chain;
        uint32_t rng = 0x2545F491U;
        for (unsigned i = 0; i < 4000; ++i) run(trial, rng);
        double power = 0;
        for (unsigned i = 0; i < 32000; ++i) { const float x = run(trial, rng); power += double(x) * x; }
        if (!(power > 0)) return false;
        chain_ = chain;
        scale_ = silent ? 0.f : baseRms * powf(10.f, gainDb / 20.f) / sqrtf(float(power / 32000.));
        silent_ = silent;
        hpHz_ = hpHz;
        gainDb_ = gainDb;
        configured_ = true;
        reset();
        return true;
    }
    void reset() { envelope_ = 0; frames_ = 0; peakMax_ = 0; }
    bool configured() const { return configured_; }
    // 소리 없는 마스킹이 '나가는' 중인가 (포락선이 0 이 아니다). 기록(KT)의 256 자리 표시에 쓴다: 샘플 값이 늘 0 이라
    // 값으로는 구간을 알 수 없다.
    bool silentActive() const { return silent_ && envelope_ != 0; }
    float hpHz() const { return hpHz_; }
    float gainDb() const { return gainDb_; }
    uint32_t frames() const { return frames_; }
    unsigned peakMax() const { return peakMax_; }
    bool audible() const { return envelope_ != 0; }

    // wanted 가 참인 동안 10 ms 에 걸쳐 올리고, 거짓이면 10 ms 에 걸쳐 내린다.
    int16_t sample(bool wanted) {
        if (wanted) {
            const unsigned next = envelope_ + rampStep_;
            envelope_ = next > 32768U ? 32768U : next;
        } else {
            envelope_ = envelope_ > rampStep_ ? envelope_ - rampStep_ : 0;
        }
        if (!envelope_) return 0;
        if (silent_) { ++frames_; return 0; }   // 소리 없는 마스킹: 나간 프레임 수만 센다 (잡음을 만들지 않는다)
        float x = run(chain_, rng_) * scale_;
        if (x > float(limit)) x = float(limit);
        if (x < -float(limit)) x = -float(limit);
        const int32_t value = (int32_t(x) * int32_t(envelope_)) / 32768;
        const unsigned peak = unsigned(value < 0 ? -value : value);
        if (peak > peakMax_) peakMax_ = peak;
        ++frames_;
        return int16_t(value);
    }

private:
    struct Biquad { float b0 = 0, b1 = 0, b2 = 0, a1 = 0, a2 = 0, z1 = 0, z2 = 0; };
    struct Chain { Biquad hp[2], lp[2]; float tilt = 1.f, tilted = 0.f; };
    void design(Biquad &q, bool highpass, float f, float qFactor) const {
        const float w = 6.28318530718f * f / rate_;
        const float c = cosf(w), alpha = sinf(w) / (2.f * qFactor), a0 = 1.f + alpha;
        q.b0 = (highpass ? (1.f + c) : (1.f - c)) * 0.5f / a0;
        q.b1 = (highpass ? -(1.f + c) : (1.f - c)) / a0;
        q.b2 = q.b0;
        q.a1 = -2.f * c / a0;
        q.a2 = (1.f - alpha) / a0;
    }
    static float step(Biquad &q, float x) {
        const float y = q.b0 * x + q.z1;
        q.z1 = q.b1 * x - q.a1 * y + q.z2;
        q.z2 = q.b2 * x - q.a2 * y;
        return y;
    }
    static float run(Chain &c, uint32_t &rng) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        float x = float(int32_t(rng)) * (1.f / 2147483648.f);
        x = step(c.hp[1], step(c.hp[0], x));
        c.tilted += c.tilt * (x - c.tilted);
        return step(c.lp[1], step(c.lp[0], c.tilted));
    }
    unsigned rate_ = 0, rampStep_ = 63;
    Chain chain_;
    uint32_t rng_ = 0x9E3779B9U;
    float scale_ = 0, hpHz_ = 0, gainDb_ = 0;
    bool configured_ = false, silent_ = false;
    volatile unsigned envelope_ = 0, peakMax_ = 0;
    volatile uint32_t frames_ = 0;
};
