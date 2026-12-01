#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>

// 자연음 마스킹 클립 (시냇물 + 새소리) 재생기. PC 가 올린 한 바퀴짜리 클립을 SDRAM 에 두고 끝없이 이어 낸다.
// BandMask 의 잡음 자리에 쓴다. 레벨 약속이 같다: 0 dB = DAC RMS 1000, -18..+12 dB, 한 샘플의 한계 8000.
//   저장 속도 = 오디오 속도의 절반 (52083 / 2 = 26041.5 Hz), int16, 한 바퀴 N 샘플 (8192 .. 524273).
//   짝수 프레임 = 저장된 샘플 그대로, 홀수 프레임 = 반대역 FIR (31탭, 계수 8쌍, Q14) 로 만든 사이 값.
//   버퍼 끝의 15개는 처음 15개의 사본이다 (commit 이 쓴다): 창 16개가 이음매를 넘어가도 나머지셈이 필요 없다.
// 포락선: 올릴 때 프레임마다 6 (5462 프레임 = 105 ms), 내릴 때 2 (16384 프레임 = 315 ms).
// 소리가 없는 동안(포락선 0)에는 위치가 가지 않는다: 다음에 켜지면 멈춘 곳에서 잇는다.
// 클립의 대역(800 Hz .. 10 kHz)과 봉우리는 PC 에서 만든다. 여기서는 필터를 돌리지 않는다.
// 10 kHz 까지 내도 되는 까닭: 추적기는 J4 에서 스피커 몫을 뺀 뒤 150~900 Hz 만 본다. 4프레임 평균에서 그 대역으로
// 접혀 들어오는 것은 12.1~13.9 kHz 뿐이고, 클립은 10.5 kHz 위가 0 이다.
// sample() 만 오디오 인터럽트에서 부른다 (할당 / 변수 나눗셈 / libm 없음). 나머지는 전경에서, 인터럽트가 이 클립으로
// 소리를 내지 않는 동안에만 부른다 (Idle, 또는 포락선이 0 이고 wanted 가 거짓인 동안).
// commit() / verify() 는 메모리를 다시 읽는다. 그 앞에서 버퍼의 캐시를 비우는 일은 부르는 쪽이 한다
// (이 헤더는 CMSIS 를 쓰지 않는다: PC 에서도 그대로 컴파일한다).
class NatureClip {
public:
    static constexpr unsigned capacity = 524288;            // 버퍼의 샘플 수 (1,048,576 바이트)
    static constexpr unsigned guard = 15;                   // 버퍼 끝에 덧붙는 사본의 샘플 수 (창 16개 - 1)
    static constexpr unsigned minSamples = 8192, maxSamples = capacity - guard;
    static constexpr float baseRms = 1000.f;                // 0 dB 일 때의 DAC RMS (BandMask::baseRms 와 같다)
    static constexpr int limit = 8000;                      // 한 샘플의 한계 (BandMask::limit 와 같다)
    static constexpr float minRms = 256.f;                  // 저장 RMS 가 이보다 작은 클립은 받지 않는다 (이득이 2^20 아래에 머문다)
    static constexpr unsigned rampUp = 6, rampDown = 2;     // 포락선(0..32768)이 프레임마다 오르내리는 값
    static constexpr unsigned fadeOutFrames = 32768U / rampDown;

    void attach(int16_t *buffer) { data_ = buffer; }        // capacity 개짜리 버퍼 (없으면 nullptr)
    // 다시 읽기를 돕는 두 함수 (2026-11-30). flush(자리, 바이트 수): 그 범위의 캐시를 내보내고 비운다 (다음 읽기가 SDRAM 에서
    // 오게). pause(us): 그만큼 쉰다 (KCP 의 시험에서만 쓴다). 둘 다 없으면(nullptr) scan() 은 지금까지처럼 한 번만 읽는다.
    void setHelpers(void (*flush)(void *, size_t), void (*pause)(unsigned)) { flush_ = flush; pause_ = pause; }
    // 마지막 commit() / verify() 에서 두 번 읽은 값이 달라 다시 읽은 토막의 수.
    unsigned rereads() const { return rereads_; }
    bool attached() const { return data_ != nullptr; }
    // 올리기 시작 (KC): 다 받아 commit() 이 확인할 때까지 클립은 없는 것으로 친다.
    bool begin(unsigned samples, uint32_t crc) {
        if (!data_ || samples < minSamples || samples > maxSamples) return false;
        valid_ = false;
        samples_ = samples;
        crc_ = crc;
        return true;
    }
    uint8_t *bytes() { return reinterpret_cast<uint8_t *>(data_); }
    size_t byteCount() const { return size_t(samples_) * sizeof(int16_t); }                 // 받아야 할 바이트 수
    size_t storedBytes() const { return (size_t(samples_) + guard) * sizeof(int16_t); }     // 사본까지 (캐시를 비울 범위)
    // 올리기 끝 (KCJ): 저장된 샘플을 처음부터 끝까지 다시 읽어 CRC-32 (zlib) 와 RMS, 최댓값을 구한다.
    // CRC 가 begin() 에 준 값과 같고 RMS 가 minRms 이상이면 끝에 사본을 쓰고 클립을 쓸 수 있게 한다.
    // gapUs: 캐시 한 줄(16 샘플)을 읽을 때마다 쉬는 시간 (KCP 의 시험. 0 = 쉬지 않는다).
    bool commit(unsigned gapUs = 0) {
        valid_ = false;
        if (!data_ || !samples_) return false;
        uint64_t power = 0;
        unsigned peak = 0;
        const uint32_t crc = scan(power, peak, gapUs);
        const float rms = sqrtf(float(double(power) / samples_));
        if (crc != crc_ || !(rms >= minRms)) return false;
        for (unsigned i = 0; i < guard; ++i) data_[samples_ + i] = data_[i];
        rms_ = rms;
        peak_ = peak;
        valid_ = true;
        return true;
    }
    // 저장된 클립이 commit() 때 그대로인가 (SDRAM 의 값이 바뀌면 큰 딱 소리가 되풀이된다). 다르면 클립을 버린다.
    bool verify() {
        if (!valid_) return false;
        uint64_t power = 0;
        unsigned peak = 0;
        bool same = scan(power, peak) == crc_;
        for (unsigned i = 0; i < guard; ++i) same = same && data_[samples_ + i] == data_[i];
        if (!same) valid_ = false;
        return same;
    }
    // 레벨: 저장 RMS 를 보드가 쟀으므로 0 dB = DAC RMS 1000 은 보드가 지킨다.
    bool setLevel(float gainDb) {
        if (!valid_ || !(gainDb >= -18.f && gainDb <= 12.f)) return false;
        gainQ16_ = int32_t(lroundf(65536.f * baseRms * powf(10.f, gainDb / 20.f) / rms_));
        return true;
    }
    void rewind() { pos_ = 0; odd_ = false; envelope_ = 0; frames_ = 0; peakMax_ = 0; rampDown_ = rampDown; }
    // 내리는 시간을 두 배(629 ms)로 한다 (KO 의 flags 2). rewind() 가 315 ms 로 되돌린다: rewind() 뒤에, 소리를 내기 전에 부른다.
    // fadeOutFrames (LV / KMP 가 끝 프레임에 맞추는 데 쓴다)는 바뀌지 않는다: 그 재생들은 이 함수를 부르지 않는다.
    void setLongFade(bool on) { rampDown_ = on ? 1U : rampDown; }
    bool valid() const { return valid_; }
    unsigned samples() const { return samples_; }
    uint32_t crc() const { return crc_; }
    float rms() const { return rms_; }
    unsigned peak() const { return peak_; }
    int32_t gainQ16() const { return gainQ16_; }
    uint32_t frames() const { return frames_; }
    unsigned peakMax() const { return peakMax_; }
    bool audible() const { return envelope_ != 0; }

    // 프레임마다 한 번. wanted 가 참인 동안 105 ms 에 걸쳐 올리고, 거짓이면 315 ms 에 걸쳐 내린다.
    int16_t sample(bool wanted) {
        if (wanted) {
            const unsigned next = envelope_ + rampUp;
            envelope_ = next > 32768U ? 32768U : next;
        } else {
            envelope_ = envelope_ > rampDown_ ? envelope_ - rampDown_ : 0;
        }
        if (!envelope_) return 0;
        const int16_t *w = data_ + pos_;        // w[0..15]: 끝의 사본 덕분에 늘 버퍼 안이다
        int32_t v;
        if (!odd_) {
            v = w[7];
        } else {
            static const int16_t c[8] = {10339, -3183, 1624, -902, 492, -249, 110, -39};   // 2 * 합 = 16384
            int32_t acc = 8192;
            for (unsigned k = 0; k < 8; ++k) acc += int32_t(c[k]) * (int32_t(w[7 - k]) + int32_t(w[8 + k]));
            v = acc >> 14;
            if (++pos_ >= samples_) pos_ = 0;
        }
        odd_ = !odd_;
        int32_t y = int32_t((int64_t(v) * gainQ16_ + 32768) >> 16);
        if (y > limit) y = limit;
        if (y < -limit) y = -limit;
        const int32_t value = (y * int32_t(envelope_)) / 32768;
        const unsigned peak = unsigned(value < 0 ? -value : value);
        if (peak > peakMax_) peakMax_ = peak;
        ++frames_;
        return int16_t(value);
    }

private:
    static constexpr unsigned block = 4096;                 // 다시 읽어 견주는 토막 (샘플. 8 KiB)
    static constexpr unsigned tries = 8;                    // 한 토막을 다시 읽는 횟수의 위쪽 끝
    // 토막 [first, last) 을 메모리에 놓인 바이트 순서대로 읽어 CRC-32 (zlib 과 같다) 를 crc 에서 잇는다.
    // power / peak 는 그 토막의 제곱합과 최댓값이다.
    uint32_t part(uint32_t crc, unsigned first, unsigned last, uint64_t &power, unsigned &peak, unsigned gapUs) const {
        static const uint32_t table[16] = {
            0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu, 0x76DC4190u, 0x6B6B51F4u, 0x4DB26158u, 0x5005713Cu,
            0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu, 0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu};
        power = 0;
        peak = 0;
        for (unsigned i = first; i < last; ++i) {
            if (gapUs && pause_ && !(i & 15u)) pause_(gapUs);
            const int32_t value = data_[i];
            crc ^= uint32_t(value) & 0xFFFFu;   // 낮은 바이트가 먼저 놓여 있다
            for (unsigned nibble = 0; nibble < 4; ++nibble) crc = (crc >> 4) ^ table[crc & 15u];
            power += uint32_t(value * value);
            const unsigned magnitude = unsigned(value < 0 ? -value : value);
            if (magnitude > peak) peak = magnitude;
        }
        return crc;
    }
    // 저장된 샘플 N 개의 CRC-32, 제곱합, 최댓값.
    // 2026-11-30: 보드에서 1 MB 를 한꺼번에 다시 읽으면 가끔 틀린 값이 읽혔다 (저장된 값은 그대로다: 같은 바이트를 두고
    // 되풀이하면 맞는 CRC 와 틀린 CRC 가 섞여 나온다. 읽은 양에 비례한다). 그래서 토막(8 KiB)마다 SDRAM 에서 두 번 읽어
    // CRC 가 같을 때만 받아들인다. 다르면 같을 때까지 다시 읽는다 (tries 번). 끝내 다르면 마지막 것을 쓴다: 전체 CRC 가 가른다.
    // 정말 달라진 값(저장된 것이 바뀜)은 두 번 읽어도 같게 틀리므로 지금까지처럼 걸린다.
    uint32_t scan(uint64_t &power, unsigned &peak, unsigned gapUs = 0) const {
        uint32_t crc = ~0u;
        rereads_ = 0;
        for (unsigned first = 0; first < samples_; first += block) {
            const unsigned last = samples_ - first > block ? first + block : samples_;
            uint64_t p = 0;
            unsigned k = 0;
            uint32_t a = part(crc, first, last, p, k, gapUs);
            for (unsigned attempt = 0; flush_ && attempt < tries; ++attempt) {
                // 캐시의 한 줄(32바이트)을 넘겨 비운다: 토막의 끝이 줄의 가운데여도 그 줄까지 다시 읽게
                flush_(data_ + first, size_t(last - first) * sizeof(int16_t) + 32);
                const uint32_t b = part(crc, first, last, p, k, gapUs);
                const bool same = b == a;
                a = b;
                if (same) break;
                ++rereads_;
            }
            crc = a;
            power += p;
            if (k > peak) peak = k;
        }
        return ~crc;
    }
    void (*flush_)(void *, size_t) = nullptr;
    void (*pause_)(unsigned) = nullptr;
    mutable unsigned rereads_ = 0;
    int16_t *data_ = nullptr;
    unsigned samples_ = 0, peak_ = 0;
    uint32_t crc_ = 0;
    float rms_ = 0;
    int32_t gainQ16_ = 0;
    bool valid_ = false, odd_ = false;
    unsigned pos_ = 0;
    unsigned rampDown_ = rampDown;     // 내릴 때 프레임마다 빼는 값 (2 = 315 ms, 1 = 629 ms). 전경이 소리를 내기 전에 정한다
    volatile unsigned envelope_ = 0, peakMax_ = 0;
    volatile uint32_t frames_ = 0;
};
