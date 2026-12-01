#pragma once
#include "KnownSourceFrame.h"
#include "KnownSourceSync.h"
#include "KnownSourceAdapt.h"
#include <algorithm>
#include <math.h>
#include <stdint.h>

class KnownSourcePlayer {
public:
    bool prepare(const KnownSourceFrame *frames, unsigned count, unsigned fs, bool quiet, bool adaptive) {
        if (count < 2 || !frames || !sync_.configure(frames, count, fs)) return false;
        frames_ = frames;
        count_ = count;
        quiet_ = quiet;
        adaptive_ = adaptive;
        return true;
    }
    bool setupAdaptive(void *storage, size_t bytes) {
        return !adaptive_ || adapt_.setup(frames_, count_, storage, bytes);
    }
    // Only touched from foreground when playback and its IRQ hooks are disabled.
    void reset(bool bandSpill = false, bool halfOutput = false, unsigned abPass = 0) {
        sync_.reset(bandSpill);
        halfOutput_ = halfOutput;
        abPass_ = abPass;
        lastValue_ = 0;
        lastSample_ = 0;
        gain_ = peak_ = peakMax_ = blockPeak_ = 0;
        gate_ = false;
        locked_ = false;
        index_ = -1.f;
        drivenFrames_ = 0;
        maskHold_ = 0;
        maskEarly_ = false;
        maskTail_ = maskHoldFrames;
        provisional_ = armed_ = false;
        blend_ = 0;
        lockRun_ = steadyRun_ = 0;
        quietRun_ = settleFrames;
        open_ = openStarted_ = openDone_ = false;
        openStart_ = 0;
        cancelHold_ = 0;
        muted_ = false;
    }
    // 스피커 끄기 / 켜기 (KS 0 / KS 1): 시연에서 처리 전과 후를 견줘 들려줄 때 쓴다. 끄면 상쇄 출력과 마스킹을 내지 않는다
    // (상쇄는 2.5 ms 에 걸쳐, 마스킹은 제 포락선으로 0.3초에 걸쳐 내려간다). 추적과 재생별 맞춤은 그대로 돈다: 다시 켜면
    // 잠겨 있는 자리에서 바로 이어 낸다. reset() 이 켠 상태로 되돌린다. 재생이 도는 중에 전경에서 불러도 된다
    // (인터럽트는 이 값을 읽기만 한다).
    void setMuted(bool muted) { muted_ = muted; }
    bool muted() const { return muted_; }
    // 이어 가기 (KH <이어 가기 ms> <상쇄 ms>): 추적기가 확인이 끊겨도 holdFrames 동안 자리를 이어 간다
    // (KnownSourceSync::setHold). 그동안 locked_ 가 참이라 마스킹은 끊기지 않고, 재생별 맞춤도 처음부터 다시 하지 않는다.
    // 상쇄는 마지막 확인에서 cancelFrames 안일 때만 낸다: 소리가 정말 끝났을 때 역위상만 남아 나는 시간을 그만큼으로 묶는다.
    // 다시 확인되면 처음부터 찾지 않고 그 자리에서 바로 이어 낸다. reset() 이 끈다 (그러면 지금까지와 같다).
    // reset() 뒤에, 재생을 켜기 전에 전경에서 부른다.
    void setHold(unsigned holdFrames, unsigned cancelFrames) {
        sync_.setHold(holdFrames);
        cancelHold_ = cancelFrames;
    }
    // 마스킹을 재생별 맞춤이 준비되기 전, 동기를 잡자마자 낸다 (KNHE). reset() 뒤에, 재생을 켜기 전에 전경에서 부른다.
    // 맞춤은 그러면 마스킹이 나가는 동안의 J2 로 구해진다 (마스킹에 700 Hz 아래 성분이 없어야 한다).
    void setMaskEarly(bool early) { maskEarly_ = early; }
    // 꼬리: 추적기가 B 를 놓친 뒤에도 마스킹을 이어 내는 프레임 수 (KO). 그 뒤에 마스킹이 스스로 내려간다.
    // reset() 이 0.3초(maskHoldFrames)로 되돌린다. setMaskEarly 와 같이 reset() 뒤에, 재생을 켜기 전에 전경에서 부른다.
    void setMaskTail(unsigned frames) { maskTail_ = frames; }
    // 찾자마자 상쇄 (KO 의 flags 1): 재생별 맞춤이 끝나기 전에는 표의 drive 를 그대로 내고, 맞춤이 준비되면 맞춘 drive 로
    // 9.8 ms 에 걸쳐 넘어간다. 맞춤이 탈락하면 2.5 ms 에 걸쳐 끄고 그 재생에서는 다시 열지 않는다.
    // 표의 둘째 열(correction)이 'drive 가 오차 마이크에서 내는 소리' 일 때만 켠다: 맞춤이 그 값을 J2 에서 빼고 배운다.
    // reset() 이 끈다. reset() 뒤에, 재생을 켜기 전에 전경에서 부른다.
    void setProvisional(bool on) { provisional_ = on; }
    // 엇갈려 찾기 (KO 의 flags 4): 못 찾은 동안 표를 훑는 시도를 한 번 걸러 4행 옮겨 뜬다 (KnownSourceSync::setSearchStagger).
    // reset() 이 끈다. reset() 뒤에, 재생을 켜기 전에 전경에서 부른다.
    void setSearchStagger(bool on) { sync_.setSearchStagger(on); }
    // 열린 고리 재생 (KNP): 표의 drive 열을 처음부터 끝까지 그대로 낸다. 위치는 J4 에서 찾지 않고 프레임 수로 센다
    // (스피커 경로를 잴 때 쓴다). 추적 / 재생별 맞춤 / J4 되먹임 빼기는 돌지 않는다.
    // reset() 과 같이 재생이 꺼져 있을 때 전경에서만 부른다.
    void startOpen() {
        reset();
        if (adaptive_) adapt_.reset();   // 앞선 재생의 맞춤 상태가 상태 줄에 남지 않게
        open_ = true;
    }
    void push(int16_t input, int16_t error, uint32_t adcFrame) {
        if (open_) return;
        float position = -1.f;
        const bool locked = sync_.position(adcFrame, position);
        const bool adjusted = adaptive_ && adapt_.ready();
        float spill = 0;
        if (!sync_.bandSpill() && adjusted && locked && !(adcFrame & 3U)) {
            const unsigned i = unsigned(position);
            const float a = adapt_.correctionAt(i);
            spill = a + (position - float(i)) * (float(adapt_.correctionAt(i+1)) - a);
        }
        sync_.push(input, adcFrame, quiet_ ? 0 : gain_, adjusted, spill);
        if (adaptive_) adapt_.observe(adcFrame, locked, position, error, fitMode());
    }
    void update(uint32_t newestFrame) {
        if (open_) return;
        sync_.update(newestFrame);
        if (adaptive_) adapt_.advance();
    }
    // extra = 같은 스피커로 같이 나가는 마스킹 샘플 (하이브리드 시험). 돌려주는 값은 상쇄 출력만이다.
    int16_t sample(uint32_t frame, int16_t extra = 0) {
        if (open_) return sampleOpen(frame);
        float position = 0;
        locked_ = sync_.position(frame, position) && isfinite(position) &&
                  position >= 0 && position < float(count_ - 1);
        index_ = locked_ ? position : -1.f;
        const float envelope = abPass_ ? crossoverEnvelope(index_) : 1.f;
        const bool ready = !adaptive_ || adapt_.ready();
        // 찾자마자 상쇄 (setProvisional): 맞춤이 준비되기 전에도 표의 drive 로 연다. 꺼져 있으면 prov 는 늘 거짓이고
        // 아래의 셈은 지금까지와 같다.
        bool prov = false;
        if (provisional_ && adaptive_) {
            // 여는 조건: 잠긴 채로 0.15초가 지났고 추적기의 상관이 0.85 이상이다. 한 번 열리면 풀릴 때까지 간다
            // (다른 음원에 잠깐 잠긴 경우에는 열지 않는다).
            if (locked_) {
                if (lockRun_ < armFrames) ++lockRun_;
                if (!armed_ && lockRun_ >= armFrames && sync_.confidence() >= armConfidence) armed_ = true;
            } else {
                lockRun_ = 0;
                armed_ = false;
            }
            prov = locked_ && !ready && armed_ && !adapt_.rejected();
        }
        // 이어 가기: 확인이 끊긴 지 cancelHold_ 를 넘으면 상쇄만 쉰다 (꺼져 있으면 cancelHold_ 가 0 이라 fresh 는 늘 참이다).
        const bool fresh = !cancelHold_ || sync_.age(frame) <= cancelHold_;
        gate_ = locked_ && fresh && !muted_ && (ready || prov) && envelope > 0.f;
        if (gate_) {
            const unsigned i = unsigned(position);
            const float frac = position - float(i);
            if (!(provisional_ && adaptive_)) {
                const float a = adaptive_ ? adapt_.driveAt(i) : frames_[i].drive;
                const float b = adaptive_ ? adapt_.driveAt(i+1) : frames_[i+1].drive;
                lastValue_ = a + frac * (b-a);
            } else {
                // stored = 표의 drive, fitted = 이번 재생에 맞춘 drive (맞춤이 없으면 0). blend_ 가 0 이면 stored 만,
                // 32768 이면 fitted 만 나간다: 맞춤이 준비되면 512프레임(9.8 ms)에 걸쳐 넘어간다.
                const float sa = frames_[i].drive, sb = frames_[i+1].drive;
                const float fa = adapt_.driveAt(i), fb = adapt_.driveAt(i+1);
                const float stored = sa + frac * (sb-sa);
                const float fitted = fa + frac * (fb-fa);
                if (!gain_) blend_ = ready ? 32768 : 0;      // 새로 여는 프레임: 넘어갈 앞 소리가 없다
                else if (ready) { if (blend_ < 32768) blend_ += blendStep; }
                else if (blend_) blend_ -= blendStep;
                lastValue_ = stored + (float(blend_) * (1.f / 32768.f)) * (fitted - stored);
            }
            if (gain_ < 32768) gain_ += 256;
        } else {
            // No stored source progression during lock loss. Fade the final
            // sample for at most 2.5 ms, then remain silent until reacquired.
            if (gain_) gain_ -= 256;
        }
        if (provisional_ && adaptive_) {
            // 다음 프레임의 push() 가 보는 두 셈 (fitMode): 스피커의 상쇄 출력이 조용했던 프레임 수와,
            // 표의 drive 가 다 올라온 채 그대로 나간 프레임 수. 둘 다 0.2초에서 멈춘다.
            if (!gain_) { if (quietRun_ < settleFrames) ++quietRun_; }
            else quietRun_ = 0;
            if (prov && gate_ && gain_ == 32768 && !blend_) { if (steadyRun_ < settleFrames) ++steadyRun_; }
            else steadyRun_ = 0;
        }
        int output = quiet_ ? 0 : int(lrintf(lastValue_ * (gain_ * (1.f / 32768.f))));
        if (output > 4096) output = 4096;
        if (output < -4096) output = -4096;
        // Scale the final bounded DAC command so the J4 path, trace and DAC agree.
        if (halfOutput_) output /= 2;
        if (abPass_) output = int(lrintf(float(output) * envelope));
        lastSample_ = int16_t(output);
        // J4 로 되돌아오는 몫은 스피커로 나가는 전부(상쇄 + 마스킹)에서 생긴다.
        sync_.recordDrive(int16_t(output + extra), frame);
        // 마스킹을 낼 구간: 재생마다 맞추는 필터가 준비된 뒤 (그 전의 J2 는 조용해야 한다: KnownSourceAdapt 가
        // 그 구간으로 필터를 구한다). 교차 시험(A/B)에서는 상쇄를 번갈아 켜는 6~14초 내내 낸다.
        // 동기를 놓쳐도 maskTail_ 프레임은 이어 낸다 (기본 0.3초. KO 가 꼬리를 길게 정한다: B 가 끝난 뒤의 마스킹).
        // 잠겨 있는 동안에는 프레임마다 다시 채우고, 풀리면 세어 내려간다. 0 이 되면 마스킹이 스스로 내려간다.
        const bool clean = !quiet_ && !muted_ && (maskEarly_ || ready);   // 스피커를 끄면 (KS 0) 마스킹도 내지 않는다
        if (!clean) maskHold_ = 0;
        else if (locked_) maskHold_ = (!abPass_ || inCrossoverSpan(index_)) ? maskTail_ : 0;
        else if (maskHold_) --maskHold_;
        unsigned magnitude = unsigned(output < 0 ? -output : output);
        if (magnitude > blockPeak_) blockPeak_ = magnitude;
        if (magnitude > peakMax_) peakMax_ = magnitude;
        if (output) ++drivenFrames_;
        if ((frame & 31) == 31) { peak_ = blockPeak_; blockPeak_ = 0; }
        return lastSample_;
    }
    bool maskWanted() const { return maskHold_ != 0; }
    bool open() const { return open_; }
    // J4 로 새는 몫의 탭 (nullptr = 컴파일된 기본 탭)과 맞춤을 받아들이는 규칙. 재생이 꺼져 있을 때(Idle) 전경에서만 바꾼다.
    // 둘 다 reset() / prepare() 로 지워지지 않는다.
    void setFeedbackTaps(const float *taps) { sync_.setFeedbackTaps(taps); }
    bool customFeedbackTaps() const { return sync_.customFeedbackTaps(); }
    void setFitRule(unsigned rule) { adapt_.setRule(rule); }
    unsigned fitRule() const { return adapt_.rule(); }
    float fitProjection() const { return adaptive_ ? adapt_.projection() : 0.f; }
    bool bandSpill() const { return sync_.bandSpill(); }
    unsigned outputPercent() const { return halfOutput_ ? 50U : 100U; }
    unsigned abPass() const { return abPass_; }
    bool gate() const { return gate_; }
    bool locked() const { return locked_; }
    bool fitReady() const { return !adaptive_ || adapt_.ready(); }
    unsigned fitStage() const { return adaptive_ ? adapt_.stage() : 0; }
    unsigned fitSamples() const { return adaptive_ ? adapt_.collected() : 0; }
    float fitQualityDb() const { return adaptive_ ? adapt_.qualityDb() : 0.f; }
    bool driving() const { return !quiet_ && gain_ > 0 && (!abPass_ || gate_); }
    unsigned peak() const { return peak_; }
    unsigned peakMax() const { return peakMax_; }
    uint32_t drivenFrames() const { return drivenFrames_; }
    float sourceIndex() const { return index_; }
    float confidence() const { return sync_.confidence(); }
    float ratePpm() const { return sync_.ratePpm(); }
private:
    // 열린 고리의 한 프레임 (오디오 인터럽트). 시작한 뒤 처음 오는 (frame & 3) == 0 인 프레임이 f0 이고
    // 위치는 p(f) = (f - f0) / 4 이다. p >= count-1 이면 끝: 출력은 램프로 0 이 되고 위치는 -1 로 알린다.
    int16_t sampleOpen(uint32_t frame) {
        if (!openStarted_ && !(frame & 3U)) { openStarted_ = true; openStart_ = frame; }
        const uint32_t elapsed = frame - openStart_;
        const unsigned i = unsigned(elapsed >> 2);
        if (openStarted_ && i >= count_ - 1) openDone_ = true;   // 끝난 뒤에는 다시 시작하지 않는다
        const bool playing = openStarted_ && !openDone_;
        locked_ = playing;
        gate_ = playing;
        if (playing) {
            const float frac = float(elapsed & 3U) * .25f;
            const float a = frames_[i].drive, b = frames_[i+1].drive;
            index_ = float(i) + frac;
            lastValue_ = a + frac * (b-a);
            if (gain_ < 32768) gain_ += 256;
        } else {
            index_ = -1.f;
            if (gain_) gain_ -= 256;
        }
        int output = quiet_ ? 0 : int(lrintf(lastValue_ * (gain_ * (1.f / 32768.f))));
        if (output > 4096) output = 4096;
        if (output < -4096) output = -4096;
        lastSample_ = int16_t(output);
        unsigned magnitude = unsigned(output < 0 ? -output : output);
        if (magnitude > blockPeak_) blockPeak_ = magnitude;
        if (magnitude > peakMax_) peakMax_ = magnitude;
        if (output) ++drivenFrames_;
        if ((frame & 31) == 31) { peak_ = blockPeak_; blockPeak_ = 0; }
        return lastSample_;
    }
    static bool inCrossoverSpan(float index) {
        constexpr float rate = 52083.f / 4.f;
        return index >= 6.f * rate && index < 14.f * rate;
    }
    float crossoverEnvelope(float index) const {
        // This exact B profile uses a 52083 Hz ADC and a quarter-rate source bank.
        // Taper inside the selected source interval. Outside it the DAC is exactly zero.
        constexpr float rate = 52083.f / 4.f, width = 2.f * rate;
        if (index < 6.f * rate || index >= 14.f * rate) return 0.f;
        const float elapsed = index - 6.f * rate;
        const unsigned bin = unsigned(elapsed / width);
        if ((bin & 1U) != abPass_ - 1U) return 0.f;
        const float within = elapsed - float(bin) * width;
        const float edge = std::min(within, width - within);
        return std::min(1.f, edge / (.010f * rate));
    }
    KnownSourceSync sync_;
    KnownSourceAdapt adapt_;
    const KnownSourceFrame *frames_ = nullptr;
    unsigned count_ = 0;
    bool quiet_ = false, adaptive_ = false, halfOutput_ = false;
    unsigned abPass_ = 0;
    float lastValue_ = 0;
    int16_t lastSample_ = 0;
    uint16_t gain_ = 0;
    unsigned blockPeak_ = 0;
    volatile unsigned peak_ = 0, peakMax_ = 0;
    volatile uint32_t drivenFrames_ = 0;
    volatile float index_ = -1.f;
    volatile bool gate_ = false, locked_ = false;
    static constexpr unsigned maskHoldFrames = 52083U * 3U / 10U;
    volatile unsigned maskHold_ = 0;
    bool maskEarly_ = false;   // 전경이 재생을 켜기 전에 정한다 (인터럽트는 읽기만 한다)
    unsigned maskTail_ = maskHoldFrames;   // 풀린 뒤에도 마스킹을 이어 내는 프레임 수 (전경이 재생을 켜기 전에 정한다)
    // 찾자마자 상쇄. provisional_ 은 전경이 재생을 켜기 전에 정하고, 나머지는 인터럽트만 바꾼다.
    //   armFrames 7812 = 0.15초, settleFrames 10416 = 0.2초, blendStep 64 = 0..32768 을 512프레임(9.8 ms)에.
    static constexpr unsigned armFrames = 7812, settleFrames = 10416, blendStep = 64;
    static constexpr float armConfidence = 0.85f;
    // 재생별 맞춤이 이번 프레임의 J2 표본을 어떻게 쓸지 (KnownSourceAdapt::observe 의 mode). 직전 프레임의 sample() 이 남긴 값으로 정한다.
    //   0 = 그대로 (지금까지와 같다. 상쇄 출력이 0.2초 넘게 조용했다), 1 = 표의 drive 가 J2 에서 내는 소리를 빼고 (그 drive 가
    //   0.2초 넘게 그대로 나갔다), 2 = 쓰지 않는다 (켜지거나 꺼지거나 넘어가는 중이다).
    unsigned fitMode() const {
        if (!provisional_ || quietRun_ >= settleFrames) return 0;
        return steadyRun_ >= settleFrames ? 1U : 2U;
    }
    bool provisional_ = false, armed_ = false;
    uint16_t blend_ = 0;
    unsigned lockRun_ = 0, quietRun_ = settleFrames, steadyRun_ = 0;
    // 열린 고리 재생의 상태. open_ 은 전경이 재생을 켜기 전에 정하고, 나머지는 인터럽트만 바꾼다.
    bool open_ = false, openStarted_ = false, openDone_ = false;
    uint32_t openStart_ = 0;
    // 이어 가기 (setHold): 상쇄를 내는 조건인 '마지막 확인에서 지난 프레임 수'의 위쪽 끝. 0 = 보지 않는다 (지금까지와 같다).
    // 전경이 재생을 켜기 전에 정하고 인터럽트는 읽기만 한다.
    unsigned cancelHold_ = 0;
    // 스피커 끄기 (setMuted, KS 0): 전경이 재생 중에도 바꾼다. 인터럽트는 읽기만 한다.
    volatile bool muted_ = false;
};
