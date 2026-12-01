#pragma once
#include <stdint.h>
#include <string.h>
#include <math.h>

// Used only by explicit known-file playback, which owns the otherwise idle
// raw-stream queue. Index is the acoustic template position at the block's last
// native sample. Command is still on the ADC processing timeline (+96 to DAC).
class KnownSourceCapture {
public:
    struct Row {
        int16_t reference, error, command;
        uint16_t gateCount;
        int32_t sourceQ8;
    };
    static_assert(sizeof(Row) == 12, "KT capture row");
    void start(void *buffer, size_t bytes, uint32_t fs) {
        buffer_ = static_cast<uint8_t *>(buffer);
        capacity_ = unsigned(bytes / sizeof(Row));
        const unsigned requested = (fs * 18U) / 4U;
        if (capacity_ > requested) capacity_ = requested;
        count_ = first_ = 0;
        started_ = false;
    }
    size_t reservedBytes() const { return size_t(capacity_) * sizeof(Row); }
    // mask = 하이브리드 시험의 마스킹 잡음이 이 프레임에 나갔는가. 행의 gateCount 는 낮은 바이트가 상쇄 게이트 수(0..4),
    // 256 자리가 '이 행의 네 프레임 가운데 마스킹이 나간 것이 있다' 이다 (command 열에는 상쇄 출력만 들어간다).
    void record(uint32_t frame, int16_t ref, int16_t error, int16_t command, bool gate, float phase,
                bool mask = false) {
        if (count_ >= capacity_) return;
        const unsigned sub = frame & 3U;
        if (!started_) {
            if (phase < 0.f || sub) return;
            started_ = true;
            first_ = frame;
        }
        if (!sub) { refSum_ = errorSum_ = commandSum_ = 0; gates_ = 0; masked_ = false; }
        refSum_ += ref; errorSum_ += error; commandSum_ += command;
        gates_ += gate ? 1 : 0;
        masked_ = masked_ || mask;
        if (sub == 3) {
            const Row row = {int16_t(refSum_ / 4), int16_t(errorSum_ / 4),
                int16_t(commandSum_ / 4), uint16_t(gates_ | (masked_ ? 0x100U : 0U)),
                phase >= 0.f ? int32_t(lrintf(phase * 256.f)) : -1};
            memcpy(buffer_ + size_t(count_) * sizeof(Row), &row, sizeof(row));
            ++count_;
        }
    }
    unsigned count() const { return count_; }
    uint32_t first() const { return first_; }
    const uint8_t *data() const { return buffer_; }
private:
    uint8_t *buffer_ = nullptr;
    unsigned capacity_ = 0, count_ = 0;
    uint32_t first_ = 0;
    bool started_ = false;
    int32_t refSum_ = 0, errorSum_ = 0, commandSum_ = 0;
    uint16_t gates_ = 0;
    bool masked_ = false;
};
