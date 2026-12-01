#include "MannerTdoa.h"
#include "MannerYield.h"
#include <cmath>
#include <cstring>
#include <limits>

#ifdef ARDUINO
#include <SDRAM.h>
#endif
#ifdef MANNER_FEATURE_CMSIS
#include <arm_math.h>
#include <arm_const_structs.h>
#endif

namespace mannertdoa {
namespace {
constexpr unsigned windowSize = 2048;
constexpr unsigned fftSize = 4096;
constexpr int lagLimit = 224;
constexpr unsigned lagCount = 2 * lagLimit + 1;
constexpr float soundSpeed = 343.f;
constexpr float pi = 3.14159265358979323846f;
constexpr float assumedHeight = .45f;
constexpr float zoneHalf = .15f;
constexpr float gridExtent = 2.f;
constexpr float microphones[4][2] = {
    {-.5f,.5f}, {-.5f,-.5f}, {.5f,-.5f}, {.5f,.5f}
};
constexpr unsigned pairs[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};

struct Workspace {
    float spectra[4][2 * fftSize];
    float work[2 * fftSize];
    float correlation[6][lagCount];
    float hann[windowSize];
};
Workspace *workspace = nullptr;
uint32_t sampleRate = 0;
float targetX = 0.f, targetY = .2f;
unsigned firstBin, lastBin;
float idealPeak;

float bound(float value, float lo, float hi) {
    return fminf(hi, fmaxf(lo, value));
}

void transform(float *values, bool inverse) {
#ifdef MANNER_FEATURE_CMSIS
    arm_cfft_f32(&arm_cfft_sR_f32_len4096, values, inverse ? 1 : 0, 1);
#else
    // Portable radix-2 backend for the host verification of the same algorithm.
    for (unsigned i = 1, j = 0; i < fftSize; ++i) {
        unsigned bit = fftSize >> 1;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j ^= bit;
        if (i < j) {
            const float re = values[2*i], im = values[2*i+1];
            values[2*i] = values[2*j]; values[2*i+1] = values[2*j+1];
            values[2*j] = re; values[2*j+1] = im;
        }
    }
    for (unsigned length = 2; length <= fftSize; length <<= 1) {
        const float angle = (inverse ? 2.f : -2.f) * pi / length;
        const float stepRe = cosf(angle), stepIm = sinf(angle);
        for (unsigned base = 0; base < fftSize; base += length) {
            float re = 1.f, im = 0.f;
            for (unsigned j = 0; j < length / 2; ++j) {
                const unsigned a = 2*(base+j), b = a+length;
                const float br = values[b]*re-values[b+1]*im;
                const float bi = values[b]*im+values[b+1]*re;
                values[b] = values[a]-br; values[b+1] = values[a+1]-bi;
                values[a] += br; values[a+1] += bi;
                const float nextRe = re*stepRe-im*stepIm;
                im = re*stepIm+im*stepRe; re = nextRe;
            }
        }
    }
    if (inverse) {
        for (unsigned i = 0; i < 2*fftSize; ++i) values[i] /= fftSize;
    }
#endif
}

unsigned selectBlock(const int16_t *const channels[4], unsigned mask,
                     unsigned start, unsigned count) {
    constexpr unsigned tile = 256;
    int64_t bestEnergy = -1;
    unsigned best = 0;
    // First differences remove DC and favour audible broadband transients.
    for (unsigned offset = 0; offset + tile <= count; offset += tile) {
        int64_t energy = 0;
        for (unsigned ch = 0; ch < 4; ++ch) {
            int previous = channels[ch][(start+offset) & mask];
            for (unsigned i = 1; i < tile; ++i) {
                const int current = channels[ch][(start+offset+i) & mask];
                const int64_t delta = current-previous;
                energy += delta*delta;
                previous = current;
            }
        }
        if (energy > bestEnergy) { bestEnergy = energy; best = offset; }
    }
    const unsigned centre = best + tile/2;
    const unsigned offset = centre > windowSize/2 ? centre-windowSize/2 : 0;
    return offset < count-windowSize ? offset : count-windowSize;
}

bool channelSpectra(const int16_t *const channels[4], unsigned mask, unsigned start) {
    for (unsigned ch = 0; ch < 4; ++ch) {
        mannerYield();                              // FFT 하나마다 (MannerYield.h)
        double sum = 0, squares = 0;
        unsigned clipped = 0;
        for (unsigned i = 0; i < windowSize; ++i) {
            const int value = channels[ch][(start+i) & mask];
            sum += value;
            squares += double(value)*value;
            clipped += value >= 32760 || value <= -32760;
        }
        const float mean = float(sum/windowSize);
        if (squares/windowSize-double(mean)*mean < 16.0 || clipped > 8) return false;
        float *spectrum = workspace->spectra[ch];
        memset(spectrum, 0, 2*fftSize*sizeof(float));
        for (unsigned i = 0; i < windowSize; ++i)
            spectrum[2*i] = (channels[ch][(start+i) & mask]-mean)*workspace->hann[i]/32768.f;
        transform(spectrum, false);
        double power = 0, powerSquared = 0;
        for (unsigned k = firstBin; k <= lastBin; ++k) {
            const double p = double(spectrum[2*k])*spectrum[2*k] +
                             double(spectrum[2*k+1])*spectrum[2*k+1];
            power += p; powerSquared += p*p;
        }
        // Narrow tones have repeated correlation maxima and cannot locate reliably.
        if (powerSquared <= 0 || power*power/powerSquared < 24) return false;
    }
    return true;
}

bool pairDelays(Result &result, float &minimumPeak, float &minimumProminence) {
    minimumPeak = minimumProminence = 1.f;
    for (unsigned p = 0; p < 6; ++p) {
        mannerYield();
        const float *a = workspace->spectra[pairs[p][0]];
        const float *b = workspace->spectra[pairs[p][1]];
        float *work = workspace->work;
        memset(work, 0, 2*fftSize*sizeof(float));
        for (unsigned k = firstBin; k <= lastBin; ++k) {
            const float re = a[2*k]*b[2*k] + a[2*k+1]*b[2*k+1];
            const float im = a[2*k+1]*b[2*k] - a[2*k]*b[2*k+1];
            const float magnitude = sqrtf(re*re+im*im)+1.e-12f;
            work[2*k] = work[2*(fftSize-k)] = re/magnitude;
            work[2*k+1] = im/magnitude;
            work[2*(fftSize-k)+1] = -im/magnitude;
        }
        transform(work, true);
        const float dx = microphones[pairs[p][0]][0]-microphones[pairs[p][1]][0];
        const float dy = microphones[pairs[p][0]][1]-microphones[pairs[p][1]][1];
        const int physical = int(ceilf(sqrtf(dx*dx+dy*dy)*sampleRate/soundSpeed));
        float peak = -1.f, trough = 0.f;
        int best = 0;
        float *cc = workspace->correlation[p];
        for (int lag = -lagLimit; lag <= lagLimit; ++lag) {
            const float value = work[2*(lag < 0 ? int(fftSize)+lag : lag)];
            cc[lag+lagLimit] = value;
            if (lag < -physical || lag > physical) continue;
            if (value > peak) { peak = value; best = lag; }
            trough = fminf(trough, value);
        }
        float second = 0.f;
        for (int lag = -physical; lag <= physical; ++lag) {
            if (lag >= best-5 && lag <= best+5) continue;
            const int at = lag+lagLimit;
            if (cc[at] >= cc[at-1] && cc[at] >= cc[at+1]) second = fmaxf(second,cc[at]);
        }
        const float strength = peak/idealPeak;
        const float prominence = (peak-second)/fmaxf(peak,1.e-9f);
        minimumPeak = fminf(minimumPeak,strength);
        minimumProminence = fminf(minimumProminence,prominence);
        if (strength < .20f || prominence < .12f || -trough > peak*1.15f) return false;
        const int at = best+lagLimit;
        const float curvature = cc[at-1]-2*cc[at]+cc[at+1];
        const float sub = curvature < -1.e-9f ? .5f*(cc[at-1]-cc[at+1])/curvature : 0.f;
        result.lagSamples[p] = best+bound(sub,-.5f,.5f);
    }
    return true;
}

void predictedDelays(float x, float y, float z, float delays[6]) {
    float distances[4];
    for (unsigned ch = 0; ch < 4; ++ch) {
        const float dx = x-microphones[ch][0], dy = y-microphones[ch][1];
        distances[ch] = sqrtf(dx*dx+dy*dy+z*z);
    }
    for (unsigned p = 0; p < 6; ++p)
        delays[p] = (distances[pairs[p][0]]-distances[pairs[p][1]])*sampleRate/soundSpeed;
}

float fitError(float x, float y, float z, const float measured[6]) {
    float delays[6];
    predictedDelays(x,y,z,delays);
    float error = 0.f;
    for (unsigned p = 0; p < 6; ++p) {
        const float delta = delays[p]-measured[p];
        error += delta*delta;
    }
    return error/6.f;
}

struct Point { float x, y, error; };
Point fitPlane(float height, const float measured[6]) {
    Point best = {0.f,0.f,std::numeric_limits<float>::infinity()};
    for (int iy = -20; iy <= 20; ++iy) {
        for (int ix = -20; ix <= 20; ++ix) {
            const float x = ix*.1f, y = iy*.1f;
            const float error = fitError(x,y,height,measured);
            if (error < best.error) best = {x,y,error};
        }
    }
    const float coarseX = best.x, coarseY = best.y;
    for (int iy = -10; iy <= 10; ++iy) {
        for (int ix = -10; ix <= 10; ++ix) {
            const float x = coarseX+ix*.01f, y = coarseY+iy*.01f;
            if (fabsf(x) > gridExtent || fabsf(y) > gridExtent) continue;
            const float error = fitError(x,y,height,measured);
            if (error < best.error) best = {x,y,error};
        }
    }
    return best;
}

float correlationAt(unsigned pair, float lag) {
    const float position = bound(lag+lagLimit,0.f,lagCount-2.f);
    const unsigned first = unsigned(position);
    const float fraction = position-first;
    const float *cc = workspace->correlation[pair];
    return cc[first]*(1-fraction)+cc[first+1]*fraction;
}

float zoneStrength(const float observed[6]) {
    float denominator = 0.f;
    for (unsigned p = 0; p < 6; ++p) denominator += correlationAt(p,observed[p]);
    float best = 0.f;
    for (int iy = -6; iy <= 6; ++iy) {
        for (int ix = -6; ix <= 6; ++ix) {
            float delays[6], score = 0.f;
            predictedDelays(targetX+ix*.025f,targetY+iy*.025f,assumedHeight,delays);
            for (unsigned p = 0; p < 6; ++p) score += correlationAt(p,delays[p]);
            best = fmaxf(best,score);
        }
    }
    return bound(best/fmaxf(denominator,1.e-9f),0.f,1.f);
}
}

void begin(uint32_t sampleRateHz) {
    sampleRate = sampleRateHz >= 32000 && sampleRateHz <= 53000 ? sampleRateHz : 0;
    if (!workspace && sampleRate) {
#ifdef ARDUINO
        workspace = static_cast<Workspace*>(SDRAM.malloc(sizeof(Workspace)));
#else
        static Workspace hostWorkspace;
        workspace = &hostWorkspace;
#endif
    }
    if (!sampleRate || !workspace) return;
    for (unsigned i = 0; i < windowSize; ++i)
        workspace->hann[i] = .5f-.5f*cosf(2*pi*i/(windowSize-1));
    firstBin = unsigned(ceilf(200.f*fftSize/sampleRate));
    lastBin = unsigned(floorf(8000.f*fftSize/sampleRate));
    idealPeak = 2.f*(lastBin-firstBin+1)/fftSize;
}

void setZoneCenter(float x, float y) {
    if (std::isfinite(x) && std::isfinite(y) && fabsf(x) <= .5f && fabsf(y) <= .5f) {
        targetX = x; targetY = y;
    }
}

Result locate(const int16_t *const channels[4], unsigned capacity,
              unsigned start, unsigned count, bool enableZoneVeto) {
    Result result = {};
    result.x = result.y = std::numeric_limits<float>::quiet_NaN();
    result.residualSamples = std::numeric_limits<float>::infinity();
    if (!workspace || !sampleRate || !channels || !capacity ||
        (capacity & (capacity-1)) || count < windowSize || count > capacity) return result;
    for (unsigned ch = 0; ch < 4; ++ch) if (!channels[ch]) return result;
    result.blockOffset = selectBlock(channels,capacity-1,start,count);
    if (!channelSpectra(channels,capacity-1,start+result.blockOffset)) return result;
    float strength, prominence;
    if (!pairDelays(result,strength,prominence)) return result;
    const float *lag = result.lagSamples;
    const float closures[4] = {lag[0]+lag[3]-lag[1],lag[0]+lag[4]-lag[2],
                               lag[1]+lag[5]-lag[2],lag[3]+lag[5]-lag[4]};
    float closure = 0;
    for (float value : closures) closure = fmaxf(closure,fabsf(value));
    if (closure > 2.f) return result;
    const Point fixed = fitPlane(assumedHeight,lag);
    result.residualSamples = sqrtf(fixed.error);
    if (result.residualSamples > 2.f || fabsf(fixed.x) >= 1.95f || fabsf(fixed.y) >= 1.95f)
        return result;
    result.valid = true;
    result.x = fixed.x; result.y = fixed.y;
    result.zoneRatio = zoneStrength(lag);

    // Coplanar mics cannot distinguish mirrored height, and near symmetry axes
    // even XY can move substantially with assumed height. Preserve this ambiguity.
    constexpr float heights[] = {0.f,.2f,.8f,1.2f,1.8f};
    float spread = 0.f;
    for (float height : heights) {
        const Point alternate = fitPlane(height,lag);
        if (alternate.error <= fixed.error + 1.f) {
            const float dx = alternate.x-fixed.x, dy = alternate.y-fixed.y;
            spread = fmaxf(spread,sqrtf(dx*dx+dy*dy));
        }
    }
    result.confidence = bound(strength,0.f,1.f)*bound(prominence*2.f,0.f,1.f)/
                        (1.f+result.residualSamples+closure+spread*5.f);
    result.reliable = result.residualSamples <= 1.f && closure <= 1.f &&
                      strength >= .35f && prominence >= .15f && spread <= .1f;
    result.insideArray = result.reliable && fabsf(result.x) <= .5f && fabsf(result.y) <= .5f;
    result.inZone = result.reliable && fabsf(result.x-targetX) <= zoneHalf &&
                    fabsf(result.y-targetY) <= zoneHalf;
    const bool outsideMargin = fabsf(result.x-targetX) > zoneHalf+.05f ||
                               fabsf(result.y-targetY) > zoneHalf+.05f;
    result.veto = enableZoneVeto && result.reliable && outsideMargin && result.zoneRatio < .65f;
    return result;
}
}
