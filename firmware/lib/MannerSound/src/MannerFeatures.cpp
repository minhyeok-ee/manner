#include "MannerFeatures.h"
#include "MannerFeatureTables.h"
#include "MannerYield.h"
#include <cmath>
#include <cfloat>
#include <cstring>

#ifdef MANNER_FEATURE_CMSIS
#include "arm_math.h"
#endif

namespace {
constexpr double pi = 3.14159265358979323846;
struct Complex {
    double real;
    double imaginary;
};
struct Workspace {
    // Base features finish before modulation starts, so both transforms can
    // share this storage without adding another 500-complex-sample buffer.
    union {
        float logMel[MF_NFRAMES][MF_NMEL];
        Complex modulationFft[MF_NENV];
    };
    float stats[6][MF_NFRAMES];
    float fft[2 * MF_NFFT];
    float power[MF_NBIN];
    float magnitude[MF_NBIN];
    float coefficients[MF_NFRAMES];
    double envelope[MF_NENV];
    double modSpectrum[MF_NMODBIN];
    double globalMod[MF_NMODBIN];
#ifndef MANNER_FEATURE_CMSIS
    float twiddle[MF_NFFT];
#endif
};
Workspace work;

#ifdef MANNER_FEATURE_CMSIS
arm_rfft_fast_instance_f32 fftInstance;
#else
void complexFft(float *data) {
    unsigned reversed = 0;
    for (unsigned i = 1; i < MF_NFFT; ++i) {
        unsigned bit = MF_NFFT >> 1;
        while (reversed & bit) { reversed ^= bit; bit >>= 1; }
        reversed ^= bit;
        if (i < reversed) {
            const float re = data[2*i], im = data[2*i+1];
            data[2*i] = data[2*reversed]; data[2*i+1] = data[2*reversed+1];
            data[2*reversed] = re; data[2*reversed+1] = im;
        }
    }
    for (unsigned width = 2; width <= MF_NFFT; width *= 2) {
        const unsigned half = width / 2, step = MF_NFFT / width;
        for (unsigned start = 0; start < MF_NFFT; start += width) {
            for (unsigned j = 0; j < half; ++j) {
                const unsigned a = 2*(start+j), b = 2*(start+j+half), t = 2*j*step;
                const float wr = work.twiddle[t], wi = work.twiddle[t+1];
                const float re = wr*data[b] - wi*data[b+1];
                const float im = wr*data[b+1] + wi*data[b];
                data[b] = data[a]-re; data[b+1] = data[a+1]-im;
                data[a] += re; data[a+1] += im;
            }
        }
    }
}
#endif

bool initializeFft() {
    static bool ready = false;
    if (ready) return true;
#ifdef MANNER_FEATURE_CMSIS
    if (arm_rfft_fast_init_512_f32(&fftInstance) != ARM_MATH_SUCCESS) return false;
#else
    for (unsigned i = 0; i < MF_NFFT / 2; ++i) {
        work.twiddle[2*i] = float(std::cos(-2*pi*i/MF_NFFT));
        work.twiddle[2*i+1] = float(std::sin(-2*pi*i/MF_NFFT));
    }
#endif
    ready = true;
    return true;
}

float centeredSample(const float *y, int index) {
    return index >= 0 && index < MF_WIN ? y[index] : 0.0f;
}

void spectrum(const float *y, unsigned frame) {
    const int first = int(frame*MF_HOP) - MF_NFFT/2;
#ifdef MANNER_FEATURE_CMSIS
    for (unsigned i = 0; i < MF_NFFT; ++i)
        work.fft[i] = centeredSample(y, first+int(i)) * mf_hann512[i];
    // Real FFT packing is {DC, Nyquist, re1, im1, ...}.
    arm_rfft_fast_f32(&fftInstance, work.fft, work.fft+MF_NFFT, 0);
    const float *data = work.fft+MF_NFFT;
    work.power[0] = data[0]*data[0];
    work.power[MF_NBIN-1] = data[1]*data[1];
    for (unsigned k = 1; k < MF_NBIN-1; ++k)
        work.power[k] = data[2*k]*data[2*k] + data[2*k+1]*data[2*k+1];
#else
    for (unsigned i = 0; i < MF_NFFT; ++i) {
        work.fft[2*i] = centeredSample(y, first+int(i)) * mf_hann512[i];
        work.fft[2*i+1] = 0.0f;
    }
    complexFft(work.fft);
    for (unsigned k = 0; k < MF_NBIN; ++k)
        work.power[k] = work.fft[2*k]*work.fft[2*k] + work.fft[2*k+1]*work.fft[2*k+1];
#endif
    for (unsigned k = 0; k < MF_NBIN; ++k)
        work.magnitude[k] = std::sqrt(work.power[k]);
}

void moments(const float *x, unsigned n, float &mean, float &deviation) {
    double sum = 0.0, variance = 0.0;
    for (unsigned i = 0; i < n; ++i) sum += x[i];
    mean = float(sum/n);
    for (unsigned i = 0; i < n; ++i) {
        const double distance = double(x[i])-mean;
        variance += distance*distance;
    }
    deviation = float(std::sqrt(variance/n));
}

void baseFeatures(const float *y, float *out) {
    float maxLogMel = -FLT_MAX;
    for (unsigned frame = 0; frame < MF_NFRAMES; ++frame) {
        mannerYield();
        spectrum(y, frame);
        unsigned offset = 0;
        for (unsigned band = 0; band < MF_NMEL; ++band) {
            float energy = 0.0f;
            for (unsigned k = 0; k < mf_mel_len[band]; ++k)
                energy += work.power[mf_mel_start[band]+k] * mf_mel_coef[offset++];
            const float level = 10.0f*std::log10(std::fmax(1e-10f, energy));
            work.logMel[frame][band] = level;
            if (level > maxLogMel) maxLogMel = level;
        }
        double mass = 0.0, weighted = 0.0, flatLog = 0.0, flatSum = 0.0;
        for (unsigned k = 0; k < MF_NBIN; ++k) {
            mass += work.magnitude[k];
            weighted += work.magnitude[k] * (k * (float(MF_SR)/MF_NFFT));
            const float p = std::fmax(1e-10f, work.power[k]);
            flatLog += std::log(p);
            flatSum += p;
        }
        const double denominator = mass < FLT_MIN ? 1.0 : mass;
        const float centroid = float(weighted/denominator);
        double bandwidth = 0.0, cumulative = 0.0;
        unsigned rolloff = 0;
        bool foundRolloff = false;
        for (unsigned k = 0; k < MF_NBIN; ++k) {
            const double delta = k*(float(MF_SR)/MF_NFFT)-centroid;
            bandwidth += work.magnitude[k]*delta*delta;
            cumulative += work.magnitude[k];
            if (!foundRolloff && cumulative >= 0.85*mass) {
                rolloff = k;
                foundRolloff = true;
            }
        }
        work.stats[0][frame] = centroid;
        work.stats[1][frame] = rolloff * (float(MF_SR)/MF_NFFT);
        work.stats[2][frame] = float(std::sqrt(bandwidth/denominator));
        work.stats[3][frame] = float(std::exp(flatLog/MF_NBIN)/(flatSum/MF_NBIN));
        const int first = int(frame*MF_HOP)-MF_FRAME/2;
        double squareSum = 0.0;
        unsigned crossings = 0;
        bool previousNegative = false;
        for (unsigned i = 0; i < MF_FRAME; ++i) {
            const int at = first+int(i);
            const float sample = centeredSample(y, at);
            squareSum += double(sample)*sample;
            const float edgeSample = at < 0 ? y[0] : (at >= MF_WIN ? y[MF_WIN-1] : y[at]);
            const bool negative = edgeSample < -1e-10f;
            if (i && negative != previousNegative) ++crossings;
            previousNegative = negative;
        }
        work.stats[4][frame] = float(crossings)/MF_FRAME;
        work.stats[5][frame] = float(std::sqrt(squareSum/MF_FRAME));
    }
    // librosa top_db uses the peak over the complete mel spectrogram.
    const float floor = maxLogMel-80.0f;
    for (unsigned coeff = 0; coeff < MF_NMFCC; ++coeff) {
        for (unsigned frame = 0; frame < MF_NFRAMES; ++frame) {
            double value = 0.0;
            for (unsigned band = 0; band < MF_NMEL; ++band)
                value += std::fmax(floor, work.logMel[frame][band])*mf_dct[coeff*MF_NMEL+band];
            work.coefficients[frame] = float(value);
        }
        moments(work.coefficients, MF_NFRAMES, out[coeff], out[20+coeff]);
        double delta = 0.0;
        for (unsigned i = 0; i < sizeof(mf_dw_idx)/sizeof(mf_dw_idx[0]); ++i)
            delta += work.coefficients[mf_dw_idx[i]]*mf_dw[i];
        out[40+coeff] = float(delta);
    }
    for (unsigned stat = 0; stat < 6; ++stat)
        moments(work.stats[stat], MF_NFRAMES, out[60+2*stat], out[61+2*stat]);
    double energy = 0.0, flux = 0.0;
    float peak = 0.0f;
    for (unsigned i = 0; i < MF_WIN; ++i) {
        energy += double(y[i])*y[i];
        peak = std::fmax(peak, std::fabs(y[i]));
    }
    for (unsigned i = 1; i < MF_NFRAMES; ++i)
        flux += std::fabs(work.stats[5][i]-work.stats[5][i-1]);
    out[72] = float(peak/(std::sqrt(energy/MF_WIN)+1e-10));
    out[73] = float(flux/(MF_NFRAMES-1));
}

double biquad(double sample, const double *coeffs, double *state, unsigned count) {
    for (unsigned stage = 0; stage < count; ++stage) {
        const double *c = coeffs+5*stage;
        double *s = state+2*stage;
        const double result = c[0]*sample+s[0];
        s[0] = c[1]*sample+c[3]*result+s[1];
        s[1] = c[2]*sample+c[4]*result;
        sample = result;
    }
    return sample;
}

void modulationFft(Complex *output, const double *input, unsigned stride, unsigned length) {
    // 500 = 5 * 5 * 5 * 4. The leaf transform reads four real samples.
    // Every level writes its results into the caller's output segment.
    if (length == 4) {
        const double a = input[0], b = input[stride];
        const double c = input[2*stride], d = input[3*stride];
        output[0] = {a+b+c+d, 0.0};
        output[1] = {a-c, d-b};
        output[2] = {a-b+c-d, 0.0};
        output[3] = {a-c, b-d};
        return;
    }
    const unsigned part = length/5;
    for (unsigned branch = 0; branch < 5; ++branch)
        modulationFft(output+branch*part, input+branch*stride, stride*5, part);
    const double c1 = mf_cos500[100], c2 = mf_cos500[200];
    const double s1 = mf_sin500[100], s2 = mf_sin500[200];
    const unsigned twiddleStep = MF_NENV/length;
    for (unsigned k = 0; k < part; ++k) {
        Complex value[5];
        value[0] = output[k];
        for (unsigned branch = 1; branch < 5; ++branch) {
            const Complex x = output[branch*part+k];
            const unsigned phase = branch*k*twiddleStep;
            const double cosine = mf_cos500[phase], sine = mf_sin500[phase];
            value[branch] = {x.real*cosine+x.imaginary*sine,
                             x.imaginary*cosine-x.real*sine};
        }
        const Complex sum14 = {value[1].real+value[4].real,
                               value[1].imaginary+value[4].imaginary};
        const Complex sum23 = {value[2].real+value[3].real,
                               value[2].imaginary+value[3].imaginary};
        const Complex diff14 = {value[1].real-value[4].real,
                                value[1].imaginary-value[4].imaginary};
        const Complex diff23 = {value[2].real-value[3].real,
                                value[2].imaginary-value[3].imaginary};
        const Complex even1 = {value[0].real+c1*sum14.real+c2*sum23.real,
                               value[0].imaginary+c1*sum14.imaginary+c2*sum23.imaginary};
        const Complex even2 = {value[0].real+c2*sum14.real+c1*sum23.real,
                               value[0].imaginary+c2*sum14.imaginary+c1*sum23.imaginary};
        const Complex odd1 = {s1*diff14.real+s2*diff23.real,
                              s1*diff14.imaginary+s2*diff23.imaginary};
        const Complex odd2 = {s2*diff14.real-s1*diff23.real,
                              s2*diff14.imaginary-s1*diff23.imaginary};
        output[k] = {value[0].real+sum14.real+sum23.real,
                     value[0].imaginary+sum14.imaginary+sum23.imaginary};
        output[k+part] = {even1.real+odd1.imaginary, even1.imaginary-odd1.real};
        output[k+2*part] = {even2.real+odd2.imaginary, even2.imaginary-odd2.real};
        output[k+3*part] = {even2.real-odd2.imaginary, even2.imaginary+odd2.real};
        output[k+4*part] = {even1.real-odd1.imaginary, even1.imaginary+odd1.real};
    }
}

void modulationFeatures(const float *y, float *out) {
    std::memset(work.globalMod, 0, sizeof(work.globalMod));
    const unsigned edges[] = {2, 8, 20, 40, 80, 150, 250};
    for (unsigned band = 0; band < MF_MOD_NB; ++band) {
        double bpState[8], lpState[4];
        for (unsigned i = 0; i < 8; ++i) bpState[i] = mf_bp_zi[band*8+i]*y[0];
        double mean = 0.0;
        for (unsigned i = 0; i < MF_WIN; ++i) {
            if ((i & 255U) == 0U) mannerYield();
            const double rectified = std::fabs(biquad(y[i], mf_bp_coef+20*band, bpState, 4));
            if (i == 0)
                for (unsigned s = 0; s < 4; ++s) lpState[s] = mf_lp_zi[s]*rectified;
            const double smooth = biquad(rectified, mf_lp_coef, lpState, 2);
            if (i % MF_MOD_DEC == 0) {
                const double value = std::log1p(std::fmax(smooth, 0.0)*100.0);
                work.envelope[i/MF_MOD_DEC] = value;
                mean += value;
            }
        }
        mean /= MF_NENV;
        for (unsigned i = 0; i < MF_NENV; ++i)
            work.envelope[i] = (work.envelope[i]-mean)*mf_hanning500[i];
        double total = 1e-10;
        // The exact 500-point FFT preserves the model's 1 Hz modulation bins.
        modulationFft(work.modulationFft, work.envelope, 1, MF_NENV);
        for (unsigned k = 0; k < MF_NMODBIN; ++k) {
            const double re = work.modulationFft[k].real, im = work.modulationFft[k].imaginary;
            work.modSpectrum[k] = std::sqrt(re*re+im*im);
            total += work.modSpectrum[k];
        }
        for (unsigned k = 0; k < MF_NMODBIN; ++k) {
            work.modSpectrum[k] /= total;
            work.globalMod[k] += work.modSpectrum[k]/MF_MOD_NB;
        }
        for (unsigned b = 0; b < 6; ++b) {
            double sum = 0.0;
            for (unsigned k = edges[b]; k < edges[b+1]; ++k) sum += work.modSpectrum[k];
            out[8*b+band] = float(sum);
        }
    }
    double total = 0.0, logSum = 0.0, centroid = 0.0;
    unsigned peak = 2;
    for (unsigned k = 2; k < MF_NMODBIN; ++k) {
        const double value = work.globalMod[k];
        total += value;
        logSum += std::log(value+1e-10);
        centroid += k*value;
        if (value > work.globalMod[peak]) peak = k;
    }
    if (total <= 0.0) {
        for (unsigned i = 48; i < 52; ++i) out[i] = 0.0f;
        return;
    }
    const double mean = total/249+1e-10;
    out[48] = float(peak);
    out[49] = float(work.globalMod[peak]/mean);
    out[50] = float(std::exp(logSum/249)/mean);
    out[51] = float(centroid/total);
}
} // namespace

bool mannerFeatures(const float *y, float out[126]) {
    if (!y || !out || !initializeFft()) return false;
    for (unsigned i = 0; i < MF_WIN; ++i)
        if (!std::isfinite(y[i])) return false;
    baseFeatures(y, out);
    modulationFeatures(y, out+74);
    for (unsigned i = 0; i < MF_NDIM; ++i)
        if (!std::isfinite(out[i])) return false;
    return true;
}
