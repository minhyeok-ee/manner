"""Fit a 64-tap controller to a single quiet point using two synchronous 4-channel WAVs.

Use primary (target source only) and secondary (speaker probe only) captures from
the same configuration with their .wav.json sidecars. Keep microphone positions,
amplifier volume and room geometry fixed throughout calibration and operation.
Python dependencies: numpy and scipy. Example:

    python anc_fit.py primary.wav secondary.wav --output booth_filter.json

Positive reduction_dB means lower predicted sound pressure at the error mic.
Measure actual attenuation at that microphone with control OFF and ON.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import fft, linalg, signal
from scipy.io import wavfile


TAPS = 64
BAND_HZ = (150, 3000)
NFFT = 8192
PATH_TAPS = 3072
MAX_L1_Q15 = 16384
MAX_LOOP_GAIN = 0.45


def load_recording(path, mode):
    meta = json.loads(Path(str(path) + ".json").read_text(encoding="utf-8-sig"))
    if meta.get("mode") != mode:
        raise ValueError(f"{path}: sidecar must identify {mode} capture")
    keys = ("sample_rate_hz", "digital_delay_frames", "ref_channel", "error_channel",
            "feedback_channel", "dropped_frames")
    if any(type(meta.get(k)) is not int for k in keys):
        raise ValueError(f"{path}: missing or invalid integer capture metadata")
    ref, err = meta["ref_channel"], meta["error_channel"]
    if ref == err or not (1 <= ref <= 4 and 1 <= err <= 4):
        raise ValueError(f"{path}: reference and error must be distinct channels 1..4")
    if meta["feedback_channel"] != min(set(range(1, 5)) - {ref, err}):
        raise ValueError(f"{path}: feedback channel does not match probe mapping")
    fs, raw = wavfile.read(path)
    if (fs != meta["sample_rate_hz"] or not 32000 <= fs <= 64000
            or not 0 <= meta["digital_delay_frames"] < PATH_TAPS
            or meta["dropped_frames"] != 0):
        raise ValueError(f"{path}: sample rate, delay or frame continuity check failed")
    if raw.ndim != 2 or raw.shape[1] != 4 or raw.dtype != np.int16 or len(raw) < 3 * fs:
        raise ValueError(f"{path}: need at least 3 seconds of four-channel PCM16")
    channels = [ref, err] if mode == "primary" else [ref, err, meta["feedback_channel"]]
    data = raw[:, np.asarray(channels) - 1].astype(float) / 32768
    if np.any(np.abs(data) >= 32767 / 32768):
        raise ValueError(f"{path}: clipped channel, repeat capture at lower level")
    return meta, data


def split(data):
    # Independent non-overlapping time intervals, including room/filters' settling time.
    cut = int(len(data) * 0.60)
    return data[:cut], data[cut + PATH_TAPS:]


def spectra(x, y, fs):
    settings = dict(fs=fs, nperseg=NFFT, noverlap=NFFT // 2, detrend="constant")
    freq, xx = signal.welch(x, **settings)
    _, yy = signal.welch(y, **settings)
    _, xy = signal.csd(x, y, **settings)  # conj(X) Y
    band = (freq >= BAND_HZ[0]) & (freq <= BAND_HZ[1])
    coherence = np.clip(abs(xy)**2 / np.maximum(xx * yy, 1e-40), 0, 1)
    weighted_coherence = np.average(coherence[band], weights=np.maximum(yy[band], 1e-30))
    return xx, yy, xy, weighted_coherence


def path_model(probe, mic, fs):
    xx, yy, xy, coh = spectra(probe, mic, fs)
    if np.std(probe) < 8 / 32768 or np.std(mic) < 1 / 32768:
        raise ValueError("probe or acoustic response too quiet")
    # The firmware emits broadband noise. Reject a tone posing as a path probe.
    usable = xx[2:-2]
    if np.percentile(usable, 10) < np.percentile(usable, 90) * 0.02:
        raise ValueError("speaker probe does not cover the measured bandwidth")
    impulse = np.fft.irfft(xy / (xx + max(xx) * 1e-4))[:PATH_TAPS].copy()
    impulse[-256:] *= np.linspace(1, 0, 256)
    # A weak acoustic feedback response can be buried in room noise. Total
    # recorded output power includes that noise. Keep this conservative
    # amplitude envelope in addition to the coherent path estimate.
    total_amplitude = np.sqrt(yy / np.maximum(xx, 1e-30))
    return impulse, float(coh), total_amplitude


def filtered(x, taps):
    return signal.oaconvolve(x, taps)[:len(x)]


def db_reduction(before, after):
    base = float(np.dot(before, before))
    if base <= len(before) * (1 / 32768)**2:
        raise ValueError("held-out error reference has too little energy")
    return float(10 * np.log10(base / max(float(np.dot(after, after)), base * 1e-14)))


def normal_equations(x, d):
    # Causal design columns are x[t], x[t-1], ..., x[t-63]; never look ahead.
    n = len(x)
    if np.std(d) < 1 / 32768:
        raise ValueError("training target has too little energy")
    ac = signal.correlate(x, x, method="fft")[n-1:n-1+TAPS]
    cross = signal.correlate(d, x, method="fft")[n-1:n-1+TAPS]
    scale = float(np.dot(d, d))
    return linalg.toeplitz(ac / scale), -cross / scale


def target_filter(primary, secondary, sos):
    x, d = (primary - primary.mean(axis=0)).T
    xf = filtered(x, secondary)
    # Same causal band filter on both signals; include fullband power to penalize spillover.
    a, b = normal_equations(xf[PATH_TAPS:], d[PATH_TAPS:])
    ab, bb = normal_equations(signal.sosfilt(sos, xf)[PATH_TAPS:],
                              signal.sosfilt(sos, d)[PATH_TAPS:])
    a += ab
    b += bb
    a.flat[::TAPS + 1] += max(1e-12, a[0, 0] * 0.005)
    return linalg.solve(a, b, assume_a="pos")


def quantize(w, feedback_models):
    # In addition to bounded digital gain, check measured acoustic feedback F.
    # Split-to-split variation is a calibration margin, not a stability certificate.
    fa, fb = (np.fft.rfft(p, 2*NFFT) for p in feedback_models)
    bound = np.maximum(abs(fa), abs(fb)) + 2 * abs(fa - fb)
    loop = np.max(bound * abs(np.fft.rfft(w, 2*NFFT)))
    scale = min(1.0, 0.5 / max(np.linalg.norm(w, 1), 1e-12),
                MAX_LOOP_GAIN / max(loop, 1e-12))
    # Truncation toward zero also keeps the integer L1 bound exact.
    q = np.trunc(w * scale * 32768).astype(int)
    loop = float(np.max(bound * abs(np.fft.rfft(q / 32768, 2*NFFT))))
    if sum(abs(q)) > MAX_L1_Q15 or loop >= 0.5:
        raise ValueError("quantized controller exceeds measured loop-gain or gain margin")
    return q, loop


def predict_closed_loop(x, d, w, s, f):
    # x = primary_ref + F*u, u = W*x, error = primary_error + S*u.
    # Padding allows transients to decay before the FFT's periodic boundary.
    n = fft.next_fast_len(len(x) + 32 * (len(s) + len(w)))
    W = fft.rfft(w, n)
    loop = W * fft.rfft(f, n)
    if max(abs(loop)) >= 0.5:
        raise ValueError("feedback path is too strong for this controller")
    command = fft.rfft(x, n) * W / (1 - loop)
    drive_peak = float(np.max(abs(fft.irfft(command, n)[:len(x)])))
    correction = fft.irfft(command * fft.rfft(s, n), n)[:len(x)]
    return d + correction, drive_peak


def evaluate(primary, secondary, fs):
    pt, pv = split(primary)
    st, sv = split(secondary)
    sos = signal.butter(4, BAND_HZ, btype="bandpass", fs=fs, output="sos")
    models = []
    for part in (st, sv):
        probe, err, ref = (part - part.mean(axis=0)).T
        s, sc, _ = path_model(probe, err, fs)
        f, fc, feedback_total = path_model(probe, ref, fs)
        models.append((s, f, sc, fc, feedback_total))
    s, f = models[0][:2]
    probe, err, ref = (sv - sv.mean(axis=0)).T
    def in_band(v):
        return signal.sosfilt(sos, v)[PATH_TAPS:]
    quality = db_reduction(in_band(err), in_band(err - filtered(probe, s)))
    feedback_quality = db_reduction(in_band(ref), in_band(ref - filtered(probe, f)))
    q, loop = quantize(target_filter(pt, s, sos), [row[1] for row in models])
    controller_gain = abs(np.fft.rfft(q / 32768, NFFT))
    feedback_noise_bound = 3 * float(np.max(controller_gain * np.maximum(models[0][4], models[1][4])))
    # Evaluate the integer taps against unseen primary audio AND two estimates of
    # the acoustic paths. Each validation half must show the desired effect.
    full_scores, band_scores, peaks = [], [], []
    for part in np.array_split(pv, 2):
        x, d = (part - part.mean(axis=0)).T
        for s, f, _, _, _ in models:
            e, peak = predict_closed_loop(x, d, q / 32768, s, f)
            peaks.append(peak)
            full_scores.append(db_reduction(d[PATH_TAPS:], e[PATH_TAPS:]))
            band_scores.append(db_reduction(in_band(d), in_band(e)))
    primary_coh = spectra(pv[:, 0], pv[:, 1], fs)[3]
    metrics = dict(band_hz=list(BAND_HZ), heldout_primary_coherence=float(primary_coh),
                   heldout_secondary_coherence=models[1][2], heldout_feedback_coherence=models[1][3],
                   secondary_model_fit_db=quality, feedback_model_fit_db=feedback_quality,
                   measured_loop_gain_bound=loop, measured_total_feedback_margin=feedback_noise_bound,
                   predicted_band_reduction_db=min(band_scores),
                   predicted_fullband_reduction_db=min(full_scores), predicted_drive_peak_fs=max(peaks))
    reasons = []
    if min(models[0][2], models[1][2]) < 0.55 or quality < 3:
        reasons.append("speaker-to-error path validation failed")
    feedback_identified = min(models[0][3], models[1][3]) >= 0.35 and feedback_quality >= 1
    if not feedback_identified and feedback_noise_bound > 0.08:
        reasons.append("speaker-to-reference path validation failed")
    if primary_coh < 0.25:
        reasons.append("target reference and error recordings have low coherence")
    if min(band_scores) < 1.0 or min(full_scores) < 0.25:
        reasons.append("insufficient held-out predicted reduction")
    if max(peaks) > 0.12:  # Firmware clamps at 4096/32768 even with a valid FIR.
        reasons.append("predicted control signal reaches the firmware output limiter")
    return q.tolist(), metrics, reasons


def evaluate_gain(primary, secondary, fs, taps, metrics, gain_db):
    """Recheck explicit bench gain against the actual held-out sound/feedback.

    This is a bounded experimental-output check, not attenuation validation.
    Keep the original Q15 taps: firmware scales their output after the FIR.
    One extra Q15 multiplier step covers its nearest rounding and float parser.
    """
    if not math.isfinite(gain_db) or not 0 <= gain_db <= 18:
        raise ValueError("ANC trial gain must be finite and between 0 and 18 dB")
    if (len(taps) != TAPS or not any(taps) or sum(map(abs, taps)) > MAX_L1_Q15
            or any(type(t) is not int or not -32768 <= t <= 32767 for t in taps)):
        raise ValueError("ANC trial gain requires the checked original 64 Q15 taps")
    gain = 10.0 ** (gain_db / 20.0)
    checked_gain = (math.ceil(gain * 32768) + 1) / 32768
    base_loop = metrics["measured_loop_gain_bound"]
    if not math.isfinite(base_loop) or base_loop < 0:
        raise ValueError("Measured feedback loop bound is missing or invalid")
    loop_bound = base_loop * checked_gain
    if loop_bound >= MAX_LOOP_GAIN:
        limit = min(18.0, 20 * math.log10(MAX_LOOP_GAIN / max(base_loop, 1e-30)))
        raise ValueError(f"ANC +{gain_db:g} dB exceeds measured feedback margin: "
                         f"{loop_bound:.4f} >= {MAX_LOOP_GAIN:.2f}; choose below {limit:.2f} dB")
    _, pv = split(primary)
    st, sv = split(secondary)
    models = []
    for part in (st, sv):
        probe, err, ref = (part - part.mean(axis=0)).T
        s = path_model(probe, err, fs)[0]
        f = path_model(probe, ref, fs)[0]
        models.append((s, f))
    w = np.asarray(taps, dtype=float) * checked_gain / 32768
    peaks, full_scores, band_scores = [], [], []
    sos = signal.butter(4, BAND_HZ, btype="bandpass", fs=fs, output="sos")
    for part in np.array_split(pv, 2):
        x, d = (part - part.mean(axis=0)).T
        for s, f in models:
            # Both independently fitted feedback paths participate in 1/(1-WF).
            e, peak = predict_closed_loop(x, d, w, s, f)
            peaks.append(peak)
            # Firmware preserves DC. Include the original held-out reference
            # as well as centered acoustic data when checking the output peak.
            _, raw_peak = predict_closed_loop(part[:, 0], part[:, 1], w, s, f)
            peaks.append(raw_peak)
            full_scores.append(db_reduction(d[PATH_TAPS:], e[PATH_TAPS:]))
            band_scores.append(db_reduction(signal.sosfilt(sos, d)[PATH_TAPS:],
                                            signal.sosfilt(sos, e)[PATH_TAPS:]))
    # Fixed-point FIR truncation and final DAC rounding get extra headroom;
    # this supplements, rather than replaces, the four closed-loop simulations.
    rounding_headroom = (checked_gain + 1) / (32768 * (1 - loop_bound))
    predicted_peak = max(peaks) + rounding_headroom
    result = dict(requested_gain_db=float(gain_db), checked_multiplier=checked_gain,
                  measured_loop_gain_bound=loop_bound, loop_limit=MAX_LOOP_GAIN,
                  predicted_drive_peak_fs=predicted_peak, peak_limit_fs=0.12,
                  modeled_drive_peak_fs=max(peaks), rounding_headroom_fs=rounding_headroom,
                  predicted_band_reduction_db=min(band_scores),
                  predicted_fullband_reduction_db=min(full_scores),
                  heldout_cases=len(peaks))
    if any(not math.isfinite(value) for value in result.values()):
        raise ValueError("Amplified ANC prediction contains a nonfinite value")
    if predicted_peak > 0.12:
        raise ValueError(f"ANC +{gain_db:g} dB predicted peak {predicted_peak:.4f} FS "
                         "exceeds 0.12 FS output headroom; choose a lower gain")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("primary", type=Path)
    parser.add_argument("secondary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError("output already exists; choose a new profile filename")
        pm, primary = load_recording(args.primary, "primary")
        sm, secondary = load_recording(args.secondary, "secondary")
        keys = ("sample_rate_hz", "digital_delay_frames", "ref_channel", "error_channel", "feedback_channel")
        if any(pm[k] != sm[k] for k in keys):
            raise ValueError("calibrations were made with different settings")
        taps, metrics, reasons = evaluate(primary, secondary, pm["sample_rate_hz"])
        print(json.dumps(metrics, indent=2, allow_nan=False))
        if reasons:
            raise ValueError("; ".join(reasons))
        profile = {"schema": 1, "validated": True, **{k: pm[k] for k in keys},
                   "taps_q15": taps, "offline_validation": metrics}
        payload = json.dumps(profile, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(payload)
    except (OSError, ValueError, linalg.LinAlgError) as exc:
        print(f"Calibration rejected: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {args.output}. Verify physical attenuation at the error microphone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
