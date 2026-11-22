"""Causal measured-path resonator calibration. Run beside detector/anc_fit.py.

Fit first 50% of source capture, select on next25%, report untouched last25%.
No source-file lookup or future-reference waveform is used by the controller.
"""
import os

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse, json, hashlib
from pathlib import Path
import numpy as np
from scipy import signal, fft, linalg, optimize
import anc_fit as ac


def _rdb(x, y):
    return float(10 * np.log10(np.mean(x * x) / max(np.mean(y * y), 1e-30)))

def _basis(x, frequencies, width, fs, step=4):
    r = np.exp(-2 * np.pi * width / fs)
    a = []
    for f in frequencies:
        z = signal.lfilter([1 - r], [1, -r * np.exp(2j * np.pi * f / fs)], x)
        a.extend((z.real[ac.PATH_TAPS::step], z.imag[ac.PATH_TAPS::step]))
    return np.column_stack(a)

def _response_basis(freq, width, fs, grid, feedback=None, quantized=False):
    # h is the live-reference response; g is optional own-output neutralization.
    r = np.exp(-2 * np.pi * width / fs)
    zz = np.exp(-2j * np.pi * grid / fs)
    hh = []
    gg = []
    for f in freq:
        p = r * np.exp(2j * np.pi * f / fs)
        b = 1 - r
        if quantized:
            p = complex(np.float32(p.real), np.float32(p.imag))
            b = float(np.float32(b))
        a = b / (1 - p * zz)
        c = b / (1 - p.conjugate() * zz)
        hr = (a + c) / 2
        hi = (a - c) / 2j
        hh.extend((hr, hi))
        fc = (
            0j
            if feedback is None
            else sum(feedback * np.exp(-2j * np.pi * f / fs * np.arange(len(feedback))))
        )
        if quantized:
            fc = complex(np.float32(fc.real), np.float32(fc.imag))
        gg.extend((fc.real * hr - fc.imag * hi, fc.imag * hr + fc.real * hi))
    return (np.column_stack(hh), np.column_stack(gg))

def _optimize(gram, rhs, unit_scale, h, g, fa, fb):
    # Convex per-frequency disks include variation between measured path splits.
    matrices = [(fa[:, None] * h - g) * unit_scale, (fb[:, None] * h - g) * unit_scale]
    uncertainty = (fa - fb)[:, None] * h * unit_scale
    initial = linalg.solve(gram, rhs, assume_a='pos')
    active = set(np.linspace(0, len(fa) - 1, 100, dtype=int))

    def values(v, idx):
        u = uncertainty[idx] @ v
        return np.r_[
            0.44 - abs(matrices[0][idx] @ v) - 2 * abs(u),
            0.44 - abs(matrices[1][idx] @ v) - 2 * abs(u),
        ]

    def jac(v, idx):
        un = uncertainty[idx]
        uv = un @ v
        uj = (un * np.conj(uv)[:, None]).real / np.maximum(abs(uv)[:, None], 1e-20)
        return np.vstack([
            -(
                (m[idx] * np.conj(m[idx] @ v)[:, None]).real
                / np.maximum(abs(m[idx] @ v)[:, None], 1e-20)
            )
            - 2 * uj
            for m in matrices
        ])

    for iteration in range(12):
        idx = np.asarray(sorted(active))
        result = optimize.minimize(
            lambda v: 0.5 * v @ gram @ v - rhs @ v,
            initial,
            jac=lambda v: gram @ v - rhs,
            method='SLSQP',
            constraints=[{
                'type': 'ineq',
                'fun': lambda v: values(v, idx),
                'jac': lambda v: jac(v, idx),
            }],
            options={'maxiter': 200, 'ftol': 1e-11},
        )
        initial = result.x
        errs = values(initial, np.arange(len(fa))).reshape(2, -1).min(axis=0)
        if errs.min() > -1e-06:
            break
        active.update(np.argsort(errs)[:30].tolist())
    return (
        initial * unit_scale,
        dict(
            solver_success=bool(result.success),
            message=str(result.message),
            iterations=iteration + 1,
            constraint_points=len(active),
            constraint_residual=float(errs.min()),
        ),
    )

def calibrate(primary, secondary, compensate=False, progress=True):
    pm, p = ac.load_recording(primary, 'primary')
    sm, s = ac.load_recording(secondary, 'secondary')
    for key in (
        'sample_rate_hz',
        'digital_delay_frames',
        'ref_channel',
        'error_channel',
        'feedback_channel',
    ):
        if pm[key] != sm[key]:
            raise ValueError('Calibration metadata mismatch: ' + key)
    fs = pm['sample_rate_hz']
    n = len(p)
    cut = n // 2
    middle = 3 * n // 4
    # x is the live reference; d is the source-only target microphone signal.
    x = p[:, 0].copy()
    d = p[:, 1] - p[:cut, 1].mean()
    paths = []
    for part in ac.split(s):
        part = part - part.mean(axis=0)
        sec, coh, _ = ac.path_model(part[:, 0], part[:, 1], fs)
        feed, fcoh, _ = ac.path_model(part[:, 0], part[:, 2], fs)
        paths.append((sec, feed, coh, fcoh))
    frequency, psd = signal.welch(d[:cut], fs=fs, nperseg=65536, noverlap=32768)
    peaks, _ = signal.find_peaks(psd, distance=round(25 / (frequency[1] - frequency[0])))
    peaks = [i for i in peaks if 150 <= frequency[i] <= 3000]
    peaks = sorted(peaks, key=lambda i: psd[max(0, i - 10):i + 11].sum(), reverse=True)[:16]
    frequencies = frequency[peaks]
    sos = signal.butter(4, [150, 3000], btype='bandpass', fs=fs, output='sos')
    sv = ac.split(s)[1]
    secondary_fit = _rdb(
        signal.sosfilt(sos, sv[:, 1])[ac.PATH_TAPS:],
        signal.sosfilt(
            sos, sv[:, 1] - ac.filtered(sv[:, 0], paths[0][0])
        )[ac.PATH_TAPS:],
    )
    feedback_fit = _rdb(
        signal.sosfilt(sos, sv[:, 2])[ac.PATH_TAPS:],
        signal.sosfilt(
            sos, sv[:, 2] - ac.filtered(sv[:, 0], paths[0][1])
        )[ac.PATH_TAPS:],
    )
    if min((row[2] for row in paths)) < 0.55 or secondary_fit < 3:
        raise ValueError('Speaker-to-error calibration failed independent path validation')
    if min((row[3] for row in paths)) < 0.35 or feedback_fit < 1:
        raise ValueError('Speaker-to-reference feedback calibration is not reliable enough')
    dband = signal.sosfilt(sos, d)
    xf = ac.filtered(x[:cut], paths[0][0])
    yy = -d[ac.PATH_TAPS:cut:4]
    yb = -signal.sosfilt(sos, d[:cut])[ac.PATH_TAPS::4]
    yscale = np.std(yb)
    yy /= yscale
    yb /= yscale
    nfft = fft.next_fast_len(n + 2 * fs)
    ff = fft.rfftfreq(nfft, 1 / fs)
    X = fft.rfft(x, nfft)
    S = [fft.rfft(row[0], nfft) for row in paths]
    F = [fft.rfft(row[1], nfft) for row in paths]
    windows = {
        'train': slice(ac.PATH_TAPS, cut),
        'selection': slice(cut + ac.PATH_TAPS, middle),
        'test': slice(middle + ac.PATH_TAPS, None),
    }

    def evaluate(w, g, fr):
        rows = []
        residual = max(
            np.max(abs(w * F[0] - g) + 2 * abs(w * (F[0] - F[1]))),
            np.max(abs(w * F[1] - g) + 2 * abs(w * (F[0] - F[1]))),
        )
        for k in range(2):
            u = fft.irfft(w * X / (1 + g - w * F[k]), nfft)[:n]
            e = d + ac.filtered(u, paths[k][0])
            eb = signal.sosfilt(sos, e)
            row = {'path_split': k, 'windows': {}, 'narrow_bands': []}
            for name, sl in windows.items():
                row['windows'][name] = {
                    'band_reduction_db': _rdb(dband[sl], eb[sl]),
                    'full_reduction_db': _rdb(d[sl], e[sl]),
                    'drive_peak_fs': float(abs(u[sl]).max()),
                }
            for hz in fr:
                ns = signal.butter(3, [max(80, hz - 15), hz + 15], btype='bandpass', fs=fs, output='sos')
                a = signal.sosfilt(ns, d)[windows['test']]
                b = signal.sosfilt(ns, e)[windows['test']]
                row['narrow_bands'].append({
                    'center_hz': float(hz),
                    'half_width_hz': 15,
                    'test_reduction_db': _rdb(a, b),
                    'test_target_band_energy_fraction': float(
                        np.mean(a * a) / np.mean(dband[windows['test']] ** 2)
                    ),
                })
            rows.append(row)
        return dict(
            feedback_residual_bound=float(residual),
            results=rows,
            selection_worst_band_db=min(
                r['windows']['selection']['band_reduction_db'] for r in rows
            ),
            test_worst_band_db=min(
                r['windows']['test']['band_reduction_db'] for r in rows
            ),
            max_drive_peak_fs=max(
                r['windows'][win]['drive_peak_fs'] for r in rows for win in windows
            ),
        )

    candidates = []
    for width in (3, 8, 20, 50):
        a0 = _basis(xf, frequencies, width, fs)
        ab0 = _basis(signal.sosfilt(sos, xf), frequencies, width, fs)
        for count in (4, 8, 16):
            fr = frequencies[:count]
            cols = 2 * len(fr)
            a = a0[:, :cols]
            ab = ab0[:, :cols]
            norm = np.sqrt(np.mean(a * a + ab * ab, axis=0)) + 1e-30
            a = a / norm
            ab = ab / norm
            gram = (0.25 * a.T @ a + ab.T @ ab) / len(a) + np.eye(cols) * 0.001
            rhs = (0.25 * a.T @ yy + ab.T @ yb) / len(a)
            grid = np.unique(np.r_[
                np.linspace(0, fs / 2, 16385),
                np.concatenate([np.arange(f - 60, f + 60, 0.25) for f in fr]),
            ])
            h, g = _response_basis(fr, width, fs, grid, paths[0][1] if compensate else None)
            fa = signal.freqz(paths[0][1], worN=grid, fs=fs)[1]
            fb = signal.freqz(paths[1][1], worN=grid, fs=fs)[1]
            coeff, optimization = _optimize(gram, rhs, yscale / norm, h, g, fa, fb)
            hfull, gfull = _response_basis(
                fr, width, fs, ff,
                paths[0][1] if compensate else None,
                quantized=True,
            )
            coeff = coeff.astype(np.float32).astype(float)
            w = hfull @ coeff
            gg = gfull @ coeff
            # Training-only drive safeguard: held-out samples never tune this scale.
            scale = 1.0
            for _ in range(5):
                train_peak = max(
                    np.max(abs(fft.irfft(w * X / (1 + gg - w * f), nfft)[:cut]))
                    for f in F
                )
                if train_peak <= 0.1:
                    break
                factor = min(0.95, 0.1 / train_peak)
                scale *= factor
                coeff = (coeff * factor).astype(np.float32).astype(float)
                w = hfull @ coeff
                gg = gfull @ coeff
            result = evaluate(w, gg, fr)
            result.update(
                width_hz=width,
                count=len(fr),
                frequencies_hz=fr.tolist(),
                coefficients=coeff.tolist(),
                compensation=bool(compensate),
                training_drive_scale=scale,
                optimization=optimization,
            )
            candidates.append(result)
            if progress:
                print(
                    json.dumps({
                        key: result[key]
                        for key in (
                            'width_hz', 'count', 'compensation',
                            'feedback_residual_bound', 'selection_worst_band_db',
                            'test_worst_band_db', 'max_drive_peak_fs',
                        )
                    }),
                    flush=True,
                )
            del hfull, gfull
    eligible = [
        c for c in candidates
        if c['feedback_residual_bound'] <= 0.45
        and max(r['windows']['selection']['drive_peak_fs'] for r in c['results']) <= 0.12
    ]
    if not eligible:
        raise ValueError('No controller passed measured loop and selection drive limits')
    best = max(eligible, key=lambda c: c['selection_worst_band_db'])
    if (
        best['selection_worst_band_db'] < 0.05
        or best['test_worst_band_db'] <= 0
        or best['max_drive_peak_fs'] > 0.12
    ):
        raise ValueError(
            'Selected candidate did not independently demonstrate bounded predicted improvement'
        )
    r = np.exp(-2 * np.pi * best['width_hz'] / fs)
    rows = []
    for hz, wr, wi in zip(best['frequencies_hz'], best['coefficients'][::2], best['coefficients'][1::2]):
        pole = r * np.exp(2j * np.pi * hz / fs)
        fvalue = (
            sum(paths[0][1] * np.exp(-2j * np.pi * hz / fs * np.arange(ac.PATH_TAPS)))
            if compensate else 0j
        )
        rows.append({
            k: float(np.float32(v))
            for k, v in dict(
                p_real=pole.real,
                p_imag=pole.imag,
                b=1 - r,
                w_real=wr,
                w_imag=wi,
                feedback_real=fvalue.real,
                feedback_imag=fvalue.imag,
            ).items()
        })
    return dict(
        schema='predictive_resonator_v1',
        sample_rate_hz=fs,
        ref_channel=pm['ref_channel'],
        error_channel=pm['error_channel'],
        digital_delay_frames=pm['digital_delay_frames'],
        band_hz=[150, 3000],
        requires_feedback_neutralization=bool(compensate),
        source_chronological_split=[0.5, 0.25, 0.25],
        rows=rows,
        selected=best,
        candidates=candidates,
        path_validation=dict(
            secondary_heldout_fit_db=secondary_fit,
            feedback_heldout_fit_db=feedback_fit,
            secondary_coherence=[row[2] for row in paths],
            feedback_coherence=[row[3] for row in paths],
        ),
        physically_validated=False,
        source_hashes={
            str(Path(path).name): hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in (primary, secondary)
        },
        limitations=(
            'Offline predicted cancellation only. The final chronological quarter is not '
            'used for fitting or hyperparameter selection. S/F include the hardware delay '
            'once. Neutralized variant requires own-output resonator states and exact '
            'algebraic loop handling.'
        ),
    )

def compact_profile(result):
    if result['requires_feedback_neutralization']:
        raise ValueError(
            'Current O/I/J firmware does not implement feedback-neutralized oscillator rows'
        )
    best = result['selected']
    return dict(
        schema='urine-osc-anc-v1',
        sample_rate_hz=result['sample_rate_hz'],
        digital_delay_frames=result['digital_delay_frames'],
        ref_channel=result['ref_channel'],
        error_channel=result['error_channel'],
        meter_band_hz=result['band_hz'],
        sections=[
            [r[k] for k in ('p_real', 'p_imag', 'b', 'w_real', 'w_imag')]
            for r in result['rows']
        ],
        validation=dict(
            loop_bound=best['feedback_residual_bound'],
            drive_peak_fs=best['max_drive_peak_fs'],
            selection_band_reduction_db=best['selection_worst_band_db'],
            holdout_band_reduction_db=best['test_worst_band_db'],
        ),
        calibration_sha256s=result['source_hashes'],
        physically_validated=False,
        note=(
            'Weights include all model scaling and are IEEEfloat32. Current/past live '
            'reference drives all states; no source playback lookup. Reported reduction '
            'is an offline prediction, not measured physical cancellation.'
        ),
    )

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--primary', required=True, type=Path)
    p.add_argument('--secondary', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--compact-output', type=Path)
    p.add_argument('--compensate', action='store_true')
    a = p.parse_args()
    out = calibrate(a.primary, a.secondary, a.compensate)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2, allow_nan=False), encoding='utf8')
    if a.compact_output:
        a.compact_output.parent.mkdir(parents=True, exist_ok=True)
        a.compact_output.write_text(
            json.dumps(compact_profile(out), indent=2, allow_nan=False), encoding='utf8'
        )
    print('SELECTED', json.dumps(out['selected']), flush=True)
if __name__ == '__main__':
    main()
