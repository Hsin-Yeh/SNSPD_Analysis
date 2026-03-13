#!/usr/bin/env python3
"""
Fit all photon peak blocks using 4-Gaussian model with channel-specific config.
"""

import subprocess
import pickle
import json
import argparse
import re
import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from typing import Optional

TCSPC_ROOT = Path('/Users/ya/Documents/Projects/SNSPD/SNSPD_Analysis/SNSPD_Laser_measurements/TCSPC')
if str(TCSPC_ROOT) not in sys.path:
    sys.path.insert(0, str(TCSPC_ROOT))

from channel_config import load_channel_config
from channel_layout import channel_power_sweep_root

RAW_ROOT = Path('/Users/ya/SNSPD_rawdata/SMSPD_3/TCSPC')


def find_phu_file(channel: str, bias_label: str) -> Optional[Path]:
    sweep_power_dir = RAW_ROOT / channel / 'sweep_power'
    if not sweep_power_dir.exists():
        return None

    candidates = sorted(sweep_power_dir.glob(f'*_{bias_label}_*.phu'))
    if candidates:
        return candidates[0]

    return None


def multi_gaussian(x, *params):
    result = np.zeros_like(x, dtype=float)
    n_peaks = len(params) // 3
    for index in range(n_peaks):
        mu = params[3 * index]
        sigma = params[3 * index + 1]
        amplitude = params[3 * index + 2]
        result += amplitude * np.exp(-(x - mu) ** 2 / (2 * sigma ** 2))
    return result


def single_gaussian(x, mu, sigma, amplitude):
    return amplitude * np.exp(-(x - mu) ** 2 / (2 * sigma ** 2))


def load_histograms(phu_file: str):
    code = f"""
import sys
sys.path.insert(0, '/Users/ya/Documents/Projects/SNSPD/SNSPD_Analysis/SNSPD_Laser_measurements/TCSPC')
import pickle
from read_phu import read_phu_file

header, histograms = read_phu_file({phu_file!r}, verbose=False)
with open('/tmp/snspd_histograms.pkl', 'wb') as f:
    pickle.dump((header, histograms), f)
print('OK', flush=True)
"""

    print('Loading histograms...')
    result = subprocess.run(['/usr/bin/python3', '-c', code], capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    with open('/tmp/snspd_histograms.pkl', 'rb') as f:
        header, histograms = pickle.load(f)

    print(f'✓ Loaded {len(histograms)} histograms')
    return header, histograms


def main():
    parser = argparse.ArgumentParser(description='Fit photon peaks with channel-specific config')
    parser.add_argument('--channel', required=True, help='Channel label (e.g., 2-7, 1-8)')
    parser.add_argument('--bias', required=True, help='Bias voltage label (e.g., 70mV, 73mV)')
    parser.add_argument('--phu-file', default=None, help='Override PHU file path')
    args = parser.parse_args()

    channel = args.channel
    bias_label = args.bias
    config = load_channel_config(channel)

    phu_file = Path(args.phu_file) if args.phu_file else find_phu_file(channel, bias_label)
    if phu_file is None or not phu_file.exists():
        raise FileNotFoundError(f'PHU file not found for channel={channel}, bias={bias_label}')

    header, histograms = load_histograms(str(phu_file))

    fixed_means = np.array([75.2356, 75.3386, 75.4688, 75.5880])
    ref_sigmas_ns = np.array([26.168813883873177, 39.20289631645337, 53.72522602098534, 74.83036358945839]) / 1000

    power_root = channel_power_sweep_root(channel)
    analysis_summary_file = power_root / bias_label / 'analysis_summary.json'
    if not analysis_summary_file.exists():
        raise FileNotFoundError(f'analysis_summary.json not found: {analysis_summary_file}')

    with open(analysis_summary_file, 'r') as f:
        analysis_summary = json.load(f)
    powers_uw = analysis_summary.get('plot1_data', {}).get('powers_uw', [])

    resolution_s = header.get('MeasDesc_Resolution', 4e-12)
    curve_indices = header.get('HistResDscr_CurveIndex', {})

    t_min_ns, t_max_ns = config.get('time_window_ns', [75.0, 79.0])
    plot_max_ns = float(config.get('plot_max_ns', t_max_ns))
    max_block_id = int(config.get('max_block_id', 166))
    mean_tol_fraction = float(config.get('mean_tolerance_fraction', 0.001))
    sigma_tol_fraction = float(config.get('sigma_tolerance_fraction', 0.10))

    print('=' * 80)
    print(f'FITTING ALL BLOCKS ({channel}, {bias_label})')
    print(f'Config: TOA window={t_min_ns:.2f}-{t_max_ns:.2f} ns')
    print('=' * 80)

    results_all = {}

    for block_idx in range(len(histograms)):
        hist = histograms[block_idx]
        block_id = curve_indices.get(block_idx, block_idx)

        if block_id == 0 or block_id > max_block_id:
            continue

        power_idx = sum(1 for i in range(block_idx) if curve_indices.get(i, i) != 0)
        power_uw = powers_uw[power_idx] if power_idx < len(powers_uw) else 0.0

        bin_min = int(t_min_ns * 1e-9 / resolution_s)
        bin_max = int(t_max_ns * 1e-9 / resolution_s)
        if bin_max > len(hist):
            bin_max = len(hist)

        hist_roi = hist[bin_min:bin_max]
        time_bins_full = np.arange(len(hist_roi)) * resolution_s * 1e9 + (bin_min * resolution_s * 1e9)
        hist_trimmed = hist_roi
        time_trimmed = time_bins_full

        if len(hist_trimmed) < 10:
            continue

        initial_params = []
        bounds_lower = []
        bounds_upper = []

        amplitude_guesses = []
        for mu_ref in fixed_means:
            idx_closest = np.argmin(np.abs(time_trimmed - mu_ref))
            amplitude_guesses.append(max(float(hist_trimmed[idx_closest]), 100.0))

        for peak_index, mu_ref in enumerate(fixed_means):
            sigma_ref = ref_sigmas_ns[peak_index]
            sigma_init = sigma_ref
            mean_tol = mu_ref * mean_tol_fraction
            sigma_tol = sigma_ref * sigma_tol_fraction
            amp_init = amplitude_guesses[peak_index]

            initial_params.extend([mu_ref, sigma_init, amp_init])
            bounds_lower.extend([mu_ref - mean_tol, sigma_ref - sigma_tol, 0.0])
            bounds_upper.extend([mu_ref + mean_tol, sigma_ref + sigma_tol, amp_init * 5.0])

        try:
            popt, _ = curve_fit(
                multi_gaussian,
                time_trimmed,
                hist_trimmed,
                p0=initial_params,
                bounds=(bounds_lower, bounds_upper),
                maxfev=50000,
            )

            y_pred = multi_gaussian(time_trimmed, *popt)
            ss_res = np.sum((hist_trimmed - y_pred) ** 2)
            ss_tot = np.sum((hist_trimmed - np.mean(hist_trimmed)) ** 2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

            fit_results = {}
            for peak_index in range(len(fixed_means)):
                fit_results[peak_index] = {
                    'mu': float(popt[3 * peak_index]),
                    'sigma': float(popt[3 * peak_index + 1]),
                    'A': float(popt[3 * peak_index + 2]),
                }

            results_all[int(block_id)] = {
                'power': float(power_uw),
                'r_squared': float(r_squared),
                'params': fit_results,
                'popt': popt,
                'time_trimmed': time_trimmed,
                'hist_trimmed': hist_trimmed,
            }

            sigmas = [fit_results[i]['sigma'] * 1000 for i in range(4)]
            print(
                f"Block {block_id:3d} @ {power_uw:8.4f} µW | "
                f"σ: {sigmas[0]:6.2f}, {sigmas[1]:6.2f}, {sigmas[2]:6.2f}, {sigmas[3]:6.2f} ps | "
                f"R²: {r_squared:.6f}"
            )

        except Exception as error:
            print(f'Block {block_id:3d} @ {power_uw:8.4f} µW | FIT FAILED: {str(error)[:60]}')

    print('\n' + '=' * 80)
    print(f'Successfully fitted {len(results_all)} blocks')
    print('=' * 80)

    output_dir = power_root / bias_label / 'peak_fits_75p7'
    histograms_dir = output_dir / 'fitting_histograms'
    histograms_dir.mkdir(parents=True, exist_ok=True)
    toa_suffix = f"{t_min_ns:.1f}-{plot_max_ns:.1f}ns"

    for block_id in sorted(results_all.keys()):
        data = results_all[block_id]
        popt = data['popt']
        time_trimmed = data['time_trimmed']
        hist_trimmed = data['hist_trimmed']
        params = data['params']
        power_uw = data['power']
        r_squared = data['r_squared']

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [3, 1]})

        plot_end_bin = np.searchsorted(time_trimmed, plot_max_ns)
        if plot_end_bin == 0:
            plot_end_bin = len(time_trimmed)

        time_plot = time_trimmed[:plot_end_bin]
        hist_plot = hist_trimmed[:plot_end_bin]
        y_pred_plot = multi_gaussian(time_plot, *popt)

        ax1.plot(time_plot, hist_plot, 'o-', markersize=3, linewidth=1.2, label='Data', color='steelblue', alpha=0.8)
        ax1.plot(time_plot, y_pred_plot, '-', linewidth=2.5, label='Multi-Gaussian Fit', color='red', alpha=0.9)

        colors_comp = plt.cm.Set2(np.linspace(0, 1, 4))
        for peak_index in range(4):
            mu = params[peak_index]['mu']
            sigma = params[peak_index]['sigma']
            amplitude = params[peak_index]['A']
            component = single_gaussian(time_plot, mu, sigma, amplitude)
            n_label = 4 - peak_index
            ax1.plot(time_plot, component, '--', linewidth=1.8, alpha=0.5, color=colors_comp[peak_index], label=f'n={n_label}')

        ax1.set_xlabel('TOA (ns)', fontsize=12, weight='bold')
        ax1.set_ylabel('Counts', fontsize=12, weight='bold')
        ax1.legend(fontsize=9, loc='upper right', ncol=2)
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim([t_min_ns, plot_max_ns])

        residuals = hist_plot - y_pred_plot
        ax2.plot(time_plot, residuals, 'o-', markersize=3, linewidth=1.2, color='darkgreen', alpha=0.7)
        ax2.axhline(0, color='red', linestyle='--', linewidth=1.5, alpha=0.5)
        ax2.set_xlabel('TOA (ns)', fontsize=12, weight='bold')
        ax2.set_ylabel('Residuals', fontsize=12, weight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim([t_min_ns, plot_max_ns])

        plt.tight_layout()
        output_file = histograms_dir / f'block_{block_id:03d}_fit_75p7_{toa_suffix}.png'
        fig.savefig(output_file, dpi=120, bbox_inches='tight')
        plt.close(fig)

    summary_file = output_dir / 'fit_results_summary.json'
    summary_dict = {}
    for block_id in sorted(results_all.keys()):
        data = results_all[block_id]
        summary_dict[str(block_id)] = {
            'power_uw': data['power'],
            'r_squared': data['r_squared'],
            'sigmas_ps': [data['params'][i]['sigma'] * 1000 for i in range(4)],
            'mus_ns': [data['params'][i]['mu'] for i in range(4)],
            'amplitudes': [data['params'][i]['A'] for i in range(4)],
        }

    with open(summary_file, 'w') as f:
        json.dump(summary_dict, f, indent=2)

    print(f'✓ Saved summary: {summary_file}')


if __name__ == '__main__':
    main()
