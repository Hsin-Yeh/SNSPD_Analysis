#!/usr/bin/env python3
"""
Channel 1-5 exploratory photon-peak fit for block 145 (first test).

- Uses user-provided 9 peak means near 15-18 ns
- Fits a 9-Gaussian model in the channel TOA window
- Saves one plot and one JSON summary
"""

import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

TCSPC_ROOT = Path(__file__).resolve().parents[3]
ANALYSIS_ROOT = TCSPC_ROOT.parent
PHOTON_ROOT = TCSPC_ROOT / 'photon_peak_fitting'
if str(TCSPC_ROOT) not in sys.path:
    sys.path.insert(0, str(TCSPC_ROOT))
if str(PHOTON_ROOT) not in sys.path:
    sys.path.insert(0, str(PHOTON_ROOT))
if str(ANALYSIS_ROOT) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_ROOT))

from read_phu import read_phu_file
from channel_config import load_channel_config
from channel_layout import channel_power_sweep_root
from tcspc_paths import get_raw_root

RAW_DEFAULT = get_raw_root() / '1-5' / 'sweep_power' / 'SMSPD_3_1-5_20kHz_121mV_edge_20260319_1700.phu'


def multi_gaussian(x: np.ndarray, *params: float) -> np.ndarray:
    y = np.zeros_like(x, dtype=float)
    n_peaks = len(params) // 3
    for i in range(n_peaks):
        mu = params[3 * i]
        sigma = params[3 * i + 1]
        amp = params[3 * i + 2]
        y += amp * np.exp(-(x - mu) ** 2 / (2 * sigma ** 2))
    return y


def single_gaussian(x: np.ndarray, mu: float, sigma: float, amp: float) -> np.ndarray:
    return amp * np.exp(-(x - mu) ** 2 / (2 * sigma ** 2))


def fit_block(
    phu_file: Path,
    output_dir: Path,
    block_id_target: int,
    means_ns: list[float],
    mean_tol_ns: float,
    sigma_init_ns: float,
    sigma_min_ns: float,
    sigma_max_ns: float,
) -> None:
    plt.rcParams.update({
        'font.size': 14,
        'axes.labelsize': 16,
        'axes.titlesize': 16,
        'xtick.labelsize': 13,
        'ytick.labelsize': 13,
        'legend.fontsize': 13,
        'legend.title_fontsize': 12,
    })

    header, histograms = read_phu_file(str(phu_file), verbose=False)
    curve_indices = header.get('HistResDscr_CurveIndex', {})
    resolution_s = float(header.get('MeasDesc_Resolution', 4e-12))

    config = load_channel_config('1-5')
    t_min_ns, t_max_ns = [float(v) for v in config.get('time_window_ns', [14.0, 20.0])]

    target_hist = None
    for curve_idx, hist in enumerate(histograms):
        block_id = int(curve_indices.get(curve_idx, curve_idx))
        if block_id == block_id_target:
            target_hist = np.asarray(hist, dtype=float)
            break

    if target_hist is None:
        raise RuntimeError(f'Block {block_id_target} not found in {phu_file.name}')

    bin_min = int(t_min_ns * 1e-9 / resolution_s)
    bin_max = min(int(t_max_ns * 1e-9 / resolution_s), len(target_hist))
    hist_roi = target_hist[bin_min:bin_max]
    time_ns = np.arange(len(hist_roi), dtype=float) * resolution_s * 1e9 + (bin_min * resolution_s * 1e9)

    if len(hist_roi) < 20:
        raise RuntimeError(f'Insufficient points in TOA window: {len(hist_roi)}')

    initial = []
    lower = []
    upper = []

    for mu_ref in means_ns:
        idx = int(np.argmin(np.abs(time_ns - mu_ref)))
        amp_guess = max(float(hist_roi[idx]), 50.0)

        initial.extend([mu_ref, sigma_init_ns, amp_guess])
        lower.extend([mu_ref - mean_tol_ns, sigma_min_ns, 0.0])
        upper.extend([mu_ref + mean_tol_ns, sigma_max_ns, amp_guess * 8.0])

    popt, _ = curve_fit(
        multi_gaussian,
        time_ns,
        hist_roi,
        p0=initial,
        bounds=(lower, upper),
        maxfev=120000,
    )

    y_fit = multi_gaussian(time_ns, *popt)
    ss_res = float(np.sum((hist_roi - y_fit) ** 2))
    ss_tot = float(np.sum((hist_roi - np.mean(hist_roi)) ** 2))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    output_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 9), gridspec_kw={'height_ratios': [3, 1]})

    ax1.plot(time_ns, hist_roi, 'o', ms=3.0, alpha=0.75, label='Data')
    ax1.plot(time_ns, y_fit, '-', lw=2.4, alpha=0.9, label='9-Gaussian fit')

    colors = plt.cm.tab10(np.linspace(0, 1, len(means_ns)))
    for i, _ in enumerate(means_ns):
        mu = float(popt[3 * i])
        sigma = float(popt[3 * i + 1])
        amp = float(popt[3 * i + 2])
        ax1.plot(time_ns, single_gaussian(time_ns, mu, sigma, amp), '--', lw=1.4, color=colors[i], alpha=0.7)

    ax1.set_xlim(t_min_ns, t_max_ns)
    ax1.set_xlabel('TOA (ns)', fontsize=15)
    ax1.set_ylabel('Counts', fontsize=15)
    ax1.legend(loc='upper right', ncol=2, fontsize=12)

    residuals = hist_roi - y_fit
    ax2.plot(time_ns, residuals, '-', lw=1.3)
    ax2.axhline(0.0, color='red', ls='--', lw=1.2, alpha=0.7)
    ax2.set_xlim(t_min_ns, t_max_ns)
    ax2.set_xlabel('TOA (ns)', fontsize=15)
    ax2.set_ylabel('Residuals', fontsize=15)

    fig.tight_layout()

    plot_path = output_dir / f'block_{block_id_target:03d}_fit_1-5_9peaks_14.0-20.0ns.png'
    fig.savefig(plot_path, dpi=160, bbox_inches='tight')
    plt.close(fig)

    result = {
        'channel': '1-5',
        'phu_file': str(phu_file),
        'block_id': int(block_id_target),
        'time_window_ns': [t_min_ns, t_max_ns],
        'peak_means_input_ns': [float(v) for v in means_ns],
        'fit': {
            'r_squared': float(r_squared),
            'mus_ns': [float(popt[3 * i]) for i in range(len(means_ns))],
            'sigmas_ps': [float(popt[3 * i + 1] * 1000.0) for i in range(len(means_ns))],
            'amplitudes': [float(popt[3 * i + 2]) for i in range(len(means_ns))],
        },
        'plot_file': str(plot_path),
    }

    out_json = output_dir / f'block_{block_id_target:03d}_fit_1-5_9peaks_summary.json'
    with open(out_json, 'w') as f:
        json.dump(result, f, indent=2)

    print(f'✓ Saved plot: {plot_path}')
    print(f'✓ Saved summary: {out_json}')
    print(f'R² = {r_squared:.6f}')


def main() -> None:
    parser = argparse.ArgumentParser(description='Fit channel 1-5 block 145 with 9 user-defined peaks')
    parser.add_argument('--phu-file', type=Path, default=RAW_DEFAULT)
    parser.add_argument('--block-id', type=int, default=145)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--mean-tol-ns', type=float, default=0.06)
    parser.add_argument('--sigma-init-ns', type=float, default=0.035)
    parser.add_argument('--sigma-min-ns', type=float, default=0.008)
    parser.add_argument('--sigma-max-ns', type=float, default=0.120)
    args = parser.parse_args()

    means_ns = [15.0, 15.3, 15.6, 16.0, 16.4, 16.7, 17.2, 17.6, 18.0]

    if args.output_dir is None:
        output_dir = channel_power_sweep_root('1-5') / '121mV' / 'peak_fits_1-5_9peaks'
    else:
        output_dir = args.output_dir

    fit_block(
        phu_file=args.phu_file,
        output_dir=output_dir,
        block_id_target=args.block_id,
        means_ns=means_ns,
        mean_tol_ns=float(args.mean_tol_ns),
        sigma_init_ns=float(args.sigma_init_ns),
        sigma_min_ns=float(args.sigma_min_ns),
        sigma_max_ns=float(args.sigma_max_ns),
    )


if __name__ == '__main__':
    main()
