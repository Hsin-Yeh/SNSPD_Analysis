#!/usr/bin/env python3
"""
Create combined power sweep plots for one channel from analysis_summary.json files.
"""

import argparse
import json
from pathlib import Path
import sys
import re

import matplotlib.pyplot as plt
import numpy as np

TCSPC_ROOT = Path('/Users/ya/Documents/Projects/SNSPD/SNSPD_Analysis/SNSPD_Laser_measurements/TCSPC')
if str(TCSPC_ROOT) not in sys.path:
    sys.path.insert(0, str(TCSPC_ROOT))

from photon_peak_fitting.channel_layout import channel_power_sweep_root, discover_biases
from tcspc_config import AUTO_COLORS, AUTO_MARKERS


def load_datasets(channel: str):
    power_root = channel_power_sweep_root(channel)
    datasets = []
    for bias in discover_biases(power_root):
        summary_file = power_root / bias / 'analysis_summary.json'
        if not summary_file.exists():
            continue
        with open(summary_file, 'r') as f:
            data = json.load(f)
        datasets.append((bias, data))
    datasets.sort(key=lambda item: int(item[0].replace('mV', '')))
    return datasets


def parse_sync_rate_label(data: dict):
    candidates = [
        data.get('measurement'),
        data.get('source_file'),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        match = re.search(r'(\d+(?:\.\d+)?\s*[kKmM]Hz)', str(candidate))
        if match:
            return match.group(1).replace(' ', '')
    return 'N/A'


def main():
    parser = argparse.ArgumentParser(description='Generate combined power sweep plots for one channel')
    parser.add_argument('--channel', required=True, help='Channel label (e.g., 2-7, 1-8)')
    args = parser.parse_args()

    datasets = load_datasets(args.channel)
    if not datasets:
        print('ERROR: No analysis_summary.json files found for channel')
        return

    output_dir = channel_power_sweep_root(args.channel) / 'combined'
    output_dir.mkdir(parents=True, exist_ok=True)

    colors = {bias: AUTO_COLORS[i % len(AUTO_COLORS)] for i, (bias, _) in enumerate(datasets)}
    markers = {bias: AUTO_MARKERS[i % len(AUTO_MARKERS)] for i, (bias, _) in enumerate(datasets)}

    sample = datasets[0][1]
    time_window = sample.get('time_window_ns', {})
    t_min = time_window.get('t_min', 0.0)
    t_max = time_window.get('t_max', 0.0)
    sync_label = parse_sync_rate_label(sample)
    legend_title = f'Sync: {sync_label}\nTOA: {t_min:.1f}-{t_max:.1f} ns'

    # log-log
    fig, ax = plt.subplots(figsize=(12, 7))
    for bias, data in datasets:
        plot1 = data.get('plot1_data', {})
        powers = np.array(plot1.get('powers_uw', []))
        counts = np.array(plot1.get('counts_corrected', []))
        valid = (powers > 0) & (counts > 0)
        if np.any(valid):
            ax.loglog(powers[valid], counts[valid], marker=markers[bias], color=colors[bias], linewidth=2, markersize=7, alpha=0.8, label=bias)
    ax.set_xlabel('Laser Power (µW)', fontsize=12)
    ax.set_ylabel('Detection Rate (cts/s)', fontsize=12)
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(fontsize=10, title=legend_title, title_fontsize=10)
    ax.text(0.02, 0.98, legend_title, transform=ax.transAxes, va='top', ha='left',
            fontsize=9, bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    plt.tight_layout()
    plt.savefig(output_dir / 'combined_power_sweep_loglog.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    # linear
    fig, ax = plt.subplots(figsize=(12, 7))
    for bias, data in datasets:
        plot1 = data.get('plot1_data', {})
        powers = np.array(plot1.get('powers_uw', []))
        counts = np.array(plot1.get('counts_corrected', []))
        if len(powers):
            ax.plot(powers, counts, marker=markers[bias], color=colors[bias], linewidth=2, markersize=7, alpha=0.8, label=bias)
    ax.set_xlabel('Laser Power (µW)', fontsize=12)
    ax.set_ylabel('Detection Rate (cts/s)', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10, title=legend_title, title_fontsize=10)
    ax.text(0.02, 0.98, legend_title, transform=ax.transAxes, va='top', ha='left',
            fontsize=9, bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    plt.tight_layout()
    plt.savefig(output_dir / 'combined_power_sweep_linear.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    # fit
    fig, ax = plt.subplots(figsize=(12, 7))
    for bias, data in datasets:
        plot1 = data.get('plot1_data', {})
        fit = data.get('fit', {})
        powers = np.array(plot1.get('powers_uw', []))
        counts = np.array(plot1.get('counts_corrected', []))
        valid = (powers > 0) & (counts > 0)
        if np.any(valid):
            ax.loglog(powers[valid], counts[valid], marker=markers[bias], color=colors[bias], linewidth=0, markersize=6, alpha=0.7)
        fit_powers = np.array(fit.get('fit_powers', []))
        slope = fit.get('slope')
        intercept = fit.get('intercept')
        if len(fit_powers) and slope is not None and intercept is not None:
            fit_line = 10 ** (slope * np.log10(fit_powers) + intercept)
            ax.loglog(fit_powers, fit_line, color=colors[bias], linewidth=2.5, alpha=0.9, label=f'{bias}: n={slope:.3f}')
        else:
            ax.plot([], [], color=colors[bias], label=f'{bias}: no fit')
    ax.set_xlabel('Laser Power (µW)', fontsize=12)
    ax.set_ylabel('Detection Rate (cts/s)', fontsize=12)
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(fontsize=10, title=legend_title, title_fontsize=10)
    ax.text(0.02, 0.98, legend_title, transform=ax.transAxes, va='top', ha='left',
            fontsize=9, bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    plt.tight_layout()
    plt.savefig(output_dir / 'combined_power_sweep_loglog_fit.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    # saturation
    fig, ax = plt.subplots(figsize=(12, 7))
    for bias, data in datasets:
        plot1 = data.get('plot1_data', {})
        powers = np.array(plot1.get('powers_uw', []))
        counts = np.array(plot1.get('counts_corrected', []))
        if len(powers) and np.max(counts) > 0:
            ax.semilogx(powers, counts / np.max(counts), marker=markers[bias], color=colors[bias], linewidth=2, markersize=7, alpha=0.8, label=bias)
    ax.axhline(1.0, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.axhline(0.95, color='gray', linestyle=':', linewidth=1.0, alpha=0.6)
    ax.set_xlabel('Laser Power (µW)', fontsize=12)
    ax.set_ylabel('Normalized Detection Rate', fontsize=12)
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(fontsize=10, title=legend_title, title_fontsize=10)
    ax.text(0.02, 0.98, legend_title, transform=ax.transAxes, va='top', ha='left',
            fontsize=9, bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    ax.set_ylim([0, 1.15])
    plt.tight_layout()
    plt.savefig(output_dir / 'combined_power_sweep_saturation.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f'✓ Combined power sweep plots saved to: {output_dir}')


if __name__ == '__main__':
    main()
