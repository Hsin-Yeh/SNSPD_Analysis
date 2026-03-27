#!/usr/bin/env python3
"""Compare two rotation sweep CSV files and save overlay/ratio plots.

Expected columns: angle_deg, power_W (plus optional metadata columns).
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_rotation_csv(path: Path):
    angles = []
    powers_uw = []

    with open(path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Missing header in {path}")

        fieldnames = {name.strip().lower(): name for name in reader.fieldnames}
        angle_col = fieldnames.get('angle_deg')
        power_col = fieldnames.get('power_w')
        if angle_col is None or power_col is None:
            raise ValueError(f"{path} must contain angle_deg and power_W columns")

        for row in reader:
            angle_raw = str(row.get(angle_col, '')).strip()
            power_raw = str(row.get(power_col, '')).strip()
            if not angle_raw or not power_raw:
                continue
            try:
                angle = float(angle_raw)
                power_uw = float(power_raw) * 1e6
            except ValueError:
                continue
            angles.append(angle)
            powers_uw.append(power_uw)

    if not angles:
        raise ValueError(f"No valid rows in {path}")

    angles_arr = np.array(angles, dtype=float)
    powers_arr = np.array(powers_uw, dtype=float)
    order = np.argsort(angles_arr)
    return angles_arr[order], powers_arr[order]


def main():
    parser = argparse.ArgumentParser(description='Compare two TCSPC rotation sweep CSV files')
    parser.add_argument('--file-a', type=Path, required=True)
    parser.add_argument('--file-b', type=Path, required=True)
    parser.add_argument('--label-a', default='Sweep A')
    parser.add_argument('--label-b', default='Sweep B')
    parser.add_argument('--output-dir', type=Path, default=None)
    args = parser.parse_args()

    angles_a, powers_a = load_rotation_csv(args.file_a)
    angles_b, powers_b = load_rotation_csv(args.file_b)

    if args.output_dir is None:
        output_dir = args.file_a.parent
    else:
        output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Common-angle ratio via interpolation to A-grid
    interp_b_on_a = np.interp(angles_a, angles_b, powers_b)
    ratio_b_over_a = np.divide(interp_b_on_a, powers_a, out=np.full_like(powers_a, np.nan), where=powers_a > 0)

    # Normalized shape comparison (max-normalized)
    norm_a = powers_a / np.max(powers_a)
    norm_b = powers_b / np.max(powers_b)

    plt.rcParams.update({
        'font.size': 13,
        'axes.labelsize': 15,
        'axes.titlesize': 15,
        'legend.fontsize': 12,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
    })

    # Plot 1: absolute overlay (log y)
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(angles_a, powers_a, 'o-', linewidth=1.8, label=args.label_a)
    ax1.plot(angles_b, powers_b, 's-', linewidth=1.8, label=args.label_b)
    ax1.set_xlabel('ND Filter Position / Angle (deg)')
    ax1.set_ylabel('Power (uW)')
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3, which='both')
    ax1.legend(loc='best')
    fig1.tight_layout()
    plot1 = output_dir / 'rotation_sweep_compare_absolute_log.png'
    fig1.savefig(plot1, dpi=220, bbox_inches='tight')
    plt.close(fig1)

    # Plot 2: normalized overlay (shape)
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.plot(angles_a, norm_a, 'o-', linewidth=1.8, label=f'{args.label_a} (normalized)')
    ax2.plot(angles_b, norm_b, 's-', linewidth=1.8, label=f'{args.label_b} (normalized)')
    ax2.set_xlabel('ND Filter Position / Angle (deg)')
    ax2.set_ylabel('Normalized Power (arb.)')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best')
    fig2.tight_layout()
    plot2 = output_dir / 'rotation_sweep_compare_normalized.png'
    fig2.savefig(plot2, dpi=220, bbox_inches='tight')
    plt.close(fig2)

    # Plot 3: ratio B/A on common angle grid
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    ax3.plot(angles_a, ratio_b_over_a, '^-', linewidth=1.8, label=f'{args.label_b} / {args.label_a}')
    ax3.axhline(10.0, color='red', linestyle='--', linewidth=1.2, alpha=0.7, label='10x reference')
    ax3.set_xlabel('ND Filter Position / Angle (deg)')
    ax3.set_ylabel('Power Ratio')
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc='best')
    fig3.tight_layout()
    plot3 = output_dir / 'rotation_sweep_compare_ratio.png'
    fig3.savefig(plot3, dpi=220, bbox_inches='tight')
    plt.close(fig3)

    summary = {
        'file_a': str(args.file_a),
        'file_b': str(args.file_b),
        'label_a': args.label_a,
        'label_b': args.label_b,
        'angle_range_a': [float(np.min(angles_a)), float(np.max(angles_a))],
        'angle_range_b': [float(np.min(angles_b)), float(np.max(angles_b))],
        'ratio_stats_b_over_a': {
            'mean': float(np.nanmean(ratio_b_over_a)),
            'median': float(np.nanmedian(ratio_b_over_a)),
            'min': float(np.nanmin(ratio_b_over_a)),
            'max': float(np.nanmax(ratio_b_over_a)),
        },
        'plots': {
            'absolute_log': str(plot1),
            'normalized': str(plot2),
            'ratio': str(plot3),
        },
    }

    summary_path = output_dir / 'rotation_sweep_compare_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f'✓ Saved: {plot1}')
    print(f'✓ Saved: {plot2}')
    print(f'✓ Saved: {plot3}')
    print(f'✓ Saved: {summary_path}')


if __name__ == '__main__':
    main()
