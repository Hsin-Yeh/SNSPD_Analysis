#!/usr/bin/env python3
"""Compare two rotation sweep CSV files with absolute and normalized views."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_rotation_csv(path: Path):
    angles = []
    powers_w = []
    with open(path, "r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no headers: {path}")
        for row in reader:
            angle = row.get("angle_deg", "").strip()
            power = row.get("power_W", "").strip()
            if not angle or not power:
                continue
            angles.append(float(angle))
            powers_w.append(float(power))

    if not angles:
        raise ValueError(f"No angle/power data found: {path}")

    angles_arr = np.asarray(angles, dtype=float)
    powers_arr = np.asarray(powers_w, dtype=float)
    order = np.argsort(angles_arr)
    return angles_arr[order], powers_arr[order]


def interpolate_common_grid(a_angles, a_powers, b_angles, b_powers):
    start = max(np.min(a_angles), np.min(b_angles))
    end = min(np.max(a_angles), np.max(b_angles))
    grid = np.arange(np.ceil(start), np.floor(end) + 1, 1.0)
    if len(grid) == 0:
        raise ValueError("No overlapping angle region between datasets")
    a_interp = np.interp(grid, a_angles, a_powers)
    b_interp = np.interp(grid, b_angles, b_powers)
    return grid, a_interp, b_interp


def write_summary_csv(output_path: Path, grid, a_interp, b_interp):
    ratio = np.divide(a_interp, b_interp, out=np.full_like(a_interp, np.nan), where=b_interp > 0)
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["angle_deg", "power_a_W", "power_b_W", "ratio_a_over_b"])
        for angle, pa, pb, rr in zip(grid, a_interp, b_interp, ratio):
            writer.writerow([f"{angle:.1f}", f"{pa:.9e}", f"{pb:.9e}", f"{rr:.6f}"])


def main():
    parser = argparse.ArgumentParser(description="Compare two rotation sweep CSV files")
    parser.add_argument("file_a", type=Path, help="First rotation sweep CSV")
    parser.add_argument("file_b", type=Path, help="Second rotation sweep CSV")
    parser.add_argument("--rate-a-khz", type=float, default=1000.0, help="Repetition rate for file A in kHz")
    parser.add_argument("--rate-b-khz", type=float, default=100.0, help="Repetition rate for file B in kHz")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory")
    args = parser.parse_args()

    angles_a, powers_a = load_rotation_csv(args.file_a)
    angles_b, powers_b = load_rotation_csv(args.file_b)
    grid, a_interp, b_interp = interpolate_common_grid(angles_a, powers_a, angles_b, powers_b)

    if args.output_dir is None:
        out_dir = args.file_a.parent
    else:
        out_dir = args.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

    expected_scale = args.rate_a_khz / args.rate_b_khz if args.rate_b_khz > 0 else np.nan
    a_scaled_to_b = a_interp / expected_scale if expected_scale and expected_scale > 0 else a_interp

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    ax1.plot(angles_a, powers_a, color="#1f77b4", linewidth=2.0, label=f"A: {args.file_a.name}")
    ax1.plot(angles_b, powers_b, color="#d62728", linewidth=2.0, label=f"B: {args.file_b.name}")
    ax1.set_ylabel("Power (W)")
    ax1.set_title("Rotation Sweep Comparison (Absolute)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)

    ax2.plot(grid, a_interp / np.max(a_interp), color="#1f77b4", linewidth=1.8, label="A normalized")
    ax2.plot(grid, b_interp / np.max(b_interp), color="#d62728", linewidth=1.8, label="B normalized")
    ax2.plot(
        grid,
        a_scaled_to_b / np.max(a_scaled_to_b),
        color="#2ca02c",
        linewidth=1.5,
        linestyle="--",
        label=f"A rate-adjusted by {expected_scale:.2f}x",
    )
    ax2.set_xlabel("Angle (deg)")
    ax2.set_ylabel("Normalized Power")
    ax2.set_title("Normalized and Repetition-Rate Adjusted")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    fig_path = out_dir / "rotation_sweep_comparison_absolute_normalized.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary_csv = out_dir / "rotation_sweep_comparison_summary.csv"
    write_summary_csv(summary_csv, grid, a_interp, b_interp)

    ratio = np.divide(a_interp, b_interp, out=np.full_like(a_interp, np.nan), where=b_interp > 0)
    finite_ratio = ratio[np.isfinite(ratio)]
    print(f"Saved plot: {fig_path}")
    print(f"Saved summary: {summary_csv}")
    print(f"Overlap angle range: {grid[0]:.1f} to {grid[-1]:.1f} deg")
    if finite_ratio.size > 0:
        print(f"Median absolute ratio A/B: {np.median(finite_ratio):.4f}")
        print(f"Expected ratio from repetition rate: {expected_scale:.4f}")


if __name__ == "__main__":
    main()
