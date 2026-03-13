#!/usr/bin/env python3
"""
Regenerate all analysis reports after consolidation.
- Individual bias reports (comprehensive analysis_report.html)
- Main channel summary page
- Combined plots listing
"""

import argparse
import subprocess
from pathlib import Path
import sys

PHOTON_ROOT = Path(__file__).resolve().parent.parent
if str(PHOTON_ROOT) not in sys.path:
    sys.path.insert(0, str(PHOTON_ROOT))

from channel_layout import discover_channels, channel_power_sweep_root, discover_biases

REPORTING_DIR = Path(__file__).resolve().parent
PHOTON_DIR = REPORTING_DIR.parent
TCSPC_DIR = PHOTON_DIR.parent


def run_channel(channel: str):
    bias_voltages = discover_biases(channel_power_sweep_root(channel))

    print("="*80)
    print(f"REGENERATING ANALYSIS REPORTS FOR CHANNEL {channel}")
    print("="*80)

    print("\n[1/6] Generating combined power sweep plots...")
    result = subprocess.run([
        'python3',
        str(TCSPC_DIR / 'power_sweep' / 'compare_power_sweeps.py'),
        '--channel', channel
    ], capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print("ERROR:", result.stderr)

    print("\n[2/6] Generating legacy combined power plots...")
    result = subprocess.run([
        'python3',
        str(PHOTON_DIR / 'create_combined_plot.py'),
        '--channel', channel
    ], capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print("ERROR:", result.stderr)

    print("\n[3/6] Generating combined plots listing...")
    result = subprocess.run([
        'python3',
        str(REPORTING_DIR / 'generate_combined_plots.py'),
        '--channel', channel
    ], capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print("ERROR:", result.stderr)

    print("\n[4/6] Generating combined photon number plot...")
    result = subprocess.run([
        'python3',
        str(REPORTING_DIR / 'generate_combined_photon_plot.py'),
        '--channel', channel
    ], capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print("ERROR:", result.stderr)

    print("\n[5/6] Generating individual bias reports...")
    for bias in bias_voltages:
        print(f"  Processing {bias}...")
        result = subprocess.run([
            'python3',
            str(REPORTING_DIR / 'generate_bias_report.py'),
            '--channel', channel,
            '--bias', bias
        ], capture_output=True, text=True)
        print(f"    {result.stdout.strip()}")
        if result.returncode != 0:
            print(f"    ERROR: {result.stderr}")

    print("\n[6/7] Generating sweep-bias entry report pages...")
    result = subprocess.run([
        'python3',
        str(REPORTING_DIR / 'generate_bias_sweep_entry_report.py'),
        '--channel', channel
    ], capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print("ERROR:", result.stderr)

    print("\n[7/7] Generating channel summary page...")
    result = subprocess.run([
        'python3',
        str(REPORTING_DIR / 'generate_main_summary.py'),
        '--channel', channel
    ], capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print("ERROR:", result.stderr)

    print("\n" + "="*80)
    print(f"✓ CHANNEL {channel} REGENERATION COMPLETE")
    print("="*80)
    print("\nGenerated:")
    print("  • Combined plots listing")
    print("  • Combined photon number plot with fits")
    print(f"  • Individual bias reports ({len(bias_voltages)}×): {', '.join(bias_voltages) if bias_voltages else 'none'}")
    print("  • Sweep-bias entry reports")
    print("  • Channel summary page")
    print("\n" + "="*80)


parser = argparse.ArgumentParser(description='Regenerate channel analysis reports')
parser.add_argument('--channel', help='Run only one channel (e.g., 2-7)')
args = parser.parse_args()

channels = [args.channel] if args.channel else discover_channels()

if not channels:
    print('No channels found in raw data root. Nothing to run.')
    raise SystemExit(0)

for channel_name in channels:
    run_channel(channel_name)
