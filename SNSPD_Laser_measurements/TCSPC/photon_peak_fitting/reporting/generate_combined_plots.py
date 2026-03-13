#!/usr/bin/env python3
"""
Generate combined analysis plots for power sweep across all bias voltages.
Only generates plots from existing combined/ folder contents
(no new photon number analysis plots).
"""

from pathlib import Path
import argparse
import sys

PHOTON_ROOT = Path(__file__).resolve().parent.parent
if str(PHOTON_ROOT) not in sys.path:
    sys.path.insert(0, str(PHOTON_ROOT))

from channel_layout import channel_power_sweep_root

# Configuration
parser = argparse.ArgumentParser(description='List available combined plots for one channel')
parser.add_argument('--channel', required=True, help='Channel label (e.g., 2-7, 1-8)')
args = parser.parse_args()

BASE_OUTPUT_DIR = channel_power_sweep_root(args.channel)
COMBINED_DIR = BASE_OUTPUT_DIR / 'combined'

print("="*80)
print("COMBINED PLOTS SUMMARY")
print("="*80)

# List existing combined plots
existing_plots = sorted(list(COMBINED_DIR.glob('*.png')))

if existing_plots:
    print(f"\n✓ Found {len(existing_plots)} combined plots in {COMBINED_DIR}")
    print("\nExisting combined plots:")
    for i, plot_file in enumerate(existing_plots, 1):
        print(f"  {i}. {plot_file.name}")
else:
    print(f"\n⚠️  No plots found in {COMBINED_DIR}")

print("\n" + "="*80)
print("NOTE: Photon number analysis plots have been removed.")
print("All photon number data is now shown in individual bias voltage pages.")
print("="*80)
print("")
