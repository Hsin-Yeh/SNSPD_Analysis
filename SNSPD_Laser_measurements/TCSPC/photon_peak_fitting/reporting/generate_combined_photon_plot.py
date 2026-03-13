#!/usr/bin/env python3
"""
Generate combined photon number vs power plot for all bias voltages.
Shows estimated mean photon number with power law fits and displays 
fitting parameters in the legend.
"""

import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import minimize_scalar
from scipy.special import factorial
import sys

TCSPC_ROOT = Path('/Users/ya/Documents/Projects/SNSPD/SNSPD_Analysis/SNSPD_Laser_measurements/TCSPC')
if str(TCSPC_ROOT) not in sys.path:
    sys.path.insert(0, str(TCSPC_ROOT))
PHOTON_ROOT = Path(__file__).resolve().parent.parent
if str(PHOTON_ROOT) not in sys.path:
    sys.path.insert(0, str(PHOTON_ROOT))

from channel_layout import channel_power_sweep_root, discover_biases

from channel_config import load_channel_config

# Configuration
parser = argparse.ArgumentParser(description='Generate combined photon number plot for one channel')
parser.add_argument('--channel', required=True, help='Channel label (e.g., 2-7, 1-8)')
args = parser.parse_args()

CHANNEL = args.channel
BASE_OUTPUT_DIR = channel_power_sweep_root(CHANNEL)
BIAS_VOLTAGES = discover_biases(BASE_OUTPUT_DIR)
OUTPUT_DIR = BASE_OUTPUT_DIR / 'combined'
OUTPUT_FILE = OUTPUT_DIR / 'photon_number_vs_power_all_bias_loglog.png'
config = load_channel_config(CHANNEL)
max_block_id = int(config.get('max_block_id', 166))
r2_min = float(config.get('r_squared_min', 0.95))

# Ensure output directory exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Color scheme for different bias voltages
COLORS = {
    '66mV': '#1f77b4',  # blue
    '70mV': '#ff7f0e',  # orange
    '73mV': '#2ca02c',  # green
    '74mV': '#d62728',  # red
    '78mV': '#9467bd',  # purple
}

color_map = {}
for index, bias in enumerate(BIAS_VOLTAGES):
    color_map[bias] = COLORS.get(bias, plt.cm.tab20(index % 20))

def poisson_prob(n, mu):
    """Poisson probability for n photons given mean μ"""
    return (mu**n * np.exp(-mu)) / factorial(n)

def estimate_photon_number(amplitudes):
    """
    Estimate mean photon number from 4-peak amplitudes using Poisson fitting.
    
    Args:
        amplitudes: Array of 4 amplitudes [A1, A2, A3, A4] for n=1,2,3,4 photon peaks
    
    Returns:
        Tuple of (estimated_mu, chi_square_error)
    """
    A = np.array(amplitudes)
    
    if not np.all(A > 0):
        return np.nan, np.nan
    
    # Normalize amplitudes
    A_norm = A / np.sum(A)
    
    # Fit μ by minimizing chi-square with Poisson model
    def chi_square(mu):
        if mu <= 0:
            return 1e10
        # Expected probabilities for n=1,2,3,4
        expected = np.array([poisson_prob(n, mu) for n in [1, 2, 3, 4]])
        # Normalize to sum of n=1,2,3,4 only (excluding n=0 and n>4)
        expected_norm = expected / np.sum(expected)
        # Chi-square
        return np.sum((A_norm - expected_norm)**2 / expected_norm)
    
    # Fit μ
    result = minimize_scalar(chi_square, bounds=(0.1, 20.0), method='bounded')
    return result.x, result.fun

# Power law function: μ = a * P^b
def power_law(P, a, b):
    return a * P**b

print("="*80)
print("GENERATING COMBINED PHOTON NUMBER PLOT (LOG-LOG)")
print("="*80)

if not BIAS_VOLTAGES:
    print(f"⚠ No bias folders found in {BASE_OUTPUT_DIR}")
    raise SystemExit(0)

# Create figure (log-log only)
fig, ax = plt.subplots(figsize=(12, 8))

# Process each bias voltage
all_data = {}
fit_results = {}

for bias in BIAS_VOLTAGES:
    results_file = BASE_OUTPUT_DIR / bias / 'peak_fits_75p7' / 'fit_results_summary.json'
    
    if not results_file.exists():
        print(f"⚠ Warning: {bias} results file not found, skipping...")
        continue
    
    print(f"\nProcessing {bias}...")
    
    with open(results_file, 'r') as f:
        data = json.load(f)
    
    # Filter good fits (R² > 0.95) and blocks <= 166
    good_fits = {k: v for k, v in data.items() 
                 if v['r_squared'] > r2_min and int(k) <= max_block_id}
    
    if not good_fits:
        print(f"  No good fits found for {bias}")
        continue
    
    # Extract data
    powers = []
    photon_numbers = []
    photon_errors = []
    
    for block_id, block_data in good_fits.items():
        powers.append(block_data['power_uw'])
        
        # Calculate photon number from amplitudes
        # Note: JSON stores amplitudes as [n=4, n=3, n=2, n=1] (indices 0,1,2,3)
        # But we need [n=1, n=2, n=3, n=4] for the Poisson fitting
        amps_json = block_data['amplitudes']
        amplitudes = [amps_json[3], amps_json[2], amps_json[1], amps_json[0]]  # Reverse to [n=1,2,3,4]
        
        mu_est, chi_sq_error = estimate_photon_number(amplitudes)
        
        photon_numbers.append(mu_est)
        photon_errors.append(chi_sq_error)  # Use chi-square as error estimate
    
    powers = np.array(powers)
    photon_numbers = np.array(photon_numbers)
    photon_errors = np.array(photon_errors)
    
    # Sort by power
    sort_idx = np.argsort(powers)
    powers = powers[sort_idx]
    photon_numbers = photon_numbers[sort_idx]
    photon_errors = photon_errors[sort_idx]
    
    all_data[bias] = {
        'powers': powers,
        'photon_numbers': photon_numbers,
        'photon_errors': photon_errors
    }
    
    print(f"  Found {len(powers)} good fits")
    print(f"  Power range: {powers.min():.4f} - {powers.max():.4f} µW")
    print(f"  Photon number range: {photon_numbers.min():.3f} - {photon_numbers.max():.3f}")
    
    # Fit power law to the data using log-log linear regression
    # Use data in range 1-5 µW for fitting if available
    fit_mask = (powers >= 1.0) & (powers <= 5.0) & (photon_numbers > 0)
    if np.sum(fit_mask) > 3:  # Need at least 3 points for reliable fit
        try:
            # Linear fit in log-log space: log(μ) = b*log(P) + log(a)
            # This gives: μ = a * P^b
            log_powers = np.log10(powers[fit_mask])
            log_photons = np.log10(photon_numbers[fit_mask])
            
            fit_coeffs = np.polyfit(log_powers, log_photons, 1)
            b_fit, log_a_fit = fit_coeffs  # slope and intercept
            a_fit = 10**log_a_fit
            
            # Calculate R² for the fit
            log_photon_fit = b_fit * log_powers + log_a_fit
            residuals = log_photons - log_photon_fit
            ss_res = np.sum(residuals**2)
            ss_tot = np.sum((log_photons - np.mean(log_photons))**2)
            r_squared = 1 - (ss_res / ss_tot)
            
            fit_results[bias] = {
                'a': a_fit,
                'b': b_fit,
                'r_squared': r_squared
            }
            
            print(f"  Power law fit: μ = {a_fit:.3f} × P^{b_fit:.3f} (R² = {r_squared:.4f})")
            
        except Exception as e:
            print(f"  Warning: Power law fit failed: {e}")
            fit_results[bias] = None
    else:
        print(f"  Warning: Insufficient data points in 1-5 µW range for fitting")
        fit_results[bias] = None

# Plot the data (log-log scale)
for bias in BIAS_VOLTAGES:
    if bias not in all_data:
        continue
    
    data = all_data[bias]
    color = color_map[bias]
    
    # Filter out zero or negative values for log scale
    mask = (data['powers'] > 0) & (data['photon_numbers'] > 0)
    
    # Plot data with error bars
    ax.errorbar(data['powers'][mask], data['photon_numbers'][mask], 
                yerr=data['photon_errors'][mask],
                fmt='o', color=color, markersize=6, 
                capsize=3, capthick=1.5, alpha=0.7)
    
    # Plot fit line if available
    if fit_results.get(bias):
        fit = fit_results[bias]
        # Generate smooth fit line on log scale
        power_fit = np.logspace(np.log10(data['powers'][mask].min()), 
                                np.log10(data['powers'][mask].max()), 100)
        photon_fit = power_law(power_fit, fit['a'], fit['b'])
        ax.plot(power_fit, photon_fit, '-', color=color, linewidth=2, alpha=0.5)

# Create custom legend with fit parameters
legend_labels = []
legend_handles = []

for bias in BIAS_VOLTAGES:
    if bias not in all_data:
        continue
    
    color = color_map[bias]
    
    # Create handle (just a colored circle)
    from matplotlib.lines import Line2D
    handle = Line2D([0], [0], marker='o', 
                   markerfacecolor=color, markersize=8, 
                   linestyle='-', linewidth=2, color=color)
    
    # Create label with fit parameters
    if fit_results.get(bias):
        fit = fit_results[bias]
        label = f"{bias}: μ = {fit['a']:.3f}×P$^{{{fit['b']:.3f}}}$ (R²={fit['r_squared']:.3f})"
    else:
        label = f"{bias}: (fit not available)"
    
    legend_handles.append(handle)
    legend_labels.append(label)

ax.legend(legend_handles, legend_labels, loc='upper left', 
          fontsize=10, framealpha=0.95)

# Formatting for log-log plot
ax.set_xlabel('Laser Power (µW)', fontsize=14, fontweight='bold')
ax.set_ylabel('Mean Photon Number (μ)', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, linestyle='--', which='both')
ax.tick_params(labelsize=12)
ax.set_xscale('log')
ax.set_yscale('log')

plt.tight_layout()

# Save figure
plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches='tight')
print(f"\n✓ Combined photon number plot (log-log) saved: {OUTPUT_FILE}")

print("\n" + "="*80)
print("COMBINED PHOTON NUMBER PLOT GENERATION COMPLETE")
print("="*80)
print(f"\nGenerated file: {OUTPUT_FILE}")
print("\nFitting results summary:")
for bias in BIAS_VOLTAGES:
    if bias in fit_results and fit_results[bias]:
        fit = fit_results[bias]
        print(f"  {bias}: μ = {fit['a']:.3f} × P^{fit['b']:.3f} (R² = {fit['r_squared']:.4f})")
    elif bias in all_data:
        print(f"  {bias}: Fit not available (insufficient data)")
    else:
        print(f"  {bias}: No data found")
