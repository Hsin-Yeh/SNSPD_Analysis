#!/usr/bin/env python3
"""
Generate HTML report and parameter vs power plots for photon peak fitting results.
"""

import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

TCSPC_ROOT = Path('/Users/ya/Documents/Projects/SNSPD/SNSPD_Analysis/SNSPD_Laser_measurements/TCSPC')
if str(TCSPC_ROOT) not in sys.path:
    sys.path.insert(0, str(TCSPC_ROOT))
PHOTON_ROOT = Path(__file__).resolve().parent.parent
if str(PHOTON_ROOT) not in sys.path:
    sys.path.insert(0, str(PHOTON_ROOT))

from channel_config import load_channel_config
from channel_layout import channel_power_sweep_root

# Parse arguments
parser = argparse.ArgumentParser(description='Generate photon peak fitting HTML report')
parser.add_argument('--bias', default='73mV', help='Bias voltage label (e.g., 70mV, 73mV, 74mV, 78mV)')
parser.add_argument('--channel', required=True, help='Channel label (e.g., 2-7, 1-8)')
args = parser.parse_args()

bias_label = args.bias
channel_label = args.channel
config = load_channel_config(channel_label)
max_block_id = int(config.get('max_block_id', 166))
report_r2_min = config.get('report_r_squared_min', None)
t_min_ns, t_max_ns = [float(v) for v in config.get('time_window_ns', [75.0, 79.0])]
plot_max_ns = float(config.get('plot_max_ns', t_max_ns))
toa_suffix = f"{t_min_ns:.1f}-{plot_max_ns:.1f}ns"
if report_r2_min is not None:
    report_r2_min = float(report_r2_min)

# Load results
results_file = channel_power_sweep_root(channel_label) / bias_label / 'peak_fits_75p7' / 'fit_results_summary.json'
output_dir = results_file.parent
html_file = output_dir / 'fitting_results_report.html'

if not results_file.exists():
    html_content = f"""<!DOCTYPE html>
<html>
<head><meta charset=\"UTF-8\"><title>{bias_label} Photon Peak Fitting Results</title></head>
<body style=\"font-family: Arial, sans-serif; margin: 24px;\">
  <h1>{bias_label} Photon Peak Fitting Results</h1>
  <p>Channel: {channel_label}</p>
  <p><a href=\"../analysis_report.html\">← Back to Main Power Sweep Summary</a></p>
  <p>No fitting summary file found for this bias.</p>
</body>
</html>
"""
    with open(html_file, 'w') as f:
        f.write(html_content)
    print(f"✓ Saved placeholder report: {html_file}")
    sys.exit(0)

with open(results_file, 'r') as f:
    results = json.load(f)

# Filter by optional report threshold
if report_r2_min is None:
    report_fits = dict(results)
else:
    report_fits = {k: v for k, v in results.items() if v.get('r_squared', 0.0) > report_r2_min}

blocks = sorted([int(k) for k in report_fits.keys()])

# Remove blocks > max_block_id
blocks = [b for b in blocks if b <= max_block_id]
report_fits = {k: v for k, v in report_fits.items() if int(k) <= max_block_id}

if not blocks:
    html_content = f"""<!DOCTYPE html>
<html>
<head><meta charset=\"UTF-8\"><title>{bias_label} Photon Peak Fitting Results</title></head>
<body style=\"font-family: Arial, sans-serif; margin: 24px;\">
  <h1>{bias_label} Photon Peak Fitting Results</h1>
  <p>Channel: {channel_label}</p>
    <p><a href=\"../analysis_report.html\">← Back to Main Power Sweep Summary</a></p>
    <p>No blocks available after report filtering.</p>
</body>
</html>
"""
    with open(html_file, 'w') as f:
        f.write(html_content)
    print(f"✓ Saved placeholder report: {html_file}")
    sys.exit(0)

# Extract data
powers = []
sigmas_n4, sigmas_n3, sigmas_n2, sigmas_n1 = [], [], [], []
mus_n4, mus_n3, mus_n2, mus_n1 = [], [], [], []
amps_n4, amps_n3, amps_n2, amps_n1 = [], [], [], []
r_squared_list = []

for block in blocks:
    data = report_fits[str(block)]
    powers.append(data['power_uw'])
    
    sigmas = data['sigmas_ps']
    sigmas_n4.append(sigmas[0])
    sigmas_n3.append(sigmas[1])
    sigmas_n2.append(sigmas[2])
    sigmas_n1.append(sigmas[3])
    
    mus = data['mus_ns']
    mus_n4.append(mus[0])
    mus_n3.append(mus[1])
    mus_n2.append(mus[2])
    mus_n1.append(mus[3])
    
    amps = data['amplitudes']
    amps_n4.append(amps[0])
    amps_n3.append(amps[1])
    amps_n2.append(amps[2])
    amps_n1.append(amps[3])
    
    r_squared_list.append(data['r_squared'])

powers = np.array(powers)
sigmas_n4 = np.array(sigmas_n4)
sigmas_n3 = np.array(sigmas_n3)
sigmas_n2 = np.array(sigmas_n2)
sigmas_n1 = np.array(sigmas_n1)

mus_n4 = np.array(mus_n4)
mus_n3 = np.array(mus_n3)
mus_n2 = np.array(mus_n2)
mus_n1 = np.array(mus_n1)

amps_n4 = np.array(amps_n4)
amps_n3 = np.array(amps_n3)
amps_n2 = np.array(amps_n2)
amps_n1 = np.array(amps_n1)

# ============================================================================
# Generate HTML Report
# ============================================================================

html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>{bias_label} Photon Peak Fitting Results</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }}
        .header {{
            background-color: #2c3e50;
            color: white;
            padding: 20px;
            border-radius: 5px;
            margin-bottom: 20px;
        }}
        .summary {{
            background-color: white;
            padding: 20px;
            border-radius: 5px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .summary h2 {{
            color: #2c3e50;
            border-bottom: 2px solid #3498db;
            padding-bottom: 10px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            background-color: white;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            margin-bottom: 20px;
        }}
        th {{
            background-color: #3498db;
            color: white;
            padding: 12px;
            text-align: center;
            font-weight: bold;
        }}
        td {{
            padding: 10px;
            text-align: center;
            border-bottom: 1px solid #ddd;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .good-fit {{
            background-color: #d4edda;
        }}
        .excellent-fit {{
            background-color: #c3e6cb;
        }}
        .plots {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(600px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }}
        .plot-container {{
            background-color: white;
            padding: 15px;
            border-radius: 5px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .plot-container img {{
            width: 100%;
            height: auto;
            cursor: zoom-in;
        }}
        .stat-box {{
            display: inline-block;
            background-color: #3498db;
            color: white;
            padding: 15px 25px;
            margin: 10px;
            border-radius: 5px;
            font-size: 18px;
        }}
        .stat-label {{
            font-size: 14px;
            opacity: 0.9;
        }}
        .stat-value {{
            font-size: 24px;
            font-weight: bold;
            margin-top: 5px;
        }}
        .lightbox {{
            display: none;
            position: fixed;
            z-index: 10000;
            inset: 0;
            background: rgba(0, 0, 0, 0.88);
            align-items: center;
            justify-content: center;
            padding: 24px;
            cursor: zoom-out;
        }}
        .lightbox img {{
            max-width: 96vw;
            max-height: 94vh;
            width: auto;
            height: auto;
            border-radius: 6px;
            box-shadow: 0 4px 24px rgba(0,0,0,0.45);
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>{bias_label} Photon Peak Fitting Results</h1>
        <p>4-Gaussian fitting with 0.1% mean tolerance, 10% sigma bounds, 75.7 ns tail cut</p>
        <p>Generated: February 15, 2026</p>
        <p><a href="../analysis_report.html" style="color:#fff; text-decoration:underline;">← Back to Main Power Sweep Summary</a></p>
    </div>
    
    <div class="summary">
        <h2>Summary Statistics</h2>
        <div style="text-align: center;">
            <div class="stat-box">
                <div class="stat-label">Total Blocks</div>
                <div class="stat-value">{len(blocks)}</div>
            </div>
            <div class="stat-box">
                <div class="stat-label">Power Range</div>
                <div class="stat-value">{powers.min():.2f} - {powers.max():.2f} µW</div>
            </div>
            <div class="stat-box">
                <div class="stat-label">Avg R²</div>
                <div class="stat-value">{np.mean(r_squared_list):.4f}</div>
            </div>
        </div>
    </div>
    
    <div class="summary">
        <h2>Fitting Results Table</h2>
        <table>
            <thead>
                <tr>
                    <th>Block</th>
                    <th>Power (µW)</th>
                    <th>n=4 σ (ps)</th>
                    <th>n=3 σ (ps)</th>
                    <th>n=2 σ (ps)</th>
                    <th>n=1 σ (ps)</th>
                    <th>n=4 µ (ns)</th>
                    <th>n=3 µ (ns)</th>
                    <th>n=2 µ (ns)</th>
                    <th>n=1 µ (ns)</th>
                    <th>R²</th>
                </tr>
            </thead>
            <tbody>
"""

# Add table rows
for i, block in enumerate(blocks):
    data = report_fits[str(block)]
    r2 = data['r_squared']
    
    # Color code by R² quality
    row_class = ''
    if r2 > 0.999:
        row_class = 'excellent-fit'
    elif r2 > 0.99:
        row_class = 'good-fit'
    
    sigmas = data['sigmas_ps']
    mus = data['mus_ns']
    
    html_content += f"""                <tr class="{row_class}">
                    <td><strong>{block}</strong></td>
                    <td>{data['power_uw']:.4f}</td>
                    <td>{sigmas[0]:.2f}</td>
                    <td>{sigmas[1]:.2f}</td>
                    <td>{sigmas[2]:.2f}</td>
                    <td>{sigmas[3]:.2f}</td>
                    <td>{mus[0]:.4f}</td>
                    <td>{mus[1]:.4f}</td>
                    <td>{mus[2]:.4f}</td>
                    <td>{mus[3]:.4f}</td>
                    <td>{r2:.6f}</td>
                </tr>
"""

html_content += """            </tbody>
        </table>
    </div>
    
    <div class="summary">
        <h2>Parameter vs Power Plots</h2>
        <div class="plots">
            <div class="plot-container">
                <h3>Plot 1. Width vs Power</h3>
                <img src="peak_widths_vs_power.png" alt="Peak widths vs power">
            </div>
            <div class="plot-container">
                <h3>Plot 2. Mean vs Power</h3>
                <img src="peak_positions_vs_power.png" alt="Peak positions vs power">
            </div>
            <div class="plot-container">
                <h3>Plot 3. Amplitude vs Power</h3>
                <img src="peak_amplitudes_vs_power.png" alt="Peak amplitudes vs power">
            </div>
            <div class="plot-container">
                <h3>Plot 4. Quality vs Power</h3>
                <img src="r_squared_vs_power.png" alt="R² vs power">
            </div>
            <div class="plot-container">
                <h3>Plot 5. Normalized Amplitude vs Power</h3>
                <img src="normalized_amplitude_vs_power.png" alt="Normalized amplitude vs power">
            </div>
            <div class="plot-container">
                <h3>Plot 6. Estimated Photon Number vs Power</h3>
                <img src="estimated_photon_number_vs_power.png" alt="Estimated photon number vs power">
            </div>
        </div>
    </div>
    
    <div class="summary">
        <h2>Individual Block Fit Plots</h2>
        <div class="plots">
"""

# Add individual fit plots for each good fit block
for block in blocks:
    power = report_fits[str(block)]['power_uw']
    r2 = report_fits[str(block)]['r_squared']
    toa_img = f"fitting_histograms/block_{block:03d}_fit_75p7_{toa_suffix}.png"
    legacy_img = f"fitting_histograms/block_{block}_fit_75p7.png"
    image_src = toa_img if (output_dir / toa_img).exists() else legacy_img
    html_content += f"""            <div class="plot-container">
                <h3>Block {block} @ {power:.4f} µW (R² = {r2:.6f})</h3>
                <img src="{image_src}" alt="Block {block} fit">
            </div>
"""

html_content += """        </div>
    </div>

    <div id="lightbox" class="lightbox" aria-hidden="true">
        <img id="lightbox-image" alt="Expanded plot">
    </div>

    <script>
    (function() {
        const lightbox = document.getElementById('lightbox');
        const lightboxImage = document.getElementById('lightbox-image');
        if (!lightbox || !lightboxImage) return;

        document.querySelectorAll('img').forEach((img) => {
            img.addEventListener('click', () => {
                lightboxImage.src = img.src;
                lightboxImage.alt = img.alt || 'Expanded plot';
                lightbox.style.display = 'flex';
                lightbox.setAttribute('aria-hidden', 'false');
            });
        });

        const closeLightbox = () => {
            lightbox.style.display = 'none';
            lightbox.setAttribute('aria-hidden', 'true');
            lightboxImage.src = '';
        };

        lightbox.addEventListener('click', closeLightbox);
        document.addEventListener('keydown', (event) => {
            if (event.key === 'Escape' && lightbox.style.display === 'flex') {
                closeLightbox();
            }
        });
    })();
    </script>
</body>
</html>
"""

with open(html_file, 'w') as f:
    f.write(html_content)

print(f"✓ HTML report saved: {html_file}")

# ============================================================================
# Generate Parameter vs Power Plots
# ============================================================================

# Plot 1: Peak Widths vs Power
fig, ax = plt.subplots(figsize=(12, 7))
ax.plot(powers, sigmas_n4, 'o-', markersize=6, linewidth=2, label='n=4', color='purple', alpha=0.8)
ax.plot(powers, sigmas_n3, 's-', markersize=6, linewidth=2, label='n=3', color='blue', alpha=0.8)
ax.plot(powers, sigmas_n2, '^-', markersize=6, linewidth=2, label='n=2', color='green', alpha=0.8)
ax.plot(powers, sigmas_n1, 'v-', markersize=6, linewidth=2, label='n=1', color='red', alpha=0.8)
ax.set_xlabel('Power (µW)', fontsize=13, weight='bold')
ax.set_ylabel('Peak Width σ (ps)', fontsize=13, weight='bold')
ax.legend(fontsize=12, loc='best')
ax.grid(True, alpha=0.3)
ax.set_xscale('log')
plt.tight_layout()
plt.savefig(output_dir / 'peak_widths_vs_power.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"✓ Saved: peak_widths_vs_power.png")

# Plot 2: Peak Positions vs Power
fig, ax = plt.subplots(figsize=(12, 7))
ax.plot(powers, mus_n4, 'o-', markersize=6, linewidth=2, label='n=4', color='purple', alpha=0.8)
ax.plot(powers, mus_n3, 's-', markersize=6, linewidth=2, label='n=3', color='blue', alpha=0.8)
ax.plot(powers, mus_n2, '^-', markersize=6, linewidth=2, label='n=2', color='green', alpha=0.8)
ax.plot(powers, mus_n1, 'v-', markersize=6, linewidth=2, label='n=1', color='red', alpha=0.8)
ax.set_xlabel('Power (µW)', fontsize=13, weight='bold')
ax.set_ylabel('Peak Position µ (ns)', fontsize=13, weight='bold')
ax.legend(fontsize=12, loc='best')
ax.grid(True, alpha=0.3)
ax.set_xscale('log')
plt.tight_layout()
plt.savefig(output_dir / 'peak_positions_vs_power.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"✓ Saved: peak_positions_vs_power.png")

# Plot 3: Peak Amplitudes vs Power (log-log)
fig, ax = plt.subplots(figsize=(12, 7))
ax.plot(powers, amps_n4, 'o-', markersize=6, linewidth=2, label='n=4', color='purple', alpha=0.8)
ax.plot(powers, amps_n3, 's-', markersize=6, linewidth=2, label='n=3', color='blue', alpha=0.8)
ax.plot(powers, amps_n2, '^-', markersize=6, linewidth=2, label='n=2', color='green', alpha=0.8)
ax.plot(powers, amps_n1, 'v-', markersize=6, linewidth=2, label='n=1', color='red', alpha=0.8)
ax.set_xlabel('Power (µW)', fontsize=13, weight='bold')
ax.set_ylabel('Peak Amplitude (counts)', fontsize=13, weight='bold')
ax.legend(fontsize=12, loc='best')
ax.grid(True, alpha=0.3)
ax.set_xscale('log')
ax.set_yscale('log')
plt.tight_layout()
plt.savefig(output_dir / 'peak_amplitudes_vs_power.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"✓ Saved: peak_amplitudes_vs_power.png")

# Plot 4: R² vs Power
fig, ax = plt.subplots(figsize=(12, 7))
ax.plot(powers, r_squared_list, 'o-', markersize=8, linewidth=2, color='darkblue', alpha=0.8)
ax.axhline(y=0.999, color='green', linestyle='--', linewidth=1.5, alpha=0.5, label='R² = 0.999')
ax.axhline(y=0.99, color='orange', linestyle='--', linewidth=1.5, alpha=0.5, label='R² = 0.99')
ax.set_xlabel('Power (µW)', fontsize=13, weight='bold')
ax.set_ylabel('R² (goodness of fit)', fontsize=13, weight='bold')
ax.legend(fontsize=12, loc='best')
ax.grid(True, alpha=0.3)
ax.set_xscale('log')
ax.set_ylim([0.99, 1.0])
plt.tight_layout()
plt.savefig(output_dir / 'r_squared_vs_power.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"✓ Saved: r_squared_vs_power.png")

# Plot 5: Combined width evolution (all on one plot with different scales)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

# Top panel: n=1 peak (most interesting)
ax1.plot(powers, sigmas_n1, 'v-', markersize=8, linewidth=2.5, color='red', alpha=0.8, label='n=1 (single photon)')
ax1.set_ylabel('n=1 Peak Width σ (ps)', fontsize=13, weight='bold')
ax1.legend(fontsize=11, loc='best')
ax1.grid(True, alpha=0.3)
ax1.set_xscale('log')

# Bottom panel: n=2,3,4 peaks
ax2.plot(powers, sigmas_n4, 'o-', markersize=6, linewidth=2, label='n=4', color='purple', alpha=0.8)
ax2.plot(powers, sigmas_n3, 's-', markersize=6, linewidth=2, label='n=3', color='blue', alpha=0.8)
ax2.plot(powers, sigmas_n2, '^-', markersize=6, linewidth=2, label='n=2', color='green', alpha=0.8)
ax2.set_xlabel('Power (µW)', fontsize=13, weight='bold')
ax2.set_ylabel('Peak Width σ (ps)', fontsize=13, weight='bold')
ax2.legend(fontsize=11, loc='best')
ax2.grid(True, alpha=0.3)
ax2.set_xscale('log')

plt.tight_layout()
plt.savefig(output_dir / 'peak_width_evolution.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"✓ Saved: peak_width_evolution.png")

# Plot 6: Normalized peak amplitude vs power (amplitude per unit power)
fig, ax = plt.subplots(figsize=(12, 7))
norm_amps_n4 = amps_n4 / powers
norm_amps_n3 = amps_n3 / powers
norm_amps_n2 = amps_n2 / powers
norm_amps_n1 = amps_n1 / powers

ax.plot(powers, norm_amps_n4, 'o-', markersize=6, linewidth=2, label='n=4', color='purple', alpha=0.8)
ax.plot(powers, norm_amps_n3, 's-', markersize=6, linewidth=2, label='n=3', color='blue', alpha=0.8)
ax.plot(powers, norm_amps_n2, '^-', markersize=6, linewidth=2, label='n=2', color='green', alpha=0.8)
ax.plot(powers, norm_amps_n1, 'v-', markersize=6, linewidth=2, label='n=1', color='red', alpha=0.8)
ax.set_xlabel('Power (µW)', fontsize=13, weight='bold')
ax.set_ylabel('Normalized Amplitude (counts/µW)', fontsize=13, weight='bold')
ax.set_xscale('log')
ax.set_yscale('log')
ax.legend(fontsize=12, loc='best')
ax.grid(True, alpha=0.3, which='both')
plt.tight_layout()
plt.savefig(output_dir / 'normalized_amplitude_vs_power.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"✓ Saved: normalized_amplitude_vs_power.png")

# Plot 7: Estimated photon number from Poisson statistics (from peak amplitudes)
# The amplitude of each photon peak is proportional to the probability of detecting n photons
# 
# For Poisson distribution: P(n) = (μ^n * e^-μ) / n!
# 
# Strategy: Fit all 4 peaks simultaneously to extract μ
# We normalize amplitudes and fit to Poisson distribution P(n) for n=1,2,3,4

fig, ax = plt.subplots(figsize=(12, 7))

from scipy.optimize import minimize_scalar
from scipy.special import factorial

def poisson_prob(n, mu):
    """Poisson probability for n photons given mean μ"""
    return (mu**n * np.exp(-mu)) / factorial(n)

# Estimate mean photon number using all 4 peaks
photon_numbers = []
poisson_errors = []  # Store chi-square error for each fit
for i, power in enumerate(powers):
    # Get all 4 amplitudes
    A = np.array([amps_n1[i], amps_n2[i], amps_n3[i], amps_n4[i]])
    
    if np.all(A > 0):
        # Normalize amplitudes
        A_norm = A / np.sum(A)
        
        # Fit μ by minimizing chi-square with Poisson model
        # We only have n=1,2,3,4, so we need to account for missing n=0 and n>4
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
        mu_est = result.x
        error = result.fun
        photon_numbers.append(mu_est)
        poisson_errors.append(error)
    else:
        photon_numbers.append(np.nan)
        poisson_errors.append(np.nan)

photon_numbers = np.array(photon_numbers)
poisson_errors = np.array(poisson_errors)

# Linear fit for 1-5 µW power range
fit_mask = np.array([(1.0 <= p <= 5.0) for p in powers])
powers_fit = np.array(powers)[fit_mask]
mu_fit = photon_numbers[fit_mask]

# Remove any NaN values
valid_mask = ~np.isnan(mu_fit)
powers_fit_valid = powers_fit[valid_mask]
mu_fit_valid = mu_fit[valid_mask]

if len(powers_fit_valid) > 2:
    # Linear fit in log-log space: log(μ) = m*log(P) + c
    log_powers = np.log10(powers_fit_valid)
    log_mu = np.log10(mu_fit_valid)
    
    fit_coeffs = np.polyfit(log_powers, log_mu, 1)
    slope, intercept = fit_coeffs
    
    # Generate fit line
    powers_fit_line = np.logspace(np.log10(powers_fit_valid.min()), 
                                  np.log10(powers_fit_valid.max()), 100)
    mu_fit_line = 10**(slope * np.log10(powers_fit_line) + intercept)
    
    # Plot data with error bars and fit
    valid_err = ~np.isnan(poisson_errors)
    powers_err = np.array(powers)[valid_err]
    mu_err = photon_numbers[valid_err]
    yerr = poisson_errors[valid_err]

    ax.errorbar(powers_err, mu_err, yerr=yerr, fmt='o', markersize=6, color='darkblue',
                ecolor='gray', elinewidth=1, capsize=2, alpha=0.7, label='Estimated µ (4-peak Poisson fit)')
    ax.plot(powers_fit_line, mu_fit_line, 'r--', linewidth=2.5, alpha=0.8, 
            label=f'Linear fit (1-5 µW): µ ∝ P^{slope:.2f}')
else:
        valid_err = ~np.isnan(poisson_errors)
        powers_err = np.array(powers)[valid_err]
        mu_err = photon_numbers[valid_err]
        yerr = poisson_errors[valid_err]

        ax.errorbar(powers_err, mu_err, yerr=yerr, fmt='o-', markersize=6, linewidth=2.0, color='darkblue',
            ecolor='gray', elinewidth=1, capsize=2, alpha=0.8, label='Estimated µ (4-peak Poisson fit)')

ax.set_xlabel('Power (µW)', fontsize=13, weight='bold')
ax.set_ylabel('Mean Photon Number µ', fontsize=13, weight='bold')
ax.set_xscale('log')
ax.set_yscale('log')
ax.legend(fontsize=11, loc='best')
ax.grid(True, alpha=0.3, which='both')
plt.tight_layout()
plt.savefig(output_dir / 'estimated_photon_number_vs_power.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"✓ Saved: estimated_photon_number_vs_power.png")
print("="*80)
print(f"\n✓ HTML report: {html_file}")
print(f"✓ All plots saved to: {output_dir}/")
print(f"\nOpen the HTML file in your browser to view the interactive report!")
print("="*80)
