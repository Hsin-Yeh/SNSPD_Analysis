#!/usr/bin/env python3
"""
Generate comprehensive power sweep summary HTML across all bias voltages
Aggregates photon number fitting results from all bias voltage analyses
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use('Agg')

# Configuration
BASE_OUTPUT_DIR = Path('/Users/ya/SNSPD_analyzed_output/TCSPC/SMSPD_3/power_sweep')
BIAS_VOLTAGES = ['70mV', '73mV', '74mV', '78mV']
OUTPUT_DIR = BASE_OUTPUT_DIR / 'photon_number_summary'
OUTPUT_DIR.mkdir(exist_ok=True)

def load_bias_data(bias):
    """Load fitting results for a specific bias voltage"""
    results_file = BASE_OUTPUT_DIR / bias / 'peak_fits_75p7' / 'fit_results_summary.json'
    
    if not results_file.exists():
        print(f"⚠️  No results found for {bias}")
        return None
    
    with open(results_file, 'r') as f:
        data = json.load(f)
    
    # Extract power, amplitudes, R² for all blocks
    blocks = []
    powers = []
    amplitudes_all = []
    r_squared_all = []
    
    for block_str, block_data in data.items():
        block_id = int(block_str)
        
        # Filter blocks >166
        if block_id > 166:
            continue
        
        blocks.append(block_id)
        powers.append(block_data['power_uw'])
        amplitudes_all.append(block_data['amplitudes'])
        r_squared_all.append(block_data['r_squared'])
    
    # Sort by block ID
    sort_idx = np.argsort(blocks)
    blocks = np.array(blocks)[sort_idx]
    powers = np.array(powers)[sort_idx]
    amplitudes_all = np.array(amplitudes_all)[sort_idx]
    r_squared_all = np.array(r_squared_all)[sort_idx]
    
    return {
        'blocks': blocks,
        'powers': powers,
        'amplitudes': amplitudes_all,
        'r_squared': r_squared_all
    }

def poisson_prob(n, mu):
    """Poisson probability P(n|μ) = μ^n * e^(-μ) / n!"""
    from math import factorial
    return (mu**n * np.exp(-mu)) / factorial(n)

def chi_square_poisson(mu, A_norm_measured):
    """Chi-square for Poisson fit to normalized amplitudes"""
    A_expected = np.array([poisson_prob(n, mu) for n in [1, 2, 3, 4]])
    return np.sum((A_norm_measured - A_expected)**2)

def estimate_mean_photon_number(amplitudes):
    """Estimate mean photon number from 4 peak amplitudes using Poisson statistics"""
    # Normalize amplitudes
    total_amp = np.sum(amplitudes)
    if total_amp == 0:
        return np.nan, np.nan
    
    A_norm = amplitudes / total_amp
    
    # Chi-square minimization
    from scipy.optimize import minimize_scalar
    result = minimize_scalar(
        lambda mu: chi_square_poisson(mu, A_norm),
        bounds=(0.1, 10.0),
        method='bounded'
    )
    
    mu_best = result.fun if result.success else np.nan
    chi_square_min = result.fun
    
    return result.x if result.success else np.nan, chi_square_min

def linear_func(x, a, b):
    """Linear function for log-log fits"""
    return a * x + b

# Load data for all bias voltages
print("="*80)
print("LOADING DATA FROM ALL BIAS VOLTAGES")
print("="*80)

all_bias_data = {}
for bias in BIAS_VOLTAGES:
    print(f"\nLoading {bias}...")
    data = load_bias_data(bias)
    if data is not None:
        # Estimate photon numbers
        photon_numbers = []
        chi_squares = []
        
        for amps in data['amplitudes']:
            mu, chi2 = estimate_mean_photon_number(amps)
            photon_numbers.append(mu)
            chi_squares.append(chi2)
        
        data['photon_numbers'] = np.array(photon_numbers)
        data['chi_squares'] = np.array(chi_squares)
        
        all_bias_data[bias] = data
        print(f"  ✓ {len(data['blocks'])} blocks loaded")
        print(f"  ✓ Power range: {data['powers'].min():.4f} - {data['powers'].max():.4f} µW")
        print(f"  ✓ Mean photon number range: {np.nanmin(data['photon_numbers']):.3f} - {np.nanmax(data['photon_numbers']):.3f}")

# Create comprehensive plots
print("\n" + "="*80)
print("GENERATING COMPREHENSIVE PLOTS")
print("="*80)

# Plot 1: Photon number vs Power for all bias voltages
fig, ax = plt.subplots(figsize=(12, 8))
colors = plt.cm.viridis(np.linspace(0, 0.85, len(BIAS_VOLTAGES)))

for i, bias in enumerate(BIAS_VOLTAGES):
    if bias not in all_bias_data:
        continue
    
    data = all_bias_data[bias]
    powers = data['powers']
    photon_nums = data['photon_numbers']
    chi_squares = data['chi_squares']
    
    # Filter out NaN values
    valid = ~np.isnan(photon_nums)
    powers_valid = powers[valid]
    photon_nums_valid = photon_nums[valid]
    chi_squares_valid = chi_squares[valid]
    
    # Plot with error bars
    ax.errorbar(powers_valid, photon_nums_valid, yerr=np.sqrt(chi_squares_valid),
                fmt='o', markersize=5, capsize=3, alpha=0.7, 
                color=colors[i], label=f'Bias = {bias}')

ax.set_xlabel('Laser Power (µW)', fontsize=13, weight='bold')
ax.set_ylabel('Mean Photon Number μ', fontsize=13, weight='bold')
ax.legend(fontsize=11, loc='upper left')
ax.grid(True, alpha=0.3)
ax.set_xlim(left=0)
ax.set_ylim(bottom=0)

plt.tight_layout()
output_file = OUTPUT_DIR / 'photon_number_vs_power_all_bias.png'
fig.savefig(output_file, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"✓ Saved: {output_file.name}")

# Plot 2: Log-log plot with power law fits
fig, ax = plt.subplots(figsize=(12, 8))

for i, bias in enumerate(BIAS_VOLTAGES):
    if bias not in all_bias_data:
        continue
    
    data = all_bias_data[bias]
    powers = data['powers']
    photon_nums = data['photon_numbers']
    
    # Filter valid data
    valid = (~np.isnan(photon_nums)) & (photon_nums > 0) & (powers > 0)
    powers_valid = powers[valid]
    photon_nums_valid = photon_nums[valid]
    
    # Plot data
    ax.loglog(powers_valid, photon_nums_valid, 'o', markersize=6, 
              alpha=0.7, color=colors[i], label=f'{bias} data')
    
    # Linear fit in log-log space (1-5 µW range)
    fit_mask = (powers_valid >= 1.0) & (powers_valid <= 5.0)
    if np.sum(fit_mask) >= 3:
        log_P_fit = np.log10(powers_valid[fit_mask])
        log_mu_fit = np.log10(photon_nums_valid[fit_mask])
        
        popt, _ = curve_fit(linear_func, log_P_fit, log_mu_fit)
        slope, intercept = popt
        
        # Plot fit line
        P_fit_line = np.logspace(np.log10(powers_valid[fit_mask].min()),
                                  np.log10(powers_valid[fit_mask].max()), 100)
        mu_fit_line = 10**(slope * np.log10(P_fit_line) + intercept)
        
        ax.loglog(P_fit_line, mu_fit_line, '--', linewidth=2, 
                  color=colors[i], alpha=0.8, 
                  label=f'{bias} fit (slope={slope:.3f})')

ax.set_xlabel('Laser Power (µW)', fontsize=13, weight='bold')
ax.set_ylabel('Mean Photon Number μ', fontsize=13, weight='bold')
ax.legend(fontsize=10, loc='lower right', ncol=2)
ax.grid(True, alpha=0.3, which='both')

plt.tight_layout()
output_file = OUTPUT_DIR / 'photon_number_vs_power_loglog.png'
fig.savefig(output_file, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"✓ Saved: {output_file.name}")

# Plot 3: Fit quality comparison (R² vs Power)
fig, ax = plt.subplots(figsize=(12, 8))

for i, bias in enumerate(BIAS_VOLTAGES):
    if bias not in all_bias_data:
        continue
    
    data = all_bias_data[bias]
    powers = data['powers']
    r_squared = data['r_squared']
    
    ax.plot(powers, r_squared, 'o-', markersize=5, alpha=0.7, 
            color=colors[i], label=f'Bias = {bias}')

ax.axhline(0.95, color='red', linestyle='--', linewidth=2, alpha=0.5, label='R² = 0.95 threshold')
ax.set_xlabel('Laser Power (µW)', fontsize=13, weight='bold')
ax.set_ylabel('R² (Fit Quality)', fontsize=13, weight='bold')
ax.legend(fontsize=11, loc='lower right')
ax.grid(True, alpha=0.3)
ax.set_ylim([0.9, 1.0])

plt.tight_layout()
output_file = OUTPUT_DIR / 'fit_quality_vs_power_all_bias.png'
fig.savefig(output_file, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"✓ Saved: {output_file.name}")

# Plot 4: Normalized amplitudes for all peaks
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()

peak_labels = ['n=1', 'n=2', 'n=3', 'n=4']
for peak_idx in range(4):
    ax = axes[peak_idx]
    
    for i, bias in enumerate(BIAS_VOLTAGES):
        if bias not in all_bias_data:
            continue
        
        data = all_bias_data[bias]
        powers = data['powers']
        amplitudes = data['amplitudes'][:, peak_idx]
        
        # Normalize by total amplitude
        total_amps = np.sum(data['amplitudes'], axis=1)
        norm_amps = amplitudes / total_amps
        
        ax.plot(powers, norm_amps, 'o-', markersize=5, alpha=0.7,
                color=colors[i], label=f'{bias}')
    
    ax.set_xlabel('Laser Power (µW)', fontsize=11, weight='bold')
    ax.set_ylabel('Normalized Amplitude', fontsize=11, weight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

plt.tight_layout()
output_file = OUTPUT_DIR / 'normalized_amplitudes_all_peaks.png'
fig.savefig(output_file, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"✓ Saved: {output_file.name}")

# Generate HTML report
print("\n" + "="*80)
print("GENERATING HTML REPORT")
print("="*80)

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SNSPD Power Sweep Summary - Photon Number Analysis</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 1400px;
            margin: 0 auto;
            padding: 30px;
            background-color: #f5f5f5;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        h1 {{
            margin: 0 0 10px 0;
            font-size: 2.2em;
        }}
        .subtitle {{
            font-size: 1.1em;
            opacity: 0.95;
            margin: 5px 0;
        }}
        .section {{
            background: white;
            padding: 25px;
            margin-bottom: 25px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h2 {{
            color: #667eea;
            border-bottom: 3px solid #667eea;
            padding-bottom: 10px;
            margin-top: 0;
        }}
        .plot-container {{
            margin: 20px 0;
            text-align: center;
        }}
        .plot-container img {{
            max-width: 100%;
            height: auto;
            border-radius: 5px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.15);
            cursor: zoom-in;
        }}
        .plot-title {{
            font-weight: bold;
            font-size: 1.2em;
            margin-bottom: 10px;
            color: #333;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #667eea;
            color: white;
            font-weight: bold;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .info-box {{
            background: #e3f2fd;
            border-left: 4px solid #2196F3;
            padding: 15px;
            margin: 15px 0;
            border-radius: 4px;
        }}
        .warning-box {{
            background: #fff3cd;
            border-left: 4px solid #ffc107;
            padding: 15px;
            margin: 15px 0;
            border-radius: 4px;
        }}
        .footer {{
            text-align: center;
            padding: 20px;
            color: #666;
            font-size: 0.9em;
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
        <h1>📊 SNSPD Power Sweep Summary</h1>
        <div class="subtitle">Photon Number-Resolved Analysis Across Multiple Bias Voltages</div>
        <div class="subtitle">SMSPD_3 Device | 4-Gaussian Peak Fitting with Poisson Statistics</div>
    </div>

    <div class="section">
        <h2>Overview</h2>
        <p>This report presents a comprehensive analysis of photon number-resolved measurements across multiple bias voltages. 
        The analysis uses 4-Gaussian peak fitting to extract individual photon number peaks (n=1,2,3,4) from TCSPC histograms, 
        and employs Poisson statistics to estimate the mean photon number μ at each laser power level.</p>
        
        <div class="info-box">
            <strong>Analysis Method:</strong>
            <ul>
                <li><strong>Peak Fitting:</strong> Multi-Gaussian model with fixed mean positions (from high-SNR reference block)</li>
                <li><strong>Mean Tolerance:</strong> ±0.1% (±75 ps at 75 ns)</li>
                <li><strong>Sigma Tolerance:</strong> ±10% from reference block</li>
                <li><strong>Adaptive Tail Cut:</strong> 75.7 ns (blocks ≤160), 75.75 ns (blocks >160)</li>
                <li><strong>Poisson Estimation:</strong> Chi-square minimization on normalized peak amplitudes</li>
                <li><strong>Quality Filter:</strong> Only blocks ≤166 included in analysis</li>
            </ul>
        </div>
        
        <table>
            <tr>
                <th>Bias Voltage</th>
                <th>Blocks Analyzed</th>
                <th>Power Range (µW)</th>
                <th>Mean Photon Number Range</th>
            </tr>
"""

# Add summary statistics table
for bias in BIAS_VOLTAGES:
    if bias not in all_bias_data:
        continue
    
    data = all_bias_data[bias]
    n_blocks = len(data['blocks'])
    power_min = data['powers'].min()
    power_max = data['powers'].max()
    mu_min = np.nanmin(data['photon_numbers'])
    mu_max = np.nanmax(data['photon_numbers'])
    
    html_content += f"""            <tr>
                <td><strong>{bias}</strong></td>
                <td>{n_blocks}</td>
                <td>{power_min:.4f} - {power_max:.4f}</td>
                <td>{mu_min:.3f} - {mu_max:.3f}</td>
            </tr>
"""

html_content += """        </table>
    </div>

    <div class="section">
        <h2>Plot 1: Mean Photon Number vs Laser Power (All Bias Voltages)</h2>
        <div class="plot-container">
            <img src="photon_number_vs_power_all_bias.png" alt="Photon number vs power">
        </div>
        <p><strong>Description:</strong> This plot shows the estimated mean photon number μ as a function of laser power 
        for all bias voltages. Error bars represent the chi-square goodness-of-fit from the Poisson model. 
        The linear relationship indicates that detection efficiency is approximately constant across the power range.</p>
    </div>

    <div class="section">
        <h2>Plot 2: Power Law Analysis (Log-Log Scale)</h2>
        <div class="plot-container">
            <img src="photon_number_vs_power_loglog.png" alt="Log-log plot">
        </div>
        <p><strong>Description:</strong> Log-log plot with power law fits (μ ∝ P^slope) in the 1-5 µW range. 
        The slope indicates how mean photon number scales with laser power. A slope of 1.0 would indicate perfect linearity.</p>
    </div>

    <div class="section">
        <h2>Plot 3: Gaussian Fit Quality vs Laser Power</h2>
        <div class="plot-container">
            <img src="fit_quality_vs_power_all_bias.png" alt="Fit quality">
        </div>
        <p><strong>Description:</strong> R² values from the 4-Gaussian fits as a function of laser power. 
        The red dashed line indicates the R²=0.95 threshold. Higher values indicate better fit quality. 
        Fit quality generally improves with power as photon peaks become more resolved.</p>
    </div>

    <div class="section">
        <h2>Plot 4: Normalized Peak Amplitudes (All Photon Numbers)</h2>
        <div class="plot-container">
            <img src="normalized_amplitudes_all_peaks.png" alt="Normalized amplitudes">
        </div>
        <p><strong>Description:</strong> Evolution of normalized peak amplitudes (relative to total amplitude) 
        for each photon number as a function of laser power. These distributions should follow Poisson statistics: 
        P(n|μ) = μⁿ·e⁻μ / n!. At low powers, the n=1 peak dominates; at higher powers, multi-photon peaks (n=2,3,4) increase.</p>
    </div>

    <div class="section">
        <h2>Combined Power Sweep Analysis</h2>
        <p>The following plots show the combined analysis results from the power sweep study across all bias voltages.</p>
        
        <div class="plot-container">
            <h3>Combined Bias Comparison</h3>
            <img src="../combined/combined_bias_comparison.png" alt="Bias comparison">
        </div>
        
        <div class="plot-container">
            <h3>Combined Power Sweep (Linear Scale)</h3>
            <img src="../combined/combined_power_sweep_linear.png" alt="Power sweep linear">
        </div>
        
        <div class="plot-container">
            <h3>Combined Power Sweep (Log-Log Scale)</h3>
            <img src="../combined/combined_power_sweep_loglog.png" alt="Power sweep loglog">
        </div>
        
        <div class="plot-container">
            <h3>Combined Power Sweep with Fits</h3>
            <img src="../combined/combined_power_sweep_loglog_fit.png" alt="Power sweep with fits">
        </div>
        
        <div class="plot-container">
            <h3>Combined Power Sweep Saturation Analysis</h3>
            <img src="../combined/combined_power_sweep_saturation.png" alt="Saturation analysis">
        </div>
        
        <div class="plot-container">
            <h3>Dark Count Comparison</h3>
            <img src="../combined/combined_plot2_dark_comparison.png" alt="Dark comparison">
        </div>
        
        <div class="plot-container">
            <h3>Combined Plot 1 (Linear)</h3>
            <img src="../combined/combined_plot1_linear.png" alt="Plot 1 linear">
        </div>
        
        <div class="plot-container">
            <h3>Combined Plot 1 (Log-Log)</h3>
            <img src="../combined/combined_plot1_loglog.png" alt="Plot 1 loglog">
        </div>
    </div>

    <div class="section">
        <h2>Individual Bias Voltage Reports</h2>
        <ul>
"""

# Add links to individual reports
for bias in BIAS_VOLTAGES:
    if bias not in all_bias_data:
        continue
    html_content += f"""            <li><strong>{bias}:</strong> <a href="../{bias}/peak_fits_75p7/fitting_results_report.html">View detailed report</a></li>
"""

html_content += """        </ul>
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

    <div class="footer">
        Generated by generate_power_sweep_summary.py | SNSPD Analysis Pipeline
    </div>
</body>
</html>
"""

# Save HTML
html_file = OUTPUT_DIR / 'power_sweep_summary.html'
with open(html_file, 'w') as f:
    f.write(html_content)

print(f"\n✓ HTML report saved: {html_file}")
print(f"✓ All plots saved to: {OUTPUT_DIR}")
print("\n" + "="*80)
print("✓ POWER SWEEP SUMMARY COMPLETE!")
print("="*80)
print(f"\nOpen the HTML file to view the comprehensive report:")
print(f"  {html_file}")
print("\n")
