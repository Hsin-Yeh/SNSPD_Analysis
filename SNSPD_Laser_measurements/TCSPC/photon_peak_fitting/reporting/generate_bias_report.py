#!/usr/bin/env python3
"""
Generate comprehensive HTML report for a bias voltage.
Combines photon peak fitting results with power sweep analysis plots.
"""

import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import re
from typing import Optional
import sys

TCSPC_ROOT = Path('/Users/ya/Documents/Projects/SNSPD/SNSPD_Analysis/SNSPD_Laser_measurements/TCSPC')
if str(TCSPC_ROOT) not in sys.path:
    sys.path.insert(0, str(TCSPC_ROOT))
PHOTON_ROOT = Path(__file__).resolve().parent.parent
if str(PHOTON_ROOT) not in sys.path:
    sys.path.insert(0, str(PHOTON_ROOT))

from channel_layout import channel_power_sweep_root

from report_layout import load_layout_config, ordered_existing_files


def remap_to_current_window(filename: str, suffix: Optional[str]) -> str:
    if not suffix:
        return filename
    return re.sub(r'_[0-9]+\.[0-9]+-[0-9]+\.[0-9]+ns\.png$', f'_{suffix}.png', filename)

# Parse arguments
parser = argparse.ArgumentParser(description='Generate comprehensive bias voltage report')
parser.add_argument('--bias', required=True, help='Bias voltage label (e.g., 70mV, 73mV, 74mV, 78mV)')
parser.add_argument('--channel', required=True, help='Channel label (e.g., 2-7, 1-8)')
args = parser.parse_args()

bias_label = args.bias
channel_label = args.channel

# Configuration
BASE_DIR = channel_power_sweep_root(channel_label) / bias_label
RESULTS_FILE = BASE_DIR / 'peak_fits_75p7' / 'fit_results_summary.json'
OUTPUT_FILE = BASE_DIR / 'analysis_report.html'
ANALYSIS_SUMMARY_FILE = BASE_DIR / 'analysis_summary.json'
results = {}
good_fits = {}
blocks = []

if RESULTS_FILE.exists():
    with open(RESULTS_FILE, 'r') as f:
        results = json.load(f)

    good_fits = {k: v for k, v in results.items() 
                 if v['r_squared'] > 0.95 and int(k) <= 166}
    blocks = sorted([int(k) for k in good_fits.keys()])

# Extract data
powers = []
r_squared_list = []

for block in blocks:
    data = good_fits[str(block)]
    powers.append(data['power_uw'])
    r_squared_list.append(data['r_squared'])

powers = np.array(powers)
r_squared_list = np.array(r_squared_list)

# Check for additional analysis plots
plot_files = [
    '1_count_rate_vs_power_original_75.0-79.0ns.png',
    '2_dark_analysis_comparison_75.0-79.0ns.png',
    '3_dark_subtraction_methods_fit_75.0-79.0ns.png',
    '4_oot_region_difference_75.0-79.0ns.png',
    '5_histograms_power_comparison_75.0-79.0ns.png',
    '5_peak_ratio_vs_power.png',
    '6_photon_number_analysis.png',
    '0_histograms_full_linear.png',
    '0_histograms_full_log.png',
    '0_histograms_linear_75.0-79.0ns.png',
    '0_histograms_log_75.0-79.0ns.png',
]

layout = load_layout_config()
bias_layout = layout.get('bias_report', {})
preferred_order = bias_layout.get('plot_order', plot_files)
hidden_plots = set(bias_layout.get('hidden_plots', []))

analysis_summary = {}
if ANALYSIS_SUMMARY_FILE.exists():
    with open(ANALYSIS_SUMMARY_FILE, 'r') as f:
        analysis_summary = json.load(f)

current_plot_paths = []
for value in analysis_summary.get('plot_paths', {}).values():
    current_plot_paths.append(Path(value).name)

time_window = analysis_summary.get('time_window_ns', {})
t_min = time_window.get('t_min')
t_max = time_window.get('t_max')
window_suffix = f'{t_min:.1f}-{t_max:.1f}ns' if t_min is not None and t_max is not None else None

preferred_order = [remap_to_current_window(name, window_suffix) for name in preferred_order]
hidden_plots = {remap_to_current_window(name, window_suffix) for name in hidden_plots}

if t_min is not None and t_max is not None:
    current_plot_paths.extend([
        f'1_count_rate_vs_power_original_{t_min:.1f}-{t_max:.1f}ns.png',
        f'2_dark_analysis_comparison_{t_min:.1f}-{t_max:.1f}ns.png',
        f'3_dark_subtraction_methods_fit_{t_min:.1f}-{t_max:.1f}ns.png',
        f'4_oot_region_difference_{t_min:.1f}-{t_max:.1f}ns.png',
        f'5_histograms_power_comparison_{t_min:.1f}-{t_max:.1f}ns.png',
        f'0_histograms_linear_{t_min:.1f}-{t_max:.1f}ns.png',
        f'0_histograms_log_{t_min:.1f}-{t_max:.1f}ns.png',
    ])

current_plot_paths.extend(['0_histograms_full_linear.png', '0_histograms_full_log.png'])
current_plot_paths = list(dict.fromkeys(current_plot_paths))

if current_plot_paths:
    preferred_order = [name for name in current_plot_paths if name not in hidden_plots]

if window_suffix:
    all_png = [p.name for p in BASE_DIR.glob('*.png')]
    filtered_png = []
    pattern = re.compile(r'_[0-9]+\.[0-9]+-[0-9]+\.[0-9]+ns\.png$')
    for name in all_png:
        if pattern.search(name):
            if name.endswith(f'_{window_suffix}.png'):
                filtered_png.append(name)
        else:
            filtered_png.append(name)
    preferred_set = set(preferred_order)
    leftovers = sorted([name for name in filtered_png if name not in preferred_set and name not in hidden_plots])
    available_plots = [name for name in preferred_order if name in set(filtered_png)] + leftovers
else:
    available_plots = ordered_existing_files(BASE_DIR, preferred_order, hidden_plots)

# Generate HTML
html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{bias_label} - Complete Analysis</title>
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
        .nav-links {{
            background: white;
            padding: 15px 25px;
            margin-bottom: 25px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .nav-links a {{
            color: #667eea;
            text-decoration: none;
            margin-right: 20px;
            font-weight: 600;
        }}
        .nav-links a:hover {{
            text-decoration: underline;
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
            font-size: 1.6em;
        }}
        .plot-container {{
            margin: 30px 0;
            padding: 20px;
            background: #f9f9f9;
            border-radius: 5px;
        }}
        .plots-container {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin: 20px 0;
        }}
        .plot-container h3 {{
            color: #333;
            margin-top: 0;
            font-size: 1.2em;
        }}
        .plot-container img {{
            max-width: 100%;
            height: auto;
            border-radius: 5px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.15);
            display: block;
            margin: 15px auto;
            cursor: zoom-in;
        }}
        @media (max-width: 1024px) {{
            .plots-container {{
                grid-template-columns: 1fr;
            }}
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
        <h1>📊 Complete Analysis: {bias_label}</h1>
        <div class="subtitle">SMSPD_3 Device | Channel {channel_label} | Photon Peak Fitting & Power Sweep Analysis</div>
    </div>

    <div class="nav-links">
        <a href="../../channel_summary.html">← Back to Channel Summary</a>
    </div>

    <div class="section">
        <h2>Overview</h2>
        <p>This page presents the complete analysis for {bias_label} bias voltage. It always shows the counting-analysis plots,
        and includes photon peak fitting information when valid fitting results are available.</p>
        
        <div class="info-box">
            <strong>Summary Statistics:</strong>
            <ul>
                <li><strong>Good Fits:</strong> {len(blocks)} blocks</li>
                <li><strong>Power Range:</strong> {'-' if len(powers) == 0 else f'{powers.min():.4f} - {powers.max():.4f} µW'}</li>
                <li><strong>R² Range:</strong> {'No valid fits' if len(r_squared_list) == 0 else f'{r_squared_list.min():.6f} - {r_squared_list.max():.6f}'}</li>
                <li><strong>Additional Analysis Plots:</strong> {len(available_plots)}</li>
            </ul>
        </div>
        {'<div class="info-box"><strong>Note:</strong> No valid photon-peak fits were found for current criteria, but the counting analysis below is still available.</div>' if len(blocks) == 0 else ''}
    </div>

    <div class="section">
        <h2>Counting Analysis</h2>
        <p>Count rate, dark count, and histogram analysis showing detector performance vs laser power.</p>
        
        <div class="plots-container">
"""

# Add available analysis plots
for plot_file in available_plots:
    plot_name = plot_file.replace('_75.0-79.0ns.png', '').replace('_75.0-80.0ns.png', '').replace('.png', '')
    html_content += f"""            <div class="plot-container">
                <h3>{plot_name.replace('_', ' ').title()}</h3>
                <img src="{plot_file}" alt="{plot_name}"
                     onerror="this.style.display='none'; this.nextElementSibling.style.display='block';">
                <p style="display:none; color:#888; font-style:italic;">Plot not available</p>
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

    <div class="footer">
        <p>Generated by generate_bias_report.py | SNSPD Analysis Pipeline</p>
        <p>Device: SMSPD_3 | Bias: {bias_label}</p>
    </div>
</body>
</html>
"""

# Save HTML
with open(OUTPUT_FILE, 'w') as f:
    f.write(html_content)

print(f"✓ Comprehensive analysis report saved: {OUTPUT_FILE}")
print(f"✓ Included {len(blocks)} good fits")
print(f"✓ Included {len(available_plots)} power sweep analysis plots")
print(f"\nGenerated: {OUTPUT_FILE}")
