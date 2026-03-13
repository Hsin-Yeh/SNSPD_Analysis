#!/usr/bin/env python3
"""
Generate HTML page for additional power sweep analysis plots for a specific bias voltage.
This creates a separate page showing count_rate, dark_analysis, histograms, etc.
"""

import argparse
from pathlib import Path

# Parse arguments
parser = argparse.ArgumentParser(description='Generate power sweep analysis HTML page')
parser.add_argument('--bias', required=True, help='Bias voltage label (e.g., 70mV, 73mV, 74mV, 78mV)')
args = parser.parse_args()

bias_label = args.bias

# Configuration
BASE_DIR = Path(f'/Users/ya/SNSPD_analyzed_output/TCSPC/SMSPD_3/power_sweep/{bias_label}')
OUTPUT_FILE = BASE_DIR / 'power_analysis.html'

# Define plot files to check and include
plot_files = [
    {'file': '1_count_rate_vs_power_original_75.0-79.0ns.png', 'title': '1. Count Rate vs Power', 
     'desc': 'Detection count rate as a function of laser power. Shows the linear regime and any saturation effects.'},
    {'file': '2_dark_analysis_comparison_75.0-79.0ns.png', 'title': '2. Dark Count Analysis', 
     'desc': 'Comparison of different dark count estimation methods and their impact on signal analysis.'},
    {'file': '3_dark_subtraction_methods_fit_75.0-79.0ns.png', 'title': '3. Dark Subtraction Methods', 
     'desc': 'Evaluation of various dark count subtraction techniques and their effectiveness.'},
    {'file': '4_oot_region_difference_75.0-79.0ns.png', 'title': '4. Out-of-Time Region Analysis', 
     'desc': 'Analysis of counts in the out-of-time window to characterize background and afterpulsing.'},
    {'file': '5_histograms_power_comparison_75.0-79.0ns.png', 'title': '5. Histogram Power Comparison', 
     'desc': 'Overlay of time-resolved histograms at different power levels showing photon peak evolution.'},
    {'file': '5_peak_ratio_vs_power.png', 'title': '5. Peak Ratio vs Power', 
     'desc': 'Ratio of different photon number peaks as a function of power, revealing Poisson statistics.'},
    {'file': '6_photon_number_analysis.png', 'title': '6. Photon Number Analysis', 
     'desc': 'Comprehensive photon number resolution analysis from histogram peak fitting.'},
    {'file': '0_histograms_full_linear.png', 'title': '0. Histograms (Full Range, Linear Scale)', 
     'desc': 'Complete time-resolved histograms on linear scale showing full arrival time distribution.'},
    {'file': '0_histograms_full_log.png', 'title': '0. Histograms (Full Range, Log Scale)', 
     'desc': 'Complete time-resolved histograms on log scale for better visibility of low-count regions.'},
    {'file': '0_histograms_linear_75.0-79.0ns.png', 'title': '0. Histograms (Zoomed, Linear Scale)', 
     'desc': 'Zoomed view of photon arrival peaks (75.0-79.0 ns) on linear scale.'},
    {'file': '0_histograms_log_75.0-79.0ns.png', 'title': '0. Histograms (Zoomed, Log Scale)', 
     'desc': 'Zoomed view of photon arrival peaks (75.0-79.0 ns) on log scale.'},
]

# Check which plots exist
available_plots = []
for plot in plot_files:
    plot_path = BASE_DIR / plot['file']
    if plot_path.exists():
        available_plots.append(plot)

if not available_plots:
    print(f"⚠️  No analysis plots found for {bias_label}")
    print(f"   Expected location: {BASE_DIR}")
    exit(1)

# Generate HTML
html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{bias_label} - Power Sweep Analysis</title>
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
        }}
        .plot-container {{
            margin: 30px 0;
            padding: 20px;
            background: #f9f9f9;
            border-radius: 5px;
        }}
        .plot-container h3 {{
            color: #333;
            margin-top: 0;
            font-size: 1.3em;
        }}
        .plot-container img {{
            max-width: 100%;
            height: auto;
            border-radius: 5px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.15);
            display: block;
            margin: 15px auto;
        }}
        .plot-description {{
            color: #666;
            font-style: italic;
            margin-top: 10px;
            padding: 10px;
            background: white;
            border-left: 3px solid #667eea;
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
    </style>
</head>
<body>
    <div class="header">
        <h1>📊 Power Sweep Analysis: {bias_label}</h1>
        <div class="subtitle">SMSPD_3 Device | Additional Analysis Plots</div>
    </div>

    <div class="nav-links">
        <a href="power_sweep_summary.html">← Back to Summary</a>
        <a href="peak_fits_75p7/fitting_results_report.html">View Photon Peak Fitting Report</a>
    </div>

    <div class="section">
        <h2>Overview</h2>
        <p>This page presents additional analysis plots from the power sweep measurement at {bias_label} bias voltage. 
        These plots complement the photon number-resolved analysis by showing count rates, dark count analysis, 
        histogram overlays, and other diagnostic information.</p>
        
        <div class="info-box">
            <strong>Analysis Parameters:</strong>
            <ul>
                <li><strong>Time Window:</strong> 75.0-79.0 ns (4 ns window around photon peaks)</li>
                <li><strong>Bias Voltage:</strong> {bias_label}</li>
                <li><strong>Number of Plots:</strong> {len(available_plots)}</li>
            </ul>
        </div>
    </div>

    <div class="section">
        <h2>Analysis Plots</h2>
"""

# Add each available plot
for plot in available_plots:
    html_content += f"""
        <div class="plot-container">
            <h3>{plot['title']}</h3>
            <img src="{plot['file']}" alt="{plot['title']}">
            <div class="plot-description">
                <strong>Description:</strong> {plot['desc']}
            </div>
        </div>
"""

html_content += """
    </div>

    <div class="footer">
        Generated by generate_bias_analysis_html.py | SNSPD Analysis Pipeline
    </div>
</body>
</html>
"""

# Save HTML
with open(OUTPUT_FILE, 'w') as f:
    f.write(html_content)

print(f"✓ HTML page saved: {OUTPUT_FILE}")
print(f"✓ Included {len(available_plots)} plots")
print(f"\nGenerated: {OUTPUT_FILE}")
