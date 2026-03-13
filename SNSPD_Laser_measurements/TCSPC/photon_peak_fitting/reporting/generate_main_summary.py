#!/usr/bin/env python3
"""Generate channel-level TCSPC summary HTML."""

import argparse
import json
from pathlib import Path
import sys

TCSPC_ROOT = Path('/Users/ya/Documents/Projects/SNSPD/SNSPD_Analysis/SNSPD_Laser_measurements/TCSPC')
if str(TCSPC_ROOT) not in sys.path:
    sys.path.insert(0, str(TCSPC_ROOT))
PHOTON_ROOT = Path(__file__).resolve().parent.parent
if str(PHOTON_ROOT) not in sys.path:
    sys.path.insert(0, str(PHOTON_ROOT))

from channel_layout import (
    channel_root,
    channel_power_sweep_root,
    channel_bias_sweep_root,
    discover_biases,
    discover_bias_sweep_entries,
)
from report_layout import load_layout_config, ordered_visible_plots


def get_power_bias_summary(power_root: Path, bias: str):
    results_file = power_root / bias / 'peak_fits_75p7' / 'fit_results_summary.json'
    if results_file.exists():
        with open(results_file, 'r') as f:
            data = json.load(f)

        blocks = [int(k) for k in data.keys() if int(k) <= 166]
        if blocks:
            powers = [data[str(b)]['power_uw'] for b in blocks if str(b) in data]
            if powers:
                return {
                    'n_blocks': len(blocks),
                    'power_min': min(powers),
                    'power_max': max(powers),
                }

    analysis_file = power_root / bias / 'analysis_summary.json'
    if analysis_file.exists():
        with open(analysis_file, 'r') as f:
            data = json.load(f)

        powers = data.get('plot1_data', {}).get('powers_uw', [])
        if powers:
            return {
                'n_blocks': len(powers),
                'power_min': min(powers),
                'power_max': max(powers),
            }

    return None


def get_bias_sweep_entry_summary(entry_dir: Path):
    summary_path = entry_dir / 'bias_sweep_summary.json'
    if not summary_path.exists():
        return None

    with open(summary_path, 'r') as f:
        data = json.load(f)

    signal_window = data.get('signal_window_ns', [None, None])
    if len(signal_window) == 2 and signal_window[0] is not None and signal_window[1] is not None:
        toa_window = f"{float(signal_window[0]):.1f}-{float(signal_window[1]):.1f}"
    else:
        toa_window = '-'

    return {
        'laser_power_nW': data.get('laser_power_nW', '-'),
        'laser_angle_deg': data.get('laser_angle_deg', '-'),
        'bias_points': len(data.get('bias_voltages_mV', [])),
        'toa_window': toa_window,
    }


def main():
    parser = argparse.ArgumentParser(description='Generate channel summary page')
    parser.add_argument('--channel', required=True, help='Channel label (e.g., 2-7, 1-8)')
    args = parser.parse_args()

    channel = args.channel
    channel_dir = channel_root(channel)
    power_root = channel_power_sweep_root(channel)
    bias_root = channel_bias_sweep_root(channel)

    output_file = channel_dir / 'channel_summary.html'
    power_combined_dir = power_root / 'combined'
    bias_combined_dir = bias_root / 'combined'

    layout = load_layout_config()
    summary_layout = layout.get('channel_summary', {})

    power_combined_candidates = summary_layout.get('power_combined_plots', [])
    bias_combined_candidates = summary_layout.get('bias_combined_plots', [])

    channel_dir.mkdir(parents=True, exist_ok=True)
    power_root.mkdir(parents=True, exist_ok=True)

    biases = discover_biases(power_root)
    power_summaries = {}
    for bias in biases:
        summary = get_power_bias_summary(power_root, bias)
        if summary:
            power_summaries[bias] = summary

    power_combined_plots = ordered_visible_plots(power_combined_candidates, power_combined_dir)
    bias_combined_plots = ordered_visible_plots(bias_combined_candidates, bias_combined_dir)
    bias_sweep_entries = discover_bias_sweep_entries(bias_root)

    html = f"""<!DOCTYPE html>
<html lang=\"en\">
<head>
    <meta charset=\"UTF-8\">
    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">
    <title>SNSPD Channel Summary - {channel}</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 1600px;
            margin: 0 auto;
            padding: 30px;
            background-color: #f5f5f5;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            border-radius: 10px;
            margin-bottom: 30px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        h1 {{
            margin: 0 0 15px 0;
            font-size: 2.5em;
        }}
        .subtitle {{
            font-size: 1.2em;
            opacity: 0.95;
            margin: 5px 0;
        }}
        .section {{
            background: white;
            padding: 30px;
            margin-bottom: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h2 {{
            color: #667eea;
            border-bottom: 3px solid #667eea;
            padding-bottom: 10px;
            margin-top: 0;
            font-size: 1.8em;
        }}
        .plot-container {{
            margin: 25px 0;
            padding: 18px;
            background: #f9f9f9;
            border-radius: 5px;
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
        .combined-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }}
        @media (max-width: 1024px) {{
            .combined-grid {{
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
        .muted {{ color: #666; }}
        a {{ color: #1d4ed8; text-decoration: none; }}
        a:hover {{ text-decoration: underline; }}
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
    <div class=\"header\">
        <h1>📊 SNSPD Channel Summary</h1>
        <div class=\"subtitle\">Device: SMSPD_3 | Channel: {channel}</div>
        <div class=\"subtitle\">Output Root: {channel_dir}</div>
        <div class=\"subtitle\"><a href=\"../../sample_summary.html\" style=\"color:white;text-decoration:underline;\">← Back to Sample Summary</a></div>
    </div>

    <div class=\"section\">
        <h2>📈 Sweep Power Individual Sections</h2>
        <table>
            <tr>
                <th>Bias Voltage</th>
                <th>Blocks</th>
                <th>Power Range (µW)</th>
                <th>Counting Analysis</th>
                <th>Photon Peak Fitting</th>
            </tr>
"""

    if biases:
        for bias in biases:
            summary = power_summaries.get(bias)
            blocks = summary['n_blocks'] if summary else '-'
            p_range = f"{summary['power_min']:.4f} - {summary['power_max']:.4f}" if summary else '-'
            fitting_report = power_root / bias / 'peak_fits_75p7' / 'fitting_results_report.html'
            html += f"""
            <tr>
                <td><strong>{bias}</strong></td>
                <td>{blocks}</td>
                <td>{p_range}</td>
                <td><a href=\"power_sweep/{bias}/analysis_report.html\">Open</a></td>
                <td>{'<a href="power_sweep/' + bias + '/peak_fits_75p7/fitting_results_report.html">Open</a>' if fitting_report.exists() else '<span class="muted">Not available</span>'}</td>
            </tr>
"""
    else:
        html += """
            <tr><td colspan=\"5\" class=\"muted\">No sweep_power bias folders found.</td></tr>
"""

    html += """
        </table>
    </div>

    <div class=\"section\">
        <h2>🗂️ Sweep Bias Individual Sections</h2>
        <table>
            <tr>
                <th>Data File</th>
                <th>Laser Power (nW)</th>
                <th>Angle (deg)</th>
                <th>Bias Points</th>
                <th>TOA Window (ns)</th>
                <th>Analysis Page</th>
            </tr>
"""

    if bias_sweep_entries:
        for entry in bias_sweep_entries:
            entry_dir = bias_root / entry
            summary = get_bias_sweep_entry_summary(entry_dir)
            report_link = (entry_dir / 'analysis_report.html').exists()

            laser_power = summary['laser_power_nW'] if summary else '-'
            angle = summary['laser_angle_deg'] if summary else '-'
            bias_points = summary['bias_points'] if summary else '-'
            toa_window = summary['toa_window'] if summary else '-'

            html += f"""
            <tr>
                <td><strong>{entry}</strong></td>
                <td>{laser_power}</td>
                <td>{angle}</td>
                <td>{bias_points}</td>
                <td>{toa_window}</td>
                <td>{'<a href="bias_sweep/' + entry + '/analysis_report.html">Open</a>' if report_link else '<span class="muted">Not available</span>'}</td>
            </tr>
"""
    else:
        html += """
            <tr><td colspan=\"6\" class=\"muted\">No sweep_bias entries found.</td></tr>
"""

    html += """
        </table>
    </div>

    <div class=\"section\">
        <h2>📊 Sweep Power Combined Plots</h2>
        <div class="combined-grid">
"""

    if power_combined_plots:
        for plot in power_combined_plots:
            html += f"""
        <div class=\"plot-container\">
            <h3>{plot['title']}</h3>
            <img src=\"power_sweep/combined/{plot['file']}\" alt=\"{plot['title']}\">
        </div>
"""
    else:
        html += "<p class=\"muted\">No configured/visible sweep_power combined plots found.</p>"

    html += """
        </div>
    </div>

    <div class=\"section\">
        <h2>📉 Sweep Bias Combined Plots</h2>
        <div class=\"combined-grid\">
"""

    if bias_combined_plots:
        for plot in bias_combined_plots:
            html += f"""
        <div class=\"plot-container\">
            <h3>{plot['title']}</h3>
            <img src=\"bias_sweep/combined/{plot['file']}\" alt=\"{plot['title']}\">
        </div>
"""
    else:
        html += "<p class=\"muted\">No configured/visible sweep_bias combined plots found.</p>"

    html += """
        </div>
    </div>

    <div id="lightbox" class="lightbox" aria-hidden="true">
        <img id="lightbox-image" alt="Expanded plot">
    </div>

    <script>
    (function() {{
        const lightbox = document.getElementById('lightbox');
        const lightboxImage = document.getElementById('lightbox-image');
        if (!lightbox || !lightboxImage) return;

        document.querySelectorAll('img').forEach((img) => {{
            img.addEventListener('click', () => {{
                lightboxImage.src = img.src;
                lightboxImage.alt = img.alt || 'Expanded plot';
                lightbox.style.display = 'flex';
                lightbox.setAttribute('aria-hidden', 'false');
            }});
        }});

        const closeLightbox = () => {{
            lightbox.style.display = 'none';
            lightbox.setAttribute('aria-hidden', 'true');
            lightboxImage.src = '';
        }};

        lightbox.addEventListener('click', closeLightbox);
        document.addEventListener('keydown', (event) => {{
            if (event.key === 'Escape' && lightbox.style.display === 'flex') {{
                closeLightbox();
            }}
        }});
    }})();
    </script>
</body>
</html>
"""

    with open(output_file, 'w') as f:
        f.write(html)

    print('=' * 80)
    print(f'GENERATED CHANNEL SUMMARY: {output_file}')
    print('=' * 80)
    print(f'Sweep power combined plots shown: {len(power_combined_plots)}')
    print(f'Sweep bias combined plots shown: {len(bias_combined_plots)}')
    print(f'Sweep power individual entries: {len(biases)}')
    print(f'Sweep bias individual entries: {len(bias_sweep_entries)}')


if __name__ == '__main__':
    main()
