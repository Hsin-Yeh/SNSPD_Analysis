#!/usr/bin/env python3
"""Generate per-entry sweep-bias HTML summary pages."""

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

from channel_layout import channel_bias_sweep_root, discover_bias_sweep_entries


def ordered_plots(entry_dir: Path, summary: dict):
    preferred = []
    for name in summary.get('output_files', []):
        preferred.append(name)

    existing = [p.name for p in entry_dir.glob('*.png')]
    existing_set = set(existing)
    ordered = [name for name in preferred if name in existing_set]
    leftovers = sorted([name for name in existing if name not in set(ordered)])
    return ordered + leftovers


def generate_report(channel: str, entry: str):
    entry_dir = channel_bias_sweep_root(channel) / entry
    summary_file = entry_dir / 'bias_sweep_summary.json'
    output_file = entry_dir / 'analysis_report.html'

    summary = {}
    if summary_file.exists():
        with open(summary_file, 'r') as f:
            summary = json.load(f)

    plots = ordered_plots(entry_dir, summary)
    signal_window = summary.get('signal_window_ns', [None, None])
    t_min, t_max = signal_window if len(signal_window) == 2 else (None, None)

    html = f"""<!DOCTYPE html>
<html lang=\"en\">
<head>
  <meta charset=\"UTF-8\">
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">
  <title>Sweep Bias Analysis - {entry}</title>
  <style>
    body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; max-width: 1300px; margin: 0 auto; padding: 24px; background:#f5f5f5; }}
    .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: #fff; padding: 24px; border-radius: 10px; margin-bottom: 24px; }}
    .section {{ background: #fff; border-radius: 8px; padding: 20px; margin-bottom: 18px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
    .plot {{ background:#f9f9f9; border-radius: 6px; padding: 12px; margin: 14px 0; }}
    .plot img {{ max-width: 100%; height: auto; display:block; margin: 8px auto; border-radius:4px; box-shadow: 0 2px 8px rgba(0,0,0,0.12); cursor: zoom-in; }}
    h1 {{ margin: 0; }}
    h2 {{ color: #667eea; margin-top: 0; }}
    ul {{ margin: 0; }}
    a {{ color: #1d4ed8; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .lightbox {{ display: none; position: fixed; z-index: 10000; inset: 0; background: rgba(0, 0, 0, 0.88); align-items: center; justify-content: center; padding: 24px; cursor: zoom-out; }}
    .lightbox img {{ max-width: 96vw; max-height: 94vh; width: auto; height: auto; border-radius: 6px; box-shadow: 0 4px 24px rgba(0,0,0,0.45); }}
  </style>
</head>
<body>
  <div class=\"header\">
    <h1>📉 Sweep Bias Analysis: {entry}</h1>
    <div>Channel: {channel}</div>
  </div>

  <div class=\"section\">
    <h2>Overview</h2>
    <ul>
      <li><strong>Measurement:</strong> {summary.get('measurement', 'N/A')}</li>
      <li><strong>Laser Power:</strong> {summary.get('laser_power_nW', 'N/A')} nW</li>
      <li><strong>Laser Angle:</strong> {summary.get('laser_angle_deg', 'N/A')}°</li>
      <li><strong>TOA Window:</strong> {'N/A' if t_min is None or t_max is None else f'{t_min:.1f} - {t_max:.1f} ns'}</li>
      <li><strong>Bias Points:</strong> {len(summary.get('bias_voltages_mV', []))}</li>
      <li><strong>Summary JSON:</strong> <a href=\"bias_sweep_summary.json\">bias_sweep_summary.json</a></li>
    </ul>
  </div>

  <div class=\"section\">
    <h2>All Analysis Plots</h2>
"""

    if plots:
        for plot in plots:
            title = plot.replace('.png', '').replace('_', ' ')
            html += f"""    <div class=\"plot\">
      <h3>{title}</h3>
      <img src=\"{plot}\" alt=\"{title}\">
    </div>
"""
    else:
        html += "    <p>No plot files found for this entry.</p>\n"

    html += """  </div>

  <div id=\"lightbox\" class=\"lightbox\" aria-hidden=\"true\">
    <img id=\"lightbox-image\" alt=\"Expanded plot\">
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

    with open(output_file, 'w') as f:
        f.write(html)

    print(f"✓ Generated bias sweep report: {output_file}")


def main():
    parser = argparse.ArgumentParser(description='Generate per-entry sweep-bias HTML pages')
    parser.add_argument('--channel', required=True, help='Channel label (e.g., 2-7)')
    parser.add_argument('--entry', help='Single sweep-bias entry to generate')
    args = parser.parse_args()

    entries = [args.entry] if args.entry else discover_bias_sweep_entries(channel_bias_sweep_root(args.channel))
    for entry in entries:
        generate_report(args.channel, entry)


if __name__ == '__main__':
    main()
