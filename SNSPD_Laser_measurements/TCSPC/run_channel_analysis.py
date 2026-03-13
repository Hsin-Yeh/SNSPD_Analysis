#!/usr/bin/env python3
"""
Channel-first TCSPC orchestrator.

Default behavior:
- Discover channels in raw data root
- Process sweep_power PHU files with read_phu.py
- Process sweep_bias PHU files with analyze_bias_sweep.py
- Build sweep_bias combined comparison plots
- Regenerate channel report pages

Use --channel to target one channel.
"""

import argparse
import re
import subprocess
from pathlib import Path
import sys

TCSPC_ROOT = Path('/Users/ya/Documents/Projects/SNSPD/SNSPD_Analysis/SNSPD_Laser_measurements/TCSPC')
if str(TCSPC_ROOT) not in sys.path:
    sys.path.insert(0, str(TCSPC_ROOT))

from channel_config import load_channel_config


RAW_ROOT = Path('/Users/ya/SNSPD_rawdata/SMSPD_3/TCSPC')
SAMPLE_ROOT = Path('/Users/ya/SNSPD_analyzed_output/TCSPC/SMSPD_3')
ANALYZED_ROOT = SAMPLE_ROOT / 'channels'
SCRIPT_ROOT = Path('/Users/ya/Documents/Projects/SNSPD/SNSPD_Analysis/SNSPD_Laser_measurements/TCSPC')

READ_PHU_SCRIPT = SCRIPT_ROOT / 'read_phu.py'
ANALYZE_BIAS_SCRIPT = SCRIPT_ROOT / 'bias_sweep' / 'analyze_bias_sweep.py'
COMPARE_BIAS_SCRIPT = SCRIPT_ROOT / 'bias_sweep' / 'compare_bias_sweeps.py'
REGEN_REPORTS_SCRIPT = SCRIPT_ROOT / 'photon_peak_fitting' / 'reporting' / 'regenerate_all_reports.py'
FIT_ALL_SCRIPT = SCRIPT_ROOT / 'photon_peak_fitting' / 'fit_all_blocks_75p7.py'
FIT_HTML_SCRIPT = SCRIPT_ROOT / 'photon_peak_fitting' / 'reporting' / 'generate_html_report.py'
CLEANUP_SCRIPT = SCRIPT_ROOT / 'cleanup_channel_outputs.py'
POWER_COMBINED_SCRIPT = SCRIPT_ROOT / 'photon_peak_fitting' / 'create_combined_plot.py'


def discover_channels():
    channels = []
    if RAW_ROOT.exists():
        for child in sorted(RAW_ROOT.iterdir()):
            if child.is_dir() and '-' in child.name:
                channels.append(child.name)
    return channels


def run_cmd(cmd):
    print(' '.join(str(item) for item in cmd))
    result = subprocess.run(cmd, text=True)
    if result.returncode != 0:
        raise RuntimeError(f'Command failed ({result.returncode}): {cmd}')


def output_root(channel: str) -> Path:
    return ANALYZED_ROOT / channel


def output_power_root(channel: str) -> Path:
    return output_root(channel) / 'power_sweep'


def output_bias_root(channel: str) -> Path:
    return output_root(channel) / 'bias_sweep'


def parse_bias_label(filename: str) -> str:
    match = re.search(r'(\d+mV)', filename)
    if match:
        return match.group(1)
    return Path(filename).stem


def parse_bias_sweep_label(filename: str) -> str:
    power_match = re.search(r'(\d+(?:\.\d+)?)nW', filename)
    if power_match:
        number = power_match.group(1)
        if number.endswith('.0'):
            number = number[:-2]
        return f'{number}nW'
    return Path(filename).stem


def run_power_sweep(channel: str):
    channel_power_raw = RAW_ROOT / channel / 'sweep_power'
    if not channel_power_raw.exists():
        print(f'No sweep_power folder for channel {channel}, skipping sweep_power')
        return

    phu_files = sorted(channel_power_raw.glob('*.phu'))
    if not phu_files:
        print(f'No sweep_power PHU files for channel {channel}, skipping sweep_power')
        return

    for phu in phu_files:
        bias_label = parse_bias_label(phu.name)
        target_dir = output_power_root(channel) / bias_label
        target_dir.mkdir(parents=True, exist_ok=True)
        run_cmd(['python3', str(READ_PHU_SCRIPT), str(phu), '--channel', channel, '--output-dir', str(target_dir)])

    combined_dir = output_power_root(channel) / 'combined'
    combined_dir.mkdir(parents=True, exist_ok=True)
    run_cmd(['python3', str(POWER_COMBINED_SCRIPT), '--channel', channel])


def run_bias_sweep(channel: str):
    channel_bias_raw = RAW_ROOT / channel / 'sweep_bias'
    if not channel_bias_raw.exists():
        print(f'No sweep_bias folder for channel {channel}, skipping sweep_bias')
        return

    phu_files = sorted(channel_bias_raw.glob('*.phu'))
    if not phu_files:
        print(f'No sweep_bias PHU files for channel {channel}, skipping sweep_bias')
        return

    for phu in phu_files:
        entry_label = parse_bias_sweep_label(phu.name)
        target_dir = output_bias_root(channel) / entry_label
        target_dir.mkdir(parents=True, exist_ok=True)
        run_cmd(['python3', str(ANALYZE_BIAS_SCRIPT), str(phu), '--channel', channel, '--output-dir', str(target_dir)])

    combined_dir = output_bias_root(channel) / 'combined'
    combined_dir.mkdir(parents=True, exist_ok=True)
    run_cmd([
        'python3',
        str(COMPARE_BIAS_SCRIPT),
        '--channel', channel,
        '--base-dir', str(output_bias_root(channel)),
        '--output-dir', str(combined_dir)
    ])


def run_reports(channel: str):
    run_cmd(['python3', str(REGEN_REPORTS_SCRIPT), '--channel', channel])


def run_cleanup(channel: str):
    run_cmd(['python3', str(CLEANUP_SCRIPT), '--channel', channel])


def discover_bias_labels_from_outputs(channel: str):
    power_root = output_power_root(channel)
    if not power_root.exists():
        return []
    labels = []
    for child in sorted(power_root.iterdir()):
        if child.is_dir() and child.name.endswith('mV'):
            labels.append(child.name)
    return labels


def run_peak_fitting(channel: str):
    config = load_channel_config(channel)
    if not bool(config.get('enable_photon_fitting', True)):
        print(f'Photon peak fitting disabled by config for channel {channel}, skipping.')
        return

    bias_labels = discover_bias_labels_from_outputs(channel)
    if not bias_labels:
        print(f'No power sweep bias folders for channel {channel}, skipping photon peak fitting')
        return

    for bias in bias_labels:
        run_cmd(['python3', str(FIT_ALL_SCRIPT), '--channel', channel, '--bias', bias])
        run_cmd(['python3', str(FIT_HTML_SCRIPT), '--channel', channel, '--bias', bias])


def generate_sample_summary():
    SAMPLE_ROOT.mkdir(parents=True, exist_ok=True)

    channel_rows = []
    if ANALYZED_ROOT.exists():
        for child in sorted(ANALYZED_ROOT.iterdir()):
            if not child.is_dir():
                continue
            summary_file = child / 'channel_summary.html'
            if summary_file.exists():
                channel_rows.append((child.name, f'channels/{child.name}/channel_summary.html'))

    output_file = SAMPLE_ROOT / 'sample_summary.html'

    html = """<!DOCTYPE html>
<html lang=\"en\">
<head>
    <meta charset=\"UTF-8\">
    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">
    <title>SMSPD_3 Sample Summary</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 1000px;
            margin: 0 auto;
            padding: 30px;
            background-color: #f5f5f5;
        }
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 28px;
            border-radius: 10px;
            margin-bottom: 24px;
        }
        .section {
            background: white;
            padding: 24px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        h1 { margin: 0 0 8px 0; }
        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 12px;
        }
        th, td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }
        th {
            background-color: #667eea;
            color: white;
        }
        a { color: #1d4ed8; text-decoration: none; }
        a:hover { text-decoration: underline; }
        .muted { color: #666; }
    </style>
</head>
<body>
    <div class=\"header\">
        <h1>SMSPD_3 Sample Summary</h1>
        <div>Auto-discovered channel summaries</div>
    </div>
    <div class=\"section\">
        <table>
            <tr>
                <th>Channel</th>
                <th>Summary Page</th>
            </tr>
"""

    if channel_rows:
        for channel_name, rel_path in channel_rows:
            html += f"""
            <tr>
                <td><strong>{channel_name}</strong></td>
                <td><a href=\"{rel_path}\">Open channel summary</a></td>
            </tr>
"""
    else:
        html += """
            <tr>
                <td colspan=\"2\" class=\"muted\">No channel_summary.html files found under channels/</td>
            </tr>
"""

    html += """
        </table>
    </div>
</body>
</html>
"""

    with open(output_file, 'w') as f:
        f.write(html)

    print(f'✓ Sample summary generated: {output_file}')


def main():
    parser = argparse.ArgumentParser(description='Run TCSPC channel-centric analysis pipeline')
    parser.add_argument('--channel', help='Run only one channel (e.g., 2-7)')
    parser.add_argument('--skip-power', action='store_true', help='Skip sweep_power analysis')
    parser.add_argument('--skip-bias', action='store_true', help='Skip sweep_bias analysis')
    parser.add_argument('--skip-fitting', action='store_true', help='Skip photon peak fitting stage')
    parser.add_argument('--reports-only', action='store_true', help='Only regenerate reports')
    parser.add_argument('--cleanup', action='store_true', help='Archive non-essential output files after generation')
    args = parser.parse_args()

    channels = [args.channel] if args.channel else discover_channels()
    if not channels:
        print('No channels found.')
        return

    for channel in channels:
        print('\n' + '=' * 90)
        print(f'RUNNING CHANNEL PIPELINE: {channel}')
        print('=' * 90)

        if not args.reports_only:
            if not args.skip_power:
                run_power_sweep(channel)
            if not args.skip_fitting:
                run_peak_fitting(channel)
            if not args.skip_bias:
                run_bias_sweep(channel)

        run_reports(channel)

        if args.cleanup:
            run_cleanup(channel)

        print(f'\n✓ Channel complete: {channel}')
        print(f'  Output root: {output_root(channel)}')

    generate_sample_summary()


if __name__ == '__main__':
    main()
