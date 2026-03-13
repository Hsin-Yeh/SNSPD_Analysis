#!/usr/bin/env python3
"""
Archive non-essential channel output files into _extras folders.
This keeps analysis folders clean while preserving files.
"""

import argparse
import shutil
from pathlib import Path
import sys

TCSPC_ROOT = Path(__file__).resolve().parent
PHOTON_DIR = TCSPC_ROOT / 'photon_peak_fitting'
if str(PHOTON_DIR) not in sys.path:
    sys.path.insert(0, str(PHOTON_DIR))

from channel_layout import discover_channels, channel_root, channel_power_sweep_root, channel_bias_sweep_root
from report_layout import load_layout_config


def move_file_to_archive(file_path: Path, archive_dir: Path, dry_run: bool) -> bool:
    archive_dir.mkdir(parents=True, exist_ok=True)
    target = archive_dir / file_path.name
    if target == file_path:
        return False
    if dry_run:
        print(f"[dry-run] move {file_path} -> {target}")
        return True
    shutil.move(str(file_path), str(target))
    return True


def cleanup_power_bias_dir(base_dir: Path, keep_files: set[str], keep_dirs: set[str], move_patterns: list[str], archive_name: str, dry_run: bool, move_unlisted_png: bool) -> int:
    moved = 0
    if not base_dir.exists():
        return moved

    dynamic_keep_files = set(keep_files)
    analysis_summary = base_dir / 'analysis_summary.json'
    if analysis_summary.exists():
        import json
        with open(analysis_summary, 'r') as f:
            data = json.load(f)
        for value in data.get('plot_paths', {}).values():
            dynamic_keep_files.add(Path(value).name)
        time_window = data.get('time_window_ns', {})
        t_min = time_window.get('t_min')
        t_max = time_window.get('t_max')
        if t_min is not None and t_max is not None:
            dynamic_keep_files.add(f'0_histograms_linear_{t_min:.1f}-{t_max:.1f}ns.png')
            dynamic_keep_files.add(f'0_histograms_log_{t_min:.1f}-{t_max:.1f}ns.png')
        dynamic_keep_files.add('0_histograms_full_linear.png')
        dynamic_keep_files.add('0_histograms_full_log.png')

    bias_summary = base_dir / 'bias_sweep_summary.json'
    if bias_summary.exists():
        import json
        with open(bias_summary, 'r') as f:
            data = json.load(f)
        for name in data.get('output_files', []):
            dynamic_keep_files.add(Path(name).name)

    for item in base_dir.iterdir():
        if item.name == archive_name:
            continue

        if item.is_dir():
            if item.name in keep_dirs:
                continue
            continue

        if item.name in dynamic_keep_files:
            continue

        should_move = False
        if move_unlisted_png and item.suffix.lower() == '.png':
            should_move = True
        elif item.suffix.lower() in {'.txt', '.log', '.tmp'}:
            should_move = True
        else:
            for pattern in move_patterns:
                if item.match(pattern):
                    should_move = True
                    break

        if should_move:
            archive_dir = base_dir / archive_name
            if move_file_to_archive(item, archive_dir, dry_run):
                moved += 1

    return moved


def cleanup_combined_dir(combined_dir: Path, keep_plot_files: set[str], archive_name: str, dry_run: bool) -> int:
    moved = 0
    if not combined_dir.exists():
        return moved

    for file_path in combined_dir.glob('*.png'):
        if file_path.name not in keep_plot_files:
            archive_dir = combined_dir / archive_name
            if move_file_to_archive(file_path, archive_dir, dry_run):
                moved += 1

    return moved


def main():
    parser = argparse.ArgumentParser(description='Cleanup channel output folders by archiving non-essential files')
    parser.add_argument('--channel', help='Cleanup only one channel')
    parser.add_argument('--dry-run', action='store_true', help='Show actions without moving files')
    args = parser.parse_args()

    config = load_layout_config()
    cleanup_cfg = config.get('cleanup', {})
    summary_cfg = config.get('channel_summary', {})
    bias_cfg = config.get('bias_report', {})

    archive_name = cleanup_cfg.get('archive_dir_name', '_extras')
    keep_power_files = set(cleanup_cfg.get('keep_power_files', []))
    keep_bias_files = set(cleanup_cfg.get('keep_bias_files', []))
    keep_power_dirs = set(cleanup_cfg.get('keep_power_dirs', []))
    keep_bias_dirs = set(cleanup_cfg.get('keep_bias_dirs', []))
    move_patterns = cleanup_cfg.get('move_patterns', ['*.txt', '*.log', '*.tmp'])
    move_unlisted_png = bool(cleanup_cfg.get('move_unlisted_png', True))

    bias_preview_files = set(summary_cfg.get('bias_individual_preview_order', []))
    keep_bias_files.update(bias_preview_files)

    power_combined_keep = {
        item['file']
        for item in summary_cfg.get('power_combined_plots', [])
        if item.get('show', True)
    }
    bias_combined_keep = {
        item['file']
        for item in summary_cfg.get('bias_combined_plots', [])
        if item.get('show', True)
    }

    channels = [args.channel] if args.channel else discover_channels()
    if not channels:
        print('No channels found for cleanup.')
        return

    total_moved = 0
    for channel in channels:
        print(f'\n=== Cleanup channel {channel} ===')
        channel_dir = channel_root(channel)
        power_root = channel_power_sweep_root(channel)
        bias_root = channel_bias_sweep_root(channel)

        if power_root.exists():
            for bias_dir in sorted([p for p in power_root.iterdir() if p.is_dir() and p.name != 'combined']):
                total_moved += cleanup_power_bias_dir(
                    bias_dir,
                    keep_power_files,
                    keep_power_dirs,
                    move_patterns,
                    archive_name,
                    args.dry_run,
                    move_unlisted_png,
                )
            total_moved += cleanup_combined_dir(power_root / 'combined', power_combined_keep, archive_name, args.dry_run)

        if bias_root.exists():
            for entry_dir in sorted([p for p in bias_root.iterdir() if p.is_dir() and p.name != 'combined']):
                total_moved += cleanup_power_bias_dir(
                    entry_dir,
                    keep_bias_files,
                    keep_bias_dirs,
                    move_patterns,
                    archive_name,
                    args.dry_run,
                    move_unlisted_png,
                )
            total_moved += cleanup_combined_dir(bias_root / 'combined', bias_combined_keep, archive_name, args.dry_run)

        if channel_dir.exists():
            for file_path in channel_dir.glob('*.txt'):
                archive_dir = channel_dir / archive_name
                if move_file_to_archive(file_path, archive_dir, args.dry_run):
                    total_moved += 1

    print(f'\nCleanup complete. Files moved: {total_moved}')


if __name__ == '__main__':
    main()
