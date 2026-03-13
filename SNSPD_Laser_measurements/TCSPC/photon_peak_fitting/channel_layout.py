#!/usr/bin/env python3
from pathlib import Path


RAW_ROOT = Path('/Users/ya/SNSPD_rawdata/SMSPD_3/TCSPC')
ANALYZED_ROOT = Path('/Users/ya/SNSPD_analyzed_output/TCSPC/SMSPD_3')
CHANNELS_ROOT = ANALYZED_ROOT / 'channels'


def discover_channels(raw_root: Path = RAW_ROOT) -> list[str]:
    channels = []
    if raw_root.exists():
        for child in sorted(raw_root.iterdir()):
            if child.is_dir() and '-' in child.name:
                channels.append(child.name)
    return channels


def channel_root(channel: str) -> Path:
    return CHANNELS_ROOT / channel


def channel_power_sweep_root(channel: str) -> Path:
    return channel_root(channel) / 'power_sweep'


def channel_bias_sweep_root(channel: str) -> Path:
    return channel_root(channel) / 'bias_sweep'


def discover_biases(power_sweep_root: Path) -> list[str]:
    if not power_sweep_root.exists():
        return []
    biases = []
    for child in sorted(power_sweep_root.iterdir()):
        if child.is_dir() and child.name.endswith('mV'):
            biases.append(child.name)
    return biases


def discover_bias_sweep_entries(bias_sweep_root: Path) -> list[str]:
    if not bias_sweep_root.exists():
        return []
    entries = []
    for child in sorted(bias_sweep_root.iterdir()):
        if child.is_dir() and child.name != 'combined':
            entries.append(child.name)
    return entries
