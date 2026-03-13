#!/usr/bin/env python3
import json
from pathlib import Path


CONFIG_DIR = Path(__file__).parent / 'channel_configs'
DEFAULT_CONFIG_FILE = CONFIG_DIR / 'default.json'


def load_channel_config(channel: str) -> dict:
    config = {}

    if DEFAULT_CONFIG_FILE.exists():
        with open(DEFAULT_CONFIG_FILE, 'r') as f:
            config.update(json.load(f))

    channel_file = CONFIG_DIR / f'{channel}.json'
    if channel_file.exists():
        with open(channel_file, 'r') as f:
            channel_data = json.load(f)
            config.update(channel_data)

    config.setdefault('channel', channel)
    return config
