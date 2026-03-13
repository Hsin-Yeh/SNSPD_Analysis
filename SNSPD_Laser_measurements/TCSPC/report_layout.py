#!/usr/bin/env python3
import json
from pathlib import Path


LAYOUT_FILE = Path(__file__).parent / 'report_layout_config.json'


def load_layout_config() -> dict:
    if LAYOUT_FILE.exists():
        with open(LAYOUT_FILE, 'r') as f:
            return json.load(f)
    return {}


def ordered_visible_plots(candidates: list[dict], existing_dir: Path) -> list[dict]:
    result = []
    for item in candidates:
        if item.get('show', True) and (existing_dir / item['file']).exists():
            result.append(item)
    return result


def ordered_existing_files(base_dir: Path, preferred_order: list[str], hidden: set[str]) -> list[str]:
    existing = {p.name for p in base_dir.glob('*.png')}
    ordered = []

    for name in preferred_order:
        if name in existing and name not in hidden:
            ordered.append(name)

    leftovers = sorted([name for name in existing if name not in set(ordered) and name not in hidden])
    ordered.extend(leftovers)
    return ordered
