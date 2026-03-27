#!/usr/bin/env python3
"""Helpers for block metadata CSV and block selection parsing."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import numpy as np


def _normalize_header(name: str) -> str:
    return " ".join(name.strip().lower().split())


def parse_float_or_none(value: str | None) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def load_block_metadata(csv_path: str | Path) -> dict[int, dict]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Block metadata CSV not found: {path}")

    metadata: dict[int, dict] = {}
    with open(path, "r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header row: {path}")

        header_map = {_normalize_header(name): name for name in reader.fieldnames}
        block_key = header_map.get("block")
        if block_key is None:
            raise ValueError("CSV must contain a 'Block' column")

        nd_key = header_map.get("nd filter position")
        bias_key = header_map.get("bias voltage (mv)")
        rate_key = header_map.get("repetition rate (khz)")

        for row in reader:
            raw_block = row.get(block_key, "")
            try:
                block_id = int(round(float(str(raw_block).strip())))
            except ValueError:
                continue

            nd_position = parse_float_or_none(row.get(nd_key)) if nd_key else None
            bias_mv = parse_float_or_none(row.get(bias_key)) if bias_key else None
            repetition_rate_khz = parse_float_or_none(row.get(rate_key)) if rate_key else None

            metadata[block_id] = {
                "block": block_id,
                "nd_filter_position": nd_position,
                "bias_voltage_mv": bias_mv,
                "repetition_rate_khz": repetition_rate_khz,
                "raw": row,
            }

    return metadata


def parse_block_selection(selection: str | None) -> set[int] | None:
    if selection is None:
        return None

    text = selection.strip()
    if not text:
        return None

    selected: set[int] = set()
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            start = int(start_text.strip())
            end = int(end_text.strip())
            lo, hi = (start, end) if start <= end else (end, start)
            selected.update(range(lo, hi + 1))
        else:
            selected.add(int(token))

    return selected


def load_rotation_lookup(csv_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Rotation sweep CSV not found: {path}")

    angles = []
    powers_w = []
    with open(path, "r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Rotation CSV has no header row: {path}")

        header_map = {_normalize_header(name): name for name in reader.fieldnames}
        angle_key = header_map.get("angle_deg")
        power_key = header_map.get("power_w")
        if angle_key is None or power_key is None:
            raise ValueError("Rotation CSV must contain columns 'angle_deg' and 'power_W'")

        for row in reader:
            angle = parse_float_or_none(row.get(angle_key))
            power_w = parse_float_or_none(row.get(power_key))
            if angle is None or power_w is None:
                continue
            angles.append(angle)
            powers_w.append(power_w)

    if not angles:
        raise ValueError(f"No usable angle/power rows in: {path}")

    order = np.argsort(np.asarray(angles, dtype=float))
    angles_arr = np.asarray(angles, dtype=float)[order]
    powers_arr = np.asarray(powers_w, dtype=float)[order]
    return angles_arr, powers_arr


def build_power_data_from_metadata(
    metadata: dict[int, dict],
    rotation_csv_path: str | Path,
    *,
    output_unit: str = "uW",
) -> dict[int, float]:
    angles, powers_w = load_rotation_lookup(rotation_csv_path)
    output: dict[int, float] = {}
    scale = 1e6 if output_unit == "uW" else 1e9

    for block_id, row in metadata.items():
        nd_pos = row.get("nd_filter_position")
        if nd_pos is None:
            continue
        power_w = float(np.interp(nd_pos, angles, powers_w))
        output[block_id] = power_w * scale

    return output


def iter_selected_blocks(block_ids: Iterable[int], selection: set[int] | None) -> list[int]:
    if selection is None:
        return list(block_ids)
    return [bid for bid in block_ids if bid in selection]
