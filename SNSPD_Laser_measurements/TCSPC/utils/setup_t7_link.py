#!/usr/bin/env python3
"""Ensure ~/T7 points to /Volumes/T7."""

from pathlib import Path
import sys

TCSPC_ROOT = Path(__file__).resolve().parent.parent
if str(TCSPC_ROOT) not in sys.path:
    sys.path.insert(0, str(TCSPC_ROOT))

from tcspc_paths import ensure_home_t7_symlink


def main() -> int:
    try:
        action, link_path, target = ensure_home_t7_symlink()
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1

    print(f"action: {action}")
    print(f"link: {link_path}")
    print(f"target: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())