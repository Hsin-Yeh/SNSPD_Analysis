#!/usr/bin/env python3
"""Shared storage path resolution for TCSPC scripts."""

from pathlib import Path


DEFAULT_SAMPLE = "SMSPD_3"
T7_ROOT = Path("/Volumes/T7")


def home_root() -> Path:
    return Path.home()


def home_raw_root(sample: str = DEFAULT_SAMPLE) -> Path:
    return home_root() / "SNSPD_rawdata" / sample / "TCSPC"


def home_analyzed_root(sample: str = DEFAULT_SAMPLE) -> Path:
    return home_root() / "SNSPD_analyzed_output" / "TCSPC" / sample


def t7_raw_root(sample: str = DEFAULT_SAMPLE) -> Path:
    return T7_ROOT / "SNSPD_rawdata" / sample / "TCSPC"


def t7_analyzed_root(sample: str = DEFAULT_SAMPLE) -> Path:
    return T7_ROOT / "SNSPD_analyzed_output" / "TCSPC" / sample


def is_t7_storage_ready(sample: str = DEFAULT_SAMPLE) -> bool:
    return t7_raw_root(sample).exists() and t7_analyzed_root(sample).exists()


def get_storage_root(sample: str = DEFAULT_SAMPLE) -> Path:
    if is_t7_storage_ready(sample):
        return T7_ROOT
    return home_root()


def get_raw_root(sample: str = DEFAULT_SAMPLE) -> Path:
    if is_t7_storage_ready(sample):
        return t7_raw_root(sample)
    return home_raw_root(sample)


def get_analyzed_sample_root(sample: str = DEFAULT_SAMPLE) -> Path:
    if is_t7_storage_ready(sample):
        return t7_analyzed_root(sample)
    return home_analyzed_root(sample)


def ensure_home_t7_symlink() -> tuple[str, Path, Path]:
    link_path = home_root() / "T7"
    target = T7_ROOT

    if link_path.is_symlink():
        if link_path.resolve() == target.resolve():
            return "already-correct", link_path, target
        link_path.unlink()
        link_path.symlink_to(target)
        return "updated", link_path, target

    if link_path.exists():
        raise RuntimeError(f"Cannot create symlink because path exists and is not a symlink: {link_path}")

    link_path.symlink_to(target)
    return "created", link_path, target


def storage_status(sample: str = DEFAULT_SAMPLE) -> dict:
    t7_ready = is_t7_storage_ready(sample)
    selected_root = get_storage_root(sample)
    return {
        "sample": sample,
        "t7_root": T7_ROOT,
        "t7_ready": t7_ready,
        "selected_root": selected_root,
        "raw_root": get_raw_root(sample),
        "analyzed_root": get_analyzed_sample_root(sample),
        "reason": "mounted-t7" if t7_ready else "fallback-home",
    }


if __name__ == "__main__":
    status = storage_status()
    print(f"sample: {status['sample']}")
    print(f"reason: {status['reason']}")
    print(f"selected_root: {status['selected_root']}")
    print(f"raw_root: {status['raw_root']}")
    print(f"analyzed_root: {status['analyzed_root']}")
