"""
utils.py

Shared utilities for slide discovery and patient matching.
Used by inventory.py, register.py, and future training scripts.
"""

import re
from pathlib import Path

SLIDE_EXTENSION = ".ndpi"


def collect_patient_ids(directory: Path) -> set[str]:
    """Return the set of integer-named slide stems found in *directory*."""
    ids: set[str] = set()
    for path in directory.iterdir():
        if path.suffix.lower() == SLIDE_EXTENSION and re.fullmatch(r"\d+", path.stem):
            ids.add(path.stem)
    return ids


def match_patients(
    he_dir: Path,
    panel_dirs: list[Path],
) -> dict[str, dict[str, Path]]:
    """Return a nested dict mapping patient IDs to their slide paths.

    Only patients that have an H&E slide are included.  For each patient,
    only panels where the file actually exists are included.

    Args:
        he_dir:     Directory containing H&E slides.
        panel_dirs: List of directories containing IF panel slides.

    Returns:
        {
            "48540": {
                "HE":      Path(".../H&E/48540.ndpi"),
                "Panel_1": Path(".../Panel 1/48540.ndpi"),
                ...
            },
            ...
        }
    """
    he_ids = collect_patient_ids(he_dir)

    result: dict[str, dict[str, Path]] = {}
    for patient_id in he_ids:
        slide_map: dict[str, Path] = {
            "HE": he_dir / f"{patient_id}{SLIDE_EXTENSION}",
        }
        for panel_dir in panel_dirs:
            label = panel_dir.name.replace(" ", "_")
            slide_path = panel_dir / f"{patient_id}{SLIDE_EXTENSION}"
            if slide_path.exists():
                slide_map[label] = slide_path
        result[patient_id] = slide_map

    return result
