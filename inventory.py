"""
inventory.py

Scans H&E and IF panel directories for patient slides and prints a
presence/absence table.  Only files whose stem is a pure integer are
treated as patient IDs; everything else (controls, timestamps, etc.)
is ignored.
"""

from pathlib import Path

import pandas as pd

from utils import collect_patient_ids

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path(r"E:\Brennan\MtSinai\Histopathology stains")

SOURCES = {
    "H&E":     BASE_DIR / "H&E",
    "Panel 1": BASE_DIR / "Panel 1",
    "Panel 2": BASE_DIR / "Panel 2",
    "Panel 3": BASE_DIR / "Panel 3",
}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # Gather patient IDs per source
    presence: dict[str, set[str]] = {
        label: collect_patient_ids(directory)
        for label, directory in SOURCES.items()
    }

    # Union of all patient IDs, sorted numerically
    all_patients = sorted(
        {pid for ids in presence.values() for pid in ids},
        key=int,
    )

    # Build the DataFrame
    rows = {
        label: ["*" if pid in ids else "" for pid in all_patients]
        for label, ids in presence.items()
    }
    df = pd.DataFrame(rows, index=all_patients)
    df.index.name = "Patient ID"

    print(df.to_string())


if __name__ == "__main__":
    main()
