"""
view_matched_panels.py

Create patient-level figures showing matched H&E / IF panel patches side by side.

The script reads per-patient HDF5 patch files produced by
`python paired_patches.py extract-patches`, joins rows across panels by the
shared H&E patch coordinates `(he_x, he_y)`, filters by an H&E tissue
heuristic, randomly samples a fixed number of locations, and saves one figure
per patient.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize matched H&E and panel patches from extracted HDF5 datasets.",
    )
    parser.add_argument(
        "--h5-root",
        required=True,
        type=Path,
        help="Root directory containing per-panel HDF5 subdirectories, e.g. D:\\IHC_patches.",
    )
    parser.add_argument(
        "--output-dir",
        default=Path("runs") / "matched_panels",
        type=Path,
        help="Directory where one PNG per patient will be written.",
    )
    parser.add_argument(
        "--patient",
        nargs="+",
        default=None,
        help="Optional patient ID(s) to process. Default: all patients with all requested panels.",
    )
    parser.add_argument(
        "--panels",
        nargs="+",
        default=None,
        help="Optional panel labels to include, e.g. Panel_1 Panel_2 Panel_3. Default: all panel folders under --h5-root.",
    )
    parser.add_argument(
        "--num-patches",
        default=5,
        type=int,
        help="Maximum number of tissue-positive matched locations to display per patient.",
    )
    parser.add_argument(
        "--seed",
        default=42,
        type=int,
        help="Random seed for reproducible patch sampling.",
    )
    parser.add_argument(
        "--tissue-threshold",
        default=0.10,
        type=float,
        help="Minimum fraction of H&E pixels that must satisfy the tissue heuristic.",
    )
    parser.add_argument(
        "--white-threshold",
        default=0.90,
        type=float,
        help="Pixels brighter than this are treated as likely background unless sufficiently saturated.",
    )
    parser.add_argument(
        "--saturation-threshold",
        default=0.08,
        type=float,
        help="Minimum channel spread that counts as tissue-like color variation.",
    )
    return parser.parse_args()


def discover_panels(h5_root: Path, requested_panels: list[str] | None) -> list[str]:
    if requested_panels is not None:
        panels = requested_panels
    else:
        panels = sorted(p.name for p in h5_root.iterdir() if p.is_dir())

    if not panels:
        raise FileNotFoundError(f"No panel directories found under {h5_root}")

    missing = [panel for panel in panels if not (h5_root / panel).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"Requested panel directories not found under {h5_root}: {', '.join(missing)}"
        )
    return panels


def discover_patients(
    h5_root: Path,
    panels: list[str],
    requested_patients: list[str] | None,
) -> list[str]:
    if requested_patients is not None:
        return sorted(set(str(pid) for pid in requested_patients))

    patient_sets: list[set[str]] = []
    for panel in panels:
        panel_dir = h5_root / panel
        patient_sets.append({path.stem for path in panel_dir.glob("*.h5")})

    if not patient_sets:
        return []

    common = set.intersection(*patient_sets)
    return sorted(common, key=int)


def load_patient_panel_index(h5_path: Path) -> tuple[dict[tuple[int, int], int], int]:
    with h5py.File(h5_path, "r") as hf:
        he_x = hf["he_x"][:]
        he_y = hf["he_y"][:]
        patch_size = int(hf.attrs["patch_size"])

    index: dict[tuple[int, int], int] = {}
    for i, (x, y) in enumerate(zip(he_x, he_y, strict=True)):
        index[(int(x), int(y))] = i
    return index, patch_size


def he_has_tissue(
    he_patch: np.ndarray,
    tissue_threshold: float,
    white_threshold: float,
    saturation_threshold: float,
) -> bool:
    rgb = he_patch.astype(np.float32) / 255.0
    mean_intensity = rgb.mean(axis=2)
    channel_spread = rgb.max(axis=2) - rgb.min(axis=2)

    # Accept pixels that are not close to blank white background.
    tissue_mask = (mean_intensity < white_threshold) | (channel_spread >= saturation_threshold)
    return float(tissue_mask.mean()) >= tissue_threshold


def sample_patient_matches(
    h5_root: Path,
    patient_id: str,
    panels: list[str],
    num_patches: int,
    rng: np.random.Generator,
    tissue_threshold: float,
    white_threshold: float,
    saturation_threshold: float,
) -> dict[str, Any] | None:
    panel_paths = {panel: h5_root / panel / f"{patient_id}.h5" for panel in panels}
    missing_panels = [panel for panel, path in panel_paths.items() if not path.exists()]
    if missing_panels:
        print(
            f"[{patient_id}] Skipping: missing requested panel file(s): "
            f"{', '.join(missing_panels)}"
        )
        return None

    panel_indexes: dict[str, dict[tuple[int, int], int]] = {}
    patch_sizes: set[int] = set()
    for panel, path in panel_paths.items():
        coord_index, patch_size = load_patient_panel_index(path)
        panel_indexes[panel] = coord_index
        patch_sizes.add(patch_size)

    if len(patch_sizes) != 1:
        raise ValueError(f"[{patient_id}] Inconsistent patch sizes across panels: {sorted(patch_sizes)}")

    shared_coords = set.intersection(*(set(index.keys()) for index in panel_indexes.values()))
    if not shared_coords:
        print(f"[{patient_id}] Skipping: no shared (he_x, he_y) coordinates across requested panels.")
        return None

    eligible: list[tuple[int, int]] = []
    anchor_panel = panels[0]
    with h5py.File(panel_paths[anchor_panel], "r") as anchor_hf:
        he_ds = anchor_hf["he_patches"]
        for coord in sorted(shared_coords):
            he_patch = he_ds[panel_indexes[anchor_panel][coord]]
            if he_has_tissue(
                he_patch,
                tissue_threshold=tissue_threshold,
                white_threshold=white_threshold,
                saturation_threshold=saturation_threshold,
            ):
                eligible.append(coord)

    if not eligible:
        print(f"[{patient_id}] Skipping: no tissue-positive shared coordinates passed the H&E filter.")
        return None

    sample_count = min(num_patches, len(eligible))
    selection = rng.choice(len(eligible), size=sample_count, replace=False)
    selected_coords = [eligible[int(i)] for i in selection]
    selected_coords.sort()

    rows: list[dict[str, Any]] = []
    open_files = {panel: h5py.File(path, "r") for panel, path in panel_paths.items()}
    try:
        for coord in selected_coords:
            row: dict[str, Any] = {
                "coord": coord,
                "he": open_files[anchor_panel]["he_patches"][panel_indexes[anchor_panel][coord]],
                "panels": {},
            }
            for panel in panels:
                row["panels"][panel] = open_files[panel]["panel_patches"][panel_indexes[panel][coord]]
            rows.append(row)
    finally:
        for hf in open_files.values():
            hf.close()

    return {
        "patient_id": patient_id,
        "patch_size": patch_sizes.pop(),
        "rows": rows,
        "eligible_count": len(eligible),
        "shared_count": len(shared_coords),
    }


def save_patient_figure(result: dict[str, Any], panels: list[str], output_dir: Path) -> Path:
    patient_id = result["patient_id"]
    rows = result["rows"]
    n_rows = len(rows)
    n_cols = 1 + len(panels)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.0 * n_cols, 3.0 * n_rows),
        squeeze=False,
    )

    column_labels = ["H&E", *panels]
    for col, label in enumerate(column_labels):
        axes[0][col].set_title(label, fontsize=11)

    for row_idx, row in enumerate(rows):
        coord = row["coord"]
        images = [row["he"], *(row["panels"][panel] for panel in panels)]
        for col_idx, image in enumerate(images):
            ax = axes[row_idx][col_idx]
            ax.imshow(image)
            ax.axis("off")
        axes[row_idx][0].set_ylabel(
            f"x={coord[0]}\ny={coord[1]}",
            rotation=0,
            labelpad=28,
            fontsize=9,
            va="center",
        )

    fig.suptitle(
        (
            f"Patient {patient_id} | matched tissue-positive patches: "
            f"{n_rows} shown / {result['eligible_count']} eligible / {result['shared_count']} shared"
        ),
        fontsize=12,
        y=0.995,
    )
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{patient_id}_matched_panels.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    args = parse_args()

    if args.num_patches <= 0:
        raise ValueError("--num-patches must be a positive integer.")
    if not (0.0 <= args.tissue_threshold <= 1.0):
        raise ValueError("--tissue-threshold must be between 0 and 1.")

    h5_root = args.h5_root.resolve()
    if not h5_root.is_dir():
        raise FileNotFoundError(f"HDF5 root directory not found: {h5_root}")

    panels = discover_panels(h5_root, args.panels)
    patients = discover_patients(h5_root, panels, args.patient)
    if not patients:
        raise FileNotFoundError("No patients found for the requested panels.")

    rng = np.random.default_rng(args.seed)
    print(f"Panels: {', '.join(panels)}")
    print(f"Patients to process: {len(patients)}")
    print(f"Output directory: {args.output_dir.resolve()}")

    saved = 0
    for patient_id in patients:
        result = sample_patient_matches(
            h5_root=h5_root,
            patient_id=patient_id,
            panels=panels,
            num_patches=args.num_patches,
            rng=rng,
            tissue_threshold=args.tissue_threshold,
            white_threshold=args.white_threshold,
            saturation_threshold=args.saturation_threshold,
        )
        if result is None:
            continue

        output_path = save_patient_figure(result, panels, args.output_dir)
        print(
            f"[{patient_id}] Saved {output_path} "
            f"({len(result['rows'])} shown, {result['eligible_count']} eligible)."
        )
        saved += 1

    if saved == 0:
        raise RuntimeError("No figures were generated.")

    print(f"Generated {saved} figure(s).")


if __name__ == "__main__":
    main()
