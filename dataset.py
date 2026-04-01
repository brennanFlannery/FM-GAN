"""
dataset.py

PyTorch Dataset for paired H&E / IF panel patches.

Two backends:
  - IHCDataset:    Reads directly from WSI files (OpenSlide). Requires
                   num_workers=0 (OpenSlide not fork-safe on Windows).
  - H5Dataset:     Reads from pre-extracted HDF5 files produced by
                   `paired_patches.py extract-patches`. Supports
                   num_workers>0 via lazy per-worker file opening.

Returns float32 tensors in [0, 1] range (CHW). Normalization for the
generator (ImageNet) and encoder (model-specific) is applied in train.py.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from paired_patches import (
    SlideCache,
    _extract_panel_square,
    _read_rgb_patch,
)


class IHCDataset(Dataset):
    """Paired H&E / IF panel patch dataset filtered by patient split and panel.

    Args:
        manifest_df:      Full manifest DataFrame (from manifest.csv).
        patient_ids:      Set of patient ID strings to include in this split.
        panel_label:      Panel column value to filter on (e.g. "Panel_1").
        max_open_slides:  Max simultaneously open slide handles in LRU cache.

    Note:
        OpenSlide is not thread-safe / fork-safe on Windows.
        Use DataLoader(num_workers=0) with this dataset.
    """

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        patient_ids: set[str],
        panel_label: str,
        max_open_slides: int = 8,
    ) -> None:
        mask = (
            manifest_df["panel_label"].astype(str) == panel_label
        ) & (
            manifest_df["patient_id"].astype(str).isin(patient_ids)
        )
        self.df = manifest_df[mask].reset_index(drop=True)

        if len(self.df) == 0:
            raise ValueError(
                f"No rows found for panel='{panel_label}' "
                f"with {len(patient_ids)} patient(s). "
                "Check that --panel matches the manifest panel_label values."
            )

        self.slide_cache = SlideCache(max_open=max_open_slides)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]

        he_slide = self.slide_cache.get(row["he_slide_path"])
        panel_slide = self.slide_cache.get(row["panel_slide_path"])

        # --- H&E patch ---
        he_level = int(row["he_level"])
        patch_size = int(row["patch_size"])
        he_downsample = float(he_slide.level_downsamples[he_level])
        he_x_base = int(round(float(row["he_x"]) * he_downsample))
        he_y_base = int(round(float(row["he_y"]) * he_downsample))

        he_np = _read_rgb_patch(
            he_slide, he_x_base, he_y_base, he_level, (patch_size, patch_size)
        )  # (H, W, 3) uint8

        # --- Panel patch (perspective-warped to align with H&E) ---
        panel_corners = np.array(
            [
                [row["panel_tl_x"], row["panel_tl_y"]],
                [row["panel_tr_x"], row["panel_tr_y"]],
                [row["panel_br_x"], row["panel_br_y"]],
                [row["panel_bl_x"], row["panel_bl_y"]],
            ],
            dtype=np.float64,
        )
        panel_np = _extract_panel_square(
            panel_slide, panel_corners, patch_size
        )  # (H, W, 3) uint8

        # --- Convert to float32 tensor [0, 1], layout (C, H, W) ---
        he_tensor = _to_tensor(he_np)
        panel_tensor = _to_tensor(panel_np)

        return {
            "he": he_tensor,
            "panel": panel_tensor,
            "patient_id": str(row["patient_id"]),
        }

    def close(self) -> None:
        """Release all open slide handles."""
        self.slide_cache.close()


def _to_tensor(arr: np.ndarray) -> torch.Tensor:
    """Convert (H, W, 3) uint8 numpy to (3, H, W) float32 tensor in [0, 1]."""
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).float().div(255.0)


class H5Dataset(Dataset):
    """Paired H&E / IF panel dataset backed by one per-patient HDF5 file.

    HDF5 layout (produced by `paired_patches.py extract-patches`):
        he_patches    (N, H, W, 3) uint8
        panel_patches (N, H, W, 3) uint8
        patient_id    (N,) bytes
        he_x          (N,) int32
        he_y          (N,) int32

    File handle is opened lazily the first time __getitem__ is called in
    a given process, so DataLoader can use num_workers > 0 safely — each
    worker process gets its own independent h5py handle.

    Args:
        h5_path: Path to a single patient .h5 file.
    """

    def __init__(self, h5_path: Path) -> None:
        self.h5_path = Path(h5_path)
        self._file: h5py.File | None = None
        # Read length upfront (cheap metadata-only open).
        with h5py.File(self.h5_path, "r") as f:
            self._len = int(f["he_patches"].shape[0])

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self._file is None:
            self._file = h5py.File(self.h5_path, "r")
        he_np    = self._file["he_patches"][idx]     # (H, W, 3) uint8
        panel_np = self._file["panel_patches"][idx]  # (H, W, 3) uint8
        pid      = self._file["patient_id"][idx].decode("utf-8")
        return {
            "he":         _to_tensor(he_np),
            "panel":      _to_tensor(panel_np),
            "patient_id": pid,
        }

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


class ConcatH5Dataset(torch.utils.data.ConcatDataset):
    """ConcatDataset that propagates close() to all constituent H5Datasets."""

    def close(self) -> None:
        for ds in self.datasets:
            if hasattr(ds, "close"):
                ds.close()


def build_h5_datasets(
    h5_dir: Path,
    panel_label: str,
    train_patients: set[str],
    val_patients: set[str],
) -> tuple[ConcatH5Dataset, ConcatH5Dataset]:
    """Create train and val datasets from per-patient HDF5 files.

    Scans ``h5_dir / panel_label /`` for ``<patient_id>.h5`` files and
    groups them by patient split.  Returns two :class:`ConcatH5Dataset`
    objects (one per split) that DataLoader can use with ``num_workers>0``.

    Args:
        h5_dir:         Root directory produced by ``extract-patches``
                        (contains per-panel subdirectories).
        panel_label:    Panel label (e.g. ``"Panel_1"``).
        train_patients: Set of patient ID strings for training.
        val_patients:   Set of patient ID strings for validation.

    Returns:
        ``(train_dataset, val_dataset)`` — two :class:`ConcatH5Dataset` instances.
    """
    panel_dir = Path(h5_dir) / panel_label
    if not panel_dir.exists():
        raise FileNotFoundError(
            f"Panel directory not found: {panel_dir}\n"
            f"Run: python paired_patches.py extract-patches "
            f"--manifest <manifest.csv> --output {h5_dir}"
        )

    train_dsets: list[H5Dataset] = []
    val_dsets:   list[H5Dataset] = []

    for h5_path in sorted(panel_dir.glob("*.h5")):
        pid = h5_path.stem
        if pid in train_patients:
            train_dsets.append(H5Dataset(h5_path))
        elif pid in val_patients:
            val_dsets.append(H5Dataset(h5_path))

    if not train_dsets:
        raise ValueError(
            f"No training H5 files found in {panel_dir} for the given patient split.\n"
            f"Train patients: {sorted(train_patients)}"
        )
    if not val_dsets:
        raise ValueError(
            f"No validation H5 files found in {panel_dir} for the given patient split.\n"
            f"Val patients: {sorted(val_patients)}"
        )

    return ConcatH5Dataset(train_dsets), ConcatH5Dataset(val_dsets)


def split_patients_by_fraction(
    manifest_df: pd.DataFrame,
    panel_label: str,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[set[str], set[str]]:
    """Split patients in the manifest into train and val sets.

    Split is performed at the patient level to prevent data leakage
    (patches from the same patient are correlated).

    Args:
        manifest_df:  Full manifest DataFrame.
        panel_label:  Panel to filter on before extracting patient IDs.
        val_fraction: Fraction of patients to hold out for validation.
        seed:         Random seed for reproducibility.

    Returns:
        (train_patients, val_patients) — two disjoint sets of patient ID strings.
    """
    panel_df = manifest_df[manifest_df["panel_label"].astype(str) == panel_label]
    patient_ids = panel_df["patient_id"].astype(str).unique()

    if len(patient_ids) == 0:
        raise ValueError(f"No patients found for panel '{panel_label}'.")

    rng = np.random.RandomState(seed)
    shuffled = rng.permutation(patient_ids)
    n_val = max(1, int(math.ceil(len(shuffled) * val_fraction)))
    val_patients = set(shuffled[:n_val])
    train_patients = set(shuffled[n_val:])

    assert len(val_patients & train_patients) == 0, "Split produced overlapping sets."
    return train_patients, val_patients
