"""
paired_patches.py

Two CLI commands:

  build-manifest  — Walk registration payloads and write a manifest.csv of
                    patch coordinates. No pixel data is read.

  extract-patches — Read the manifest, extract pixel data for every patch
                    pair, and write one HDF5 file per patient per panel.
                    The HDF5 files are used by H5Dataset in dataset.py for
                    fast training I/O.

Usage
-----
Build manifest:
    python paired_patches.py build-manifest \\
        --registrations ./registrations \\
        --output        ./patch_data \\
        --patch-size    512 \\
        --he-level      0 \\
        --stride        512

Extract patches to HDF5:
    python paired_patches.py extract-patches \\
        --manifest ./patch_data/manifest.csv \\
        --output   D:\\IHC_patches

Output layout:
    D:\\IHC_patches\\
      Panel_1\\
        patient_001.h5
        patient_002.h5
        ...
      Panel_2\\
        patient_001.h5
        ...
"""

from __future__ import annotations

import argparse
import csv
import math
import pickle
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
import pandas as pd
from openslide import OpenSlide
from palom import reader as pr
from tqdm import tqdm


MANIFEST_NAME = "manifest.csv"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build patch manifests and extract patches to HDF5.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ---- build-manifest ----
    build = subparsers.add_parser(
        "build-manifest",
        help="Create the paired patch manifest (coordinates only, no pixel data).",
    )
    build.add_argument("--registrations", required=True, type=Path,
                       help="Registration output root produced by register.py.")
    build.add_argument("--output", required=True, type=Path,
                       help="Output folder that will contain manifest.csv.")
    build.add_argument("--patch-size", required=True, type=int,
                       help="Square H&E patch size in pixels at --he-level.")
    build.add_argument("--he-level", default=0, type=int,
                       help="H&E pyramid level (default: 0).")
    build.add_argument("--stride", default=None, type=int,
                       help="Stride in pixels at --he-level (default: patch size).")
    build.add_argument("--rebuild-manifest", action="store_true",
                       help="Recompute manifest.csv even if it already exists.")

    # ---- extract-patches ----
    extract = subparsers.add_parser(
        "extract-patches",
        help="Read pixel data and write one HDF5 file per panel.",
    )
    extract.add_argument("--manifest", required=True, type=Path,
                         help="Path to manifest.csv produced by build-manifest.")
    extract.add_argument("--output", default=Path("D:\\IHC_patches"), type=Path,
                         help="Root directory; per-panel subdirs are created automatically "
                              "(default: D:\\IHC_patches).")
    extract.add_argument("--panel", default=None, type=str,
                         help="Extract only this panel (e.g. Panel_1). Default: all panels.")
    extract.add_argument("--patient", default=None, type=str,
                         help="Extract only this patient ID. Default: all patients.")
    extract.add_argument("--rebuild", action="store_true",
                         help="Re-extract even if the .h5 file already exists.")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _as_point_array(points: list[tuple[float, float]]) -> np.ndarray:
    return np.asarray(points, dtype=np.float64)


def _apply_homography(matrix: np.ndarray, xy: tuple[float, float]) -> np.ndarray:
    x, y = xy
    vec = np.array([x, y, 1.0], dtype=np.float64)
    out = matrix @ vec
    if out[2] == 0:
        raise ValueError("Homogeneous transform produced w=0.")
    return out[:2] / out[2]


def _quad_area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _edge_lengths(points: np.ndarray) -> np.ndarray:
    diffs = np.roll(points, -1, axis=0) - points
    return np.linalg.norm(diffs, axis=1)


# ---------------------------------------------------------------------------
# Registration mapper
# ---------------------------------------------------------------------------

class RegistrationMapper:
    """Map H&E patch geometry into panel space from a saved registration payload."""

    def __init__(self, registration_path: Path) -> None:
        self.registration_path = registration_path
        with open(registration_path, "rb") as f:
            self.payload = pickle.load(f)

        self.reference_slide = Path(self.payload["reference_slide"])
        self.moving_slide = Path(self.payload["moving_slide"])
        self.reference_level = int(self.payload["reference_level"])
        self.moving_level = int(self.payload["moving_level"])
        self.grid_shape = tuple(int(v) for v in self.payload["grid_shape"])
        self.block_affine_matrices = np.asarray(
            self.payload["block_affine_matrices"], dtype=np.float64
        )

        self.ref_reader = pr.SvsReader(self.reference_slide)
        self.mov_reader = pr.SvsReader(self.moving_slide)

        self.ref_downsample = float(self.ref_reader.level_downsamples[self.reference_level])
        self.mov_downsample = float(self.mov_reader.level_downsamples[self.moving_level])

        ref_level_arr = self.ref_reader.pyramid[self.reference_level]
        self.row_edges = np.cumsum((0, *ref_level_arr.chunks[1]))
        self.col_edges = np.cumsum((0, *ref_level_arr.chunks[2]))

    def _block_index_for_ref_base_point(self, x_base: float, y_base: float) -> int:
        x_ref = x_base / self.ref_downsample
        y_ref = y_base / self.ref_downsample
        row = max(0, min(self.grid_shape[0] - 1,
                         np.searchsorted(self.row_edges, y_ref, side="right") - 1))
        col = max(0, min(self.grid_shape[1] - 1,
                         np.searchsorted(self.col_edges, x_ref, side="right") - 1))
        return row * self.grid_shape[1] + col

    def map_ref_base_point_to_moving_base(
        self, x_base: float, y_base: float
    ) -> tuple[float, float]:
        block_index = self._block_index_for_ref_base_point(x_base, y_base)
        block_matrix = self.block_affine_matrices[block_index]
        inv_matrix = np.linalg.inv(block_matrix)
        moving_level_xy = _apply_homography(
            inv_matrix,
            (x_base / self.ref_downsample, y_base / self.ref_downsample),
        )
        moving_base_xy = moving_level_xy * self.mov_downsample
        return float(moving_base_xy[0]), float(moving_base_xy[1])

    def map_he_patch_corners(
        self, he_x: int, he_y: int, patch_size: int, he_level: int,
    ) -> np.ndarray:
        he_downsample = float(self.ref_reader.level_downsamples[he_level])
        x0 = he_x * he_downsample
        y0 = he_y * he_downsample
        size_base = patch_size * he_downsample
        corners = [
            (x0,             y0),
            (x0 + size_base, y0),
            (x0 + size_base, y0 + size_base),
            (x0,             y0 + size_base),
        ]
        mapped = [
            self.map_ref_base_point_to_moving_base(x_base, y_base)
            for x_base, y_base in corners
        ]
        return _as_point_array(mapped)


# ---------------------------------------------------------------------------
# Slide cache
# ---------------------------------------------------------------------------

class SlideCache:
    """Small LRU cache of open OpenSlide handles."""

    def __init__(self, max_open: int = 8) -> None:
        self.max_open = max_open
        self._slides: OrderedDict[str, OpenSlide] = OrderedDict()

    def get(self, slide_path: str | Path) -> OpenSlide:
        key = str(Path(slide_path).resolve())
        if key in self._slides:
            slide = self._slides.pop(key)
            self._slides[key] = slide
            return slide
        slide = OpenSlide(key)
        self._slides[key] = slide
        if len(self._slides) > self.max_open:
            _, old_slide = self._slides.popitem(last=False)
            old_slide.close()
        return slide

    def close(self) -> None:
        while self._slides:
            _, slide = self._slides.popitem(last=False)
            slide.close()


# ---------------------------------------------------------------------------
# Patch reading helpers
# ---------------------------------------------------------------------------

def discover_registration_payloads(registrations_root: Path) -> list[Path]:
    payloads = sorted(registrations_root.rglob("aligner.pkl"))
    if not payloads:
        raise FileNotFoundError(f"No aligner.pkl files found under {registrations_root}")
    return payloads


def iter_patch_positions(
    width: int, height: int, patch_size: int, stride: int
) -> list[tuple[int, int]]:
    xs = list(range(0, max(width - patch_size + 1, 1), stride))
    ys = list(range(0, max(height - patch_size + 1, 1), stride))
    if width >= patch_size and (width - patch_size) not in xs:
        xs.append(width - patch_size)
    if height >= patch_size and (height - patch_size) not in ys:
        ys.append(height - patch_size)
    if width < patch_size or height < patch_size:
        return []
    return [(x, y) for y in ys for x in xs]


def _panel_quality_metrics(mapped_corners: np.ndarray) -> dict[str, float]:
    bbox_min_x = float(np.floor(mapped_corners[:, 0].min()))
    bbox_min_y = float(np.floor(mapped_corners[:, 1].min()))
    bbox_max_x = float(np.ceil(mapped_corners[:, 0].max()))
    bbox_max_y = float(np.ceil(mapped_corners[:, 1].max()))
    bbox_w = max(1.0, bbox_max_x - bbox_min_x)
    bbox_h = max(1.0, bbox_max_y - bbox_min_y)
    area = _quad_area(mapped_corners)
    edge_lengths = _edge_lengths(mapped_corners)
    return {
        "panel_bbox_x":    bbox_min_x,
        "panel_bbox_y":    bbox_min_y,
        "panel_bbox_w":    bbox_w,
        "panel_bbox_h":    bbox_h,
        "panel_quad_area": float(area),
        "panel_bbox_fill": float(area / (bbox_w * bbox_h)),
        "panel_edge_top":    float(edge_lengths[0]),
        "panel_edge_right":  float(edge_lengths[1]),
        "panel_edge_bottom": float(edge_lengths[2]),
        "panel_edge_left":   float(edge_lengths[3]),
    }


def _read_rgb_patch(
    slide: OpenSlide, x: int, y: int, level: int, size: tuple[int, int]
) -> np.ndarray:
    patch = slide.read_region((int(x), int(y)), level, size).convert("RGB")
    return np.asarray(patch)


def _extract_panel_square(
    panel_slide: OpenSlide,
    panel_corners: np.ndarray,
    patch_size: int,
) -> np.ndarray:
    min_x = math.floor(panel_corners[:, 0].min())
    min_y = math.floor(panel_corners[:, 1].min())
    max_x = math.ceil(panel_corners[:, 0].max())
    max_y = math.ceil(panel_corners[:, 1].max())
    crop_w = max(1, max_x - min_x)
    crop_h = max(1, max_y - min_y)
    crop = _read_rgb_patch(panel_slide, min_x, min_y, 0, (crop_w, crop_h))
    src = (panel_corners - np.array([min_x, min_y], dtype=np.float64)).astype(np.float32)
    dst = np.array(
        [[0, 0], [patch_size - 1, 0], [patch_size - 1, patch_size - 1], [0, patch_size - 1]],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(crop, transform, (patch_size, patch_size))


def _has_tissue(
    he_patch: np.ndarray,
    white_threshold: int = 200,
    max_white_fraction: float = 0.70,
) -> bool:
    """Return True if the H&E patch contains sufficient tissue.

    Pixels whose mean RGB value exceeds *white_threshold* are treated as
    background (glass / whitespace).  The patch is rejected when more than
    *max_white_fraction* of its pixels are background.
    """
    avg = he_patch.mean(axis=2)          # (H, W) — per-pixel mean across channels
    white_fraction = (avg > white_threshold).mean()
    return bool(white_fraction <= max_white_fraction)


def _corners_from_row(row: pd.Series) -> np.ndarray:
    return np.array(
        [
            [row["panel_tl_x"], row["panel_tl_y"]],
            [row["panel_tr_x"], row["panel_tr_y"]],
            [row["panel_br_x"], row["panel_br_y"]],
            [row["panel_bl_x"], row["panel_bl_y"]],
        ],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# build-manifest
# ---------------------------------------------------------------------------

def build_manifest(
    registrations_root: Path,
    output_dir: Path,
    patch_size: int,
    he_level: int,
    stride: int,
    rebuild_manifest: bool = False,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / MANIFEST_NAME
    if manifest_path.exists() and not rebuild_manifest:
        print(f"Using existing manifest: {manifest_path}")
        return manifest_path

    payloads = discover_registration_payloads(registrations_root)
    fieldnames = [
        "patient_id", "panel_label", "registration_path",
        "he_slide_path", "panel_slide_path",
        "he_level", "patch_size", "stride",
        "he_x", "he_y",
        "panel_tl_x", "panel_tl_y", "panel_tr_x", "panel_tr_y",
        "panel_br_x", "panel_br_y", "panel_bl_x", "panel_bl_y",
        "panel_bbox_x", "panel_bbox_y", "panel_bbox_w", "panel_bbox_h",
        "panel_quad_area", "panel_bbox_fill",
        "panel_edge_top", "panel_edge_right", "panel_edge_bottom", "panel_edge_left",
    ]

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        total_rows = 0
        slide_bar = tqdm(payloads, desc="WSI pairs", unit="slide")
        for registration_path in slide_bar:
            mapper = RegistrationMapper(registration_path)
            patient_id = registration_path.parent.parent.name
            panel_label = registration_path.parent.name
            slide_bar.set_postfix(patient=patient_id, panel=panel_label)

            he_level_dims = mapper.ref_reader.pyramid[he_level].shape[1:3]
            he_height, he_width = int(he_level_dims[0]), int(he_level_dims[1])
            positions = iter_patch_positions(he_width, he_height, patch_size, stride)

            for he_x, he_y in tqdm(
                positions,
                desc=f"  {patient_id}/{panel_label}",
                leave=False,
                unit="patch",
            ):
                mapped = mapper.map_he_patch_corners(he_x, he_y, patch_size, he_level)
                metrics = _panel_quality_metrics(mapped)
                writer.writerow({
                    "patient_id":         patient_id,
                    "panel_label":        panel_label,
                    "registration_path":  str(registration_path.resolve()),
                    "he_slide_path":      str(mapper.reference_slide.resolve()),
                    "panel_slide_path":   str(mapper.moving_slide.resolve()),
                    "he_level":           he_level,
                    "patch_size":         patch_size,
                    "stride":             stride,
                    "he_x":               he_x,
                    "he_y":               he_y,
                    "panel_tl_x":         float(mapped[0, 0]),
                    "panel_tl_y":         float(mapped[0, 1]),
                    "panel_tr_x":         float(mapped[1, 0]),
                    "panel_tr_y":         float(mapped[1, 1]),
                    "panel_br_x":         float(mapped[2, 0]),
                    "panel_br_y":         float(mapped[2, 1]),
                    "panel_bl_x":         float(mapped[3, 0]),
                    "panel_bl_y":         float(mapped[3, 1]),
                    **metrics,
                })
                total_rows += 1

    print(f"Wrote {total_rows} paired patch rows to {manifest_path}")
    return manifest_path


# ---------------------------------------------------------------------------
# extract-patches  →  HDF5 (one file per patient per panel)
# ---------------------------------------------------------------------------

def _write_patient_h5(
    patient_df: pd.DataFrame,
    h5_path: Path,
    patch_size: int,
    panel_label: str,
    patient_id: str,
    slide_cache: SlideCache,
    desc: str,
) -> None:
    """Write one patient's patches to an HDF5 file atomically.

    HDF5 layout:
        he_patches      (N, H, W, 3)  uint8   — H&E patches
        panel_patches   (N, H, W, 3)  uint8   — registered IF patches
        patient_id      (N,)          bytes    — UTF-8 encoded patient ID
        he_x            (N,)          int32    — patch column at he_level
        he_y            (N,)          int32    — patch row at he_level
        panel_bbox_fill (N,)          float32  — registration quality [0, 1]
        panel_quad_area (N,)          float32  — warped quad area (pixels²)

    Chunks are sized to exactly one patch so every random-access read
    during training requires exactly one HDF5 chunk fetch (one HDD seek).
    Patches where >70% of pixels have a mean RGB value >200 (background /
    glass) are skipped before writing.  Datasets are resized to the number
    of tissue patches actually saved.
    Writes to a .h5.tmp file first and renames on success.
    """
    N = len(patient_df)
    tmp_path = h5_path.with_suffix(".h5.tmp")

    try:
        with h5py.File(tmp_path, "w") as hf:
            chunk = (1, patch_size, patch_size, 3)
            he_ds    = hf.create_dataset("he_patches",      shape=(N, patch_size, patch_size, 3),
                                          maxshape=(None, patch_size, patch_size, 3),
                                          dtype=np.uint8, chunks=chunk)
            panel_ds = hf.create_dataset("panel_patches",   shape=(N, patch_size, patch_size, 3),
                                          maxshape=(None, patch_size, patch_size, 3),
                                          dtype=np.uint8, chunks=chunk)
            pid_ds   = hf.create_dataset("patient_id",      shape=(N,), maxshape=(None,),
                                          dtype=h5py.string_dtype(encoding="utf-8"))
            hex_ds   = hf.create_dataset("he_x",            shape=(N,), maxshape=(None,), dtype=np.int32)
            hey_ds   = hf.create_dataset("he_y",            shape=(N,), maxshape=(None,), dtype=np.int32)
            fill_ds  = hf.create_dataset("panel_bbox_fill", shape=(N,), maxshape=(None,), dtype=np.float32)
            area_ds  = hf.create_dataset("panel_quad_area", shape=(N,), maxshape=(None,), dtype=np.float32)

            hf.attrs["panel_label"] = panel_label
            hf.attrs["patient_id"]  = patient_id
            hf.attrs["patch_size"]  = patch_size

            bar = tqdm(
                patient_df.iterrows(),
                total=N,
                desc=desc,
                leave=False,
                unit="patch",
            )
            write_idx = 0
            for _, row in bar:
                he_slide    = slide_cache.get(row["he_slide_path"])
                panel_slide = slide_cache.get(row["panel_slide_path"])

                he_level  = int(row["he_level"])
                he_ds_val = float(he_slide.level_downsamples[he_level])
                he_x_base = int(round(float(row["he_x"]) * he_ds_val))
                he_y_base = int(round(float(row["he_y"]) * he_ds_val))

                he_patch = _read_rgb_patch(
                    he_slide, he_x_base, he_y_base, he_level,
                    (patch_size, patch_size),
                )

                if not _has_tissue(he_patch):
                    continue

                panel_patch = _extract_panel_square(
                    panel_slide, _corners_from_row(row), patch_size
                )

                he_ds[write_idx]    = he_patch
                panel_ds[write_idx] = panel_patch
                pid_ds[write_idx]   = patient_id
                hex_ds[write_idx]   = int(row["he_x"])
                hey_ds[write_idx]   = int(row["he_y"])
                fill_ds[write_idx]  = float(row["panel_bbox_fill"])
                area_ds[write_idx]  = float(row["panel_quad_area"])
                write_idx += 1

            # Trim datasets to the number of tissue patches actually written
            if write_idx < N:
                he_ds.resize(write_idx, axis=0)
                panel_ds.resize(write_idx, axis=0)
                pid_ds.resize(write_idx, axis=0)
                hex_ds.resize(write_idx, axis=0)
                hey_ds.resize(write_idx, axis=0)
                fill_ds.resize(write_idx, axis=0)
                area_ds.resize(write_idx, axis=0)

    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    if h5_path.exists():
        h5_path.unlink()
    tmp_path.rename(h5_path)


def extract_patches(
    manifest_path: Path,
    output_dir: Path,
    panel_filter: str | None = None,
    patient_filter: str | None = None,
    rebuild: bool = False,
) -> None:
    """Extract pixel data from WSIs into per-patient HDF5 files.

    Output layout::

        output_dir/
          Panel_1/
            patient_001.h5
            patient_002.h5
            ...
          Panel_2/
            ...

    Args:
        manifest_path:  Path to manifest.csv.
        output_dir:     Root directory; per-panel subdirs are created automatically.
        panel_filter:   If given, only extract this panel label.
        patient_filter: If given, only extract this patient ID.
        rebuild:        If True, overwrite existing .h5 files.
    """
    manifest = pd.read_csv(manifest_path)
    manifest["patient_id"] = manifest["patient_id"].astype(str)
    manifest["panel_label"] = manifest["panel_label"].astype(str)

    panels = (
        [panel_filter]
        if panel_filter is not None
        else sorted(manifest["panel_label"].unique())
    )

    for panel_label in panels:
        panel_df = manifest[manifest["panel_label"] == panel_label]
        if len(panel_df) == 0:
            print(f"No rows found for panel '{panel_label}' — skipping.")
            continue

        panel_dir = output_dir / panel_label
        panel_dir.mkdir(parents=True, exist_ok=True)

        patients = (
            [patient_filter]
            if patient_filter is not None
            else sorted(panel_df["patient_id"].unique())
        )

        total_patches = len(panel_df[panel_df["patient_id"].isin(patients)])
        print(f"\n{panel_label}: {len(patients)} patient(s), {total_patches:,} patches → {panel_dir}")

        slide_cache = SlideCache(max_open=8)
        patient_bar = tqdm(patients, desc=f"  {panel_label}", unit="patient")

        try:
            for patient_id in patient_bar:
                h5_path = panel_dir / f"{patient_id}.h5"
                patient_bar.set_postfix(patient=patient_id)

                if h5_path.exists() and not rebuild:
                    tqdm.write(
                        f"  Skipping {patient_id} — {h5_path.name} exists "
                        "(use --rebuild to overwrite)."
                    )
                    continue

                patient_df = (
                    panel_df[panel_df["patient_id"] == patient_id]
                    .reset_index(drop=True)
                )
                if len(patient_df) == 0:
                    tqdm.write(f"  No rows for patient '{patient_id}' in panel '{panel_label}' — skipping.")
                    continue

                patch_size = int(patient_df["patch_size"].iloc[0])
                _write_patient_h5(
                    patient_df, h5_path, patch_size, panel_label, patient_id,
                    slide_cache,
                    desc=f"    {patient_id}",
                )
                with h5py.File(h5_path, "r") as _hf:
                    saved = int(_hf["he_patches"].shape[0])
                mb = h5_path.stat().st_size / 1e6
                tqdm.write(
                    f"  Saved {h5_path.name}  ({mb:.0f} MB,  "
                    f"{saved:,}/{len(patient_df):,} patches kept after tissue filter)"
                )

        finally:
            slide_cache.close()


# ---------------------------------------------------------------------------
# Legacy dataset (kept for backwards compatibility)
# ---------------------------------------------------------------------------

class PairedPatchDataset:
    """Lazy paired H&E / panel patch dataset backed by a manifest.

    Reads pixel data from WSIs at access time. Slow on spinning disks —
    prefer H5Dataset (dataset.py) for training after running extract-patches.
    """

    def __init__(self, manifest_path: str | Path, max_open_slides: int = 8) -> None:
        self.manifest_path = Path(manifest_path)
        self.manifest = pd.read_csv(self.manifest_path)
        self.slide_cache = SlideCache(max_open=max_open_slides)

    @classmethod
    def from_output_dir(cls, output_dir: str | Path, max_open_slides: int = 8) -> "PairedPatchDataset":
        return cls(Path(output_dir) / MANIFEST_NAME, max_open_slides=max_open_slides)

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.manifest.iloc[index]
        he_slide    = self.slide_cache.get(row["he_slide_path"])
        panel_slide = self.slide_cache.get(row["panel_slide_path"])

        he_level    = int(row["he_level"])
        patch_size  = int(row["patch_size"])
        he_ds_val   = float(he_slide.level_downsamples[he_level])
        he_x_base   = int(round(float(row["he_x"]) * he_ds_val))
        he_y_base   = int(round(float(row["he_y"]) * he_ds_val))

        he_patch    = _read_rgb_patch(he_slide, he_x_base, he_y_base,
                                      he_level, (patch_size, patch_size))
        panel_patch = _extract_panel_square(panel_slide, _corners_from_row(row), patch_size)

        return {"he_patch": he_patch, "panel_patch": panel_patch, "metadata": row.to_dict()}

    def close(self) -> None:
        self.slide_cache.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if args.command == "build-manifest":
        stride = args.stride or args.patch_size
        build_manifest(
            registrations_root=args.registrations.resolve(),
            output_dir=args.output.resolve(),
            patch_size=args.patch_size,
            he_level=args.he_level,
            stride=stride,
            rebuild_manifest=args.rebuild_manifest,
        )

    elif args.command == "extract-patches":
        extract_patches(
            manifest_path=args.manifest.resolve(),
            output_dir=args.output.resolve(),
            panel_filter=args.panel,
            patient_filter=args.patient,
            rebuild=args.rebuild,
        )


if __name__ == "__main__":
    main()
