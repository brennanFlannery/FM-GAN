"""
register.py

Register IF panel slides to the H&E reference for each patient using palom.
Pairwise registration: each panel is registered to the H&E independently.
Stores the transform (aligner.pkl) and a warped thumbnail PNG per pair.

Usage
-----
python register.py \
    --he   "E:\\Brennan\\MtSinai\\Histopathology stains\\H&E" \
    --panels "E:\\Brennan\\MtSinai\\Histopathology stains\\Panel 1" \
             "E:\\Brennan\\MtSinai\\Histopathology stains\\Panel 2" \
             "E:\\Brennan\\MtSinai\\Histopathology stains\\Panel 3" \
    [--output ./registrations] \
    [--force]
"""

import argparse
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from palom import reader as pr, align

from utils import match_patients


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Register IF panel slides to H&E reference using palom.",
    )
    parser.add_argument(
        "--he",
        required=True,
        type=Path,
        help="Path to directory containing H&E slides.",
    )
    parser.add_argument(
        "--panels",
        required=True,
        nargs="+",
        type=Path,
        help="One or more paths to IF panel directories.",
    )
    parser.add_argument(
        "--output",
        default=Path("./registrations"),
        type=Path,
        help="Root output directory for registration results (default: ./registrations).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-register even if aligner.pkl already exists.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def _to_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    max_val = (
        np.iinfo(arr.dtype).max
        if np.issubdtype(arr.dtype, np.integer)
        else float(arr.max()) or 1.0
    )
    return (arr.astype(np.float32) / max_val * 255).astype(np.uint8)


def save_thumbnail(
    aligner,
    ref_reader: pr.SvsReader,
    mov_reader: pr.SvsReader,
    out_dir: Path,
    target_px: int = 1000,
) -> None:
    """Warp the moving thumbnail to reference space and save as PNG.

    Uses coarse_affine_matrix (thumbnail pixel space) with cv2.warpAffine,
    the same transform palom applies internally.  Output is scaled to at most
    target_px on the longest side and saved with 300 DPI metadata.
    """
    # pyramid stores [3, H, W]; convert to [H, W, 3] for cv2 / PIL
    ref_rgb = _to_uint8(np.moveaxis(ref_reader.pyramid[-1].compute(), 0, -1))
    mov_rgb = _to_uint8(np.moveaxis(mov_reader.pyramid[-1].compute(), 0, -1))

    ref_h, ref_w = ref_rgb.shape[:2]

    # coarse_affine_matrix is 3×3, moving→ref in thumbnail-pixel space
    mx = aligner.coarse_affine_matrix[:2, :]  # 2×3 for cv2
    warped = cv2.warpAffine(mov_rgb, mx, (ref_w, ref_h), flags=cv2.INTER_LINEAR)

    # Resize longest side to target_px
    scale = target_px / max(ref_h, ref_w)
    new_w = max(1, int(ref_w * scale))
    new_h = max(1, int(ref_h * scale))
    img = Image.fromarray(warped)
    img = img.resize((new_w, new_h), Image.LANCZOS)
    img.save(out_dir / "warped_thumbnail.png", dpi=(300, 300))


def save_he_thumbnail(
    he_path: Path,
    out_path: Path,
    target_px: int = 1000,
) -> None:
    """Save an RGB thumbnail of the H&E slide."""
    reader = pr.SvsReader(he_path)
    he_rgb = _to_uint8(np.moveaxis(reader.pyramid[-1].compute(), 0, -1))

    he_h, he_w = he_rgb.shape[:2]
    scale = target_px / max(he_h, he_w)
    new_w = max(1, int(he_w * scale))
    new_h = max(1, int(he_h * scale))

    img = Image.fromarray(he_rgb)
    img = img.resize((new_w, new_h), Image.LANCZOS)
    img.save(out_path, dpi=(300, 300))


def choose_registration_level(reader: pr.SvsReader, min_blocks: int = 4) -> int:
    """Pick the coarsest level that still has at least *min_blocks* tiles."""
    valid_levels: list[int] = []
    for level, pyramid_level in enumerate(reader.pyramid):
        num_blocks = int(np.prod(pyramid_level.numblocks))
        if num_blocks >= min_blocks:
            valid_levels.append(level)

    if not valid_levels:
        return 0

    return valid_levels[-1]


def save_registration_payload(
    aligner,
    ref_path: Path,
    mov_path: Path,
    ref_level: int,
    mov_level: int,
    out_path: Path,
) -> None:
    """Persist only the serializable registration outputs."""
    payload = {
        "reference_slide": str(ref_path),
        "moving_slide": str(mov_path),
        "reference_level": ref_level,
        "moving_level": mov_level,
        "coarse_affine_matrix": np.asarray(aligner.coarse_affine_matrix),
        "affine_matrix": np.asarray(aligner.affine_matrix),
        "shifts": np.asarray(aligner.shifts),
        "block_affine_matrices": np.asarray(aligner.block_affine_matrices),
        "grid_shape": tuple(aligner.grid_shape),
    }
    with open(out_path, "wb") as f:
        pickle.dump(payload, f)


def register_panel(
    he_path: Path,
    panel_path: Path,
    out_dir: Path,
) -> None:
    """Run palom pairwise registration for one panel vs H&E.

    Uses the coarsest pyramid level for both coarse and fine registration,
    keeping memory use low for large WSIs.  Saves aligner.pkl and
    warped_thumbnail.png into out_dir.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_reader = pr.SvsReader(he_path)
    mov_reader = pr.SvsReader(panel_path)

    # Use the coarsest level that still has enough blocks for shift refinement.
    # Fully coarsest levels can collapse to too few blocks and make
    # palom's constrain_shifts() fail with zero training samples.
    ref_level = choose_registration_level(ref_reader)
    mov_level = choose_registration_level(mov_reader)
    aligner = align.get_aligner(
        ref_reader, mov_reader,
        level1=ref_level,
        level2=mov_level,
    )

    aligner.coarse_register_affine(plot_match_result=False)
    aligner.compute_shifts()
    aligner.constrain_shifts()

    save_registration_payload(
        aligner=aligner,
        ref_path=he_path,
        mov_path=panel_path,
        ref_level=ref_level,
        mov_level=mov_level,
        out_path=out_dir / "aligner.pkl",
    )

    save_thumbnail(aligner, ref_reader, mov_reader, out_dir)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    he_dir: Path = args.he.resolve()
    panel_dirs: list[Path] = [p.resolve() for p in args.panels]
    output_root: Path = args.output.resolve()

    # Validate input directories
    for d in [he_dir, *panel_dirs]:
        if not d.is_dir():
            print(f"ERROR: directory not found: {d}", file=sys.stderr)
            sys.exit(1)

    # Discover patients
    patients = match_patients(he_dir, panel_dirs)
    if not patients:
        print("No patients found with both H&E and at least one panel slide.")
        sys.exit(0)

    # Filter to patients that have HE + at least one panel
    eligible = {
        pid: smap for pid, smap in patients.items() if len(smap) > 1
    }
    if not eligible:
        print("No patients found with H&E AND at least one panel slide.")
        sys.exit(0)

    print(f"Found {len(eligible)} eligible patient(s): {', '.join(sorted(eligible, key=int))}\n")

    # --- Registration loop ---
    results: list[tuple[str, str, str]] = []

    for patient_id in sorted(eligible, key=int):
        slide_map = eligible[patient_id]
        he_path = slide_map["HE"]
        patient_out_dir = output_root / patient_id
        patient_out_dir.mkdir(parents=True, exist_ok=True)
        he_thumb_path = patient_out_dir / "he_thumbnail.png"
        panel_labels = [k for k in slide_map if k != "HE"]

        if args.force or not he_thumb_path.exists():
            save_he_thumbnail(he_path, he_thumb_path)

        for panel_label in panel_labels:
            panel_path = slide_map[panel_label]
            out_dir = patient_out_dir / panel_label
            pkl_path = out_dir / "aligner.pkl"

            if pkl_path.exists() and not args.force:
                print(f"[{patient_id}/{panel_label}] SKIPPED — aligner.pkl exists (use --force to re-register)")
                results.append((patient_id, panel_label, "skipped"))
                continue

            print(f"[{patient_id}/{panel_label}] Registering …")
            try:
                register_panel(he_path, panel_path, out_dir)
                print(f"[{patient_id}/{panel_label}] Done.")
                results.append((patient_id, panel_label, "success"))
            except Exception as exc:
                print(f"[{patient_id}/{panel_label}] ERROR: {exc}", file=sys.stderr)
                results.append((patient_id, panel_label, f"error: {exc}"))

    # --- Summary table ---
    print("\n" + "=" * 60)
    print(f"{'Patient':<12} {'Panel':<20} {'Status'}")
    print("-" * 60)
    for pid, panel, status in results:
        print(f"{pid:<12} {panel:<20} {status}")
    print("=" * 60)


if __name__ == "__main__":
    main()
