"""
train.py

Train a U-Net generator to translate H&E patches into IF panel patches.
Uses a frozen foundation model encoder (via Trident) as the discriminator:
loss = cosine distance between encoder(generated_IF) and encoder(real_IF).

Usage example:
    python train.py \\
        --manifest ./patch_data/manifest.csv \\
        --output   ./runs/panel1_uni_v2 \\
        --encoder  uni_v2 \\
        --panel    Panel_1 \\
        --encoder-weights /path/to/uni_v2.pth \\
        --epochs 100 \\
        --batch-size 16 \\
        --lr 1e-4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import csv
from PIL import Image
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for background training
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

from dataset import IHCDataset, build_h5_datasets, split_patients_by_fraction
from generator import UNetGenerator
from trident.patch_encoder_models import encoder_factory


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_enc_stats(
    enc_transforms: transforms.Compose,
) -> tuple[list[float], list[float]]:
    """Extract (mean, std) from a Compose that contains a Normalize step.

    Falls back to ImageNet defaults if no Normalize is found.
    """
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std  = [0.229, 0.224, 0.225]

    if enc_transforms is None:
        return imagenet_mean, imagenet_std

    transform_list = getattr(enc_transforms, "transforms", [])
    for t in transform_list:
        if isinstance(t, transforms.Normalize):
            mean = list(t.mean) if not isinstance(t.mean, list) else t.mean
            std  = list(t.std)  if not isinstance(t.std,  list) else t.std
            return mean, std

    print(
        "WARNING: No Normalize step found in encoder.eval_transforms — "
        "falling back to ImageNet normalization."
    )
    return imagenet_mean, imagenet_std


def _preprocess_for_encoder(
    img_01: torch.Tensor,
    enc_mean: torch.Tensor,
    enc_std: torch.Tensor,
    size: int,
) -> torch.Tensor:
    """Resize and normalize a [0,1] image tensor for the encoder.

    Differentiable: gradients can flow back through this into the generator.

    Args:
        img_01:   Float tensor in [0, 1], shape (B, 3, H, W).
        enc_mean: (1, 3, 1, 1) mean tensor on the correct device.
        enc_std:  (1, 3, 1, 1) std  tensor on the correct device.
        size:     Target spatial size (square).

    Returns:
        Normalized tensor (B, 3, size, size).
    """
    x = F.interpolate(
        img_01, size=(size, size), mode="bilinear", align_corners=False
    )
    return (x - enc_mean) / enc_std


def _cosine_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Mean cosine distance: 1 - mean(cosine_similarity(a, b))."""
    return 1.0 - F.cosine_similarity(a, b, dim=1).mean()


def _save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def _save_example_image(
    he: torch.Tensor,
    real_panel: torch.Tensor,
    fake_panel: torch.Tensor,
    output_dir: Path,
    epoch: int,
    train_loss: float,
    val_loss: float,
) -> None:
    """Save a side-by-side comparison of H&E / real IF / generated IF.

    Picks the first sample from the batch. Saves to output_dir/samples/.

    Args:
        he:          H&E batch tensor (B, 3, H, W) float [0, 1].
        real_panel:  Real IF batch tensor (B, 3, H, W) float [0, 1].
        fake_panel:  Generated IF batch tensor (B, 3, H, W) float [-1, 1].
        output_dir:  Run output directory.
        epoch:       Current epoch (0-indexed).
        train_loss:  Training loss for this epoch.
        val_loss:    Validation loss for this epoch.
    """
    samples_dir = output_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    # Take first sample, move to CPU, convert to HWC uint8
    def to_img(t: torch.Tensor, tanh: bool = False) -> np.ndarray:
        t = t[0].detach().cpu()
        if tanh:
            t = (t * 0.5 + 0.5).clamp(0.0, 1.0)
        else:
            t = t.clamp(0.0, 1.0)
        return (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)

    he_img    = to_img(he,         tanh=False)
    real_img  = to_img(real_panel, tanh=False)
    fake_img  = to_img(fake_panel, tanh=True)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, img, label in zip(
        axes,
        [he_img, real_img, fake_img],
        ["H&E (input)", "IF (real)", "IF (generated)"],
    ):
        ax.imshow(img)
        ax.set_title(label, fontsize=11)
        ax.axis("off")

    fig.suptitle(
        f"Epoch {epoch + 1}  —  train loss: {train_loss:.6f}  |  val loss: {val_loss:.6f}",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(samples_dir / f"epoch_{epoch + 1:04d}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _compute_ssim_batch(
    real: torch.Tensor,
    fake: torch.Tensor,
) -> float:
    """Mean SSIM over a batch of paired real/generated images.

    Args:
        real: (B, 3, H, W) float [0, 1] — real IF patches.
        fake: (B, 3, H, W) float [-1, 1] — generated IF patches (tanh output).

    Returns:
        Mean SSIM across the batch (float, range [0, 1]).
    """
    fake_01 = (fake * 0.5 + 0.5).clamp(0.0, 1.0)
    real_np = real.detach().cpu().permute(0, 2, 3, 1).numpy()      # (B, H, W, 3)
    fake_np = fake_01.detach().cpu().permute(0, 2, 3, 1).numpy()   # (B, H, W, 3)

    scores = [
        ssim(r, f, channel_axis=2, data_range=1.0)
        for r, f in zip(real_np, fake_np)
    ]
    return float(np.mean(scores))


def _log_metrics(
    log_path: Path,
    epoch: int,
    train_loss: float,
    val_loss: float,
    val_ssim: float,
    is_best: bool,
) -> None:
    """Append one row to the metrics CSV, creating it with a header if new.

    The CSV is written incrementally so it stays readable during training.

    Args:
        log_path:   Path to the CSV file (e.g. output/metrics.csv).
        epoch:      Current epoch (0-indexed; written as 1-indexed).
        train_loss: Mean training cosine distance for this epoch.
        val_loss:   Mean validation cosine distance for this epoch.
        val_ssim:   Mean validation SSIM for this epoch.
        is_best:    Whether this epoch achieved a new best val loss.
    """
    write_header = not log_path.exists()
    with open(log_path, "a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "train_loss", "val_loss", "val_ssim", "best"],
        )
        if write_header:
            writer.writeheader()
        writer.writerow({
            "epoch":      epoch + 1,
            "train_loss": f"{train_loss:.6f}",
            "val_loss":   f"{val_loss:.6f}",
            "val_ssim":   f"{val_ssim:.6f}",
            "best":       "yes" if is_best else "",
        })


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train H&E → IF panel U-Net with frozen FM encoder loss.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required (manifest not needed when --h5-dir is provided)
    p.add_argument("--manifest",  default=None,  type=Path,
                   help="Path to manifest.csv (required when --h5-dir is not provided)")
    p.add_argument("--output",    required=True,  type=Path, help="Directory for checkpoints and logs")
    p.add_argument("--encoder",   required=True,  type=str,  help="Trident encoder name (e.g. uni_v2, phikon)")
    p.add_argument("--panel",     required=True,  type=str,  help="Panel label to train on (e.g. Panel_1)")

    # Encoder
    p.add_argument("--encoder-weights", default=None, type=Path,
                   help="Path to local encoder weights file")
    p.add_argument("--encoder-size", default=224, type=int,
                   help="Spatial size (px) to resize patches to before encoding")

    # Data split
    p.add_argument("--val-fraction", default=0.2,  type=float, help="Fraction of patients for validation")
    p.add_argument("--val-seed",     default=42,   type=int,   help="Random seed for patient split")

    # Training
    p.add_argument("--batch-size", default=16,   type=int,   help="Batch size")
    p.add_argument("--lr",        default=1e-4, type=float, help="Learning rate for Adam")
    p.add_argument("--epochs",    default=100,  type=int,   help="Total training epochs")

    # HDF5 pre-extracted patches (fast path — use instead of live WSI reads)
    p.add_argument("--h5-dir", default=None, type=Path,
                   help="Directory of pre-extracted .h5 patch files (from extract-patches). "
                        "When provided, skips live WSI reads and enables num_workers=4.")
    p.add_argument("--num-workers", default=None, type=int,
                   help="DataLoader worker count. Defaults to 4 with --h5-dir, 0 otherwise. "
                        "Set to 0 if training hangs on the first batch (common on Windows).")

    # Speed / output
    p.add_argument("--amp", action="store_true",
                   help="Enable automatic mixed precision (FP16 forward, FP32 weights). "
                        "Recommended on RTX 30xx/40xx — expect ~1.5-2x speedup.")
    p.add_argument("--sample-every", default=5, type=int,
                   help="Save sample comparison images every N epochs (default: 5).")

    # Resume
    p.add_argument("--resume", default=None, type=Path,
                   help="Path to a checkpoint .pth to resume training from")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # --- Device ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU:    {torch.cuda.get_device_name(0)}")

    # --- Manifest & patient split ---
    if args.h5_dir is not None:
        # Derive patient IDs directly from per-patient .h5 filenames —
        # no manifest needed.
        panel_dir = Path(args.h5_dir) / args.panel
        if not panel_dir.exists():
            print(f"ERROR: Panel directory not found: {panel_dir}", file=sys.stderr)
            sys.exit(1)
        h5_files = sorted(panel_dir.glob("*.h5"))
        if not h5_files:
            print(f"ERROR: No .h5 files found in {panel_dir}", file=sys.stderr)
            sys.exit(1)
        _all_pids = np.array([p.stem for p in h5_files])
        _pid_df = pd.DataFrame({
            "patient_id":  _all_pids,
            "panel_label": args.panel,
        })
        manifest = None
        train_patients, val_patients = split_patients_by_fraction(
            _pid_df, args.panel, args.val_fraction, args.val_seed
        )
    else:
        if args.manifest is None:
            print("ERROR: --manifest is required when --h5-dir is not provided.", file=sys.stderr)
            sys.exit(1)
        if not args.manifest.exists():
            print(f"ERROR: manifest not found: {args.manifest}", file=sys.stderr)
            sys.exit(1)
        manifest = pd.read_csv(args.manifest)
        manifest["patient_id"] = manifest["patient_id"].astype(str)
        manifest["panel_label"] = manifest["panel_label"].astype(str)
        available_panels = manifest["panel_label"].unique().tolist()
        if args.panel not in available_panels:
            print(
                f"ERROR: panel '{args.panel}' not in manifest. Available: {available_panels}",
                file=sys.stderr,
            )
            sys.exit(1)
        train_patients, val_patients = split_patients_by_fraction(
            manifest, args.panel, args.val_fraction, args.val_seed
        )

    print(f"Patients — train: {len(train_patients)}, val: {len(val_patients)}")

    # --- Datasets & DataLoaders ---
    if args.h5_dir is not None:
        # Fast path: pre-extracted HDF5 — supports num_workers > 0
        print(f"Using pre-extracted HDF5 patches from: {args.h5_dir}")
        train_ds, val_ds = build_h5_datasets(
            args.h5_dir, args.panel, train_patients, val_patients
        )
        num_workers = args.num_workers if args.num_workers is not None else 4
        pin_memory  = device.type == "cuda"
    else:
        # Slow path: live WSI reads via OpenSlide — num_workers=0 required on Windows
        print("Using live WSI reads (OpenSlide). For faster training, run extract-patches first.")
        train_ds = IHCDataset(manifest, train_patients, args.panel)
        val_ds   = IHCDataset(manifest, val_patients,   args.panel)
        num_workers = args.num_workers if args.num_workers is not None else 0
        pin_memory  = False

    print(f"Patches  — train: {len(train_ds)}, val: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,   batch_size=args.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
    )

    # --- Encoder (frozen discriminator) ---
    print(f"Loading encoder: {args.encoder} …")
    enc_kwargs = {}
    if args.encoder_weights is not None:
        enc_kwargs["weights_path"] = str(args.encoder_weights)

    encoder = encoder_factory(args.encoder, **enc_kwargs)
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad = False
    encoder = encoder.to(device)

    n_frozen = sum(p.numel() for p in encoder.parameters())
    print(f"Encoder frozen — {n_frozen:,} parameters")

    # Extract encoder normalization for differentiable preprocessing
    enc_mean_list, enc_std_list = _extract_enc_stats(encoder.eval_transforms)
    enc_mean = torch.tensor(enc_mean_list).view(1, 3, 1, 1).to(device)
    enc_std  = torch.tensor(enc_std_list ).view(1, 3, 1, 1).to(device)
    print(f"Encoder norm — mean: {enc_mean_list}, std: {enc_std_list}")

    # --- Generator ---
    generator = UNetGenerator(in_channels=3, out_channels=3).to(device)
    n_params = sum(p.numel() for p in generator.parameters() if p.requires_grad)
    print(f"Generator parameters: {n_params:,}")

    optimizer = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    scaler = GradScaler("cuda", enabled=args.amp)
    print(f"AMP:    {'enabled' if args.amp else 'disabled'}")

    # H&E normalization for generator input (ImageNet stats — standard for pathology)
    he_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
    he_std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

    # --- Resume ---
    start_epoch = 0
    best_val_loss = float("inf")

    if args.resume is not None:
        print(f"Resuming from: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        generator.load_state_dict(ckpt["generator_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch   = ckpt["epoch"] + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(f"Resumed at epoch {start_epoch}, best val loss: {best_val_loss:.6f}")

    args.output.mkdir(parents=True, exist_ok=True)

    # Cache a fixed sample batch for visualisation — avoids rebuilding the iterator each epoch
    _sample_batch = next(iter(val_loader))
    _he_sample    = _sample_batch["he"].to(device, non_blocking=True)
    _panel_sample = _sample_batch["panel"].to(device, non_blocking=True)

    n_val_batches = len(val_loader)

    # --- Training loop ---
    epoch_bar = tqdm(range(start_epoch, args.epochs), desc="Epochs", unit="epoch")

    for epoch in epoch_bar:
        # ---- Train ----
        generator.train()
        train_losses: list[float] = []

        train_bar = tqdm(
            train_loader,
            desc=f"  Train {epoch + 1:04d}",
            leave=False,
            unit="batch",
        )
        for batch in train_bar:
            he    = batch["he"].to(device, non_blocking=True)     # (B, 3, H, W) float [0,1]
            panel = batch["panel"].to(device, non_blocking=True)  # (B, 3, H, W) float [0,1]

            with autocast("cuda", enabled=args.amp):
                # Normalize H&E for generator
                he_normed = (he - he_mean) / he_std

                # Generate IF patch: output is tanh → [-1, 1]
                fake = generator(he_normed)

                # De-normalize generator output to [0, 1] for encoder
                fake_01 = (fake * 0.5 + 0.5).clamp(0.0, 1.0)

                # Differentiable encoder preprocessing
                fake_enc = _preprocess_for_encoder(
                    fake_01, enc_mean, enc_std, args.encoder_size
                )

                # Real panel through encoder (no grad needed)
                with torch.no_grad():
                    real_enc = _preprocess_for_encoder(
                        panel, enc_mean, enc_std, args.encoder_size
                    )
                    emb_real = encoder(real_enc)

                emb_fake = encoder(fake_enc)
                loss = _cosine_distance(emb_fake, emb_real)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_losses.append(loss.item())
            train_bar.set_postfix(loss=f"{loss.item():.6f}")

        train_loss = float(np.mean(train_losses))

        # ---- Validate ----
        generator.eval()
        val_losses: list[float] = []
        val_ssims:  list[float] = []

        val_bar = tqdm(
            val_loader,
            desc=f"  Val   {epoch + 1:04d}",
            leave=False,
            unit="batch",
        )
        with torch.no_grad():
            for i, batch in enumerate(val_bar):
                he    = batch["he"].to(device, non_blocking=True)
                panel = batch["panel"].to(device, non_blocking=True)

                with autocast("cuda", enabled=args.amp):
                    he_normed = (he - he_mean) / he_std
                    fake = generator(he_normed)
                    fake_01 = (fake * 0.5 + 0.5).clamp(0.0, 1.0)

                    fake_enc = _preprocess_for_encoder(
                        fake_01, enc_mean, enc_std, args.encoder_size
                    )
                    real_enc = _preprocess_for_encoder(
                        panel, enc_mean, enc_std, args.encoder_size
                    )

                    emb_fake = encoder(fake_enc)
                    emb_real = encoder(real_enc)

                val_loss_step = _cosine_distance(emb_fake, emb_real).item()
                val_losses.append(val_loss_step)

                # SSIM is expensive (CPU sync + Python loop) — compute on last batch only
                is_last_batch = (i == n_val_batches - 1)
                if is_last_batch:
                    val_ssim_step = _compute_ssim_batch(panel, fake)
                    val_ssims.append(val_ssim_step)
                    val_bar.set_postfix(loss=f"{val_loss_step:.6f}", ssim=f"{val_ssim_step:.4f}")
                else:
                    val_bar.set_postfix(loss=f"{val_loss_step:.6f}")

        val_loss = float(np.mean(val_losses))
        val_ssim = float(np.mean(val_ssims))
        is_best = val_loss < best_val_loss

        epoch_bar.set_postfix(
            train=f"{train_loss:.6f}",
            val=f"{val_loss:.6f}",
            ssim=f"{val_ssim:.4f}",
            best="★" if is_best else "",
        )

        _log_metrics(
            args.output / "metrics.csv",
            epoch, train_loss, val_loss, val_ssim, is_best,
        )

        # ---- Checkpoint (only on improvement) ----
        if is_best:
            best_val_loss = val_loss
            _save_checkpoint(args.output / "best_model.pth", {
                "epoch":                epoch,
                "generator_state_dict": generator.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss":        best_val_loss,
                "val_loss":             val_loss,
                "train_loss":           train_loss,
                "args":                 vars(args),
                "train_patients":       list(train_patients),
                "val_patients":         list(val_patients),
            })

        # ---- Sample image (every --sample-every epochs, always on last epoch) ----
        if (epoch + 1) % args.sample_every == 0 or epoch == args.epochs - 1:
            with torch.no_grad():
                fake_sample = generator((_he_sample - he_mean) / he_std)
            _save_example_image(
                _he_sample, _panel_sample, fake_sample,
                args.output, epoch, train_loss, val_loss,
            )

    print(f"Training complete. Best val loss: {best_val_loss:.6f}")
    print(f"Best model saved to: {args.output / 'best_model.pth'}")
    print(f"Sample images saved to: {args.output / 'samples'}")

    train_ds.close()
    val_ds.close()


if __name__ == "__main__":
    main()
