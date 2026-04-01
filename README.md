# FM-GAN: Foundation-Model-Guided H&E → IF Image Translation

A pipeline for training a U-Net generator to translate H&E (hematoxylin & eosin) whole-slide image patches into immunofluorescence (IF) panel patches. Instead of a traditional adversarial discriminator, the training loss is the **cosine distance in the embedding space of a frozen pathology foundation model** (loaded via [Trident](https://github.com/mahmoodlab/TRIDENT)), such as UNI v2 or Phikon.

## Overview

The pipeline has four stages:

1. **Register** — Align IF panel slides to the H&E reference per patient using `palom` (`register.py`).
2. **Build manifest** — Walk registration outputs and record patch coordinates without reading pixel data (`paired_patches.py build-manifest`).
3. **Extract patches** — Read the manifest and write paired H&E / IF patches into per-patient HDF5 files for fast training I/O (`paired_patches.py extract-patches`).
4. **Train** — Train the U-Net with a frozen foundation model encoder as the perceptual loss (`train.py`).

## Environment Setup

### Python Version

Trident requires **Python 3.10 or 3.11**. Python 3.12+ is not supported due to Trident's dependencies. This project was developed and tested on **Python 3.10.8**.

### PyTorch

Install PyTorch with CUDA support matching your driver. The tested configuration is:

```bash
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124
```

### Trident

Trident is **not available as a standard PyPI package**. It must be cloned from GitHub and installed as an editable package. The tested commit is `a080cde`.

```bash
git clone https://github.com/mahmoodlab/TRIDENT.git
cd TRIDENT
git checkout a080cde0b0603877d3a937ceceea80e6b4029615
pip install -e .
```

After installation, confirm it is importable:

```python
from trident.patch_encoder_models import encoder_factory
```

> **timm version:** Trident requires `timm==0.9.16` specifically. Newer versions of `timm` break Trident's model loading. Make sure this version is installed and not upgraded by other packages.

### Remaining Dependencies

```bash
pip install -r requirements.txt
```

### OpenSlide on Windows

OpenSlide does not compile easily from source on Windows. Use the `openslide-bin` package, which provides pre-compiled DLLs:

```bash
pip install openslide-python openslide-bin
```

Do **not** attempt to install OpenSlide from source or via Conda on Windows — use `openslide-bin`.

> **Windows thread-safety:** OpenSlide is not fork-safe on Windows. Always use `DataLoader(num_workers=0)` when using the `IHCDataset` (WSI-backed) dataset class. The HDF5-backed `H5Dataset` supports `num_workers > 0`.

### HuggingFace Token (for gated model weights)

Some foundation models (e.g. UNI v2) require accepting a license on HuggingFace and authenticating with a token. Set your token as an environment variable before running training:

```bash
export HUGGINGFACE_HUB_TOKEN=hf_...
```

Or log in interactively:

```bash
huggingface-cli login
```

Do **not** commit your token to the repository. The `hf_token.txt` file is listed in `.gitignore` for this reason.

## Usage

### 1. Register slides

```bash
python register.py \
    --he   "path/to/H&E_slides" \
    --panels "path/to/Panel_1" "path/to/Panel_2" \
    --output ./registrations
```

Outputs a `aligner.pkl` transform and a thumbnail PNG per H&E / panel pair under `./registrations/`.

### 2. Build patch manifest

```bash
python paired_patches.py build-manifest \
    --registrations ./registrations \
    --output        ./patch_data \
    --patch-size    512 \
    --stride        512
```

Writes `patch_data/manifest.csv` with patch coordinates. No images are read at this step.

### 3. Extract patches to HDF5

```bash
python paired_patches.py extract-patches \
    --manifest ./patch_data/manifest.csv \
    --output   D:/IHC_patches
```

Creates `D:/IHC_patches/Panel_1/patient_001.h5`, etc.

### 4. Train

```bash
python train.py \
    --h5-dir   D:/IHC_patches \
    --output   ./runs/panel1_uni_v2 \
    --encoder  uni_v2 \
    --panel    Panel_1 \
    --epochs   100 \
    --batch-size 16 \
    --lr 1e-4
```

Checkpoints, sample images, and a `metrics.csv` are written to the output directory each epoch.

## Tested Dependency Versions

| Package | Version |
|---|---|
| Python | 3.10.8 |
| torch | 2.6.0+cu124 |
| torchvision | 0.21.0+cu124 |
| timm | 0.9.16 (pinned) |
| transformers | 4.57.6 |
| trident | git @ a080cde |
| palom | 2023.1.1 |
| openslide-python | 1.4.3 |
| openslide-bin | 4.0.0.13 |
| huggingface_hub | 0.36.2 |

## Project Structure

```
.
├── register.py          # Stage 1: slide registration (palom)
├── paired_patches.py    # Stage 2 & 3: manifest + HDF5 patch extraction
├── dataset.py           # PyTorch datasets (WSI-backed and HDF5-backed)
├── generator.py         # U-Net generator architecture
├── train.py             # Training loop with FM encoder loss
├── view_matched_panels.py  # Visualization utility
├── inventory.py         # Slide inventory helpers
├── utils.py             # Shared utilities
└── requirements.txt     # Python dependencies (excluding torch and trident)
```

Data folders (`patch_data/`, `registrations/`, `runs/`) are excluded from version control.
