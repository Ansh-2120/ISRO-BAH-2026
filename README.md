# Thermal Super-Resolution + Colorization

A two-stage deep learning pipeline that upsamples coarse Landsat thermal imagery (200 m) to higher resolution (100 m equivalent) and colorizes the result into RGB — trained on Landsat 8 B10 (thermal) and B4/B3/B2 (visible) bands.

```
thermal 200m  →  SwinIR-S (SR)  →  Zhang siggraph17 (Colorization)  →  RGB output
```

## Pipeline Overview

| Stage | Model | Input | Output |
|-------|-------|-------|--------|
| **1 — Super-Resolution** | SwinIR-S (fine-tuned) | 200 m thermal tile (128×128) | 100 m thermal tile (256×256) |
| **2 — Colorization** | Zhang siggraph17 (fine-tuned) | SR thermal → LAB L channel | Predicted ab → RGB image |

The colorizer uses a **Thermal-to-LAB-L** mapping (TLB-A) at inference and reconstructs RGB via **LAB-to-RGB** display (LRD-A), so color is predicted from thermal structure alone — no RGB leakage at inference time.

## Results

### Super-Resolution (Stage 1)

SwinIR-S upsamples degraded 200 m thermal input to 100 m resolution. Compared against bicubic upsampling and ground-truth 100 m thermal:

![Super-Resolution inference results](sr_infer.png)

*SR Epoch 60 — Input (bicubic) vs SR output vs GT thermal 100 m, with RMSE, PSNR, and edge-strength metrics.*

### Colorization (Stage 2)

Zhang siggraph17 predicts chrominance (ab) from the thermal L-channel proxy and reconstructs RGB:

![Colorization inference results](col_infer.png)

*Colorization Epoch 100 — Thermal 100 m input vs predicted RGB vs GT RGB, with PSNR and SSIM.*

### Full End-to-End Inference

Complete pipeline output from a single 200 m thermal tile through both stages:

![Full pipeline inference output](output_result.png)

*Left to right: bicubic input → SR thermal → GT thermal → colorized RGB → GT RGB.*

## Repository Structure

```
.
├── infer.py                  # Local inference script
├── process.py                # Landsat scene → tiled dataset preprocessor
├── thermal_sr_v6.ipynb       # Main training notebook (SR + colorization)
├── Finetune_sr.ipynb         # SR fine-tuning on hard examples
├── sr_finetune_sharp.py      # Standalone SR sharp-tile fine-tuning script
├── sr_best.pth               # Stage 1 SR checkpoint (Git LFS)
├── sr_finetune_best.pth      # Fine-tuned SR checkpoint (Git LFS)
├── col_G_best.pth            # Stage 2 colorization checkpoint (Git LFS)
├── sr_infer.png              # SR validation samples
├── col_infer.png             # Colorization validation samples
└── output_result.png         # Full pipeline inference example
```

## Requirements

- Python 3.9+
- CUDA-capable GPU recommended (CPU works but is slow)
- [Git LFS](https://git-lfs.github.com/) — required to download `.pth` model checkpoints

### Python packages

```bash
pip install torch torchvision rasterio opencv-python matplotlib
pip install scikit-image scikit-learn tqdm
```

### External repositories

Clone these **alongside** `infer.py` (inside this repo folder):

```bash
# SwinIR — required for the SR model architecture
git clone https://github.com/JingyunLiang/SwinIR.git

# Zhang colorization — required for the colorizer architecture
git clone https://github.com/richzhang/colorization.git
```

Download the Zhang siggraph17 pretrained weights (used to initialize the colorizer backbone):

```bash
python -c "import torch; torch.hub.download_url_to_file(
    'https://github.com/richzhang/colorization/raw/master/weights/siggraph17-df00044c.pth',
    'siggraph17-df00044c.pth')"
```

Or let PyTorch Hub fetch them automatically on first run.

## Data Preparation

If you have raw Landsat 8 Collection 2 scenes, use `process.py` to build the tiled dataset:

```bash
python process.py
```

This produces aligned tiles in:

- `thermal_200m/` — degraded LR input (SR input)
- `thermal_100m/` — clean HR target (SR target + colorization input)
- `rgb/` — visible-band target (colorization supervision)

Edit `ROOT_DIR` and `OUTPUT_DIR` at the top of `process.py` to point at your Landsat scene folders.

## Running Inference with `infer.py`

### 1. Install dependencies and clone external repos

Follow the [Requirements](#requirements) section above. Your folder should look like:

```
Github/
├── infer.py
├── SwinIR/
├── colorization/
├── sr_best.pth        # or sr_finetune_best.pth
└── col_G_best.pth
```

### 2. Prepare input data

`infer.py` expects GeoTIFF (`.tif`) tiles:

| File | Resolution | Role |
|------|------------|------|
| `--t200` | 200 m thermal | **Required** — pipeline input |
| `--t100` | 100 m thermal | Optional — GT for SR metrics |
| `--rgb` | RGB reflectance | Optional — GT for colorization metrics |

Tiles are produced by `process.py` or must match the same format (single-band Kelvin for thermal, 3-band TOA reflectance for RGB).

### 3. Single-tile inference (prediction only)

Minimum command — runs SR + colorization and displays the result:

```bash
python infer.py \
    --t200  path/to/thermal_200m/your_tile.tif \
    --sr    sr_finetune_best.pth \
    --col   col_G_best.pth
```

### 4. Single-tile inference with ground-truth comparison

Saves a multi-panel figure and prints RMSE / PSNR / SSIM metrics:

```bash
python infer.py \
    --t200  path/to/thermal_200m/your_tile.tif \
    --t100  path/to/thermal_100m/your_tile.tif \
    --rgb   path/to/rgb/your_tile.tif \
    --sr    sr_finetune_best.pth \
    --col   col_G_best.pth \
    --out   output_result.png
```

### 5. Batch inference over a folder

Process every `.tif` in a directory (matched by filename across folders):

```bash
python infer.py \
    --t200_dir  path/to/thermal_200m/ \
    --t100_dir  path/to/thermal_100m/ \
    --rgb_dir   path/to/rgb/ \
    --sr        sr_finetune_best.pth \
    --col       col_G_best.pth \
    --out_dir   ./inference_outputs/
```

`t100_dir` and `rgb_dir` are optional; omit them for prediction-only batch runs.

### CLI reference

| Argument | Required | Description |
|----------|----------|-------------|
| `--t200` | Single mode | Path to input 200 m thermal `.tif` |
| `--t100` | No | Path to GT 100 m thermal `.tif` |
| `--rgb` | No | Path to GT RGB `.tif` |
| `--out` | No | Path to save output figure (`.png`) |
| `--t200_dir` | Batch mode | Directory of 200 m thermal tiles |
| `--t100_dir` | No | Directory of 100 m thermal tiles |
| `--rgb_dir` | No | Directory of RGB tiles |
| `--out_dir` | No | Output directory (default: `./inference_outputs/`) |
| `--sr` | **Yes** | Path to SR checkpoint (`.pth`) |
| `--col` | **Yes** | Path to colorization checkpoint (`.pth`) |

### Example (using bundled checkpoints)

From the repo root, after placing test tiles in a `data/` folder:

```bash
python infer.py \
    --t200  data/thermal_200m/LC08_L1TP_144048_20260401_20260407_02_T1_0004.tif \
    --t100  data/thermal_100m/LC08_L1TP_144048_20260401_20260407_02_T1_0004.tif \
    --rgb   data/rgb/LC08_L1TP_144048_20260401_20260407_02_T1_0004.tif \
    --sr    sr_finetune_best.pth \
    --col   col_G_best.pth \
    --out   output_result.png
```

### Troubleshooting

| Issue | Fix |
|-------|-----|
| `SwinIR not found` | Run `git clone https://github.com/JingyunLiang/SwinIR.git` in the repo folder |
| `No module named 'colorizers'` | Clone the colorization repo and ensure it is on `PYTHONPATH`, or place it at `../colorization` relative to `infer.py` |
| Checkpoint download fails | Install Git LFS: `git lfs install && git lfs pull` |
| CUDA out of memory | Inference uses a single tile at a time; a GPU with ≥4 GB VRAM is sufficient |

## Training

Training is done via Jupyter notebooks:

1. **`thermal_sr_v6.ipynb`** — Full two-stage pipeline:
   - Stage 1: Fine-tune SwinIR-S on thermal 200 m → 100 m SR
   - Stage 2: Fine-tune Zhang siggraph17 on thermal → RGB colorization

2. **`Finetune_sr.ipynb`** / **`sr_finetune_sharp.py`** — Optional hard-example fine-tuning of the SR model on high-edge tiles for sharper outputs.

## Physical Constants

These values are fixed across training and inference and must not be changed:

| Constant | Value | Meaning |
|----------|-------|---------|
| `KELVIN_MIN` | 270.0 | Thermal clip lower bound |
| `KELVIN_MAX` | 330.0 | Thermal clip upper bound |
| `LR_SIZE` | 128 | SR model input size |
| `TARGET_SIZE` | 256 | SR / colorization output size |
| `RGB_MAX` | 0.25 | Landsat TOA reflectance ceiling |

## License

Model architectures (SwinIR, Zhang colorization) retain their original licenses. Training code and fine-tuned checkpoints are provided for research use.
