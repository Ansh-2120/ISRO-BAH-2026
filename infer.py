"""
inference.py
============
Local inference script for the Thermal SR + Colorization pipeline.
Matches exactly the architecture and norm functions from thermal_sr_v6.ipynb.

Usage — minimal (prediction only):
    python inference.py \
        --t200   path/to/thermal_200m.tif \
        --sr     path/to/sr_best.pth \
        --col    path/to/col_G_best.pth

Usage — with ground truth comparison:
    python inference.py \
        --t200   path/to/thermal_200m.tif \
        --t100   path/to/thermal_100m.tif \
        --rgb    path/to/rgb.tif \
        --sr     path/to/sr_best.pth \
        --col    path/to/col_G_best.pth \
        --out    path/to/output.png

Usage — batch over a folder of t200 tiles:
    python inference.py \
        --t200_dir  path/to/t200_folder/ \
        --t100_dir  path/to/t100_folder/ \
        --rgb_dir   path/to/rgb_folder/ \
        --sr        path/to/sr_best.pth \
        --col       path/to/col_G_best.pth \
        --out_dir   path/to/output_folder/

Requirements (install locally):
    pip install torch torchvision rasterio opencv-python matplotlib
    pip install scikit-image scikit-learn
    git clone https://github.com/richzhang/colorization.git
    pip install git+https://github.com/richzhang/colorization.git
    git clone https://github.com/JingyunLiang/SwinIR.git
"""
import os
import sys
import glob
import argparse
import numpy as np
import cv2
import rasterio
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from skimage.color import rgb2lab, lab2rgb
from skimage.metrics import structural_similarity as ssim_fn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Path setup — external repos must be cloned alongside this script ──
for _candidate in [
    os.path.join(SCRIPT_DIR, "colorization"),
    os.path.join(os.path.dirname(SCRIPT_DIR), "colorization"),
]:
    if os.path.isdir(_candidate):
        sys.path.insert(0, _candidate)
        break
else:
    print("colorization repo not found. Clone it alongside infer.py:")
    print("  git clone https://github.com/richzhang/colorization.git")
    sys.exit(1)

SWINIR_PATH = os.path.join(SCRIPT_DIR, "SwinIR")
if not os.path.exists(SWINIR_PATH):
    print(f"SwinIR not found at {SWINIR_PATH}")
    print("Run: git clone https://github.com/JingyunLiang/SwinIR.git")
    sys.exit(1)
sys.path.insert(0, SWINIR_PATH)
from models.network_swinir import SwinIR

# ── Physical constants (must match training exactly) ──────────
KELVIN_MIN   = 270.0
KELVIN_MAX   = 330.0
KELVIN_RANGE = KELVIN_MAX - KELVIN_MIN
TARGET_SIZE  = 256        # HR output size (256×256)
LR_SIZE      = 128        # LR input size (128×128)
RGB_MAX      = 0.25       # Landsat TOA reflectance ceiling

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Norm / Denorm (identical to notebook) ─────────────────────
def norm_thermal(arr):
    arr = np.clip(arr, KELVIN_MIN, KELVIN_MAX)
    return ((arr - KELVIN_MIN) / KELVIN_RANGE * 2.0 - 1.0).astype(np.float32)

def denorm_thermal(arr):
    return (arr + 1.0) / 2.0 * KELVIN_RANGE + KELVIN_MIN

def _lab_to_rgb_display(L_norm_np, ab_norm_np):
    """
    L_norm_np:  [1,H,W] in [-0.5, 0.5]
    ab_norm_np: [2,H,W] in [-1, 1]
    Returns:    [H,W,3] RGB in [0, 1]
    """
    L  = L_norm_np[0] * 100.0 + 50.0              # [0, 100]
    ab = ab_norm_np.transpose(1, 2, 0) * 110.0    # [H,W,2]
    lab_hwc = np.concatenate([L[:, :, None], ab], axis=2).astype(np.float64)
    return np.clip(lab2rgb(lab_hwc), 0, 1).astype(np.float32)

def thermal_to_L_norm(thermal_k):
    """Convert Kelvin array to Zhang L input [-0.5, 0.5]"""
    t_clip = np.clip(thermal_k, KELVIN_MIN, KELVIN_MAX)
    L      = (t_clip - KELVIN_MIN) / KELVIN_RANGE * 100.0   # [0, 100]
    return ((L - 50.0) / 100.0).astype(np.float32)          # [-0.5, 0.5]

# ── Metrics ───────────────────────────────────────────────────
def thermal_metrics(pred_k, target_k):
    rmse = float(np.sqrt(np.mean((pred_k - target_k) ** 2)))
    psnr = float(20 * np.log10(KELVIN_RANGE / (rmse + 1e-8)))
    ssim = float(ssim_fn(target_k, pred_k, data_range=KELVIN_RANGE))
    return rmse, psnr, ssim

def rgb_metrics(pred_rgb, gt_rgb):
    mse  = float(np.mean((pred_rgb - gt_rgb) ** 2))
    psnr = float(20 * np.log10(1.0 / (np.sqrt(mse) + 1e-8)))
    ssim = float(ssim_fn(gt_rgb, pred_rgb, data_range=1.0, channel_axis=2))
    return psnr, ssim

def edge_strength(arr_k):
    """Edge strength on a Kelvin array [H,W]"""
    u = cv2.normalize(arr_k, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    gx = cv2.Sobel(u, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(u, cv2.CV_64F, 0, 1)
    return float(np.mean(np.sqrt(gx ** 2 + gy ** 2)))

# ── Model builders (identical to notebook) ───────────────────
def build_swinir():
    return SwinIR(
        upscale=2, in_chans=1, img_size=128, window_size=8,
        img_range=1.0, depths=[6, 6, 6, 6], embed_dim=60,
        num_heads=[6, 6, 6, 6], mlp_ratio=2,
        upsampler="pixelshuffle", resi_connection="1conv"
    )

def load_sr_model(ckpt_path):
    print(f"Loading SR model from: {ckpt_path}")
    model = build_swinir().to(DEVICE)
    sd = torch.load(ckpt_path, map_location=DEVICE)
    # Handle various checkpoint formats
    for k in ["params_ema", "params", "state_dict"]:
        if k in sd:
            sd = sd[k]
            break
    model.load_state_dict(sd, strict=False)
    model.eval()
    print(f"SR model loaded. Params: {sum(p.numel() for p in model.parameters()):,}")
    return model

def build_zhang_model():
    from colorizers import siggraph17
    model = siggraph17(pretrained=False).to(DEVICE)
    hub_dir = torch.hub.get_dir()
    ckpt = os.path.join(hub_dir, "checkpoints", "siggraph17-df00044c.pth")
    if not os.path.exists(ckpt):
        print("Downloading siggraph17 pretrained weights...")
        torch.hub.download_url_to_file(
            "https://github.com/richzhang/colorization/raw/master/weights/siggraph17-df00044c.pth",
            ckpt,
        )
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    return model

def load_col_model(ckpt_path):
    print(f"Loading colorizer from: {ckpt_path}")
    model = build_zhang_model()
    sd = torch.load(ckpt_path, map_location=DEVICE)
    for k in ["params_ema", "params", "state_dict"]:
        if k in sd:
            sd = sd[k]
            break
    model.load_state_dict(sd, strict=False)
    model.eval()
    print(f"Colorizer loaded. Params: {sum(p.numel() for p in model.parameters()):,}")
    return model

# ── Core inference function ───────────────────────────────────
def run_inference(t200_path, sr_model, col_model,
                  t100_path=None, rgb_path=None, save_path=None,
                  verbose=True):
    """
    Run full pipeline on one tile.

    Args:
        t200_path:  path to thermal 200m .tif (LR input)
        sr_model:   loaded SwinIR model (already on DEVICE, eval mode)
        col_model:  loaded Zhang model (already on DEVICE, eval mode)
        t100_path:  optional path to thermal 100m .tif (GT for comparison)
        rgb_path:   optional path to RGB .tif (GT for comparison)
        save_path:  optional path to save output figure .png
        verbose:    print metrics to console

    Returns:
        dict with keys:
            sr_k        [H,W] float32 SR thermal in Kelvin
            col_rgb     [H,W,3] float32 colorized RGB in [0,1]
            bicubic_k   [H,W] float32 bicubic upsampled thermal in Kelvin
            gt_t100_k   [H,W] float32 GT thermal in Kelvin (or None)
            gt_rgb      [H,W,3] float32 GT RGB in [0,1] (or None)
            metrics     dict of computed metrics (or empty dict)
    """
    # ── Read and prep LR input ────────────────────────────────
    with rasterio.open(t200_path) as f:
        t200_raw = f.read(1).astype(np.float32)

    # Normalise and resize to model input size
    t200_norm = norm_thermal(t200_raw)
    t_in = torch.from_numpy(t200_norm).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    t_in = F.interpolate(t_in, size=(LR_SIZE, LR_SIZE),
                         mode="bicubic", align_corners=False)

    # Bicubic reference (upsample directly to output size)
    bic_tensor = F.interpolate(t_in, size=(TARGET_SIZE, TARGET_SIZE),
                               mode="bicubic", align_corners=False)
    bicubic_k  = denorm_thermal(bic_tensor.squeeze().numpy())

    # ── Stage 1: SwinIR SR ───────────────────────────────────
    with torch.no_grad():
        sr_out  = sr_model(t_in.to(DEVICE))
        sr_norm = sr_out.cpu().squeeze().numpy()   # [H,W] normalised [-1,1]
    sr_k = denorm_thermal(sr_norm)                 # [H,W] Kelvin

    # ── TLB-A: Thermal → LAB L channel ──────────────────────
    L_norm = thermal_to_L_norm(sr_k)              # [H,W] in [-0.5, 0.5]
    L_t    = torch.from_numpy(L_norm).unsqueeze(0).unsqueeze(0).to(DEVICE)  # [1,1,H,W]

    # ── Stage 2: Zhang colorizer ─────────────────────────────
    with torch.no_grad():
        pred_ab = col_model(L_t).cpu().squeeze(0).numpy()   # [2,H,W] in [-1,1]

    # ── LRD-A: LAB → RGB ─────────────────────────────────────
    col_rgb = _lab_to_rgb_display(L_norm[None], pred_ab)    # [H,W,3] in [0,1]

    # ── Ground truth loading ──────────────────────────────────
    gt_t100_k = None
    gt_rgb    = None
    metrics   = {}

    if t100_path:
        with rasterio.open(t100_path) as f:
            gt_raw = f.read(1).astype(np.float32)
        # Resize GT to match output size for fair comparison
        gt_t100_k = cv2.resize(gt_raw, (TARGET_SIZE, TARGET_SIZE),
                               interpolation=cv2.INTER_AREA)
        sr_rmse, sr_psnr, sr_ssim = thermal_metrics(sr_k, gt_t100_k)
        bc_rmse, bc_psnr, bc_ssim = thermal_metrics(bicubic_k, gt_t100_k)
        metrics["sr_rmse"]   = sr_rmse
        metrics["sr_psnr"]   = sr_psnr
        metrics["sr_ssim"]   = sr_ssim
        metrics["bic_rmse"]  = bc_rmse
        metrics["bic_psnr"]  = bc_psnr
        metrics["sr_edge"]   = edge_strength(sr_k)
        metrics["gt_edge"]   = edge_strength(gt_t100_k)
        metrics["bic_edge"]  = edge_strength(bicubic_k)
        if verbose:
            print(f"\n── SR Metrics ──────────────────────────")
            print(f"  Bicubic  RMSE={bc_rmse:.3f}K  PSNR={bc_psnr:.1f}dB  SSIM={bc_ssim:.4f}")
            print(f"  SR       RMSE={sr_rmse:.3f}K  PSNR={sr_psnr:.1f}dB  SSIM={sr_ssim:.4f}")
            print(f"  Edge     SR={metrics['sr_edge']:.0f}  GT={metrics['gt_edge']:.0f}  Bic={metrics['bic_edge']:.0f}")

    if rgb_path:
        with rasterio.open(rgb_path) as f:
            gt_raw_rgb = f.read().astype(np.float32)   # [3,H,W]
        # Resize to match output size
        gt_raw_rgb = np.stack([
            cv2.resize(gt_raw_rgb[b], (TARGET_SIZE, TARGET_SIZE),
                       interpolation=cv2.INTER_AREA)
            for b in range(3)
        ])
        # Convert GT RGB to LAB ab then back using same L proxy
        # This ensures GT and prediction use the same L channel (no cheat)
        gt_rgb_01 = np.clip(gt_raw_rgb / RGB_MAX, 0, 1).transpose(1, 2, 0)
        gt_lab    = rgb2lab(gt_rgb_01).astype(np.float32)
        gt_ab     = (gt_lab[:, :, 1:] / 110.0).transpose(2, 0, 1)   # [2,H,W]
        gt_rgb    = _lab_to_rgb_display(L_norm[None], gt_ab)         # [H,W,3]
        col_psnr, col_ssim = rgb_metrics(col_rgb, gt_rgb)
        metrics["col_psnr"] = col_psnr
        metrics["col_ssim"] = col_ssim
        if verbose:
            print(f"\n── Colorization Metrics ────────────────")
            print(f"  PSNR={col_psnr:.2f}dB  SSIM={col_ssim:.4f}")

    # ── Build figure ──────────────────────────────────────────
    has_gt_t = gt_t100_k is not None
    has_gt_r = gt_rgb    is not None

    # Determine panel layout
    panels, titles, cmaps = [], [], []

    # Column 1: LR input (bicubic upsampled for display)
    bic_title = "Input (bicubic)"
    if has_gt_t:
        bic_title += f"\nRMSE={metrics['bic_rmse']:.3f}K"
    panels.append(bicubic_k); titles.append(bic_title); cmaps.append("inferno")

    # Column 2: SR output
    sr_title = "SR output"
    if has_gt_t:
        sr_title += (f"\nRMSE={metrics['sr_rmse']:.3f}K"
                     f"  PSNR={metrics['sr_psnr']:.1f}dB"
                     f"\nEdge {metrics['sr_edge']:.0f}/{metrics['gt_edge']:.0f}")
    panels.append(sr_k); titles.append(sr_title); cmaps.append("inferno")

    # Column 3: GT thermal (if available)
    if has_gt_t:
        panels.append(gt_t100_k)
        titles.append("GT thermal 100m")
        cmaps.append("inferno")

    # Column 4: Colorized RGB
    col_title = "Colorized RGB"
    if has_gt_r:
        col_title += f"\nPSNR={metrics['col_psnr']:.2f}dB  SSIM={metrics['col_ssim']:.4f}"
    panels.append(col_rgb); titles.append(col_title); cmaps.append(None)

    # Column 5: GT RGB (if available)
    if has_gt_r:
        panels.append(gt_rgb)
        titles.append("GT RGB")
        cmaps.append(None)

    n_panels = len(panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]

    for ax, arr, title, cmap in zip(axes, panels, titles, cmaps):
        if arr.ndim == 2:
            ax.imshow(arr, cmap=cmap)
        else:
            ax.imshow(np.clip(arr, 0, 1))
        ax.set_title(title, fontsize=8)
        ax.axis("off")

    plt.suptitle(
        f"Thermal SR + Colorization Pipeline\n"
        f"t200 → SwinIR-S → Zhang siggraph17 → RGB\n"
        f"{os.path.basename(t200_path)}",
        fontsize=9
    )
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        if verbose:
            print(f"\nSaved: {save_path}")

    plt.show()

    return {
        "sr_k":       sr_k,
        "col_rgb":    col_rgb,
        "bicubic_k":  bicubic_k,
        "gt_t100_k":  gt_t100_k,
        "gt_rgb":     gt_rgb,
        "metrics":    metrics,
    }

# ── Batch inference ───────────────────────────────────────────
def run_batch(t200_dir, sr_model, col_model,
              t100_dir=None, rgb_dir=None, out_dir="./inference_outputs"):
    """
    Run inference on all .tif files in t200_dir.
    Matches filenames across t200/t100/rgb folders.
    """
    os.makedirs(out_dir, exist_ok=True)
    t200_files = sorted(glob.glob(os.path.join(t200_dir, "*.tif")))
    if not t200_files:
        print(f"No .tif files found in {t200_dir}")
        return

    print(f"Found {len(t200_files)} files. Running batch inference...")
    all_metrics = []

    for i, t200_path in enumerate(t200_files):
        fname = os.path.basename(t200_path)
        print(f"\n[{i+1}/{len(t200_files)}] {fname}")

        t100_path = os.path.join(t100_dir, fname) if t100_dir else None
        rgb_path  = os.path.join(rgb_dir,  fname) if rgb_dir  else None

        if t100_path and not os.path.exists(t100_path):
            print(f"  t100 not found, skipping GT comparison: {t100_path}")
            t100_path = None
        if rgb_path and not os.path.exists(rgb_path):
            print(f"  rgb not found, skipping GT comparison: {rgb_path}")
            rgb_path = None

        save_path = os.path.join(out_dir, fname.replace(".tif", "_result.png"))

        result = run_inference(
            t200_path, sr_model, col_model,
            t100_path=t100_path,
            rgb_path=rgb_path,
            save_path=save_path,
            verbose=True
        )
        if result["metrics"]:
            all_metrics.append({"file": fname, **result["metrics"]})

    # Summary
    if all_metrics:
        print("\n" + "=" * 60)
        print("BATCH SUMMARY")
        print("=" * 60)
        keys = [k for k in all_metrics[0] if k != "file"]
        for k in keys:
            vals = [m[k] for m in all_metrics if k in m]
            print(f"  {k:20s}  mean={np.mean(vals):.4f}  "
                  f"min={np.min(vals):.4f}  max={np.max(vals):.4f}")

    return all_metrics

# ── CLI ───────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Thermal SR + Colorization inference script"
    )
    # Single file mode
    parser.add_argument("--t200",    type=str, default=None,
                        help="Path to input thermal 200m .tif")
    parser.add_argument("--t100",    type=str, default=None,
                        help="Path to GT thermal 100m .tif (optional)")
    parser.add_argument("--rgb",     type=str, default=None,
                        help="Path to GT RGB .tif (optional)")
    parser.add_argument("--out",     type=str, default=None,
                        help="Path to save output figure .png")

    # Batch mode
    parser.add_argument("--t200_dir", type=str, default=None,
                        help="Directory of thermal 200m .tif files (batch mode)")
    parser.add_argument("--t100_dir", type=str, default=None,
                        help="Directory of GT thermal 100m .tif files (batch mode)")
    parser.add_argument("--rgb_dir",  type=str, default=None,
                        help="Directory of GT RGB .tif files (batch mode)")
    parser.add_argument("--out_dir",  type=str, default="./inference_outputs",
                        help="Output directory for batch results")

    # Model checkpoints
    parser.add_argument("--sr",  type=str, required=True,
                        help="Path to sr_best.pth checkpoint")
    parser.add_argument("--col", type=str, required=True,
                        help="Path to col_G_best.pth checkpoint")

    args = parser.parse_args()

    # Validate
    if args.t200 is None and args.t200_dir is None:
        parser.error("Provide either --t200 (single) or --t200_dir (batch)")

    print(f"Device: {DEVICE}")
    print(f"SR checkpoint:  {args.sr}")
    print(f"Col checkpoint: {args.col}")

    # Load models once
    sr_model  = load_sr_model(args.sr)
    col_model = load_col_model(args.col)

    if args.t200_dir:
        run_batch(
            t200_dir=args.t200_dir,
            sr_model=sr_model,
            col_model=col_model,
            t100_dir=args.t100_dir,
            rgb_dir=args.rgb_dir,
            out_dir=args.out_dir,
        )
    else:
        run_inference(
            t200_path=args.t200,
            sr_model=sr_model,
            col_model=col_model,
            t100_path=args.t100,
            rgb_path=args.rgb,
            save_path=args.out,
            verbose=True,
        )

if __name__ == "__main__":
    main()