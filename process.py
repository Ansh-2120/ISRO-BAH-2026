import os
import re
import glob
import csv
import json
import random
import numpy as np
import rasterio
import cv2
from scipy.ndimage import gaussian_filter

# =========================================================================
# CONFIG
# =========================================================================
ROOT_DIR   = r"D:\ISRO\DATA"
OUTPUT_DIR = r"D:\ISRO\DATA_processed"

TILE_SIZE      = 256
SR_FACTOR_100M = 3.3     # native 30m grid → 100m equivalent
SR_FACTOR_200M = 6.7     # native 30m grid → 200m equivalent

VAL_FRACTION = 0.2
RANDOM_SEED  = 42
EXCLUDE_SCENES = []

# Tile quality filters
MAX_NODATA_FRACTION = 0.25
MIN_STD_DEV_THERMAL = 0.4
MIN_COEFF_VAR_RGB   = 0.015
RECT_SEARCH_DOWNSAMPLE = 8

# Degradation — applied to thermal_200m INPUT ONLY
# thermal_100m target is always clean (no degradation)
DEGRADE_BLUR_SIGMA_MIN = 0.3
DEGRADE_BLUR_SIGMA_MAX = 1.2
DEGRADE_NOISE_STD_MIN  = 0.05
DEGRADE_NOISE_STD_MAX  = 0.40
DEGRADE_ANISO_PROB     = 0.3

RGB_DIRNAME          = "rgb"
THERMAL_100M_DIRNAME = "thermal_100m"     # CLEAN — SR target + colorization input
THERMAL_200M_DIRNAME = "thermal_200m"     # DEGRADED — SR input only
THERMAL_30M_DIRNAME  = "thermal_30m"  # REFERENCE ONLY — native Landsat 30m grid crop
# NOTE: thermal_30m_ref is NOT used in any training pipeline.
# Landsat B10 is acquired at ~100m and resampled to 30m by USGS — no extra
# spatial information exists in the 30m product. Saved here for visual reference only.
# =========================================================================


# ── MTL parsing ──────────────────────────────────────────────────────────
def get_mtl_path(scene_folder, scene_name):
    return os.path.join(scene_folder, f"{scene_name}_MTL.txt")

def parse_mtl(mtl_path):
    with open(mtl_path) as f:
        text = f.read()
    def find(pattern):
        m = re.search(pattern, text)
        return float(m.group(1)) if m else None
    coeffs = {}
    for b in [2, 3, 4]:
        coeffs[f"REFL_MULT_B{b}"] = find(rf"REFLECTANCE_MULT_BAND_{b} = ([\-0-9.E]+)")
        coeffs[f"REFL_ADD_B{b}"]  = find(rf"REFLECTANCE_ADD_BAND_{b} = ([\-0-9.E]+)")
    coeffs["RAD_MULT_B10"] = find(r"RADIANCE_MULT_BAND_10 = ([\-0-9.E]+)")
    coeffs["RAD_ADD_B10"]  = find(r"RADIANCE_ADD_BAND_10 = ([\-0-9.E]+)")
    coeffs["K1_B10"]       = find(r"K1_CONSTANT_BAND_10 = ([\-0-9.E]+)")
    coeffs["K2_B10"]       = find(r"K2_CONSTANT_BAND_10 = ([\-0-9.E]+)")
    missing = [k for k, v in coeffs.items() if v is None]
    if missing:
        raise ValueError(f"MTL missing: {missing}")
    return coeffs

def find_band_file(scene_folder, scene_name, band):
    matches = glob.glob(os.path.join(scene_folder, f"{scene_name}_{band}.TIF"))
    return matches[0] if matches else None


# ── Radiometric calibration ───────────────────────────────────────────────
def load_rgb_reflectance(scene_folder, scene_name, coeffs):
    """B4,B3,B2 → TOA reflectance [0,1]. HxWx3 float32. No normalisation."""
    bands = []
    for b_num in [4, 3, 2]:
        path = find_band_file(scene_folder, scene_name, f"B{b_num}")
        if path is None:
            raise FileNotFoundError(f"Band B{b_num} not found in {scene_folder}")
        with rasterio.open(path) as src:
            dn = src.read(1).astype(np.float64)
        refl = dn * coeffs[f"REFL_MULT_B{b_num}"] + coeffs[f"REFL_ADD_B{b_num}"]
        bands.append(refl)
    return np.clip(np.stack(bands, axis=-1), 0, 1).astype(np.float32)

def load_thermal_bt(scene_folder, scene_name, coeffs):
    """B10 → Brightness Temperature (Kelvin). HxW float32. No normalisation."""
    path = find_band_file(scene_folder, scene_name, "B10")
    if path is None:
        raise FileNotFoundError(f"Band B10 not found in {scene_folder}")
    with rasterio.open(path) as src:
        dn = src.read(1).astype(np.float64)
    rad  = dn * coeffs["RAD_MULT_B10"] + coeffs["RAD_ADD_B10"]
    rad  = np.clip(rad, 1e-6, None)
    bt   = coeffs["K2_B10"] / np.log((coeffs["K1_B10"] / rad) + 1.0)
    bt[dn == 0] = 0
    return bt.astype(np.float32)


# ── Valid-region cropping ─────────────────────────────────────────────────
def _largest_rect_histogram(heights):
    n = len(heights)
    stack = []
    best_area, best_left, best_right, best_h = 0, 0, 0, 0
    for i in range(n + 1):
        h, start = (heights[i] if i < n else 0), i
        while stack and stack[-1][1] >= h:
            idx, height = stack.pop()
            start = idx
            area  = height * (i - idx)
            if area > best_area:
                best_area, best_left, best_right, best_h = area, idx, i-1, height
        stack.append((start, h))
    return best_area, best_left, best_right, best_h

def find_largest_valid_rect(mask, ds=RECT_SEARCH_DOWNSAMPLE):
    rows, cols = mask.shape
    ds    = max(1, min(ds, rows, cols))
    small = cv2.resize(mask.astype(np.uint8)*255,
                       (max(1,cols//ds), max(1,rows//ds)),
                       interpolation=cv2.INTER_AREA) >= 250
    hist  = np.zeros(small.shape[1], dtype=np.int32)
    best_area, best_box = 0, None
    for r in range(small.shape[0]):
        hist = np.where(small[r], hist+1, 0)
        area, left, right, h = _largest_rect_histogram(hist)
        if area > best_area:
            best_area = area
            best_box  = (r-h+1, r, left, right)
    if best_box is None: return None
    st, sb, sl, sr = best_box
    top, bot = max(0,st*ds), min(rows,(sb+1)*ds)
    left, right = max(0,sl*ds), min(cols,(sr+1)*ds)
    box = mask[top:bot, left:right]
    while top < bot-1 and not box[0,:].all():  top+=1;  box=mask[top:bot,left:right]
    while bot > top+1 and not box[-1,:].all(): bot-=1;  box=mask[top:bot,left:right]
    while left < right-1 and not box[:,0].all(): left+=1; box=mask[top:bot,left:right]
    while right > left+1 and not box[:,-1].all(): right-=1; box=mask[top:bot,left:right]
    return top, bot-1, left, right-1

def crop_to_valid(rgb, thermal):
    mask = (np.sum(rgb, axis=-1) > 0) & (thermal > 0)
    box  = find_largest_valid_rect(mask)
    if box is None: return None, None
    t, b, l, r = box
    return rgb[t:b+1, l:r+1, :], thermal[t:b+1, l:r+1]


# ── Resolution pyramid ────────────────────────────────────────────────────
def area_downscale(img, factor):
    """Area-averaging downscale — simulates coarser sensor."""
    h, w = img.shape[:2]
    nh, nw = max(1,int(round(h/factor))), max(1,int(round(w/factor)))
    return cv2.resize(img, (nw,nh), interpolation=cv2.INTER_AREA)

def apply_degradation(tile):
    """
    Random blur + noise applied to the 200m INPUT tile only.
    NEVER called on targets (100m).
    Simulates real sensor PSF variation and noise.
    Raw Kelvin in, raw Kelvin out. No normalisation.
    """
    out   = tile.copy().astype(np.float64)
    sigma = random.uniform(DEGRADE_BLUR_SIGMA_MIN, DEGRADE_BLUR_SIGMA_MAX)
    if random.random() < DEGRADE_ANISO_PROB:
        out = gaussian_filter(out, sigma=[sigma*random.uniform(0.5,1.5),
                                          sigma*random.uniform(0.5,1.5)])
    else:
        out = gaussian_filter(out, sigma=sigma)
    out += np.random.normal(0, random.uniform(DEGRADE_NOISE_STD_MIN,
                                               DEGRADE_NOISE_STD_MAX), out.shape)
    out[tile == 0] = 0
    return out.astype(np.float32)

def build_pyramid(thermal_crop):
    """
    Build resolution pyramid from native Landsat 30m-grid thermal.

    thermal_30m  : native crop as-is — REFERENCE ONLY, not used in training.
                   Landsat B10 acquired at ~100m, resampled to 30m by USGS.
                   No extra spatial information vs thermal_100m. Visual reference only.
    thermal_100m : clean area-average downscale — SR TARGET, colorization input.
                   NO degradation. Ground truth the model must predict.
    thermal_200m : area-average downscale + degradation — SR INPUT.
                   Degradation simulates real sensor noise and PSF variability.

    Returns (thermal_30m_ref, thermal_100m_clean, thermal_200m_degraded, residual_ratio)
    """
    thermal_30m_ref     = thermal_crop.astype(np.float32)   # native — no processing
    thermal_100m_clean  = area_downscale(thermal_crop, SR_FACTOR_100M)
    residual_ratio      = SR_FACTOR_200M / SR_FACTOR_100M   # ~2.03
    thermal_200m_clean  = area_downscale(thermal_100m_clean, residual_ratio)
    thermal_200m_degrad = apply_degradation(thermal_200m_clean)
    return thermal_30m_ref, thermal_100m_clean, thermal_200m_degrad, residual_ratio


# ── Quality filtering ─────────────────────────────────────────────────────
def tile_is_good(tile, is_thermal):
    gray   = np.mean(tile, axis=-1) if tile.ndim == 3 else tile
    nodata = np.mean(gray == 0)
    if nodata > MAX_NODATA_FRACTION: return False
    valid  = gray[gray != 0]
    if valid.size == 0: return False
    if is_thermal:
        return valid.std() >= MIN_STD_DEV_THERMAL
    else:
        return valid.mean() > 1e-4 and valid.std()/valid.mean() >= MIN_COEFF_VAR_RGB


# ── Save GeoTIFF ─────────────────────────────────────────────────────────
def save_tif(path, array):
    if array.ndim == 2:
        data = array[np.newaxis]
    elif array.shape[-1] in [1,2,3,4]:
        data = np.moveaxis(array, -1, 0)
    else:
        data = array
    c, h, w = data.shape
    with rasterio.open(path, "w", driver="GTiff",
                       height=h, width=w, count=c,
                       dtype=rasterio.float32) as dst:
        dst.write(data.astype(np.float32))


# ── Global RGB stats ─────────────────────────────────────────────────────
def compute_global_rgb_stats(rgb_dir, out_path):
    """
    Compute global p2/p98 across ALL saved RGB tiles, per band.
    Save to json. Used at training time for consistent normalisation.

    Why global not per-tile:
        Per-tile percentile stretch maps every tile's content to [-1,1]
        regardless of absolute colour. So a desert tile and a forest tile
        both get 'stretched' to the same range. At denorm time, predictions
        and ground truth are in different absolute spaces → SSIM is wrong.
        Global stats fix this: every tile is transformed identically.
    """
    print("\nComputing global RGB normalisation stats...")
    tif_files = glob.glob(os.path.join(rgb_dir, "*.tif"))
    if not tif_files:
        print("  No RGB tiles found. Skipping stats computation.")
        return

    # Reservoir sample — collect 2% of pixels from each tile for efficiency
    samples = [[], [], []]
    rng = np.random.default_rng(RANDOM_SEED)
    for path in tif_files:
        with rasterio.open(path) as src:
            arr = src.read().astype(np.float32)   # (3, H, W)
        for b in range(3):
            band   = arr[b].ravel()
            valid  = band[band > 0]
            if valid.size == 0: continue
            n_samp = max(1, len(valid) // 50)
            idx    = rng.choice(len(valid), size=min(n_samp, len(valid)), replace=False)
            samples[b].append(valid[idx])

    stats = {}
    for b in range(3):
        all_vals = np.concatenate(samples[b])
        p2, p98  = float(np.percentile(all_vals, 2)), float(np.percentile(all_vals, 98))
        stats[f"band{b}"] = {"p2": p2, "p98": p98}
        print(f"  Band {b}: p2={p2:.5f}  p98={p98:.5f}")

    with open(out_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  Stats saved → {out_path}")


# ── Per-scene processing ─────────────────────────────────────────────────
def process_scene(scene_folder, rgb_dir, t30_dir, t100_dir, t200_dir):
    scene_name = os.path.basename(scene_folder)
    print(f"\nProcessing: {scene_name}")

    mtl_path = get_mtl_path(scene_folder, scene_name)
    if not os.path.exists(mtl_path):
        print("  MTL missing — skip."); return 0

    try:
        coeffs     = parse_mtl(mtl_path)
        rgb        = load_rgb_reflectance(scene_folder, scene_name, coeffs)
        thermal_bt = load_thermal_bt(scene_folder, scene_name, coeffs)
    except (FileNotFoundError, ValueError) as e:
        print(f"  Error: {e} — skip."); return 0

    rgb_crop, thermal_crop = crop_to_valid(rgb, thermal_bt)
    if rgb_crop is None:
        print("  No valid region — skip."); return 0

    t30_ref, t100_clean, t200_degrad, residual_ratio = build_pyramid(thermal_crop)
    print(f"  t30={t30_ref.shape}  t100={t100_clean.shape}  t200={t200_degrad.shape}  ratio={residual_ratio:.3f}")

    # Resample RGB to match thermal_100m pixel grid
    rgb_rs = cv2.resize(rgb_crop,
                        (t100_clean.shape[1], t100_clean.shape[0]),
                        interpolation=cv2.INTER_AREA)

    tile_size_200 = int(round(TILE_SIZE / residual_ratio))   # ~128
    h, w = t100_clean.shape
    n_saved = 0
    idx = 0

    for row in range(0, h - TILE_SIZE + 1, TILE_SIZE):
        for col in range(0, w - TILE_SIZE + 1, TILE_SIZE):

            t100_tile = t100_clean[row:row+TILE_SIZE, col:col+TILE_SIZE]
            rgb_tile  = rgb_rs[row:row+TILE_SIZE, col:col+TILE_SIZE, :]

            r200 = int(round(row / residual_ratio))
            c200 = int(round(col / residual_ratio))
            t200_tile = t200_degrad[r200:r200+tile_size_200, c200:c200+tile_size_200]

            # Shape guard
            if (t100_tile.shape != (TILE_SIZE, TILE_SIZE)
                    or rgb_tile.shape[:2] != (TILE_SIZE, TILE_SIZE)
                    or t200_tile.shape != (tile_size_200, tile_size_200)):
                idx += 1; continue

            # Quality filter
            if not tile_is_good(t100_tile, is_thermal=True): idx+=1; continue
            if not tile_is_good(rgb_tile,  is_thermal=False): idx+=1; continue

            base = f"{scene_name}_{idx:04d}"
            save_tif(os.path.join(rgb_dir,  f"{base}.tif"), rgb_tile)
            save_tif(os.path.join(t100_dir, f"{base}.tif"), t100_tile)
            save_tif(os.path.join(t200_dir, f"{base}.tif"), t200_tile)
            # 30m reference — native crop tiled at same row/col as 100m
            # REFERENCE ONLY: not matched by training pipeline, not in manifest
            r30 = int(round(row * SR_FACTOR_100M))
            c30 = int(round(col * SR_FACTOR_100M))
            t30_tile = t30_ref[r30:r30+TILE_SIZE, c30:c30+TILE_SIZE]
            if t30_tile.shape == (TILE_SIZE, TILE_SIZE):
                save_tif(os.path.join(t30_dir, f"{base}.tif"), t30_tile)

            n_saved += 1
            idx += 1

    print(f"  Saved {n_saved} tiles.")
    return n_saved


# ── Main ─────────────────────────────────────────────────────────────────
def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    scene_folders = sorted([
        os.path.join(ROOT_DIR, d) for d in os.listdir(ROOT_DIR)
        if os.path.isdir(os.path.join(ROOT_DIR, d)) and d not in EXCLUDE_SCENES
    ])
    print(f"Found {len(scene_folders)} scenes.")

    rgb_dir  = os.path.join(OUTPUT_DIR, RGB_DIRNAME)
    t100_dir = os.path.join(OUTPUT_DIR, THERMAL_100M_DIRNAME)
    t200_dir = os.path.join(OUTPUT_DIR, THERMAL_200M_DIRNAME)
    t30_dir = os.path.join(OUTPUT_DIR, THERMAL_30M_DIRNAME)
    for d in [rgb_dir, t100_dir, t200_dir, t30_dir]:
        os.makedirs(d, exist_ok=True)

    scene_counts = {}
    for folder in scene_folders:
        n = process_scene(folder, rgb_dir, t30_dir, t100_dir, t200_dir)
        scene_counts[os.path.basename(folder)] = n

    # Scene-level train/val split
    usable = [s for s, n in scene_counts.items() if n > 0]
    random.shuffle(usable)
    n_val      = max(1, int(round(len(usable) * VAL_FRACTION))) if usable else 0
    val_scenes = set(usable[:n_val])
    trn_scenes = set(usable[n_val:])

    manifest_path = os.path.join(OUTPUT_DIR, "manifest.csv")
    with open(manifest_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene_name", "split", "num_tiles"])
        for name, n in scene_counts.items():
            split = "skipped" if n==0 else ("val" if name in val_scenes else "train")
            writer.writerow([name, split, n])

    # Compute global RGB stats for consistent normalisation
    stats_path = os.path.join(OUTPUT_DIR, "rgb_norm_stats.json")
    compute_global_rgb_stats(rgb_dir, stats_path)

    total = sum(scene_counts.values())
    print(f"\n{'#'*60}")
    print(f"DONE — {total} tiles total")
    print(f"Train scenes: {len(trn_scenes)} | Val scenes: {len(val_scenes)}")
    print(f"Manifest   : {manifest_path}")
    print(f"RGB stats  : {stats_path}")
    print(f"\nFolders:")
    print(f"  thermal_30m_ref/ ← REFERENCE ONLY (native 30m grid, NOT used in training)")
    print(f"  rgb/             ← colorization target (global stats normalised at training)")
    print(f"  thermal_100m/    ← SR target (CLEAN) + colorization input")
    print(f"  thermal_200m/    ← SR input (degraded)")
    print(f"\nKey: thermal_100m has NO degradation applied.")
    print(f"     Only thermal_200m receives blur+noise to simulate coarser sensor.")
    print(f"     thermal_30m_ref is the raw Landsat 30m product for visual reference only.")
    print(f"     It is NOT in manifest.csv and NOT used by the training notebook.")

if __name__ == "__main__":
    main()