"""
sr_finetune_sharp.py
====================
Hard-example fine-tuning for SwinIR-S SR model.

Steps this script does:
  1. Mounts Kaggle dataset (same as notebook)
  2. Loads your trained sr_best.pth checkpoint
  3. Scores ALL training tiles by edge_strength of t100
  4. Prints distribution — you pick EDGE_THRESHOLD interactively
  5. Fine-tunes on sharp tiles only with lower LR + stronger degradation
  6. Saves new best checkpoint to SR_CKPT_DIR/sr_finetune_best.pth

Run on Colab A100:
  python sr_finetune_sharp.py --pth /path/to/sr_best.pth --threshold 60 --epochs 50
"""

import os, sys, glob, csv, random, math, argparse
import numpy as np
import rasterio
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau, LinearLR
import torchvision.models as tv_models
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim_fn
from tqdm import tqdm

# ── 0. Args ───────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--pth",       type=str,   required=True,  help="Path to sr_best.pth checkpoint")
parser.add_argument("--threshold", type=float, default=60.0,   help="Min edge_strength of t100 to include tile")
parser.add_argument("--epochs",    type=int,   default=50,     help="Fine-tune epochs")
parser.add_argument("--lr",        type=float, default=5e-6,   help="Fine-tune LR (lower than original)")
parser.add_argument("--batch",     type=int,   default=8,      help="Batch size")
parser.add_argument("--out_dir",   type=str,   default="/content/checkpoints_sr_ft", help="Output dir")
parser.add_argument("--samples_dir", type=str, default="/content/samples_ft")
args = parser.parse_args()

os.makedirs(args.out_dir,      exist_ok=True)
os.makedirs(args.samples_dir,  exist_ok=True)

# ── 1. Setup Kaggle + SwinIR (same as notebook) ───────────────
os.environ["KAGGLE_USERNAME"] = "anshagarwal2616"
os.environ["KAGGLE_KEY"]      = "KGAT_bd2814f3025374daabaf30bef37d35c6"

if not os.path.exists("dataset"):
    print("Downloading Kaggle dataset...")
    os.system("kaggle datasets download -d anshagarwal2616/barakiye")
    os.system("unzip -q barakiye.zip -d dataset/")
    print("Dataset ready.")
else:
    print("Dataset folder already exists, skipping download.")

if not os.path.exists("SwinIR"):
    os.system("git clone https://github.com/JingyunLiang/SwinIR.git --quiet")
sys.path.insert(0, "./SwinIR")
from models.network_swinir import SwinIR

SWINIR_PRETRAINED = "/content/001_classicalSR_DF2K_s64w8_SwinIR-S_x2.pth"
if not os.path.exists(SWINIR_PRETRAINED):
    os.system(f'wget -q "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth" -O {SWINIR_PRETRAINED}')

# ── 2. Config (mirrors notebook exactly) ─────────────────────
THERMAL_100M_DIR = "dataset/thermal_100m/thermal_100m"
THERMAL_200M_DIR = "dataset/thermal_200m/thermal_200m"
RGB_DIR          = "dataset/rgb/rgb"
MANIFEST_PATH    = "dataset/manifest.csv"

KELVIN_MIN   = 270.0
KELVIN_MAX   = 330.0
KELVIN_RANGE = KELVIN_MAX - KELVIN_MIN
TARGET_SIZE  = 256
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RANDOM_SEED  = 42

# SR Loss weights (same as notebook)
SR_LAMBDA_MAE   = 0.1
SR_LAMBDA_PERC  = 1.0
SR_LAMBDA_GRAD  = 0.5
SR_LAMBDA_SSIM  = 0.10
SR_LAMBDA_FREQ  = 0.05
SR_LAMBDA_SHARP = 0.1

FREEZE_N_RSTB  = 3
ES_PATIENCE    = 15
ES_MIN_DELTA   = 1e-4
SAVE_EVERY     = 10

random.seed(RANDOM_SEED); np.random.seed(RANDOM_SEED); torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(RANDOM_SEED)
print(f"Device: {DEVICE}")

# ── 3. Norm helpers (mirrors notebook exactly) ────────────────
def norm_thermal(arr):
    arr = np.clip(arr, KELVIN_MIN, KELVIN_MAX)
    return ((arr - KELVIN_MIN) / KELVIN_RANGE * 2.0 - 1.0).astype(np.float32)

def denorm_thermal(arr):
    return (arr + 1.0) / 2.0 * KELVIN_RANGE + KELVIN_MIN

def read_tif(path, n):
    with rasterio.open(path) as src: return src.read().astype(np.float32)[:n]

# ── 4. Metrics (mirrors notebook exactly) ────────────────────
def thermal_metrics(pred_norm, target_norm):
    pk = denorm_thermal(pred_norm); tk = denorm_thermal(target_norm)
    rmse = float(np.sqrt(np.mean((pk - tk) ** 2)))
    psnr = float(20 * np.log10(KELVIN_RANGE / (rmse + 1e-8)))
    ssim = float(ssim_fn(tk, pk, data_range=KELVIN_RANGE))
    return rmse, psnr, ssim

def edge_strength(arr_norm):
    k = denorm_thermal(arr_norm) if arr_norm.ndim == 2 else arr_norm
    u = cv2.normalize(k, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return float(np.mean(np.sqrt(
        cv2.Sobel(u, cv2.CV_64F, 1, 0) ** 2 +
        cv2.Sobel(u, cv2.CV_64F, 0, 1) ** 2
    )))

# ── 5. Triplet building (mirrors notebook exactly) ────────────
def build_triplets(t200_dir, t100_dir, rgb_dir):
    import re
    f200 = {os.path.basename(p): p for p in glob.glob(os.path.join(t200_dir, "*.tif"))}
    f100 = {os.path.basename(p): p for p in glob.glob(os.path.join(t100_dir, "*.tif"))}
    frgb = {os.path.basename(p): p for p in glob.glob(os.path.join(rgb_dir,  "*.tif"))}
    common   = set(f200) & set(f100) & set(frgb)
    triplets = sorted([(f200[n], f100[n], frgb[n]) for n in common])
    print(f"t200:{len(f200)} | t100:{len(f100)} | rgb:{len(frgb)} | matched:{len(triplets)}")
    if not triplets: raise RuntimeError("No matched triplets found.")
    return triplets

def scene_split(triplets, manifest_path):
    import re
    def scene_of(path): return re.sub(r"_\d{4}\.tif$", "", os.path.basename(path))
    if os.path.exists(manifest_path):
        train_s, val_s = set(), set()
        with open(manifest_path) as f:
            for row in csv.DictReader(f):
                if row["split"] == "train": train_s.add(row["scene_name"])
                elif row["split"] == "val":   val_s.add(row["scene_name"])
        train = [t for t in triplets if scene_of(t[0]) in train_s]
        val   = [t for t in triplets if scene_of(t[0]) in val_s]
        rest  = [t for t in triplets if scene_of(t[0]) not in train_s | val_s]
        if rest: print(f"  {len(rest)} unassigned -> train"); train += rest
    else:
        print("No manifest -- 80/20 scene split")
        scenes = sorted(set(scene_of(t[0]) for t in triplets))
        random.shuffle(scenes)
        val_s = set(scenes[:max(1, int(len(scenes) * 0.2))])
        train = [t for t in triplets if scene_of(t[0]) not in val_s]
        val   = [t for t in triplets if scene_of(t[0]) in val_s]
    print(f"Train: {len(train)} | Val: {len(val)}")
    return train, val

all_triplets                 = build_triplets(THERMAL_200M_DIR, THERMAL_100M_DIR, RGB_DIR)
train_triplets, val_triplets = scene_split(all_triplets, MANIFEST_PATH)

# ── 6. Score ALL training tiles by edge strength ─────────────
print("\nScoring training tiles by edge strength of t100...")
print("(This reads every tile once — takes ~2-3 minutes for 3000 tiles)\n")

scores = []
for idx, (p200, p100, _) in enumerate(tqdm(train_triplets, desc="Scoring")):
    t100 = read_tif(p100, 1)[0]
    es   = edge_strength(t100)
    scores.append((es, idx))

scores_only = [s for s, _ in scores]
print(f"\nEdge strength distribution across {len(scores)} training tiles:")
for pct in [10, 25, 50, 75, 90, 95]:
    print(f"  p{pct:2d}: {np.percentile(scores_only, pct):.1f}")
print(f"  min: {min(scores_only):.1f}  max: {max(scores_only):.1f}  mean: {np.mean(scores_only):.1f}")

# Count surviving tiles at different thresholds
for thresh in [40, 50, 60, 70, 80]:
    n = sum(1 for s in scores_only if s >= thresh)
    print(f"  threshold={thresh}: {n} tiles ({100*n/len(scores_only):.1f}%)")

# Filter by user-supplied threshold
sharp_triplets = [train_triplets[idx] for es, idx in scores if es >= args.threshold]
print(f"\nUsing threshold={args.threshold}: {len(sharp_triplets)} sharp tiles selected")
if len(sharp_triplets) < 50:
    print("WARNING: fewer than 50 tiles — lower threshold or check data")
    sys.exit(1)

# ── 7. SharpSRDataset — same as SRDataset + stronger degradation
class SharpSRDataset(Dataset):
    """
    Same as notebook SRDataset but with stronger input degradation:
    - Gaussian blur sigma: 1.5-3.0 (was 0.5-1.5)
    - Noise std: 0.5-1.5K (was ~0.3K)
    - Real downscale-upsample to destroy high frequencies properly
    """
    def __init__(self, triplets, augment=True, lr_patch_size=128, scale=2):
        self.triplets      = triplets
        self.augment       = augment
        self.lr_patch_size = lr_patch_size
        self.scale         = scale
        self.hr_patch_size = lr_patch_size * scale

    def __len__(self): return len(self.triplets)

    def __getitem__(self, idx):
        p200, p100, _ = self.triplets[idx]
        t200 = read_tif(p200, 1)[0]
        t100 = read_tif(p100, 1)[0]

        h_lr, w_lr = t200.shape

        # Synchronized crop
        if h_lr <= self.lr_patch_size or w_lr <= self.lr_patch_size:
            top, left = 0, 0
        else:
            top  = random.randint(0, h_lr - self.lr_patch_size)
            left = random.randint(0, w_lr - self.lr_patch_size)

        t200_crop = t200[top : top + self.lr_patch_size,  left : left + self.lr_patch_size]
        hr_top, hr_left = top * self.scale, left * self.scale
        t100_crop = t100[hr_top : hr_top + self.hr_patch_size, hr_left : hr_left + self.hr_patch_size]

        # Pad if needed
        if t200_crop.shape != (self.lr_patch_size, self.lr_patch_size):
            t200_crop = np.pad(t200_crop, ((0, self.lr_patch_size - t200_crop.shape[0]),
                                            (0, self.lr_patch_size - t200_crop.shape[1])), mode='edge')
        if t100_crop.shape != (self.hr_patch_size, self.hr_patch_size):
            t100_crop = np.pad(t100_crop, ((0, self.hr_patch_size - t100_crop.shape[0]),
                                            (0, self.hr_patch_size - t100_crop.shape[1])), mode='edge')

        # Augmentations
        if self.augment:
            if random.random() > 0.5:
                t200_crop = np.fliplr(t200_crop).copy(); t100_crop = np.fliplr(t100_crop).copy()
            if random.random() > 0.5:
                t200_crop = np.flipud(t200_crop).copy(); t100_crop = np.flipud(t100_crop).copy()
            k = random.randint(0, 3)
            if k:
                t200_crop = np.rot90(t200_crop, k).copy(); t100_crop = np.rot90(t100_crop, k).copy()

            # Brightness shift (same as original)
            sh = random.uniform(-1.5, 1.5)
            t200_crop += sh; t100_crop += sh

        # ── STRONGER DEGRADATION on t200 only ─────────────────
        # Step 1: Real downscale → upsample (destroys HF properly)
        h64 = max(16, self.lr_patch_size // 2)
        t200_small = cv2.resize(t200_crop, (h64, h64), interpolation=cv2.INTER_AREA)
        t200_crop  = cv2.resize(t200_small, (self.lr_patch_size, self.lr_patch_size),
                                interpolation=cv2.INTER_CUBIC)

        # Step 2: Stronger Gaussian blur (was 0.3-0.7, now 1.5-3.0)
        sigma = random.uniform(1.5, 3.0)
        ksize = int(sigma * 6) | 1   # nearest odd number
        t200_crop = cv2.GaussianBlur(t200_crop, (ksize, ksize), sigma)

        # Step 3: Stronger noise (was 0.3K, now 0.5-1.5K)
        noise_std = random.uniform(0.5, 1.5)
        t200_crop = t200_crop + np.random.normal(0, noise_std, t200_crop.shape).astype(np.float32)

        # Step 4: Quantization (simulate sensor digitization)
        t200_crop = np.round(t200_crop * 5) / 5.0   # 0.2K steps

        # Normalize
        t200n = torch.from_numpy(norm_thermal(t200_crop)).unsqueeze(0)   # [1,128,128]
        t100n = torch.from_numpy(norm_thermal(t100_crop)).unsqueeze(0)   # [1,256,256]
        bic   = F.interpolate(t200n.unsqueeze(0),
                              size=(self.hr_patch_size, self.hr_patch_size),
                              mode="bicubic", align_corners=False).squeeze(0)
        return t200n, t100n, bic

# Val dataset — no extra degradation (same as original val)
class SRDataset(Dataset):
    def __init__(self, triplets, augment=False, lr_patch_size=128, scale=2):
        self.triplets = triplets; self.augment = augment
        self.lr_patch_size = lr_patch_size; self.scale = scale
        self.hr_patch_size = lr_patch_size * scale
    def __len__(self): return len(self.triplets)
    def __getitem__(self, idx):
        p200, p100, _ = self.triplets[idx]
        t200 = read_tif(p200, 1)[0]; t100 = read_tif(p100, 1)[0]
        h_lr, w_lr = t200.shape
        if h_lr <= self.lr_patch_size or w_lr <= self.lr_patch_size: top, left = 0, 0
        else:
            top  = random.randint(0, h_lr - self.lr_patch_size)
            left = random.randint(0, w_lr - self.lr_patch_size)
        t200_crop = t200[top:top+self.lr_patch_size, left:left+self.lr_patch_size]
        hr_top, hr_left = top*self.scale, left*self.scale
        t100_crop = t100[hr_top:hr_top+self.hr_patch_size, hr_left:hr_left+self.hr_patch_size]
        if t200_crop.shape != (self.lr_patch_size, self.lr_patch_size):
            t200_crop = np.pad(t200_crop, ((0,self.lr_patch_size-t200_crop.shape[0]),(0,self.lr_patch_size-t200_crop.shape[1])), mode='edge')
        if t100_crop.shape != (self.hr_patch_size, self.hr_patch_size):
            t100_crop = np.pad(t100_crop, ((0,self.hr_patch_size-t100_crop.shape[0]),(0,self.hr_patch_size-t100_crop.shape[1])), mode='edge')
        t200n = torch.from_numpy(norm_thermal(t200_crop)).unsqueeze(0)
        t100n = torch.from_numpy(norm_thermal(t100_crop)).unsqueeze(0)
        bic   = F.interpolate(t200n.unsqueeze(0), size=(self.hr_patch_size,self.hr_patch_size),
                              mode="bicubic", align_corners=False).squeeze(0)
        return t200n, t100n, bic

# ── 8. Losses (mirrors notebook exactly) ─────────────────────
class GradientLoss(nn.Module):
    def __init__(self):
        super().__init__()
        sx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32)
        sy = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32)
        self.register_buffer("kx", sx.view(1,1,3,3))
        self.register_buffer("ky", sy.view(1,1,3,3))
    def _g(self, x):
        return torch.sqrt(F.conv2d(x,self.kx,padding=1)**2 + F.conv2d(x,self.ky,padding=1)**2 + 1e-8)
    def forward(self, p, t): return F.l1_loss(self._g(p), self._g(t))

class SSIMLoss(nn.Module):
    def __init__(self, win=11):
        super().__init__()
        c = torch.arange(win, dtype=torch.float32) - win//2
        g = torch.exp(-(c**2)/(2*1.5**2)); g /= g.sum()
        self.register_buffer("w", g.outer(g).unsqueeze(0).unsqueeze(0))
        self.C1 = (0.01*2)**2; self.C2 = (0.03*2)**2; self.pad = win//2
    def forward(self, p, t):
        w = self.w
        m1 = F.conv2d(p, w, padding=self.pad, groups=p.shape[1])
        m2 = F.conv2d(t, w, padding=self.pad, groups=t.shape[1])
        s1 = F.conv2d(p*p, w, padding=self.pad, groups=p.shape[1]) - m1**2
        s2 = F.conv2d(t*t, w, padding=self.pad, groups=t.shape[1]) - m2**2
        s12= F.conv2d(p*t, w, padding=self.pad, groups=p.shape[1]) - m1*m2
        return 1.0 - ((2*m1*m2+self.C1)*(2*s12+self.C2)/((m1**2+m2**2+self.C1)*(s1+s2+self.C2))).mean()

class FrequencyLoss(nn.Module):
    def forward(self, p, t):
        return F.l1_loss(torch.abs(torch.fft.rfft2(p, norm="ortho")),
                         torch.abs(torch.fft.rfft2(t, norm="ortho")))

class LaplacianSharpnessLoss(nn.Module):
    def __init__(self):
        super().__init__()
        k = torch.tensor([[-1,-1,-1],[-1,8,-1],[-1,-1,-1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        self.register_buffer('kernel', k)
    def forward(self, p, t):
        kp = self.kernel.expand(p.size(1), 1, 3, 3)
        kt = self.kernel.expand(t.size(1), 1, 3, 3)
        return F.l1_loss(torch.abs(F.conv2d(p, kp, padding=1, groups=p.size(1))),
                         torch.abs(F.conv2d(t, kt, padding=1, groups=t.size(1))))

class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        import ssl; _o = ssl._create_default_https_context
        ssl._create_default_https_context = ssl._create_unverified_context
        try: vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.IMAGENET1K_V1)
        finally: ssl._create_default_https_context = _o
        self.feat = nn.Sequential(*list(vgg.features)[:17]).eval()
        for p in self.feat.parameters(): p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485,0.456,0.406]).view(1,3,1,1))
        self.register_buffer("std",  torch.tensor([0.229,0.224,0.225]).view(1,3,1,1))
    def forward(self, p, t):
        if p.size(1) == 1: p = p.repeat(1,3,1,1); t = t.repeat(1,3,1,1)
        def prep(x): return (((x+1)/2) - self.mean) / self.std
        return F.l1_loss(self.feat(prep(p)), self.feat(prep(t)))

class SRLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mae   = nn.L1Loss();            self.grad  = GradientLoss()
        self.ssim  = SSIMLoss();             self.freq  = FrequencyLoss()
        self.sharp = LaplacianSharpnessLoss(); self.perc  = PerceptualLoss()
    def forward(self, p, t):
        lm  = self.mae(p, t);   lg  = self.grad(p, t);   ls  = self.ssim(p, t)
        lf  = self.freq(p, t);  lsh = self.sharp(p, t);  lp  = self.perc(p, t)
        total = (SR_LAMBDA_MAE*lm) + (SR_LAMBDA_GRAD*lg) + (SR_LAMBDA_SSIM*ls) + \
                (SR_LAMBDA_FREQ*lf) + (SR_LAMBDA_SHARP*lsh) + (SR_LAMBDA_PERC*lp)
        return total, lm, lg, ls, lf, lsh, lp

# ── 9. Model builders (mirrors notebook exactly) ─────────────
def build_swinir():
    return SwinIR(upscale=2, in_chans=1, img_size=128, window_size=8,
                  img_range=1.0, depths=[6,6,6,6], embed_dim=60,
                  num_heads=[6,6,6,6], mlp_ratio=2,
                  upsampler="pixelshuffle", resi_connection="1conv")

def load_checkpoint(model, ckpt_path):
    sd = torch.load(ckpt_path, map_location="cpu")
    for k in ["params_ema", "params", "state_dict"]:
        if k in sd: sd = sd[k]; break
    model.load_state_dict(sd, strict=False)
    print(f"Loaded checkpoint: {ckpt_path}")
    return model

def freeze_rstb(model, n):
    for i, layer in enumerate(model.layers):
        if i < n:
            for p in layer.parameters(): p.requires_grad = False
    fr  = sum(1 for p in model.parameters() if not p.requires_grad)
    tot = sum(1 for p in model.parameters())
    print(f"Frozen first {n}/{len(model.layers)} RSTB blocks ({fr}/{tot} tensors frozen)")

def get_sr_param_groups(model):
    finetune, head = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        if any(x in name for x in ["upsample", "conv_last", "conv_after_body"]): head.append(p)
        else: finetune.append(p)
    return finetune, head

# ── 10. Visualisation ─────────────────────────────────────────
class EarlyStopper:
    def __init__(self, patience=ES_PATIENCE, min_delta=ES_MIN_DELTA):
        self.patience = patience; self.min_delta = min_delta
        self.best = float("inf"); self.counter = 0; self.best_epoch = 0
    def step(self, val_rmse, epoch):
        if val_rmse < self.best - self.min_delta:
            self.best = val_rmse; self.counter = 0; self.best_epoch = epoch
        else:
            self.counter += 1
        return self.counter >= self.patience
    def status(self): return f"ES {self.counter}/{self.patience} best={self.best:.4f}K@ep{self.best_epoch}"

def save_samples(model, dataset, epoch, n=3, out_dir=args.samples_dir):
    model.eval()
    idxs = random.sample(range(len(dataset)), min(n, len(dataset)))
    fig, axes = plt.subplots(n, 4, figsize=(16, 4*n))
    if n == 1: axes = axes.reshape(1, -1)
    with torch.no_grad():
        for row, idx in enumerate(idxs):
            inp, tgt, bic = dataset[idx]
            pred = model(inp.unsqueeze(0).to(DEVICE)).cpu().squeeze().numpy()
            bn   = bic.squeeze().numpy(); tn = tgt.squeeze().numpy()
            rs, ps, _ = thermal_metrics(pred, tn); rb, pb, _ = thermal_metrics(bn, tn)
            ep = edge_strength(denorm_thermal(pred)); et = edge_strength(denorm_thermal(tn))
            for col, (arr, title) in enumerate([
                (denorm_thermal(bn),   f"Input\nRMSE={rb:.3f}K"),
                (denorm_thermal(bn),   f"Bicubic\nPSNR={pb:.1f}dB"),
                (denorm_thermal(pred), f"SR\nRMSE={rs:.3f}K PSNR={ps:.1f}dB\nEdge:{ep:.0f}/{et:.0f}"),
                (denorm_thermal(tn),   "GT")]):
                axes[row, col].imshow(arr, cmap="inferno")
                axes[row, col].set_title(title, fontsize=8); axes[row, col].axis("off")
    plt.suptitle(f"SR Finetune Epoch {epoch}"); plt.tight_layout()
    p = os.path.join(out_dir, f"sr_ft_ep{epoch:03d}.png")
    plt.savefig(p, dpi=100, bbox_inches="tight"); plt.close(); model.train()
    print(f"  Saved samples: {p}")

# ── 11. Fine-tune loop ────────────────────────────────────────
def finetune():
    print("=" * 60)
    print("SR Hard-Example Fine-Tuning")
    print(f"  Sharp tiles: {len(sharp_triplets)} (threshold={args.threshold})")
    print(f"  Epochs: {args.epochs}  LR: {args.lr}  Batch: {args.batch}")
    print("=" * 60)

    train_ds = SharpSRDataset(sharp_triplets, augment=True)
    val_ds   = SRDataset(val_triplets,        augment=False)
    train_dl = DataLoader(train_ds, args.batch, shuffle=True,  num_workers=4,
                          pin_memory=True, persistent_workers=True)
    val_dl   = DataLoader(val_ds,   args.batch, shuffle=False, num_workers=4,
                          pin_memory=True, persistent_workers=True)

    # Load model from checkpoint
    model = build_swinir().to(DEVICE)
    model = load_checkpoint(model, args.pth)

    # Keep freeze same as original training — fine-tune only unfrozen layers
    freeze_rstb(model, FREEZE_N_RSTB)
    finetune_p, head_p = get_sr_param_groups(model)
    optimizer = Adam([
        {"params": finetune_p, "lr": args.lr},
        {"params": head_p,     "lr": args.lr * 10}   # head stays 10x higher
    ])
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=8, factor=0.5, min_lr=1e-8)
    criterion = SRLoss().to(DEVICE)
    stopper   = EarlyStopper(patience=ES_PATIENCE)

    # Bicubic baseline on val
    print("Computing bicubic baseline on val set...")
    bic_rmses = []
    for inp, tgt, bic in val_dl:
        for i in range(bic.shape[0]):
            r, _, _ = thermal_metrics(bic[i,0].numpy(), tgt[i,0].numpy()); bic_rmses.append(r)
    bic_rmse = float(np.mean(bic_rmses))
    print(f"Bicubic baseline RMSE: {bic_rmse:.3f}K\n")

    best_rmse = float("inf")
    history = {"train_loss": [], "val_rmse": [], "val_psnr": [], "val_ssim": [],
               "edge_pred": [], "edge_tgt": [], "bicubic_rmse": bic_rmse}

    for epoch in range(1, args.epochs + 1):
        model.train()
        tl = []
        for inp, tgt, _ in tqdm(train_dl, desc=f"FT {epoch}/{args.epochs}", leave=False):
            inp, tgt = inp.to(DEVICE), tgt.to(DEVICE)
            pred = model(inp)
            total, lm, lg, ls, lf, lsh, lp = criterion(pred, tgt)
            optimizer.zero_grad(); total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            tl.append(total.item())

        model.eval()
        rmses, psnrs, ssims, eps, ets = [], [], [], [], []
        with torch.no_grad():
            for inp, tgt, bic in val_dl:
                inp, tgt = inp.to(DEVICE), tgt.to(DEVICE)
                pred = model(inp)
                pn = pred.cpu().numpy(); tn = tgt.cpu().numpy()
                for i in range(pn.shape[0]):
                    r, p, s = thermal_metrics(pn[i,0], tn[i,0])
                    rmses.append(r); psnrs.append(p); ssims.append(s)
                    eps.append(edge_strength(denorm_thermal(pn[i,0])))
                    ets.append(edge_strength(denorm_thermal(tn[i,0])))

        atr = np.mean(tl); ar = np.mean(rmses); ap = np.mean(psnrs); as_ = np.mean(ssims)
        history["train_loss"].append(atr); history["val_rmse"].append(ar)
        history["val_psnr"].append(ap);    history["val_ssim"].append(as_)
        history["edge_pred"].append(np.mean(eps)); history["edge_tgt"].append(np.mean(ets))

        beat = "BEATS BICUBIC ✓" if ar < bic_rmse else f"behind +{ar-bic_rmse:.3f}K"
        print(f"Ep{epoch:3d} | loss:{atr:.4f} | RMSE:{ar:.3f}K ({beat}) | "
              f"PSNR:{ap:.1f}dB SSIM:{as_:.4f} | Edge:{np.mean(eps):.0f}/{np.mean(ets):.0f} | {stopper.status()}")

        scheduler.step(ar)

        if ar < best_rmse:
            best_rmse = ar; history["best_epoch"] = epoch
            out_path = os.path.join(args.out_dir, "sr_finetune_best.pth")
            torch.save(model.state_dict(), out_path)
            print(f"  ✓ New best RMSE={best_rmse:.3f}K saved → {out_path}")

        if epoch % SAVE_EVERY == 0:
            torch.save(model.state_dict(), os.path.join(args.out_dir, f"sr_ft_ep{epoch}.pth"))
            save_samples(model, val_ds, epoch)

        if stopper.step(ar, epoch):
            print(f"Early stopping at epoch {epoch}. {stopper.status()}"); break

    # Final curves
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(history["train_loss"]); axes[0].set_title("Train Loss")
    axes[1].plot(history["val_rmse"]); axes[1].axhline(bic_rmse, color="r", ls="--", label=f"bicubic {bic_rmse:.3f}K")
    axes[1].legend(); axes[1].set_title("Val RMSE")
    axes[2].plot(history["edge_pred"], label="pred"); axes[2].plot(history["edge_tgt"], label="target")
    axes[2].legend(); axes[2].set_title("Edge Strength")
    plt.suptitle(f"SR Fine-tune | Best RMSE={best_rmse:.3f}K | Bicubic={bic_rmse:.3f}K")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "finetune_curves.png"), dpi=100)
    print(f"\nDone. Best RMSE={best_rmse:.3f}K | Bicubic={bic_rmse:.3f}K")
    print(f"Best checkpoint: {os.path.join(args.out_dir, 'sr_finetune_best.pth')}")

if __name__ == "__main__":
    finetune()
