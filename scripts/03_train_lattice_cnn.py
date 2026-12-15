"""
03_train_lattice_cnn.py -- our first trained model: reads a STEM image and predicts the TILE
(lattice): its shape (the angle gamma, as a class: e.g. 120 = hexagonal, 90 = rectangular) and its
side lengths a and b in Angstrom.

Ideas taken from published work (cite these in the summary):
  * the CNN sees the image AND its 2D FFT as a second channel: tile shape and size are much easier
    to read in Fourier space (Vasudevan, Kalinin et al., npj Comput. Mater. 2018; AI-STEM, 2023)
  * Monte-Carlo dropout gives each prediction an uncertainty (Vasudevan et al. 2018), so later
    steps know when to try several candidates

Lattice lengths and angles do not change when an image is rotated by 90 degrees or flipped, so
those are used as free extra training data (augmentation).

Run from the project folder (GPU):   python scripts/03_train_lattice_cnn.py
Quick test run (2 epochs):           python scripts/03_train_lattice_cnn.py --fast
Outputs go to outputs/03_train_lattice_cnn/
"""
import argparse
import glob
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "03_train_lattice_cnn"
OUT.mkdir(parents=True, exist_ok=True)
from src.structure_utils import parse_answer

p = argparse.ArgumentParser()
p.add_argument("--model", default="resnet34", help="any timm model name, e.g. resnet18, resnet50, convnext_tiny")
p.add_argument("--epochs", type=int, default=60)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--val_fraction", type=float, default=0.1)
p.add_argument("--min_class_count", type=int, default=15, help="gamma values rarer than this become 'other'")
p.add_argument("--mc_passes", type=int, default=20, help="dropout passes for the uncertainty estimate")
p.add_argument("--no_pretrained", action="store_true")
p.add_argument("--fast", action="store_true", help="2 epochs, small model: only checks that everything runs")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
if args.fast:
    args.epochs, args.model, args.mc_passes = 2, "resnet18", 3

torch.manual_seed(args.seed); np.random.seed(args.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")

# ------------------------------------------------------------------ data
DATA = ROOT / "data" / "c2db_stem" / "data"
def load(split):
    df = pd.read_parquet(glob.glob(f"{DATA}/{split}-*.parquet")[0])
    imgs, a, b, g = [], [], [], []
    for _, r in df.iterrows():
        x = r["image"]
        raw = x["bytes"] if isinstance(x, dict) else x
        imgs.append(np.array(Image.open(io.BytesIO(raw)).convert("L"), dtype=np.uint8))
        at = parse_answer(r["answer"])
        a.append(at.lattice.abc[0]); b.append(at.lattice.abc[1]); g.append(at.lattice.angles[2])
    df = df[["id"]].copy()
    df["a"], df["b"], df["gamma"] = a, b, g
    return df.reset_index(drop=True), np.stack(imgs)

train_df, train_img = load("train")
test_df, test_img = load("test")
print(f"train {len(train_df)}  test {len(test_df)}  image {train_img.shape[1:]}")
print(f"share of train with a <= b: {(train_df.a <= train_df.b + 1e-6).mean():.1%} "
      "(near 100% or near 50% tells us whether a/b follow a fixed convention)")

# tile-shape classes = gamma rounded to whole degrees; rare values -> 'other'
g_round = train_df.gamma.round().astype(int)
counts = g_round.value_counts()
CLASSES = sorted(counts[counts >= args.min_class_count].index.tolist())
OTHER = len(CLASSES)
def to_class(g):
    g = int(round(g))
    return CLASSES.index(g) if g in CLASSES else OTHER
print("gamma classes:", {c: int(counts[c]) for c in CLASSES}, "| other:", int(counts[~counts.index.isin(CLASSES)].sum()))
for df in (train_df, test_df):
    df["shape_class"] = df.gamma.map(to_class)

# validation split BY MATERIAL (several images of one material never straddle train/val)
base = train_df.id.str.rsplit("_", n=2).str[0]
mats = base.unique(); rng = np.random.default_rng(args.seed); rng.shuffle(mats)
val_mats = set(mats[: int(len(mats) * args.val_fraction)])
is_val = base.isin(val_mats).values
print(f"split by material: train {int((~is_val).sum())}  val {int(is_val.sum())}")

# targets are standardised for training; predictions are converted back to Angstrom / degrees
REG = ["a", "b", "gamma"]
mu = train_df.loc[~is_val, REG].mean().values.astype(np.float32)
sd = train_df.loc[~is_val, REG].std().values.astype(np.float32)

def tensors(df, img):
    y_reg = torch.tensor((df[REG].values.astype(np.float32) - mu) / sd)
    return torch.tensor(img), torch.tensor(df.shape_class.values), y_reg

Xtr, Ctr, Rtr = tensors(train_df[~is_val], train_img[~is_val])
Xva, Cva, Rva = tensors(train_df[is_val], train_img[is_val])
Xte, Cte, Rte = tensors(test_df, test_img)

# ------------------------------------------------------------------ inputs: image + its FFT
def make_input(x_uint8, augment):
    """uint8 images (N,H,W) on the GPU -> (N,2,H,W): standardised image and log |FFT|."""
    x = x_uint8.float() / 255.0
    if augment:   # lattice lengths/angles do not change under these
        k = int(torch.randint(0, 4, (1,)))
        x = torch.rot90(x, k, dims=(1, 2))
        if torch.rand(1) < 0.5:
            x = torch.flip(x, dims=(2,))
        x = x * (0.8 + 0.4 * torch.rand(x.shape[0], 1, 1, device=x.device))          # contrast
        x = x + 0.03 * torch.rand(x.shape[0], 1, 1, device=x.device) * torch.randn_like(x)  # noise
    x = (x - x.mean(dim=(1, 2), keepdim=True)) / (x.std(dim=(1, 2), keepdim=True) + 1e-6)
    f = torch.fft.fftshift(torch.fft.fft2(x), dim=(1, 2)).abs()
    f = torch.log1p(f)
    f = (f - f.mean(dim=(1, 2), keepdim=True)) / (f.std(dim=(1, 2), keepdim=True) + 1e-6)
    return torch.stack([x, f], dim=1)

# ------------------------------------------------------------------ model
import timm
class LatticeNet(nn.Module):
    def __init__(self):
        super().__init__()
        try:
            self.body = timm.create_model(args.model, pretrained=not args.no_pretrained,
                                          in_chans=2, num_classes=0)
        except Exception as e:   # no internet for the weights -> train from scratch
            print("pretrained weights not available, training from scratch:", e)
            self.body = timm.create_model(args.model, pretrained=False, in_chans=2, num_classes=0)
        n = self.body.num_features
        self.drop = nn.Dropout(0.2)
        self.shape_head = nn.Linear(n, len(CLASSES) + 1)
        self.reg_head = nn.Linear(n, len(REG))
    def forward(self, x):
        h = self.drop(self.body(x))
        return self.shape_head(h), self.reg_head(h)

model = LatticeNet().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
steps = args.epochs * ((len(Xtr) + args.batch - 1) // args.batch)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(steps, 1))
amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev.type == "cuda" else dict(device_type="cpu", enabled=False)

def predict(X, mc_passes=1):
    """Returns shape probabilities and regression outputs in real units, averaged over MC passes,
    plus the standard deviation of a and b across passes (the uncertainty)."""
    model.eval()
    if mc_passes > 1:
        model.drop.train()   # keep dropout ON, everything else (batch norm) in eval mode
    probs, regs = [], []
    with torch.no_grad(), torch.autocast(**amp):
        for _ in range(mc_passes):
            pp, rr = [], []
            for i in range(0, len(X), 256):
                s, r = model(make_input(X[i:i + 256].to(dev), augment=False))
                pp.append(F.softmax(s.float(), 1).cpu()); rr.append(r.float().cpu())
            probs.append(torch.cat(pp)); regs.append(torch.cat(rr))
    probs = torch.stack(probs).mean(0).numpy()
    regs = torch.stack(regs).numpy() * sd + mu          # (passes, N, 3) in Angstrom / degrees
    return probs, regs.mean(0), regs.std(0)

def gamma_from(probs, reg):
    """Use the class angle when the class is a known shape, else the regressed angle."""
    cls = probs.argmax(1)
    return np.where(cls < OTHER, np.array(CLASSES + [0])[cls], reg[:, 2])

def metrics(X, C, R, mc=1):
    probs, reg, std = predict(X, mc)
    true = R.numpy() * sd + mu
    return {"shape_accuracy": float((probs.argmax(1) == C.numpy()).mean()),
            "MAE_a": float(np.abs(reg[:, 0] - true[:, 0]).mean()),
            "MAE_b": float(np.abs(reg[:, 1] - true[:, 1]).mean()),
            "MAE_gamma": float(np.abs(gamma_from(probs, reg) - true[:, 2]).mean())}, probs, reg, std

# ------------------------------------------------------------------ train
log, best, t0 = [], None, time.time()
for epoch in range(1, args.epochs + 1):
    model.train()
    perm = torch.randperm(len(Xtr))
    total = 0.0
    for i in range(0, len(perm), args.batch):
        idx = perm[i:i + args.batch]
        x = make_input(Xtr[idx].to(dev), augment=True)
        with torch.autocast(**amp):
            s, r = model(x)
            loss = F.cross_entropy(s.float(), Ctr[idx].to(dev)) + F.smooth_l1_loss(r.float(), Rtr[idx].to(dev))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        total += loss.item() * len(idx)
    m, *_ = metrics(Xva, Cva, Rva)
    m.update(epoch=epoch, train_loss=total / len(Xtr), minutes=(time.time() - t0) / 60)
    log.append(m)
    score = m["MAE_a"] + m["MAE_b"] + (1 - m["shape_accuracy"])   # lower is better
    flag = ""
    if best is None or score < best:
        best = score; flag = "  <- best so far, saved"
        torch.save({"model": model.state_dict(), "args": vars(args), "classes": CLASSES,
                    "mu": mu, "sd": sd}, OUT / "best_model.pt")
    print(f"epoch {epoch:3d}  loss {m['train_loss']:.3f}  val: shape acc {m['shape_accuracy']:.3f}  "
          f"MAE a {m['MAE_a']:.3f}  b {m['MAE_b']:.3f}  gamma {m['MAE_gamma']:.2f}{flag}")
pd.DataFrame(log).to_csv(OUT / "training_log.csv", index=False)

# ------------------------------------------------------------------ final predictions (best model)
model.load_state_dict(torch.load(OUT / "best_model.pt", weights_only=False)["model"])
rows, results = [], {}
for name, (df, X, C, R) in {"val": (train_df[is_val], Xva, Cva, Rva),
                            "test": (test_df, Xte, Cte, Rte)}.items():
    m, probs, reg, std = metrics(X, C, R, mc=args.mc_passes)
    results[name] = m
    out = df[["id", "a", "b", "gamma"]].rename(columns={"a": "true_a", "b": "true_b", "gamma": "true_gamma"})
    out["split"] = name
    out["pred_a"], out["pred_b"] = reg[:, 0], reg[:, 1]
    out["pred_gamma"] = gamma_from(probs, reg)
    out["shape_confidence"] = probs.max(1)
    out["a_uncertainty"], out["b_uncertainty"] = std[:, 0], std[:, 1]
    rows.append(out)
pd.concat(rows).to_csv(OUT / "predictions_val_test.csv", index=False)
json.dump({"results": results, "classes": CLASSES, "args": vars(args)}, open(OUT / "summary.json", "w"), indent=2)

print("\n=== LATTICE CNN (best epoch, with MC-dropout averaging) ===")
print("baseline on test: MAE a 0.51, MAE b 0.75, MAE gamma 14.96")
for name, m in results.items():
    print(f"{name:5s}: shape acc {m['shape_accuracy']:.3f}  MAE a {m['MAE_a']:.3f}  "
          f"MAE b {m['MAE_b']:.3f}  MAE gamma {m['MAE_gamma']:.2f}")
print("Choose settings using VAL only. TEST is reported for information; do not tune on it.")
print("wrote:", *[OUT / f for f in ("best_model.pt", "training_log.csv", "predictions_val_test.csv", "summary.json")], sep="\n  ")