"""
08_make_figures.py -- figures for the report, slides and video.

Makes 7 figures from files the earlier scripts already wrote (nothing is re-trained or re-run):
  fig1_pipeline.png         how our method works, as boxes and arrows
  fig2_progress.png         match rate, lattice-a error and RMSD for each version (baseline -> v4)
  fig3_cnn_training.png     our CNN learning over the epochs (proof that we trained a model)
  fig4_shape_confusion.png  tile shape: what the CNN predicted vs the true shape
  fig5_predicted_vs_true_a.png   predicted lattice a vs true lattice a, one dot per image
  fig6_confidence.png       physics score vs how often we are right (we know when we are wrong)
  fig7_elements.png         which elements we get right most and least often

Needs (run these first): 03, 05, 07 (and 13 for the v4 bar)
Run from the project folder:   python scripts/08_make_figures.py
Figures go to outputs/08_make_figures/
"""
import glob
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from pymatgen.core import Composition

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "08_make_figures"
OUT.mkdir(parents=True, exist_ok=True)

from src.structure_utils import parse_answer, formula_from_question
from src.templates import shape_family

DATA = ROOT / "data" / "c2db_stem" / "data"
CNN = ROOT / "outputs" / "03_train_lattice_cnn"
PHYS = ROOT / "outputs" / "07_physics_check"

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
BLUE, ORANGE, GREEN, GREY, RED = "#2b6cb0", "#dd6b20", "#2f855a", "#a0aec0", "#c53030"


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("  wrote", OUT / name)


# ============================================================ fig 1: pipeline
def fig_pipeline():
    steps = [("STEM image\n+ formula", "input", GREY),
             ("Our CNN\nResNet-34\n(trained by us)", "tile shape + size", BLUE),
             ("Template library\n3,155 known\nstructures", "top 30 candidates", BLUE),
             ("Physics check\nSTEM\nsimulation", "pick best + refine a, b, γ", ORANGE),
             ("Energy\n(MACE)", "which element on top", "#6b46c1"),
             ("Crystal structure", "lattice + atoms", GREEN)]
    fig, ax = plt.subplots(figsize=(15.5, 2.6))
    ax.set_xlim(0, len(steps) * 2.6); ax.set_ylim(0, 2); ax.axis("off")
    for i, (title, sub, col) in enumerate(steps):
        x = i * 2.6 + 0.1
        ax.add_patch(FancyBboxPatch((x, 0.5), 2.0, 1.2, boxstyle="round,pad=0.05",
                                    fc=col, ec="none", alpha=0.9))
        ax.text(x + 1.0, 1.2, title, ha="center", va="center", color="white", fontsize=10.5,
                fontweight="bold")
        ax.text(x + 1.0, 0.25, sub, ha="center", va="center", fontsize=9.5, color="#2d3748")
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 2.5, 1.1), xytext=(x + 2.1, 1.1),
                        arrowprops=dict(arrowstyle="->", lw=2, color="#4a5568"))
    save(fig, "fig1_pipeline.png")


# ============================================================ fig 2: progress
def fig_progress():
    # Earlier versions (TEST numbers, as printed by each run on Dec 15). The last row is read
    # from 07's summary.csv, so it is always the current result.
    hist = [("Baseline\nformula\nonly", 0.46, 0.51, 0.155),
            ("CNN +\ntemplates\n(filters)", 0.571, 0.380, 0.113),
            ("+ physics\ncheck\n(old v2)", 0.585, 0.267, 0.098),
            ("No\nfilters\n(new v1)", 0.827, 0.304, 0.134)]
    s = pd.read_csv(PHYS / "summary.csv")
    v3 = s[(s.split == "test") & s.version.str.startswith("v3")].iloc[0]
    hist.append(("+ physics\n+ rescue\n(v3)", v3.match_rate, v3.MAE_a, v3.rmsd_matched))
    f13 = ROOT / "outputs" / "13_energy_pick" / "summary.csv"
    if f13.exists():                                   # v4: energy picks which element goes where
        v4 = pd.read_csv(f13).set_index("split").loc["test"]
        hist.append(("+ energy\n(MACE)\n(v4)", v4.match_rate, v4.MAE_a, v4.rmsd_matched))
    f15 = ROOT / "outputs" / "15_add_vlm_candidate" / "summary.csv"
    if f15.exists():                                   # v5: + VLM candidate (RMSD/MAE as printed by 15)
        v5 = pd.read_csv(f15).set_index("split").loc["test"]
        hist.append(("+ VLM\ncandidate\n(v5, final)", v5.v5_match, 0.0838, 0.0737))
    names = [h[0] for h in hist]
    cols = [GREY] * (len(hist) - 1) + [GREEN]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    panels = [("Match rate (higher is better)", 1, None, "{:.0%}"),
              ("Lattice-a error, Å (lower is better)", 2, 0.3, "{:.3f}"),
              ("RMSD of matched (lower is better)", 3, 0.1, "{:.3f}")]
    for ax, (title, k, target, fmt) in zip(axes, panels):
        vals = [h[k] for h in hist]
        bars = ax.bar(range(len(hist)), vals, color=cols)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom",
                    fontsize=9.5)
        if target:
            ax.axhline(target, color=RED, ls="--", lw=1.5)
            ax.text(-0.45, target, f"target {target}", color=RED, ha="left",
                    va="bottom", fontsize=9.5)
        ax.set_xticks(range(len(hist))); ax.set_xticklabels(names, fontsize=9)
        ax.set_ylim(0, max(vals) * 1.15)
        ax.set_title(title)
    fig.suptitle("How each step improved our result (test set, reported for information; "
                 "choices were made on validation)", fontsize=12)
    save(fig, "fig2_progress.png")


# ============================================================ fig 3: CNN training
def fig_cnn_training():
    log = pd.read_csv(CNN / "training_log.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(log.epoch, log.train_loss, color=BLUE)
    axes[0].set_title("Training loss"); axes[0].set_xlabel("epoch")
    axes[1].plot(log.epoch, log.shape_accuracy, color=GREEN)
    axes[1].set_title("Tile-shape accuracy (validation)"); axes[1].set_xlabel("epoch")
    axes[1].set_ylim(0, 1)
    axes[2].plot(log.epoch, log.MAE_a, color=ORANGE, label="a")
    axes[2].plot(log.epoch, log.MAE_b, color=BLUE, label="b")
    axes[2].axhline(0.3, color=RED, ls="--", lw=1.2, label="target for a (0.3 Å)")
    axes[2].set_title("Tile-size error, Å (validation)"); axes[2].set_xlabel("epoch")
    axes[2].legend(frameon=False)
    fig.suptitle(f"Our CNN learning ({len(log)} epochs, {log.minutes.iloc[-1]:.1f} min on one GPU)")
    save(fig, "fig3_cnn_training.png")


# ============================================================ fig 4: shape confusion
def fig_shape_confusion():
    p = pd.read_csv(CNN / "predictions_val_test.csv")
    fams = ["hex", "rect", "other"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, split in zip(axes, ["val", "test"]):
        d = p[p.split == split]
        t = d.true_gamma.map(shape_family); pr = d.pred_gamma.map(shape_family)
        m = np.array([[((t == a) & (pr == b)).sum() for b in fams] for a in fams])
        ax.imshow(m, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, m[i, j], ha="center", va="center",
                        color="white" if m[i, j] > m.max() / 2 else "black", fontsize=12)
        ax.set_xticks(range(3)); ax.set_xticklabels(fams)
        ax.set_yticks(range(3)); ax.set_yticklabels(fams)
        ax.set_xlabel("CNN predicted"); ax.set_ylabel("true")
        ax.set_title(f"{split}: {(t == pr).mean():.0%} correct ({len(d)} images)")
    fig.suptitle("Tile shape: hexagonal, rectangular or other")
    save(fig, "fig4_shape_confusion.png")


# ============================================================ data for figs 5-7
def load_results():
    res = pd.read_csv(PHYS / "physics_check_per_image.csv")
    true_text, formula = {}, {}
    for split in ["train", "test"]:
        df = pd.read_parquet(glob.glob(f"{DATA}/{split}-*.parquet")[0], columns=["id", "question", "answer"])
        true_text.update(zip(df.id, df.answer))
        formula.update(zip(df.id, df.question.map(formula_from_question)))
    res["true_a"] = [parse_answer(true_text[i]).lattice.abc[0] for i in res.id]
    res["pred_a"] = [parse_answer(t).lattice.abc[0] for t in res.v3]
    res["formula"] = res.id.map(formula)
    return res


# ============================================================ fig 5: predicted vs true a
def fig_parity(res):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, split in zip(axes, ["val", "test"]):
        d = res[res.split == split]
        lo, hi = min(d.true_a.min(), d.pred_a.min()) - 0.3, max(d.true_a.max(), d.pred_a.max()) + 0.3
        ax.plot([lo, hi], [lo, hi], color=GREY, lw=1)
        ok = d.matched_v3.astype(bool)
        ax.scatter(d.true_a[ok], d.pred_a[ok], s=14, color=BLUE, alpha=0.7, label="matched")
        ax.scatter(d.true_a[~ok], d.pred_a[~ok], s=18, color=RED, marker="x", label="not matched")
        mae = (d.pred_a - d.true_a).abs().mean()
        ax.set_title(f"{split}: error {mae:.3f} Å, {ok.mean():.0%} matched")
        ax.set_xlabel("true a (Å)"); ax.set_ylabel("predicted a (Å)")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.legend(frameon=False, loc="upper left")
    fig.suptitle("Predicted vs true lattice a (final version v3; dots on the line are perfect)")
    save(fig, "fig5_predicted_vs_true_a.png")


# ============================================================ fig 6: confidence
def fig_confidence(res):
    edges = [-1, 0.5, 0.7, 0.9, 0.95, 1.01]
    labels = ["≤ 0.5", "0.5–0.7", "0.7–0.9", "0.9–0.95", "≥ 0.95"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    w = 0.38
    for k, (split, col) in enumerate([("val", BLUE), ("test", ORANGE)]):
        d = res[res.split == split]
        band = pd.cut(d.score_v3, edges, labels=labels)
        g = d.groupby(band, observed=False).matched_v3.agg(["mean", "count"])
        x = np.arange(len(labels)) + (k - 0.5) * w
        ax.bar(x, g["mean"].fillna(0), w, color=col, label=split)
        for xi, (m, n) in zip(x, g.itertuples(index=False)):
            ax.text(xi, (0 if np.isnan(m) else m) + 0.01, f"n={n}", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
    ax.set_xlabel("physics score (how well the simulated image matches the real one)")
    ax.set_ylabel("fraction matched"); ax.set_ylim(0, 1.08)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("A high physics score means the structure is very likely right")
    save(fig, "fig6_confidence.png")


# ============================================================ fig 7: elements
def fig_elements(res, min_images=15):
    hit, tot = defaultdict(int), defaultdict(int)
    for f, m in zip(res.formula, res.matched_v3.astype(bool)):
        for el in Composition(f).elements:
            tot[el.symbol] += 1; hit[el.symbol] += int(m)
    els = sorted([e for e in tot if tot[e] >= min_images], key=lambda e: hit[e] / tot[e])
    if not els:
        print("  fig7 skipped: no element appears in enough images")
        return
    rate = [hit[e] / tot[e] for e in els]
    fig, ax = plt.subplots(figsize=(max(8, 0.32 * len(els)), 4.5))
    cols = [RED if r < 0.75 else (ORANGE if r < 0.9 else GREEN) for r in rate]
    ax.bar(range(len(els)), rate, color=cols)
    ax.set_xticks(range(len(els))); ax.set_xticklabels(els, fontsize=9)
    ax.set_ylabel("fraction matched"); ax.set_ylim(0, 1.05)
    ax.set_title(f"Match rate by element (val + test, v3; elements in at least {min_images} images)")
    save(fig, "fig7_elements.png")


if __name__ == "__main__":
    print("making figures ...")
    fig_pipeline()
    fig_progress()
    fig_cnn_training()
    fig_shape_confusion()
    res = load_results()
    fig_parity(res)
    fig_confidence(res)
    fig_elements(res)
    print("done. Open the folder outputs/08_make_figures/ to see them.")