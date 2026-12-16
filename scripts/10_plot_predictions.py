"""
10_plot_predictions.py -- pictures of what our pipeline predicts, one figure per image.

Each figure has four panels:
  1. the real STEM image, with our predicted atoms (dots) and our predicted tile (outline) on top
  2. the image our prediction WOULD give (Evelyn's simulator, same pose as the real image)
  3. the difference between 1 and 2 (white = agreement), with the physics score (1 = perfect)
  4. side view: atom heights in the true structure vs ours (the microscope cannot see these)
The title gives the true and predicted tile (a, b, gamma), the RMSD and whether it matched.

Run from the project folder (after 07; v4 also needs 13):
  python scripts/10_plot_predictions.py                       # 6 random validation images (v4)
  python scripts/10_plot_predictions.py --which worst --n 8   # the 8 lowest physics scores
  python scripts/10_plot_predictions.py --which failed --n 10 # 10 images that did NOT match
  python scripts/10_plot_predictions.py --ids Se2W2-397012b6f7e4_1x1x1_001   # specific images
  python scripts/10_plot_predictions.py --version v3          # an earlier version
Outputs go to outputs/10_plot_predictions/  (one PNG per image)
"""
import argparse
import glob
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "10_plot_predictions"
OUT.mkdir(parents=True, exist_ok=True)

import src.stem_physics_check as psc
from jarvis.core.atoms import Atoms
from pymatgen.analysis.structure_matcher import StructureMatcher
from src.structure_utils import parse_answer, atoms_to_answer

p = argparse.ArgumentParser()
p.add_argument("--split", default="val", choices=["val", "test"])
p.add_argument("--which", default="random", choices=["random", "worst", "best", "failed"])
p.add_argument("--n", type=int, default=6)
p.add_argument("--ids", nargs="*", default=None)
p.add_argument("--version", default="v4", help="v4 (final, needs 13), v3, v2, v2a or v1")
p.add_argument("--margin", type=float, default=0.1, help="v4 only: the energy margin 13 chose on VAL")
args = p.parse_args()

MATCHER = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)

# ------------------------------------------------------------------ predictions and truth
f07 = ROOT / "outputs" / "07_physics_check" / "physics_check_per_image.csv"
f05 = ROOT / "outputs" / "05_build_candidates" / "predictions_v1.csv"
f13 = ROOT / "outputs" / "13_energy_pick" / "energy_per_image.csv"
if f07.exists():
    pred = pd.read_csv(f07)
    col = args.version
else:
    pred = pd.read_csv(f05).rename(columns={"prediction": "v1"})
    col = "v1"
    print("07 has not run yet: showing v1 predictions from 05")

if col == "v4":
    if not f13.exists():
        raise SystemExit("--version v4 needs 13_energy_pick (run 13 first), or use --version v3")
    # v4 = v3 structure with the element order 13 picked by energy (same margin rule as 13)
    e13 = pd.read_csv(f13)
    v4_text = {}
    v3 = dict(zip(pred.id, pred.v3))
    for i, g in e13.groupby("id", sort=False):
        g = g.reset_index(drop=True)
        best = g.energy.idxmin() if g.energy.notna().all() else 0
        k = best if g.energy[0] - g.energy[best] > args.margin else 0
        a = parse_answer(v3[i])
        v4_text[i] = atoms_to_answer(Atoms(lattice_mat=a.lattice_mat, coords=a.frac_coords,
                                           elements=g.elements[k].split(), cartesian=False))
    pred["v4"] = pred.id.map(v4_text).fillna(pred.v3)

DATA = ROOT / "data" / "c2db_stem" / "data"
images, truth = {}, {}
for split in ["train", "test"]:
    df = pd.read_parquet(glob.glob(f"{DATA}/{split}-*.parquet")[0])
    keep = set(pred.id)
    for _, r in df[df.id.isin(keep)].iterrows():
        x = r["image"]
        raw = x["bytes"] if isinstance(x, dict) else x
        images[r["id"]] = np.array(Image.open(io.BytesIO(raw)).convert("L"), dtype=float)
        truth[r["id"]] = r["answer"]

# which physics score belongs to the chosen version
SCORE_COL = {"v1": "score_v1", "v2a": "score_best", "v2": "score_refined", "v3": "score_v3", "v4": "score_v3"}
if args.ids:
    ids = args.ids
    missing = [i for i in ids if i not in images]
    if missing:
        raise SystemExit(f"not among the validation/test predictions: {missing}")
else:
    cand = pred[pred.split == args.split]
    if args.which == "random":
        ids = cand.sample(min(args.n, len(cand)), random_state=0).id.tolist()
    elif args.which == "failed":
        ok = []
        for _, r in cand.iterrows():
            d = MATCHER.get_rms_dist(parse_answer(r[col]).pymatgen_converter(),
                                     parse_answer(truth[r.id]).pymatgen_converter())
            ok.append(d is not None)
        failed = cand[~np.array(ok)]
        print(f"{len(failed)} of {len(cand)} {args.split} images did not match ({col})")
        ids = failed.sample(min(args.n, len(failed)), random_state=0).id.tolist()
    else:
        score_col = SCORE_COL.get(col)
        if score_col not in cand:
            raise SystemExit("--which best/worst needs 07's physics scores; run 07 first")
        ids = cand.sort_values(score_col, ascending=(args.which == "worst")).id.head(args.n).tolist()


# ------------------------------------------------------------------ geometry (same as the simulator)
def atom_positions(a, b, g, frac, rot, shift, reps, n, px=psc.PX):
    """Pixel positions of every atom and of one tile's corners, exactly as psc.simulate places
    them. Returns (atom_px, atom_index, tile_px); pixel axis 0 = image row."""
    t = np.radians(rot)
    L = psc.lat2d(a, b, g) @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    view = px * (n - 1)
    i, j = np.meshgrid(np.arange(reps[0]), np.arange(reps[1]), indexing="ij")
    cells = np.stack([i.ravel(), j.ravel()], 1)
    raw = (cells[:, None] + np.asarray(frac)[None, :, :2]).reshape(-1, 2) @ L
    centre = raw.mean(0)
    pos = raw - centre + view / 2 + np.asarray(shift)
    idx = np.tile(np.arange(len(frac)), len(cells))
    keep = ((pos > -0.6) & (pos < view + 0.6)).all(1)
    # the tile whose origin is closest to the image centre
    origins = cells @ L - centre + view / 2 + np.asarray(shift)
    c0 = cells[np.argmin(((origins - view / 2) ** 2).sum(1))]
    corners = (c0 + np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])) @ L - centre + view / 2 + np.asarray(shift)
    return pos[keep] / px, idx[keep], corners / px


def plot_one(img_id):
    img, text = images[img_id], pred.loc[pred.id == img_id, col].iloc[0]
    s = psc.parse_answer(text)
    st = psc.parse_answer(truth[img_id])
    a, b, c, _, _, g = s["cell"]
    z = [psc.ZNUM[e] for e in s["el"]]
    n = img.shape[0]
    _, q, pose = psc.refine(img, s, fit_cell=False)            # best pose for our structure
    mirror, rot, sx, sy = pose
    shown = img.T if mirror else img
    reps = psc._reps(a, b, psc.PX, n)
    sim = psc.simulate(a, b, g, s["frac"], z, psc.PX, n, (sx, sy), reps, rot)
    apos, aidx, tile = atom_positions(a, b, g, s["frac"], rot, (sx, sy), reps, n)

    # leaderboard-style comparison
    pa, ta = parse_answer(text), parse_answer(truth[img_id])
    d = MATCHER.get_rms_dist(pa.pymatgen_converter(), ta.pymatgen_converter())
    match = "matched, RMSD %.3f" % d[0] if d is not None else "NOT matched"

    els = sorted(set(s["el"]) | set(st["el"]), key=lambda e: psc.ZNUM[e])
    colours = {e: plt.cm.tab10(k % 10) for k, e in enumerate(els)}
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.7]))
    ext = (0, n * psc.PX, n * psc.PX, 0)                      # axes in Angstrom

    ax[0].imshow(shown, cmap="gray", extent=ext)
    for k, e in enumerate(s["el"]):
        m = aidx == k
        ax[0].scatter(apos[m, 1] * psc.PX, apos[m, 0] * psc.PX, s=14, color=colours[e],
                      edgecolor="white", linewidth=0.4, label=e if e not in ax[0].get_legend_handles_labels()[1] else None)
    ax[0].plot(tile[:, 1] * psc.PX, tile[:, 0] * psc.PX, color="#EF9F27", lw=2.2, label="predicted tile")
    ax[0].set_xlim(0, n * psc.PX); ax[0].set_ylim(n * psc.PX, 0)
    ax[0].legend(loc="upper right", fontsize=7, framealpha=0.8)
    ax[0].set_title("Real image + our atoms and tile" + (" (mirrored)" if mirror else ""), fontsize=10)

    ax[1].imshow(sim, cmap="gray", extent=ext)
    ax[1].set_title("What our prediction would look like", fontsize=10)

    norm = lambda x: (x - x.mean()) / (x.std() + 1e-9)
    diff = norm(shown) - norm(sim)
    lim = np.percentile(np.abs(diff), 99)
    ax[2].imshow(diff, cmap="RdBu_r", vmin=-lim, vmax=lim, extent=ext)
    ax[2].set_title(f"Difference (physics score {q:.3f})", fontsize=10)
    for k in range(3):
        ax[k].set_xlabel("Å")
    ax[0].set_ylabel("Å")

    # side view: heights of each atom (z * c), centred on the layer's middle
    for x0, struct, label, filled in [(0, st, "true", False), (1, s, "ours", True)]:
        zc = struct["frac"][:, 2] * struct["cell"][2]
        zc = zc - (zc.max() + zc.min()) / 2
        jitter = (struct["frac"][:, 0] % 1) * 0.5 - 0.25
        for e in els:
            m = np.array(struct["el"]) == e
            if m.any():
                ax[3].scatter(x0 + jitter[m], zc[m], s=60, color=colours[e] if filled else "none",
                              edgecolor=colours[e], linewidth=1.5)
    ax[3].set_xticks([0, 1]); ax[3].set_xticklabels(["true", "ours"])
    ax[3].set_xlim(-0.6, 1.6); ax[3].set_ylabel("height in layer (Å)")
    ax[3].set_title("Side view: atom heights", fontsize=10)
    ax[3].axhline(0, color="gray", lw=0.5, ls=":")

    ttl = (f"{img_id} ({col})   |   true a={st['cell'][0]:.2f} b={st['cell'][1]:.2f} γ={st['cell'][5]:.0f}°"
           f"   ours a={a:.2f} b={b:.2f} γ={g:.0f}°   |   {match}")
    fig.suptitle(ttl, fontsize=10)
    fig.tight_layout()
    out = OUT / f"{img_id}.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out, q, match


print(f"plotting {len(ids)} images ({col} predictions) ...")
for i in ids:
    out, q, match = plot_one(i)
    print(f"  {i}: physics score {q:.3f}, {match}  ->  {out}")
print("open the PNG files in VS Code (click them in the left panel) to look at them")