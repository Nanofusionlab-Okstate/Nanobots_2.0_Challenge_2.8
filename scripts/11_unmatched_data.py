"""
11_unmatched_data.py -- for every image our prediction did NOT match, find out why.

Works on v3 (07, physics check) or v4 (13, energy pick of which element goes where).

Each unmatched image is put in ONE bucket (checked in this order):
  1. wrong atom count     ours has a different number of atoms than the true structure
  2. wrong elements       same number of atoms, but different elements or amounts
  3. wrong tile           a, b or gamma is off by more than 5% / 5 degrees
  4. elements swapped     swapping two elements that appear equally often makes it match
                          (like Co2I2Se2: I and Se in each other's places)
  5. wrong heights/positions   everything above is right, the atoms just sit in the wrong place
                          (often invisible from the top, like flat vs buckled Bi2S2)

For bucket 1 it also checks: was a candidate with the RIGHT atom count among our top 30?
(If yes, an atom-count predictor could fix that image.)

Needs: 05 and 07 (and 13 for v4). Uses true answers only to explain results, never to choose.
Run from the project folder:
  python scripts/11_unmatched_data.py                  # v4 (default; needs 13)
  python scripts/11_unmatched_data.py --version v3     # v3 (07 only)
Outputs go to outputs/11_unmatched_data/<version>/  (why_unmatched_per_image.csv, summary.csv, buckets.png)
"""
import argparse
import glob
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jarvis.core.atoms import Atoms
from src.structure_utils import parse_answer, formula_from_question

ap = argparse.ArgumentParser()
ap.add_argument("--version", default="v4", choices=["v3", "v4"])
ap.add_argument("--margin", type=float, default=0.1, help="v4 only: the energy margin 13 chose on VAL")
args = ap.parse_args()

OUT = ROOT / "outputs" / "11_unmatched_data" / args.version
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data" / "c2db_stem" / "data"
M = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)      # same settings as the leaderboard
BUCKETS = ["wrong atom count", "wrong elements", "wrong tile", "elements swapped",
           "wrong heights/positions"]

res = pd.read_csv(ROOT / "outputs" / "07_physics_check" / "physics_check_per_image.csv")
cands = pd.read_csv(ROOT / "outputs" / "05_build_candidates" / "candidates_ranked.csv")
truth, formula = {}, {}
for split in ["train", "test"]:
    df = pd.read_parquet(glob.glob(f"{DATA}/{split}-*.parquet")[0], columns=["id", "question", "answer"])
    truth.update(zip(df.id, df.answer))
    formula.update(zip(df.id, df.question.map(formula_from_question)))

# ------------------------------------------------------------------ our prediction per image
pred, matched = {}, {}
if args.version == "v3":
    for _, r in res.iterrows():
        pred[r.id] = parse_answer(r.v3)
        matched[r.id] = bool(r.matched_v3)
else:
    # v4 = v3 with the element labels of the option 13 picked (same margin rule as 13)
    e = pd.read_csv(ROOT / "outputs" / "13_energy_pick" / "energy_per_image.csv")
    v3_text = dict(zip(res.id, res.v3))
    for i, g in e.groupby("id", sort=False):
        g = g.reset_index(drop=True)
        best = g.energy.idxmin() if g.energy.notna().all() else 0
        k = best if g.energy[0] - g.energy[best] > args.margin else 0
        a = parse_answer(v3_text[i])
        pred[i] = Atoms(lattice_mat=a.lattice_mat, coords=a.frac_coords,
                        elements=g.elements[k].split(), cartesian=False)
        matched[i] = bool(g.matched[k])
    res = res[res.id.isin(pred)]


def n_atoms(text):
    return len(parse_answer(text).elements)


def tile_off(p, t):
    """True if a/b differ by more than 5% (in either naming order) or gamma by more than 5 deg."""
    pa, pb = p.lattice.abc[:2]
    ta, tb = t.lattice.abc[:2]
    rel = min(max(abs(pa - ta) / ta, abs(pb - tb) / tb), max(abs(pa - tb) / tb, abs(pb - ta) / ta))
    pg, tg = p.lattice.angles[2], t.lattice.angles[2]
    return rel > 0.05 or min(abs(pg - tg), abs(pg - (180 - tg))) > 5


def swap_fixes(ps, ts):
    """Does swapping two equally common elements in our structure make it match?"""
    comp = ps.composition
    for e1, e2 in combinations(comp.elements, 2):
        if comp[e1] == comp[e2]:
            s = ps.copy()
            s.replace_species({e1: e2, e2: e1})
            if M.get_rms_dist(s, ts) is not None:
                return True
    return False


rows = []
bad = res[~res.id.map(matched)]
print(f"{args.version}: unmatched images: val {sum(bad.split == 'val')}, test {sum(bad.split == 'test')}")
for _, r in bad.iterrows():
    p, t = pred[r.id], parse_answer(truth[r.id])
    ps, ts = p.pymatgen_converter(), t.pymatgen_converter()
    n_p, n_t = len(p.elements), len(t.elements)
    n_red = int(round(Composition(formula[r.id]).num_atoms))
    if n_p != n_t:
        bucket = BUCKETS[0]
    elif ps.composition.reduced_formula != ts.composition.reduced_formula:
        bucket = BUCKETS[1]
    elif tile_off(p, t):
        bucket = BUCKETS[2]
    elif swap_fixes(ps, ts):
        bucket = BUCKETS[3]
    else:
        bucket = BUCKETS[4]
    c = cands[cands.id == r.id]
    right_count_in_top30 = any(n_atoms(x) == n_t for x in c.answer_text) if n_p != n_t else None
    rows.append(dict(id=r.id, split=r.split, formula=formula[r.id], bucket=bucket,
                     atoms_ours=n_p, atoms_true=n_t, atoms_in_formula=n_red,
                     true_multiplier=n_t / n_red, physics_score=round(r.score_v3, 3),
                     right_count_in_top30=right_count_in_top30))

per = pd.DataFrame(rows, columns=["id", "split", "formula", "bucket", "atoms_ours", "atoms_true",
                                  "atoms_in_formula", "true_multiplier", "physics_score",
                                  "right_count_in_top30"])
per.to_csv(OUT / "why_unmatched_per_image.csv", index=False)

# ------------------------------------------------------------------ summary
n_all = res.groupby("split").size()
tab = (per.groupby(["bucket", "split"]).size().unstack(fill_value=0)
       .reindex(BUCKETS, fill_value=0).reindex(columns=["val", "test"], fill_value=0))
for s in ["val", "test"]:
    tab[f"{s} (% of all images)"] = (100 * tab[s] / n_all.get(s, 1)).round(1)
tab.to_csv(OUT / "summary.csv")
print(f"\n=== Why images did not match ({args.version}) ===")
print(tab.to_string())

wc = per[per.bucket == BUCKETS[0]]
if len(wc):
    print(f"\nWrong atom count: {len(wc)} images")
    print("  ours vs true atom count:")
    print(wc.groupby(["atoms_ours", "atoms_true"]).size().rename("images").to_string())
    print(f"  a right-count candidate WAS in our top 30 for "
          f"{int(wc.right_count_in_top30.sum())} of {len(wc)} "
          f"-> an atom-count predictor could rescue up to these")

print("\nexamples of each bucket (val):")
for b in BUCKETS:
    ex = per[(per.bucket == b) & (per.split == "val")].head(4)
    if len(ex):
        print(f"  {b}: " + ", ".join(f"{f} ({sc})" for f, sc in zip(ex.formula, ex.physics_score)))
print("(numbers in brackets = physics score; high score + wrong 3D = invisible from the top)")

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(len(BUCKETS))
for k, (s, col) in enumerate([("val", "#2b6cb0"), ("test", "#dd6b20")]):
    ax.bar(x + (k - 0.5) * 0.38, tab[s], 0.38, color=col, label=s)
ax.set_xticks(x); ax.set_xticklabels([b.replace(" ", "\n", 1) for b in BUCKETS], fontsize=9)
ax.set_ylabel("unmatched images")
ax.set_title(f"Why images did not match ({args.version})")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.savefig(OUT / "buckets.png", dpi=200, bbox_inches="tight")
print("\nwrote:", OUT / "why_unmatched_per_image.csv", OUT / "summary.csv", OUT / "buckets.png", sep="\n  ")