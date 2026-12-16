"""
13_energy_pick.py -- use ENERGY to decide what the image cannot show: which element goes where
when two elements appear equally often (e.g. I and Se in CoSeI, S and Se in MoSSe).

Why: in a top-view STEM image, two atoms in the same column look the same whichever is on top
(brightness = sum of Z^1.7), so the physics check cannot tell the options apart. But nature picks
the LOWEST-ENERGY arrangement. CHGNet (a machine-learned interatomic potential trained on
quantum-mechanics data; pip install chgnet) estimates the energy of a structure in milliseconds.

For every image:
  1. start from our final prediction (v3 from 07)
  2. make every version with equally-common elements swapped (the image cannot tell them apart)
  3. ask CHGNet for the energy per atom of each version
  4. switch to a swapped version only if it is lower in energy by more than a margin
The margin is CHOSEN ON VALIDATION ONLY. If no margin beats v3 on validation, keep v3.

Needs: 07 (run it first).  pip install chgnet   (or, if that fails: pip install mace-torch)
Run from the project folder:   python scripts/13_energy_pick.py            (CPU, a few minutes)
                               python scripts/13_energy_pick.py --device cuda
Outputs go to outputs/13_energy_pick/  (energy_per_image.csv, summary.csv, v4 submission zips)
"""
import argparse
import glob
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "13_energy_pick"
OUT.mkdir(parents=True, exist_ok=True)

from jarvis.core.atoms import Atoms
from pymatgen.analysis.structure_matcher import StructureMatcher
from src.structure_utils import parse_answer, write_submission

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu", help="cpu or cuda (cpu leaves the GPU free for the VLM)")
ap.add_argument("--limit", type=int, default=None, help="only this many images per split (quick test)")
args = ap.parse_args()

# energy model: CHGNet if installed, otherwise MACE-MP (pip install mace-torch). Both are
# machine-learned potentials trained on quantum-mechanics data; we only compare energies.
try:
    from chgnet.model import CHGNet
    _chg = CHGNet.load(use_device=args.device, verbose=False)

    def energies(structs):
        return [float(x["e"]) for x in _chg.predict_structure(structs, batch_size=8)]
    print("energy model: CHGNet")
except ImportError:
    from mace.calculators import mace_mp
    from pymatgen.io.ase import AseAtomsAdaptor
    _calc = mace_mp(model="small", device=args.device, default_dtype="float64")

    def energies(structs):
        out = []
        for s in structs:
            a = AseAtomsAdaptor.get_atoms(s)
            a.calc = _calc
            out.append(a.get_potential_energy() / len(a))
        return out
    print("energy model: MACE-MP (small)")
M = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)        # same settings as the leaderboard
MARGINS = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1]                   # eV/atom, chosen on VAL

res = pd.read_csv(ROOT / "outputs" / "07_physics_check" / "physics_check_per_image.csv")
if args.limit:
    res = pd.concat([res[res.split == s].head(args.limit) for s in ["val", "test"]])
truth = {}
for s in ["train", "test"]:
    d = pd.read_parquet(glob.glob(f"{ROOT}/data/c2db_stem/data/{s}-*.parquet")[0], columns=["id", "answer"])
    truth.update(zip(d.id, d.answer))


def swap_options(a):
    """Our structure plus every version where equally-common elements trade places."""
    els = list(a.elements)
    counts = pd.Series(els).value_counts()
    groups = [list(g.index) for _, g in counts.groupby(counts) if len(g) > 1]
    opts, seen = [a], {tuple(els)}
    for g in groups:
        for perm in permutations(g):
            m = dict(zip(g, perm))
            for o in list(opts):
                new = tuple(m.get(e, e) for e in o.elements)
                if new not in seen and len(opts) < 8:
                    seen.add(new)
                    opts.append(Atoms(lattice_mat=o.lattice_mat, coords=o.frac_coords,
                                      elements=list(new), cartesian=False))
    return opts


rows = []
print(f"checking {len(res)} images ...")
for n, (_, r) in enumerate(res.iterrows(), 1):
    t = parse_answer(truth[r.id]).pymatgen_converter()
    opts = swap_options(parse_answer(r.v3))
    pm = [o.pymatgen_converter() for o in opts]
    es = energies(pm) if len(pm) > 1 else [np.nan]
    for k, (o, s, e) in enumerate(zip(opts, pm, es)):
        d = M.get_rms_dist(s, t)
        rows.append(dict(id=r.id, split=r.split, option=k, energy=e, matched=d is not None,
                         rmsd=None if d is None else d[0],
                         err_a=abs(s.lattice.abc[0] - t.lattice.abc[0]),
                         elements=" ".join(o.elements)))
    if n % 50 == 0:
        print(f"  {n}/{len(res)}")
per = pd.DataFrame(rows)
per.to_csv(OUT / "energy_per_image.csv", index=False)


def pick(margin):
    """Per image: option 0 (v3) unless another option is lower in energy by more than margin."""
    chosen = []
    for _, g in per.groupby("id", sort=False):
        g = g.reset_index(drop=True)
        best = g.energy.idxmin() if g.energy.notna().all() else 0
        k = best if g.energy[0] - g.energy[best] > margin else 0
        chosen.append(g.iloc[k])
    return pd.DataFrame(chosen)


def scores(c, split):
    d = c[c.split == split]
    m = d[d.matched]
    return dict(match_rate=d.matched.mean(), rmsd_matched=m.rmsd.mean(), MAE_a=d.err_a.mean(),
                switched=int((d.option != 0).sum()))


summary = [dict(version="v3 (no energy)", margin=None, **scores(pick(np.inf), "val"))]
for mg in MARGINS:
    summary.append(dict(version="v4 energy pick", margin=mg, **scores(pick(mg), "val")))
summary = pd.DataFrame(summary).round(4)
print("\n=== VALIDATION: does picking the lowest-energy arrangement help? ===")
print(summary.to_string(index=False))

v4 = summary.iloc[1:]
best = v4.loc[v4.match_rate.idxmax()]
base = summary.iloc[0]
use = best.match_rate > base.match_rate and best.rmsd_matched < 0.1
mg = best.margin if use else np.inf
print(f"\nchosen on VAL: {'v4 with margin ' + str(best.margin) if use else 'keep v3 (energy did not help)'}")

final = pick(mg)
tab = pd.DataFrame([dict(split=s, **scores(final, s)) for s in ["val", "test"]]).round(4)
tab.to_csv(OUT / "summary.csv", index=False)
print("\nfinal choice on val and test (test for information only):")
print(tab.to_string(index=False))
print("v3 for comparison: val match 0.8825 RMSD 0.0869 | test match 0.8722 RMSD 0.0995")

if use:
    te = final[final.split == "test"]
    ids, targets, preds = [], [], []
    for _, r in te.iterrows():
        a = swap_options(parse_answer(res.loc[res.id == r.id, "v3"].iloc[0]))[int(r.option)]
        ids.append(r.id); targets.append(parse_answer(truth[r.id])); preds.append(a)
    f1, f2, _ = write_submission(ids, targets, preds, out_dir=OUT)
    print("wrote v4 submission:", f1, f2, sep="\n  ")