"""
17_relax_heights.py -- where does our RMSD come from, and can physics fix the heights?

A top-view STEM image cannot show heights (z). Our z comes from the template, a DIFFERENT material,
so layer thickness / buckling is slightly off. This script:

  1. SPLIT: for every matched image, splits the atom errors into an in-plane part and a height (z)
     part, in Angstrom, after the same alignment the leaderboard matcher uses.
  2. RELAX: keeps the tile (a, b, c, gamma: read from the image) fixed and lets the energy model
     (MACE-MP small) move the atoms to their lowest-energy positions. Two options:
        z     only heights move (x, y stay where the image put them)
        all   x, y and z move
  3. CHOOSE ON VALIDATION: an option is used only if on VALIDATION it keeps the match rate and
     lowers the RMSD. Test is only reported. The chosen setting is used by 19 (and the app).

Run from the project folder:   python scripts/17_relax_heights.py
Quick try:                     python scripts/17_relax_heights.py --limit 20
Needs: outputs of 07, 13, 15 (same inputs as 09).   pip install mace-torch ase
Writes outputs/17_relax_heights/{per_image.csv, summary.txt}.
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jarvis.core.atoms import Atoms
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor
from src.structure_utils import parse_answer, write_submission

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None, help="only N images per split (quick try)")
ap.add_argument("--device", default="auto", help="cuda / cpu / auto")
ap.add_argument("--fmax", type=float, default=0.05, help="relaxation stops when forces < fmax (eV/Å)")
ap.add_argument("--steps", type=int, default=200, help="max relaxation steps")
# v5 settings, exactly as in 09 (all chosen on VAL earlier)
ap.add_argument("--v4_margin", type=float, default=0.1)
ap.add_argument("--v5_dq", type=float, default=0.05)
ap.add_argument("--v5_margin", type=float, default=0.2)
ap.add_argument("--v5_dq_up", type=float, default=float("inf"))
args = ap.parse_args()

OUT = ROOT / "outputs" / "17_relax_heights"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data" / "c2db_stem" / "data"
M = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)          # leaderboard settings (scoring)
M_ALIGN = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3, primitive_cell=False)  # only for the in-plane/z split

truth = {}
for s in ["train", "test"]:
    for f in glob.glob(f"{DATA}/{s}-*.parquet"):
        d = pd.read_parquet(f, columns=["id", "answer"])
        truth.update(zip(d.id, d.answer))

# ------------------------------------------------------------------ 1. rebuild v5 (same as 09)
res = pd.read_csv(ROOT / "outputs" / "07_physics_check" / "physics_check_per_image.csv")
e13 = pd.read_csv(ROOT / "outputs" / "13_energy_pick" / "energy_per_image.csv")
split_of = dict(zip(res.id, res.split))
v3 = dict(zip(res.id, res.v3))
pred = {}
for i, g in e13.groupby("id", sort=False):
    g = g.reset_index(drop=True)
    best = g.energy.idxmin() if g.energy.notna().all() else 0
    k = best if g.energy[0] - g.energy[best] > args.v4_margin else 0
    a = parse_answer(v3[i])
    pred[i] = Atoms(lattice_mat=a.lattice_mat, coords=a.frac_coords, elements=g.elements[k].split(), cartesian=False)
per = pd.read_csv(ROOT / "outputs" / "15_add_vlm_candidate" / "per_image.csv")
ok = per.score_alt.notna() & per.energy_alt.notna()
use = ok & ((per.score_alt > per.score_v4 + args.v5_dq_up)
            | ((per.score_alt >= per.score_v4 - args.v5_dq) & (per.energy_alt < per.energy_v4 - args.v5_margin)))
for _, r in per[use].iterrows():
    a = parse_answer(r.alt_text)
    pred[r.id] = Atoms(lattice_mat=a.lattice_mat, coords=a.frac_coords, elements=r.alt_elements.split(), cartesian=False)
# a/b rule chosen in 09 on VAL was "keep": nothing to rename.

ids = {sp: [i for i in pred if split_of.get(i) == sp and i in truth] for sp in ["val", "test"]}
if args.limit:
    ids = {sp: v[: args.limit] for sp, v in ids.items()}
print(f"v5 rebuilt: val {len(ids['val'])}  test {len(ids['test'])}")

# ------------------------------------------------------------------ energy model
import torch
from mace.calculators import mace_mp
from ase.constraints import FixCartesian
from ase.optimize import BFGS
dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
calc = mace_mp(model="small", device=dev, default_dtype="float64")
print("energy model: MACE-MP small on", dev)


def relax(atoms, mode):
    """Tile fixed. mode 'z': only heights move; 'all': every coordinate moves."""
    ase = AseAtomsAdaptor.get_atoms(atoms.pymatgen_converter())
    ase.pbc = True
    if mode == "z":
        ase.set_constraint(FixCartesian(range(len(ase)), mask=(True, True, False)))   # True = fixed
    ase.calc = calc
    try:
        BFGS(ase, logfile=None).run(fmax=args.fmax, steps=args.steps)
    except Exception as e:                       # a failed relaxation keeps the unrelaxed answer
        print("relax failed:", e)
        return atoms
    return Atoms(lattice_mat=atoms.lattice_mat, coords=ase.get_scaled_positions(wrap=True),
                 elements=ase.get_chemical_symbols(), cartesian=False)


# ------------------------------------------------------------------ scoring + error split
def judge(p_atoms, t_atoms):
    """Leaderboard RMSD (normalized) + the error split into in-plane and z, in Angstrom."""
    p, t = p_atoms.pymatgen_converter(), t_atoms.pymatgen_converter()
    d = M.get_rms_dist(p, t)
    out = dict(matched=d is not None, rmsd=None if d is None else d[0],
               norm_A=(t.volume / len(t)) ** (1 / 3), inplane_A=None, z_A=None)
    if d is None:
        return out
    try:
        al = M_ALIGN.get_s2_like_s1(t, p)              # prediction aligned onto the truth, same site order
        if al is None:
            return out
        df = np.array(al.frac_coords) - np.array(t.frac_coords)
        df -= np.round(df)                       # shortest way round the periodic box
        cart = df @ t.lattice.matrix
        cart -= cart.mean(0)                     # a shift of the whole structure is not an error
        out["inplane_A"] = float(np.sqrt(np.mean(cart[:, 0] ** 2 + cart[:, 1] ** 2)))
        out["z_A"] = float(np.sqrt(np.mean(cart[:, 2] ** 2)))
    except Exception:
        pass                                     # e.g. supercell match: split not possible, RMSD still counts
    return out


def max_move(a0, a1):
    """Largest distance any atom moved during relaxation (Angstrom). Uses no answers."""
    df = np.array(a1.frac_coords) - np.array(a0.frac_coords)
    df -= np.round(df)
    return float(np.linalg.norm(df @ np.array(a0.lattice_mat), axis=1).max())


rows = []
for sp in ["val", "test"]:
    for i in tqdm(ids[sp], desc=sp):
        t = parse_answer(truth[i])
        versions = {"v5": pred[i], "z": relax(pred[i], "z"), "all": relax(pred[i], "all")}
        for opt, a in versions.items():
            rows.append(dict(id=i, split=sp, option=opt, move_A=max_move(pred[i], a), **judge(a, t)))
        pred[i] = versions          # keep all three for writing later
d = pd.DataFrame(rows)
d.to_csv(OUT / "per_image.csv", index=False)


def summarize(g):
    m = g[g.matched]
    return pd.Series(dict(images=len(g), match=g.matched.mean(), RMSD=m.rmsd.mean(),
                          inplane_A=m.inplane_A.mean(), z_A=m.z_A.mean(),
                          RMSD_in_A=(m.rmsd * m.norm_A).mean()))


tab = d.groupby(["split", "option"]).apply(summarize).round(4)
# fair comparison: only images matched by v5 AND the option
both = []
for sp in ["val", "test"]:
    base = d[(d.split == sp) & (d.option == "v5")].set_index("id")
    for opt in ["v5", "z", "all"]:
        o = d[(d.split == sp) & (d.option == opt)].set_index("id")
        k = base.matched & o.matched
        both.append(dict(split=sp, option=opt, RMSD_same_images=round(o.rmsd[k].mean(), 4)))
tab = tab.join(pd.DataFrame(both).set_index(["split", "option"]))

val = tab.loc["val"]
base_match = val.loc["v5", "match"]
choice, X_best = "v5", float("inf")
for opt in ["z", "all"]:
    if val.loc[opt, "match"] >= base_match and val.loc[opt, "RMSD"] < val.loc[choice, "RMSD"]:
        choice = opt

lines = ["Error split and relaxation (RMSD = leaderboard, normalized; *_A columns are in Angstrom)",
         "  inplane_A / z_A: typical in-plane and height error of the matched atoms",
         "  RMSD_in_A: RMSD times (V/n)^(1/3), i.e. back in Angstrom",
         "  RMSD_same_images: RMSD over images matched by both v5 and that option (fair comparison)",
         "", tab.to_string(), "",
         f"chosen on VALIDATION: {choice}" + ("  (no option beat v5 on val: keep v5)" if choice == "v5" else "")]
txt = "\n".join(lines)
print("\n" + txt)
(OUT / "summary.txt").write_text(txt + "\n")

# ------------------------------------------------------------------ safety limit (chosen on VAL)
# keep the relaxed answer only if no atom moved more than X Angstrom; otherwise keep v5
def guarded(sp, opt, X):
    b = d[(d.split == sp) & (d.option == "v5")].set_index("id")
    o = d[(d.split == sp) & (d.option == opt)].set_index("id")
    take = o.move_A <= X
    g = o.where(take, b)
    return dict(match=g.matched.mean(), RMSD=g.rmsd[g.matched.astype(bool)].mean(),
                RMSD_in_A=(g.rmsd * g.norm_A)[g.matched.astype(bool)].mean(), relaxed=int(take.sum()))

grid = []
for opt in ["z", "all"]:
    for X in [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, float("inf")]:
        grid.append(dict(option=opt, max_move_A=X,
                         **{f"val_{k}": v for k, v in guarded("val", opt, X).items()},
                         **{f"test_{k}": v for k, v in guarded("test", opt, X).items()}))
grid = pd.DataFrame(grid).round(4)
v5_val = d[(d.split == "val") & (d.option == "v5")].matched.mean()
okg = grid[grid.val_match >= v5_val - 1e-9]
if len(okg):
    best = okg.loc[okg.val_RMSD.idxmin()]
    if best.val_RMSD < val.loc["v5", "RMSD"]:
        choice, X_best = best.option, best.max_move_A
gtxt = ("\nSafety limit: relaxed answer kept only if no atom moved more than max_move_A "
        "(val_* decides, test_* is only reported)\n" + grid.to_string(index=False)
        + f"\n\nv5 val match {v5_val:.4f}. FINAL choice on VALIDATION: {choice}"
        + (f" with max_move_A = {X_best}" if choice != "v5" else " (keep v5)"))
print(gtxt)
(OUT / "summary.txt").write_text(txt + "\n" + gtxt + "\n")

if choice != "v5" and not args.limit:
    print(f"\nchosen on VALIDATION: {choice} relaxation, max move {X_best} A. "
          "Script 19 applies it (after the polymorph check) and 09 writes the submission.")