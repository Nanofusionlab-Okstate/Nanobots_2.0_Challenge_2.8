"""
18_diagnose_rmsd.py -- WHERE does our remaining RMSD come from? (diagnosis only, writes no submission)

Works on our current best answer, v6 = v5 + MACE height relaxation (z only, kept if no atom moves
more than 1.5 Angstrom; both chosen on VALIDATION in 17). For validation and test it reports:

  1. DISTRIBUTION   mean / median / 90th percentile of the RMSD and the 10 worst images
                    (is the mean driven by a few bad images?)
  2. c LEAKAGE      error in c (the vacuum height) and what the RMSD would be with the TRUE c
                    (heights kept in Angstrom): the matcher rescales the whole cell, so a wrong c
                    can stretch every coordinate
  3. WHAT-IF        RMSD if our heights (z) were perfect, and if our in-plane x, y were perfect
                    -> tells which half is worth fixing
  4. PER ELEMENT    which elements carry the error (Angstrom, and share of the total)
  5. BY GROUP       formula seen in training vs. new formula (elements swapped in)

Items 2 and 3 use the TRUE answers: they are diagnostics, never used to make a prediction.

Run from the project folder:   python scripts/18_diagnose_rmsd.py        (~5 min on the GPU)
Quick try:                     python scripts/18_diagnose_rmsd.py --limit 20
Needs the same inputs as 17 (outputs of 07, 13, 15).
Writes outputs/18_diagnose_rmsd/{per_image.csv, per_element.csv, summary.txt}.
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
from pymatgen.core import Composition, Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from src.structure_utils import parse_answer, formula_from_question

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None, help="only N images per split (quick try)")
ap.add_argument("--device", default="auto")
ap.add_argument("--max_move", type=float, default=1.5, help="17's limit (chosen on VAL)")
ap.add_argument("--no_relax", action="store_true", help="diagnose v5 instead of v6")
args = ap.parse_args()

OUT = ROOT / "outputs" / "18_diagnose_rmsd"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data" / "c2db_stem" / "data"
M = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)                          # leaderboard
M_ALIGN = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3, primitive_cell=False)

truth, question = {}, {}
for s in ["train", "test"]:
    for f in glob.glob(f"{DATA}/{s}-*.parquet"):
        d = pd.read_parquet(f, columns=["id", "question", "answer"])
        truth.update(zip(d.id, d.answer)); question.update(zip(d.id, d.question))
train_ids = set()
for f in glob.glob(f"{DATA}/train-*.parquet"):
    train_ids |= set(pd.read_parquet(f, columns=["id"]).id)
red = lambda f: Composition(f).reduced_formula

# ------------------------------------------------------------------ rebuild v5 (same as 09 / 17)
res = pd.read_csv(ROOT / "outputs" / "07_physics_check" / "physics_check_per_image.csv")
e13 = pd.read_csv(ROOT / "outputs" / "13_energy_pick" / "energy_per_image.csv")
split_of, v3 = dict(zip(res.id, res.split)), dict(zip(res.id, res.v3))
pred = {}
for i, g in e13.groupby("id", sort=False):
    g = g.reset_index(drop=True)
    best = g.energy.idxmin() if g.energy.notna().all() else 0
    k = best if g.energy[0] - g.energy[best] > 0.1 else 0
    a = parse_answer(v3[i])
    pred[i] = Atoms(lattice_mat=a.lattice_mat, coords=a.frac_coords, elements=g.elements[k].split(), cartesian=False)
per = pd.read_csv(ROOT / "outputs" / "15_add_vlm_candidate" / "per_image.csv")
ok = per.score_alt.notna() & per.energy_alt.notna()
use = ok & (per.score_alt >= per.score_v4 - 0.05) & (per.energy_alt < per.energy_v4 - 0.2)
for _, r in per[use].iterrows():
    a = parse_answer(r.alt_text)
    pred[r.id] = Atoms(lattice_mat=a.lattice_mat, coords=a.frac_coords, elements=r.alt_elements.split(), cartesian=False)
ids = {sp: [i for i in pred if split_of.get(i) == sp and i in truth] for sp in ["val", "test"]}
if args.limit:
    ids = {sp: v[: args.limit] for sp, v in ids.items()}
train_red = {red(formula_from_question(question[i])) for i in train_ids if i in question}

# ------------------------------------------------------------------ v6 = v5 + guarded z relaxation
if not args.no_relax:
    import torch
    from mace.calculators import mace_mp
    from ase.constraints import FixCartesian
    from ase.optimize import BFGS
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    calc = mace_mp(model="small", device=dev, default_dtype="float64")

    def relax_z(atoms):
        ase = AseAtomsAdaptor.get_atoms(atoms.pymatgen_converter()); ase.pbc = True
        ase.set_constraint(FixCartesian(range(len(ase)), mask=(True, True, False)))
        ase.calc = calc
        try:
            BFGS(ase, logfile=None).run(fmax=0.05, steps=200)
        except Exception:
            return atoms
        new = Atoms(lattice_mat=atoms.lattice_mat, coords=ase.get_scaled_positions(wrap=True),
                    elements=ase.get_chemical_symbols(), cartesian=False)
        df = np.array(new.frac_coords) - np.array(atoms.frac_coords); df -= np.round(df)
        move = np.linalg.norm(df @ np.array(atoms.lattice_mat), axis=1).max()
        return new if move <= args.max_move else atoms

    for sp in ids:
        for i in tqdm(ids[sp], desc=f"relax {sp}"):
            pred[i] = relax_z(pred[i])


# ------------------------------------------------------------------ helpers
def rms(p, t):
    d = M.get_rms_dist(p, t)
    return None if d is None else float(d[0])


def with_c(p, c_new):
    """Same structure with a different c, heights kept in Angstrom (centred in the cell)."""
    L = p.lattice
    z_A = (np.array(p.frac_coords)[:, 2] - 0.5) * L.c          # height relative to cell middle
    f = np.array(p.frac_coords).copy()
    f[:, 2] = 0.5 + z_A / c_new
    lat = Lattice.from_parameters(L.a, L.b, c_new, *L.angles)
    return Structure(lat, p.species, f)


def hybrid(p, t, take):
    """Our structure with either the TRUE heights or the TRUE in-plane positions (diagnosis only)."""
    al = M_ALIGN.get_s2_like_s1(t, p)
    if al is None:
        return None
    fa, ft = np.array(al.frac_coords), np.array(t.frac_coords)
    dz = fa - ft; dz -= np.round(dz)
    f = ft + dz                                   # our positions, unwrapped next to the truth
    if take == "z":
        f[:, 2] = ft[:, 2]
    elif take == "xy":
        f[:, :2] = ft[:, :2]                      # take == "none": our positions in the true lattice
    return Structure(t.lattice, t.species, f)


def site_errors(p, t):
    al = M_ALIGN.get_s2_like_s1(t, p)
    if al is None:
        return None
    df = np.array(al.frac_coords) - np.array(t.frac_coords); df -= np.round(df)
    cart = df @ t.lattice.matrix; cart -= cart.mean(0)
    return [(str(sp), float(np.sum(c ** 2))) for sp, c in zip(t.species, cart)]


# ------------------------------------------------------------------ per image
rows, el_rows = [], []
for sp in ["val", "test"]:
    for i in tqdm(ids[sp], desc=f"diagnose {sp}"):
        t = parse_answer(truth[i]).pymatgen_converter()
        p = pred[i].pymatgen_converter()
        f = formula_from_question(question[i])
        r = dict(id=i, split=sp, formula=f, formula_in_train=red(f) in train_red, n_atoms=len(t),
                 c_true=t.lattice.c, c_pred=p.lattice.c, norm_A=(t.volume / len(t)) ** (1 / 3))
        r["rmsd"] = rms(p, t)
        r["matched"] = r["rmsd"] is not None
        if r["matched"]:
            r["rmsd_A"] = r["rmsd"] * r["norm_A"]
            r["rmsd_true_c"] = rms(with_c(p, t.lattice.c), t)
            try:
                for k in ["none", "z", "xy"]:
                    h = hybrid(p, t, k)
                    r[f"rmsd_true_{k}"] = rms(h, t) if h is not None else None
            except Exception:
                pass
            se = site_errors(p, t)
            if se:
                for el, d2 in se:
                    el_rows.append(dict(split=sp, id=i, element=el, d2=d2))
        rows.append(r)

d = pd.DataFrame(rows)
d.to_csv(OUT / "per_image.csv", index=False)
E = pd.DataFrame(el_rows)

# ------------------------------------------------------------------ summary
lines = [f"Diagnosis of {'v5' if args.no_relax else 'v6 (v5 + z relaxation, max move %.1f A)' % args.max_move}", ""]
for sp in ["val", "test"]:
    g = d[d.split == sp]; m = g[g.matched]
    lines += [f"=============== {sp.upper()}  ({len(g)} images, {len(m)} matched = {100 * len(m) / len(g):.1f}%)",
              "1. DISTRIBUTION of RMSD (matched images)",
              f"   normalized: mean {m.rmsd.mean():.4f} | median {m.rmsd.median():.4f} | 90th pct {m.rmsd.quantile(.9):.4f} | max {m.rmsd.max():.4f}",
              f"   in Angstrom: mean {m.rmsd_A.mean():.3f} | median {m.rmsd_A.median():.3f} | 90th pct {m.rmsd_A.quantile(.9):.3f}",
              f"   share of all squared error from the worst 10% of images: "
              f"{100 * (m.rmsd_A ** 2).nlargest(max(1, len(m) // 10)).sum() / (m.rmsd_A ** 2).sum():.0f}%",
              "   10 worst:"]
    for _, r in m.nlargest(10, "rmsd").iterrows():
        lines.append(f"     {r.id:42s} {r.formula:12s} atoms {r.n_atoms:2d}  RMSD {r.rmsd:.3f} ({r.rmsd_A:.2f} A)  c err {r.c_pred - r.c_true:+.2f} A")
    lines += ["2. c (vacuum height)",
              f"   MAE of c: {np.mean(np.abs(m.c_pred - m.c_true)):.2f} A   (c true: {m.c_true.min():.1f} to {m.c_true.max():.1f} A)",
              f"   RMSD with the TRUE c, heights kept: {m.rmsd_true_c.mean():.4f}   (now {m.rmsd.mean():.4f})",
              "3. WHAT-IF (same matched images)",
              f"   our structure as it is:        {m.rmsd.mean():.4f}  ({m.rmsd_A.mean():.3f} A)",
              f"   our positions in TRUE lattice: {m.rmsd_true_none.mean():.4f}   (baseline for the two lines below)",
              f"   with PERFECT heights (z):      {m.rmsd_true_z.mean():.4f}",
              f"   with PERFECT in-plane (x, y):  {m.rmsd_true_xy.mean():.4f}"]
    if len(E):
        e = E[E.split == sp].groupby("element").agg(sites=("d2", "size"), rms_A=("d2", lambda x: np.sqrt(x.mean())), sum_d2=("d2", "sum"))
        e["share_%"] = 100 * e.sum_d2 / e.sum_d2.sum()
        e = e.sort_values("share_%", ascending=False).drop(columns="sum_d2").round(3)
        e.to_csv(OUT / f"per_element_{sp}.csv")
        lines += ["4. PER ELEMENT (error per atom site, and share of all squared error) - top 12", e.head(12).to_string()]
    lines += ["5. BY GROUP"]
    for v, gg in g.groupby("formula_in_train"):
        mm = gg[gg.matched]
        lines.append(f"   formula in train = {v!s:5}: {len(gg):3d} images, match {100 * gg.matched.mean():.1f}%, "
                     f"RMSD {mm.rmsd.mean():.4f} ({mm.rmsd_A.mean():.3f} A)")
    lines.append("")
txt = "\n".join(lines)
print("\n" + txt)
(OUT / "summary.txt").write_text(txt + "\n")
print("wrote", OUT / "summary.txt")