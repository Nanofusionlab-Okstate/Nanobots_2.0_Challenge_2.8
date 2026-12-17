"""
19_polymorph_check.py -- fix polymorph mix-ups (1T vs 2H, Janus orderings, ...) with the image.

Script 18 showed that most of our remaining RMSD comes from images where we chose the wrong
ARRANGEMENT of atoms with the right formula, tile and atom count (e.g. 2H instead of 1T: the
second X atom sits on the other hollow site). The matcher's loose tolerance still calls these
"matched", but each costs ~0.8 A. The two arrangements DO look different in the image, but the
physics check in 07 only compared the top 3 candidates, so the right one was often never scored.

For every image (validation and test) this script:
  1. takes our answer after the energy and second-opinion steps and collects every DISTINCT arrangement among the library templates with
     the same formula pattern, the same atom count and the same tile shape (for validation images
     the library excludes all validation structures, as in 05);
  2. puts each arrangement on OUR tile (a, b, gamma from the image; heights kept in Angstrom);
  3. scores our answer and every arrangement against the image with the same physics check
     (simulated HAADF image, NCC, pose fitted, tile kept fixed);
  4. switches to the best arrangement if it beats ours by more than a margin delta;
  5. relaxes the heights with MACE (z only, kept if no atom moves > 1.5 A), as chosen in 17.

delta is chosen on VALIDATION: the lowest validation RMSD that does not lower the validation match
rate. Test is only reported. The final answer of every image and the chosen delta are saved here;
scripts/09_make_submission.py turns them into the submission files.

It also prints a DIAGNOSTIC on validation: how often the right arrangement was available, and how
often NCC ranks it first (tells us whether a learned polymorph classifier would still be needed).
The diagnostic uses the true answers; the decision does not.

Run from the project folder:   python scripts/19_polymorph_check.py           (~30-60 min)
Quick try:                     python scripts/19_polymorph_check.py --limit 20
Needs: data parquet, outputs of 07, 13, 15.
Writes outputs/19_polymorph_check/{per_image.csv, chosen.json, summary.txt}
(a --limit run writes to outputs/19_polymorph_check/quick/ so the full results are never overwritten).
"""
import argparse
import glob
import io
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jarvis.core.atoms import Atoms
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor
from src.structure_utils import parse_answer, formula_from_question, atoms_to_answer, write_submission
from src.templates import TemplatePool, shape_family
from src import stem_physics_check as psc

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None, help="only N images per split (quick try)")
ap.add_argument("--max_alts", type=int, default=8, help="distinct arrangements scored per image")
ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
ap.add_argument("--device", default="auto")
ap.add_argument("--max_move", type=float, default=1.5, help="17's relaxation limit (chosen on VAL)")
args = ap.parse_args()

OUT = ROOT / "outputs" / "19_polymorph_check" / ("quick" if args.limit else "")
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data" / "c2db_stem" / "data"
M = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)            # leaderboard settings
M_STRICT = StructureMatcher(stol=0.1, angle_tol=5, ltol=0.2)       # "same arrangement" for de-duplication

# ------------------------------------------------------------------ data
frames = {s: pd.concat([pd.read_parquet(f) for f in glob.glob(f"{DATA}/{s}-*.parquet")]) for s in ["train", "test"]}
truth, question, images = {}, {}, {}
for df in frames.values():
    for _, r in df.iterrows():
        truth[r.id], question[r.id] = r.answer, r.question
        x = r["image"]; raw = x["bytes"] if isinstance(x, dict) else x
        images[r.id] = np.array(Image.open(io.BytesIO(raw)).convert("L"), dtype=float)

# ------------------------------------------------------------------ rebuild the answer after energy + second opinion (same as 17)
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
print(f"answers after energy + second opinion rebuilt: val {len(ids['val'])}  test {len(ids['test'])}")

# template libraries: validation images never see validation structures (same rule as 05)
tr = frames["train"]
tr_f = tr.question.map(formula_from_question).tolist()
tr_atoms = [parse_answer(t) for t in tr.answer]
val_ids = set(res.loc[res.split == "val", "id"])
keep = [i not in val_ids for i in tr.id]
pool = {"val": TemplatePool([i for i, k in zip(tr.id, keep) if k], [f for f, k in zip(tr_f, keep) if k],
                            [a for a, k in zip(tr_atoms, keep) if k]),
        "test": TemplatePool(tr.id, tr_f, tr_atoms)}


# ------------------------------------------------------------------ alternative arrangements
def on_our_tile(t, cur):
    """Template arrangement t placed on our tile: a, b, gamma, c from cur; heights kept in Angstrom."""
    ct, cc = t.lattice.abc[2], cur.lattice.abc[2]
    f = np.array(t.frac_coords, float).copy()
    zA = (f[:, 2] - f[:, 2].mean()) * ct
    f[:, 2] = 0.5 + zA / cc
    return Atoms(lattice_mat=cur.lattice_mat, coords=f % 1.0, elements=list(t.elements), cartesian=False)


def alternatives(cur, formula, sp):
    n, fam = len(cur.elements), shape_family(cur.lattice.angles[2])
    cur_p, out = cur.pymatgen_converter(), []
    for _, t, _ in pool[sp].candidates(formula):
        if len(t.elements) != n or shape_family(t.lattice.angles[2]) != fam:
            continue
        if sorted(t.elements) != sorted(cur.elements):
            continue
        alt = on_our_tile(t, cur)
        p = alt.pymatgen_converter()
        if M_STRICT.fit(p, cur_p) or any(M_STRICT.fit(p, q.pymatgen_converter()) for q in out):
            continue
        out.append(alt)
        if len(out) >= args.max_alts:
            break
    return out


def ncc_score(job):
    """Worker: NCC of each structure text against the image, tile fixed, pose fitted."""
    img, texts = job
    scores = []
    for tx in texts:
        try:
            _, q, _ = psc.refine(img, psc.parse_answer(tx), fit_cell=False)
        except Exception:
            q = -1.0
        scores.append(float(q))
    return scores


jobs, meta = [], []
for sp in ["val", "test"]:
    for i in tqdm(ids[sp], desc=f"arrangements {sp}"):
        f = formula_from_question(question[i])
        alts = alternatives(pred[i], f, sp)
        meta.append((sp, i, alts))
        jobs.append((images[i], [atoms_to_answer(pred[i])] + [atoms_to_answer(a) for a in alts]))
print(f"scoring {sum(len(j[1]) for j in jobs)} structures with {args.workers} workers ...")
# 'fork': Python 3.14 defaults to 'forkserver', which re-runs this whole script in every worker
with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as ex:
    scored = list(tqdm(ex.map(ncc_score, jobs, chunksize=4), total=len(jobs), desc="NCC"))

# ------------------------------------------------------------------ height relaxation (as chosen in 17)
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
    return new if np.linalg.norm(df @ np.array(atoms.lattice_mat), axis=1).max() <= args.max_move else atoms


def rmsd(a, i):
    d = M.get_rms_dist(a.pymatgen_converter(), parse_answer(truth[i]).pymatgen_converter())
    return None if d is None else float(d[0])


rows, final = [], {}
for (sp, i, alts), sc in tqdm(list(zip(meta, scored)), desc="relax + score"):
    q_cur, q_alts = sc[0], sc[1:]
    best = int(np.argmax(q_alts)) if q_alts else None
    relaxed = relax_z(pred[i])
    alt_r = relax_z(alts[best]) if best is not None else None
    r = dict(id=i, split=sp, formula=formula_from_question(question[i]), n_alts=len(alts),
             ncc_cur=q_cur, ncc_best_alt=q_alts[best] if q_alts else None,
             gain=(q_alts[best] - q_cur) if q_alts else None,
             rmsd_relaxed=rmsd(relaxed, i), rmsd_alt=rmsd(alt_r, i) if alt_r is not None else None,
             right_available=None, ncc_picks_right=None)
    # diagnostic only (uses the truth): was the right arrangement among the candidates, and ranked first by NCC?
    if alts:
        tp = parse_answer(truth[i]).pymatgen_converter()
        good = [M_STRICT.fit(s.pymatgen_converter(), tp) for s in [pred[i]] + alts]
        r["right_available"] = any(good)
        r["ncc_picks_right"] = bool(good[int(np.argmax(sc))]) if any(good) else None
    r["answer_relaxed"] = atoms_to_answer(relaxed)                         # our answer, heights relaxed
    r["answer_alt_relaxed"] = atoms_to_answer(alt_r) if alt_r is not None else None   # best arrangement, relaxed
    rows.append(r)
    final[i] = (relaxed, alt_r)
d = pd.DataFrame(rows)
d.to_csv(OUT / "per_image.csv", index=False)


# ------------------------------------------------------------------ choose delta on VALIDATION
def evaluate(sp, delta):
    g = d[d.split == sp]
    sw = g.gain.notna() & (g.gain > delta)
    r = g.rmsd_relaxed.where(~sw, g.rmsd_alt)
    m = r.notna()
    return dict(match=m.mean(), RMSD=r[m].mean(), switched=int(sw.sum()))


grid = []
for delta in [0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, float("inf")]:
    grid.append(dict(delta=delta, **{f"val_{k}": v for k, v in evaluate("val", delta).items()},
                     **{f"test_{k}": v for k, v in evaluate("test", delta).items()}))
grid = pd.DataFrame(grid).round(4)
base = grid[grid.delta == float("inf")].iloc[0]                       # inf = never switch
okg = grid[grid.val_match >= base.val_match - 1e-9]
best = okg.loc[okg.val_RMSD.idxmin()]
chosen = best.delta if best.val_RMSD < base.val_RMSD else float("inf")

v = d[(d.split == "val") & d.right_available.notna()]
lines = ["DIAGNOSTIC on VALIDATION (uses the truth; not used for the decision)",
         f"  images with at least one alternative arrangement: {len(v)} of {(d.split == 'val').sum()}",
         f"  right arrangement among ours + alternatives:      {int(v.right_available.sum())}",
         f"  ... and NCC ranks it first:                       {int(v.ncc_picks_right.fillna(False).sum())}",
         "", "delta grid (switch if best alternative's NCC > ours + delta; inf = never switch)",
         grid.to_string(index=False), "",
         f"chosen on VALIDATION: delta = {chosen}" + ("  (no switch beat 'never switch' on val)" if chosen == float("inf") else "")]
txt = "\n".join(lines)
print("\n" + txt)
(OUT / "summary.txt").write_text(txt + "\n")

import json
(OUT / "chosen.json").write_text(json.dumps({"delta": None if chosen == float("inf") else float(chosen),
                                             "max_move_A": args.max_move, "max_alts": args.max_alts}, indent=1))
print(f"\nsaved final answers + chosen delta to {OUT}/  ->  next: python scripts/09_make_submission.py")