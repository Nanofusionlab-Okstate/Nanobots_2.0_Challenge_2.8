"""
02_upper_bound_tests.py -- "cheat" experiments that use the TRUE answers to find out where the
points are. Not a submission: it tells us what each part of our model is worth before we build it.

Experiments (all use training structures as templates, like the baseline):
  E0  baseline: template chosen by formula, its own lattice              (what we have)
  E1  + true tile shape only (true gamma)                                (what a perfect shape classifier adds)
  E2  + true a, b and gamma                                              (what a perfect size + shape CNN adds)
  E3  + true a, b, c and gamma                                           (does the vacuum height c matter?)
  E4  best template among candidates, its own lattice                    (what perfect template choice adds)
  E5  best template + true a, b, c, gamma                                (ceiling of the whole template approach)

Run from the project folder:   python scripts/02_upper_bound_tests.py
Outputs go to outputs/02_upper_bound_tests/   (takes a few minutes: E4/E5 try many templates)
"""
import glob
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Lattice
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "02_upper_bound_tests"
OUT.mkdir(parents=True, exist_ok=True)

from jarvis.core.atoms import Atoms
from pymatgen.analysis.structure_matcher import StructureMatcher
from src.structure_utils import parse_answer, formula_from_question

MAX_CANDIDATES = 40           # templates tried per test image in E4/E5 (closest in atom count first)
MATCHER = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)   # same settings as the leaderboard

DATA = ROOT / "data" / "c2db_stem" / "data"
train = pd.read_parquet(glob.glob(f"{DATA}/train-*.parquet")[0])
test = pd.read_parquet(glob.glob(f"{DATA}/test-*.parquet")[0])
train_atoms = [parse_answer(t) for t in train["answer"]]
test_atoms = [parse_answer(t) for t in test["answer"]]
train_f = train["question"].map(formula_from_question).tolist()
test_f = test["question"].map(formula_from_question).tolist()
red = lambda f: Composition(f).reduced_formula
anon = lambda f: Composition(f).anonymized_formula


# ------------------------------------------------------------------ helpers
def substitute(template, target_formula):
    """Same-shape template (e.g. AB2) -> swap in the target's elements, paired by amount then
    electronegativity (same rule as the baseline)."""
    tc, gc = Composition(target_formula), Composition(template.composition.reduced_formula)
    key = lambda c: sorted(c.items(), key=lambda kv: (kv[1], kv[0].X))
    mapping = {str(g): str(t) for (g, _), (t, _) in zip(key(gc), key(tc))}
    return Atoms(lattice_mat=template.lattice_mat, coords=template.frac_coords,
                 elements=[mapping.get(e, e) for e in template.elements], cartesian=False)


def with_lattice(atoms, a=None, b=None, c=None, gamma=None):
    """Same atoms (fractional coords), new lattice parameters where given."""
    pa, pb, pc = atoms.lattice.abc
    al, be, ga = atoms.lattice.angles
    lat = Lattice.from_parameters(a or pa, b or pb, c or pc, al, be, gamma or ga)
    return Atoms(lattice_mat=lat.matrix, coords=atoms.frac_coords,
                 elements=atoms.elements, cartesian=False)


def rms(pred, true):
    d = MATCHER.get_rms_dist(pred.pymatgen_converter(), true.pymatgen_converter())
    return None if d is None else d[0]


def medoid(cands):
    a = np.array([c.lattice.abc[0] for c in cands])
    return cands[int(np.argmin(abs(a - np.median(a))))]


by_red, by_anon = defaultdict(list), defaultdict(list)
for f, a in zip(train_f, train_atoms):
    by_red[red(f)].append(a)
    by_anon[anon(f)].append(a)


def candidates(f, true_natoms):
    """All templates for a test formula: same formula first, then same shape with elements swapped."""
    c = list(by_red.get(red(f), []))
    seen = {id(x) for x in c}
    c += [substitute(t, f) for t in by_anon.get(anon(f), []) if id(t) not in seen]
    c.sort(key=lambda t: abs(t.num_atoms - true_natoms))   # uses the true atom count (cheat)
    return c[:MAX_CANDIDATES]


def baseline_pick(f):
    if red(f) in by_red:
        return medoid(by_red[red(f)])
    if anon(f) in by_anon:
        return substitute(medoid(by_anon[anon(f)]), f)
    return None


# ------------------------------------------------------------------ run
rows = []
for i, (f, true) in enumerate(tqdm(list(zip(test_f, test_atoms)), desc="test images")):
    ta, tb, tc = true.lattice.abc
    tg = true.lattice.angles[2]
    base = baseline_pick(f)
    preds = {}
    if base is not None:
        preds["E0"] = base
        preds["E1"] = with_lattice(base, gamma=tg)
        preds["E2"] = with_lattice(base, a=ta, b=tb, gamma=tg)
        preds["E3"] = with_lattice(base, a=ta, b=tb, c=tc, gamma=tg)
    best4 = best5 = None
    for cand in candidates(f, true.num_atoms):
        r4 = rms(cand, true)
        if r4 is not None and (best4 is None or r4 < best4[0]):
            best4 = (r4, cand)
        c5 = with_lattice(cand, a=ta, b=tb, c=tc, gamma=tg)
        r5 = rms(c5, true)
        if r5 is not None and (best5 is None or r5 < best5[0]):
            best5 = (r5, c5)
    if best4: preds["E4"] = best4[1]
    if best5: preds["E5"] = best5[1]
    for exp in ["E0", "E1", "E2", "E3", "E4", "E5"]:
        p = preds.get(exp)
        rows.append({"id": test["id"].iloc[i], "experiment": exp,
                     "rms": rms(p, true) if p is not None else None,
                     "abs_err_a": abs(p.lattice.abc[0] - ta) if p is not None else None,
                     "has_prediction": p is not None})

df = pd.DataFrame(rows)
df.to_csv(OUT / "scores_per_test_image.csv", index=False)

names = {"E0": "baseline (formula only)", "E1": "+ true shape (gamma)", "E2": "+ true a, b, gamma",
         "E3": "+ true a, b, c, gamma", "E4": "best template, own lattice",
         "E5": "best template + true lattice (ceiling)"}
summary = (df.groupby("experiment")
             .agg(match_rate=("rms", lambda s: s.notna().mean()),
                  rmsd_matched=("rms", "mean"),
                  mae_a=("abs_err_a", "mean"))
             .round(4))
summary.insert(0, "what", summary.index.map(names))
summary.to_csv(OUT / "summary.csv")
print("\n=== UPPER-BOUND TESTS (targets: MAE_a < 0.3 A, RMSD < 0.1) ===")
print(summary.to_string())
print(f"\n(E4/E5 tried up to {MAX_CANDIDATES} templates per image; images with no template of the same "
      "formula or shape count as unmatched)")
print("wrote", OUT / "summary.csv", "and", OUT / "scores_per_test_image.csv")