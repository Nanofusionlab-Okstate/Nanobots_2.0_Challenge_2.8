"""
01_baseline_formula_lookup.py -- first sanity check + baseline submission (NO image used, NO model).

For each test record, predict the structure of a TRAINING record with the same chemical
formula (from the question). If no train record has that formula, use a training record with
the same "shape" of formula (e.g. AB2) and swap in the test elements.

This sets the floor every real model must beat, and checks the whole pipeline end to end:
parse -> predict -> score like the leaderboard -> write csv.zip.

Run from the project folder:   python scripts/01_baseline_formula_lookup.py
Outputs go to outputs/01_baseline_formula_lookup/
"""
import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # the project folder
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "01_baseline_formula_lookup"
OUT.mkdir(parents=True, exist_ok=True)
from collections import defaultdict
import numpy as np
import pandas as pd
from pymatgen.core import Composition
from jarvis.core.atoms import Atoms
from src.structure_utils import (parse_answer, formula_from_question, atoms_to_poscar,
                        score, write_submission)

DATA = ROOT / "data" / "c2db_stem" / "data"
train = pd.read_parquet(glob.glob(f"{DATA}/train-*.parquet")[0])
test = pd.read_parquet(glob.glob(f"{DATA}/test-*.parquet")[0])
print(f"train {len(train)}  test {len(test)}")

# --- 1. parse everything (any parse failure is printed, not hidden) -------------------------
def parse_split(df, name):
    out = []
    for _, r in df.iterrows():
        try:
            out.append(parse_answer(r["answer"]))
        except Exception as e:
            print(f"[{name}] parse failed for {r['id']}: {e}")
            out.append(None)
    return out

train_atoms, test_atoms = parse_split(train, "train"), parse_split(test, "test")
train["formula"] = train["question"].map(formula_from_question)
test["formula"] = test["question"].map(formula_from_question)
red = lambda f: Composition(f).reduced_formula
anon = lambda f: Composition(f).anonymized_formula

# --- 2. quick facts about the data -----------------------------------------------------------
a_tr = np.array([a.lattice.abc[0] for a in train_atoms if a is not None])
n_tr = np.array([a.num_atoms for a in train_atoms if a is not None])
c_tr = np.array([a.lattice.abc[2] for a in train_atoms if a is not None])
g_tr = np.array([round(a.lattice.angles[2]) for a in train_atoms if a is not None])
print(f"lattice a: min {a_tr.min():.2f}  median {np.median(a_tr):.2f}  max {a_tr.max():.2f} A")
print(f"lattice c: min {c_tr.min():.2f}  median {np.median(c_tr):.2f}  max {c_tr.max():.2f} A")
print(f"atoms per cell: min {n_tr.min()}  median {int(np.median(n_tr))}  max {n_tr.max()}")
print("most common gamma (deg):", pd.Series(g_tr).value_counts().head(5).to_dict())

base_id = lambda s: s.rsplit("_", 2)[0]          # 'MoSSe-de7ac5fc6945_1x1x1_001' -> 'MoSSe-de7ac5fc6945'
tr_ids, te_ids = set(train["id"].map(base_id)), set(test["id"].map(base_id))
print(f"unique materials: train {len(tr_ids)}, test {len(te_ids)}, "
      f"SAME material in both splits: {len(tr_ids & te_ids)}")
tr_red = set(train["formula"].map(red))
print(f"test records whose formula also appears in train: "
      f"{test['formula'].map(red).isin(tr_red).mean():.1%}")

# --- 3. retrieval baseline -------------------------------------------------------------------
by_red, by_anon = defaultdict(list), defaultdict(list)
for f, a in zip(train["formula"], train_atoms):
    if a is not None:
        by_red[red(f)].append(a); by_anon[anon(f)].append(a)

def substitute(template, target_formula):
    """Swap elements of a same-shape template (e.g. AB2) to the target's elements,
    pairing them by amount, then by electronegativity."""
    tc, gc = Composition(target_formula), Composition(template.composition.reduced_formula)
    key = lambda c: sorted(c.items(), key=lambda kv: (kv[1], kv[0].X))
    mapping = {str(g): str(t) for (g, _), (t, _) in zip(key(gc), key(tc))}
    return Atoms(lattice_mat=template.lattice_mat, coords=template.frac_coords,
                 elements=[mapping.get(e, e) for e in template.elements], cartesian=False)

def medoid(cands):
    """Pick the candidate whose lattice a is the median among candidates."""
    a = np.array([c.lattice.abc[0] for c in cands])
    return cands[int(np.argmin(abs(a - np.median(a))))]

preds, how = [], []
for f in test["formula"]:
    if red(f) in by_red:
        preds.append(medoid(by_red[red(f)])); how.append("same formula")
    elif anon(f) in by_anon:
        preds.append(substitute(medoid(by_anon[anon(f)]), f)); how.append("same shape, swapped")
    else:
        preds.append(medoid(list(by_red.values())[0])); how.append("no match (fallback)")
print("how predictions were made:", pd.Series(how).value_counts().to_dict())

# --- 4. score exactly like the leaderboard, and write the submission files -------------------
keep = [i for i, t in enumerate(test_atoms) if t is not None]
ids = test["id"].iloc[keep].tolist()
f1, f2, rmse_df = write_submission(ids, [test_atoms[i] for i in keep], [preds[i] for i in keep], out_dir=OUT)
metrics, per_id = score(rmse_df)
print("\n=== BASELINE (formula retrieval, no image) ===")
for k, v in metrics.items():
    print(f"  {k}: {v}")
print("targets: MAE_a < 0.3 A, RMSD < 0.1")
per_id.assign(how=[how[i] for i in keep]).to_csv(OUT / "scores_per_test_image.csv", index=False)
print("wrote:", f1, f2, OUT / "scores_per_test_image.csv", sep="\n  ")
