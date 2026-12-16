"""
04_predict_atom_count.py -- predict how many atoms the real tile holds.

The formula in the question is the REDUCED one (e.g. NiBr), but the real tile can hold
1x, 2x or 4x that many atoms (Ni2Br2 = 4 atoms). Picking a template with the wrong atom count
was the cause of 11 of our 37 unmatched validation images.

This script trains a small model (gradient boosting, from scikit-learn) that predicts the
multiplier m (1, 2, 4, ...) from:
  - chemistry of the formula: number of atoms and elements, atomic number, electronegativity,
    atomic radius (mean / min / max)
  - the tile: shape family and the tile AREA per formula unit. A tile that holds 2 formula units
    is roughly twice as big. For training structures we use the true tile (with a little noise);
    for validation and test images we use the tile predicted by our CNN (03).

Trained on the training split only (the 315 validation materials are left out).
Then: predicted atom count = m x atoms in the reduced formula.

Needs: outputs/03_train_lattice_cnn/predictions_val_test.csv  (run 03 first)
Run from the project folder:   python scripts/04_predict_atom_count.py
Outputs go to outputs/04_predict_atom_count/
  atom_count_val_test.csv   id, split, n_formula, pred_multiplier, pred_n_atoms, confidence
  summary.csv               accuracy on validation (and test, for information)
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "04_predict_atom_count"
OUT.mkdir(parents=True, exist_ok=True)

from src.structure_utils import parse_answer, formula_from_question
from src.templates import shape_family

DATA = ROOT / "data" / "c2db_stem" / "data"
FAMS = ["hex", "rect", "other"]
rng = np.random.default_rng(0)


def chem_features(formula):
    c = Composition(formula).reduced_composition
    els = [e for e in c.elements for _ in range(int(round(c[e])))]
    z = np.array([e.Z for e in els], float)
    x = np.array([e.X if e.X == e.X else 2.0 for e in els], float)          # nan -> 2.0
    r = np.array([float(e.atomic_radius or 1.5) for e in els], float)
    return dict(n_formula=len(els), n_elements=len(c.elements),
                z_mean=z.mean(), z_max=z.max(), z_min=z.min(),
                x_mean=x.mean(), x_spread=x.max() - x.min(),
                r_mean=r.mean(), r_max=r.max(), r_sum_sq=(r ** 2).sum())


def tile_features(a, b, gamma, n_formula, r_sum_sq):
    area = a * b * np.sin(np.radians(gamma))
    fam = shape_family(gamma)
    f = dict(area=area, area_per_fu=area / n_formula, area_vs_atoms=area / r_sum_sq,
             a=a, b=b, ratio=max(a, b) / min(a, b))
    f.update({f"fam_{k}": float(fam == k) for k in FAMS})
    return f


# ------------------------------------------------------------------ data
train = pd.read_parquet(glob.glob(f"{DATA}/train-*.parquet")[0], columns=["id", "question", "answer"])
test = pd.read_parquet(glob.glob(f"{DATA}/test-*.parquet")[0], columns=["id", "question", "answer"])
cnn = pd.read_csv(ROOT / "outputs" / "03_train_lattice_cnn" / "predictions_val_test.csv").set_index("id")
val_ids = set(cnn.index[cnn.split == "val"])

rows = []
for split_df, src in [(train, "train"), (test, "test")]:
    for _, r in split_df.iterrows():
        f = formula_from_question(r.question)
        t = parse_answer(r.answer)
        ch = chem_features(f)
        n_true = len(t.elements)
        split = "val" if r.id in val_ids else src
        if split == "train":
            a, b, _ = t.lattice.abc
            g = t.lattice.angles[2]
            noise = rng.normal(1, 0.04)           # the CNN's sizes are not exact; train for that
            a, b = a * noise, b * noise * rng.normal(1, 0.02)
        else:
            p = cnn.loc[r.id]
            a, b, g = p.pred_a, p.pred_b, p.pred_gamma
        rows.append(dict(id=r.id, split=split, n_true=n_true,
                         multiplier=int(round(n_true / ch["n_formula"])),
                         **ch, **tile_features(a, b, g, ch["n_formula"], ch["r_sum_sq"])))
df = pd.DataFrame(rows)
FEATS = [c for c in df.columns if c not in ("id", "split", "n_true", "multiplier")]

print("multipliers in training data:", df[df.split == "train"].multiplier.value_counts().sort_index().to_dict())

# ------------------------------------------------------------------ train (training split only)
tr = df[df.split == "train"]
model = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                       l2_regularization=1.0, random_state=0)
model.fit(tr[FEATS], tr.multiplier)

# ------------------------------------------------------------------ predict val + test
out = df[df.split != "train"].copy()
prob = model.predict_proba(out[FEATS])
out["pred_multiplier"] = model.classes_[prob.argmax(1)]
out["confidence"] = prob.max(1).round(3)
out["pred_n_atoms"] = out.pred_multiplier * out.n_formula
out[["id", "split", "n_formula", "pred_multiplier", "pred_n_atoms", "confidence"]].to_csv(
    OUT / "atom_count_val_test.csv", index=False)

summary = []
for split in ["val", "test"]:
    d = out[out.split == split]
    summary.append(dict(split=split, images=len(d),
                        accuracy=(d.pred_n_atoms == d.n_true).mean(),
                        always_x1_baseline=(d.n_formula == d.n_true).mean(),
                        accuracy_when_confident=(d[d.confidence >= 0.7].pred_n_atoms
                                                 == d[d.confidence >= 0.7].n_true).mean(),
                        share_confident=(d.confidence >= 0.7).mean()))
summary = pd.DataFrame(summary).round(3)
summary.to_csv(OUT / "summary.csv", index=False)
print("\n=== atom count: how often is our predicted number of atoms right? ===")
print(summary.to_string(index=False))
print("(always_x1_baseline = just using the formula's atom count; choose on VAL only)")
print("wrote:", OUT / "atom_count_val_test.csv", OUT / "summary.csv", sep="\n  ")