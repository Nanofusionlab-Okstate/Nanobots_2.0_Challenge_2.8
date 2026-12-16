"""
05_build_candidates.py -- first real submission (v1): CNN tile prediction + training templates.

For every image (the 315 validation images and the 352 test images):
  1. candidates  = ALL training structures with the same formula, or the same formula shape with
                   the elements swapped. Nothing is thrown away (the formula may be the reduced one,
                   so the real tile can hold 2x or 4x the atoms; and the CNN's shape can be wrong).
  2. sort        = candidates whose tile shape (hexagonal / rectangular) matches the CNN's come first,
                   then the ones whose sides a, b are closest to the CNN's predicted sides
  3. pick        = the first candidate after sorting
  4. size        = resize a and b by the same factor, to a blend of the CNN's a and the template's a.
                   The blend weight w (0 = template only, 1 = CNN only) is CHOSEN ON VALIDATION ONLY.
  5. write       = submission files for test, the v1 prediction per image as answer text
                   (predictions_v1.csv) and the top-30 candidates per image, already resized
                   (candidates_ranked.csv, input for 06 and 07)

Validation images only get templates from the OTHER training materials (never their own answer).

Needs: outputs/03_train_lattice_cnn/predictions_val_test.csv  (run 03 first)
Run from the project folder:   python scripts/05_build_candidates.py
Outputs go to outputs/05_build_candidates/
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "05_build_candidates"
OUT.mkdir(parents=True, exist_ok=True)

from pymatgen.analysis.structure_matcher import StructureMatcher
from src.structure_utils import parse_answer, formula_from_question, write_submission, atoms_to_answer
from src.templates import TemplatePool, shape_family, rescale

TOP_K = 30
MATCHER = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)   # same settings as the leaderboard
DATA = ROOT / "data" / "c2db_stem" / "data"

train = pd.read_parquet(glob.glob(f"{DATA}/train-*.parquet")[0])
test = pd.read_parquet(glob.glob(f"{DATA}/test-*.parquet")[0])
pred = pd.read_csv(ROOT / "outputs" / "03_train_lattice_cnn" / "predictions_val_test.csv")
train_atoms = [parse_answer(t) for t in train["answer"]]
train_f = train["question"].map(formula_from_question).tolist()

val_ids = set(pred.loc[pred.split == "val", "id"])
in_val = train["id"].isin(val_ids).values
pool_for_val = TemplatePool(train["id"][~in_val], [f for f, v in zip(train_f, in_val) if not v],
                            [a for a, v in zip(train_atoms, in_val) if not v])
pool_for_test = TemplatePool(train["id"], train_f, train_atoms)

# the images to predict: validation (from train) and test
rows = []
for split, df, pool in [("val", train[in_val], pool_for_val), ("test", test, pool_for_test)]:
    p = pred[pred.split == split].set_index("id").drop(columns=["split"])
    for _, r in df.iterrows():
        rows.append(dict(split=split, id=r["id"], formula=formula_from_question(r["question"]),
                         true=parse_answer(r["answer"]), pool=pool, **p.loc[r["id"]].to_dict()))
print(f"images: val {sum(r['split']=='val' for r in rows)}  test {sum(r['split']=='test' for r in rows)}")


def side_distance(t, pa, pb):
    """How far a template's sides are from the predicted sides (order-free: a/b naming varies)."""
    ta, tb = t.lattice.abc[0], t.lattice.abc[1]
    return min(abs(ta - pa) + abs(tb - pb), abs(ta - pb) + abs(tb - pa))


# ------------------------------------------------------------------ candidates + pick
top_cands, picks = [], []
for r in tqdm(rows, desc="candidates"):
    fam = shape_family(r["pred_gamma"])
    cands = r["pool"].candidates(r["formula"], family=fam)
    # shape first (CNN's guessed family on top), then closest sides
    cands.sort(key=lambda c: (shape_family(c[1].lattice.angles[2]) != fam,
                              side_distance(c[1], r["pred_a"], r["pred_b"])))
    top_cands.append(cands[:TOP_K])
    picks.append(cands[0][1] if cands else None)
n_none = sum(p is None for p in picks)
print(f"images with no candidate at all: {n_none}")


# ------------------------------------------------------------------ size: choose the blend on VAL
def a_target(r, t, w):
    """Blend of the CNN's a and the template's a. The CNN's a/b naming may differ from the
    template's, so use the CNN side closest to the template's a."""
    cnn_a = min((r["pred_a"], r["pred_b"]), key=lambda x: abs(x - t.lattice.abc[0]))
    return w * cnn_a + (1 - w) * t.lattice.abc[0]


def evaluate(split, w, with_rmsd=False):
    errs, rms, n = [], [], 0
    for r, t in zip(rows, picks):
        if r["split"] != split:
            continue
        n += 1
        if t is None:
            continue
        s = rescale(t, a_target(r, t, w))
        errs.append(abs(s.lattice.abc[0] - r["true"].lattice.abc[0]))
        if with_rmsd:
            d = MATCHER.get_rms_dist(s.pymatgen_converter(), r["true"].pymatgen_converter())
            rms.append(None if d is None else d[0])
    out = {"MAE_a": float(np.mean(errs))}
    if with_rmsd:
        m = [x for x in rms if x is not None]
        out.update(match_rate=len(m) / n, rmsd_matched=float(np.mean(m)) if m else None)
    return out


grid = [round(x, 1) for x in np.arange(0, 1.01, 0.1)]
val_curve = {w: evaluate("val", w)["MAE_a"] for w in grid}
best_w = min(val_curve, key=val_curve.get)
print("\nlattice-a error on VAL for each blend weight w (0 = template size, 1 = CNN size):")
for w, e in val_curve.items():
    print(f"  w={w:.1f}  MAE_a={e:.3f}{'   <- chosen' if w == best_w else ''}")

# ------------------------------------------------------------------ final scores
summary = []
for split in ["val", "test"]:
    for name, w in [("template size", 0.0), ("CNN size", 1.0), (f"blend w={best_w}", best_w)]:
        m = evaluate(split, w, with_rmsd=True)
        summary.append(dict(split=split, sizing=name, **m))
summary = pd.DataFrame(summary).round(4)
summary.to_csv(OUT / "summary.csv", index=False)
print("\n=== v1 (no filters, sorted by shape then size) (targets: MAE_a < 0.3, RMSD < 0.1) ===")
print(summary.to_string(index=False))
print("previous v1 on val: match 0.5587, RMSD 0.1307, MAE_a 0.357")
print("baseline on test: match 0.46, RMSD 0.155, MAE_a 0.51")

# ------------------------------------------------------------------ candidates + v1 predictions as text
cand_rows, pred_rows = [], []
for r, cands in zip(rows, top_cands):
    for rank, (ti, t, how) in enumerate(cands):
        s = rescale(t, a_target(r, t, best_w))
        cand_rows.append(dict(id=r["id"], split=r["split"], rank=rank, train_index=ti,
                              template_id=r["pool"].ids[ti], how=how,
                              cand_a=s.lattice.abc[0], cand_b=s.lattice.abc[1],
                              cand_gamma=s.lattice.angles[2], answer_text=atoms_to_answer(s)))
        if rank == 0:
            pred_rows.append(dict(id=r["id"], split=r["split"], prediction=atoms_to_answer(s)))
pd.DataFrame(cand_rows).to_csv(OUT / "candidates_ranked.csv", index=False)
pd.DataFrame(pred_rows).to_csv(OUT / "predictions_v1.csv", index=False)

# ------------------------------------------------------------------ submission files (test)
ids, targets, preds = [], [], []
for r, t in zip(rows, picks):
    if r["split"] == "test" and t is not None:
        ids.append(r["id"]); targets.append(r["true"]); preds.append(rescale(t, a_target(r, t, best_w)))
f1, f2, _ = write_submission(ids, targets, preds, out_dir=OUT)
print(f"\nsubmission (v1) uses blend w={best_w}, chosen on validation only.")
print("wrote:", f1, f2, OUT / "predictions_v1.csv", OUT / "candidates_ranked.csv", OUT / "summary.csv", sep="\n  ")