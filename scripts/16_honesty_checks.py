"""
16_honesty_checks.py -- is our score real? Checks for the usual mistakes, with numbers.

  1. Re-score the submitted test zip from scratch (fresh matcher, truth read from the parquet,
     not from our own files).
  2. Overlap: do any test materials (id) also appear in train? Does any test structure have an
     EXACT copy (same elements, same structure) in train?
  3. Image-blind guess: how well would we do from the FORMULA ALONE, without looking at the image?
     (a) first template in the library order, (b) a random template (expected value).
  4. Ceiling of the template approach: for how many test images does the library contain a
     template that matches at all (perfect choice)?
  5. Our final answer (v5) broken down by: formula seen in train or not, exact copy in train or not.

Run from the project folder:   python scripts/16_honesty_checks.py
Needs: data/c2db_stem/data/*.parquet and submission/AI-AtomGen-structure-c2db_stem-test-rmse.csv.zip
Writes outputs/16_honesty_checks/{per_image.csv, summary.txt}. Takes ~10-30 min (many matcher calls);
use --limit 50 for a quick try.
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition
from pymatgen.analysis.structure_matcher import StructureMatcher
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.structure_utils import parse_answer, formula_from_question, _to_pmg
from src.templates import TemplatePool

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None, help="only the first N test images (quick try)")
ap.add_argument("--max_candidates", type=int, default=60, help="templates tried per image for the ceiling")
args = ap.parse_args()

OUT = ROOT / "outputs" / "16_honesty_checks"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data" / "c2db_stem" / "data"
M = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)          # leaderboard settings
pmg = lambda a: a.pymatgen_converter()

train = pd.concat([pd.read_parquet(f, columns=["id", "question", "answer"]) for f in glob.glob(f"{DATA}/train-*.parquet")])
test = pd.concat([pd.read_parquet(f, columns=["id", "question", "answer"]) for f in glob.glob(f"{DATA}/test-*.parquet")])
if args.limit:
    test = test.head(args.limit)
train_f = train.question.map(formula_from_question).tolist()
train_atoms = [parse_answer(a) for a in train.answer]
pool = TemplatePool(train.id, train_f, train_atoms)
red = lambda f: Composition(f).reduced_formula
train_red = {red(f) for f in train_f}
mat = lambda i: i.rsplit("_", 2)[0]                       # "Se2W2-397012b6f7e4_1x1x1_001" -> material
train_mats = set(train.id.map(mat))

zipf = ROOT / "submission" / "AI-AtomGen-structure-c2db_stem-test-rmse.csv.zip"
sub = pd.read_csv(zipf).set_index("id")
print(f"train {len(train)}  test {len(test)}  submission rows {len(sub)}")

rows = []
rng = np.random.default_rng(0)
for _, r in tqdm(test.iterrows(), total=len(test)):
    f = formula_from_question(r.question)
    truth = pmg(parse_answer(r.answer))
    row = dict(id=r.id, formula=f, material_in_train=mat(r.id) in train_mats,
               formula_in_train=red(f) in train_red)
    # 1. our submitted answer, re-scored here
    if r.id in sub.index:
        d = M.get_rms_dist(_to_pmg(sub.loc[r.id, "prediction"]), truth)
        row.update(ours_matched=d is not None, ours_rmsd=None if d is None else d[0],
                   ours_err_a=abs(_to_pmg(sub.loc[r.id, "prediction"]).lattice.a - truth.lattice.a))
    # 2-4. templates from the formula alone
    cands = pool.candidates(f)                              # no image used: library order
    row["n_candidates"] = len(cands)
    hits = []
    for k, (i, s, how) in enumerate(cands[: args.max_candidates]):
        p = pmg(s)
        hit = M.fit(p, truth)
        hits.append(hit)
        if hit and how == "same formula" and sorted(map(str, p.species)) == sorted(map(str, truth.species)):
            row["exact_copy_in_train"] = True
    row["exact_copy_in_train"] = row.get("exact_copy_in_train", False)
    row["blind_first_matches"] = bool(hits[0]) if hits else False
    row["blind_random_expected"] = float(np.mean(hits)) if hits else 0.0
    row["ceiling_any_template"] = any(hits)
    rows.append(row)

d = pd.DataFrame(rows)
d.to_csv(OUT / "per_image.csv", index=False)

pct = lambda x: f"{100 * x.mean():.1f}%"
lines = [
    f"Test images checked: {len(d)}",
    "",
    "1. OUR SUBMISSION, re-scored from scratch",
    f"   match rate {pct(d.ours_matched)} | RMSD (matched only) {d.ours_rmsd.mean():.4f} | MAE a {d.ours_err_a.mean():.4f} Å",
    "",
    "2. OVERLAP WITH TRAINING",
    f"   test materials whose id also appears in train: {int(d.material_in_train.sum())}",
    f"   test formulas seen in train:                   {pct(d.formula_in_train)}",
    f"   test structures already in train (same formula + same structure):{pct(d.exact_copy_in_train)}",
    "",
    "3. IMAGE-BLIND GUESS (formula only, no image)",
    f"   first template in library order: {pct(d.blind_first_matches)}",
    f"   random template (expected):      {pct(d.blind_random_expected)}",
    "",
    f"4. CEILING: some template among the first {args.max_candidates} matches: {pct(d.ceiling_any_template)}",
    "",
    "5. OUR MATCH RATE BY GROUP",
]
for col in ["formula_in_train", "exact_copy_in_train"]:
    for v, g in d.groupby(col):
        lines.append(f"   {col} = {v!s:5}: {len(g):3d} images, our match {pct(g.ours_matched)}, "
                     f"image-blind first {pct(g.blind_first_matches)}")
txt = "\n".join(lines)
print("\n" + txt)
(OUT / "summary.txt").write_text(txt + "\n")
print("\nwrote", OUT / "per_image.csv", "and", OUT / "summary.txt")