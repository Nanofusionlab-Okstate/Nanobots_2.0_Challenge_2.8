"""Check: does the formula in the question give the true number of atoms in the tile?
Uses TRAINING data only."""
import sys
from pathlib import Path
import pandas as pd
from pymatgen.core import Composition

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.structure_utils import parse_answer, formula_from_question

df = pd.read_parquet("data/c2db_stem/data/train-00000-of-00001.parquet")

rows = []
for _, r in df.iterrows():
    formula = formula_from_question(r["question"])
    n_formula = int(round(Composition(formula).num_atoms))
    n_true = len(parse_answer(r["answer"]))
    rows.append((r["id"], formula, n_formula, n_true, n_true / n_formula))

out = pd.DataFrame(rows, columns=["id", "formula", "n_formula", "n_true", "multiplier"])
print("How many times bigger is the true tile than the formula?")
print(out["multiplier"].value_counts().sort_index())
print("\nFormula count is exactly right for:", f"{(out['multiplier'] == 1).mean():.1%}")
print("\nExamples where it's wrong:")
print(out[out["multiplier"] != 1].head(10).to_string(index=False))