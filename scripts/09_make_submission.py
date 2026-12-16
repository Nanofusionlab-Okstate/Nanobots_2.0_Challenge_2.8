"""
09_make_submission.py -- build the FINAL submission folder, with one last fix: the a/b naming.

1. Rebuild our final prediction for every image:
     v5 (default) = v4 + the fine-tuned VLM's answer where 15 chose it (needs 07, 13, 15)
     v4           = v3 + 13's energy pick of element order          (needs 07, 13)
2. a/b naming fix for RECTANGULAR tiles. Which side is called "a" is only a naming choice
   (the dataset has no fixed rule), but the leaderboard compares our a with the true a, so a
   swapped order counts as a lattice-a error even when the crystal is right. We rename by a
   proper 90-degree rotation (a' = b, b' = -a; each atom (x, y, z) -> (y, 1 - x, z)), so the
   crystal itself never changes (match and RMSD stay the same). Four rules are tried:
     keep         as predicted
     short_first  shorter side is a
     long_first   longer side is a
     follow_cnn   same order as our CNN's a and b (03 learned the dataset's order from the images)
   The rule is CHOSEN ON VALIDATION ONLY (lowest lattice-a MAE).
3. Score val and test like the leaderboard and write submission/ :
     AI-AtomGen-structure-c2db_stem-test-rmse.csv.zip, AI-AtomGen-structure_a-c2db_stem-test-mae.csv.zip,
     predictions_test.csv (id + answer text), README.txt (version, rule, scores)

Run from the project folder:   python scripts/09_make_submission.py               (v5)
                               python scripts/09_make_submission.py --version v4  (without the VLM)
"""
import argparse
import glob
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "submission"
OUT.mkdir(parents=True, exist_ok=True)

from jarvis.core.atoms import Atoms
from pymatgen.analysis.structure_matcher import StructureMatcher
from src.structure_utils import parse_answer, atoms_to_answer, write_submission

ap = argparse.ArgumentParser()
ap.add_argument("--version", default="v5", choices=["v4", "v5"])
ap.add_argument("--v4_margin", type=float, default=0.1, help="13's energy margin (chosen on VAL)")
ap.add_argument("--v5_dq", type=float, default=0.05, help="15's chosen dq (on VAL)")
ap.add_argument("--v5_margin", type=float, default=0.2, help="15's chosen margin (on VAL)")
ap.add_argument("--v5_dq_up", type=float, default=float("inf"), help="15's chosen dq_up (on VAL)")
args = ap.parse_args()

M = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)        # same settings as the leaderboard
DATA = ROOT / "data" / "c2db_stem" / "data"
truth = {}
for s in ["train", "test"]:
    d = pd.read_parquet(glob.glob(f"{DATA}/{s}-*.parquet")[0], columns=["id", "answer"])
    truth.update(zip(d.id, d.answer))

# ------------------------------------------------------------------ 1. final prediction per image
res = pd.read_csv(ROOT / "outputs" / "07_physics_check" / "physics_check_per_image.csv")
e13 = pd.read_csv(ROOT / "outputs" / "13_energy_pick" / "energy_per_image.csv")
split_of = dict(zip(res.id, res.split))
pred = {}
v3 = dict(zip(res.id, res.v3))
for i, g in e13.groupby("id", sort=False):
    g = g.reset_index(drop=True)
    best = g.energy.idxmin() if g.energy.notna().all() else 0
    k = best if g.energy[0] - g.energy[best] > args.v4_margin else 0
    a = parse_answer(v3[i])
    pred[i] = Atoms(lattice_mat=a.lattice_mat, coords=a.frac_coords,
                    elements=g.elements[k].split(), cartesian=False)
n_vlm = 0
if args.version == "v5":
    per = pd.read_csv(ROOT / "outputs" / "15_add_vlm_candidate" / "per_image.csv")
    ok = per.score_alt.notna() & per.energy_alt.notna()
    use = ok & ((per.score_alt > per.score_v4 + args.v5_dq_up)
                | ((per.score_alt >= per.score_v4 - args.v5_dq) & (per.energy_alt < per.energy_v4 - args.v5_margin)))
    for _, r in per[use].iterrows():
        a = parse_answer(r.alt_text)
        pred[r.id] = Atoms(lattice_mat=a.lattice_mat, coords=a.frac_coords,
                           elements=r.alt_elements.split(), cartesian=False)
        n_vlm += 1
print(f"{args.version}: {len(pred)} images ({n_vlm} use the VLM's answer)")


# ------------------------------------------------------------------ 2. a/b naming
def is_rect(a):
    return abs(a.lattice.angles[2] - 90) < 3 and abs(a.lattice.abc[0] - a.lattice.abc[1]) > 0.05


def rotate90(a):
    """Same crystal, sides renamed: a' = b, b' = -a, atom (x, y, z) -> (y, 1 - x, z)."""
    L = np.array(a.lattice_mat)
    newL = np.array([L[1], -L[0], L[2]])
    f = np.array(a.frac_coords)
    newf = np.stack([f[:, 1], (1 - f[:, 0]) % 1, f[:, 2]], 1)
    return Atoms(lattice_mat=newL, coords=newf, elements=list(a.elements), cartesian=False)


cnn = pd.read_csv(ROOT / "outputs" / "03_train_lattice_cnn" / "predictions_val_test.csv").set_index("id")


def apply_rule(i, a, rule):
    if not is_rect(a) or rule == "keep":
        return a
    pa, pb = a.lattice.abc[:2]
    if rule == "short_first":
        swap = pa > pb
    elif rule == "long_first":
        swap = pa < pb
    else:   # follow_cnn: put our sides in the same order as the CNN's a and b
        ca, cb = cnn.loc[i, "pred_a"], cnn.loc[i, "pred_b"]
        swap = abs(pa - cb) + abs(pb - ca) < abs(pa - ca) + abs(pb - cb)
    return rotate90(a) if swap else a


def mae_a(rule, split):
    ids = [i for i in pred if split_of.get(i) == split]
    return float(np.mean([abs(apply_rule(i, pred[i], rule).lattice.abc[0]
                              - parse_answer(truth[i]).lattice.abc[0]) for i in ids]))


RULES = ["keep", "short_first", "long_first", "follow_cnn"]
tab = pd.DataFrame([dict(rule=r, val_MAE_a=round(mae_a(r, "val"), 4)) for r in RULES])
print("\n=== a/b naming rule for rectangular tiles: lattice-a error on VALIDATION ===")
print(tab.to_string(index=False))
rule = tab.loc[tab.val_MAE_a.idxmin(), "rule"]
print(f"chosen on VAL: {rule}")
final = {i: apply_rule(i, a, rule) for i, a in pred.items()}

# ------------------------------------------------------------------ 3. score + write
rows = []
for s in ["val", "test"]:
    ids = [i for i in final if split_of.get(i) == s]
    rms, err, m = [], [], 0
    for i in ids:
        t = parse_answer(truth[i])
        d = M.get_rms_dist(final[i].pymatgen_converter(), t.pymatgen_converter())
        if d is not None:
            m += 1; rms.append(d[0])
        err.append(abs(final[i].lattice.abc[0] - t.lattice.abc[0]))
    rows.append(dict(split=s, images=len(ids), match_rate=round(m / len(ids), 4),
                     rmsd_matched=round(float(np.mean(rms)), 4), MAE_a=round(float(np.mean(err)), 4)))
score = pd.DataFrame(rows)
print(f"\n=== FINAL ({args.version}, a/b rule: {rule}) — targets: MAE_a < 0.3, RMSD < 0.1 ===")
print(score.to_string(index=False))

test_ids = [i for i in final if split_of.get(i) == "test"]
f1, f2, _ = write_submission(test_ids, [parse_answer(truth[i]) for i in test_ids],
                             [final[i] for i in test_ids], out_dir=OUT)
pd.DataFrame(dict(id=test_ids, prediction=[atoms_to_answer(final[i]) for i in test_ids])).to_csv(
    OUT / "predictions_test.csv", index=False)
score.to_csv(OUT / "scores.csv", index=False)
(OUT / "README.txt").write_text(
    f"Team B, Mic Hackathon 3, challenge 2.8 (STEM image -> 2D crystal structure)\n"
    f"Version: {args.version}  (v4 = CNN + templates + physics check + energy pick; "
    f"v5 = v4 + fine-tuned VLM answer as extra candidate)\n"
    f"a/b naming rule for rectangular tiles (chosen on validation): {rule}\n"
    f"Images using the VLM's answer: {n_vlm}\n\n" + score.to_string(index=False) + "\n\n"
    "Scoring: pymatgen StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3); RMSD over matched images.\n"
    "All settings were chosen on the validation split; test was never used to choose anything.\n")
print("\nwrote the submission folder:", OUT, *sorted(p.name for p in OUT.iterdir()), sep="\n  ")