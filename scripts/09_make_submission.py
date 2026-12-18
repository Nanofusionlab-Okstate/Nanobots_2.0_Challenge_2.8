"""
09_make_submission.py -- build the submission files from our final pipeline, and print how each stage
of the pipeline scores (the "baseline -> final" table in the README).

Stages (each one adds a step to the one before; every setting was chosen on VALIDATION only):
  templates   CNN tile (03) + closest template from the library (05)
  simulation  + forward STEM simulation: candidates scored against the image, tile refined (07)
  energy      + MACE energy decides which element sits on which site (13, margin 0.1 eV/atom)
  vlm         + fine-tuned vision-language model as a second opinion (15, dq 0.05, margin 0.2 eV/atom)
  final       + polymorph check (1T/2H, Janus orderings; delta chosen in 19)
              + height relaxation with MACE (z only, tile fixed, max move 1.5 A; chosen in 17)

What it writes:
  submission/                       the FINAL stage (what we submit), named as in jarvis_leaderboard AtomGen
      AI-AtomGen-stem-c2db-test-rmse.csv.zip          benchmark c2db_stem   (full structures, RMSD)
      AI-AtomGen-stem_a-c2db-test-mae.csv.zip         benchmark c2db_stem_a (lattice a, MAE)
      AI-AtomGen-stem_{b,c,alpha,beta,gamma}-c2db-test-mae.csv.zip   the other lattice parameters
      metadata.json                   contribution description (fill in author_email)
      the RMSD and a files unzipped (.csv), only for reading: upload the .zip files
      predictions_test.csv          id + predicted structure text
      scores.csv, README.txt        validation and test scores
  outputs/09_make_submission/
      stages.csv                    match rate, RMSD, MAE(a) of every stage on validation and test
      <stage>/                      submission files of an earlier stage (only with --stage <stage>)

Scoring is the leaderboard's: pymatgen StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3),
RMSD averaged over matched images, MAE of lattice a over all images.

Run from the project folder:   python scripts/09_make_submission.py
An earlier stage only:         python scripts/09_make_submission.py --stage vlm
Needs: data parquet and the outputs of 05, 07, 13, 15, 19 (stages whose inputs are missing are skipped).
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jarvis.core.atoms import Atoms
from pymatgen.analysis.structure_matcher import StructureMatcher
from src.structure_utils import parse_answer, atoms_to_answer, write_submission

STAGES = ["templates", "simulation", "energy", "vlm", "final"]
ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="final", choices=STAGES, help="which stage to write (default: final)")
ap.add_argument("--no_table", action="store_true", help="skip scoring the other stages")
# settings chosen on VALIDATION in the scripts named (kept here so this script is self-contained)
ap.add_argument("--energy_margin", type=float, default=0.1, help="13: switch element order if lower by > margin eV/atom")
ap.add_argument("--vlm_dq", type=float, default=0.05, help="15: VLM answer may score at most dq lower ...")
ap.add_argument("--vlm_margin", type=float, default=0.2, help="15: ... and must be lower in energy by > margin eV/atom")
args = ap.parse_args()

OUT = ROOT / "submission"
TAB = ROOT / "outputs" / "09_make_submission"
TAB.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data" / "c2db_stem" / "data"
M = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)           # same settings as the leaderboard

truth = {}
for s in ["train", "test"]:
    for f in sorted(glob.glob(f"{DATA}/{s}-*.parquet")):           # every shard
        d = pd.read_parquet(f, columns=["id", "answer"])
        truth.update(zip(d.id, d.answer))

res = pd.read_csv(ROOT / "outputs" / "07_physics_check" / "physics_check_per_image.csv")
split_of = dict(zip(res.id, res.split))
F13 = ROOT / "outputs" / "13_energy_pick" / "energy_per_image.csv"
F15 = ROOT / "outputs" / "15_add_vlm_candidate" / "per_image.csv"
F19 = ROOT / "outputs" / "19_polymorph_check" / "per_image.csv"
J19 = ROOT / "outputs" / "19_polymorph_check" / "chosen.json"


def from_text(col):
    return {i: parse_answer(t) for i, t in zip(res.id, res[col]) if isinstance(t, str)}


# ------------------------------------------------------------------ the stages
def build(stage):
    """Predicted structure of every image at this stage, or None if an input file is missing."""
    if stage == "templates":
        return from_text("v1")
    if stage == "simulation":
        return from_text("v3")
    if stage in ("energy", "vlm"):
        if not F13.exists() or (stage == "vlm" and not F15.exists()):
            return None
        sim = from_text("v3")
        pred = dict(sim)
        for i, g in pd.read_csv(F13).groupby("id", sort=False):
            g = g.reset_index(drop=True)
            best = g.energy.idxmin() if g.energy.notna().all() else 0
            k = best if g.energy[0] - g.energy[best] > args.energy_margin else 0
            a = sim[i]
            pred[i] = Atoms(lattice_mat=a.lattice_mat, coords=a.frac_coords,
                            elements=g.elements[k].split(), cartesian=False)
        if stage == "vlm":
            per = pd.read_csv(F15)
            ok = per.score_alt.notna() & per.energy_alt.notna()
            use = ok & (per.score_alt >= per.score_v4 - args.vlm_dq) & (per.energy_alt < per.energy_v4 - args.vlm_margin)
            for _, r in per[use].iterrows():
                a = parse_answer(r.alt_text)
                pred[r.id] = Atoms(lattice_mat=a.lattice_mat, coords=a.frac_coords,
                                   elements=r.alt_elements.split(), cartesian=False)
        return pred
    # final: answers saved by 19 (polymorph check + height relaxation)
    if not F19.exists() or not J19.exists():
        return None
    d = pd.read_csv(F19)
    if "answer_relaxed" not in d:
        sys.exit("outputs/19_polymorph_check/per_image.csv is from an older version of script 19 "
                 "(no saved answers). Run it again:  python scripts/19_polymorph_check.py")
    delta = json.loads(J19.read_text())["delta"]
    pred = {}
    for _, r in d.iterrows():
        switch = delta is not None and pd.notna(r.gain) and r.gain > delta and isinstance(r.answer_alt_relaxed, str)
        pred[r.id] = parse_answer(r.answer_alt_relaxed if switch else r.answer_relaxed)
    return pred


def score(pred, split):
    ids = [i for i in pred if split_of.get(i) == split and i in truth]
    rms, err = [], []
    for i in ids:
        t = parse_answer(truth[i])
        d = M.get_rms_dist(pred[i].pymatgen_converter(), t.pymatgen_converter())
        if d is not None:
            rms.append(d[0])
        err.append(abs(pred[i].lattice.abc[0] - t.lattice.abc[0]))
    return dict(images=len(ids), match_rate=round(len(rms) / len(ids), 4),
                rmsd_matched=round(float(np.mean(rms)), 4), MAE_a=round(float(np.mean(err)), 4))


# ------------------------------------------------------------------ score every stage
rows, preds = [], {}
for st in (STAGES if not args.no_table else [args.stage]):
    p = build(st)
    if p is None:
        print(f"{st:11s} skipped (its input files are missing)")
        continue
    preds[st] = p
    for sp in ["val", "test"]:
        rows.append(dict(stage=st, split=sp, **score(p, sp)))
        print(f"{st:11s} {sp:5s} " + "  ".join(f"{k} {v}" for k, v in rows[-1].items() if k not in ("stage", "split")))
tab = pd.DataFrame(rows)
if not args.no_table:
    tab.to_csv(TAB / "stages.csv", index=False)
    print("\n=== every stage (targets: MAE_a < 0.3 A, RMSD < 0.1) ===")
    print(tab.pivot(index="stage", columns="split", values=["match_rate", "rmsd_matched", "MAE_a"])
             .reindex([s for s in STAGES if s in preds]).to_string())

# ------------------------------------------------------------------ write the chosen stage
if args.stage not in preds:
    sys.exit(f"stage '{args.stage}' cannot be built: run the step that makes its input first")
pred = preds[args.stage]
out = OUT if args.stage == "final" else TAB / args.stage
out.mkdir(parents=True, exist_ok=True)
test_ids = [i for i in pred if split_of.get(i) == "test" and i in truth]
write_submission(test_ids, [parse_answer(truth[i]) for i in test_ids], [pred[i] for i in test_ids], out_dir=out)
import zipfile
# leaderboard file names (jarvis_leaderboard contributions use AI-AtomGen-stem*-c2db-test-*.csv.zip)
OLD_NEW = {"AI-AtomGen-structure-c2db_stem-test-rmse.csv": "AI-AtomGen-stem-c2db-test-rmse.csv",
           "AI-AtomGen-structure_a-c2db_stem-test-mae.csv": "AI-AtomGen-stem_a-c2db-test-mae.csv"}
for old, new in OLD_NEW.items():
    with zipfile.ZipFile(out / f"{old}.zip") as zf:
        data = zf.read(zf.namelist()[0])
    (out / f"{old}.zip").unlink()
    with zipfile.ZipFile(out / f"{new}.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(new, data)
    (out / new).write_bytes(data)                       # plain .csv copy to read (upload only the .zip files)
for f in out.glob("AI-AtomGen-structure*"):              # copies under the old names, from earlier runs
    f.unlink()
# the other lattice parameters: one MAE file each, as in the leaderboard
true_lat = {i: parse_answer(truth[i]).lattice for i in test_ids}
for k, par in enumerate(["b", "c", "alpha", "beta", "gamma"]):
    get = (lambda L, j=k + 1: L.abc[j]) if par in ("b", "c") else (lambda L, j=k - 2: L.angles[j])
    name = f"AI-AtomGen-stem_{par}-c2db-test-mae.csv"
    df = pd.DataFrame(dict(id=test_ids, target=[round(get(true_lat[i]), 4) for i in test_ids],
                           prediction=[round(get(pred[i].lattice), 4) for i in test_ids]))
    with zipfile.ZipFile(out / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(name, df.to_csv(index=False))
    print(f"  MAE {par:5s} {float((df.prediction - df.target).abs().mean()):.4f}")
meta = {"model_name": "Nanobots2.0-STEM2Structure",
        "project_url": "https://github.com/Nanofusionlab-Okstate/Nanobots_2.0_Challenge_2.8",
        "date_submitted": "12-17-2026", "author_email": "", "database_version": "10-26-2026",
        "team_name": "Nanobots 2.0 (Oklahoma State University)", "language": "python", "os": "linux",
        "software_used": "torch,timm,pymatgen,jarvis-tools,mace-torch,ase,transformers,peft,scipy",
        "hardware_used": "NVIDIA RTX 5090 (32 GB), WSL2 Ubuntu",
        "git_url": ["https://github.com/Nanofusionlab-Okstate/Nanobots_2.0_Challenge_2.8"],
        "base_model": "ResNet-34 (timm) + Qwen/Qwen2.5-VL-7B-Instruct (LoRA) + MACE-MP-0 small",
        "time_taken_seconds": {f.name: "" for f in sorted(out.glob("AI-AtomGen-stem*.csv.zip"))}}
mf = out / "metadata.json"
if mf.exists():                                          # keep fields filled in by hand (e.g. author_email)
    old = json.loads(mf.read_text())
    meta.update({k: v for k, v in old.items() if v and k != "time_taken_seconds"})
mf.write_text(json.dumps(meta, indent=4))
pd.DataFrame(dict(id=test_ids, prediction=[atoms_to_answer(pred[i]) for i in test_ids])).to_csv(
    out / "predictions_test.csv", index=False)
sc = tab[tab.stage == args.stage].drop(columns="stage")
sc.to_csv(out / "scores.csv", index=False)
steps = {"templates": "CNN lattice + template library",
         "simulation": "CNN lattice + template library + forward STEM simulation",
         "energy": "... + MACE energy for element order",
         "vlm": "... + fine-tuned vision-language model as a second opinion",
         "final": "CNN lattice + template library + forward STEM simulation + MACE element order "
                  "+ vision-language second opinion + polymorph check + MACE height relaxation"}
(out / "README.txt").write_text(
    "Team B (Nanobots 2.0), Mic Hackathon 3, Challenge 2.8: atomic structure from STEM images\n"
    f"Pipeline: {steps[args.stage]}\n\n" + sc.to_string(index=False) + "\n\n"
    "Scoring: pymatgen StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3); RMSD averaged over matched images;\n"
    "MAE of lattice a over all images. Every setting was chosen on the validation split (315 images, split by\n"
    "material); the test split (352 images) was never used to choose anything.\n")
print(f"\nwrote {len(test_ids)} test predictions ({args.stage}) to {out}/", *sorted(p.name for p in out.iterdir()), sep="\n  ")
