"""
07_physics_check.py -- physics check and correction of our predictions (Evelyn's forward model).

For every image (validation and test):
  1. take the top-K candidate structures from 05 (already resized by the CNN)
  2. simulate each candidate's STEM image and score how well it matches the real image
     (1 = perfect; the pose -- rotation, mirror, shift -- is searched freely)
  3. keep the best-scoring candidate
  4. refine its a, b and gamma by fitting the simulated image to the real one
  5. keep the refined structure only if its score went up
  6. RESCUE: if the score is still below --rescue_below (default 0.9, i.e. probably the wrong
     arrangement), score up to --rescue_k candidates (default 30), refine the best, keep the best

It reports, on VALIDATION (choose settings here) and TEST (information only):
  v1  = 05's first candidate            (CNN + closest-size template)
  v2a = best candidate by physics score  (step 3)
  v2  = v2a after refining a, b, gamma   (step 5)
  v3  = v2 plus the rescue pass          (step 6)

The forward model is src/stem_physics_check.py (by Evelyn): Z^1.7 contrast, jarvis STEMConv
probe, 0.05 A per pixel (each image covers 12.8 A). It has no height information, so z and c
always come from the template.

Needs: outputs/05_build_candidates/candidates_ranked.csv (run 05 first)
Run from the project folder:   python scripts/07_physics_check.py
Quick test on 20 images:       python scripts/07_physics_check.py --limit 20
Outputs go to outputs/07_physics_check/
"""
import argparse
import glob
import io
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "07_physics_check"
OUT.mkdir(parents=True, exist_ok=True)

import src.stem_physics_check as psc
from src.structure_utils import parse_answer, write_submission

p = argparse.ArgumentParser()
p.add_argument("--k", type=int, default=3, help="candidates per image to check by simulation")
p.add_argument("--rescue_k", type=int, default=30, help="candidates to try when the score stays low")
p.add_argument("--rescue_below", type=float, default=0.9, help="physics score below which we rescue")
p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
p.add_argument("--limit", type=int, default=None, help="only the first N images per split (quick test)")
args = p.parse_args()

DATA = ROOT / "data" / "c2db_stem" / "data"


def to_text(s):
    """Evelyn's structure dict -> answer text in the dataset format."""
    a, b, c, al, be, g = s["cell"]
    lines = [f"{a:.4f} {b:.4f} {c:.4f}", f"{al:.3f} {be:.3f} {g:.3f}"]
    lines += [f"{e} {x:.4f} {y:.4f} {z:.4f}" for e, (x, y, z) in zip(s["el"], s["frac"])]
    return "\n".join(lines) + ". The miller index is (0 0 1)."


def _score(img, text):
    s = psc.parse_answer(text)
    try:
        _, q, pose = psc.refine(img, s, fit_cell=False)        # score with pose search
    except Exception:
        q, pose = -1.0, None
    return q, s, pose


def _refine(img, q, s, pose):
    if pose is None:
        return q, s
    try:
        fixed, q_fit, _ = psc.refine(img, s, pose=(q, *pose))
        if q_fit > q:
            return q_fit, fixed
    except Exception:
        pass
    return q, s


def check_one(job):
    """Runs in a worker process: physics-score the first K candidates, refine the best one;
    if the result still scores low, try more candidates (rescue)."""
    img_id, img, texts, k, rescue_k, rescue_below = job
    scored = [(*_score(img, t), i) for i, t in enumerate(texts[:k])]
    q_best, s_best, pose, i_best = max(scored, key=lambda x: x[0])
    q2, s2 = _refine(img, q_best, s_best, pose)
    out = dict(id=img_id, chosen_rank=i_best, score_v1=scored[0][0], score_best=q_best,
               score_refined=q2, v2a=to_text(s_best), v2=to_text(s2),
               rescued=False, chosen_rank_v3=i_best, score_v3=q2, v3=to_text(s2))
    if q2 < rescue_below and len(texts) > k:
        more = [(*_score(img, t), i) for i, t in enumerate(texts[k:rescue_k], start=k)]
        qb, sb, pb, ib = max(scored + more, key=lambda x: x[0])
        if ib != i_best:
            q3, s3 = _refine(img, qb, sb, pb)
            if q3 > q2:
                out.update(rescued=True, chosen_rank_v3=ib, score_v3=q3, v3=to_text(s3))
    return out


def load_images(split):
    df = pd.read_parquet(glob.glob(f"{DATA}/{split}-*.parquet")[0])
    imgs, truth = {}, {}
    for _, r in df.iterrows():
        x = r["image"]
        raw = x["bytes"] if isinstance(x, dict) else x
        imgs[r["id"]] = np.array(Image.open(io.BytesIO(raw)).convert("L"), dtype=float)
        truth[r["id"]] = r["answer"]
    return imgs, truth


if __name__ == "__main__":
    cands = pd.read_csv(ROOT / "outputs" / "05_build_candidates" / "candidates_ranked.csv")
    tr_img, tr_truth = load_images("train")
    te_img, te_truth = load_images("test")
    images, truth = {**tr_img, **te_img}, {**tr_truth, **te_truth}

    jobs, split_of = [], {}
    for split in ["val", "test"]:
        c = cands[(cands.split == split) & (cands["rank"] < max(args.k, args.rescue_k))]
        c = c.sort_values(["id", "rank"])
        ids = list(dict.fromkeys(c["id"]))[: args.limit]
        for i in ids:
            jobs.append((i, images[i], c.loc[c.id == i, "answer_text"].tolist(),
                         args.k, args.rescue_k, args.rescue_below))
            split_of[i] = split
    print(f"checking {len(jobs)} images: {args.k} candidates each, up to {args.rescue_k} when the "
          f"score stays below {args.rescue_below}, on {args.workers} CPU workers ...")

    t0, results = time.time(), []
    with ProcessPoolExecutor(args.workers) as ex:
        for n, res in enumerate(ex.map(check_one, jobs, chunksize=2), 1):
            results.append(res)
            if n % 25 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"  {n}/{len(jobs)} done, {el/60:.1f} min, about {el/n*(len(jobs)-n)/60:.1f} min left")
    res = pd.DataFrame(results)
    res["split"] = res.id.map(split_of)
    v1 = cands[cands["rank"] == 0].set_index("id")["answer_text"]
    res["v1"] = res.id.map(v1)
    res.to_csv(OUT / "physics_check_per_image.csv", index=False)

    # ---------------------------------------------------------------- score like the leaderboard
    from pymatgen.analysis.structure_matcher import StructureMatcher
    M = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
    for col in ["v1", "v2a", "v2", "v3"]:
        res["matched_" + col] = False
    rows = []
    for split in ["val", "test"]:
        r = res[res.split == split]
        if r.empty:
            continue
        for name, col in [("v1  (05: CNN + closest template)", "v1"),
                          ("v2a (best candidate by physics score)", "v2a"),
                          ("v2  (v2a + refined a, b, gamma)", "v2"),
                          ("v3  (v2 + rescue of low scores)", "v3")]:
            errs, rms = [], []
            for _, x in r.iterrows():
                t, pr = parse_answer(truth[x.id]), parse_answer(x[col])
                errs.append(abs(pr.lattice.abc[0] - t.lattice.abc[0]))
                d = M.get_rms_dist(pr.pymatgen_converter(), t.pymatgen_converter())
                rms.append(None if d is None else d[0])
            res.loc[r.index, "matched_" + col] = [v is not None for v in rms]
            m = [v for v in rms if v is not None]
            rows.append(dict(split=split, version=name, n=len(r), MAE_a=np.mean(errs),
                             match_rate=len(m) / len(r), rmsd_matched=np.mean(m) if m else None,
                             mean_physics_score={"v1": r.score_v1, "v2a": r.score_best,
                                                 "v2": r.score_refined, "v3": r.score_v3}[col].mean()))
    summary = pd.DataFrame(rows).round(4)
    res.to_csv(OUT / "physics_check_per_image.csv", index=False)
    print("\nDoes the physics score tell right from wrong? (v3, match rate by score band)")
    bands = pd.cut(res.score_v3, [-1, 0.5, 0.7, 0.9, 0.95, 1.01])
    print(res.groupby(["split", bands], observed=True)["matched_v3"].agg(["count", "mean"]).round(3).to_string())
    print("rescued images:", res.groupby("split").rescued.sum().to_dict())
    summary.to_csv(OUT / "summary.csv", index=False)
    print("\n=== PHYSICS CHECK (targets: MAE_a < 0.3, RMSD < 0.1) ===")
    print(summary.to_string(index=False))
    print("Choose settings using VAL only. TEST is reported for information.")

    # ---------------------------------------------------------------- submission v2 (test)
    t = res[res.split == "test"]
    if args.limit is None and len(t):
        f1, f2, _ = write_submission(t.id.tolist(), [parse_answer(truth[i]) for i in t.id],
                                     [parse_answer(x) for x in t.v3], out_dir=OUT)
        print("wrote submission v3:", f1, f2, sep="\n  ")
    print("wrote:", OUT / "physics_check_per_image.csv", OUT / "summary.csv", sep="\n  ")