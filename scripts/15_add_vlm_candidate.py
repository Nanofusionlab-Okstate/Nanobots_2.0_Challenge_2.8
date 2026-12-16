"""
15_add_vlm_candidate.py -- add the fine-tuned VLM's answer (12) as one more candidate for every image,
and let physics (image fit) and energy (MACE/CHGNet) decide between it and our v4.

Why: the VLM and our pipeline get DIFFERENT images right (validation: 11 images only the VLM matches,
59 only ours). The VLM can propose structures our template library missed; physics and energy
can tell which answer to trust.

For every image:
  1. start from v4 (07's physics-checked structure + 13's energy pick of element order)
  2. take the VLM's answer (from 12), if it has the right composition
  3. physics-check it like 07 does (score, then refine a, b, gamma against the image)
  4. let its equally-common elements trade places and keep the lowest-energy order (like 13)
  5. switch to it if EITHER its physics score is higher by more than dq_up,
     OR its score is not much worse (by at most dq) AND its energy per atom is lower by more than margin
dq_up, dq and margin are CHOSEN ON VALIDATION ONLY. If nothing beats v4 on validation, keep v4.

Needs: 05, 07, 12 and 13 (run them first).  pip install mace-torch  (or chgnet)
Run from the project folder:   python scripts/15_add_vlm_candidate.py --workers 16
                               python scripts/15_add_vlm_candidate.py --limit 20   (quick test)
Outputs go to outputs/15_add_vlm_candidate/  (per_image.csv, summary.csv, v5 submission zips)
"""
import argparse
import glob
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "15_add_vlm_candidate"
OUT.mkdir(parents=True, exist_ok=True)

import src.stem_physics_check as psc
from jarvis.core.atoms import Atoms
from src.structure_utils import parse_answer, write_submission

ap = argparse.ArgumentParser()
ap.add_argument("--v4_margin", type=float, default=0.1, help="the energy margin 13 chose on VAL")
ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
ap.add_argument("--device", default="cpu")
ap.add_argument("--limit", type=int, default=None, help="only the first N images per split (quick test)")
args = ap.parse_args()

DATA = ROOT / "data" / "c2db_stem" / "data"
DQS = [0.0, 0.01, 0.02, 0.05]                   # allowed physics-score drop, chosen on VAL
DQ_UPS = [0.01, 0.02, 0.05, 0.1, 0.2, np.inf]   # physics-score gain that alone justifies a switch
MARGINS = [0.0, 0.02, 0.05, 0.1, 0.2]           # eV/atom energy advantage, chosen on VAL


# ------------------------------------------------------------------ physics check (same as 07)
def to_text(s):
    a, b, c, al, be, g = s["cell"]
    lines = [f"{a:.4f} {b:.4f} {c:.4f}", f"{al:.3f} {be:.3f} {g:.3f}"]
    lines += [f"{e} {x:.4f} {y:.4f} {z:.4f}" for e, (x, y, z) in zip(s["el"], s["frac"])]
    return "\n".join(lines) + ". The miller index is (0 0 1)."


def check_alt(job):
    """Score one alternative candidate against the image and refine its tile; returns (score, text)."""
    img_id, img, text = job
    if text is None:
        return img_id, None, None
    try:
        s = psc.parse_answer(text)
        _, q, pose = psc.refine(img, s, fit_cell=False)
        try:
            fixed, q_fit, _ = psc.refine(img, s, pose=(q, *pose))
            if q_fit > q:
                return img_id, q_fit, to_text(fixed)
        except Exception:
            pass
        return img_id, q, to_text(s)
    except Exception:
        return img_id, None, None


def swap_options(a):
    """The structure plus every version where equally-common elements trade places (as in 13)."""
    els = list(a.elements)
    counts = pd.Series(els).value_counts()
    groups = [list(g.index) for _, g in counts.groupby(counts) if len(g) > 1]
    opts, seen = [a], {tuple(els)}
    for g in groups:
        for perm in permutations(g):
            m = dict(zip(g, perm))
            for o in list(opts):
                new = tuple(m.get(e, e) for e in o.elements)
                if new not in seen and len(opts) < 8:
                    seen.add(new)
                    opts.append(Atoms(lattice_mat=o.lattice_mat, coords=o.frac_coords,
                                      elements=list(new), cartesian=False))
    return opts


if __name__ == "__main__":
    # -------------------------------------------------------------- energy model (as in 13)
    try:
        from chgnet.model import CHGNet
        _chg = CHGNet.load(use_device=args.device, verbose=False)

        def energies(structs):
            return [float(x["e"]) for x in _chg.predict_structure(structs, batch_size=8)]
        print("energy model: CHGNet")
    except ImportError:
        from mace.calculators import mace_mp
        from pymatgen.io.ase import AseAtomsAdaptor
        _calc = mace_mp(model="small", device=args.device, default_dtype="float64")

        def energies(structs):
            out = []
            for s in structs:
                a = AseAtomsAdaptor.get_atoms(s)
                a.calc = _calc
                out.append(a.get_potential_energy() / len(a))
            return out
        print("energy model: MACE-MP (small)")

    from pymatgen.analysis.structure_matcher import StructureMatcher
    M = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)      # same settings as the leaderboard

    # -------------------------------------------------------------- inputs
    res = pd.read_csv(ROOT / "outputs" / "07_physics_check" / "physics_check_per_image.csv")
    if args.limit:
        res = pd.concat([res[res.split == s].head(args.limit) for s in ["val", "test"]])
    e13 = pd.read_csv(ROOT / "outputs" / "13_energy_pick" / "energy_per_image.csv")
    cands = pd.read_csv(ROOT / "outputs" / "05_build_candidates" / "candidates_ranked.csv")
    images, truth = {}, {}
    for s in ["train", "test"]:
        df = pd.read_parquet(glob.glob(f"{DATA}/{s}-*.parquet")[0], columns=["id", "image", "answer"])
        df = df[df.id.isin(res.id)]
        for _, r in df.iterrows():
            raw = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
            images[r.id] = np.array(Image.open(io.BytesIO(raw)).convert("L"), dtype=float)
            truth[r.id] = r.answer

    # v4 per image: v3 structure with the element order 13 picked (same margin rule)
    v4, v4_matched, v4_energy = {}, {}, {}
    v3_text = dict(zip(res.id, res.v3))
    for i, g in e13[e13.id.isin(res.id)].groupby("id", sort=False):
        g = g.reset_index(drop=True)
        best = g.energy.idxmin() if g.energy.notna().all() else 0
        k = best if g.energy[0] - g.energy[best] > args.v4_margin else 0
        a = parse_answer(v3_text[i])
        v4[i] = Atoms(lattice_mat=a.lattice_mat, coords=a.frac_coords,
                      elements=g.elements[k].split(), cartesian=False)
        v4_matched[i] = bool(g.matched[k])
        v4_energy[i] = g.energy[k]

    # the VLM's answer, if it can be read and has the same composition as our answer
    from pymatgen.core import Composition
    vlm = pd.read_csv(ROOT / "outputs" / "12_finetune_vlm" / "vlm_predictions.csv").set_index("id")
    jobs = []
    for i in res.id:
        alt = None
        if i in vlm.index and isinstance(vlm.prediction[i], str):
            try:
                p = parse_answer(vlm.prediction[i])
                if (Composition(" ".join(p.elements)).reduced_formula
                        == Composition(" ".join(v4[i].elements)).reduced_formula):
                    alt = vlm.prediction[i]
            except Exception:
                alt = None
        jobs.append((i, images[i], alt))
    print(f"physics-checking {sum(j[2] is not None for j in jobs)} VLM answers "
          f"on {args.workers} CPU workers ...")
    with ProcessPoolExecutor(args.workers) as ex:
        alt_res = {i: (q, t) for i, q, t in ex.map(check_alt, jobs, chunksize=4)}

    # -------------------------------------------------------------- energies + matching
    rows = []
    for n, (_, r) in enumerate(res.iterrows(), 1):
        i = r.id
        t = parse_answer(truth[i]).pymatgen_converter()
        e0 = v4_energy[i]
        if np.isnan(e0):                                  # 13 skipped single-option images
            e0 = energies([v4[i].pymatgen_converter()])[0]
        row = dict(id=i, split=r.split, n_v4=len(v4[i].elements), score_v4=r.score_v3,
                   energy_v4=e0, matched_v4=v4_matched[i],
                   n_alt=None, score_alt=None, energy_alt=None, matched_alt=None, alt_text=None)
        q, text = alt_res.get(i, (None, None))
        if text is not None:
            opts = swap_options(parse_answer(text))
            es = energies([o.pymatgen_converter() for o in opts])
            k = int(np.argmin(es))
            alt = opts[k]
            d = M.get_rms_dist(alt.pymatgen_converter(), t)
            row.update(n_alt=len(alt.elements), score_alt=q, energy_alt=es[k], matched_alt=d is not None,
                       alt_text=text, alt_elements=" ".join(alt.elements))
        rows.append(row)
        if n % 50 == 0:
            print(f"  {n}/{len(res)}")
    per = pd.DataFrame(rows)
    for col in ["score_alt", "energy_alt", "score_v4", "energy_v4"]:
        per[col] = pd.to_numeric(per[col], errors="coerce")
    per.to_csv(OUT / "per_image.csv", index=False)

    # -------------------------------------------------------------- choose dq and margin on VAL
    def switch(d, dq, mg, up):
        ok = d.score_alt.notna() & d.energy_alt.notna()
        better_fit = d.score_alt > d.score_v4 + up
        lower_energy = (d.score_alt >= d.score_v4 - dq) & (d.energy_alt < d.energy_v4 - mg)
        return ok & (better_fit | lower_energy)

    def match_rate(d, dq, mg, up):
        sw = switch(d, dq, mg, up)
        return np.where(sw, d.matched_alt.fillna(False), d.matched_v4).mean(), int(sw.sum())

    val = per[per.split == "val"]
    base = val.matched_v4.mean()
    grid = []
    for up in DQ_UPS:
        for dq in DQS:
            for mg in MARGINS + [np.inf]:
                m, n = match_rate(val, dq, mg, up)
                grid.append(dict(dq_up=up, dq=dq, margin=mg, val_match=round(m, 4), switched=n))
    grid = pd.DataFrame(grid)
    print(f"\n=== VALIDATION: v4 match {base:.4f}; switching to the VLM's answer when its image score is "
          f"higher by dq_up, or drops at most dq with energy lower by more than margin (top 15) ===")
    print(grid.sort_values(["val_match", "switched"], ascending=[False, True]).head(15).to_string(index=False))
    best = grid.sort_values(["val_match", "switched"], ascending=[False, True]).iloc[0]
    use = best.val_match > base
    print(f"\nchosen on VAL: {'dq_up=%s dq=%s margin=%s' % (best.dq_up, best.dq, best.margin) if use else 'keep v4 (no gain)'}")

    # -------------------------------------------------------------- final scores + submission
    dq, mg, up = (best.dq, best.margin, best.dq_up) if use else (0.0, np.inf, np.inf)
    per["use_alt"] = switch(per, dq, mg, up)
    summ = []
    for s in ["val", "test"]:
        d = per[per.split == s]
        m = np.where(d.use_alt, d.matched_alt.fillna(False), d.matched_v4)
        summ.append(dict(split=s, images=len(d), v4_match=round(d.matched_v4.mean(), 4),
                         v5_match=round(m.mean(), 4), switched=int(d.use_alt.sum())))
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "summary.csv", index=False)
    print("\nfinal (test for information only):")
    print(summ.to_string(index=False))

    if use:
        ids, targets, preds = [], [], []
        for _, r in per[per.split == "test"].iterrows():
            if r.use_alt:
                a = parse_answer(r.alt_text)
                a = Atoms(lattice_mat=a.lattice_mat, coords=a.frac_coords,
                          elements=r.alt_elements.split(), cartesian=False)
            else:
                a = v4[r.id]
            ids.append(r.id); targets.append(parse_answer(truth[r.id])); preds.append(a)
        f1, f2, _ = write_submission(ids, targets, preds, out_dir=OUT)
        print("wrote v5 submission (v4 + VLM candidate):", f1, f2, sep="\n  ")
        # RMSD + MAE_a for the final choice, like the other scripts
        from pymatgen.analysis.structure_matcher import StructureMatcher as SM
        Mm = SM(stol=0.5, angle_tol=10, ltol=0.3)
        for s in ["val", "test"]:
            rms, err = [], []
            for _, r in per[per.split == s].iterrows():
                if r.use_alt:
                    a = parse_answer(r.alt_text)
                    a = Atoms(lattice_mat=a.lattice_mat, coords=a.frac_coords,
                              elements=r.alt_elements.split(), cartesian=False)
                else:
                    a = v4[r.id]
                t = parse_answer(truth[r.id])
                d = Mm.get_rms_dist(a.pymatgen_converter(), t.pymatgen_converter())
                if d is not None:
                    rms.append(d[0])
                err.append(abs(a.lattice.abc[0] - t.lattice.abc[0]))
            print(f"  {s}: v5 RMSD (matched) {np.mean(rms):.4f}   MAE_a {np.mean(err):.4f}")