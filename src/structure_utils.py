"""
structure_utils.py -- shared helpers for the C2DB STEM -> structure challenge.

  parse_answer(text)        dataset answer text  -> jarvis Atoms
  atoms_to_answer(atoms)    jarvis Atoms         -> answer text (same format as the dataset)
  atoms_to_poscar(atoms)    jarvis Atoms         -> POSCAR string (what the leaderboard stores)
  formula_from_question(q)  "The chemical formula is MoSeS. ..." -> "MoSeS"
  score(df)                 DataFrame(id, target, prediction) of POSCAR strings -> metrics,
                            computed EXACTLY like jarvis_leaderboard/rebuild.py (AtomGen, rmse)
  write_submission(...)     writes the csv.zip files for the leaderboard
"""
import re
import zipfile
import numpy as np
import pandas as pd
from jarvis.core.atoms import Atoms
from jarvis.io.vasp.inputs import Poscar
from pymatgen.core import Lattice
from pymatgen.analysis.structure_matcher import StructureMatcher

_NUM = r"-?\d+(?:\.\d+)?"
_ATOM_RE = re.compile(rf"\b([A-Z][a-z]?)\s+({_NUM})\s+({_NUM})\s+({_NUM})")


# ----------------------------------------------------------------------------- parsing
def parse_answer(text):
    """Dataset answer -> jarvis Atoms. Format:
         a b c
         alpha beta gamma
         El x y z      (fractional, one line per atom)
         ... The miller index is (0 0 1).
    """
    text = text.split("The miller index")[0]
    first_atom = _ATOM_RE.search(text)
    if first_atom is None:
        raise ValueError("no atom lines found")
    head = [float(v) for v in re.findall(_NUM, text[: first_atom.start()])]
    if len(head) < 6:
        raise ValueError(f"expected 6 lattice numbers, got {head}")
    a, b, c, al, be, ga = head[:6]
    elements, coords = [], []
    for el, x, y, z in _ATOM_RE.findall(text):
        elements.append(el)
        coords.append([float(x), float(y), float(z)])
    mat = Lattice.from_parameters(a, b, c, al, be, ga).matrix
    return Atoms(lattice_mat=mat, coords=coords, elements=elements, cartesian=False)


def atoms_to_answer(atoms):
    """jarvis Atoms -> text in the dataset's answer format (useful for VLM training/outputs)."""
    a, b, c = atoms.lattice.abc
    al, be, ga = atoms.lattice.angles
    lines = [f"{a:.3f} {b:.3f} {c:.3f}", f"{al:.2f} {be:.2f} {ga:.2f}"]
    for el, (x, y, z) in zip(atoms.elements, atoms.frac_coords):
        lines.append(f"{el} {x % 1:.3f} {y % 1:.3f} {z % 1:.3f}")
    return "\n".join(lines) + ". The miller index is (0 0 1)."


def atoms_to_poscar(atoms):
    return Poscar(atoms).to_string()


def formula_from_question(q):
    m = re.search(r"formula is\s+([A-Za-z0-9]+)", q)
    return m.group(1) if m else None


# ----------------------------------------------------------------------------- scoring
_MATCHER = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)  # same settings as rebuild.py


def _to_pmg(poscar_str):
    return Poscar.from_string(poscar_str.replace("\\n", "\n")).atoms.pymatgen_converter()


def score(df):
    """df columns: id, target, prediction (POSCAR strings).
    Returns dict with the leaderboard RMSD (mean over MATCHED structures only, normalized by
    (V/n)^(1/3) as pymatgen does), the match rate, and MAE for a, b, c, gamma (Angstrom/deg)."""
    rms, matched = [], 0
    err = {"a": [], "b": [], "c": [], "gamma": []}
    per_id = []
    for _, r in df.iterrows():
        t, p = _to_pmg(r["target"]), _to_pmg(r["prediction"])
        d = _MATCHER.get_rms_dist(p, t)
        if d is not None:
            rms.append(d[0]); matched += 1
        ta, pa = t.lattice, p.lattice
        err["a"].append(abs(ta.a - pa.a)); err["b"].append(abs(ta.b - pa.b))
        err["c"].append(abs(ta.c - pa.c)); err["gamma"].append(abs(ta.gamma - pa.gamma))
        per_id.append({"id": r["id"], "rms": None if d is None else d[0],
                       "abs_err_a": abs(ta.a - pa.a)})
    n = len(df)
    out = {
        "n": n,
        "leaderboard_RMSD (matched only)": round(float(np.mean(rms)), 4) if rms else None,
        "match_rate": round(matched / n, 4) if n else None,
        **{f"MAE_{k}": round(float(np.mean(v)), 4) for k, v in err.items()},
    }
    return out, pd.DataFrame(per_id)


# ----------------------------------------------------------------------------- submission
def _write_zip(df, csv_name, out_dir="."):
    import os
    os.makedirs(out_dir, exist_ok=True)
    zip_name = os.path.join(out_dir, csv_name + ".zip")
    with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(csv_name, df.to_csv(index=False))
    return zip_name


def write_submission(ids, target_atoms, pred_atoms, out_dir=".", bench="c2db_stem", prop="structure"):
    """Writes the two leaderboard-style files. NOTE: the exact benchmark name for this new
    task is not published yet -- confirm 'bench'/'prop' with the organizers and rename."""
    esc = lambda s: s.replace("\n", "\\n")  # leaderboard stores literal \n inside the csv
    rmse_df = pd.DataFrame({
        "id": ids,
        "target": [esc(atoms_to_poscar(a)) for a in target_atoms],
        "prediction": [esc(atoms_to_poscar(a)) for a in pred_atoms],
    })
    mae_df = pd.DataFrame({
        "id": ids,
        "target": [a.lattice.abc[0] for a in target_atoms],
        "prediction": [a.lattice.abc[0] for a in pred_atoms],
    })
    f1 = _write_zip(rmse_df, f"AI-AtomGen-{prop}-{bench}-test-rmse.csv", out_dir)
    f2 = _write_zip(mae_df, f"AI-AtomGen-{prop}_a-{bench}-test-mae.csv", out_dir)
    return f1, f2, rmse_df
