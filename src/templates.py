"""
templates.py -- finding and adapting training structures ("templates") for a new image.

  shape_family(gamma)          -> "hex" (60, 113-125 deg), "rect" (90 deg) or "other"
  TemplatePool(formulas, atoms) -> look up candidates for a formula
  substitute(template, formula) -> same-shape template with the target's elements swapped in
  rescale(atoms, a_target)      -> resize a and b by the same factor (keeps the tile's shape)
"""
from collections import defaultdict

import numpy as np
from jarvis.core.atoms import Atoms
from pymatgen.core import Composition, Lattice


def shape_family(gamma):
    g = float(gamma)
    if abs(g - 90) < 3:
        return "rect"
    if g >= 113 or abs(g - 60) < 3:
        return "hex"
    return "other"


def reduced(f):
    return Composition(f).reduced_formula


def anonymous(f):
    return Composition(f).anonymized_formula


def substitute(template, target_formula):
    """Same-shape template (e.g. AB2) -> swap in the target's elements, paired by amount then by
    electronegativity."""
    tc, gc = Composition(target_formula), Composition(template.composition.reduced_formula)
    key = lambda c: sorted(c.items(), key=lambda kv: (kv[1], kv[0].X))
    mapping = {str(g): str(t) for (g, _), (t, _) in zip(key(gc), key(tc))}
    return Atoms(lattice_mat=template.lattice_mat, coords=template.frac_coords,
                 elements=[mapping.get(e, e) for e in template.elements], cartesian=False)


def rescale(atoms, a_target):
    """Multiply a and b by the same factor so that a == a_target. Angles, c and the fractional
    coordinates stay as they are, so the tile keeps its shape."""
    a, b, c = atoms.lattice.abc
    al, be, ga = atoms.lattice.angles
    s = a_target / a
    lat = Lattice.from_parameters(a * s, b * s, c, al, be, ga)
    return Atoms(lattice_mat=lat.matrix, coords=atoms.frac_coords,
                 elements=atoms.elements, cartesian=False)


class TemplatePool:
    """Training structures indexed by formula. `ids` lets us exclude a material's own images."""

    def __init__(self, ids, formulas, atoms):
        self.ids, self.formulas, self.atoms = list(ids), list(formulas), list(atoms)
        self.by_red, self.by_anon = defaultdict(list), defaultdict(list)
        for i, (f, a) in enumerate(zip(self.formulas, self.atoms)):
            if a is not None:
                self.by_red[reduced(f)].append(i)
                self.by_anon[anonymous(f)].append(i)

    def candidates(self, formula, family=None):
        """Returns a list of (train_index, structure, how) for this formula:
        same formula first, then same formula shape with elements swapped.
        Keeps only templates with the formula's atom count when any have it, and only templates
        of the given tile-shape family when any have it (otherwise keeps all)."""
        out = [(i, self.atoms[i], "same formula") for i in self.by_red.get(reduced(formula), [])]
        seen = {i for i, _, _ in out}
        out += [(i, substitute(self.atoms[i], formula), "same shape, swapped")
                for i in self.by_anon.get(anonymous(formula), []) if i not in seen]
        n_atoms = int(round(Composition(formula).num_atoms))
        same_n = [c for c in out if c[1].num_atoms == n_atoms]
        if same_n:
            out = same_n
        if family is not None:
            same_f = [c for c in out if shape_family(c[1].lattice.angles[2]) == family]
            if same_f:
                out = same_f
        return out