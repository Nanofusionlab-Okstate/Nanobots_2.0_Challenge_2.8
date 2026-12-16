"""
templates.py -- finding and adapting training structures ("templates") for a new image.

  shape_family(gamma)          -> "hex" (60, 113-125 deg), "rect" (90 deg) or "other"
  TemplatePool(formulas, atoms) -> look up candidates for a formula
  substitute_all(template, formula) -> same-shape template with the target's elements swapped in,
                                  in several ways when elements appear equally often
  rescale(atoms, a_target)      -> resize a and b by the same factor (keeps the tile's shape)
"""
from collections import defaultdict
from itertools import permutations, product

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


def _by_amount(comp):
    """{amount: [elements with that amount, sorted by electronegativity]}"""
    groups = defaultdict(list)
    for el, amt in comp.reduced_composition.items():
        groups[round(amt, 3)].append(el)
    return {k: sorted(v, key=lambda e: e.X) for k, v in groups.items()}


def substitute_all(template, target_formula, max_options=1):
    """Same-shape template (e.g. AB2) -> target elements swapped in.

    Elements are paired by how often they appear. When two or more elements appear equally often
    (like I and Se in Co2I2Se2), the formula cannot tell us which goes where, so we return several
    possible assignments as separate candidates and let the physics check choose.
    Options are ordered by chemical similarity (electronegativity), so the most likely comes first
    and silly ones (a metal on a non-metal site) come last or are dropped."""
    g = _by_amount(Composition(template.composition.reduced_formula))
    t = _by_amount(Composition(target_formula))
    if sorted((k, len(v)) for k, v in g.items()) != sorted((k, len(v)) for k, v in t.items()):
        return []
    amounts = sorted(g)
    maps = []
    for perms in product(*[permutations(t[k]) for k in amounts]):
        pairs = [(ge, te) for k, perm in zip(amounts, perms) for ge, te in zip(g[k], perm)]
        cost = sum(abs(ge.X - te.X) for ge, te in pairs)
        maps.append((cost, {str(ge): str(te) for ge, te in pairs}))
        if len(maps) >= 24:
            break
    maps.sort(key=lambda m: m[0])
    return [Atoms(lattice_mat=template.lattice_mat, coords=template.frac_coords,
                  elements=[mapping.get(e, e) for e in template.elements], cartesian=False)
            for _, mapping in maps[:max_options]]


def substitute(template, target_formula):
    """Old behaviour: only the first (electronegativity) assignment."""
    opts = substitute_all(template, target_formula)
    return opts[0] if opts else None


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
        same formula first, then same formula shape with elements swapped in (several
        assignments when elements appear equally often).

        Nothing is thrown away. The formula in the question may be the reduced one (the real
        tile can hold 2x or 4x the atoms), and the CNN's shape guess can be wrong, so filtering
        removed the right answer. Instead we only SORT: templates of the predicted shape family
        come first. 05 then sorts again by size."""
        out = [(i, self.atoms[i], "same formula") for i in self.by_red.get(reduced(formula), [])]
        seen = {i for i, _, _ in out}
        for i in self.by_anon.get(anonymous(formula), []):
            if i in seen:
                continue
            opts = substitute_all(self.atoms[i], formula)
            for k, s in enumerate(opts):
                how = "same shape, swapped" if len(opts) == 1 else f"same shape, swapped (option {k + 1})"
                out.append((i, s, how))
        if family is not None:
            out.sort(key=lambda c: shape_family(c[1].lattice.angles[2]) != family)
        return out