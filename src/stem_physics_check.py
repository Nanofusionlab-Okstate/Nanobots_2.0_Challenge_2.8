"""Physics check for STEM -> structure predictions (numpy + scipy only).

Forward model: fast port of jarvis STEMConv (Z^1.7, Gaussian + 0.5*Lorentzian probe).
  parse_answer(text)   dataset answer / prediction string -> structure dict
  score(img, s)        physics-check score of a structure as given (1 = perfect)
  refine(img, s)       correct a, b, gamma by matching the simulated image
  to_poscar(s)         one-line POSCAR as used in AtomGen csv files
img is the 256x256 grayscale array. Run directly for a self-test.
"""
import re
import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import least_squares

SYM = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
       "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
       "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn").split()
ZNUM = {s: i + 1 for i, s in enumerate(SYM)}
PX = 0.05   # Angstrom per pixel, measured on the challenge images (field of view 12.8 A)


def parse_answer(text):
    """'a b c alpha beta gamma El x y z El x y z ...'"""
    num = r"-?\d+(?:\.\d+)?"
    cell = [float(v) for v in re.findall(num, text)[:6]]
    atoms = re.findall(rf"\b([A-Z][a-z]?)\s+({num})\s+({num})\s+({num})", text)
    if cell[5] == 119 and abs(cell[0] - cell[1]) < 0.02:
        cell[5] = 120.0      # dataset labels truncate angles: 119.99 is written as 119
    return dict(cell=cell, el=[t[0] for t in atoms],
                frac=np.array([[float(v) for v in t[1:]] for t in atoms]))


def lat2d(a, b, g):
    g = np.radians(g)
    return np.array([[a, 0.0], [b * np.cos(g), b * np.sin(g)]])


_probe = {}


def _get_probe(px, n):
    if (px, n) not in _probe:
        x = np.fft.fftfreq(n) * n * px
        r = np.hypot(x[:, None], x[None])
        t = np.linspace(0, 2, 100)
        p = np.exp(-t**2 / 0.5) + 0.5 * 0.0625 / (t**2 + 0.0625)
        img = interp1d(t, p / p.max(), fill_value=0, bounds_error=False)(r)
        m = int(np.ceil(5 / px))
        _probe[(px, n)] = np.fft.rfft2(np.fft.fftshift(np.pad(np.fft.fftshift(img), m))), m
    return _probe[(px, n)]


def simulate(a, b, g, frac, z, px=PX, n=256, shift=(0, 0), reps=None, rot=0.0,
             accumulate=False):
    """rot: in-plane crystal rotation in degrees; array axis 0 is x."""
    P, m = _get_probe(px, n)
    t = np.radians(rot)
    L = lat2d(a, b, g) @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    view = px * (n - 1)
    if reps is None:
        reps = (3 * (view // np.array([a, b]) + 1)).astype(int)
    i, j = np.meshgrid(np.arange(reps[0]), np.arange(reps[1]), indexing="ij")
    cells = np.stack([i.ravel(), j.ravel()], 1)
    pos = (cells[:, None] + np.asarray(frac)[None, :, :2]).reshape(-1, 2) @ L
    w = np.tile(np.asarray(z, float) ** 1.7, len(cells))
    pos = pos - pos.mean(0) + view / 2 + np.asarray(shift)
    k = ((pos > -0.6) & (pos < view + 0.6)).all(1)
    q, w = pos[k] / px + m, w[k]
    f = np.floor(q).astype(int)
    d, N = q - f, n + 2 * m
    A = np.zeros((N, N))
    # As in jarvis STEMConv: "+=" with index arrays keeps ONE contribution when atoms of the
    # same element land on the same pixel, so stacked same-element atoms are not summed.
    # accumulate=True gives the physically correct sum instead.
    for wt in np.unique(w):
        e = w == wt
        T = np.zeros((N, N))
        for u in (0, 1):
            for v in (0, 1):
                idx = ((f[e, 0] + u) % N, (f[e, 1] + v) % N)
                val = (d[e, 0] if u else 1 - d[e, 0]) * (d[e, 1] if v else 1 - d[e, 1])
                if accumulate:
                    np.add.at(T, idx, val)
                else:
                    T[idx] += val
        A += wt * T
    return np.fft.irfft2(np.fft.rfft2(A) * P, s=A.shape)[m:-m, m:-m]


def _crop(x, n):
    o = (x.shape[0] - n) // 2
    return x[o:o + n, o:o + n]


def _norm(x):
    x = x - x.mean()
    return x / (np.sqrt((x * x).sum()) + 1e-12)


def ncc(x, y):
    return float((_norm(x) * _norm(y)).sum())


def _reps(a, b, px, n):
    return (3 * (px * n // np.array([a, b]) + 1)).astype(int) | 1


def _angles(a, b, g):
    """Rotations that put a short lattice vector along an image axis."""
    L, out = lat2d(a, b, g), []
    for u, v in [(1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2)]:
        w = u * L[0] + v * L[1]
        for base in (0, 90):
            t = (base - np.degrees(np.arctan2(w[1], w[0]))) % 180
            if all(min(abs(t - o), 180 - abs(t - o)) > 1.5 for o in out):
                out.append(t)
    return out + [t + 180 for t in out]


def find_pose(img, s, px=PX, n=None, good=0.93, grid=8):
    """Coarse search for crystal rotation, mirror and shift on a 4x-binned image.
    Returns (score, mirror, rot, shift_x, shift_y)."""
    a, b, _, _, _, g = s["cell"]
    z, N = [ZNUM[e] for e in s["el"]], img.shape[0]
    n = N if n is None else n
    reps, best = _reps(a, b, px, N), (-2,)
    for mirror in (False, True):
        t = _crop(img.T if mirror else img, n)
        m = n // 4
        t = _norm(t[:4 * m, :4 * m].reshape(m, 4, m, 4).mean((1, 3)))
        for rot in _angles(a, b, g):
            c, r = np.cos(np.radians(rot)), np.sin(np.radians(rot))
            L = lat2d(a, b, g) @ np.array([[c, r], [-r, c]])
            for u in np.arange(grid) / grid:
                for v in np.arange(grid) / grid:
                    sh = np.array([u, v]) @ L
                    q = float((t * _norm(simulate(a, b, g, s["frac"], z, 4 * px, m, sh, reps, rot))).sum())
                    if q > best[0]:
                        best = (q, mirror, rot, sh[0], sh[1])
            if best[0] > good:
                return best
    return best


def refine(img, s, px=PX, schedule=None, fit_cell=True, pose=None):
    """Fit a, b, gamma, rotation and shift by matching the simulated image.
    schedule: tile sizes in px, small to large; default is the full image.
    Returns (new structure with z and c untouched, score, pose)."""
    a, b, _, _, _, g = s["cell"]
    z, frac, N = [ZNUM[e] for e in s["el"]], s["frac"], img.shape[0]
    schedule, reps = schedule or [N], _reps(a, b, px, N)
    pose = pose or find_pose(img, s, px, schedule[0])
    im, cell = (img.T if pose[1] else img), np.array([a, b, g], float)
    p = np.array([0.0, 0.0, 0.0, *pose[2:]]) if fit_cell else np.array(pose[2:], float)
    for n in schedule:
        t = _norm(_crop(im, n))

        def f(q):
            c = cell + q[:3] if fit_cell else cell
            return (_norm(simulate(*c, frac, z, px, n, q[-2:], reps, q[-3])) - t).ravel()
        p = least_squares(f, p, x_scale=[1, 1, 20, 20, 1, 1][-len(p):], diff_step=None,
                          max_nfev=20).x
    c = cell + p[:3] if fit_cell else cell
    out = dict(s, cell=[c[0], c[1], *s["cell"][2:5], c[2]])
    q = ncc(im, simulate(*c, frac, z, px, N, p[-2:], reps, p[-3]))
    return out, q, (pose[1], *p[-3:])


def score(img, s, px=PX):
    """Physics-check score of a structure as given (pose is free, cell is fixed)."""
    return refine(img, s, px, fit_cell=False)[1]


def to_poscar(s):
    a, b, c, _, _, g = s["cell"]   # assumes alpha = beta = 90 (c normal to the layer)
    L = lat2d(a, b, g)
    els = list(dict.fromkeys(s["el"]))
    rows = [f"{x[0]:.4f} {x[1]:.4f} {x[2]:.4f} {e}" for e in els
            for x, q in zip(s["frac"], s["el"]) if q == e]
    return "\\n".join(["System", "1.0", f"{L[0,0]:.5f} 0.0 0.0", f"{L[1,0]:.5f} {L[1,1]:.5f} 0.0",
                       f"0.0 0.0 {c:.5f}", " ".join(els),
                       " ".join(str(s["el"].count(e)) for e in els), "direct", *rows, ""])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    s = parse_answer("3.25 3.25 18.23 90 90 120 Mo 0.000 0.000 0.505 S 0.667 0.333 0.589 "
                     "Se 0.667 0.333 0.411. The miller index is (0 0 1).")
    img = simulate(3.25, 3.25, 120, s["frac"], [42, 16, 34], rot=30)
    img = img + rng.normal(0, 0.2 * img.std(), img.shape)
    bad = dict(s, cell=[3.45, 3.10, 18.23, 90, 90, 121.0])
    good, c, _ = refine(img, bad)
    print("score as given:", round(score(img, bad), 3), "| after refinement:", round(c, 3))
    print("a, b, gamma:", np.round(np.array(good["cell"])[[0, 1, 5]], 3))
    print(to_poscar(good))
