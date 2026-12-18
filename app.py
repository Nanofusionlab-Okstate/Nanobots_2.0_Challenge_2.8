"""
app.py -- demo web page for our pipeline: upload a STEM image + type the formula -> crystal structure.

Run from the project folder:   python app.py
Then open   http://localhost:7860   in your browser (Windows too: WSL forwards localhost).
Public link for others:   python app.py --share   (temporary https://....gradio.live link; this PC must stay on)
Password-protect it:      APP_USER=team APP_PASSWORD=yourpassword python app.py --share
Needs: pip install gradio   (plus everything the pipeline already uses)

Behind the button (src/predict_one.py): lattice CNN -> template library -> forward simulation -> energy model
(element order) -> polymorph check -> height relaxation. Optional second opinion from the fine-tuned
vision-language model (needs the GPU and outputs/12_finetune_vlm/lora_adapter).
"""
import glob
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import gradio as gr
import src.stem_physics_check as psc
from src.predict_one import Predictor
from src.structure_utils import formula_from_question

print("loading the CNN, the template library and the energy model ...")
P = Predictor()
OUT = ROOT / "outputs" / "app"
OUT.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ example images (from the test set)
EX_TRUTH = {}          # example image FILE NAME -> true structure (test images only), to show the real RMSD
EX_FORMULA = {}        # example image FILE NAME -> its formula


def _best_test_ids(test_ids, n):
    """Test images we can show with confidence: HIGH confidence (match score >= 0.95, the green badge)
    AND the right structure (matched, normalized RMSD < 0.02), each a different material with a mix of
    atom counts. Read from the polymorph-check results (19), which hold the match scores.
    Returns at most n ids, and fewer if fewer pass: weaker images are never added."""
    r19 = ROOT / "outputs" / "19_polymorph_check" / "per_image.csv"
    if not r19.exists():
        return None
    d = pd.read_csv(r19)
    sw = d.gain.notna() & (d.gain > 0.002)                      # same switching rule as the pipeline
    base = d["rmsd_relaxed"] if "rmsd_relaxed" in d else d["rmsd_v6"]   # column name changed in newer 19
    d["rmsd"] = base.where(~sw, d.rmsd_alt)
    d["match_score"] = d.ncc_cur.where(~sw, d.ncc_best_alt)
    d = d[(d.split == "test") & d.id.isin(test_ids) & d.rmsd.notna()
          & (d.rmsd < 0.02) & (d.match_score >= 0.95)]
    d = d.sort_values("match_score", ascending=False)
    d["n_atoms"] = d.id.map(lambda i: sum(int(x) if x else 1 for x in
                                          __import__("re").findall(r"[A-Z][a-z]?(\d*)", i.split("-")[0])))
    pick, seen_f, seen_n = [], set(), set()
    for strict in (True, False):                        # first: new formula AND new atom count; then: new formula
        for _, r in d.iterrows():
            if r.id in pick or r.formula in seen_f or (strict and r.n_atoms in seen_n):
                continue
            pick.append(r.id); seen_f.add(r.formula); seen_n.add(r.n_atoms)
            if len(pick) == n:
                return pick
    return pick


def make_examples(n=6):
    test = pd.concat([pd.read_parquet(f, columns=["id", "image", "question", "answer"])
                      for f in sorted(glob.glob(f"{ROOT}/data/c2db_stem/data/test-*.parquet"))])
    best = _best_test_ids(set(test.id), n)
    if best is None:                                   # no results file yet (fresh install): any test images
        print("note: outputs/19_polymorph_check/per_image.csv not found: test images are not filtered by confidence")
        rows = test.sample(n, random_state=1)
    else:
        rows = test.set_index("id").loc[best].reset_index()
    ex = []
    for _, r in rows.iterrows():
        raw = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
        path = OUT / f"example_{r.id}.png"
        Image.open(io.BytesIO(raw)).convert("L").save(path)
        ex.append([str(path), formula_from_question(r.question)])
        EX_TRUTH[path.name] = r.answer
        EX_FORMULA[path.name] = formula_from_question(r.question)
    return ex


def batch_examples(ex):
    """Copies of the test images named 'formula__id.png', so the batch tab reads the formula."""
    d = OUT / "batch_examples"
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for path, f in ex:
        dst = d / f"{f}__{Path(path).stem.replace('example_', '')}.png"
        if not dst.exists():
            dst.write_bytes(Path(path).read_bytes())
        out.append(str(dst))
    return out


# ------------------------------------------------------------------ look of every figure: dark, large, bright text
def _fig_style():
    plt.style.use("dark_background")
    plt.rcParams.update({
        "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "xtick.labelsize": 13,
        "ytick.labelsize": 13, "legend.fontsize": 13, "legend.title_fontsize": 13,
        "text.color": "#ffffff", "axes.labelcolor": "#f0f0f0", "axes.titlecolor": "#ffffff",
        "xtick.color": "#e6e6e6", "ytick.color": "#e6e6e6", "axes.edgecolor": "#9a9a9a",
        "axes.titleweight": "bold"})


# ------------------------------------------------------------------ picture (same geometry as 10)
def atom_positions(a, b, g, frac, rot, shift, reps, n, px=psc.PX):
    t = np.radians(rot)
    L = psc.lat2d(a, b, g) @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    view = px * (n - 1)
    i, j = np.meshgrid(np.arange(reps[0]), np.arange(reps[1]), indexing="ij")
    cells = np.stack([i.ravel(), j.ravel()], 1)
    raw = (cells[:, None] + np.asarray(frac)[None, :, :2]).reshape(-1, 2) @ L
    centre = raw.mean(0)
    pos = raw - centre + view / 2 + np.asarray(shift)
    idx = np.tile(np.arange(len(frac)), len(cells))
    keep = ((pos > -0.6) & (pos < view + 0.6)).all(1)
    origins = cells @ L - centre + view / 2 + np.asarray(shift)
    c0 = cells[np.argmin(((origins - view / 2) ** 2).sum(1))]
    corners = (c0 + np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])) @ L - centre + view / 2 + np.asarray(shift)
    return pos[keep] / px, idx[keep], corners / px


def figure(img, answer):
    s = psc.parse_answer(answer)
    a, b, c, _, _, g = s["cell"]
    z = [psc.ZNUM[e] for e in s["el"]]
    n = img.shape[0]
    _, q, (mirror, rot, sx, sy) = psc.refine(img, s, fit_cell=False)
    shown = img.T if mirror else img
    reps = psc._reps(a, b, psc.PX, n)
    sim = psc.simulate(a, b, g, s["frac"], z, psc.PX, n, (sx, sy), reps, rot)
    apos, aidx, tile = atom_positions(a, b, g, s["frac"], rot, (sx, sy), reps, n)
    els = sorted(set(s["el"]), key=lambda e: psc.ZNUM[e])
    col = {e: plt.cm.tab10(k % 10) for k, e in enumerate(els)}
    ext = (0, n * psc.PX, n * psc.PX, 0)
    _fig_style()
    # left to right, in the order the pipeline works: image -> FFT -> predicted atoms -> simulation -> heights
    fig, axs = plt.subplots(1, 5, figsize=(21, 5.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 0.6]),
                            facecolor="#181818")
    a_img, a_fft, a_atoms, a_sim, a_side = axs
    for x in axs:
        x.set_facecolor("#181818")

    # 1 the uploaded image, as the model receives it
    a_img.imshow(img, cmap="gray", extent=ext)
    a_img.plot([0.6, 5.6], [n * psc.PX - 0.8] * 2, color="white", lw=3)
    a_img.text(3.1, n * psc.PX - 1.2, "5 Å", color="white", ha="center", va="bottom", fontsize=14)
    a_img.set_title("1 · Uploaded image\n(0.05 Å per pixel)")

    # 2 what the CNN also sees: the FFT (repeating patterns become sharp dots)
    win = np.outer(np.hanning(n), np.hanning(n))            # soft edges: removes the "+" streaks
    f = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((img - img.mean()) * win))))
    k_max = 0.5 / psc.PX                                   # highest spatial frequency (1/Å)
    crop = n // 6                                          # zoom in on the centre: where the dots are
    c0 = n // 2
    fc = f[c0 - crop:c0 + crop, c0 - crop:c0 + crop]
    kx = k_max * crop / (n // 2)
    a_fft.imshow(fc, cmap="magma", extent=(-kx, kx, kx, -kx), vmin=np.percentile(fc, 50),
                 vmax=np.percentile(fc, 99.9))
    a_fft.set_title("2 · FFT\n(what the CNN reads)")
    a_fft.set_xlabel("spatial frequency (1/Å)")
    a_fft.text(0.02, 0.02, "dot spacing → cell size\ndot angles → cell shape", transform=a_fft.transAxes,
               fontsize=12, color="#e0e0e0", va="bottom")

    # 3 the predicted atoms and unit cell, drawn on the image
    a_atoms.imshow(shown, cmap="gray", extent=ext)
    for k, e in enumerate(s["el"]):
        m = aidx == k
        # bigger dots; atoms stacked in one column show as rings (lightest element = biggest ring)
        size = [150, 80, 35, 15][min(els.index(e), 3)]
        a_atoms.scatter(apos[m, 1] * psc.PX, apos[m, 0] * psc.PX, s=size, color=col[e], edgecolor="white",
                        linewidth=0.8, label=e if e not in a_atoms.get_legend_handles_labels()[1] else None)
    a_atoms.plot(tile[:, 1] * psc.PX, tile[:, 0] * psc.PX, color="#1DB954", lw=2.4, label="unit cell")
    a_atoms.set_xlim(0, n * psc.PX); a_atoms.set_ylim(n * psc.PX, 0)
    a_atoms.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=len(els) + 1, frameon=False,
                   markerscale=0.9, columnspacing=1.2, handletextpad=0.4)
    a_atoms.set_title("3 · Predicted atoms\nand unit cell on the image")

    # 4 the image the predicted structure would give
    a_sim.imshow(sim, cmap="gray", extent=ext)
    a_sim.set_title(f"4 · Simulated image of the predicted\nstructure (match score {q:.3f})")
    for x in (a_img, a_atoms, a_sim):
        x.set_xlabel("Å")

    # 5 heights, which the image cannot show
    zc = s["frac"][:, 2] * s["cell"][2]
    zc = zc - (zc.max() + zc.min()) / 2
    jit = (s["frac"][:, 0] % 1) * 0.6 - 0.3
    for e in els:
        m = np.array(s["el"]) == e
        a_side.scatter(jit[m], zc[m], s=90, color=col[e], label=e)
    a_side.set_xlim(-1, 1); a_side.set_xticks([])
    a_side.set_ylabel("height in layer (Å)")
    a_side.set_title("5 · Side view\n(atom heights)")
    a_side.legend(loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=min(len(els), 3), frameon=False,
                  title="colour = element", handletextpad=0.3, columnspacing=0.9)
    fig.tight_layout()
    return fig


def _ball_view(axi, text, colours):
    """Top view of a structure: atoms ABOVE the middle of the layer as filled dots, atoms BELOW it as
    open rings (so 2H shows a dot inside a ring, 1T shows them on different sites). Tile outlined."""
    st = psc.parse_answer(text)
    a, b, c_len, _, _, g = st["cell"]
    g = np.radians(g)
    a1, a2 = np.array([a, 0.0]), np.array([b * np.cos(g), b * np.sin(g)])
    zA = (st["frac"][:, 2] - np.median(st["frac"][:, 2])) * c_len
    for i in range(-2, 4):
        for j in range(-2, 4):
            for k in range(len(st["el"])):
                p = (i + st["frac"][k, 0]) * a1 + (j + st["frac"][k, 1]) * a2
                size = 22 + 1.1 * psc.ZNUM[st["el"][k]]
                if zA[k] < -0.3:      # below the middle: open ring, drawn underneath
                    axi.scatter(*p, s=size * 2.2, facecolor="none", edgecolor=colours[st["el"][k]], linewidth=1.6, zorder=2)
                else:                 # middle or above: filled dot
                    axi.scatter(*p, s=size, color=colours[st["el"][k]], edgecolor="white", linewidth=0.3, zorder=3)
    tile = np.array([[0, 0], a1, a1 + a2, a2, [0, 0]])
    axi.plot(tile[:, 0], tile[:, 1], color="#1DB954", lw=1)
    c = (a1 + a2) / 2
    r = 1.35 * max(a, b)
    axi.set_xlim(c[0] - r, c[0] + r); axi.set_ylim(c[1] - r, c[1] + r); axi.set_aspect("equal")


def _gallery(ax, items, kind, colours=None):
    """Small pictures in a grid inside ax. items: list of (text, caption, highlighted)."""
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    k = len(items)
    cols = 3 if k > 4 else max(k, 1)
    rows = int(np.ceil(k / cols))
    w, h = 1.0 / cols, 0.92 / rows
    for idx, (text, cap, hi) in enumerate(items):
        r, c = divmod(idx, cols)
        axi = ax.inset_axes([c * w + 0.04 * w, 1 - (r + 1) * h + 0.16 * h, 0.92 * w, 0.74 * h])
        axi.set_xticks([]); axi.set_yticks([])
        if kind == "sim":
            st = psc.parse_answer(text)
            a, b, _, _, _, g = st["cell"]
            im = psc.simulate(a, b, g, st["frac"], [psc.ZNUM[e] for e in st["el"]], psc.PX, 160)
            axi.imshow(im, cmap="gray")
        else:
            _ball_view(axi, text, colours)
            axi.set_facecolor("#101010")
        for sp in axi.spines.values():
            sp.set_edgecolor("#1DB954" if hi else "#444444"); sp.set_linewidth(3 if hi else 1)
        ax.text(c * w + 0.5 * w, 1 - (r + 1) * h + 0.07 * h, cap, ha="center", va="center", fontsize=12,
                color="#1DB954" if hi else "#d0d0d0", weight="bold" if hi else "normal", transform=ax.transAxes)


def pipeline_figure(img, out, separate=False):
    """Behind the scenes: each step of the pipeline, drawn on the user's own image."""
    tr = out.get("trace", {})
    _fig_style()
    GREEN, GREY, ORANGE = "#1DB954", "#6b6b6b", "#E8A33D"
    if separate:                                   # six figures, one per step (one-image page)
        figs = [plt.figure(figsize=(7.4, 5.2), facecolor="#181818") for _ in range(6)]
        ax = [f.add_subplot(111) for f in figs]
    else:                                          # one 2 x 3 grid (batch cards)
        fig, ax = plt.subplots(2, 3, figsize=(16, 9.6), facecolor="#181818")
        ax = ax.ravel()
    for x in ax:
        x.set_facecolor("#181818")
    n = img.shape[0]
    ext = (0, n * psc.PX, n * psc.PX, 0)
    if not tr:                                     # predictor without the step record (older predict_one.py)
        for x in ax:
            x.set_xticks([]); x.set_yticks([])
            x.text(0.5, 0.5, "This step needs the latest\nsrc/predict_one.py", ha="center", va="center",
                   fontsize=15, color="#E8A33D", transform=x.transAxes)
        if separate:
            for f in figs:
                f.tight_layout()
            return figs
        fig.tight_layout()
        return fig

    # 1 input as the model sees it
    ax[0].imshow(img, cmap="gray", extent=ext)
    ax[0].plot([0.6, 5.6], [n * psc.PX - 0.8] * 2, color="white", lw=3)
    ax[0].text(3.1, n * psc.PX - 1.2, "5 Å", color="white", ha="center", va="bottom", fontsize=14)
    ax[0].set_title("1 · Image Preprocessing: 0.05 Å per pixel, 256 × 256")
    ax[0].set_xticks([]); ax[0].set_yticks([])

    # 2 FFT + where the CNN's tile puts the diffraction spots
    win = np.outer(np.hanning(n), np.hanning(n))
    f = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((img - img.mean()) * win))))
    c0, k_max = n // 2, 0.5 / psc.PX
    c = tr.get("cnn")
    radii = []
    if c:
        g = np.radians(c["gamma"])
        L = np.array([[c["a"], 0.0], [c["b"] * np.cos(g), c["b"] * np.sin(g)]])
        G = np.linalg.inv(L).T
        radii = sorted({round(float(np.linalg.norm(h * G[0] + k * G[1])), 4) for h, k in [(1, 0), (0, 1), (1, 1), (1, -1)]})
    k_show = max(0.8, 2.4 * min(radii)) if radii else 1.0          # zoom to the first few orders of spots
    crop = max(8, int(round(k_show / k_max * (n // 2))))
    fc = f[c0 - crop:c0 + crop, c0 - crop:c0 + crop]
    kx = k_max * crop / (n // 2)
    ax[1].imshow(fc, cmap="magma", extent=(-kx, kx, kx, -kx), vmin=np.percentile(fc, 50), vmax=np.percentile(fc, 99.9),
                 interpolation="bicubic")
    if c:
        t = np.linspace(0, 2 * np.pi, 200)
        for r in radii:
            if r < kx:
                ax[1].plot(r * np.cos(t), r * np.sin(t), "--", color=GREEN, lw=1.2)
        ax[1].set_title(f"2 · Lattice Detection: a = {c['a']:.2f} Å, b = {c['b']:.2f} Å, γ = {c['gamma']:.0f}°")
    ax[1].set_xlabel("spatial frequency (1/Å)")
    ax[1].text(0.02, 0.02, "dashed rings: where the CNN's tile\nputs the diffraction spots",
               transform=ax[1].transAxes, fontsize=12, color="#e6e6e6", va="bottom")

    # 3 candidates from the library: their simulated images, scored by the forward simulation
    cand = sorted(tr.get("candidates", []), key=lambda d: -d["ncc"])[:6]
    if cand:
        _gallery(ax[2], [(d["text"], f"{d['template'].split('-')[0]} · match {d['ncc']:.3f}", d["chosen"]) for d in cand], "sim")
    e = tr.get("energy")
    etxt = ("element order: only one possible" if not e else
            "element order (MACE): " + ("changed" if out.get("energy_switched") else "kept") +
            f", {len(e['orderings'])} orderings compared")
    ax[2].set_title("3 · Forward STEM Simulation:\nknown structures compared with the image\n" + etxt, fontsize=13)

    # 4 image-simulation match (split view)
    s = psc.parse_answer(out["answer"])
    a, b, _, _, _, g = s["cell"]
    z = [psc.ZNUM[el] for el in s["el"]]
    _, q, (mirror, rot, sx, sy) = psc.refine(img, s, fit_cell=False)
    shown = img.T if mirror else img
    sim = psc.simulate(a, b, g, s["frac"], z, psc.PX, n, (sx, sy), psc._reps(a, b, psc.PX, n), rot)
    norm = lambda x: (x - x.min()) / (x.max() - x.min() + 1e-9)
    split = norm(shown.astype(float)).copy()
    split[:, n // 2:] = norm(sim)[:, n // 2:]
    ax[3].imshow(split, cmap="gray", extent=ext)
    ax[3].axvline(n * psc.PX / 2, color=GREEN, lw=2)
    ax[3].text(0.25, 0.97, "measured", transform=ax[3].transAxes, ha="center", va="top", color="white", fontsize=14,
               bbox=dict(fc="#000000aa", ec="none"))
    ax[3].text(0.75, 0.97, "simulated", transform=ax[3].transAxes, ha="center", va="top", color="white",
               fontsize=14, bbox=dict(fc="#000000aa", ec="none"))
    ax[3].set_title(f"4 · Image–Simulation Match (match score {q:.3f})")
    ax[3].set_xticks([]); ax[3].set_yticks([])

    # 5 polymorph check: our atom arrangement vs the alternatives (top views)
    pm = tr.get("polymorph")
    ans = psc.parse_answer(out["answer"])
    els = sorted(set(ans["el"]), key=lambda el: psc.ZNUM[el])
    colours = {el: plt.cm.tab10(k % 10) for k, el in enumerate(els)}
    if pm:
        switched = (out.get("polymorph") or {}).get("switched")
        alts = sorted(pm["alternatives"], key=lambda d: -d["ncc"])[:5]
        best = alts[0]["ncc"] if alts else None
        items = [(pm["ours_text"], f"current · match {pm['ours']:.3f}", not switched)]
        items += [(d["text"], f"{d['template'].split('-')[0]} · match {d['ncc']:.3f}", switched and d["ncc"] == best)
                  for d in alts]
        _gallery(ax[4], items, "balls", colours)
        ax[4].set_title("5 · Polymorph Check (top views): " + ("switched" if switched else "current arrangement kept") +
                        f"\nswitch only if the match is better by > {pm['delta']}", fontsize=13)
    else:
        ax[4].text(0.5, 0.5, "no other atom arrangement\nin the library for this\nformula and tile",
                   ha="center", va="center", fontsize=15, color="#e6e6e6", transform=ax[4].transAxes)
        ax[4].set_xticks([]); ax[4].set_yticks([])
        ax[4].set_title("5 · Polymorph Check")
    for el in (els if pm else []):
        ax[4].scatter([], [], s=60, color=colours[el], label=el)
    if pm:
        ax[4].scatter([], [], s=60, color="white", label="above")
        ax[4].scatter([], [], s=90, facecolor="none", edgecolor="white", linewidth=1.5, label="below")
    if pm:
        ax[4].legend(loc="upper center", frameon=False, ncol=len(els) + 2, bbox_to_anchor=(0.5, -0.02))

    # 6 heights before / after MACE relaxation
    h = tr.get("heights")
    if h:
        sb, sa = psc.parse_answer(h["before"]), psc.parse_answer(h["after"])
        zb = sb["frac"][:, 2] * sb["cell"][2]; za = sa["frac"][:, 2] * sa["cell"][2]
        mid = (zb.max() + zb.min()) / 2
        zb, za = zb - mid, za - mid
        xs = np.arange(len(zb))
        els = sorted(set(sa["el"]), key=lambda el: psc.ZNUM[el])
        col = {el: plt.cm.tab10(k % 10) for k, el in enumerate(els)}
        for i in xs:
            ax[5].scatter(i - 0.15, zb[i], s=120, facecolor="none", edgecolor=col[sb["el"][i]], lw=1.5)
            ax[5].scatter(i + 0.15, za[i], s=120, color=col[sa["el"][i]])
            ax[5].annotate("", xy=(i + 0.1, za[i]), xytext=(i - 0.1, zb[i]),
                           arrowprops=dict(arrowstyle="->", color="white", lw=0.8))
            ax[5].text(i + 0.3, za[i], f"{za[i] - zb[i]:+.2f} Å", va="center", fontsize=12, color="#e6e6e6")
        ax[5].set_xlim(-0.6, len(xs) - 0.2)
        ax[5].set_xticks(xs); ax[5].set_xticklabels(sa["el"], fontsize=13)
        ax[5].set_ylabel("height in the layer (Å)")
        m = h.get("moved")
        state = ("not relaxed" if m is None else
                 (f"relaxed, largest move {m:.2f} Å" if m <= h["limit"] else f"kept template ({m:.2f} Å > limit)"))
        ax[5].set_title("6 · Height Relaxation (MACE, tile fixed)\n" + state, fontsize=13)
        ax[5].scatter([], [], s=80, facecolor="none", edgecolor="white", label="before")
        ax[5].scatter([], [], s=80, color="white", label="after")
        ax[5].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    if separate:
        for f in figs:
            f.tight_layout()
        return figs
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ any image -> our model's format
UNIT_TO_A = {"nm": 10.0, "Å": 1.0, "A": 1.0, "angstrom": 1.0, "pm": 0.01, "µm": 1e4, "um": 1e4}


def read_dm(path):
    """Gatan DigitalMicrograph .dm3/.dm4: returns (2D image, pixel size in Å or None).
    The pixel size is read from the file's own calibration, so the user does not have to type it."""
    from ncempy.io import dm
    d = dm.dmReader(str(path))
    data = np.asarray(d["data"], dtype=float)
    while data.ndim > 2:                       # a stack of frames: average them
        data = data.mean(0)
    px = None
    try:
        size, unit = float(d["pixelSize"][-1]), str(d["pixelUnit"][-1]).strip()
        if unit in UNIT_TO_A and size > 0:
            px = size * UNIT_TO_A[unit]
    except Exception:
        px = None
    return data, px


def prepare_image(path, px_size=0.05):
    """Real images come in any size and scale. Our model expects 256 x 256 pixels at 0.05 Å per pixel
    (a 12.8 Å window), like the training images. So we rescale the image to 0.05 Å/pixel, then cut out
    the central 256 x 256 (pad with the mean if smaller). For .dm3/.dm4 files the pixel size comes
    from the file itself. Returns (image, pixel size used in Å)."""
    if Path(path).suffix.lower() in (".dm3", ".dm4"):
        data, px_file = read_dm(path)
        if px_file:
            px_size = px_file
        data = (data - data.min()) / (data.max() - data.min() + 1e-9) * 255
        img = Image.fromarray(data.astype(np.float32))
    else:
        img = Image.open(path).convert("L")
    px_size = float(px_size or 0.05)
    if abs(px_size - 0.05) > 1e-6:
        f = px_size / 0.05
        img = img.resize((max(1, round(img.width * f)), max(1, round(img.height * f))), Image.LANCZOS)
    arr = np.asarray(img, dtype=float)
    h, w = arr.shape
    out = np.full((256, 256), arr.mean())
    y0, x0 = max(0, (h - 256) // 2), max(0, (w - 256) // 2)
    crop = arr[y0:y0 + 256, x0:x0 + 256]
    oy, ox = (256 - crop.shape[0]) // 2, (256 - crop.shape[1]) // 2
    out[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    out = (out - out.min()) / (out.max() - out.min() + 1e-9) * 255          # same 0-255 range as training
    return out.astype(np.uint8), px_size


# ------------------------------------------------------------------ structure as a readable card
def composition_of(st):
    from pymatgen.core import Composition
    return "".join(f"{e}{'' if n == 1 else int(n)}"
                   for e, n in Composition(" ".join(st.elements)).get_el_amt_dict().items())


def structure_card(st, title=None, score=None, confidence=None):
    """Markdown: lattice as a labelled table, composition + Miller index, then one row per atom."""
    a, b, c = st.lattice.abc
    al, be, ga = st.lattice.angles
    badge = {"high": "🟢 high", "medium": "🟡 medium", "low": "🔴 low"}.get(confidence, "")
    lines = []
    if title:
        lines.append(f"#### {title}" + (f" · {badge} (match score {score:.3f})" if score is not None else ""))
    lines += ["| a | b | c | α | β | γ |", "|---|---|---|---|---|---|",
              f"| {a:.3f} Å | {b:.3f} Å | {c:.3f} Å | {al:.2f}° | {be:.2f}° | {ga:.2f}° |", "",
              f"**Composition:** {composition_of(st)} ({len(st.elements)} atoms in the tile) · "
              f"**Miller index:** (0 0 1)", "",
              "| # | element | x | y | z |", "|---|---|---|---|---|"]
    for k, (el, (x, y, z)) in enumerate(zip(st.elements, st.frac_coords), 1):
        lines.append(f"| {k} | {el} | {x % 1:.3f} | {y % 1:.3f} | {z % 1:.3f} |")
    lines.append("\n*x, y, z are fractional coordinates (fractions of a, b and c).*")
    return "\n".join(lines)


def structure_card_html(st, title, score, confidence, png_path, steps_png=None, note=""):
    """Same card as HTML, with the image's picture inside, so each image is one block."""
    import base64
    a, b, c = st.lattice.abc
    al, be, ga = st.lattice.angles
    badge = {"high": "🟢 high", "medium": "🟡 medium", "low": "🔴 low"}.get(confidence, "")
    atoms = "".join(f"<tr><td>{k}</td><td>{el}</td><td>{x % 1:.3f}</td><td>{y % 1:.3f}</td><td>{z % 1:.3f}</td></tr>"
                    for k, (el, (x, y, z)) in enumerate(zip(st.elements, st.frac_coords), 1))
    img = base64.b64encode(Path(png_path).read_bytes()).decode()
    steps = ""
    if steps_png:
        s64 = base64.b64encode(Path(steps_png).read_bytes()).decode()
        steps = (f'<details><summary><b>Behind the scenes</b>: how this image was processed, step by step</summary>'
                 f'<img src="data:image/png;base64,{s64}" alt="steps"/></details>')
    return f"""
<div class="card">
  <h4>{title} · {badge} (match score {score:.3f})</h4>
  {steps}
  <p><b>Output</b></p>
  <table class="lat"><tr><th>a</th><th>b</th><th>c</th><th>α</th><th>β</th><th>γ</th></tr>
    <tr><td>{a:.3f} Å</td><td>{b:.3f} Å</td><td>{c:.3f} Å</td><td>{al:.2f}°</td><td>{be:.2f}°</td><td>{ga:.2f}°</td></tr></table>
  <p><b>Composition:</b> {composition_of(st)} ({len(st.elements)} atoms in the tile) ·
     <b>Miller index:</b> (0 0 1)</p>
  <table class="lat"><tr><th>#</th><th>element</th><th>x</th><th>y</th><th>z</th></tr>{atoms}</table>
  <p class="note">x, y, z are fractional coordinates (fractions of a, b and c).</p>
  <img src="data:image/png;base64,{img}" alt="{title} checked against the predicted structure"/>
  <p class="note">Left to right: uploaded image · FFT · predicted atoms and unit cell · simulated image ·
     side view of the heights. {note}</p>
</div>"""


# ------------------------------------------------------------------ the button
IMG_TYPES = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".dm3", ".dm4"]


def _path_of(f):
    return f if (f is None or isinstance(f, str)) else getattr(f, "name", None)


def preview_upload(f, formula):
    """When a file is uploaded: show the whole image (any format, .dm3/.dm4 too), say its size and
    pixel size, and fill the formula from the file name if the box is empty."""
    path = _path_of(f)
    if not path:            # nothing loaded (or "Use another image"): show the upload box again
        return (gr.update(value=None, visible=False), "", formula,
                gr.update(visible=True), gr.update(visible=False))
    if Path(path).suffix.lower() in (".dm3", ".dm4"):
        data, px = read_dm(path)
        info = f"Loaded **{Path(path).name}** · {data.shape[1]}×{data.shape[0]} px · " + \
               (f"pixel size **{px:.4f} Å** read from the file" if px else "no pixel size in the file: type it below")
    else:
        data = np.asarray(Image.open(path).convert("L"), dtype=float)
        info = f"Loaded **{Path(path).name}** · {data.shape[1]}×{data.shape[0]} px · set the pixel size below"
    lo, hi = np.percentile(data, [0.5, 99.5])
    view = (np.clip((data - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)
    if Path(path).name in EX_FORMULA:            # one of our test images: always its own formula
        formula = EX_FORMULA[Path(path).name]
    elif not (formula or "").strip():            # your own image: formula from the file name, if the box is empty
        formula = formula_from_filename(path) or ""
    # one box at a time: the image takes the place of the upload box
    return (gr.update(value=view, visible=True), info, formula,
            gr.update(visible=False), gr.update(visible=True))


STEP_TITLES = ["1 · Image Preprocessing: scaled to 0.05 Å per pixel",
               "2 · Lattice Detection: CNN reads the repeating tile",
               "3 · Forward STEM Simulation: known structures, simulated",
               "4 · Image–Simulation Match: measured vs. simulated",
               "5 · Polymorph Check: same atoms, other arrangements",
               "6 · Height Relaxation: energy model sets the heights"]

def step_texts(out=None):
    """Explanations for the six steps: one plain sentence, then the technical detail."""
    tr = (out or {}).get("trace", {})
    c, cand, pm, h = tr.get("cnn"), tr.get("candidates", []), tr.get("polymorph"), tr.get("heights")
    best = max(cand, key=lambda d: d["ncc"]) if cand else None
    poly = (out or {}).get("polymorph") or {}
    t = [
        "The image is resampled to 0.05 Å per pixel and cropped to 256 × 256 pixels, the size the models "
        "were trained on.\n\n*Technical: bilinear rescaling to 0.05 Å px⁻¹, centre crop or padding, intensities "
        "normalised to 0–255; .dm3/.dm4 calibration is read from the file.*",
        "Atoms repeat in a pattern. The Fourier transform turns that pattern into sharp spots, and a neural "
        "network (ResNet-34) reads the size and shape of the repeating tile from the image and its spots."
        + (f"\n\n**Result:** a = {c['a']:.2f} Å, b = {c['b']:.2f} Å, γ = {c['gamma']:.0f}°. If the dashed "
           "rings pass through the spots, the tile was read correctly." if c else "")
        + "\n\n*Technical: ResNet-34 on image + FFT power spectrum; regression of a, b and classification of γ; "
          "rings = |G<sub>hk</sub>| of the predicted reciprocal lattice.*",
        "Known 2D materials with the same formula pattern are simulated as STEM images and compared with the "
        "measured image. The closer the match, the higher the score (1 = identical)."
        + (f"\n\n**Best match:** {best['template'].split('-')[0]} ({best['how']}), match score {best['ncc']:.3f}."
           if best else "")
        + "\n\n*Technical: C2DB prototypes (3,155) with element substitution; incoherent HAADF model "
          "I ∝ Z<sup>1.7</sup> ⊗ probe; match score = normalised cross-correlation after fitting position and rotation; "
          "the energy model (MACE-MP-0) then decides which element sits on which site.*",
        "Left half: the measured image. Right half: the simulated image of the predicted structure. If the bright "
        "spots line up across the green line, the structure explains the image."
        + (f"\n\n**Match score:** {out['score']:.3f}." if out else "")
        + "\n\n*Technical: tile a, b, γ, in-plane rotation and shift refined by least squares on the simulated "
          "image.*",
        "The same atoms can be arranged in different ways (polymorphs, e.g. 1T and 2H). Filled dots are atoms "
        "above the metal layer, rings are atoms below. The pipeline switches only if another arrangement fits the "
        "image clearly better."
        + ((f"\n\n**Result:** {'switched' if poly.get('switched') else 'current arrangement kept'}; "
            f"{len(pm['alternatives'])} alternatives compared.") if pm else "\n\n**Result:** no other arrangement "
           "in the library for this formula and tile.")
        + f"\n\n*Technical: every distinct arrangement with the same anonymised formula, atom count and tile "
          f"shape, placed on the fitted tile; switch if the match score improves by > 0.002 (chosen on validation).*",
        "A top-view image cannot show how high each atom sits. An interatomic potential (MACE) moves the atoms "
        "up and down to their most stable heights, keeping the tile from the image fixed."
        + ((f"\n\n**Result:** largest move {h['moved']:.2f} Å" + (" (kept)." if h['moved'] <= h['limit'] else
            f", more than the {h['limit']} Å limit, so the template heights were kept."))
           if h and h.get("moved") is not None else "")
        + "\n\n*Technical: MACE-MP-0 interatomic potential, BFGS, x and y fixed, f<sub>max</sub> = 0.05 eV Å⁻¹; "
          "kept only if no atom moves > 1.5 Å (chosen on validation).*",
    ]
    return [f"#### {STEP_TITLES[k]}\n\n{t[k]}" for k in range(6)]


def truth_check(image_path, st):
    """For our test images the true structure is known: compare with the leaderboard's matcher.
    Returns a coloured banner (HTML): green glow if matched, red glow if not, nothing for other images."""
    t = EX_TRUTH.get(Path(str(image_path)).name)
    if t is None:
        return ""
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from src.structure_utils import parse_answer
    true = parse_answer(t).pymatgen_converter()
    d = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3).get_rms_dist(st.pymatgen_converter(), true)
    err_a = abs(st.lattice.a - true.lattice.a)
    if d is None:
        return ('<div class="verdict bad"><div class="big">✗ Not matched</div>'
                '<div class="small">Test image: the predicted structure does not match the true one '
                f'(lattice a: predicted {st.lattice.a:.3f} Å, true {true.lattice.a:.3f} Å).</div></div>')
    norm = (true.volume / len(true)) ** (1 / 3)
    return ('<div class="verdict good"><div class="big">✓ Matched the true structure</div>'
            f'<div class="small">Test image · RMSD <b>{d[0] * norm:.3f} Å</b> (leaderboard {d[0]:.4f}) · '
            f'lattice a: predicted {st.lattice.a:.3f} Å, true {true.lattice.a:.3f} Å (error {err_a:.3f} Å)</div></div>')


def explain_output(out, formula, px_used, from_dm, truth_md=""):
    st = out["structure"]
    badge = {"high": "🟢 high", "medium": "🟡 medium", "low": "🔴 low"}[out["confidence"]]
    return (
        truth_md +
        f"#### Confidence\n**Confidence:** {badge} (match score {out['score']:.3f}; on the validation set, "
        f"a match score ≥ 0.95 was right about 92% of the time).\n\n"
        f"#### What the pictures show\n"
        f"- **1 · Uploaded image:** the image as the models receive it (0.05 Å per pixel).\n"
        f"- **2 · FFT:** the spots of the image's Fourier transform, which the network reads.\n"
        f"- **3 · Predicted atoms:** each coloured dot is one predicted atom; the green outline is the "
        f"unit cell. Atoms stacked on top of each other appear as rings.\n"
        f"- **4 · Simulated image:** what a microscope would show for the predicted structure; compare it with "
        f"the uploaded image.\n"
        f"- **5 · Side view:** the heights of the atoms in the layer (from the matched structure, relaxed with MACE).\n\n"
        f"#### How the structure was obtained\n"
        f"Closest known structure `{out['template']}` ({out['template_how']})"
        + (", found in the rescue pass" if out["rescued"] else "")
        + ("; element order changed by energy" if out["energy_switched"] else "")
        + ("; the vision-language model's answer was used" if out["vlm_used"] else "")
        + f". {poly_line(out)} {relax_line(out)}\n\n"
        f"**Pixel size used:** {px_used:.4f} Å per pixel" + (" (read from the .dm file)." if from_dm else ".")
    )


def poly_line(out):
    p = out.get("polymorph") or {}
    if not p.get("n_alts"):
        return "**Polymorph check:** no other atom arrangement in the library for this formula and tile."
    if p["switched"]:
        return (f"**Polymorph check:** switched to a better-fitting arrangement "
                f"(match score {p['ncc_before']:.3f} → {p['ncc_after']:.3f}; {p['n_alts']} alternatives compared).")
    return (f"**Polymorph check:** kept this arrangement ({p['n_alts']} alternatives compared, "
            f"none fitted the image better).")


def relax_line(out):
    m = out.get("relax_moved")
    if m is None:
        return "**Heights:** not relaxed (MACE not available)."
    if m > 1.5:
        return f"**Heights:** relaxation skipped (atoms would move {m:.2f} Å, more than the 1.5 Å limit)."
    return f"**Heights:** relaxed with MACE, tile fixed (largest move {m:.2f} Å)."


def check_formula(formula):
    """A readable message instead of a crash when the formula box holds something that is not a formula."""
    from pymatgen.core import Composition
    f = (formula or "").strip()
    hint = ("Write each element with a capital first letter, followed by its number of atoms, "
            "for example MoS2, TaSe2, WSe2 or Bi2Se3.")
    if not f:
        raise gr.Error("Please enter the chemical formula of the material. " + hint)
    try:
        comp = Composition(f)
        if not comp.elements or any(a <= 0 for a in comp.values()):
            raise ValueError
    except Exception:
        raise gr.Error(f"“{f}” is not a valid chemical formula. " + hint)
    return f


def run(image_path, formula, use_vlm=False, px_size=0.05, dm_file=None, progress=gr.Progress()):
    image_path = _path_of(dm_file) or _path_of(image_path)
    if not image_path:
        raise gr.Error("Please upload an image (or a .dm3/.dm4 file), or click one of the test images.")
    formula = check_formula(formula)
    img, px_used = prepare_image(image_path, px_size)
    steps = iter([0.08, 0.2, 0.35, 0.55, 0.65, 0.8, 0.92])
    try:
        out = P.predict(img, formula.strip(), progress=lambda msg: progress(next(steps, 0.95), desc=msg),
                        use_vlm=bool(use_vlm))
    except ValueError as e:
        if "no known structure" in str(e):
            raise gr.Error(f"No 2D structure in the template library has the same formula pattern as {formula} "
                           f"(the same element ratio). The method builds its answer from a known structure, "
                           f"so it cannot predict this material. This is a known limit, not a crash.")
        raise
    st = out["structure"]
    cif = OUT / f"{formula.strip()}_prediction.cif"
    st.pymatgen_converter().to(filename=str(cif))
    steps = pipeline_figure(img.astype(float), out, separate=True)
    from_dm = str(image_path).lower().endswith((".dm3", ".dm4"))
    return (*steps, *step_texts(out), structure_card(st, f"{formula.strip()} — {len(st.elements)} atoms in the tile"),
            figure(img.astype(float), out["answer"]),
            explain_output(out, formula, px_used, from_dm),
            out["answer"], str(cif), truth_check(image_path, st))


# ------------------------------------------------------------------ batch: many images at once
def formula_from_filename(path):
    """MoSe2.png, MoSe2__anything.png, MoSe2_01.png or MoSe2-test.png -> 'MoSe2'."""
    from pymatgen.core import Composition
    stem = Path(path).stem
    for part in (stem.split("__")[0], stem.split("_")[0], stem.split("-")[0], stem):
        try:
            Composition(part)
            return part
        except Exception:
            continue
    return None


def run_batch(files, folder="", use_vlm=False, progress=gr.Progress(), px_size=0.05):
    import zipfile
    files = list(files or [])
    if folder and folder.strip():
        d = Path(folder.strip()).expanduser()
        if not d.is_dir():
            raise gr.Error(f"Folder not found: {d}")
        files += sorted(str(f) for f in d.iterdir()
                        if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".dm3", ".dm4"))
    if not files:
        raise gr.Error("Please upload one or more images. Put the formula at the start of each file name, "
                       "e.g. MoSe2.png or MoSe2__image1.png.")
    out_dir = OUT / "batch"
    if out_dir.exists():
        for f in out_dir.iterdir():
            f.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)
    from pymatgen.core import Composition
    rows, gallery, atom_rows, cards = [], [], [], []
    empty = dict(composition="", atoms="", a="", b="", c="", alpha="", beta="", gamma="", miller="",
                 match_score="", second_opinion_used="", polymorph="", heights="")
    for k, f in enumerate(files):
        path = f if isinstance(f, str) else f.name
        name = Path(path).name
        progress(k / len(files), desc=f"{k + 1}/{len(files)}: {name}")
        formula = formula_from_filename(path)
        if formula is None:
            rows.append(dict(file=name, formula="?", **empty, confidence="formula not found in file name"))
            continue
        try:
            img, _ = prepare_image(path, px_size)
            r = P.predict(img, formula, progress=lambda m: None, use_vlm=bool(use_vlm))
            st = r["structure"]
            stem = Path(name).stem
            st.pymatgen_converter().to(filename=str(out_dir / f"{stem}.cif"))
            (out_dir / f"{stem}.txt").write_text(r["answer"])
            fig = figure(img.astype(float), r["answer"])
            fig.savefig(out_dir / f"{stem}.png", dpi=90, facecolor=fig.get_facecolor())
            plt.close(fig)
            gallery.append((str(out_dir / f"{stem}.png"), f"{formula} · score {r['score']:.3f} · {r['confidence']}"))
            a, b, c = st.lattice.abc
            al, be, ga = st.lattice.angles
            rows.append(dict(file=name, formula=formula,
                             composition="".join(f"{e}{'' if n == 1 else int(n)}" for e, n in
                                                 Composition(" ".join(st.elements)).get_el_amt_dict().items()),
                             atoms=len(st.elements), a=round(a, 3), b=round(b, 3), c=round(c, 3),
                             alpha=round(al, 2), beta=round(be, 2), gamma=round(ga, 2), miller="(0 0 1)",
                             match_score=round(r["score"], 3), confidence=r["confidence"],
                             second_opinion_used="yes" if r["vlm_used"] else "no",
                             polymorph="switched" if (r.get("polymorph") or {}).get("switched") else "kept",
                             heights="relaxed" if (r.get("relax_moved") is not None and r["relax_moved"] <= 1.5)
                             else "from template"))
            sf = pipeline_figure(img.astype(float), r)
            sf.savefig(out_dir / f"{stem}_steps.png", dpi=70, facecolor=sf.get_facecolor())
            plt.close(sf)
            cards.append(structure_card_html(st, f"{name} — {formula}", r["score"], r["confidence"],
                                             out_dir / f"{stem}.png", out_dir / f"{stem}_steps.png",
                                             note=poly_line(r).replace("**", "") + " " + relax_line(r).replace("**", "")))
            for el, (x, y, zz) in zip(st.elements, st.frac_coords):
                atom_rows.append(dict(file=name, element=el, x=round(x % 1, 4), y=round(y % 1, 4),
                                      z=round(zz % 1, 4)))
        except Exception as e:
            rows.append(dict(file=name, formula=formula, **empty, confidence=f"error: {e}"))
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "summary.csv", index=False)
    atoms_table = pd.DataFrame(atom_rows, columns=["file", "element", "x", "y", "z"])
    atoms_table.to_csv(out_dir / "atom_positions.csv", index=False)
    zpath = OUT / "batch_results.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for f in sorted(out_dir.iterdir()):
            z.write(f, f.name)
    cards_html = "".join(c for c in cards if c) or "<p>No structures predicted.</p>"
    return table, cards_html, str(zpath)


def run_batch_uploads(files, use_vlm=False, px_size=0.05, progress=gr.Progress()):
    return run_batch(files, "", use_vlm, progress, px_size)


def run_with_status(image_path, formula, use_vlm=False, px_size=0.05, progress=gr.Progress()):
    out = run(image_path, formula, use_vlm, px_size, progress=progress)
    return (*out, "✅ **Done.** Scroll down: each step is shown under *Behind the scenes*, then the *Output*.")


def run_batch_with_status(files, use_vlm=False, px_size=0.05, progress=gr.Progress()):
    out = run_batch_uploads(files, use_vlm, px_size, progress=progress)
    return (*out, "✅ **Done.** Scroll down for the overview table and one card per image.")


# ------------------------------------------------------------------ look: dark theme with green accents
CSS = """
.gradio-container {background:#121212 !important; color:#ffffff; font-family:'Montserrat',sans-serif;
                   max-width:1250px !important; margin:auto;}
#hero {background:linear-gradient(180deg,#1DB954 0%,#14833b 35%,#121212 100%); border-radius:16px;
       padding:34px 32px 26px 32px; margin-bottom:8px;}
#hero h1 {font-size:40px; font-weight:800; margin:0; color:#ffffff; letter-spacing:-1px;}
#hero p {color:#e8e8e8; font-size:15px; margin:6px 0 16px 0;}
.chip {display:inline-block; background:rgba(0,0,0,.45); color:#fff; border-radius:500px;
       padding:6px 14px; margin:4px 6px 0 0; font-size:13px; font-weight:600;}
.chip b {color:#1DB954;}
.block, .form, .panel {background:#181818 !important; border:none !important; border-radius:12px !important;}
label, .label-wrap span, span[data-testid="block-info"] {color:#b3b3b3 !important; font-weight:600;}
textarea, input[type=text] {background:#242424 !important; color:#ffffff !important;
                            border:1px solid #333 !important; border-radius:8px !important;}
#go {background:#1DB954 !important; color:#000 !important; border:none !important; border-radius:500px !important;
     font-weight:800 !important; font-size:16px !important; padding:14px !important; transition:transform .15s;}
#go:hover {transform:scale(1.03); background:#1ed760 !important;}
#result {background:#181818; border-radius:12px; padding:18px 22px; min-height:120px;}
#result h3 {color:#1DB954; margin-top:0;}
#result code {background:#282828; color:#1ed760;}
input[type=checkbox]:checked {accent-color:#1DB954;}
[data-testid="block-label"] {background:#282828 !important; color:#b3b3b3 !important; border:none !important;}
.gradio-container table, .gradio-container thead, .gradio-container tbody, .gradio-container tr,
.gradio-container td, .gradio-container th {background:#181818 !important; color:#ffffff !important;
                                            border-color:#2a2a2a !important;}
.gradio-container tbody tr:hover td {background:#282828 !important; cursor:pointer;}
#result table {width:auto !important; margin:6px 0 10px 0;}
.card {background:#181818; border-radius:12px; padding:18px 22px; margin:0 0 18px 0;}
.card h4 {color:#1DB954; margin:0 0 10px 0; font-size:17px;}
.card p {color:#e8e8e8; margin:8px 0;}
.card .note {color:#8a8a8a; font-style:italic; font-size:13px;}
.card table.lat {border-collapse:collapse; margin:6px 0 10px 0; width:auto !important;}
.card table.lat th, .card table.lat td {border:1px solid #2a2a2a !important; padding:5px 12px !important;
    font-family:ui-monospace, monospace; background:#181818 !important; color:#fff !important;}
.card table.lat th {color:#b3b3b3 !important;}
.card img {width:100%; border-radius:8px; margin-top:10px; background:#181818;}
#result td, #result th {padding:4px 12px !important; font-family:ui-monospace, monospace;}
#result h4 {color:#1DB954; margin:14px 0 6px 0;}
#status {min-height:64px; padding:10px 14px; border-radius:10px; background:#1f1f1f; color:#e8e8e8;}
#status:empty {background:transparent;}
.verdict {border-radius:14px; padding:18px 24px; margin:6px 0 14px 0; animation:glow 1.6s ease-out 2;}
.verdict .big {font-size:24px; font-weight:800; letter-spacing:-0.3px;}
.verdict .small {font-size:14px; margin-top:4px; opacity:.92;}
.verdict.good {background:linear-gradient(90deg,#0f3d22,#145c31); border:2px solid #1DB954; color:#eafff1;
               box-shadow:0 0 22px rgba(29,185,84,.55);}
.verdict.bad {background:linear-gradient(90deg,#4a1212,#6b1a1a); border:2px solid #ff4d4d; color:#ffecec;
              box-shadow:0 0 22px rgba(255,77,77,.55);}
.verdict.good .big {color:#1ed760;} .verdict.bad .big {color:#ff6b6b;}
@keyframes glow {0% {box-shadow:0 0 0 rgba(0,0,0,0);} 50% {box-shadow:0 0 40px currentColor;} 100% {}}
.padded {padding:6px 12px !important; overflow:visible !important;}
footer {visibility:hidden;}
"""

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.green, neutral_hue=gr.themes.colors.gray,
    font=[gr.themes.GoogleFont("Montserrat"), "ui-sans-serif", "sans-serif"],
).set(
    body_background_fill="#121212", body_text_color="#ffffff",
    block_background_fill="#181818", block_border_width="0px", block_radius="12px",
    input_background_fill="#242424", button_primary_background_fill="#1DB954",
    button_primary_text_color="#000000", checkbox_background_color_selected="#1DB954",
    block_label_background_fill="#282828", block_label_text_color="#b3b3b3",
    table_even_background_fill="#181818", table_odd_background_fill="#202020",
    table_border_color="#2a2a2a", border_color_primary="#2a2a2a",
)

HERO = """
<div id="hero">
  <h1>Atomic Structure Prediction</h1>
  <p>Upload a STEM image and its chemical formula. A CNN reads the unit cell, the pipeline matches it to known
     structures, checks every atom arrangement with a STEM simulation, and uses energy to decide what the image cannot show.</p>
  <span class="chip">Test match <b>95.2%</b></span>
  <span class="chip">RMSD <b>0.040</b> (≈ <b>0.15 Å</b> mean, <b>0.06 Å</b> median)</span>
  <span class="chip">Lattice error <b>0.084 Å</b></span>
  <span class="chip">Team Nanobots_2.0 · Mic Hackathon-3 (Challenge 2.8)</span>
</div>
"""

_major = int(gr.__version__.split(".")[0])
_blocks_kw = {} if _major >= 6 else dict(theme=THEME, css=CSS)
with gr.Blocks(title="STEM → Structure", **_blocks_kw) as demo:
    gr.HTML(HERO)
    EX = make_examples()
    with gr.Tab("Single image Processing"):
        # ---------------- input
        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                image = gr.File(label="1 · Upload a STEM image: PNG, JPG, TIFF, BMP or Gatan .dm3 / .dm4 (any size)",
                                file_types=IMG_TYPES, type="filepath", height=200)
                shown = gr.Image(label="1 · Uploaded STEM image", interactive=False, height=300,
                                 image_mode="L", visible=False)
                loaded = gr.Markdown()
                again = gr.Button("↺  Use another image", size="sm", visible=False)
                formula = gr.Textbox(label="2 · Chemical formula", placeholder="e.g. MoSe2")
                px = gr.Number(label="3 · Pixel size (Å per pixel): 0.05 for the challenge images; for other "
                                     "PNG/TIFF images: field of view in Å ÷ image width in pixels; read from the file for "
                                     ".dm3/.dm4", value=0.05, precision=4)
                use_vlm = gr.Checkbox(label="Step 4b · Second opinion from the fine-tuned vision-language model (as in the submitted results; slower, needs a GPU)", value=False)
                go = gr.Button("Predict structure", elem_id="go")
                status = gr.Markdown("", elem_id="status")
            with gr.Column(scale=2):
                gr.Markdown("#### Test images\nNo image at hand? Click a test image: the image and its formula "
                            "are filled in.", elem_classes=["padded"])
                ex_gallery = gr.Gallery(value=[(p, f) for p, f in EX], columns=3, height=420,
                                        allow_preview=False, show_label=False)

        # ---------------- behind the scenes
        verdict = gr.HTML("")                      # green / red banner for test images, filled after Predict
        gr.Markdown("## Behind the scenes\nHow the uploaded image is turned into a crystal structure, step by step. "
                    "Press **Predict** to fill in the pictures.", elem_id="result")
        step_plots, step_mds = [], []
        for k, txt in enumerate(step_texts()):
            with gr.Row(equal_height=False):
                step_plots.append(gr.Plot(show_label=False, scale=3))
                step_mds.append(gr.Markdown(txt, elem_id="result"))

        # ---------------- output
        gr.Markdown("## Output", elem_id="result")
        card = gr.Markdown("The lattice (a, b, c, α, β, γ), the composition and every atom's position will "
                           "appear here.", elem_id="result")
        plot = gr.Plot(show_label=False)
        explain = gr.Markdown(elem_id="result")
        with gr.Row():
            cif = gr.File(label="Download Result (CIF)")
            with gr.Accordion("Same structure in the dataset's text format (to copy)", open=False):
                answer = gr.Textbox(show_label=False, lines=8)

        image.change(preview_upload, inputs=[image, formula], outputs=[shown, loaded, formula, image, again])
        again.click(lambda: None, outputs=image)          # clearing the file brings the upload box back

        def pick(evt: gr.SelectData):
            p, f = EX[evt.index]
            return p, f
        ex_gallery.select(pick, outputs=[image, formula])
        # 1) at once: grey button + "working" message; 2) the prediction, with its progress bar in the status
        # line only (the panels stay still); 3) the button comes back
        go.click(lambda: (gr.update(value="⏳  Working…", interactive=False), "",
                          "⏳ **Working…** this takes about 20–60 seconds. The progress bar below shows each step."),
                 outputs=[go, verdict, status], queue=False) \
          .then(run_with_status, inputs=[image, formula, use_vlm, px],
                outputs=[*step_plots, *step_mds, card, plot, explain, answer, cif, verdict, status],
                show_progress_on=[status]) \
          .then(lambda st: (gr.update(value="Predict structure", interactive=True),
                            "❌ **Stopped.** See the message in the corner of the page." if st.startswith("⏳") else st),
                inputs=status, outputs=[go, status], queue=False)

    with gr.Tab("Batch Processing"):
        BEX = batch_examples(EX)
        # ---------------- input
        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                files = gr.File(label="1 · Upload STEM images (select or drag several at once). Start each file "
                                      "name with the formula: MoSe2.png, MoSe2__scan1.dm4, WSe2_03.tif",
                                file_count="multiple", file_types=IMG_TYPES, height=200)
                px_b = gr.Number(label="2 · Pixel size (Å per pixel, same for all images; .dm3/.dm4 files use "
                                       "their own)", value=0.05, precision=4)
                use_vlm_b = gr.Checkbox(label="Step 4b · Second opinion from the fine-tuned vision-language model (as in the submitted results; slower, needs a GPU)", value=False)
                go_b = gr.Button(" Predict Structure", elem_id="go")
                status_b = gr.Markdown("", elem_id="status")
            with gr.Column(scale=2):
                gr.Markdown("#### Test images\nNo images at hand? Load the six test images (named with "
                            "their formula) with one click.", elem_classes=["padded"])
                gr.Gallery(value=[(p, Path(p).stem.split("__")[0]) for p in BEX], columns=3, height=300,
                           allow_preview=False, show_label=False)
                load_ex = gr.Button("Use these test images", size="sm")
        load_ex.click(lambda: BEX, outputs=files)

        # ---------------- output
        gr.Markdown("## Output\nOne row per image, then one card per image. In each card, open "
                    "**Behind the scenes** to see how that image was processed.", elem_id="result")
        table = gr.Dataframe(label="Overview: lattice (a, b, c in Å; α, β, γ in degrees), composition, Miller "
                                   "index, confidence, polymorph check, heights", wrap=True)
        zip_out = gr.File(label="Download everything (zip: CIF, structures, pictures, both tables)")
        cards_out = gr.HTML()
        go_b.click(lambda: (gr.update(value="⏳  Working…", interactive=False),
                            "⏳ **Working…** about 20–60 seconds per image. The progress bar below shows which image."),
                   outputs=[go_b, status_b], queue=False) \
            .then(run_batch_with_status, inputs=[files, use_vlm_b, px_b],
                  outputs=[table, cards_out, zip_out, status_b], show_progress_on=[status_b]) \
            .then(lambda st: (gr.update(value=" Predict Structure", interactive=True),
                              "❌ **Stopped.** See the message in the corner of the page." if st.startswith("⏳") else st),
                  inputs=status_b, outputs=[go_b, status_b], queue=False)

if __name__ == "__main__":
    import os
    launch_kw = dict(theme=THEME, css=CSS) if _major >= 6 else {}
    # python app.py --share  -> also prints a temporary public link (https://....gradio.live)
    # Optional password: export APP_USER=team APP_PASSWORD=something   before starting
    share = "--share" in sys.argv
    auth = (os.environ["APP_USER"], os.environ["APP_PASSWORD"]) if os.environ.get("APP_PASSWORD") else None
    demo.launch(server_name="0.0.0.0", server_port=7860, share=share, auth=auth, **launch_kw)
