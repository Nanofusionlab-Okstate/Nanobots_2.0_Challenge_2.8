"""
app.py -- demo web page for our pipeline: upload a STEM image + type the formula -> crystal structure.

Run from the project folder:   python app.py
Then open   http://localhost:7860   in your browser (Windows too: WSL forwards localhost).
Needs: pip install gradio   (plus everything the pipeline already uses)

Behind the button: src/predict_one.py -> CNN -> template library -> physics check -> energy pick
(v4); tick "Also ask the fine-tuned VLM" for v5 (needs the GPU and outputs/12_finetune_vlm/lora_adapter).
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
def make_examples(n=6):
    test = pd.read_parquet(glob.glob(f"{ROOT}/data/c2db_stem/data/test-*.parquet")[0],
                           columns=["id", "image", "question"])
    ex = []
    for _, r in test.sample(n, random_state=1).iterrows():
        raw = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
        path = OUT / f"example_{r.id}.png"
        Image.open(io.BytesIO(raw)).convert("L").save(path)
        ex.append([str(path), formula_from_question(r.question)])
    return ex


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
    plt.style.use("dark_background")
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.6]),
                           facecolor="#181818")
    for x in ax:
        x.set_facecolor("#181818")
    ax[0].imshow(shown, cmap="gray", extent=ext)
    for k, e in enumerate(s["el"]):
        m = aidx == k
        # bigger dots; atoms stacked in one column show as rings (lightest element = biggest ring)
        size = [150, 80, 35, 15][min(els.index(e), 3)]
        ax[0].scatter(apos[m, 1] * psc.PX, apos[m, 0] * psc.PX, s=size, color=col[e], edgecolor="white",
                      linewidth=0.8, label=e if e not in ax[0].get_legend_handles_labels()[1] else None)
    ax[0].plot(tile[:, 1] * psc.PX, tile[:, 0] * psc.PX, color="#1DB954", lw=2.4, label="tile")
    ax[0].set_xlim(0, n * psc.PX); ax[0].set_ylim(n * psc.PX, 0)
    ax[0].legend(loc="upper right", fontsize=9, framealpha=0.85, facecolor="#282828", markerscale=0.8)
    ax[0].set_title("Your image + our atoms and tile")

    # what the CNN also sees: the FFT (repeating patterns become sharp dots)
    win = np.outer(np.hanning(n), np.hanning(n))            # soft edges: removes the "+" streaks
    f = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((img - img.mean()) * win))))
    k_max = 0.5 / psc.PX                                   # highest spatial frequency (1/Å)
    crop = n // 6                                          # zoom in on the centre: where the dots are
    c0 = n // 2
    fc = f[c0 - crop:c0 + crop, c0 - crop:c0 + crop]
    kx = k_max * crop / (n // 2)
    ax[1].imshow(fc, cmap="magma", extent=(-kx, kx, kx, -kx), vmin=np.percentile(fc, 50),
                 vmax=np.percentile(fc, 99.9))
    ax[1].set_title("FFT of your image (what the CNN reads)")
    ax[1].set_xlabel("spatial frequency (1/Å)")
    ax[1].text(0.02, 0.02, "dot spacing → tile size\ndot angles → tile shape", transform=ax[1].transAxes,
               fontsize=8, color="#b3b3b3", va="bottom")

    ax[2].imshow(sim, cmap="gray", extent=ext)
    ax[2].set_title(f"What our structure would look like (score {q:.3f})")
    for k in (0, 2):
        ax[k].set_xlabel("Å")
    zc = s["frac"][:, 2] * s["cell"][2]
    zc = zc - (zc.max() + zc.min()) / 2
    jit = (s["frac"][:, 0] % 1) * 0.6 - 0.3
    for e in els:
        m = np.array(s["el"]) == e
        ax[3].scatter(jit[m], zc[m], s=90, color=col[e], label=e)
    ax[3].set_xlim(-1, 1); ax[3].set_xticks([])
    ax[3].set_ylabel("height in layer (Å)")
    ax[3].set_title("Side view (heights from the\nmatched known structure)")
    ax[3].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ the button
def run(image_path, formula, use_vlm=False, progress=gr.Progress()):
    if not image_path or not formula:
        raise gr.Error("Please upload an image and type the chemical formula (e.g. MoSe2).")
    img = np.array(Image.open(image_path).convert("L"))
    if img.shape != (256, 256):
        img = np.array(Image.fromarray(img).resize((256, 256)))
    steps = iter([0.1, 0.3, 0.5, 0.7, 0.85])
    out = P.predict(img, formula.strip(), progress=lambda msg: progress(next(steps, 0.95), desc=msg),
                    use_vlm=bool(use_vlm))
    st = out["structure"]
    a, b, c = st.lattice.abc
    al, be, ga = st.lattice.angles
    badge = {"high": "🟢 HIGH", "medium": "🟡 MEDIUM", "low": "🔴 LOW"}[out["confidence"]]
    summary = (
        f"### {formula} — {len(st.elements)} atoms in the tile\n"
        f"**Tile:** a = {a:.3f} Å, b = {b:.3f} Å, c = {c:.2f} Å, α = {al:.1f}°, β = {be:.1f}°, γ = {ga:.1f}°\n\n"
        f"**Confidence:** {badge} (physics score {out['score']:.3f}; ≥ 0.95 was right about 92% of the time "
        f"on our validation set)\n\n"
        f"**How we got it:** CNN read the tile as about {out['cnn_tile'][0]:.2f} × {out['cnn_tile'][1]:.2f} Å, "
        f"γ ≈ {out['cnn_tile'][2]:.0f}° → closest known structure: `{out['template']}` "
        f"({out['template_how']}) → refined against your image"
        + (" (found in the rescue pass)" if out["rescued"] else "")
        + (" → element order changed by energy (the image cannot show it)" if out["energy_switched"] else "")
        + (" → the fine-tuned VLM's answer won (fits the image as well, lower energy)" if out["vlm_used"] else "")
        + ".\n\n*Heights and c come from the matched known structure: a top-view image cannot show them.*"
    )
    cif = OUT / f"{formula.strip()}_prediction.cif"
    st.pymatgen_converter().to(filename=str(cif))
    return figure(img.astype(float), out["answer"]), summary, out["answer"], str(cif)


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


def run_batch(files, folder="", use_vlm=False, progress=gr.Progress()):
    import zipfile
    files = list(files or [])
    if folder and folder.strip():
        d = Path(folder.strip()).expanduser()
        if not d.is_dir():
            raise gr.Error(f"Folder not found: {d}")
        files += sorted(str(f) for f in d.iterdir()
                        if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"))
    if not files:
        raise gr.Error("Please upload one or more images. Put the formula at the start of each file name, "
                       "e.g. MoSe2.png or MoSe2__image1.png.")
    out_dir = OUT / "batch"
    if out_dir.exists():
        for f in out_dir.iterdir():
            f.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)
    from pymatgen.core import Composition
    rows, gallery, atom_rows = [], [], []
    empty = dict(composition="", atoms="", a="", b="", c="", alpha="", beta="", gamma="", miller="",
                 score="", vlm_used="")
    for k, f in enumerate(files):
        path = f if isinstance(f, str) else f.name
        name = Path(path).name
        progress(k / len(files), desc=f"{k + 1}/{len(files)}: {name}")
        formula = formula_from_filename(path)
        if formula is None:
            rows.append(dict(file=name, formula="?", **empty, confidence="formula not found in file name"))
            continue
        try:
            img = np.array(Image.open(path).convert("L"))
            if img.shape != (256, 256):
                img = np.array(Image.fromarray(img).resize((256, 256)))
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
                             score=round(r["score"], 3), confidence=r["confidence"],
                             vlm_used="yes" if r["vlm_used"] else "no"))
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
    return table, atoms_table, gallery, str(zpath)


def run_batch_uploads(files, use_vlm=False, progress=gr.Progress()):
    return run_batch(files, "", use_vlm, progress)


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
  <h1>STEM → Structure</h1>
  <p>Drop in a microscope image and its formula. We read the tile with our CNN, match it to known
     structures, check it with a STEM simulation, and let energy decide what the image cannot show.</p>
  <span class="chip">Validation match <b>93.0%</b></span>
  <span class="chip">RMSD <b>0.071</b></span>
  <span class="chip">Lattice error <b>0.060 Å</b></span>
  <span class="chip">Team B · Mic Hackathon 3</span>
</div>
"""

_major = int(gr.__version__.split(".")[0])
_blocks_kw = {} if _major >= 6 else dict(theme=THEME, css=CSS)
with gr.Blocks(title="STEM → Structure", **_blocks_kw) as demo:
    gr.HTML(HERO)
    with gr.Tab("One image"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                image = gr.Image(type="filepath", label="1 · Your STEM image (256 × 256, 0.05 Å/pixel)",
                                 image_mode="L", height=300, sources=["upload", "clipboard"])
                formula = gr.Textbox(label="2 · Chemical formula", placeholder="e.g. MoSe2")
                use_vlm = gr.Checkbox(label="Also ask our fine-tuned VLM (v5 · slower, needs the GPU)", value=False)
                go = gr.Button("▶  Predict structure", elem_id="go")
            with gr.Column(scale=2):
                summary = gr.Markdown("### Ready when you are\nUpload an image, type the formula and press "
                                      "**Predict**. Or pick a test image below.", elem_id="result")
                answer = gr.Textbox(label="Structure (a b c / α β γ / element x y z)", lines=8)
                cif = gr.File(label="Download structure (CIF)")
        plot = gr.Plot(label="Checked against your image", show_label=False)
        gr.Examples(make_examples(), inputs=[image, formula], label="Try a test image")
        go.click(run, inputs=[image, formula, use_vlm], outputs=[plot, summary, answer, cif])

    with gr.Tab("Batch Processing)"):
        gr.Markdown("### Upload many images at once\nPut the **formula at the start of each file name**: "
                    "`MoSe2.png`, `MoSe2__image1.png` or `WSe2_03.png`. Every image is predicted in turn; "
                    "you get the full lattice (a, b, c, α, β, γ), composition and Miller index for each image, every "
                    "atom's position, a picture for each image, and one zip with all CIF files, structures, "
                    "pictures and both tables.", elem_id="result")
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                files = gr.File(label="STEM images (select or drag several at once)", file_count="multiple",
                                file_types=[".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"])
                use_vlm_b = gr.Checkbox(label="Also ask our fine-tuned VLM (v5 · slower)", value=False)
                go_b = gr.Button("▶  Predict all", elem_id="go")
                zip_out = gr.File(label="Download everything (zip)")
            with gr.Column(scale=2):
                table = gr.Dataframe(label="Results: lattice (a, b, c in Å; α, β, γ in degrees), composition, "
                                           "Miller index, confidence", wrap=True)
                atoms_df = gr.Dataframe(label="All atom positions (fractional x, y, z)", wrap=True,
                                        max_height=320)
        gallery = gr.Gallery(label="Each image checked against our structure", columns=1, rows=None,
                             height="auto", object_fit="contain", preview=False, allow_preview=True)
        go_b.click(run_batch_uploads, inputs=[files, use_vlm_b], outputs=[table, atoms_df, gallery, zip_out])

if __name__ == "__main__":
    launch_kw = dict(theme=THEME, css=CSS) if _major >= 6 else {}
    demo.launch(server_name="0.0.0.0", server_port=7860, **launch_kw)