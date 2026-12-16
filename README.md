# STEM image → 2D crystal structure
**Team B · Mic Hackathon 3 (Dec 15–17, 2026) · Challenge 2.8 "Atomic structure from STEM images"**
Oklahoma State University · Nanofusion Lab

Given a simulated STEM (scanning transmission electron microscope) image of a 2D material and its
chemical formula, we predict the full crystal structure: the repeating tile (lattice a, b, c, α, β, γ),
the atom types, and every atom's position.

![Our pipeline](docs/figures/fig1_pipeline.png)

---

## Results

Scored exactly like the JARVIS leaderboard (pymatgen `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)`).
All choices were made on **validation** (315 images held out from training, split by material);
**test** (352 images) is reported for information only and was never used to choose anything.

| Version | What it adds | Val match | Val RMSD | Val lattice-a MAE | Test match | Test RMSD | Test lattice-a MAE |
|---|---|---|---|---|---|---|---|
| Baseline | formula lookup only | – | – | – | 46.0% | 0.155 | 0.51 Å |
| v1 | + our CNN + template library | 83.8% | 0.147 | 0.265 Å | 82.7% | 0.134 | 0.304 Å |
| v3 | + physics check (forward STEM simulation) | 88.3% | 0.087 | 0.087 Å | 87.2% | 0.0995 | 0.129 Å |
| v4 | + energy pick (MACE) | 92.1% | 0.084 | 0.087 Å | 93.5% | 0.093 | 0.129 Å |
| **v5 (final)** | **+ fine-tuned VLM answer as extra candidate, checked by physics + energy** | **93.0%** | **0.071** | **0.060 Å** | **94.6%** | **0.074** | **0.084 Å** |
| *VLM alone (comparison)* | *Qwen2.5-VL-7B + LoRA, writes the answer as text* | *76.8%* | *0.091* | *0.340 Å* | *82.9%* | *0.104* | *0.290 Å* |

**Targets:** lattice-a MAE < 0.3 Å ✅ and RMSD < 0.1 ✅ (both met on validation and test).
Without the VLM, v4 is a lighter version that also meets both targets.

![Progress](docs/figures/fig2_progress.png)

*Match rate* = share of images whose predicted structure can be overlaid on the true one.
*RMSD* = root-mean-square atom distance after the overlay, divided by (V/n)^(1/3) (unitless),
averaged over matched images. *Lattice-a MAE* is scored separately because RMSD ignores tile size.

---

## How it works

**1. Our CNN reads the tile from the image** (`03_train_lattice_cnn.py`).
A ResNet-34 we trained from scratch on this task sees the image **and its 2D FFT** (repeating
patterns become sharp dots in Fourier space; idea from Vasudevan, Kalinin et al. 2018). It predicts the
tile shape (hexagonal / rectangular / other, ~96% correct) and the side lengths a, b. Trained in about
2 minutes on one RTX 5090.

**2. A library of 3,155 known structures proposes candidates** (`05_build_candidates.py`, `src/templates.py`).
A top-view image cannot show atom heights or atoms hidden behind each other, so we do not guess them:
we take known structures with the same formula, or the same formula pattern with the elements swapped
in (MoS₂ → WSe₂), sort them by "right shape first, then closest size", and keep the top 30.
Important lesson: our first version *filtered* candidates by the atom count in the formula, but the
formula given is the **reduced** one (NiBr, while the real tile holds Ni₂Br₂). Sorting instead of
filtering raised the match rate from 56% to 84%.

**3. A physics check picks and refines** (`07_physics_check.py`, `src/stem_physics_check.py` by Evelyn).
For each candidate we **simulate the STEM image it would produce** (each atom column a blurred spot,
brightness ∝ ΣZ^1.7, 0.05 Å per pixel), align it with the real image (rotation, mirror, shift) and score
the match (correlation, 1 = identical). The best candidate is kept and its a, b, γ are fine-tuned until
the simulated and real images line up. If the score stays below 0.9, up to 30 candidates are tried.
This took the lattice-a error from 0.265 to 0.087 Å. The score also works as a **confidence meter**:
images scoring ≥ 0.95 are right about 92% of the time.

![Physics score as confidence](docs/figures/fig6_confidence.png)

**4. Energy decides what the image cannot show** (`13_energy_pick.py`).
When two elements appear equally often (I and Se in CoSeI), they often sit in the **same column**:
from the top, "I outside / Se inside" and "Se outside / I inside" give the same picture. Nature picks
the lower-energy arrangement, so we build every such option and ask **MACE-MP**, a machine-learned
interatomic potential trained on quantum-mechanics data, for its energy. Validation match: 88.3% → 92.1%.

![Example: our prediction checked against the image](docs/figures/example_prediction.png)
*Left: real image with our atoms and tile. Middle: the image our structure would produce. Right:
difference (white = agreement). Far right: atom heights, true (open) vs ours (filled).*

---

## Why these choices?

**Why a CNN (and not only a big AI model)?** The tile size must be *measured* from the image. A small CNN
on image + FFT does this well, trains in minutes, and its errors are then fixed by the physics check.

**Why templates?** Heights, c and atoms stacked in one column are invisible from the top. Known
structures supply them. Our tests showed the right structure type exists in the library for 99.7% of
test images, so the hard part is *choosing*, which is what physics and energy do.

**Why a physics check?** It compares every answer with the actual image, using the same physics that
made the image, instead of trusting a model's guess. The organizers explicitly encouraged forward
simulation.

**Why a VLM?** A fine-tuned vision-language model (Qwen2.5-VL-7B, the MicroscopyGPT-style approach)
writes the whole structure as text. We trained it on the same split for a fair comparison: alone it
learns the task (77% match) but guesses the tile size (0.34 Å error), because it writes numbers instead
of measuring them. But it gets different images right than our pipeline (11 validation images only the
VLM matched). So in **v5** its answer becomes one more candidate: physics refines its tile against the
image, energy picks its element order, and it replaces our answer only if it fits the image about as
well (score at most 0.05 lower) and is clearly lower in energy (> 0.2 eV/atom). Result: 92.1% → 93.0%
match, RMSD 0.084 → 0.071, lattice error 0.087 → 0.060 Å (`15_add_vlm_candidate.py`).
In short: *the VLM proposes, physics and energy check.*

---

## Where it still fails (and why)

![Why images did not match](docs/figures/why_unmatched_v4.png)

In v4, 25 of 315 validation images did not match (22 in v5). Most look right from the top (physics score > 0.95) but
are wrong in 3D:
- **Wrong atom count (11):** e.g. PdS, where the true tile holds 4 atoms stacked as 2 layers and ours 2;
  both look almost the same from above.
- **Wrong tile (7):** genuinely hard images (low physics score), e.g. Al₂Br₆, Mo₂S₆.
- **Heights (3) and remaining stacking order (4):** flat vs buckled layers, invisible from the top.

Domain analysis (Famida) found that **55.7% of all training structures have atoms overlapping in
projection**: one bright spot can hide several atoms. This is a physical limit of top-view imaging,
not a coding error.

---

## What we tried that did not help (measured on validation)
- **Trusting the formula's atom count** → removed the right answer for half the materials (fixed in v1).
- **Letting the image choose the element order** → the image cannot tell; match dropped 88% → 84%.
  Energy (v4) solved it instead.
- **An atom-count model** (ours 93%, Mehran's CatBoost 97% accurate) → no gain: tile-size sorting
  already carried that information.

---

## Repository

| Script | What it does |
|---|---|
| `scripts/01_baseline_formula_lookup.py` | baseline: formula lookup only |
| `scripts/02_upper_bound_tests.py` | "if we knew X perfectly" tests (best possible template: 99.7% match) |
| `scripts/03_train_lattice_cnn.py` | **trains our CNN** (tile shape + a, b, γ) |
| `scripts/04_predict_atom_count.py` | atom-count model (tested, not used) |
| `scripts/05_build_candidates.py` | candidate structures from the template library (run with `--no_atom_count`) |
| `scripts/07_physics_check.py` | physics check: simulate, pick, refine → v3 |
| `scripts/08_make_figures.py` | figures for the report |
| `scripts/10_plot_predictions.py` | per-image pictures (`--which failed / best / random`) |
| `scripts/11_unmatched_data.py` | sorts failures into causes |
| `scripts/12_finetune_vlm.py` | fine-tunes the VLM (comparison) |
| `scripts/13_energy_pick.py` | energy pick of element order → v4 |
| `scripts/14_energy_atom_count.py` | energy pick of atom count (experiment) |
| `scripts/15_add_vlm_candidate.py` | VLM answer as extra candidate → **v5 (final)** |
| `src/stem_physics_check.py` | forward STEM simulator + scoring (by Evelyn) |
| `src/templates.py`, `src/structure_utils.py` | template library, reading/writing/scoring structures |
| `src/predict_one.py`, `app.py` | the whole pipeline for one image + a demo web page |

Naming rules: lowercase_with_underscores, scripts numbered in run order, shared code in `src/`,
outputs in `outputs/<script name>/` (not on GitHub: data, models and outputs are large).

### Run it
```bash
# Ubuntu (WSL2) + Python venv, NVIDIA GPU for steps 03 and 12
pip install -r requirements.txt
hf download knc6/microscopygpt-c2db-stem --repo-type dataset --local-dir data/c2db_stem
python scripts/03_train_lattice_cnn.py
python scripts/05_build_candidates.py --no_atom_count
python scripts/07_physics_check.py
python scripts/13_energy_pick.py           # v4 ("light" version, no VLM): outputs/13_energy_pick/
python scripts/12_finetune_vlm.py          # fine-tune the VLM (GPU, about 1 hour)
python scripts/15_add_vlm_candidate.py     # v5 = final submission files: outputs/15_add_vlm_candidate/
python scripts/08_make_figures.py          # figures
python app.py                              # demo page at http://localhost:7860 (tick "VLM" for v5)
```
A one-command `run.sh`, `requirements.txt` and a Dockerfile are being added for the final submission.

---

## Team
| Person | Role |
|---|---|
| Karishma | lead; pipeline code, experiments, submission |
| Hasitha | models (CNN, VLM) |
| Evelyn | physics: forward STEM simulator and physics check |
| Mehran | parallel CatBoost pipeline (atom count, lattice, ranking); report and video |
| Famida, Naga | materials-domain analysis: Z-contrast, atom overlap, failure analysis |

## Credits and references
- Dataset: knc6/microscopygpt-c2db-stem (Hugging Face), from the C2DB database (Haastrup et al., *2D Materials* 5, 042002, 2018); challenge and MicroscopyGPT by Kamal Choudhary.
- Image simulation follows the JARVIS-tools STEM convolution model; scoring uses pymatgen (Ong et al., 2013).
- CNN on image + FFT with uncertainty: Vasudevan, Kalinin et al., *npj Computational Materials* (2018).
- Energies: MACE-MP foundation potential (Batatia et al.).
- VLM: Qwen2.5-VL-7B-Instruct, fine-tuned with LoRA (Hu et al., 2021).