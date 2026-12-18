# Atomic Structure Prediction
### From one STEM image to a full 3D crystal structure

**Team Nanobots 2.0 · Mic Hackathon 3, Challenge 2.8 "Predicting atomic structure from STEM images" ·
Dec 15–17, 2026 · Oklahoma State University**

The challenge covers a broad range of 2D materials from the C2DB database: transition-metal
dichalcogenides (MoS₂, WSe₂, TaSe₂), Janus layers (MoSSe), MXenes (Nb₂CO₂, Zr₂CF₂), metal halides (NiBr₂,
CoSeI) and many other structure types. For each material we receive a simulated HAADF-STEM image and its
chemical formula, and our pipeline predicts the complete crystal structure: the lattice (a, b, c, α, β, γ),
the element on every site and the fractional coordinates (x, y, z) of every atom, written as CIF / POSCAR.
Data: 3,155 training images and 352 test images.

<img width="2896" height="2956" alt="Pipeline architecture" src="https://github.com/user-attachments/assets/ed6cd070-e54f-456c-bd17-567f53ae0361" />

*How the pipeline works, shown on one example: a simulated HAADF-STEM image of 2H-MoS₂. The same steps run
on every material in the dataset; step numbers as in Section 3. Row 1 reads the image and matches it to known
structures, row 2 refines the best match, row 3 shows the result. For this example, the image, its FFT, the
simulated images and their match scores are computed with our forward model; atom views, energy levels and
the language-model block are schematic. "Error by stage" and "Key numbers" are for the full test set
(352 images, many materials); lookup = organizers' formula-lookup baseline; height relaxation (Step 6) was
added before the polymorph check (Step 5).*

**▶ Demo video and web app:** [Section 10](#10-the-web-app) · **Run it:** [Section 8](#8-how-to-run-it) · **Trained weights:** [release](https://github.com/Nanofusionlab-Okstate/Nanobots_2.0_Challenge_2.8/releases/tag/challenge-2.8-final)

---

## Contents
1. [Results at a glance](#1-results-at-a-glance)
2. [The problem, and why it is hard](#2-the-problem-and-why-it-is-hard)
3. [The pipeline, step by step](#3-the-pipeline-step-by-step)
4. [The physics behind the pipeline](#4-the-physics-behind-the-pipeline)
5. [How we got here: from baseline to final](#5-how-we-got-here-from-baseline-to-final)
6. [Why we stop here: what limits further improvement](#6-why-we-stop-here-what-limits-further-improvement)
7. [Is the score real? Honesty checks](#7-is-the-score-real-honesty-checks)
8. [How to run it](#8-how-to-run-it)
9. [Repository structure](#9-repository-structure)
10. [The web app](#10-the-web-app)
11. [Libraries and compute](#11-libraries-and-compute)
12. [References](#12-references)
13. [Team](#13-team)

---

## 1. Results at a glance

Test set: 352 held-out images, never used for any decision. Scored exactly like the JARVIS-Leaderboard
(pymatgen `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)`).

| | Organizers' baseline | Our pipeline | Challenge target |
|---|---|---|---|
| Structures matched | 46.0 % | 95.2 % | – |
| RMSD (leaderboard, normalized) | 0.155 | 0.040 | < 0.1 ✅ |
| RMSD in Å (mean / median) | – | 0.15 Å / 0.06 Å | – |
| Lattice a, mean absolute error | 0.51 Å | 0.084 Å | < 0.3 Å ✅ |

- **Match rate:** share of images whose predicted structure can be superimposed on the true one.
- **RMSD:** root-mean-square distance between predicted and true atoms after that superposition, divided by
  (V/n)^⅓ (the typical interatomic spacing) and averaged over matched images. Multiplying back by (V/n)^⅓
  gives the error in Å.
- **Lattice-a MAE** is scored separately, because the RMSD superposition rescales the cell.

---

## 2. The problem, and why it is hard

A STEM image is a **top-down projection**. It shows where the atom columns are in the plane and how heavy
they are, but:

- **Heights (z) are invisible.** All atoms in a column project onto the same spot.
- **Light atoms are faint.** HAADF intensity scales roughly as Z^1.7, so S, O or F next to W or Mo are weak.
- **Different structures can look alike.** Polymorphs (for example 1T and 2H MoS₂) and element orderings
  differ by one shifted atom layer or one swapped pair of elements.
- **The formula is reduced.** "NiBr" may describe a cell containing Ni₂Br₂, so the atom count is not given.

Recovering a 3D structure from a 2D projection is an **inverse problem**: many structures are consistent with
the same image. Our approach combines what the image *can* determine (the lattice and the in-plane pattern)
with physics that supplies what it *cannot* (atom heights and element order).

---

## 3. The pipeline, step by step

**Input:** one image (256 × 256 pixels at 0.05 Å per pixel) and the chemical formula. Step numbers match the
figure at the top and the web app. Each step ends with its **measured effect on the test set** (352 images);
every setting was chosen on the validation set (315 images).

| After step | Match rate | RMSD | MAE(a) |
|---|---|---|---|
| Baseline (formula lookup, no image) | 46.0 % | 0.155 | 0.51 Å |
| 2 + 3 library: CNN lattice + closest known structure | 82.7 % | 0.134 | 0.304 Å |
| 3: + forward simulation and refinement | 87.2 % | 0.0995 | 0.129 Å |
| 4: + element order from energy | 93.5 % | 0.093 | 0.129 Å |
| 4b: + second opinion (vision-language model) | 94.6 % | 0.074 | 0.084 Å |
| 5 + 6: + polymorph check and height relaxation (**final**) | **95.2 %** | **0.040** | **0.084 Å** |

### Step 1 · Image preprocessing
The image is resampled to 0.05 Å per pixel and cropped (or padded) to 256 × 256, the format of the training
images. For Gatan .dm3/.dm4 files the pixel size is read from the file's calibration.

### Step 2 · Lattice detection: a CNN reads the repeating tile
`scripts/03_train_lattice_cnn.py` → `outputs/03_train_lattice_cnn/` (`training_log.csv`, `summary.json`)

The first task is to find the **unit cell in the plane**: its side lengths a, b and the angle γ. A periodic
pattern becomes sharp spots in the Fourier transform, so the network receives **two channels**: the image and
its FFT power spectrum (following Vasudevan et al., 2018).

| | |
|---|---|
| **Architecture** | ResNet-34 (`timm`, ≈ 21 M parameters), first layer adapted to 2 input channels (image, log \|FFT\|), each 256 × 256; initialised from ImageNet-pretrained weights |
| **Outputs (two heads)** | tile shape as a **class** (γ = 60°, 90°, 116°, 119°, 120° or "other") and a, b, γ by **regression** (standardized targets) |
| **Loss** | cross-entropy (shape) + smooth L1 (a, b, γ) |
| **Optimizer** | AdamW, weight decay 10⁻⁴; one-cycle learning-rate schedule, peak 3 × 10⁻⁴; batch size 64; bf16 mixed precision |
| **Regularization** | dropout 0.2 before the heads; augmentations that leave a, b, γ unchanged: 90° rotations, flips, ±20 % contrast, noise |
| **Data** | ≈ 2,840 training images; **315 validation images from 10 % of the materials** (split by material, so no material is in both) |
| **Training length** | 60 epochs, no early stopping; the checkpoint with the lowest validation MAE(a) + MAE(b) + (1 − shape accuracy) is kept (**epoch 58**) |
| **Uncertainty** | 20 Monte-Carlo dropout passes at prediction; their spread gives the uncertainty of a and b |
| **Compute** | NVIDIA RTX 5090: **1.7 min** for 60 epochs (≈ 2 s per epoch) |

<img width="2888" height="986" alt="Lattice CNN training curves" src="https://github.com/user-attachments/assets/a134bedd-c3b6-4412-aa50-b9ef18446888" />

*Training loss (cross-entropy + smooth L1) falls from 2.17 to 0.29. On validation, the MAE of a and b falls
from ≈ 1.0 Å to 0.30 / 0.34 Å and the tile-shape accuracy rises from 34 % to 80 %; both plateau after about
epoch 40. The log records validation errors rather than a validation loss. Dashed line: kept checkpoint.*

**CNN alone** (kept checkpoint, 20 MC-dropout passes):

| | Shape accuracy | MAE a | MAE b | MAE γ |
|---|---|---|---|---|
| Validation (315) | 79.7 % | 0.297 Å | 0.348 Å | 1.76° |
| Test (352) | 78.7 % | 0.322 Å | 0.328 Å | 1.53° |

**Effect:** together with the template library of Step 3, the CNN lattice raises the match rate from
**46.0 %** (formula only) to **82.7 %** (RMSD 0.155 → 0.134, MAE(a) 0.51 → 0.304 Å).

### Step 3 · Forward STEM simulation: known structures, simulated and compared
`scripts/05_build_candidates.py`, `src/templates.py`, `scripts/07_physics_check.py`, `src/stem_physics_check.py`
- **Template library:** 3,155 known 2D structures (C2DB). Candidates have the same formula, or the same
  formula pattern with the elements substituted (MX₂ → MoS₂). They are ranked by tile shape first, then by
  closeness of a and b to the CNN prediction; the top 30 are kept.
- **Forward simulation:** for each candidate we simulate its HAADF image (each atom a probe-blurred spot of
  intensity ∝ Z^1.7), align it with the measured image (rotation, mirror, shift) and compute the **match
  score**.
- **Refinement:** for the best candidate, a, b and γ are refined by least squares until the simulated and
  measured images overlap. If the best score is below 0.9, up to 30 candidates are tried ("rescue" pass).

**Effect:** match **82.7 % → 87.2 %** (+4.5 points), RMSD 0.134 → **0.0995** (below the 0.1 target),
MAE(a) 0.304 → **0.129 Å** (well below the 0.3 Å target).

### Step 4 · Element order from energy
`scripts/13_energy_pick.py`
When two elements occur equally often (for example I and Se in CoSeI), the image cannot always tell which
site each occupies. We compute the energy of every possible assignment with the **MACE-MP-0** interatomic
potential and keep the lowest, if it is lower by more than 0.1 eV/atom.

**What is MACE?** A machine-learned interatomic potential: a neural network that predicts a structure's
energy and the force on every atom, close to a quantum-mechanics (DFT) calculation but in milliseconds. It is
an equivariant message-passing network, so rotating the structure does not change its energy. We use the
pretrained **MACE-MP-0** (small), trained on Materials Project DFT data across most of the periodic table, so
it works on new 2D materials without retraining (Batatia et al., see References).

**Effect:** match **87.2 % → 93.5 %** (+6.3 points, the largest single gain), RMSD 0.0995 → 0.093.
MAE(a) is unchanged (0.129 Å): this step changes which element sits where, not the lattice.

### Step 4b · Second opinion from a fine-tuned vision-language model
`scripts/12_finetune_vlm.py`, `scripts/15_add_vlm_candidate.py`
We fine-tuned **Qwen2.5-VL-7B** with **LoRA** to write the structure as text directly from the image. Its
answer is used only if it fits the image as well as ours (match score at most 0.05 lower) **and** has a
clearly lower energy (by more than 0.2 eV/atom).

**Effect:** match **93.5 % → 94.6 %** (+1.1 points), RMSD 0.093 → **0.074**, MAE(a) 0.129 → **0.084 Å**.
On its own the language model matches only 82.9 % of test images: useful as a checked second opinion,
weaker than the physics pipeline.

### Step 5 · Polymorph check
`scripts/19_polymorph_check.py`
Every distinct atom arrangement in the library with the same formula pattern, atom count and tile shape
(1T, 2H, Janus orderings, …) is placed on our fitted lattice, simulated and scored. We switch to another
arrangement only if its match score is higher by more than 0.002.

### Step 6 · Height relaxation
`scripts/17_relax_heights.py` (chooses the setting), `scripts/19_polymorph_check.py` (applies it)
The lattice from the image stays fixed; MACE moves atoms **only along z** until the forces vanish (BFGS,
f_max = 0.05 eV/Å). The result is kept only if no atom moves more than 1.5 Å, which prevents a structure from
relaxing into a different one. A top-view image cannot show heights; the bonding physics can.

**Effect (Steps 5 and 6 together):** match **94.6 % → 95.2 %** (+0.6 points), RMSD 0.074 → **0.040**;
MAE(a) unchanged (0.084 Å), because neither step changes the lattice. Measured on its own first, the
relaxation lowered RMSD to 0.053 at a match rate of 94.3 % (one image relaxed away from a match); placing the
polymorph check before it gives the final result.

### Output
`scripts/19_polymorph_check.py` saves the final structure of every image; `scripts/09_make_submission.py`
writes the two submission files in the AtomGen format:
`AI-AtomGen-structure-c2db_stem-test-rmse.csv.zip` (full structures) and
`AI-AtomGen-structure_a-c2db_stem-test-mae.csv.zip` (lattice a).
The same folder holds unzipped `.csv` copies, `predictions_test.csv` and `scores.csv`.

**Every threshold above (0.9, 30, 0.1 eV/atom, 0.05, 0.2 eV/atom, 0.002, 1.5 Å) was chosen on the validation
set, never on the test set.**

---

## 4. The physics behind the pipeline

| Physics | Where we use it | What it gives us |
|---|---|---|
| **Fourier transform of a periodic image** | Lattice detection (Step 2) | A periodic lattice produces sharp spots (the reciprocal lattice); their spacing and angles give a, b and γ |
| **Incoherent Z-contrast (HAADF) imaging**: I(r) ∝ Σᵢ Zᵢ^1.7 · P(r − rᵢ) | Forward simulation (Step 3) | The image any candidate structure would produce, to compare with the measured one |
| **Normalized cross-correlation** (the "match score": Pearson correlation of pixel values) | Steps 3–5 | A brightness- and contrast-independent measure of agreement (1 = identical) |
| **Crystal prototypes and isostructural substitution** | Template library (Step 3) | Many 2D materials share a structure type (MoS₂, WSe₂, …), so a known prototype with the elements substituted is a strong starting point |
| **Polymorphism** (same formula, different arrangement: 1T vs 2H, Janus orderings) | Polymorph check (Step 5) | All arrangements are compared with the image; the one that explains it best is kept |
| **Interatomic potential energy** (MACE-MP-0, trained on DFT data) | Element order (Step 4), height relaxation (Step 6) | Where the image is silent, the lowest-energy configuration is the most likely: which element occupies which site, and how high each atom sits |

**How the physics reached the targets** (test set):
- **Forward simulation** turned the CNN's lattice estimate into a fitted lattice: MAE(a) 0.304 Å → 0.129 Å.
- **The energy model** corrected element swaps the image cannot resolve: match rate 87.2 % → 93.5 %.
- **The polymorph check and height relaxation** removed the largest remaining errors (1T/2H mix-ups and
  wrong heights): RMSD 0.074 → 0.040.

---

## 5. How we got here: from baseline to final

We added one stage at a time and kept it only if it improved the **validation** score.

| Stage added | Val match | Val RMSD | Val MAE(a) | Test match | Test RMSD | Test MAE(a) |
|---|---|---|---|---|---|---|
| Organizers' baseline (formula lookup) | – | – | – | 46.0 % | 0.155 | 0.51 Å |
| Lattice CNN + template library | 83.8 % | 0.147 | 0.265 Å | 82.7 % | 0.134 | 0.304 Å |
| + Forward STEM simulation (score + refine) | 88.3 % | 0.087 | 0.087 Å | 87.2 % | 0.0995 | 0.129 Å |
| + Element order from energy (MACE) | 92.1 % | 0.084 | 0.087 Å | 93.5 % | 0.093 | 0.129 Å |
| + Vision-language model as a checked second opinion | 93.0 % | 0.071 | 0.060 Å | 94.6 % | 0.074 | 0.084 Å |
| + Height relaxation (MACE, z only) | 93.0 % | 0.052 | 0.060 Å | 94.3 % | 0.053 | 0.084 Å |
| **+ Polymorph check (final)** | **93.0 %** | **0.043** | **0.060 Å** | **95.2 %** | **0.040** | **0.084 Å** |
| *Vision-language model alone, for comparison* | *76.8 %* | *0.091* | *0.340 Å* | *82.9 %* | *0.104* | *0.290 Å* |

Validation: 315 images held out from training, split **by material**. Test: 352 images.
`python scripts/09_make_submission.py` re-scores every stage and writes this table to
`outputs/09_make_submission/stages.csv` (the baseline comes from `01_baseline_formula_lookup.py`, the
relaxation-only row from `17_relax_heights.py`, the language model alone from `12_finetune_vlm.py`).

Lessons along the way:
- **Rank, don't filter.** Our first version filtered templates by the atom count in the formula. Because the
  formula is reduced, this discarded the right answer; ranking instead raised the match rate from 56 % to 84 %.
- **Simulation beats guessing.** Comparing simulated images with the measured one fixed most lattice errors.
- **Diagnose before adding.** The last two stages came from measuring *where* the error was (Section 6), not
  from trying larger models.

---

## 6. Why we stop here: what limits further improvement

After the final stage, 95.2 % of test structures match (RMSD 0.040, MAE(a) 0.084 Å). The remaining error has
clear causes, and most of them are limits of the **information in the image**, not of the models.

**1. The error sits in a small tail.** The median error is **0.06 Å**, but the mean is **0.15 Å**: most
structures are very close, and a few images with one misplaced atom layer pull the mean up.
`scripts/18_diagnose_rmsd.py` showed (before the last two stages) that the worst 10 % of images carried
≈ 80 % of the squared error, from two causes: a wrong polymorph and wrong heights. The polymorph check and the
height relaxation were built for exactly these, and cut RMSD from 0.074 to 0.040.

**2. Some polymorphs look almost the same in projection.** 1T and 2H (or two Janus orderings) differ by one
shifted atom layer, often a light one (S, Se, O) next to a heavy metal, which contributes little intensity
(∝ Z^1.7). On validation, the right arrangement was among the candidates for 269 of 309 images, but the
match score ranked it first for only 183. Below a score difference of 0.002 the image cannot decide, so we
keep our answer rather than switch on noise.

**3. Heights are inferred, not observed.** A top view projects every column onto one spot, so z comes from
the template and the energy model. Before the last two stages the in-plane error was ≈ 0.12 Å but the
height error ≈ 0.21 Å; relaxation reduces this, but cannot measure it.

**4. Known structure types only.** Answers are built from a library of known 2D prototypes. The right
structure type exists in the library for 99.7 % of test images, so the library is not the bottleneck here,
but a structure type absent from it (for example bulk SrTiO₃) cannot be proposed; the app then says so.

**5. Simulated images only.** Training and testing used simulated single-layer HAADF images. Experimental
images (noise, drift, sample thickness, defects) are harder; the app accepts them, but accuracy there has not
been measured.

**What could go further:** a dedicated polymorph classifier trained on the hard 1T/2H and Janus cases, and
images with more information about light atoms and heights (for example ABF or tilt-series images).

---

## 7. Is the score real? Honesty checks

`scripts/16_honesty_checks.py`

| Check | Result |
|---|---|
| Re-score the submitted file from scratch (truth read from the dataset, fresh matcher) | Identical numbers |
| Test materials that also appear in training | **0 of 352** |
| Guess from the formula alone, without the image | 41–45 % matched (≈ the organizers' baseline) |
| Test formulas never seen in training (157 images) | 94.3 % matched (formula alone: 38 %) |
| Test images with no structural copy in training (239 images) | 93.7 % matched (formula alone: 29 %) |
| Right structure type exists in our library ("ceiling") | 99.7 % |

All rows are measured on the submitted files. The gain over the baseline comes from **reading the image**,
not from memorizing the training set, and validation and test agree closely at every stage, as expected when
nothing was tuned on test.

---

## 8. How to run it

```bash
git clone https://github.com/Nanofusionlab-Okstate/Nanobots_2.0_Challenge_2.8.git
cd Nanobots_2.0_Challenge_2.8
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # GPU build of PyTorch
pip install -r requirements.txt     # exact versions we used: requirements-lock.txt

bash run.sh              # everything: download data, train, predict, write submission/
QUICK=1 bash run.sh      # quick smoke test on 20 images
NO_VLM=1 bash run.sh     # without the 7B vision-language model (no large GPU needed)
DRY=1 bash run.sh        # only print the steps
FORCE=1 bash run.sh      # redo every step (finished steps are normally skipped)
python app.py            # the web app
```

With Docker:
```bash
docker build -t stem2structure .
docker run --gpus all --rm -v "$PWD/data:/app/data" -v "$PWD/models:/app/models" \
           -v "$PWD/outputs:/app/outputs" -v "$PWD/submission:/app/submission" stem2structure
```

**Trained weights:** to skip training, download `best_model.pt` and `lora_adapter.zip` from the
[release page](https://github.com/Nanofusionlab-Okstate/Nanobots_2.0_Challenge_2.8/releases/tag/challenge-2.8-final),
put `best_model.pt` in `outputs/03_train_lattice_cnn/` and unzip `lora_adapter.zip` into
`outputs/12_finetune_vlm/`.

**Note:** do not install `chgnet`. Scripts 13–15 use CHGNet instead of MACE when it is installed, and all our
results use MACE-MP-0.

---

## 9. Repository structure

```
.
├── README.md                  this file
├── run.sh                     reproduces everything, from data download to the submission files
├── Dockerfile                 the same, in a container
├── requirements.txt           Python libraries (requirements-lock.txt: exact versions we used)
├── app.py                     the web app
├── src/                       shared code used by the scripts and the app
│   ├── stem_physics_check.py  forward HAADF simulation, match score, pose search, lattice refinement
│   ├── templates.py           template library: same-formula and substituted prototypes
│   ├── structure_utils.py     reading/writing structures, leaderboard scoring, submission files
│   └── predict_one.py         the full pipeline for one image (used by the app)
├── scripts/                   numbered analysis and pipeline scripts
├── submission/                the submitted files (+ readable .csv copies and scores)
├── outputs/                   results of every step: summaries, score tables, figures
└── docs/figures/              figures used in this README
```

### Scripts, in the order the pipeline runs them

| Script | What it does | Writes |
|---|---|---|
| `03_train_lattice_cnn.py` | Trains the ResNet-34 that reads a, b, γ from image + FFT | `outputs/03_…/best_model.pt` |
| `05_build_candidates.py` | Ranks template structures for every image | `outputs/05_…/` |
| `07_physics_check.py` | Forward simulation: scores candidates, refines the lattice | `outputs/07_…/` |
| `13_energy_pick.py` | Element order from MACE energies | `outputs/13_…/` |
| `12_finetune_vlm.py` | Fine-tunes Qwen2.5-VL-7B with LoRA; writes its answers | `outputs/12_…/` |
| `15_add_vlm_candidate.py` | Adds the language-model answer as a checked candidate | `outputs/15_…/` |
| `17_relax_heights.py` | Height relaxation with MACE (z only, guarded); chooses the setting | `outputs/17_…/` |
| `19_polymorph_check.py` | Compares all polymorphs with the image, then relaxes heights | `outputs/19_…/` |
| `09_make_submission.py` | Writes the submission files; scores every stage | `submission/`, `outputs/09_…/stages.csv` |

### Analysis and supporting scripts

| Script | Purpose |
|---|---|
| `00_export_images.py` | Saves the dataset images as ordinary picture files |
| `01_baseline_formula_lookup.py` | Formula-only baseline (no image) |
| `02_upper_bound_tests.py` | "What if" tests with the true answers, to see where points can be gained |
| `04_predict_atom_count.py` | Atom-count predictor (explored; did not change the final match rate) |
| `08_make_figures.py` | Figures for the report and slides |
| `10_plot_predictions.py` | One picture per prediction (image, simulation, side view) |
| `11_why_unmatched.py` | Sorts unmatched images by cause |
| `14_energy_atom_count.py` | Atom count from energy (explored) |
| `16_honesty_checks.py` | Re-scoring, leakage and image-blind checks (Section 7) |
| `18_diagnose_rmsd.py` | Splits the error into in-plane / height / per-element (Section 6) |

`outputs/` holds each step's results (summaries, score tables, per-image CSVs, figures), so every number in
this README can be checked without running anything. Not in the repository (too large, or downloaded by
`run.sh`): `data/` (dataset), `models/` (base language model), model weights and exported image files.

---

## 10. The web app

`app.py` (Gradio) runs the full pipeline on any image and shows each step on the user's own image.

**Demo:** from a test image to the crystal structure, step by step (70 s).

https://github.com/user-attachments/assets/263391a7-dd30-4cc2-97f7-fab013a513d3

**Single image**
- **Input:** PNG, JPG, TIFF, BMP or Gatan .dm3/.dm4 (pixel size read from the file); the chemical formula
  (filled in from the file name when possible); the pixel size for other formats; optionally the
  vision-language second opinion. Six high-confidence test images (match score ≥ 0.95) load with one click.
- **Behind the scenes:** the six steps, each with a picture drawn on the uploaded image and a short
  explanation (one plain sentence plus the technical detail): preprocessing, FFT with the CNN's lattice,
  simulated candidates with match scores, image–simulation overlay, polymorph comparison, height change per
  atom.
- **Output:** lattice table, composition, Miller index, fractional coordinates of every atom, a confidence
  badge from the match score, a CIF download, and four pictures (image with predicted atoms and cell, FFT,
  simulated image, side view). For test images, the true structure is used to report the RMSD in Å.

**Batch:** many images at once; the formula is read from each file name (`MoSe2.png`, `WSe2_03.tif`). The
output is an overview table, one card per image and a single zip with all structures and pictures.

```bash
python app.py            # http://localhost:7860
python app.py --share    # also prints a temporary public link
```

---

## 11. Libraries and compute

| Purpose | Libraries |
|---|---|
| Deep learning | PyTorch, timm (ResNet-34) |
| Vision-language model | Hugging Face Transformers (Qwen2.5-VL-7B-Instruct), PEFT (LoRA), Accelerate |
| Crystal structures and scoring | pymatgen (StructureMatcher), jarvis-tools (Atoms, POSCAR) |
| Interatomic potential and relaxation | MACE (mace-torch, MACE-MP-0 small), ASE (BFGS) |
| Simulation and fitting | NumPy, SciPy (least squares) |
| Data | pandas, PyArrow, Hugging Face Hub |
| Web app | Gradio, ncempy (Gatan .dm3/.dm4), Matplotlib, Pillow |

**Compute:** one workstation with an NVIDIA RTX 5090 (32 GB), WSL2 Ubuntu, Python 3.14.

| Step | Time |
|---|---|
| Lattice CNN training (60 epochs) | 1.7 min |
| Polymorph check + height relaxation, all 667 validation and test images | ≈ 30 min |
| Vision-language model | ≈ 24 GB GPU memory; optional (`NO_VLM=1`) |

---

## 12. References

**Dataset and challenge**
- C2DB STEM dataset (simulated images): [knc6/microscopygpt-c2db-stem on Hugging Face](https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem)
- K. Choudhary, *MicroscopyGPT: Generating Atomic-Structure Captions from Microscopy Images of 2D Materials with Vision-Language Transformers*, J. Phys. Chem. Lett. 16, 7028 (2025). [doi:10.1021/acs.jpclett.5c01257](https://doi.org/10.1021/acs.jpclett.5c01257)
- K. Choudhary et al., *JARVIS-Leaderboard: a large scale benchmark of materials design methods*, npj Comput. Mater. 10, 93 (2024). [doi:10.1038/s41524-024-01259-w](https://doi.org/10.1038/s41524-024-01259-w)
- S. Haastrup et al., *The Computational 2D Materials Database (C2DB)*, 2D Mater. 5, 042002 (2018). [doi:10.1088/2053-1583/aacfc1](https://doi.org/10.1088/2053-1583/aacfc1)

**Physics and methods**
- S. J. Pennycook & D. E. Jesson, *High-resolution incoherent imaging of crystals*, Phys. Rev. Lett. 64, 938 (1990). [doi:10.1103/PhysRevLett.64.938](https://doi.org/10.1103/PhysRevLett.64.938)
- O. L. Krivanek et al., *Atom-by-atom structural and chemical analysis by annular dark-field electron microscopy*, Nature 464, 571 (2010). [doi:10.1038/nature08879](https://doi.org/10.1038/nature08879)
- R. K. Vasudevan et al., *Mapping mesoscopic phase evolution during E-beam induced transformations via deep learning of atomically resolved images*, npj Comput. Mater. 4, 30 (2018). [doi:10.1038/s41524-018-0086-7](https://doi.org/10.1038/s41524-018-0086-7)
- K. He et al., *Deep Residual Learning for Image Recognition* (ResNet), CVPR 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- I. Batatia et al., *MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields*, NeurIPS 2022. [arXiv:2206.07697](https://arxiv.org/abs/2206.07697)
- I. Batatia et al., *A foundation model for atomistic materials chemistry* (MACE-MP-0). [arXiv:2401.00096](https://arxiv.org/abs/2401.00096)
- S. Bai et al., *Qwen2.5-VL Technical Report*. [arXiv:2502.13923](https://arxiv.org/abs/2502.13923)
- E. J. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)

**Software**
- S. P. Ong et al., *Python Materials Genomics (pymatgen)*, Comput. Mater. Sci. 68, 314 (2013). [doi:10.1016/j.commatsci.2012.10.028](https://doi.org/10.1016/j.commatsci.2012.10.028)
- K. Choudhary et al., *The joint automated repository for various integrated simulations (JARVIS)*, npj Comput. Mater. 6, 173 (2020). [doi:10.1038/s41524-020-00440-1](https://doi.org/10.1038/s41524-020-00440-1)
- A. H. Larsen et al., *The atomic simulation environment (ASE)*, J. Phys.: Condens. Matter 29, 273002 (2017). [doi:10.1088/1361-648X/aa680e](https://doi.org/10.1088/1361-648X/aa680e)
- [PyTorch](https://pytorch.org) · [timm](https://github.com/huggingface/pytorch-image-models) · [Transformers](https://github.com/huggingface/transformers) · [PEFT](https://github.com/huggingface/peft) · [mace-torch](https://github.com/ACEsuit/mace) · [Gradio](https://www.gradio.app) · [ncempy (openNCEM)](https://github.com/ercius/openNCEM)

**Related work**
- *AutoMat: Enabling Automated Crystal Structure Reconstruction from Microscopy via Agentic Tool Use* (2025). [arXiv:2505.12650](https://arxiv.org/abs/2505.12650)

---

## 13. Team

| Member | Role |
|---|---|
| Karishma Begum| Team lead; trained models, pipeline and code |
| Evelyn Nsarful | Forward STEM simulation (`src/stem_physics_check.py`) |
| Mehran Yasir| Parallel domain analysis and Video |
| Chowdhury Famida Tabassum , Anna Ramesh Babu Nagarajan, Prathmesh Sapale| Domain analysis (failure triage, structure priors), report and video |

Challenge by Kamal Choudhary (NIST / Johns Hopkins University). Dataset from C2DB via the MicroscopyGPT work.
We thank the Mic Hackathon 3 organizers.
