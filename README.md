# Atomic Structure Prediction
### From one STEM image to a full 3D crystal structure

**Team Nanobots 2.0 (Challenge 2.8) · "Predicting Atomic structure from STEM images" . Mic Hackathon 3, Dec 15–17 2026 ·**
Oklahoma State University 

Given a simulated HAADF-STEM image of a 2D material and its chemical formula, our pipeline predicts the
complete crystal structure: the lattice (a, b, c, α, β, γ), the element on every site, and every atom's
fractional coordinates (x, y, z), written as CIF / POSCAR.

<img width="2896" height="2956" alt="pipeline_architecture-v14" src="https://github.com/user-attachments/assets/ed6cd070-e54f-456c-bd17-567f53ae0361" />


*One simulated MoS₂ image through the pipeline. Step numbers are those of Section 4. Row 1 reads the image and matches it to known structures; row 2 refines the best match; row 3 shows the result. The image, its FFT, the simulated images and their match scores are computed with our forward model; atom views, energy levels and the language-model block are schematic. Error by stage: test RMSD after each added step (lookup = organizers' formula-lookup baseline; height relaxation, step 6, was added before the polymorph check, step 5). Key numbers: 352 held-out test images.*

---

## Contents
1. [Results at a glance](#1-results-at-a-glance)
2. [The problem, and why it is hard](#2-the-problem-and-why-it-is-hard)
3. [The physics behind the pipeline](#3-the-physics-behind-the-pipeline)
4. [The pipeline, step by step](#4-the-pipeline-step-by-step)
5. [How we got here: from baseline to final](#5-how-we-got-here-from-baseline-to-final)
6. [Is the score real? Honesty checks](#6-is-the-score-real-honesty-checks)
7. [Where the remaining error comes from](#7-where-the-remaining-error-comes-from)
8. [The web app](#8-the-web-app)
9. [Repository structure](#9-repository-structure)
10. [How to run it](#10-how-to-run-it)
11. [Libraries and compute](#11-libraries-and-compute)
12. [What we tried that did not make the final pipeline](#12-what-we-tried-that-did-not-make-the-final-pipeline)
13. [Limitations](#13-limitations)
14. [References](#14-references)
15. [Team](#15-team)

---

## 1. Results at a glance

Test set: 352 images, never used for any choice. Scored exactly like the JARVIS-Leaderboard
(pymatgen `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)`).

| | Organizers' baseline | Current Method | Targeted Output |
|---|---|---|---|
| Structures matched | 46.0 % | 95.2 % | – |
| RMSD (leaderboard, normalized) | 0.155 | 0.040 | < 0.1 ✅ |
| RMSD in Å (mean / median) | – | 0.15 Å / 0.06 Å| – |
| Lattice a, mean absolute error | 0.51 Å | 0.084 Å | < 0.3 Å ✅ |

*Match rate:* share of images whose predicted structure can be overlaid on the true one.
*RMSD:* root-mean-square distance between our atoms and the true atoms after that overlay, divided by
(V/n)^⅓ (the typical spacing between atoms), averaged over matched images. Multiplying back by (V/n)^⅓
gives the error in Å. *Lattice-a MAE* is scored separately, because the RMSD overlay rescales the cell.

---

### Step 2 · Lattice detection: a CNN reads the repeating tile
`scripts/03_train_lattice_cnn.py` → `outputs/03_train_lattice_cnn/` (`training_log.csv`, `summary.json`)

The first step must find the **tile**: its side lengths a, b and the angle γ between them. Atoms repeat
in a pattern, and a repeating pattern becomes sharp spots in the Fourier transform, so the network reads
**two channels**: the image *and* its FFT power spectrum (the idea of Vasudevan et al., 2018).

| | |
|---|---|
| **Architecture** | ResNet-34 (`timm`, ≈ 21 M parameters), first layer changed to take 2 channels (image, log \|FFT\|), each 256 × 256; ImageNet-pretrained weights as the starting point |
| **Two heads** | tile shape as a **class** (γ = 60°, 90°, 116°, 119°, 120° or "other") and a, b, γ by **regression** (standardised targets) |
| **Loss** | cross-entropy (shape) + smooth L1 (a, b, γ) |
| **Optimiser** | AdamW, weight decay 1e-4; one-cycle learning rate, peak 3 × 10⁻⁴; batch 64; bf16 mixed precision |
| **Regularisation** | dropout 0.2 before the heads; augmentation that leaves a, b, γ unchanged: 90° rotations, flips, ±20 % contrast, noise |
| **Data** | ≈ 2,840 training images; **315 validation images from 10 % of the materials** (split by material, so no material is in both) |
| **Training length** | 60 epochs; no early stopping: the checkpoint with the lowest validation MAE(a) + MAE(b) + (1 − shape accuracy) is kept (**epoch 58**) |
| **Uncertainty** | at prediction, 20 Monte-Carlo dropout passes are averaged; their spread is the uncertainty of a and b |
| **Compute** | NVIDIA RTX 5090: **1.7 minutes** for all 60 epochs (≈ 2 s per epoch) |

<img width="2888" height="986" alt="image" src="https://github.com/user-attachments/assets/a134bedd-c3b6-4412-aa50-b9ef18446888" />


*Training loss (cross-entropy + smooth L1) falls from 2.17 to 0.29. On validation, the error of a and b
falls from about 1.0 Å to 0.30 / 0.34 Å and the tile-shape accuracy rises from 34 % to 80 %; both level off
after about epoch 40, so longer training would add little. The log records the validation errors, not a
validation loss. Dashed line: the kept checkpoint (epoch 58).*

**Result of the CNN alone** (kept checkpoint, 20 MC-dropout passes):

| | shape accuracy | MAE a | MAE b | MAE γ |
|---|---|---|---|---|
| validation (315) | 79.7 % | 0.297 Å | 0.348 Å | 1.76° |
| test (352) | 78.7 % | 0.322 Å | 0.328 Å | 1.53° |

The CNN gives the **starting tile**. Step 3 then refines a, b, γ against the image by forward simulation,
which brings the test error of a from 0.32 Å down to 0.13 Å, and the final pipeline to **0.084 Å**.

## 3. The physics behind the pipeline

| Physics | Where we use it | What it gives us |
|---|---|---|
| **Fourier transform of a periodic image** | Lattice detection (step 2) | A repeating lattice turns into sharp diffraction-like spots; their spacing and angles give the tile a, b, γ (reciprocal lattice) |
| **Incoherent Z-contrast (HAADF) imaging**: I(r) ∝ Σᵢ Zᵢ^1.7 · P(r − rᵢ) | Forward simulation (step 3) | We can compute the image any candidate structure would produce and compare it with the real one |
| **Normalized cross-correlation** (match score, the Pearson correlation of pixels) | Steps 3–5 | A brightness- and contrast-independent measure of how well a simulated image matches the real one (1 = identical) |
| **Crystal prototypes and isostructural substitution** | Template library (step 3) | Many 2D materials share a structure type (MoS₂, WSe₂, …), so a known prototype with the elements swapped in is a strong starting guess |
| **Polymorphism** (same formula, different arrangement: 1T vs 2H, Janus orderings) | Polymorph check (step 5) | All arrangements are compared against the image, and the one that explains it best is kept |
| **Interatomic potential energy** (MACE-MP-0, trained on DFT data) | Element order (step 4) and height relaxation (step 6) | Where the image is silent, nature prefers the lowest-energy configuration: which element sits on which site, and how high each atom sits |

**How this reached the targets:**
- The **forward simulation** turned a lattice *guess* into a lattice *fit*: the lattice-a error fell from 0.27 Å to 0.09 Å (target 0.3 Å).
- The **energy model** fixed element swaps the image cannot see: match rate 88 % → 93 %.
- **Relaxing heights** with the energy model cut the 3D error by about 30 % (z error 0.21 Å → 0.10 Å).
- The **polymorph check** removed the largest remaining source of error, 1T/2H mix-ups: RMSD 0.053 → 0.040 (target 0.1).

---

## 4. The pipeline, step by step

Input: one image (256 × 256 pixels, 0.05 Å per pixel) and the chemical formula. The step numbers are the
same as in the figure at the top and in the web app.

### Step 1 · Image preprocessing
The image is scaled to 0.05 Å per pixel and cut (or padded) to 256 × 256, the format of the training images.
For Gatan .dm3/.dm4 files the pixel size is read from the file's calibration.

### Step 2 · Lattice detection: a CNN reads the repeating tile
`scripts/03_train_lattice_cnn.py`
A **ResNet-34** we trained from scratch sees the image *and* its FFT power spectrum, following the idea of
classifying lattice symmetry from the FFT (Vasudevan et al., 2018). It predicts the tile shape (γ, as a class:
hexagonal, rectangular, other) and the side lengths a and b (regression).

### Step 3 · Forward STEM simulation: known structures, simulated and compared
`scripts/05_build_candidates.py`, `src/templates.py`, `scripts/07_physics_check.py`, `src/stem_physics_check.py`
- **Template library:** 3,155 known 2D structures (C2DB). We take those with the same formula, or the same
  formula pattern with the elements substituted (MX₂ → MoS₂), sorted by "right tile shape first, closest size
  next", and keep the top 30.
- **Forward simulation:** for each candidate we simulate the HAADF image it would give (each atom a blurred spot
  of brightness ∝ Z^1.7), align it with the real image (rotation, mirror, shift) and compute the **match score**.
- **Refinement:** for the best candidate, a, b and γ are refined by least squares until simulated and real
  images line up. If the best score is below 0.9, up to 30 candidates are tried ("rescue").

### Step 4 · Element order from energy
`scripts/13_energy_pick.py`
When two elements appear equally often (for example I and Se in CoSeI), the image cannot always tell which
site each occupies. We compute the energy of every possible assignment with the **MACE-MP-0** interatomic
potential and keep the lowest, if it is lower by more than 0.1 eV/atom.

### Step 4b · Second opinion from a fine-tuned vision-language model
`scripts/12_finetune_vlm.py`, `scripts/15_add_vlm_candidate.py`
We fine-tuned **Qwen2.5-VL-7B** with **LoRA** to write the structure as text from the image. Its answer is
**not trusted blindly**: it is used only if it fits the image as well (match score within 0.05) *and* has
clearly lower energy (by 0.2 eV/atom).

### Step 5 · Polymorph check
`scripts/19_polymorph_check.py`
Every distinct atom arrangement in the library with the same formula pattern, atom count and tile shape
(1T, 2H, Janus orderings, …) is placed on our fitted tile, simulated and scored. We switch to another
arrangement if its match score is higher by more than 0.002.

### Step 6 · Height relaxation
`scripts/17_relax_heights.py` (chooses the setting), `scripts/19_polymorph_check.py` (applies it)
The tile from the image stays fixed; MACE moves atoms **only along z** to their lowest-energy heights (BFGS,
f_max = 0.05 eV/Å). The result is kept only if no atom moves more than 1.5 Å, which guards against a
structure relaxing into something else.

### Output
`scripts/19_polymorph_check.py` saves the final answer of every image; `scripts/09_make_submission.py` turns
them into the two submission files in the AtomGen format:
`AI-AtomGen-structure-c2db_stem-test-rmse.csv.zip` (full structures) and
`AI-AtomGen-structure_a-c2db_stem-test-mae.csv.zip` (lattice a).
The same folder holds unzipped `.csv` copies to read, `predictions_test.csv` and `scores.csv`.

**Every threshold above (0.9, 30, 0.1 eV/atom, 0.05, 0.2 eV/atom, 0.002, 1.5 Å) was chosen on the
validation set, never on the test set.**

---

## 5. How we got here: from baseline to final

We added one stage at a time, and kept each only if it improved the **validation** score.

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
height-relaxation-only row from `17_relax_heights.py`, the language model alone from `12_finetune_vlm.py`).

Key lessons along the way:
- **Sort, don't filter.** Our first version filtered templates by the atom count in the formula. Because the
  formula is reduced, this threw away the right answer; sorting instead raised the match rate from 56 % to 84 %.
- **Simulation beats guessing.** Comparing simulated images with the real one fixed most lattice errors.
- **Diagnose before adding.** The last two stages came from measuring *where* the error was (Section 7),
  not from trying bigger models.


---

## 6. Is the score real? Honesty checks

`scripts/16_honesty_checks.py`

| Check | Result |
|---|---|
| Re-score the submitted file from scratch (truth read from the dataset, fresh matcher) | Identical numbers |
| Test materials that also appear in training | **0 of 352** |
| Guess from the formula alone, without the image | 41–45 % matched (≈ the organizers' baseline) |
| Test formulas never seen in training (157 images) | 94.3 % matched (formula-only: 38 %) |
| Test images with no structural copy in training (239 images) | 93.7 % matched (formula-only: 29 %) |
| Right structure type exists in our library ("ceiling") | 99.7 % |

All rows are measured on the submitted (final) files.

So the gain over the baseline comes from **reading the image**, not from memorising the training set.
Validation and test agree closely at every stage, as expected when nothing was tuned on test.

---

## 7. Where the remaining error comes from

`scripts/18_diagnose_rmsd.py`

- **Final result in Å:** mean **0.15 Å**, median **0.06 Å** per matched test image: half the structures are
  within 0.06 Å of the truth.
- **Before the last two stages, most images were already accurate.** About 80 % of matched test images had a
  mean 3D error of **0.07 Å**. The average is pulled up by a small tail: the worst 10 % of images carry ~80 % of the squared error.
- **The tail was two problems:**
  1. **Wrong polymorph** (1T vs 2H, or Janus ordering), mostly in 3-atom MX₂ / MXY layers: one atom layer
     ~1.8 Å off, still counted as "matched" by the tolerant matcher. → fixed by the **polymorph check**.
  2. **Wrong heights**, which a projection cannot show. → reduced by the **height relaxation**.
- In the plane, where the image has information, the error was about **0.12 Å** (heights: 0.21 Å),
  measured before the last two stages.

---

## 8. The web app

`app.py` (Gradio) runs the full pipeline on any image:

- **Input:** PNG, JPG, TIFF, BMP or Gatan .dm3/.dm4 (pixel size read from the file), the chemical formula,
  and the pixel size for other formats. Six high-confidence test images can be loaded with one click.
- **Behind the scenes:** the six steps shown one after another, each with a picture and a short explanation
  (one plain sentence plus the technical detail).
- **Output:** lattice table, composition, Miller index, every atom's position, a CIF download, and pictures
  (your image with our atoms, FFT, simulated image, side view). For test images, the true structure is used
  to show the real RMSD in Å.
- **Batch tab:** many images at once (formula at the start of each file name), with one zip of all results.

**Demo:** from a test image to the crystal structure, step by step (70 s).

https://github.com/user-attachments/assets/263391a7-dd30-4cc2-97f7-fab013a513d3

```bash
python app.py            # http://localhost:7860
python app.py --share    # also prints a temporary public link
```

---

## 9. Repository structure

```
.
├── README.md                  this file
├── run.sh                     reproduces everything, from data download to the submission files
├── Dockerfile                 the same, in a container
├── requirements.txt           Python libraries
├── app.py                     the web app
├── src/                       shared code used by the scripts and the app
│   ├── stem_physics_check.py  forward HAADF simulation, match score, pose search, lattice refinement
│   ├── templates.py           template library: same-formula and substituted prototypes
│   ├── structure_utils.py     reading/writing structures, scoring like the leaderboard, submission files
│   └── predict_one.py         the full pipeline for one image (used by the app)
├── scripts/                   numbered in the order they were written
├── submission/                the two files we submitted (+ readable .csv copies and scores)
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
| `15_add_vlm_candidate.py` | Adds the VLM answer as a checked candidate | `outputs/15_…/` |
| `17_relax_heights.py` | Height relaxation with MACE (z only, guarded) | `outputs/17_…/` |
| `19_polymorph_check.py` | Compares all polymorphs with the image, then relaxes heights | `outputs/19_…/` |
| `09_make_submission.py` | Writes the submission files; scores every stage | `submission/`, `outputs/09_…/stages.csv` |

### Analysis and supporting scripts

| Script | Purpose |
|---|---|
| `00_export_images.py` | Saves the dataset images as ordinary picture files |
| `01_baseline_formula_lookup.py` | Formula-only baseline (no image) |
| `02_upper_bound_tests.py` | "What if" tests with the true answers, to see where points can be gained |
| `04_predict_atom_count.py` | Atom-count predictor (explored, not used; Section 12) |
| `08_make_figures.py` | Figures for this README and the slides |
| `10_plot_predictions.py` | One picture per prediction (image, simulation, side view) |
| `11_why_unmatched.py` | Sorts unmatched images by cause |
| `14_energy_atom_count.py` | Atom count from energy (explored) |
| `16_honesty_checks.py` | Re-scoring, leakage and image-blind checks (Section 6) |
| `18_diagnose_rmsd.py` | Splits the error into in-plane / height / per-element (Section 7) |

`outputs/` holds each step's results (summary text, score tables, per-image CSVs, figures), so every number
in this README can be checked without running anything. Not in the repository (too large, or downloaded by
`run.sh`): `data/` (dataset), `models/` (base VLM), model weights, the exported image files. The trained CNN
weights and the LoRA adapter are attached to the GitHub Release.

---

## 10. How to run it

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

To skip training, download `best_model.pt` and the LoRA adapter from the GitHub Release into
`outputs/03_train_lattice_cnn/` and `outputs/12_finetune_vlm/lora_adapter/`.

Note: do not install `chgnet`. Scripts 13–15 use CHGNet instead of MACE when it is installed, and all our
results use MACE-MP-0.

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
The CNN trains in minutes; the polymorph check over all 667 validation and test images takes about
30 minutes; the height relaxation about 4 minutes on the GPU. The 7B vision-language model needs about
24 GB of GPU memory and is optional (`NO_VLM=1`).

---

## 12. What we tried that did not make the final pipeline

| Idea | Outcome |
|---|---|
| Filter templates by the formula's atom count | Lost the right answer for reduced formulas; replaced by sorting (+28 points) |
| Enumerate all element orderings in the library | Validation match fell (88.3 % → 84.1 %); reverted, energy decides instead |
| Separate atom-count predictor (93 % accurate) | No change in the final match rate; not used |
| Vision-language model on its own | 76.8 % validation match: weaker than the physics pipeline; kept only as a checked second opinion |
| Height relaxation of all coordinates (x, y, z) | Lowered RMSD but lost validation matches; z-only with a 1.5 Å limit kept |
| Switching polymorphs on any score difference | Lost matches through noise; a margin of 0.002 (chosen on validation) is needed |

---

## 13. Limitations

- **Known structure types only.** The method builds answers from a library of known 2D prototypes. For a
  structure type absent from the library (for example bulk SrTiO₃) it cannot propose a structure, and the app
  says so.
- **Simulated images.** Trained and tested on simulated, single-layer HAADF images. Real images (noise, drift,
  thickness, defects) are harder; the app accepts them, but accuracy there is not measured.
- **Heights are inferred, not seen.** They come from the template and the energy model.
- **Close polymorph calls.** For about a third of validation images where the right polymorph was available,
  the image could not separate it clearly; a dedicated polymorph classifier could help.

---

## 14. References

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

## 15. Team

| Member | Role |
|---|---|
| Karishma | Team lead, Trained Models,pipeline and code |
| Evelyn | Forward STEM simulation (`src/stem_physics_check.py`) |
| Mehran | Parallel CatBoost pipeline and domian analysis|
| Famida, Naga, Prathmesh | Domain analysis: failure triage, structure priors,report and video  |

Challenge by Kamal Choudhary (NIST / Johns Hopkins University). Dataset from C2DB via the MicroscopyGPT
work. We thank the Mic Hackathon 3 organizers.
