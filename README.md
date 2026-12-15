# STEM image → 2D crystal structure (Mic Hackathon 3, Team B)

Predict the full 2D crystal structure (lattice, atom types, fractional coordinates) from
simulated STEM images of C2DB materials.
Dataset: https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem

## Folder layout

```
hackathon/
├── README.md            this file
├── requirements.txt     Python packages (made on Day 3 with: pip freeze > requirements.txt)
├── data/                the dataset as downloaded. Never edit, never commit to GitHub
├── models/              downloaded pretrained models (e.g. Qwen). Never commit
├── src/                 shared code that other files import (no running directly)
│   └── structure_utils.py   read/write structures, leaderboard scoring, submission files
├── scripts/             things you RUN, numbered in the order they are meant to run
│   └── 01_baseline_formula_lookup.py
├── notebooks/           exploration and plots
└── outputs/             everything a script produces, one sub-folder per script
    └── 01_baseline_formula_lookup/
```

## Naming rules (please follow them so anyone can find things)

1. **lowercase_with_underscores** for every file and folder. No spaces, no capitals,
   no dates, no "final", "new", "v2_fixed" (Git keeps the history for us).
2. **Say what it does.** Scripts start with a verb or describe the step:
   `train_lattice_cnn.py`, `simulate_stem_image.py` — not `test1.py`, `karishma_code.py`.
3. **Scripts are numbered** by the order they run: `01_...`, `02_...`, `03_...`.
   Two people working on the same step at once? Same number, different name
   (`03_train_lattice_cnn.py`, `03_train_atom_unet.py`).
4. **Shared code goes in `src/`**, named by topic: `structure_utils.py`,
   `image_utils.py`, `stem_simulation.py`. Scripts import from it:
   `from src.structure_utils import parse_answer`.
5. **Notebooks** start with the owner's first name, then the topic:
   `naga_fft_lattice.ipynb`, `famida_atomvision_check.ipynb`. When the code works,
   move it into `src/` or `scripts/`.
6. **Outputs** go in `outputs/<script name without .py>/`, so you always know which
   script made a file.
7. **Submission files keep the leaderboard's own naming:**
   `AI-AtomGen-<property>-<dataset>-test-<metric>.csv.zip` (the one exception to rule 1,
   because the leaderboard requires it).

## How to run

```bash
cd ~/hackathon
source .venv/bin/activate
python scripts/filename.py
```

## Team

| Person | Owns |
|---|---|
| Karishma (lead) | data loading, scoring, submission, putting it all together |
| Haasitha | model training (CNN, U-Net, VLM) |
| Naga | lattice from FFT, atom position labels |
| Evelyn | Geo physicist |
| Famida | STEM simulation, checking predictions against images |
| Mehran | data plots, results log, summary document, video |
