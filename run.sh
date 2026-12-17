#!/usr/bin/env bash
# run.sh -- reproduce the whole pipeline, from data download to the submission files in submission/.
#
#   bash run.sh              run every step that has not run yet (safe to re-run: finished steps are skipped)
#   FORCE=1 bash run.sh      run every step again from scratch
#   QUICK=1 bash run.sh      smoke test: steps 03-13 on 20 images (numbers meaningless). Never touches the
#                            VLM or submission/; the next normal run redoes steps 03-19 automatically.
#   DRY=1 bash run.sh        only print the commands
#   NO_VLM=1 bash run.sh     stop after the energy step (no 7B VLM: no large GPU needed);
#                            files go to outputs/09_make_submission/energy/
#
# Needs: Python with requirements.txt installed, the `hf` command (huggingface_hub), and an NVIDIA GPU
# for the CNN (03) and the VLM (12; ~24 GB GPU memory). Every setting is chosen on VALIDATION only.
#
# Steps and what they write:
#   03  CNN reads the tile (a, b, gamma) from image + FFT          outputs/03_train_lattice_cnn/
#   05  template library: ranked candidate structures              outputs/05_build_candidates/
#   07  forward STEM simulation: simulate, match score, refine     outputs/07_physics_check/
#   13  MACE energy: which element goes on which site              outputs/13_energy_pick/
#   12  fine-tuned vision-language model writes a structure        outputs/12_finetune_vlm/
#   15  its answer as a second opinion                             outputs/15_add_vlm_candidate/
#   17  MACE height relaxation: chooses the setting on validation  outputs/17_relax_heights/
#   19  polymorph check (1T/2H, Janus orderings) + relaxation      outputs/19_polymorph_check/
#   09  submission files + score of every stage                    submission/, outputs/09_make_submission/
#   16  honesty checks (re-score, leakage, image-blind guess)      outputs/16_honesty_checks/
#   08  figures                                                    outputs/08_make_figures/
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python}
FORCE=${FORCE:-0}; QUICK=${QUICK:-0}; DRY=${DRY:-0}; NO_VLM=${NO_VLM:-0}
LIM=""; [ "$QUICK" = 1 ] && LIM="--limit 20"
QUICK_MARK=outputs/.quick_run_happened
REDO=0
if [ "$QUICK" != 1 ] && [ -e "$QUICK_MARK" ]; then
  echo "Last run was a QUICK smoke test: redoing steps 03-19 on all images."; REDO=1; [ "$DRY" = 1 ] || rm -f "$QUICK_MARK"
fi
log() { printf '\n\033[1;32m==> %s\033[0m\n' "$*"; }
run() { echo "+ $*"; [ "$DRY" = 1 ] || "$@"; }
# step NAME OUTPUT_FILE COMMAND...   (skipped when OUTPUT_FILE exists, unless FORCE=1 / QUICK / after a QUICK run)
step() {
  local name=$1 done_file=$2; shift 2
  if [ "$FORCE" != 1 ] && [ "$QUICK" != 1 ] && [ "$REDO" != 1 ] && [ -e "$done_file" ]; then
    log "$name: already done ($done_file) - skipping"; return
  fi
  log "$name"; run "$@"
}
# step_after NAME OUTPUT_FILE DEPENDS_ON COMMAND...   (also redone when DEPENDS_ON is newer than OUTPUT_FILE)
step_after() {
  local name=$1 done_file=$2 dep=$3; shift 3
  if [ -e "$done_file" ] && [ -e "$dep" ] && [ "$dep" -nt "$done_file" ]; then
    log "$name: $dep changed - redoing"; run "$@"; return
  fi
  step "$name" "$done_file" "$@"
}
# step_keep: downloads and the VLM - only FORCE=1 redoes them (they do not depend on the other steps)
step_keep() {
  local name=$1 done_file=$2; shift 2
  if [ "$FORCE" != 1 ] && [ -e "$done_file" ]; then
    log "$name: already done ($done_file) - skipping"; return
  fi
  log "$name"; run "$@"
}

# ---------------------------------------------------------------- data and base model
step_keep "download data (knc6/microscopygpt-c2db-stem)" data/c2db_stem/data \
  hf download knc6/microscopygpt-c2db-stem --repo-type dataset --local-dir data/c2db_stem
if [ "$NO_VLM" != 1 ]; then
  step_keep "download VLM base model (Qwen2.5-VL-7B-Instruct, ~16 GB)" models/qwen2.5-vl-7b \
    hf download Qwen/Qwen2.5-VL-7B-Instruct --local-dir models/qwen2.5-vl-7b
fi

# ---------------------------------------------------------------- pipeline
CNN_ARGS=""; [ "$QUICK" = 1 ] && CNN_ARGS="--fast"
step "03 train lattice CNN" outputs/03_train_lattice_cnn/predictions_val_test.csv \
  $PY scripts/03_train_lattice_cnn.py $CNN_ARGS
step "05 build candidates" outputs/05_build_candidates/candidates_ranked.csv \
  $PY scripts/05_build_candidates.py --no_atom_count
step "07 physics check" outputs/07_physics_check/physics_check_per_image.csv \
  $PY scripts/07_physics_check.py $LIM
step "13 energy: element order" outputs/13_energy_pick/energy_per_image.csv \
  $PY scripts/13_energy_pick.py $LIM

if [ "$QUICK" = 1 ]; then
  [ "$DRY" = 1 ] || touch "$QUICK_MARK"
  log "QUICK smoke test finished (steps 03-13 ran). The next normal run redoes them on all images."; exit 0
fi
if [ "$NO_VLM" = 1 ]; then
  step "09 submission files (energy stage)" outputs/09_make_submission/energy/scores.csv \
    $PY scripts/09_make_submission.py --stage energy
  log "NO_VLM=1: stopped after the energy step (files in outputs/09_make_submission/energy/)"; exit 0
fi

VLM_ARGS=""
[ -d outputs/12_finetune_vlm/lora_adapter ] && [ "$FORCE" != 1 ] && VLM_ARGS="--skip_train"
step_keep "12 VLM (train if no adapter yet, then write answers)" outputs/12_finetune_vlm/vlm_predictions.csv \
  $PY scripts/12_finetune_vlm.py $VLM_ARGS
step "15 second opinion (VLM answer as a candidate)" outputs/15_add_vlm_candidate/per_image.csv \
  $PY scripts/15_add_vlm_candidate.py
step "17 height relaxation (setting chosen on validation)" outputs/17_relax_heights/summary.txt \
  $PY scripts/17_relax_heights.py
step "19 polymorph check + height relaxation" outputs/19_polymorph_check/chosen.json \
  $PY scripts/19_polymorph_check.py
step_after "09 submission files" outputs/09_make_submission/stages.csv outputs/19_polymorph_check/chosen.json \
  $PY scripts/09_make_submission.py
step_after "16 honesty checks" outputs/16_honesty_checks/summary.txt submission/scores.csv \
  $PY scripts/16_honesty_checks.py
step "08 figures" outputs/08_make_figures \
  $PY scripts/08_make_figures.py

log "done. Submission files: submission/"
[ "$DRY" = 1 ] || { ls -l submission/*.zip; cat submission/scores.csv; }