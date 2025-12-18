#!/usr/bin/env bash
# Run DAPT then TAPT using phase2_dapt_tapt_mlm.py
# Usage: ./run_dapt_then_tapt.sh
# Edit variables in the CONFIG section below before running.

RUN_MODE=${1:-${RUN_MODE:-tapt}}
echo "RUN MODE = ${RUN_MODE}"

set -e
set -o pipefail

############################
# CONFIG - edit these
############################
PYTHON=python3                           # python executable
MLM_SCRIPT=phase-2-dapt-tapt.py     # path to the MLM script
BASE_MODEL=roberta-base                 # base model to start from
UNLABELED_CSV=datasets/unlabelled/unlabelled-corpus.csv   # big unlabeled corpus for DAPT (CSV with 'text' column)
TASK_CSV=datasets/labelled/bias-class/combined/phase1_all_texts.csv      # task-specific texts for TAPT (CSV with 'text' column)
TEXT_COL=text                          # column name holding the text in your CSVs
OUTPUT_DIR=outputs/phase2_mlm          # base output directory
DAPT_OUT=${OUTPUT_DIR}/dapt            # directory to save DAPT checkpoint
TAPT_OUT=${OUTPUT_DIR}/tapt            # directory to save TAPT checkpoint

# DAPT hyperparams (adjust for your GPU/compute)
DAPT_BATCH=32
DAPT_MAX_STEPS=12500                   # reduce if you have limited compute; e.g., 2000-5000 for small experiments
DAPT_LR=1e-4
DAPT_WARMUP_RATIO=0.06
DAPT_MLM_PROB=0.15
DAPT_SAVE_STEPS=1000

# TAPT hyperparams
TAPT_BATCH=16
TAPT_EPOCHS=10
TAPT_LR=1e-4
TAPT_WARMUP_RATIO=0.06
TAPT_MLM_PROB=0.15
TAPT_SAVE_STEPS=500

# Optional: GPU/FP16 usage auto-detect
if command -v nvidia-smi >/dev/null 2>&1 ; then
  echo "Detected NVIDIA GPU(s). Training will use GPU if available."
else
  echo "No NVIDIA GPU detected via nvidia-smi. Training will run on CPU (slow)."
fi

############################
# Sanity checks & make dirs
############################
if [ ! -f "${MLM_SCRIPT}" ]; then
  echo "ERROR: MLM script not found at ${MLM_SCRIPT}"
  exit 1
fi

if [ ! -f "${UNLABELED_CSV}" ]; then
  echo "ERROR: Unlabeled CSV not found at ${UNLABELED_CSV}"
  exit 1
fi

if [ ! -f "${TASK_CSV}" ]; then
  echo "ERROR: Task CSV not found at ${TASK_CSV}"
  exit 1
fi

mkdir -p "${DAPT_OUT}"
mkdir -p "${TAPT_OUT}"
mkdir -p "${OUTPUT_DIR}/logs"

############################
# Stage 1: DAPT
############################
if [[ "$RUN_MODE" == "tapt" ]]; then
  echo "Skipping DAPT stage (RUN_MODE=${RUN_MODE})"
else
  DAPT_LOG=${OUTPUT_DIR}/logs/dapt.log
  echo "=== Stage 1: DAPT (domain-adaptive pretraining) ==="
  echo "Unlabeled CSV: ${UNLABELED_CSV}"
  echo "Output dir: ${DAPT_OUT}"
  echo "Log: ${DAPT_LOG}"

  $PYTHON "${MLM_SCRIPT}" \
    --mode dapt \
    --unlabeled-csv "${UNLABELED_CSV}" \
    --text-col "${TEXT_COL}" \
    --model-name "${BASE_MODEL}" \
    --output-dir "${DAPT_OUT}" \
    --per-device-train-batch-size ${DAPT_BATCH} \
    --learning-rate ${DAPT_LR} \
    --warmup-ratio ${DAPT_WARMUP_RATIO} \
    --max-steps ${DAPT_MAX_STEPS} \
    --mlm-prob ${DAPT_MLM_PROB} \
    --save-steps ${DAPT_SAVE_STEPS} \
    2>&1 | tee "${DAPT_LOG}"

  echo "DAPT finished. Check logs at ${DAPT_LOG}"
  echo "Saved DAPT checkpoint in ${DAPT_OUT}"
fi

############################
# Stage 2: TAPT
############################
if [[ "$RUN_MODE" == "dapt" ]]; then
  echo "Skipping TAPT stage (RUN_MODE=${RUN_MODE})"
else
  TAPT_LOG=${OUTPUT_DIR}/logs/tapt.log
  echo "=== Stage 2: TAPT (task-adaptive pretraining) ==="
  echo "Task CSV: ${TASK_CSV}"
  echo "Starting from DAPT checkpoint: ${DAPT_OUT}"
  echo "Output dir: ${TAPT_OUT}"
  echo "Log: ${TAPT_LOG}"

  $PYTHON "${MLM_SCRIPT}" \
    --mode tapt \
    --unlabeled-csv "${UNLABELED_CSV}" `# this parameter is required by the script; ignored for TAPT mode but keep valid` \
    --task-csv "${TASK_CSV}" \
    --text-col "${TEXT_COL}" \
    --model-name "${DAPT_OUT}/dapt" \
    --output-dir "${TAPT_OUT}" \
    --per-device-train-batch-size ${TAPT_BATCH} \
    --learning-rate ${TAPT_LR} \
    --warmup-ratio ${TAPT_WARMUP_RATIO} \
    --num-epochs ${TAPT_EPOCHS} \
    --mlm-prob ${TAPT_MLM_PROB} \
    --save-steps ${TAPT_SAVE_STEPS} \
    2>&1 | tee "${TAPT_LOG}"

  echo "TAPT finished. Check logs at ${TAPT_LOG}"
  echo "Saved TAPT checkpoint in ${TAPT_OUT}"

  echo "=== FINISHED: DAPT -> TAPT pipeline ==="
  echo "Final TAPT checkpoint directory: ${TAPT_OUT}"
fi