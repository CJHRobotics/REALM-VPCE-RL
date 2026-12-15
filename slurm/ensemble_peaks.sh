#!/bin/bash
#
# Measure each cell's peak response and write it into an existing ensemble.
#
# A clip is a fraction of a cell's own peak, so the encoder needs one number
# per cell that only the fitted dataset can supply. Fits from 2026-12-15 on
# record it. Libraries fitted before do not, and a refit to recover one
# number would change the library, so this measures it and adds it in place.
#
# Run it ONCE per library, before the first REALM_ALPHA training run:
#
#   sbatch slurm/ensemble_peaks.sh circ_lm10_r10_o10_tex
#   sbatch slurm/ensemble_peaks.sh circ_lm10_r10_o10
#
# It rewrites <arena>_visual.h5 with a `peaks` dataset and adds a
# peak_response column to <arena>_visual_bank.csv. alpha stays 0 in the
# file: recording the level is not switching the clip on, and which alpha a
# run uses is the run's decision (REALM_ALPHA on train_rl.sh).
#
# Everything after the arena name goes straight to ensemble_peaks.py.
#
# NO CONTAINER, as in cell_field_maps.sh: numpy and torch over an
# already-collected dataset, no Webots and no display.
#
# ------------------------------------------------------------- SLURM header
#SBATCH --job-name=enspeaks
#SBATCH --partition=general
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#
# One environment readout and nothing else: no panels are drawn, so this is
# the cheap part of cell_field_maps.sh on its own. Minutes, not hours.
# --------------------------------------------------------------------------

set -euo pipefail

ARENA="${1:-circ_lm10_r10_o10_tex}"
shift || true
PEAK_ARGS=("$@")

REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"
mkdir -p slurm/logs

# shellcheck disable=SC1091
source "$REPO_DIR/slurm/_webots_env.sh"
resolve_python

DATA="$REPO_DIR/data/vpce/collect_data/$ARENA.h5"
ENS="$REPO_DIR/data/vpce/place_fields/${ARENA}_visual.h5"
if [[ ! -f "$DATA" ]]; then
    {
        echo "ERROR: no dataset at $DATA"
        echo "       Collect it first:  sbatch slurm/collect_data.sh $ARENA"
    } >&2
    exit 1
fi
if [[ ! -f "$ENS" ]]; then
    {
        echo "ERROR: no ensemble at $ENS"
        echo "       Fit it first:  sbatch slurm/fit_place_fields.sh $ARENA"
    } >&2
    exit 1
fi

export PYTHONUNBUFFERED=1
T_START=$(date +%s)

echo "===================================================================="
echo "Job     : ${SLURM_JOB_ID:-local}   node $(hostname)"
echo "Arena   : $ARENA"
echo "Args    : ${PEAK_ARGS[*]:-(in place)}"
echo "Ensemble: $ENS"
echo "Python  : $PYTHON_BIN"
echo "Started : $(date -Is)"
echo "Git     : $(git rev-parse --short HEAD 2>/dev/null || echo 'no git')"
echo "===================================================================="

# A copy before the rewrite. The ensemble is the output of a multi-hour fit
# and this job opens it for writing; a crash between truncate and write
# would otherwise cost that fit.
BACKUP="${ENS%.h5}.prepeaks.h5"
if [[ ! -f "$BACKUP" ]]; then
    cp -p "$ENS" "$BACKUP"
    echo "backup  : $BACKUP"
fi

set +e
"$PYTHON_BIN" analysis/ensemble_peaks.py --arena "$ARENA" \
    "${PEAK_ARGS[@]+"${PEAK_ARGS[@]}"}"
STATUS=$?
set -e

ELAPSED=$(( $(date +%s) - T_START ))
echo
echo "Finished : $(date -Is)  (exit ${STATUS}, ${ELAPSED}s)"
if [[ $STATUS -eq 0 ]]; then
    echo
    echo "--- next ---"
    echo "REALM_ALPHA=0.20 sbatch slurm/train_rl.sh $ARENA"
fi

exit "$STATUS"
