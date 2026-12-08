#!/bin/bash
#
# Every cell's measured response over the arena, as one sheet of panels.
#
# For each cell: its RBF response at every collected location, binned to the
# floor exactly as the fit binned it, with the fitted ellipse on top. A cell
# whose ellipse sits in one place and whose response has a second region on
# the far side shows it here and nowhere else.
#
# Two outputs: a sheet 10 panels wide, and an HTML viewer (a page plus the
# sprite PNG it slices) that shows every panel at once and expands one on a
# click, with previous and next, sorting by how far the response spreads,
# and a filter to the cells over the Rule 9 effective ceiling.
#
# WRITES FILES, SENDS NOTHING. They land in analysis/figures/cell_field_maps/
# and stay there; the job prints the scp line. No mail, which is also why
# there is no --mail-type in the header: add one back if a job-ended
# notification is wanted.
#
# Usage:
#   sbatch slurm/cell_field_maps.sh circ_lm10_r10_o10
#   sbatch slurm/cell_field_maps.sh circ_lm10_r10_o10_tex
#   sbatch slurm/cell_field_maps.sh circ_lm10_r10_o10 --cells 0-99
#   sbatch slurm/cell_field_maps.sh circ_lm10_r10_o10 --html-embed
#   sbatch slurm/cell_field_maps.sh circ_lm10_r10_o10 --per-page 256
#
# Everything after the arena name goes straight to cell_field_maps.py.
#
# NO CONTAINER, for the same reason as fit_place_fields.sh: this is numpy and
# torch over an already-collected dataset, with no Webots, no rendering, no
# Xvfb and no display.
#
# ------------------------------------------------------------- SLURM header
#SBATCH --job-name=cellmaps
#SBATCH --partition=general
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#
# Any GPU, no card type. This job never opens a GL context; the card does one
# large matrix product, so the compute-only A100s, H100 and L40S are the best
# nodes for it, exactly as in fit_place_fields.sh.
#
# Memory, at N = 30,129 locations and ~59,000 features:
#
#   X, the feature matrix          30,129 x 58,912 x 4 B   ~7.1 GB
#   the three readout maps         3 x 1014 x 40,000 x 4 B ~0.5 GB
#   one response batch             30,129 x 512 x 4 B      ~0.06 GB
#                                                          -------
#                                                          ~8 GB peak
#
# Far below fit_place_fields.sh's 64G because there is no N x N distance
# matrix here and no linkage: the hierarchy was already built, and this job
# only reads the ensemble it produced. 32G is headroom, not a requirement.
#
# Time: the matrix product is ~1.8e12 MACs, seconds on any of those cards.
# The 2 h is for the per-bin scatter and for drawing a thousand panels, both
# of which are CPU and single-threaded in matplotlib.
# --------------------------------------------------------------------------

set -euo pipefail

ARENA="${1:-circ_lm10_r10_o10}"
shift || true
MAP_ARGS=("$@")

REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"
OUT_DIR="analysis/figures/cell_field_maps"
mkdir -p slurm/logs "$OUT_DIR"

# Only resolve_python is wanted from here -- the file is function definitions
# plus two defaults, so sourcing it pulls in no container behaviour.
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
echo "Args    : ${MAP_ARGS[*]:-(defaults, every cell on one sheet)}"
echo "Dataset : $DATA ($(du -h "$DATA" | cut -f1))"
echo "Ensemble: $ENS"
echo "Python  : $PYTHON_BIN"
echo "Started : $(date -Is)"
echo "Git     : $(git rev-parse --short HEAD 2>/dev/null || echo 'no git')"
echo "===================================================================="

"$PYTHON_BIN" -c 'import torch; print("torch", torch.__version__,
      "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")' || true
echo

set +e
"$PYTHON_BIN" analysis/cell_field_maps.py --arena "$ARENA" \
    "${MAP_ARGS[@]+"${MAP_ARGS[@]}"}"
STATUS=$?
set -e

ELAPSED=$(( $(date +%s) - T_START ))
echo
echo "Finished : $(date -Is)  (exit ${STATUS}, ${ELAPSED}s)"
echo
echo "--- produced ---"
ls -lh "$OUT_DIR"/"${ARENA}"_cell_field_maps* 2>/dev/null \
    || echo "(nothing - see the log above)"
echo
echo "--- fetch them ---"
echo "scp '$(whoami)@$(hostname -f 2>/dev/null || hostname):$REPO_DIR/$OUT_DIR/${ARENA}_cell_field_maps*' ."
echo "then open ${ARENA}_cell_field_maps.html"

exit "$STATUS"
