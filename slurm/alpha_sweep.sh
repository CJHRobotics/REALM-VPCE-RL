#!/bin/bash
#
# A sweep of the clip level alpha over one library's response maps.
#
# A place cell in the standard RBF form is silent outside a radius r_i and
# Gaussian inside it, with alpha the response at the radius as a fraction of
# the response at the centre. Our fit already solves for that radius and
# discards it:
#
#   sigma = sqrt((q2 - d_min2) / (2 ln(1/ACT_THRESH)))   rules.py:1301
#   r_i^2 = d_min_i^2 + 2 sigma_i^2 ln(1/alpha)
#
# The cut is monotone in the response, so d <= r_i is the same statement as
# map >= alpha * peak, and every alpha is a threshold on the SAME readout.
# One job covers the whole sweep and nothing here refits anything.
#
# WRITES FILES, SENDS NOTHING. One sprite per alpha plus a facts json land in
# analysis/figures/alpha_sweep/ and stay there; the job prints the scp line.
# The page is built locally from them with analysis/alpha_viewer.py, so the
# sprites are the only thing to copy.
#
# Usage:
#   sbatch slurm/alpha_sweep.sh circ_lm10_r10_o10_tex
#   sbatch slurm/alpha_sweep.sh circ_lm10_r10_o10
#   sbatch slurm/alpha_sweep.sh circ_lm10_r10_o10_tex --per-scale 20
#   sbatch slurm/alpha_sweep.sh circ_lm10_r10_o10_tex --alphas 0.02:0.30:0.02
#   sbatch slurm/alpha_sweep.sh circ_lm10_r10_o10_tex --cells 433,1792,588
#
# Everything after the arena name goes straight to alpha_sweep.py.
#
# NO CONTAINER, for the same reason as cell_field_maps.sh: numpy and torch
# over an already-collected dataset, with no Webots and no display.
#
# ------------------------------------------------------------- SLURM header
#SBATCH --job-name=alphasweep
#SBATCH --partition=general
#SBATCH --time=01:00:00
#
# About 10 minutes measured on the r = 10 arenas at ten alphas. The hour is
# headroom for a finer --alphas or a slow node; it was 10 h, which was a
# guess and queued badly for what the job actually does.
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#
# Any GPU, no card type: no GL context is opened, the card does one large
# matrix product.
#
# Memory is cell_field_maps.sh's, plus the sweep's own arrays. The readout
# dominates at ~8 GB; the per-alpha coverage count holds the response maps
# restricted to the arena as one boolean, 1793 x ~35,000 at 1 byte, under
# 100 MB, and it is rebuilt per alpha rather than stacked.
#
# Time: the readout is seconds on any of those cards. The rest is matplotlib,
# single-threaded, at (cells drawn) x (alphas) panels. The default draws
# EVERY cell, so at 1793 cells and ten alphas that is 17,930 panels against
# the 3,586 cell_field_maps.sh draws, and the 2 h that job runs in does not
# cover it. Each panel is one composited imshow plus one contour.
# --per-scale N cuts it to N x 5 x (alphas) if a sample will do.
# --------------------------------------------------------------------------

set -euo pipefail

ARENA="${1:-circ_lm10_r10_o10_tex}"
shift || true
SWEEP_ARGS=("$@")

REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"
OUT_DIR="analysis/figures/alpha_sweep"
mkdir -p slurm/logs "$OUT_DIR"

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
echo "Args    : ${SWEEP_ARGS[*]:-(defaults, alpha 0.05 to 0.50 by 0.05)}"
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
"$PYTHON_BIN" analysis/alpha_sweep.py --arena "$ARENA" \
    "${SWEEP_ARGS[@]+"${SWEEP_ARGS[@]}"}"
STATUS=$?
set -e

ELAPSED=$(( $(date +%s) - T_START ))
echo
echo "Finished : $(date -Is)  (exit ${STATUS}, ${ELAPSED}s)"
echo
echo "--- produced ---"
ls -lh "$OUT_DIR"/"${ARENA}"*alpha* 2>/dev/null \
    || echo "(nothing - see the log above)"
echo
echo "--- fetch them ---"
HOST="$(whoami)@$(hostname -f 2>/dev/null || hostname)"
echo "scp -r '$HOST:$REPO_DIR/$OUT_DIR' ."
echo "python analysis/alpha_viewer.py --facts alpha_sweep/${ARENA}_visual_alpha_facts.json"

exit "$STATUS"
