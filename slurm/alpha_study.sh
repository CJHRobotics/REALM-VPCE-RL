#!/bin/bash
#
# The alpha study, end to end: render held-out locations, sweep the library
# over them, and measure the response along planned routes.
#
# WHY THIS JOB EXISTS. Every map we have is evaluated at the locations the
# cells were fitted on. A cell's centre IS one of those feature vectors, so
# the library is guaranteed to answer there, and the maps measure the
# encoder on its own training set. Clipping is exactly what that set cannot
# speak for: whether a cell clears its own bar at a place it has never seen
# is the whole question. So this renders new locations first.
#
# Usage:
#   sbatch slurm/alpha_study.sh circ_lm10_r10_o10_tex
#   sbatch slurm/alpha_study.sh circ_lm10_r10_o10_tex --dense 2
#
# Anything after the arena goes to analysis/study_positions.py.
#
#   REALM_LIB      place-cell library  (<arena>_visual_eff15)
#   REALM_ALPHAS   the alpha sweep     (0:0.50:0.05 -- eleven, from zero)
#   REALM_BETAS    the scale balance   (0,0.15,0.30)
#   REALM_FORCE=1  re-render datasets that already exist
#
# TWO AXES NOW. alpha is the clip as a fraction of a cell's own peak, as
# before. beta levels that clip across place-field SCALES: each cell is
# cut at alpha * (its own area_eff / the library median) ** beta, so a
# small-scale cell gets a lower bar and a large one a higher bar, and a
# cell at the median never moves. beta 0 is exactly the old rule, which is
# why it is the first column of every grid -- it is the control arm.
# See realm_tools/place_cell_lib/scale_balance.py for why beta 1 is
# synaptic scaling onto a firing-rate set point and why about 0.15 is
# where the scale bands flatten.
#
# THE ALPHA RANGE DOES NOT NEED WIDENING FOR THIS, which is worth saying
# because it looks as though it should. Under a positive beta a coarse
# cell's effective alpha is pushed well above the nominal one -- past 1.0
# for the largest, where it is clamped -- but the sweep COMPUTES that
# level and masks against it directly. Nothing is interpolated between
# frames, so there is no grid to run off the end of. Eleven alphas x three
# betas is 33 frames, and every frame is the same response maps under a
# different threshold, so the readout is still one pass.
#
# TWO POPULATIONS over one set of positions, and only one of them is a fit.
# The renders do not care who reads them -- collect_data writes the camera
# blocks AND the lidar scan for every position it visits -- so the expensive
# half of this job is shared:
#
#   place cells      the fitted library, agglomerated over hog + colour,
#                    swept over the held-out grid and the route waypoints
#   boundary cells   eight Gaussians over the 45-degree lidar wedges, one
#                    per action. No fit, no ensemble, no GPU: a few seconds
#                    of arithmetic on the same two renders
#
# The page then carries both under one alpha slider.
#
# THE OLD LIDAR LIBRARY IS NO LONGER SWEPT. Until now the second population
# was the same agglomeration run over the 360-beam lidar channel, called the
# vector boundary cells; REALM_VBC_LIB pointed at it. It has been replaced
# by the eight analytic cells above, which are the thing that name meant.
# The lidar channel is untouched, so
#
#   ALPHA_SWEEP=0 sbatch slurm/fit_place_fields.sh <arena> --channels lidar \
#       --out data/vpce/place_fields/<arena>_lidar_eff15.h5
#
# still builds that library for a separate comparison; this job just does
# not draw it, and REALM_VBC_LIB is ignored.
#
# ------------------------------------------------------------- SLURM header
#SBATCH --job-name=astudy
#SBATCH --partition=general
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=chamilton4@usf.edu
#
# SIX HOURS, from the measurement in collect_data.sh rather than a guess.
# Per position with the card: 22 ms, so 33,479 positions is about 12
# minutes, and the sweep over them is the 10 minutes alpha_sweep.sh
# measured plus one more alpha. Call the whole job half an hour on the
# GPU path.
#
# The headroom is for the renderer falling back to software, which is the
# one failure that changes the scale rather than the result: llvmpipe
# measured 288 ms a position on a 64-core node, which turns the render
# into 2.7 hours. --gres=gpu:1 is the guard, and preflight reports what it
# actually got; six hours means a fallback still finishes rather than
# dying at the wall with nothing written.
#
# MEMORY is collect_data's, for the same reason: PovDataset holds the whole
# thing in RAM and save_dataset copies the widest field while the list is
# still alive. 33,268 positions at 4,292 float32 x 8 headings peaks near
# 8 GB, so 64G is ample rather than tight.

set -euo pipefail

ARENA="${1:-circ_lm10_r10_o10_tex}"
shift || true
POS_ARGS=("$@")

REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"
mkdir -p slurm/logs data/vpce/collect_data data/vpce/alpha_study \
         analysis/figures/alpha_sweep

LIB="${REALM_LIB:-${ARENA}_visual_eff15}"
ALPHAS="${REALM_ALPHAS:-0:0.50:0.05}"
BETAS="${REALM_BETAS:-0,0.15,0.30}"
ENS="data/vpce/place_fields/${LIB}.h5"
STUDY="data/vpce/alpha_study"
SINGULARITY=/apps/singularity/bin/singularity

# shellcheck disable=SC1091
source "$REPO_DIR/slurm/_webots_env.sh"
resolve_sif
resolve_python
container_binds || exit 1

if [[ ! -f "$ENS" ]]; then
    {
        echo "ERROR: no ensemble at $ENS"
        echo "       Fit it first:  sbatch slurm/fit_place_fields.sh $ARENA"
    } >&2
    exit 1
fi

# One fitted library now, not two. The boundary cells are not a fit and
# have no ensemble to name; they are swept in their own step below.
LIBS=("${LIB}:${ENS}")
if [[ -n "${REALM_VBC_LIB:-}" ]]; then
    echo "NOTE: REALM_VBC_LIB is set and is ignored. The lidar-channel"
    echo "      library is no longer part of this study; the eight analytic"
    echo "      boundary cells replaced it. See the header."
fi

XVFB_SCREEN="${XVFB_SCREEN:-320x240x24}"
WEBOTS_PORT=$(( 10000 + (${SLURM_JOB_ID:-0} % 20000) ))
XVFB_DISPLAY=$(( 100 + (${SLURM_JOB_ID:-0} % 400) ))
render_mode || exit 1
WORLD="$REPO_DIR/simulation/worlds/collect_data.wbt"
[[ -f "$SIF"   ]] || { echo "ERROR: image not found: $SIF" >&2; exit 1; }
[[ -f "$WORLD" ]] || { echo "ERROR: world not found: $WORLD" >&2; exit 1; }

export LP_NUM_THREADS="${LP_NUM_THREADS:-${SLURM_CPUS_ON_NODE:-${SLURM_CPUS_PER_TASK:-16}}}"
export PYTHONUNBUFFERED=1
T_START=$(date +%s)

echo "===================================================================="
echo "Job     : ${SLURM_JOB_ID:-local}   node $(hostname)"
echo "Arena   : $ARENA"
echo "Library : $ENS"
echo "Alphas  : $ALPHAS"
echo "Betas   : $BETAS"
echo "Render  : ${REALM_RENDER}${VGL[0]:+   (${VGL[*]})}"
echo "GPU     : $(nvidia-smi -L 2>/dev/null | head -1 || echo 'none reported')"
echo "Image   : $SIF"
echo "Python  : $PYTHON_BIN"
echo "Started : $(date -Is)"
echo "Git     : $(git rev-parse --short HEAD 2>/dev/null || echo 'no git')"
echo "===================================================================="

# --- 1. the positions ------------------------------------------------------
# Deterministic and cheap, so it runs every time rather than being cached:
# positions that are out of step with the code that reads them is a failure
# that would show up only as a confusing figure.
echo; echo "--- positions ---"
"$SINGULARITY" exec "${BINDS[@]+"${BINDS[@]}"}" "$SIF" "$PYTHON_BIN" \
    analysis/study_positions.py --arena "$ARENA" \
    "${POS_ARGS[@]+"${POS_ARGS[@]}"}"

HELD_CSV="$STUDY/${ARENA}_heldout_positions.csv"
PATH_CSV="$STUDY/${ARENA}_path_positions.csv"
[[ -f "$HELD_CSV" && -f "$PATH_CSV" ]] || {
    echo "ERROR: study_positions.py wrote no CSVs" >&2; exit 1; }

# --- 2. render -------------------------------------------------------------
# Two datasets, not one concatenated. BIN_M is derived from the collection
# lattice (lattice_spacing), and 211 waypoints on a 0.5 m grid mixed into a
# 0.094 m one would move that estimate and silently rebin every map.
preflight || { echo 'PREFLIGHT FAILED - not launching Webots' >&2; exit 1; }
write_runtime_ini
WEBOTS_TIMEOUT="${WEBOTS_TIMEOUT:-18000}"

render() {
    local positions="$1" outname="$2" label="$3"
    if [[ -f "data/vpce/collect_data/${outname}.h5" && -z "${REALM_FORCE:-}" ]]; then
        echo "  $label already rendered, skipping "\
             "(REALM_FORCE=1 to redo)"
        return 0
    fi
    echo; echo "--- render: $label ($(( $(wc -l < "$positions") - 1 )) positions) ---"
    local t0; t0=$(date +%s)
    set +e
    timeout --signal=TERM --kill-after=60 "$WEBOTS_TIMEOUT" \
    "$SINGULARITY" exec "${BINDS[@]+"${BINDS[@]}"}" "${GPU_ARGS[@]+"${GPU_ARGS[@]}"}" \
        --env REALM_ARENA_DIR="${REALM_ARENA_DIR:-}" \
        --env REALM_MAZES="$ARENA" \
        --env REALM_POSITIONS="$REPO_DIR/$positions" \
        --env REALM_OUT_NAME="$outname" \
        --env REALM_FORCE="${REALM_FORCE:-}" \
        --env LP_NUM_THREADS="$LP_NUM_THREADS" \
        "$SIF" \
        xvfb-run -n "$XVFB_DISPLAY" -s "-screen 0 $XVFB_SCREEN" \
        "${VGL[@]+"${VGL[@]}"}" webots --batch --stdout --stderr --mode=fast \
            --minimize --port="$WEBOTS_PORT" "$WORLD"
    local st=$?
    set -e
    [[ $st -eq 124 ]] && { echo "TIMED OUT rendering $label" >&2; exit 1; }
    [[ $st -ne 0 ]] && { echo "render of $label exited $st" >&2; exit 1; }
    [[ -f "data/vpce/collect_data/${outname}.h5" ]] || {
        echo "ERROR: $label produced no dataset" >&2; exit 1; }
    echo "  $label: $(( $(date +%s) - t0 ))s, "\
         "$(du -h "data/vpce/collect_data/${outname}.h5" | cut -f1)"
    # Each render is its own Webots session, so the display and the port
    # have to move or the second start collides with the first's leftovers.
    XVFB_DISPLAY=$(( XVFB_DISPLAY + 1 ))
    WEBOTS_PORT=$(( WEBOTS_PORT + 1 ))
}

render "$HELD_CSV" "${ARENA}_heldout" "held-out grid"
render "$PATH_CSV" "${ARENA}_paths"   "route waypoints"

# --- 3 and 4. sweep the library, then measure it along the routes ---------
# alpha_sweep names its outputs after the ensemble and path_activations
# after the library, so a second library swept later cannot land on this
# one's files.
for entry in "${LIBS[@]}"; do
    stem="${entry%%:*}"; ens="${entry#*:}"

    echo; echo "--- alpha sweep over the held-out grid: $stem ---"
    "$SINGULARITY" exec "${BINDS[@]+"${BINDS[@]}"}" "${GPU_ARGS[@]+"${GPU_ARGS[@]}"}" \
        --env LP_NUM_THREADS="$LP_NUM_THREADS" "$SIF" "$PYTHON_BIN" \
        analysis/alpha_sweep.py --arena "$ARENA" --ensemble "$ens" \
            --dataset "data/vpce/collect_data/${ARENA}_heldout.h5" \
            --alphas "$ALPHAS" --betas "$BETAS" --save-maps

    echo; echo "--- response along the routes: $stem ---"
    "$SINGULARITY" exec "${BINDS[@]+"${BINDS[@]}"}" "${GPU_ARGS[@]+"${GPU_ARGS[@]}"}" \
        --env LP_NUM_THREADS="$LP_NUM_THREADS" "$SIF" "$PYTHON_BIN" \
        analysis/path_activations.py --arena "$ARENA" \
            --dataset "data/vpce/collect_data/${ARENA}_paths.h5" \
            --ensemble "$ens"
done

# --- 4b. the boundary cells, over the same two renders ---------------------
# Seconds, not minutes: eight Gaussians on a 360-float scan, no ensemble to
# load and no feature matrix to build, so it is deliberately after the
# expensive steps and its failure is not fatal to them. The output is a few
# megabytes -- the eight maps and the per-waypoint readings, not sprites --
# because everything that draws them runs in alpha_study.py, which means
# changing how a boundary cell is drawn needs none of this job again.
echo; echo "--- the boundary cells ---"
"$SINGULARITY" exec "${BINDS[@]+"${BINDS[@]}"}" "$SIF" "$PYTHON_BIN" \
    analysis/boundary_cell_sweep.py --arena "$ARENA" \
        --dataset "data/vpce/collect_data/${ARENA}_heldout.h5" \
        --paths   "data/vpce/collect_data/${ARENA}_paths.h5" \
    || { echo "the boundary-cell sweep failed; the page will build without" \
              "them" >&2; }

# --- 5. the page -----------------------------------------------------------
# Built here so the binary sheets are written beside the sprites and travel
# with them; the page itself is small and reads both from alongside.
echo; echo "--- the page ---"
SWEPT_LIB="${LIB}_heldout"
"$SINGULARITY" exec "${BINDS[@]+"${BINDS[@]}"}" "$SIF" "$PYTHON_BIN" \
    analysis/alpha_study.py --arena "$ARENA" --lib "$SWEPT_LIB" \
    || { echo "page build failed; the data above is still good" >&2; }

ELAPSED=$(( $(date +%s) - T_START ))
echo
echo "===================================================================="
echo "Finished : $(date -Is)   ${ELAPSED}s"
echo "--- produced ---"
PRODUCED="$SWEPT_LIB|alpha_study|${ARENA}_bvc"
ls -lh analysis/figures/alpha_sweep/ | grep -E "$PRODUCED" || true
ls -lh "$STUDY" || true
echo
echo "--- fetch it ---"
echo "  scp -r 'gaivi:$REPO_DIR/analysis/figures/alpha_sweep' analysis/figures/"
echo "  scp -r 'gaivi:$REPO_DIR/$STUDY' data/vpce/"
echo
echo "  Smaller, if the place-cell sprites are already down and only the"
echo "  thresholds changed: the response maps are everything the sweep is"
echo "  computed FROM, so any new clip rule can be tried from them alone."
echo "    scp 'gaivi:$REPO_DIR/analysis/figures/alpha_sweep/${SWEPT_LIB}_response_maps.npz' \\"
echo "        analysis/figures/alpha_sweep/"
echo "  then open analysis/figures/alpha_sweep/alpha_study.html"
echo "  (the sprites are the bulk of that copy; the page needs them)"
echo "===================================================================="
