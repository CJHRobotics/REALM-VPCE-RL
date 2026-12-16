#!/bin/bash
#
# Build the place-field ensemble for one arena on GAIVI, and mail the figures.
#
# Reads the collected feature dataset, runs the agglomeration, writes the
# ensemble and its bank, renders the fields projected into the arena, runs
# the alpha sweep over the library it just built, and emails the pictures.
# The ensemble is the artefact the RL work loads as its state space; the
# figures are how you check it is worth loading.
#
# ONE SUBMISSION, both products. The fit and the sweep used to be two jobs
# and two waits, with the sweep re-reading the dataset the fit had just put
# down. It still re-reads it -- the sweep takes its maps through
# response_maps, which goes back to the h5 -- but it is one thing to queue
# and one mail to wait for, and the sweep can no longer be pointed at the
# wrong library by hand.
#
# Usage:
#   sbatch slurm/fit_place_fields.sh                          # circ_lm8_r10, visual
#   sbatch slurm/fit_place_fields.sh circ_lm8_r10 --scale 3   # single scale
#   sbatch slurm/fit_place_fields.sh circ_lm8_r10 --scale 2-5 # multiscale
#   sbatch slurm/fit_place_fields.sh circ_lm8_r10 --channels hog
#   sbatch slurm/fit_place_fields.sh circ_lm8_r10 --rules count
#   sbatch slurm/fit_place_fields.sh circ_lm10_r10_o10 --scale-m 0.4 1.5
#
#   # the fit only, no sweep
#   ALPHA_SWEEP=0 sbatch slurm/fit_place_fields.sh circ_lm10_r10_o10
#   # a finer sweep than the default 0.05:0.50:0.05
#   ALPHA_SWEEP_ARGS='--alphas 0.02:0.50:0.02' \
#       sbatch slurm/fit_place_fields.sh circ_lm10_r10_o10
#
# TWO ELLIPSES, ON PURPOSE, and they are not the same measurement.
#
#   mailed       the projection figures carry the bank's ellipse, fitted
#                once at ACT_THRESH (0.5). That is the library's own
#                description of each field and the thing to check the fit on.
#   on disk      the sweep refits the ellipse to whatever each clip leaves,
#                one per alpha, so the slider shows the field growing rather
#                than a fixed 0.5 outline over a changing region. At
#                alpha = ACT_THRESH the two coincide exactly, which is how
#                you know it is the same estimator.
#
# The sweep sprites are left on disk to be copied, not mailed; the job prints
# the scp line in the log and in the mail. ALPHA_SWEEP=0 skips the sweep,
# ALPHA_SWEEP_ARGS passes flags to it (--alphas, --per-scale, --cells).
#
# The sweep REPLACES the per-cell response sheet this job used to render:
# its frame at alpha = ACT_THRESH is that sheet plus the clip contour, so
# rendering both drew the same panels twice. slurm/cell_field_maps.sh still
# exists if you want the 10-wide sheet on its own.
#
# Everything after the arena name goes straight to fit_place_fields.py, so a
# configuration can be swept without editing this script.
#
# NO CONTAINER. Unlike every other job here, this one runs directly in the
# conda environment: it is numpy, scipy and torch over an already-collected
# dataset, with no Webots, no rendering, no Xvfb and no display. channels.py
# deliberately avoids importing image_feature_lib (and so cv2, and so libGL)
# except for the legacy dataset layout, which this is not. Singularity would
# add a bind-mount surface and a startup cost for nothing.
#
# ------------------------------------------------------------- SLURM header
#SBATCH --job-name=fitfields
#SBATCH --partition=general
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=chamilton4@usf.edu
#
# NOTE the absent card type. Every job here with Webots in it asks for
# --gres=gpu:1080Ti:1; this one deliberately takes any GPU. Until 2026-11-30
# the others expressed it as an --exclude of GPU1, GPU2, GPU45
# -GPU49 and GPU53 because Webots renders through GLX and a compute-only card
# has no display engine to provide it. This job never opens a GL context: the
# GPU is used for one large matrix product. So the compute-only A100s, H100
# and L40S are not merely acceptable here, they are the best nodes for it,
# and excluding them would queue behind the cards this job has least use for.
#
# Memory, at N = 30,129 locations and the widest channel set (~59,600
# features):
#
#   X, the feature matrix            30,129 x 59,632 x 4 B   ~7.2 GB
#   D2_feat, the N x N distances     30,129^2 x 4 B          ~3.6 GB
#   the condensed vector, float64    N(N-1)/2 x 8 B          ~3.6 GB
#   scipy's linkage working copy     about the same again    ~3.6 GB
#                                                            -------
#                                                            ~18 GB peak
#
# 64G leaves room for the response arrays and the interpreter. Drop it for a
# single narrow channel (--channels hog is a third of the width) if the queue
# is long. If this is ever OOM-killed, --subsample is the lever: the cost is
# quadratic in locations, so halving N quarters both the matrix and the time.
#
# Time: MEASURED, not guessed -- about 3 minutes to fit and 10 to sweep on
# the r = 10 arenas at the visual channel set, so ~13 minutes of work. The
# 2 h is an order of magnitude of headroom for a wider channel set, a slower
# node, or a finer --alphas, and nothing more. It replaced 16 h, which was
# the old fit budget (8 h) added to the old standalone sweep budget (10 h);
# both of those were themselves guesses, and asking for 16 h to do 13 minutes
# of work only queues the job behind everything.
#
# Raise it if a run is ever killed at the limit rather than trimming it to
# fit. If it does time out it times out in the SWEEP: the ensemble and the
# bank are written before the sweep starts, so the irreplaceable part is
# already on disk and
# `sbatch slurm/alpha_sweep.sh <arena> --ensemble <path>` finishes the job.
# --------------------------------------------------------------------------

set -euo pipefail

ARENA="${1:-circ_lm8_r10}"
shift || true
FIT_ARGS=("$@")

REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"
mkdir -p slurm/logs analysis/figures/place_fields data/vpce/place_fields

# Only resolve_python is wanted from here -- the file is function definitions
# plus two defaults, so sourcing it pulls in no container behaviour.
# shellcheck disable=SC1091
source "$REPO_DIR/slurm/_webots_env.sh"
resolve_python

# The figures are the product, so refuse to start without somewhere to send
# them, exactly as render_check.sh does. reporting.send_email never raises,
# so without this check an unset EMAIL_TO would surface as one line at the
# end of a log, after the whole fit had run.
if [[ -z "${EMAIL_TO:-}" && "${ALLOW_NO_EMAIL:-0}" != "1" ]]; then
    {
        echo "ERROR: EMAIL_TO is not set, so the figures would be written to"
        echo "       analysis/figures/place_fields/ and never sent."
        echo
        echo "  For this job:  EMAIL_TO=you@usf.edu sbatch slurm/fit_place_fields.sh $ARENA"
        echo "  Or in ~/.bashrc: export EMAIL_TO=you@usf.edu EMAIL_FROM=you@usf.edu"
        echo "                   export EMAIL_SMTP=smtp.usf.edu EMAIL_SMTP_PORT=587"
        echo
        echo "  Files only:    ALLOW_NO_EMAIL=1 sbatch slurm/fit_place_fields.sh $ARENA"
    } >&2
    exit 1
fi

DATA="$REPO_DIR/data/vpce/collect_data/$ARENA.h5"
if [[ ! -f "$DATA" ]]; then
    {
        echo "ERROR: no dataset at $DATA"
        echo "       Collect it first:  sbatch slurm/collect_data.sh $ARENA"
    } >&2
    exit 1
fi

export PYTHONUNBUFFERED=1
T_START=$(date +%s)

# A sentinel file, compared with `find -newer`, rather than `-newermt
# "@$T_START"`. collect_data.sh uses the latter and is correct on GAIVI, but
# it depends on GNU find's epoch parsing: BSD find accepts the same syntax
# and then fails to match files written seconds afterwards, so the same
# script silently mails zero attachments when dry-run on a Mac. `-newer
# <file>` is POSIX and asks no question about timestamp formats.
T_MARK="$(mktemp "${TMPDIR:-/tmp}/fitfields.XXXXXX")"
trap 'rm -f "$T_MARK"' EXIT

echo "===================================================================="
echo "Job     : ${SLURM_JOB_ID:-local}   node $(hostname)"
echo "Arena   : $ARENA"
echo "Fit args: ${FIT_ARGS[*]:-(defaults)}"
echo "Dataset : $DATA ($(du -h "$DATA" | cut -f1))"
echo "Python  : $PYTHON_BIN"
echo "Email   : ${EMAIL_TO:-(unset - ALLOW_NO_EMAIL, files written only)}"
echo "Started : $(date -Is)"
echo "Git     : $(git rev-parse --short HEAD 2>/dev/null || echo 'no git')"
echo "===================================================================="

"$PYTHON_BIN" -c 'import torch; print("torch", torch.__version__,
      "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")' || true
echo

# --- fit ------------------------------------------------------------------
# Not under `set -e`: a non-zero exit still has figures worth mailing in some
# cases, and the status is reported and re-raised at the end.
# Teed, so the ensemble path the fit prints can be read back. PIPESTATUS,
# not $?, or the status would be tee's.
FIT_OUT="$(mktemp "${TMPDIR:-/tmp}/fitout.XXXXXX")"
trap 'rm -f "$T_MARK" "$FIT_OUT"' EXIT
set +e
"$PYTHON_BIN" analysis/fit_place_fields.py "$ARENA" \
    "${FIT_ARGS[@]+"${FIT_ARGS[@]}"}" 2>&1 | tee "$FIT_OUT"
STATUS=${PIPESTATUS[0]}
set -e

# What this fit wrote, from the line the fit printed. Everything below
# scopes to it rather than to mtime: two fits for different arenas run side
# by side on this cluster, and an mtime window catches both.
NEW_ENS="$(grep -m1 '^ENSEMBLE_PATH=' "$FIT_OUT" | cut -d= -f2-)"
STEM="$(basename "${NEW_ENS%.h5}")"

echo
echo "Finished : $(date -Is)  (exit ${STATUS})"

# --- the alpha sweep ------------------------------------------------------
# Every cell under every clip level, with the ellipse refitted to what each
# clip leaves. Rendered here because the dataset and the ensemble are both in
# hand. ALPHA_SWEEP=0 skips it; extra flags go in ALPHA_SWEEP_ARGS.
#
# BEFORE THE MAIL, so one report covers both products and carries the scp
# line for the sprites. Under `set +e` with the status captured, so a sweep
# that dies still leaves the fit's own figures mailed -- the ensemble and the
# bank are already on disk by this point and are what cannot be regenerated.
SWEEP_NOTE=""
if [[ "${ALPHA_SWEEP:-1}" == "1" && $STATUS -eq 0 ]]; then
    SWEEP_DIR="analysis/figures/alpha_sweep"
    mkdir -p "$SWEEP_DIR"
    echo
    echo "--- alpha sweep ---"
    # NEW_ENS is the path the fit ITSELF printed, read above. Not
    # reconstructed from $ARENA, which --channels and --out both move, and
    # not `find -newer | head -1`, which is what the 2026-12-07 run used:
    # two fits were in flight, both dropped a new .h5 in this directory
    # inside the same minute, and the tex job picked up the uniform job's
    # ensemble. Same feature width, so nothing downstream objected, and it
    # drew one arena's cells against the other arena's dataset. response_maps
    # now also refuses that pairing on the `maze` attribute, so this is the
    # first of two locks.
    if [[ -z "$NEW_ENS" ]]; then
        echo "(no ensemble from this run, so no sweep)"
        SWEEP_NOTE="alpha sweep: skipped, the fit printed no ensemble path"
    else
        # Clear this library's previous sprites, so a half-finished rerun
        # cannot leave frames from one sweep beside a json from another.
        rm -f "$SWEEP_DIR/${STEM}_alpha"*
        set +e
        "$PYTHON_BIN" analysis/alpha_sweep.py --arena "$ARENA" \
            --ensemble "$NEW_ENS" ${ALPHA_SWEEP_ARGS:-}
        SWEEP_STATUS=$?
        set -e
        SWEEP_HOST="$(whoami)@$(hostname -f 2>/dev/null || hostname)"
        SWEEP_FACTS="analysis/figures/alpha_sweep/${STEM}_alpha_facts.json"
        if [[ $SWEEP_STATUS -eq 0 ]]; then
            ls -lh "$SWEEP_DIR/${STEM}_alpha"* 2>/dev/null || true
            N_SPRITE=$(find "$SWEEP_DIR" -name "${STEM}_alpha*_sprite.png" \
                       2>/dev/null | wc -l | tr -d ' ')
            SWEEP_NOTE="alpha sweep: ${N_SPRITE} sprites on disk, not attached
  scp '${SWEEP_HOST}:$REPO_DIR/$SWEEP_DIR/${STEM}_alpha*' analysis/figures/alpha_sweep/
  python analysis/alpha_viewer.py --facts ${SWEEP_FACTS}"
            echo
            echo "--- fetch them ---"
            echo "scp '${SWEEP_HOST}:$REPO_DIR/$SWEEP_DIR/${STEM}_alpha*' analysis/figures/alpha_sweep/"
            echo "then: python analysis/alpha_viewer.py --facts ${SWEEP_FACTS}"
        else
            echo "(the sweep was not produced, exit $SWEEP_STATUS - see above)"
            SWEEP_NOTE="alpha sweep: FAILED (exit $SWEEP_STATUS). The ensemble
and the bank are on disk; finish it with
  sbatch slurm/alpha_sweep.sh $ARENA --ensemble $NEW_ENS"
        fi
    fi
fi
export SWEEP_NOTE

# --- mail the results -----------------------------------------------------
# Found by mtime rather than by reconstructing the output names, because
# FIT_ARGS can change the channel set and the stem with it. Same approach as
# collect_data.sh.
#
# A read loop rather than `mapfile`: mapfile is a bash 4 builtin and macOS
# still ships bash 3.2, where it fails into an EMPTY array -- so the job
# would mail a cheerful report with no attachments. GAIVI has bash 5 and
# would have been fine, but a silent empty attachment list is the exact
# failure this job exists to avoid, and the loop also lets the script be
# dry-run on a laptop before it is queued.
#
# Scoped BY STEM as well as by mtime. The figures and the bank are named
# from the ensemble, so a sibling job fitting another arena at the same
# time no longer has its bank mailed out with this one's.
ATTACH=()
while IFS= read -r f; do
    [[ -n "$f" ]] && ATTACH+=("$f")
done < <(
    find analysis/figures/place_fields -name "${STEM:-}*.png" -newer "$T_MARK" 2>/dev/null
    find data/vpce/place_fields -name "${STEM:-}_bank.csv" -newer "$T_MARK" 2>/dev/null
)

echo "--- produced ---"
if ((${#ATTACH[@]})); then
    ls -lh "${ATTACH[@]}"
else
    echo "(nothing new - see the log above)"
fi
ls -lh data/vpce/place_fields/ 2>/dev/null || true

ELAPSED=$(( $(date +%s) - T_START ))
"$PYTHON_BIN" - "$ARENA" "$STATUS" "$ELAPSED" "${ATTACH[@]+"${ATTACH[@]}"}" <<'PYMAIL'
import os
import sys

sys.path.insert(0, os.getcwd())
from realm_tools.experiment_lib.reporting import send_email

arena, status, elapsed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
attachments = sys.argv[4:]

ok = status == 0
lines = [f'place-field fit | arena = {arena}',
         f'  exit status : {status} ({"ok" if ok else "FAILED"})',
         f'  elapsed     : {elapsed // 60}m {elapsed % 60}s',
         f'  job         : {os.environ.get("SLURM_JOB_ID", "local")} on '
         f'{os.environ.get("SLURMD_NODENAME", "?")}',
         '']

# The bank is small enough to summarise in the body, which makes the mail
# useful on a phone without opening the attachment.
banks = [a for a in attachments if a.endswith('_bank.csv')]
try:
    import pandas as pd
    for b in banks:
        df = pd.read_csv(b)
        lines.append(f'{os.path.basename(b)}: {len(df)} fields')
        if len(df):
            counts = df['scale'].value_counts().sort_index()
            lines.append('  cells per scale: ' +
                         '  '.join(f'S{k}={v}' for k, v in counts.items()))
            for col, label in (('radius_members_m', 'r from members'),
                               ('radius_env_m', 'r projected'),
                               ('area_env_m2', 'area m^2')):
                if col in df:
                    lines.append(f'  {label:15s}: {df[col].min():.3g} .. '
                                 f'{df[col].max():.3g}  '
                                 f'(median {df[col].median():.3g})')
            if 'cc_frac' in df:
                lines.append(f'  fragmented     : '
                             f'{100 * (df["cc_frac"] < 0.8).mean():.0f}% of fields')
        lines.append('')
except Exception as exc:                                    # noqa: BLE001
    lines.append(f'(bank summary unavailable: {exc})')

figs = [a for a in attachments if a.endswith('.png')]
if figs:
    lines.append(f'{len(figs)} figure(s) attached')
    lines.append('  these carry the bank ellipse, fitted once at ACT_THRESH')
else:
    lines.append('NO FIGURES PRODUCED - check the log')

# The sweep ran before this and is far too large to attach, so the report
# says where it is rather than carrying it. Set by the shell above; absent
# when ALPHA_SWEEP=0, and then nothing is claimed about it either way.
note = os.environ.get('SWEEP_NOTE', '').strip()
if note:
    lines += ['', note]

body = '\n'.join(lines)
print(body)
sent = send_email(f'[REALM-VPCE-RL] place fields — {arena}'
                  + ('' if ok else ' [FAILED]'),
                  body, attachments=attachments)

# Same rule as render_check: the pictures are the product, so an intended
# send that did not happen is a failed run. EMAIL_TO unset means the job was
# launched with ALLOW_NO_EMAIL, so there was nothing to deliver.
wanted = bool(os.environ.get('EMAIL_TO'))
if wanted and not sent:
    print('ERROR: the report was not delivered -- see the [report] line above.')
    sys.exit(1)
PYMAIL

exit ${STATUS}
