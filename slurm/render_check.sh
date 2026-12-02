#!/bin/bash
#
# Smallest possible proof that Webots renders on GAIVI.
#
# Captures a camera image and a lidar scan at three poses, writes them to
# data_cache/render_check/, and emails the pictures. Run this before any
# collection job: a headless renderer returning blank frames writes datasets
# of exactly the right shape whose features are identical everywhere, and
# looking at one picture settles in a glance what no summary statistic does.
#
# Usage:
#   sbatch slurm/render_check.sh                              # baseline
#   sbatch slurm/render_check.sh circ_lm8_r3 --no-rendering   # test a flag
#
# Extra arguments go straight to Webots. The report includes a timing
# estimate measured on the arena's own collection grid, so two runs can be
# compared directly -- which is the only way to settle whether a flag that
# skips the main 3D view also skips the offscreen camera render. Watch the
# pixel std alongside the timing: a flag that makes capture instant by
# returning blank frames is not a speedup.
#
# The images are the product, so EMAIL_TO is required and the job refuses to
# start without it -- see the check below. Set ALLOW_NO_EMAIL=1 to write the
# files to data_cache/render_check/ without sending. Set the defaults once in
# ~/.bashrc on GAIVI:
#   export EMAIL_TO=chamilton4@usf.edu EMAIL_FROM=chamilton4@usf.edu
#   export EMAIL_SMTP=smtp.usf.edu EMAIL_SMTP_PORT=587
#
# ------------------------------------------------------------- SLURM header
#SBATCH --job-name=rendchk
#SBATCH --partition=general
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --gres=gpu:1080Ti:1
#SBATCH --exclude=GPU9,GPU22
#
# THE EXCLUSION IS BROKEN NODES, NOT CARD CAPABILITY. GPU9 and GPU22 cannot
# resolve this account: singularity calls getpwuid() and stops with "unknown
# userid 2281533" before loading anything, so no container runs there at all.
# Measured 2026-11-30, every section of gl_probe.sh failed on both (jobs
# 650497, 650498) while GPU3, GPU4, GPU6 and GPU8 ran the same .sif from the
# same NFS path.
#
# IT WAS REMOVED ON 2026-12-01 AND PUT BACK THE SAME DAY. Do not remove it
# again without reading this, because the argument for removing it is a good
# one and it is wrong.
#
# The argument: check_account() already covers these nodes, and covers them
# better than an exclusion does. It is the first thing preflight() runs, it
# runs on the HOST before singularity is invoked, and it exits naming the
# node. So a job that lands on a broken node costs a resubmit rather than a
# walltime, and excluding on top of a guard that cheap only narrows the
# queue. All true.
#
# What it misses is WHICH node SLURM picks. These nodes are broken, not
# busy, so they sit IDLE -- and an idle node is the one the scheduler
# reaches for first. Of the five 32-core 1080 Ti nodes on 2026-12-01, GPU3
# and GPU6 were fully allocated, GPU4 was at 16/32, and the only two idle
# were GPU8 and GPU9. Submitting two collections to run in parallel put one
# on GPU8 and one on GPU9, where it died in seconds (job 652391). The
# failure is cheap per job but it is not occasional: it is every submission,
# and it reliably kills the job you wanted running. A cheap failure that
# happens every time is just a broken node you have chosen to keep in the
# pool.
#
# THE CAUSE IS KNOWN, and it is nsswitch drift between nodes rather than
# anything to do with this repo, the image, or AD being down. Measured
# 2026-12-01, jobs 652406 and 652408:
#
#     GPU8   passwd: files slurm         <- resolves
#     GPU9   passwd: files sss systemd   <- does not
#
# The working nodes resolve accounts through nss_slurm, which reads the user
# out of the job credential slurmd is already holding, so they never ask AD
# at all. GPU9 and GPU22 were left on the stock SSSD path, and SSSD is not
# answering there. `id` shows it exactly: GPU8 prints
# uid=2281533(chamilton4@forest.usf.edu) with every group named, GPU9 prints
# the same uid and gids as bare numbers. SLURM is delivering the right uid,
# gid and supplementary groups on both -- only the mapping to names is
# missing.
#
# So the fix is one line per node, making /etc/nsswitch.conf match the
# working ones, and not a Kerberos or domain-join investigation. Worth
# stating in the ticket: the two cost very different amounts of admin time.
# It breaks every container job on those machines, not just this one.
#
# To re-check, and to produce the comparison a ticket needs:
#
#     for N in GPU8 GPU9; do echo "=== $N ==="; srun --nodelist=$N \
#       --gres=gpu:1080Ti:1 --time=00:02:00 bash -c \
#       'id; getent passwd "$(id -u)" || echo FAILS; \
#        grep -E "^(passwd|group):" /etc/nsswitch.conf'; done
#
# When GPU9 prints a name, this --exclude line should go.
#
# Two checks that LOOK diagnostic from inside a job and are not. `systemctl
# is-active sssd` returns "Transport endpoint is not connected" on every
# node, working ones included, because systemd's bus is not reachable from
# the job's context. `ls /var/lib/sss/db` is Permission denied everywhere
# because it is 0700 root -- and the directory exists on GPU8 too, which
# only means sssd is installed there, not that it is used. Neither tells you
# anything; the nsswitch line tells you everything.
#
# 8 CPUS. --cpus-per-task is a SCHEDULING FILTER, not an allocation: under
# --exclusive the job gets the whole node whatever this number says, and
# LP_NUM_THREADS reads SLURM_CPUS_ON_NODE -- the CPUs actually allocated --
# so lowering the filter takes no thread away from anything.
#
# What it does take away is nodes that cannot spare that many cores right
# now. Measured against one `sinfo -p general` snapshot, 2026-12-02:
#
#     32 cores   4 of 14 nodes had enough idle   (= these nodes' full size)
#     16 cores  10 of 14
#      8 cores  12 of 14
#
# 32 was the worst possible number: exactly the 1080 Ti nodes' core count,
# so it demanded a completely empty node before --exclusive even asked for
# one. 8 picks up GPU44 and GPU45, which were sitting with 10 and 15 cores
# free and could take an 8-core job and not a 16-core one.
#
# On the vgl path the cores feed feature extraction, not rendering, so
# halving them slows the extraction and leaves the render untouched. That
# is the intended trade: a slower job that starts today beats a faster one
# that starts on Friday.
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=chamilton4@usf.edu
#
# Any GPU except the compute-only ones, matching the collection job. A card
# with no display engine (A100, H100, L40S) cannot provide GLX, so rendering
# drops to llvmpipe at 15-158 ms per step against 2.1 ms. The exclusion is
# the guard; the pixel std below is how a bad render is actually caught.
#
# 24 h is a guess for one arena of ~30k positions x 8 headings under software
# rendering; the Mac took ~2 h with a real GPU. Collection is resumable --
# an arena whose .h5 already exists is skipped -- so a timeout costs only the
# arena in flight.
# --------------------------------------------------------------------------

set -euo pipefail

MAZE="${1:-circ_lm8_r3}"
shift || true
# Anything further is passed straight to Webots, so a flag can be tested
# without editing this script:
#   sbatch slurm/render_check.sh circ_lm8_r3 --no-rendering
WEBOTS_EXTRA=("$@")
# Tags the output files and the mail subject so two configurations can be
# compared rather than overwriting one another.
RUN_TAG="${RUN_TAG:-$(printf '%s' "${WEBOTS_EXTRA[*]:-baseline}" | tr -cd '[:alnum:]')}"

REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"
mkdir -p slurm/logs data_cache/render_check

SINGULARITY=/apps/singularity/bin/singularity

# shellcheck disable=SC1091
source "$REPO_DIR/slurm/_webots_env.sh"
# Names the .sif from container/image.env, the same file
# container/pull.sh reads. WEBOTS_SIF still overrides it.
resolve_sif
resolve_python
container_binds || exit 1
# 1280x1024, the size hardware GL has actually been verified at. The 320x240
# screen was worth 2.4x under llvmpipe on the slow CPU nodes and nothing on
# the GPU path, and was never tested with hardware GL -- it was briefly
# blamed for a GLX failure that turned out to be a display-number collision.
# Set XVFB_SCREEN explicitly to override the software-path default.
XVFB_SCREEN="${XVFB_SCREEN:-320x240x24}"
echo "xvfb screen: $XVFB_SCREEN"
# Webots binds a control port, default 1234, and several of these land on the
# same node. It auto-increments on a clash, but that is a race between
# concurrent starts rather than a fix, so give each job its own.
WEBOTS_PORT=$(( 10000 + (${SLURM_JOB_ID:-0} % 20000) ))
# `xvfb-run -a` probes for a free display and races when several jobs start
# together on one node: two can pick the same number, and the loser fails
# with "BadValue (integer parameter out of range)" from GLX, which reads as a
# driver fault rather than a collision. Job ids are unique, so derive the
# display from one instead of probing.
XVFB_DISPLAY=$(( 100 + (${SLURM_JOB_ID:-0} % 400) ))
echo "webots port: $WEBOTS_PORT   xvfb display: :$XVFB_DISPLAY"

# Which renderer this job asks for. Software by default -- see
# render_mode() in _webots_env.sh for what each one does and for
# why switching invalidates comparisons across the change.
render_mode || exit 1
# Which card this job was given, for the record. This cannot fail the job
# and cannot change a setting: it is one line in a log, not a check.
echo "GPU     : $(nvidia-smi -L 2>/dev/null | head -1 || echo 'none reported')"
WORLD="$REPO_DIR/simulation/worlds/render_check.wbt"

[[ -f "$SIF"   ]] || { echo "ERROR: image not found: $SIF" >&2; exit 1; }
[[ -f "$WORLD" ]] || { echo "ERROR: world not found: $WORLD" >&2; exit 1; }

# This job exists to put a picture in front of you, so a run that cannot
# deliver one has no product. reporting.send_email never raises -- by design,
# so a mail failure cannot invalidate a collection run's data -- which means
# without this check an unset EMAIL_TO surfaces only as one line near the end
# of the log, after the GPU time is already spent.
if [[ -z "${EMAIL_TO:-}" && "${ALLOW_NO_EMAIL:-0}" != "1" ]]; then
    {
        echo "ERROR: EMAIL_TO is not set, so the captured images would be written"
        echo "       to data_cache/render_check/ and never sent anywhere."
        echo
        echo "  Set it for this job:   EMAIL_TO=you@usf.edu sbatch slurm/render_check.sh"
        echo "  Or once, in ~/.bashrc: export EMAIL_TO=you@usf.edu EMAIL_FROM=you@usf.edu"
        echo "                         export EMAIL_SMTP=smtp.usf.edu EMAIL_SMTP_PORT=587"
        echo
        echo "  To write the files without sending: ALLOW_NO_EMAIL=1 sbatch slurm/render_check.sh"
    } >&2
    exit 1
fi

echo "===================================================================="
echo "Job     : ${SLURM_JOB_ID:-local}   node $(hostname)"
echo "Maze    : ${MAZE}"
echo "Webots  : extra flags [${WEBOTS_EXTRA[*]:-none}]   run tag '${RUN_TAG}'"
echo "Email   : ${EMAIL_TO:-(unset - ALLOW_NO_EMAIL, files written only)}"
echo "Image   : $SIF"
# Recorded because it is provenance, not configuration: a dataset
# collected under one renderer is not comparable with one collected
# under the other, and the job log is the only place that says which.
echo "Render  : ${REALM_RENDER}${VGL[0]:+   (${VGL[*]})}"
# What the policy network runs on, which is a SEPARATE question from what
# draws -- see gpu_args() in _webots_env.sh. "driver" says whether --nv was
# passed at all, because torch seeing no card while REALM_DEVICE=cuda is the
# exact failure this pair of lines exists to make visible.
echo "Device  : ${REALM_DEVICE:-cpu}   driver ${GPU_ARGS[0]:-not bound}"
echo "Python  : $PYTHON_BIN"
echo "Binds   : ${BINDS[*]+${BINDS[*]}}${BINDS[0]:-(none needed - auto-mounted)}"
echo "Started : $(date -Is)"
echo "Git     : $(git rev-parse --short HEAD 2>/dev/null || echo 'no git')"
echo "===================================================================="

preflight || { echo 'PREFLIGHT FAILED - not launching Webots' >&2; exit 1; }
write_runtime_ini

# --- run ------------------------------------------------------------------
# llvmpipe caps its own worker count (32 in recent Mesa), and without this it
# picks a number we never see. Setting it explicitly makes the thread count a
# measured variable rather than an assumption -- and shows in the log whether
# a larger allocation is actually being used for rasterisation.
# Xvfb's default screen is 1280x1024 -- 1.3 million pixels, 26x the camera's
# 224x224. If Webots renders its main 3D view at screen size then that view,
# not the camera, is the bulk of every step under llvmpipe. Shrinking the
# virtual screen costs nothing and is one of two ways to find out; passing
# --no-rendering to Webots is the other.
export LP_NUM_THREADS="${LP_NUM_THREADS:-${SLURM_CPUS_ON_NODE:-${SLURM_CPUS_PER_TASK:-8}}}"
export PYTHONUNBUFFERED=1
echo "llvmpipe threads: $LP_NUM_THREADS (of ${SLURM_CPUS_ON_NODE:-?} CPUs allocated on this node)"
export REALM_MAZE="$MAZE"
export REALM_RUN_TAG="$RUN_TAG"

# Webots does not exit when a controller dies -- it keeps the simulation
# running, so a crashed controller would sit here until the walltime expires.
# Cap it: the controllers call simulationQuit(0) on success, so hitting this
# timeout always means something went wrong, and the log above says what.
WEBOTS_TIMEOUT="${WEBOTS_TIMEOUT:-900}"

set +e
timeout --signal=TERM --kill-after=60 "$WEBOTS_TIMEOUT" \
"$SINGULARITY" exec "${BINDS[@]+"${BINDS[@]}"}" "${GPU_ARGS[@]+"${GPU_ARGS[@]}"}" \
    --env REALM_MAZE="$MAZE" --env REALM_RUN_TAG="$RUN_TAG" \
    --env REALM_TIMED_N="${REALM_TIMED_N:-20}" \
    --env EMAIL_TO="${EMAIL_TO:-}" --env EMAIL_FROM="${EMAIL_FROM:-}" \
    --env EMAIL_SMTP="${EMAIL_SMTP:-}" --env EMAIL_SMTP_PORT="${EMAIL_SMTP_PORT:-}" \
    --env EMAIL_SMTP_USER="${EMAIL_SMTP_USER:-}" --env EMAIL_SMTP_PASS="${EMAIL_SMTP_PASS:-}" \
    --env LP_NUM_THREADS="$LP_NUM_THREADS" \
    "$SIF" \
    xvfb-run -n "$XVFB_DISPLAY" -s "-screen 0 $XVFB_SCREEN" \
    "${VGL[@]+"${VGL[@]}"}" webots --batch --stdout --stderr --mode=fast --minimize --port="$WEBOTS_PORT" \
        "${WEBOTS_EXTRA[@]+"${WEBOTS_EXTRA[@]}"}" "$WORLD"
STATUS=$?
set -e
[[ ${STATUS} -eq 124 ]] && echo "TIMED OUT after ${WEBOTS_TIMEOUT}s -- Webots does not quit on a controller crash; check for a traceback above."

echo "Finished : $(date -Is)  (exit ${STATUS})"

echo "--- files produced ---"
ls -lh data_cache/render_check/ || echo "(nothing written - check the log above)"

exit ${STATUS}
