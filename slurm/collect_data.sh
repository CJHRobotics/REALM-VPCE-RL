#!/bin/bash
#
# Webots data collection on GAIVI, headless, inside the Singularity image.
#
# Renders the POV images for one or more arenas and writes the feature
# datasets to data/vpce/collect_data/. This is the job the container was
# built for: no display, no GPU, Mesa llvmpipe behind Xvfb.
#
# Usage:
#   sbatch slurm/collect_data.sh                          # the maze_files list in the controller
#   sbatch slurm/collect_data.sh circ_lm8_r6                 # one arena
#   sbatch slurm/collect_data.sh circ_lm8_r3,corr_lm8_l10w2 # several, serially
#   bash slurm/collect_data.sh --submit                      # one job per arena in SUBMIT_MAZES
#   bash slurm/collect_data.sh --submit circ_lm0_r3,circ_lm0_r6  # one job per arena listed
#
# One arena per job is the better pattern: they are independent, they queue
# in parallel, and a single serial session over four arenas is four times the
# walltime for no benefit. --submit does that fan-out for you.
#
# ------------------------------------------------------------- SLURM header
#SBATCH --job-name=collect
#SBATCH --partition=general
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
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
# ONE CARD: the GTX 1080 Ti nodes, asked for positively with
# --gres=gpu:1080Ti:1 (GPU3, GPU4, GPU6, GPU8, GPU9, GPU22 today). See
# REALM_CARD_MATCH in slurm/_webots_env.sh for the reasoning; preflight()
# prints the card the job actually got.
#
# This replaced `--gres=gpu:1` plus an --exclude list of the compute-only
# cards. That list had to be edited every time the cluster gained a card and
# silently admitted the job until it was, and its stated reason -- Webots
# renders through GLX and a card with no display engine cannot provide it --
# stopped being the operative one when the renderer went to software: since
# then EVERY card rendered through llvmpipe, so the list was excluding the
# A100s for a property nothing used while leaving the slow nodes in.
#
# The display-engine measurement is still true and still worth keeping: on an
# A100 nvidia-smi lists the device, glxinfo reports "Vendor: Mesa", libglvnd
# finds no usable NVIDIA GLX, and rendering drops to llvmpipe at 15-158 ms
# per step against 2.1 ms. Confirmed working: 1080 Ti, A40. Confirmed broken:
# A100. It is why hardware GLX cannot be the generalised path -- see
# container/README.md -- and no longer why these nodes are chosen.
#
# Verify the list against the cluster before trusting it:
#   sinfo -o "%N %G" | sort -u
#
# vgl ON THE CARD BY DEFAULT since 2026-12-02 -- the single default lives
# at the top of slurm/_webots_env.sh. REALM_RENDER=software restores the
# old path. Measured per position on circ_lm8_r3 (perf_probe), which is
# the whole reason the default moved:
#
#   32-core node, llvmpipe    1154 ms    9.7 h per arena
#   64-core node, llvmpipe     288 ms    2.4 h per arena
#   32-core node, GPU           22 ms    0.2 h per arena
#
# 75x on the same node class, and faster than the Mac that produced the
# original datasets. This contradicts the reasoning in container/README.md,
# which argued a bound GPU would go unused because Webots renders through
# GLX and Xvfb is a software X server. Empirically it does get used; the
# reasoning was wrong and the note has been corrected.
#
# Because the GPU makes node choice irrelevant, the request drops back to 16
# CPUs and any GPU. Do not pin a GPU type: per the slurm README that queues
# behind the named nodes for no gain here, since a 224x224 render asks
# almost nothing of the card.
#
# The --gres type is the guard; there is no renderer check, after one
# 12-minute arena silently become a ten-hour one.
#
# MEMORY: 64G, RAISED FROM 32G FOR THE r = 15 ARENAS.
#
# PovDataset holds the whole dataset in RAM -- add_observation appends each
# field to a plain Python list -- and save_dataset then calls np.array() on
# each list while the list is still alive, so the peak is everything held
# live PLUS a contiguous copy of the widest field.
#
# 7,364 float32 per heading row, 8 headings per position:
#
#   arena                 positions      rows     live     peak
#   circ_lm8_* / corr_*      30,100   241,000   6.6 GB    10 GB
#   circ_lm10_r10_o20        30,162   241,296   6.6 GB    10 GB
#   circ_lm10_r15_o10        76,309   610,472  18.5 GB    28 GB
#   circ_lm10_r15_o10_tex    76,309   610,472  18.5 GB    28 GB
#   circ_lm10_r15_o20        74,121   592,968  18.0 GB    27 GB
#   circ_lm10_r15_o20_tex    74,121   592,968  18.0 GB    27 GB
#
# The r = 15 arenas are collected at the SAME samples per square metre as
# the r = 10 arena, over 2.5x the floor, so they are ~2.5x the rows. 64G
# leaves room for Webots, Xvfb and the image batch on top; 32G would not.
# The o20 arenas are slightly smaller than the o10 ones for the obvious
# reason: ten more obstacles take ten more keep-outs of floor out of the
# grid.
#
# These were briefly collected at 1.5x that density -- 114,493 positions,
# 42 GB peak here and 123 GB in the agglomeration, which no 128 GB node
# could hold. See the note at DENSITY_X in make_rl_env_r15.py before
# raising it again: the fit's working set goes as N^2, so a grid this job
# can afford is not necessarily one the fit can.
# It must stay well under 128G: that is the physical RAM of the 1080 Ti
# nodes, SLURM offers slightly less than physical, and a request at or above
# it can never be satisfied -- see the node table in slurm/README.md.
#
# WALLTIME at 76,309 positions (the largest of the four), from the
# per-position figures above:
#
#   32-core node, GPU           0.5 h   <- the normal path
#   64-core node, llvmpipe      6.1 h
#   32-core node, llvmpipe     24.5 h   <- EXCEEDS the 24 h wall
#
# Software rendering used to fit an arena in 9.7 h and no longer does. If
# preflight() reports llvmpipe on a 32-core node, kill the job rather than
# letting it time out: resumability is per arena, not within one --
# collect_data writes the .h5 only at the end -- so a timeout loses that
# arena's whole run.
# --------------------------------------------------------------------------

set -euo pipefail

# --------------------------------------------------------------- submit mode
# Run with bash on the login node, not with sbatch: it only calls sbatch, once
# per arena, with the flags collections have always been submitted with:
#   --exclusive     the job gets the whole node, with no other jobs beside it
#   REALM_FORCE=1   recollect, OVERWRITING any dataset that already exists
# STRICT_GPU used to be the third. It is gone with the renderer probe it
# gated, which caused more software rendering than it ever reported.
# REALM_FORCE is fixed here: --export names it, so a value set in the
# calling shell does not override it. With no list it submits SUBMIT_MAZES.
# Other sbatch options go through the environment, since sbatch reads SBATCH_*
# itself:
#   SBATCH_PARTITION=Quick bash slurm/collect_data.sh --submit
#
# SUBMIT_MAZES is the re-collection set for the wall-appearance fix: the four
# box arenas, whose walls were rendering as the wall PROTO's black marble
# instead of the flat black the circular arenas use, and the four discs they
# are compared against, so every dataset in the pair comes from one build of
# the simulator. REALM_FORCE=1 above is what lets them overwrite.
SUBMIT_MAZES=circ_lm8_r3,circ_lm8_r6,circ_lm0_r3,circ_lm0_r6,corr_lm8_l10w2,corr_lm0_l10w2,corr_lm8_l10w10,corr_lm0_l10w10
if [[ "${1:-}" == "--submit" ]]; then
    # sbatch records the working directory as SLURM_SUBMIT_DIR, which the
    # job uses as the repo, so submit from the repo root wherever this is run.
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
    mkdir -p slurm/logs
    list="${2:-$SUBMIT_MAZES}"
    for maze in ${list//,/ }; do
        sbatch --exclusive --export=ALL,REALM_FORCE=1 \
            --job-name="collect-$maze" slurm/collect_data.sh "$maze"
    done
    exit 0
fi

MAZES="${1:-}"
shift || true
# Anything further goes straight to Webots, the same as render_check.sh and
# train_rl.sh already do. That is how a flag gets tested on the real job
# rather than argued about:
#
#   sbatch slurm/collect_data.sh circ_lm10_r10_o20 --no-rendering
#
# --no-rendering skips Webots' own 3D view, which is a separate render from
# the camera's and 26x its pixel count at the default Xvfb screen. It does
# NOT skip the camera, and must not: eight camera frames per position are
# the dataset. Confirm that on the arena with render_check.sh before
# trusting it for a collection -- a flag that returns blank frames writes a
# dataset of exactly the right shape whose features are identical
# everywhere, and nothing downstream notices.
WEBOTS_EXTRA=("$@")

REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"
mkdir -p slurm/logs data/vpce/collect_data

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
WORLD="$REPO_DIR/simulation/worlds/collect_data.wbt"

[[ -f "$SIF"   ]] || { echo "ERROR: image not found: $SIF" >&2; exit 1; }
[[ -f "$WORLD" ]] || { echo "ERROR: world not found: $WORLD" >&2; exit 1; }

echo "===================================================================="
echo "Job     : ${SLURM_JOB_ID:-local}   node $(hostname)"
echo "Mazes   : ${MAZES:-(controller default)}"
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
T_START=$(date +%s)
# Recorded because it is provenance, not configuration: a dataset collected
# under a rendering flag is not interchangeable with one collected without
# it, and the job log is the only place that would say so.
echo "Webots  : extra flags [${WEBOTS_EXTRA[*]:-none}]"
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
[[ -n "$MAZES" ]] && export REALM_MAZES="$MAZES"

# Webots does not exit when a controller dies -- it keeps the simulation
# running, so a crashed controller would sit here until the walltime expires.
# Cap it: the controllers call simulationQuit(0) on success, so hitting this
# timeout always means something went wrong, and the log above says what.
WEBOTS_TIMEOUT="${WEBOTS_TIMEOUT:-84000}"

set +e
timeout --signal=TERM --kill-after=60 "$WEBOTS_TIMEOUT" \
"$SINGULARITY" exec "${BINDS[@]+"${BINDS[@]}"}" "${GPU_ARGS[@]+"${GPU_ARGS[@]}"}" --env REALM_ARENA_DIR="${REALM_ARENA_DIR:-}" --env REALM_MAZES="${REALM_MAZES:-}" --env LP_NUM_THREADS="$LP_NUM_THREADS" \
    "$SIF" \
    xvfb-run -n "$XVFB_DISPLAY" -s "-screen 0 $XVFB_SCREEN" \
    "${VGL[@]+"${VGL[@]}"}" webots --batch --stdout --stderr --mode=fast --minimize --port="$WEBOTS_PORT" \
        "${WEBOTS_EXTRA[@]+"${WEBOTS_EXTRA[@]}"}" "$WORLD"
STATUS=$?
set -e
[[ ${STATUS} -eq 124 ]] && echo "TIMED OUT after ${WEBOTS_TIMEOUT}s -- Webots does not quit on a controller crash; check for a traceback above."

echo "Finished : $(date -Is)  (exit ${STATUS})"
ls -lh data/vpce/collect_data/ || true

# Report what was actually collected, by mail. SLURM's own --mail-type=END
# says the job finished; it does not say whether the datasets are usable.
# This reports arena geometry, sample counts, feature blocks, and the
# blank-frame verdict -- the failure that otherwise stays silent, since a
# headless renderer returning blank frames writes a dataset of exactly the
# right shape that nothing downstream would question.
ELAPSED=$(( $(date +%s) - T_START ))

# Which arenas to report on: the explicit list if one was given, otherwise
# whatever datasets this run actually wrote or refreshed.
if [[ -n "$MAZES" ]]; then
    MAZE_LIST="${MAZES//,/ }"
else
    MAZE_LIST=$(find data/vpce/collect_data -name '*.h5' -newermt "@$T_START" \
        -exec basename {} .h5 \; | tr '\n' ' ')
fi

if [[ -n "${MAZE_LIST// /}" ]]; then
    # shellcheck disable=SC2086
    "$SINGULARITY" exec "${BINDS[@]+"${BINDS[@]}"}" \
        --env EMAIL_TO="${EMAIL_TO:-}" --env EMAIL_FROM="${EMAIL_FROM:-}" \
        --env EMAIL_SMTP="${EMAIL_SMTP:-}" --env EMAIL_SMTP_PORT="${EMAIL_SMTP_PORT:-}" \
        --env EMAIL_SMTP_USER="${EMAIL_SMTP_USER:-}" --env EMAIL_SMTP_PASS="${EMAIL_SMTP_PASS:-}" \
        --env SLURM_JOB_ID="${SLURM_JOB_ID:-}" --env SLURMD_NODENAME="${SLURMD_NODENAME:-}" \
        "$SIF" "$PYTHON_BIN" \
        slurm/report_collection.py $MAZE_LIST --elapsed "$ELAPSED" \
        || { echo "REPORT FLAGGED A PROBLEM - see above"; exit 1; }
else
    echo "no datasets written or updated by this run"
fi

exit ${STATUS}
