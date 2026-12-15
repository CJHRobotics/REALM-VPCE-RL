#!/bin/bash
#
# Train a navigation agent on the VPCE representation, in Webots, on GAIVI.
#
# Proof of concept: does an agent converge when all it can see is the place
# cells? Collect, then fit the fields, then this.
#
#   sbatch slurm/collect_data.sh    circ_lm8_r10
#   sbatch slurm/fit_place_fields.sh circ_lm8_r10
#   sbatch slurm/train_rl.sh         circ_lm8_r10
#
# Usage:
#   sbatch slurm/train_rl.sh                        # circ_lm8_r10, PPO
#   sbatch slurm/train_rl.sh circ_lm8_r10
#   REALM_TIMESTEPS=200000 sbatch slurm/train_rl.sh circ_lm8_r10
#   REALM_ALGO=PPO REALM_SEED=1 sbatch slurm/train_rl.sh circ_lm8_r10
#   REALM_MAX_EPISODES=3000 sbatch slurm/train_rl.sh circ_lm8_r10
#   REALM_ALPHA=0.20 sbatch slurm/train_rl.sh circ_lm10_r10_o10_tex
#
# REALM_ALPHA is the field boundary the encoder enforces: a cell is silent
# where its response is below that fraction of its own peak, which is the
# standard RBF place cell, silent outside a radius and Gaussian inside it.
# 0, the default, is no clip and is what every run before 2026-12-15 did.
# The tag picks up _a20, so a clipped run does not overwrite the unclipped
# one it is there to be compared against.
#
# It needs a per-cell peak in the ensemble. Libraries fitted before the
# change do not carry one; add it without a refit, once per library:
#
#   sbatch slurm/ensemble_peaks.sh circ_lm10_r10_o10_tex
#   sbatch --exclusive slurm/train_rl.sh circ_lm8_r10   # when a run came back slow
#
# LEAVE REALM_DEVICE ALONE for this job. It defaults to cpu, which passes no
# gpu arguments to singularity at all, and that is the configuration the
# 2026-11-24 run converged under. REALM_DEVICE=cuda moves a policy network
# that is 0.15 ms of a ~118 ms step onto a card; it is harmless to rendering
# and useless to the run.
#
# What DOES decide the run's speed is the node, because llvmpipe rasterises
# on the CPU: 158 ms a frame on the Xeon E5-2620 v4 machines, 15 ms on EPYC,
# 24 s under contention. --exclusive removes the contention. Getting the
# rendering onto the card removes the rest, and
# `bash slurm/gl_probe.sh --survey` asks every card type whether it can.
#   bash slurm/train_rl.sh --submit circ_lm8_r10   # DQN and PPO x 3 seeds
#
# WHEN A RUN STOPS. Every episode is scored by its EXTRA-STEP RATIO,
#
#     ESR = (steps taken - optimal steps) / optimal steps
#
# where the optimum is A* over the agent's own eight bearings and 0.5 m
# step, from that episode's own start, computed at startup. 0 means the
# agent matched the best route available to it; negative is possible,
# since A* respects a body buffer the policy does not know about.
#
# Training stops as CONVERGED when, over the last REALM_ESR_WINDOW episodes
# (100), every start has at least REALM_MIN_PER_START episodes (10) and
# every start's MEAN ESR is below REALM_ESR_THRESHOLD (1.0) -- routes
# averaging at most twice the optimum. Per start, not
# pooled: a pooled mean is exactly the statistic that lets three good starts
# carry a bad one, which is the failure this rule was written for -- a run
# declared converged with one start taking 148 actions against an optimum
# of 10. It then verifies greedily, one deterministic rollout per start,
# and accepts only if every start clears the same bar there too.
#
# Training stops as EPISODE BUDGET EXHAUSTED at REALM_MAX_EPISODES (1000).
# Episodes, not steps: it is the number of ATTEMPTS the agent gets, which
# is what a learning-speed comparison is about, and unlike a step budget it
# does not quietly shrink as the agent improves.
#
# There is NO success threshold and no give-up floor. A timeout runs the
# full episode cap, so its ESR is (200 - optimal)/optimal -- about 19 at a
# 10-step optimum -- and failure is already inside the metric at a rate no
# window of failures can average away. The step ceiling is a backstop
# against a pathological run choosing its own walltime, nothing more.
#
# WHAT THE LOG SAYS WHILE IT RUNS. A line every REALM_LOG_EVERY episodes
# (10) with the episodes used against the budget, the pooled window mean
# ESR and the worst start's, the trailing success rate, episode length and
# reward, and an eta for exhausting the episode budget at the recent rate.
# Every REALM_ESR_WINDOW episodes it adds the per-start breakdown and the
# optimiser diagnostics. So `cat`ing this file says how far along the run
# is and how close it is to its own stopping rule.
#
# SB3's own table is off (REALM_SB3_VERBOSE=1 brings it back). It printed
# twenty-two rows per iteration, most of them hyperparameters that
# agents.py sets and config.json records, and it did not contain either of
# the two numbers that end the run.
#
# Either way the run then draws final_paths.png -- the routes the policy
# actually takes. A failure has a shape, so that figure is drawn whether
# the run converged or not.
#
# Everything is configured through the environment; the controller reads it
# and echoes it. See simulation/controllers/rl_agent/rl_agent.py.
#
# THE SIMULATOR IS IN THE LOOP. Every environment step captures eight camera
# frames at the robot's position, extracts the descriptors and encodes them
# through the ensemble. Nothing is read from the collected grid -- that
# dataset fitted the fields and has no part in training. This is the
# expensive way round and it is the intended one: the agent is being tested
# on what it can see, not on a lookup table.
#
# ------------------------------------------------------------- SLURM header
#SBATCH --job-name=trainrl
#SBATCH --partition=general
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#
# 32, up from 16, to match collection -- which is the job on this cluster
# that renders reliably. Software rendering is the entire cost of a step and
# llvmpipe is thread-scaled and memory-bandwidth-bound, so the allocation is
# not a detail.
#
# It is not the whole story either. Job 637610 on GPU4 ran at 24 SECONDS per
# environment step against 0.10 s for the same arena two days earlier: 234x,
# on identical code and an identical render path. That is not a node class
# -- container/README.md measures a 10x spread between the slow and fast
# nodes -- it is contention, from whatever else was on GPU4 at the time.
#
# TWO WEBOTS JOBS ON ONE NODE INTERFERE, and --gres=gpu:1080Ti:1 does not
# keep them apart: the 1080 Ti nodes carry FOUR cards in 32 cores (GPU22
# carries eight in 40), so four of these fit on one node by GRES alone.
#
# Two separate symptoms, and they are not the same problem.
#
#   SLOW. Job 637610 on GPU4 ran at 24 SECONDS per environment step against
#   0.10 s for the same arena two days earlier: 234x, on identical code and
#   an identical render path. That is not a node class --
#   container/README.md measures a 10x spread between the slow and fast
#   nodes -- it is contention from whatever else was on GPU4.
#
#   CRASHED. Training completes, and the job then dies in the final-paths
#   phase when the OTHER Webots job on the node finishes. Unresolved as of
#   2026-12-15.
#
#   What is known without a log. rl_agent.py wraps that whole phase -- the
#   deterministic rollouts, the path figure and the learning curve -- in
#   `except Exception`, and a caught error prints a WARNING and still
#   writes result.json. A job that DIES there therefore did not raise, it
#   took a signal or was killed, which rules out the ordinary suspects: a
#   corrupt shared matplotlib font cache under the auto-mounted $HOME, a
#   half-written file, a bad path. What is left is a native fault in the
#   GL or Qt stack, Webots quitting and taking the controller with it
#   (quit_on_crash), or the cgroup OOM killer.
#
#   The log tells them apart. A Python traceback means none of the above
#   and the except was bypassed; `Killed` or exit 137 is OOM against
#   --mem; a bare exit whose last line is Webots' own means the simulator
#   went first; `TIMED OUT` is the WEBOTS_TIMEOUT path and not a crash at
#   all. Capture both %x-%j.out and .err from the job that died AND from
#   the one that finished just before it -- the pair is the evidence,
#   since the claim is about one ending while the other was running.
#
# `sbatch --exclusive slurm/train_rl.sh ...` is the answer for both, and it
# is deliberately NOT the default: it reserves the whole node, which keeps
# off unrelated jobs that were never the problem. SLURM has no narrower
# node-level guard -- there is no way to say "no second job of this kind
# here" without an admin-defined gres or license -- so the choice is the
# whole node or nothing, and nothing is the default.
#SBATCH --mem=32G
#SBATCH --gres=gpu:1080Ti:1
#
# GPU9 AND GPU22 WERE EXCLUDED HERE UNTIL 2026-12-15, when the line was
# lifted on the report that both resolve this account again, putting the
# 1080 Ti pool back to six nodes. The re-check is at the end of this note.
# They could not: singularity calls getpwuid() and stopped with "unknown
# userid 2281533" before loading anything, so no container ran there at all,
# measured 2026-11-30 with every section of gl_probe.sh failing on both
# (jobs 650497, 650498) while GPU3, GPU4, GPU6 and GPU8 ran the same .sif
# from the same NFS path.
#
# The cause was nsswitch drift between nodes, not Kerberos, not AD and
# nothing to do with this repo (jobs 652406, 652408):
#
#     GPU8   passwd: files slurm         <- resolves
#     GPU9   passwd: files sss systemd   <- did not
#
# The working nodes read the user out of the job credential slurmd is
# already holding and never ask AD. GPU9 and GPU22 were left on the stock
# SSSD path with SSSD not answering, so SLURM delivered the right uid, gid
# and supplementary groups and only the mapping to names was missing.
#
# WHY A CHEAP FAILURE WAS WORTH AN EXCLUSION, which is the part to remember
# if this returns. check_account() in preflight() catches it on the host
# before singularity is invoked and exits naming the node, so landing on a
# broken node cost a resubmit and not a walltime. But broken nodes are idle
# nodes, and an idle node is the one the scheduler reaches for first, so it
# was not an occasional failure: it was every submission, and it reliably
# killed the job you wanted running.
#
# check_account() stays and is the guard either way. To re-check a node:
#
#     for N in GPU8 GPU9; do echo "=== $N ==="; srun --nodelist=$N \
#       --gres=gpu:1080Ti:1 --time=00:02:00 bash -c \
#       'id; getent passwd "$(id -u)" || echo FAILS; \
#        grep -E "^(passwd|group):" /etc/nsswitch.conf'; done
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
# ONE CARD: --gres=gpu:1080Ti:1, the six 1080 Ti nodes. fit_place_fields.sh
# deliberately does NOT do this -- it is matrix arithmetic and wants the
# compute-only cards -- but every job with Webots in it asks for this one
# type now, so a sweep's timings are comparable across its arms by
# construction instead of by luck in what the queue handed over.
#
# It replaced `--gres=gpu:1` with an --exclude list of the compute-only
# cards, whose stated reason was that "this one renders through GLX". It
# does not; it renders in software, and has since the renderer changed. So
# the list was keeping the job off the A100s for a property nothing used,
# while leaving the slow Xeon nodes -- the ones that actually cost 10x -- in
# play. See REALM_CARD_MATCH in slurm/_webots_env.sh.
#
# There is still no pre-flight renderer check, and that is separate: the one
# there used to be caused more software rendering than it ever reported.
# preflight() prints the card and warns if it is not a 1080 Ti; it cannot
# stop the job.
#
# Time. Per step: 8 renders, 8 HOG extractions, a teleport and the sensor
# steps around it. Call it 50-100 ms with hardware GL, so 100k steps is
# roughly 1.5-3 h. 24 h leaves room for a longer budget or a slower node. A
# run killed by the walltime still leaves everything: the Monitor CSV is
# flushed per episode, so the learning curve up to the kill survives, and
# that is the measurement.
# --------------------------------------------------------------------------

set -euo pipefail

# --------------------------------------------------------------- submit mode
# Run with bash on the login node, not sbatch: it only calls sbatch, once per
# (algorithm, seed). One job per combination rather than a loop inside one
# job, because they are independent and queue in parallel -- and because a
# single job that dies takes every condition with it.
#
#   bash slurm/train_rl.sh --submit                       # DQN and PPO x 3 seeds
#   bash slurm/train_rl.sh --submit circ_lm8_r10
#   ALGOS=DQN SEEDS=0,1,2,3,4 bash slurm/train_rl.sh --submit circ_lm8_r10
#
# Seeds are not optional for a comparison. Learning time varies run to run
# by more than many of the effects being measured, so a single seed per
# algorithm cannot distinguish "PPO is slower" from "that PPO run was
# unlucky". Three is a floor, five is better.
if [[ "${1:-}" == "--submit" ]]; then
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
    mkdir -p slurm/logs
    SUB_ARENA="${2:-circ_lm8_r10}"
    ALGO_LIST="${ALGOS:-DQN,PPO}"; ALGO_LIST="${ALGO_LIST//,/ }"
    SEED_LIST="${SEEDS:-0,1,2}";   SEED_LIST="${SEED_LIST//,/ }"
    n=0
    for algo in $ALGO_LIST; do
        # tr rather than ${algo,,}: lowercase expansion is bash 4, and macOS
        # ships 3.2, so the dry run on a laptop would silently differ.
        lower="$(echo "$algo" | tr 'A-Z' 'a-z')"
        for seed in $SEED_LIST; do
            # REALM_RUN_TAG set here wins over the one the job builds, so
            # the clip has to be spelled out or a swept alpha would write
            # over the unclipped runs. The renderer is deliberately not in
            # it: these tags predate the _vgl suffix and renaming them
            # would orphan the comparisons already on disk.
            tag="${SUB_ARENA}_${lower}_s${seed}"
            if awk -v a="${REALM_ALPHA:-0}" 'BEGIN { exit !(a + 0 > 0) }'; then
                tag="${tag}_a$(awk -v a="${REALM_ALPHA}" 'BEGIN { printf "%02d", a * 100 + 0.5 }')"
                [[ "${REALM_CLIP:-hard}" == "soft" ]] && tag="${tag}_soft"
            fi
            sbatch --job-name="trainrl-${lower}-s${seed}" \
                --export=ALL,REALM_ALGO="$algo",REALM_SEED="$seed",REALM_RUN_TAG="$tag" \
                slurm/train_rl.sh "$SUB_ARENA"
            n=$((n + 1))
        done
    done
    echo
    echo "$n job(s) submitted for $SUB_ARENA: [$ALGO_LIST] x [$SEED_LIST]"
    echo "When they finish, compare them with:"
    echo "  python3 analysis/compare_runs.py --by algo"
    exit 0
fi

ARENA="${1:-circ_lm8_r10}"
shift || true
WEBOTS_EXTRA=("$@")

REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"
mkdir -p slurm/logs data/vpce/rl_runs

SINGULARITY=/apps/singularity/bin/singularity

# shellcheck disable=SC1091
source "$REPO_DIR/slurm/_webots_env.sh"
# Names the .sif from container/image.env, the same file
# container/pull.sh reads. WEBOTS_SIF still overrides it.
resolve_sif
resolve_python
container_binds || exit 1

export REALM_MAZE="$ARENA"
ENSEMBLE="${REALM_ENSEMBLE:-data/vpce/place_fields/${ARENA}_visual.h5}"
export REALM_ENSEMBLE="$ENSEMBLE"
# THE RENDERER IS IN THE DEFAULT TAG, and it has to be. The output directory
# is data/vpce/rl_runs/<tag>/ and it is REUSED: model.zip, monitor.csv,
# result.json and the figures are all overwritten by the next run under the
# same tag. So without this, the first `REALM_RENDER=vgl sbatch
# slurm/train_rl.sh circ_lm8_r10` would have written over the 2026-11-24
# software run that converged -- the baseline every renderer comparison is
# measured against, and the only copy of it.
#
# The repo's own rule says a dataset collected under one renderer is not
# comparable with one collected under the other. A shared directory is the
# strongest possible way to break that rule, and a NOTE at the top of the
# log was the only thing standing in its way.
#
# `software` adds no suffix, so every tag already on disk keeps its name and
# nothing has to be renamed or re-run.
_RENDER_SUFFIX=''
case "${REALM_RENDER}" in
    software|'') ;;
    *) _RENDER_SUFFIX="_$(printf '%s' "$REALM_RENDER" | tr -cd '[:alnum:]')" ;;
esac
# THE CLIP IS IN THE TAG FOR THE SAME REASON THE RENDERER IS. _a50 for
# REALM_ALPHA=0.5, and _soft on top when REALM_CLIP=soft, so a clipped run
# lands beside the unclipped one it exists to be compared against instead
# of over it. alpha 0 adds nothing, so every tag already on disk keeps its
# name.
#
# rl_agent.py builds the same suffix for the case where the controller is
# run by hand without this script. The two have to agree, and this one
# wins whenever the job comes through here, because REALM_RUN_TAG is
# exported below and the controller takes it as given.
#
# awk, not bash arithmetic: REALM_ALPHA is a fraction and $(( )) is integer
# only, so 0.5 would be a syntax error rather than 50.
_ALPHA_SUFFIX=''
if awk -v a="${REALM_ALPHA:-0}" 'BEGIN { exit !(a + 0 > 0) }'; then
    _ALPHA_SUFFIX="_a$(awk -v a="${REALM_ALPHA}" 'BEGIN { printf "%02d", a * 100 + 0.5 }')"
    [[ "${REALM_CLIP:-hard}" == "soft" ]] && _ALPHA_SUFFIX="${_ALPHA_SUFFIX}_soft"
fi
TAG="${REALM_RUN_TAG:-${ARENA}_$(echo "${REALM_ALGO:-PPO}" | tr 'A-Z' 'a-z')_s${REALM_SEED:-0}${_ALPHA_SUFFIX}${_RENDER_SUFFIX}}"
export REALM_RUN_TAG="$TAG"
OUT_DIR="data/vpce/rl_runs/$TAG"

# Same rule as the other jobs: the figures are how you find out what
# happened, so refuse to start with nowhere to send them.
if [[ -z "${EMAIL_TO:-}" && "${ALLOW_NO_EMAIL:-0}" != "1" ]]; then
    {
        echo "ERROR: EMAIL_TO is not set, so the learning curve would be written"
        echo "       to $OUT_DIR/ and never sent."
        echo
        echo "  For this job:  EMAIL_TO=you@usf.edu sbatch slurm/train_rl.sh $ARENA"
        echo "  Files only:    ALLOW_NO_EMAIL=1 sbatch slurm/train_rl.sh $ARENA"
    } >&2
    exit 1
fi

WORLD="$REPO_DIR/simulation/worlds/rl_agent.wbt"
[[ -f "$SIF"   ]] || { echo "ERROR: image not found: $SIF" >&2; exit 1; }
[[ -f "$WORLD" ]] || { echo "ERROR: world not found: $WORLD" >&2; exit 1; }
if [[ ! -f "$ENSEMBLE" ]]; then
    {
        echo "ERROR: no place-field ensemble at $ENSEMBLE"
        echo "       Build it first:  sbatch slurm/fit_place_fields.sh $ARENA"
    } >&2
    exit 1
fi

XVFB_SCREEN="${XVFB_SCREEN:-320x240x24}"
# Derived from the job id rather than probed: `xvfb-run -a` races when
# several jobs start on one node, and two jobs on the same display fail with
# a GLX BadValue that reads like a driver fault.
WEBOTS_PORT=$(( 10000 + (${SLURM_JOB_ID:-0} % 20000) ))
XVFB_DISPLAY=$(( 100 + (${SLURM_JOB_ID:-0} % 400) ))

# Which renderer this job asks for. Software by default -- see
# render_mode() in _webots_env.sh for what each one does and for
# why switching invalidates comparisons across the change.
render_mode || exit 1
# Which card this job was given, for the record. This cannot fail the job
# and cannot change a setting: it is one line in a log, not a check.
echo "GPU     : $(nvidia-smi -L 2>/dev/null | head -1 || echo 'none reported')"

echo "===================================================================="
echo "Job     : ${SLURM_JOB_ID:-local}   node $(hostname)"
echo "Arena   : $ARENA"
echo "Ensemble: $ENSEMBLE"
echo "Run tag : $TAG   ->  $OUT_DIR"
echo "Algo    : ${REALM_ALGO:-PPO}   seed=${REALM_SEED:-0}"
echo "Stop at : every start under ${REALM_ESR_THRESHOLD:-1.0} extra steps per optimal step,"
echo "          averaged over the last ${REALM_ESR_WINDOW:-100} episodes"
echo "Budget  : ${REALM_MAX_EPISODES:-1000} episodes   (${REALM_TIMESTEPS:-250000} steps as a backstop)"
echo "Logging : a line every ${REALM_LOG_EVERY:-10} episodes, per start every ${REALM_ESR_WINDOW:-100}   (SB3 table: ${REALM_SB3_VERBOSE:-0})"
echo "Teleport: ${REALM_TELEPORT:-1}   shaping=${REALM_SHAPING:-0}   turn=${REALM_TURN:-0}   step=${REALM_STEP_COST:--0.03}"
echo "Clip    : alpha=${REALM_ALPHA:-0} ${REALM_CLIP:-hard}   (0 = the Gaussian runs to the wall)"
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
echo "Display : :$XVFB_DISPLAY  $XVFB_SCREEN   webots port $WEBOTS_PORT"
# WHAT ELSE IS ON THE MACHINE. A run that comes back slow is almost always
# a busy node, and the log should say so AT THE TIME. Job 637610 ran at 24 s
# per environment step on GPU4 against 0.10 s for the same arena two days
# before -- 234x, identical code, identical render path -- and nothing in its
# log recorded what else was there, so the cause had to be argued about
# afterwards from nothing. Job 648949 then did the same thing on the same
# node, and the same argument started again.
#
# The resource to watch is CPU and memory bandwidth, NOT the GPU: llvmpipe
# rasterises on the cores, which is why this job asks for 32 of them. A GPU
# utilisation figure here would be measuring the wrong thing entirely.
#
# Every substitution is guarded. squeue exits non-zero where the scheduler
# is not reachable and `grep -c` exits 1 when it matches nothing; under
# `set -e` one unguarded substitution in an assignment ends the job here,
# before Webots is launched. That exact mistake cost a debugging round in
# image_stamp(), so it is spelled out rather than remembered.
NODE_SHORT="$(hostname -s 2>/dev/null || echo unknown)"
# '?' where there is no scheduler, because "0 other jobs" would be a claim
# this cannot make off a compute node and would read as reassurance.
if command -v squeue >/dev/null 2>&1; then
    PEERS="$(squeue -h -w "$NODE_SHORT" -o '%i' 2>/dev/null \
             | grep -cv "^${SLURM_JOB_ID:-nojob}$" || true)"
else
    PEERS='?'
fi
echo "Sharing : ${PEERS:-?} other job(s) on $NODE_SHORT   load $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null || echo '?') over $(nproc 2>/dev/null || echo '?') cores"
echo "          If a step is slow, this line is the first place to look --"
echo "          sbatch --exclusive slurm/train_rl.sh $ARENA holds the node."
echo "Started : $(date -Is)"
echo "Git     : $(git rev-parse --short HEAD 2>/dev/null || echo 'no git')"
echo "===================================================================="

# Say at the START what is already in the output directory, not only in the
# report at the end. A run under a tag that has run before inherits its
# figures and result.json, and while they are no longer mailed as this
# run's, the useful moment to notice them is now -- before 23 hours pass.
if [[ -n "$(ls -A "$OUT_DIR" 2>/dev/null)" ]]; then
    echo "NOTE: $OUT_DIR already holds files from an earlier run under this tag:"
    ls -1 "$OUT_DIR" | sed 's/^/        /'
    echo "      Only files written by THIS job will be reported. Delete them"
    echo "      first if you would rather start clean."
fi

# REALM_DEVICE=cuda ON A TRAINING RUN IS ALMOST CERTAINLY A MISTAKE, and
# this says so rather than letting it cost a walltime. The card buys nothing
# here and SB3 states that itself on every such run -- "you are trying to run
# PPO on the GPU, but it is primarily intended to run on the CPU when not
# using a CNN policy" -- which matches the measurement this repo already had:
# the network is 0.15 ms of a ~118 ms environment step, so the step is the
# simulator and nothing else.
#
# IT IS NOT THAT BINDING THE DRIVER BREAKS RENDERING. That was the first
# theory for job 648949's 4.6-18.5 s per step and job 649015 refuted it:
# glxinfo reports the same Mesa llvmpipe, direct rendering and GL version
# with and without `--nv`, byte for byte. GLVND picks the vendor from the X
# server, Xvfb says Mesa, and the GL libraries `--nv` shadows are the
# vendor-neutral dispatch. 648949 was the node -- GPU4, which had already
# done 234x to job 637610 with nothing bound -- which is what the `Sharing`
# line above now records at the time.
#
# cuda warns anyway, because it is pointless here and the warning costs
# nothing. What is worth doing about node-dependent speed is
# `bash slurm/gl_probe.sh --survey`, which asks every card type whether it
# can render through EGL; see container/README.md.
if [[ "$(printf '%s' "${REALM_DEVICE:-cpu}" | tr 'A-Z' 'a-z')" == "cuda" ]]; then
    echo
    echo "WARNING: REALM_DEVICE=cuda buys nothing on a TRAINING run. The policy"
    echo "         is an MlpPolicy, so SB3 advises CPU, and the network is"
    echo "         0.15 ms of a ~118 ms step -- the step is the simulator."
    echo "         It does not harm rendering (job 649015 proved that), it just"
    echo "         holds a card for no return."
    echo
    echo "         The configuration that converged, and the one to come back to:"
    echo "           sbatch --exclusive slurm/train_rl.sh $ARENA"
    echo
    echo "         That passes NO gpu arguments at all. Do not reach for"
    echo "         REALM_BIND_DRIVER=0 to get there: it unbinds the driver while"
    echo "         REALM_DEVICE still says cuda, so torch is handed a card that"
    echo "         is not there and the preflight below stops the job. Just drop"
    echo "         REALM_DEVICE."
    echo
    echo "         To make the run's speed stop depending on which node SLURM"
    echo "         gave you, the lever is the RENDERER, not the device:"
    echo "           bash slurm/gl_probe.sh --survey"
    echo
fi

preflight || { echo 'PREFLIGHT FAILED - not launching Webots' >&2; exit 1; }
write_runtime_ini

export LP_NUM_THREADS="${LP_NUM_THREADS:-${SLURM_CPUS_ON_NODE:-${SLURM_CPUS_PER_TASK:-8}}}"
export PYTHONUNBUFFERED=1

T_MARK="$(mktemp "${TMPDIR:-/tmp}/trainrl.XXXXXX")"
trap 'rm -f "$T_MARK"' EXIT
T_START=$(date +%s)

# There IS a `timeout` wrapper here now. The previous reasoning -- this job
# runs for hours, so the SLURM walltime is the right backstop -- was right
# about the job and wrong about the card.
#
# Webots does not exit when its controller dies. A crashed controller leaves
# the simulator running, and under hardware GL it keeps the CUDA context the
# driver gave it for rendering, and the memory with it. With a 24-hour
# walltime, a crash at minute two means 24 hours of an occupied card working
# for a job that already failed and will produce nothing. Job 635169, a place-field fit on
# another node, is what that looks like from the outside:
# cudaErrorDevicesUnavailable, two minutes into loading a 2.6 GB dataset,
# nothing in its log pointing anywhere useful.
#
# The controllers now quit Webots themselves on a crash (see
# realm_tools/simulation_lib/webots_exit.py), which handles every failure a
# Python process can see. This is the outer backstop for the ones it cannot:
# a SIGKILL, a hung Webots, a controller that never starts. Reaching it
# always means something went wrong, because a finished run calls
# simulationQuit.
WEBOTS_TIMEOUT="${WEBOTS_TIMEOUT:-84000}"

set +e
timeout --signal=TERM --kill-after=60 "$WEBOTS_TIMEOUT" \
"$SINGULARITY" exec "${BINDS[@]+"${BINDS[@]}"}" "${GPU_ARGS[@]+"${GPU_ARGS[@]}"}" \
    --env REALM_MAZE="$ARENA" \
    --env REALM_ARENA_DIR="${REALM_ARENA_DIR:-}" \
    --env REALM_ENSEMBLE="$ENSEMBLE" \
    --env REALM_RUN_TAG="$TAG" \
    --env REALM_RENDER="${REALM_RENDER}" \
    --env REALM_TIMESTEPS="${REALM_TIMESTEPS:-250000}" \
    --env REALM_MAX_STEPS="${REALM_MAX_STEPS:-200}" \
    --env REALM_ALGO="${REALM_ALGO:-PPO}" \
    --env REALM_TELEPORT="${REALM_TELEPORT:-1}" \
    --env REALM_SHAPING="${REALM_SHAPING:-0}" \
    --env REALM_TURN="${REALM_TURN:-0}" \
    --env REALM_STEP_COST="${REALM_STEP_COST:--0.03}" \
    --env REALM_SEED="${REALM_SEED:-0}" \
    --env REALM_ALPHA="${REALM_ALPHA:-0}" \
    --env REALM_CLIP="${REALM_CLIP:-hard}" \
    --env REALM_EVAL_ONLY="${REALM_EVAL_ONLY:-0}" \
    --env REALM_MAX_EPISODES="${REALM_MAX_EPISODES:-1000}" \
    --env REALM_ESR_THRESHOLD="${REALM_ESR_THRESHOLD:-1.0}" \
    --env REALM_ESR_WINDOW="${REALM_ESR_WINDOW:-100}" \
    --env REALM_MIN_PER_START="${REALM_MIN_PER_START:-10}" \
    --env REALM_DEVICE="${REALM_DEVICE:-cpu}" \
    --env REALM_LOG_EVERY="${REALM_LOG_EVERY:-10}" \
    --env REALM_SB3_VERBOSE="${REALM_SB3_VERBOSE:-0}" \
    --env LP_NUM_THREADS="$LP_NUM_THREADS" \
    "$SIF" \
    xvfb-run -n "$XVFB_DISPLAY" -s "-screen 0 $XVFB_SCREEN" \
    "${VGL[@]+"${VGL[@]}"}" webots --batch --stdout --stderr --mode=fast --minimize --port="$WEBOTS_PORT" \
        "${WEBOTS_EXTRA[@]+"${WEBOTS_EXTRA[@]}"}" "$WORLD"
STATUS=$?
set -e

ELAPSED=$(( $(date +%s) - T_START ))
echo
echo "Finished : $(date -Is)  (exit ${STATUS}, ${ELAPSED}s)"
[[ ${STATUS} -eq 124 ]] && echo "TIMED OUT after ${WEBOTS_TIMEOUT}s -- Webots does not quit on a controller crash; check for a traceback above."

echo "--- produced ---"
ls -lh "$OUT_DIR/" 2>/dev/null || echo "(nothing in $OUT_DIR)"

# If the walltime or a crash took the run before it could plot, the Monitor
# CSV is still there and still holds everything up to that point -- so build
# the curve here rather than lose the only record of what happened.
if [[ -f "$OUT_DIR/monitor.csv" && ! -f "$OUT_DIR/learning_curve.png" ]]; then
    echo "no curve from the run; building one from the partial monitor.csv"
    "$PYTHON_BIN" -c "
import sys; sys.path.insert(0, '.')
from realm_tools.rl_lib import learning_curve
p, s = learning_curve.plot('$OUT_DIR/monitor.csv',
                           '$OUT_DIR/learning_curve.png',
                           title='$TAG (partial)')
print('\n'.join(learning_curve.summarise(s)))
" || echo "  (could not build a curve from the partial log)"
fi

# ONLY FILES THIS JOB WROTE. The output directory is per run tag and is
# reused, so a job that produces nothing leaves the previous run's figures
# and result.json sitting in it -- and this report used to pick them up and
# describe them as its own. Job 637610 exited 124 having trained 2048 steps,
# and mailed "VERDICT: success 0% -> 100%, the agent learned" out of a
# result.json two days older than itself.
#
# T_MARK is a file mktemp'd at the top of this job, so `find -newer` is a
# plain mtime comparison against the moment the job started -- POSIX, no
# date parsing, and the marker already existed for exactly this kind of
# use. Files older than it are counted and named as stale rather than read.
ATTACH=()
while IFS= read -r f; do
    [[ -n "$f" ]] && ATTACH+=("$f")
done < <(
    find "$OUT_DIR" -newer "$T_MARK" \
        \( -name '*.png' -o -name 'result.json' -o -name 'config.json' \) \
        2>/dev/null
)
STALE=()
while IFS= read -r f; do
    [[ -n "$f" ]] && STALE+=("$(basename "$f")")
done < <(find "$OUT_DIR" -type f ! -newer "$T_MARK" 2>/dev/null)

"$PYTHON_BIN" - "$ARENA" "$TAG" "$STATUS" "$ELAPSED" "$OUT_DIR" "$T_MARK" \
    "${STALE[*]:-}" "${ATTACH[@]+"${ATTACH[@]}"}" <<'PYMAIL'
import json
import os
import sys

sys.path.insert(0, os.getcwd())
from realm_tools.experiment_lib.reporting import send_email

arena, tag, status, elapsed, out_dir, t_mark = sys.argv[1:7]
stale = [n for n in sys.argv[7].split() if n]
attachments = sys.argv[8:]
started = os.path.getmtime(t_mark)


def from_this_run(path):
    """Was it written by THIS job? The directory is reused per run tag."""
    try:
        return os.path.getmtime(path) >= started
    except OSError:
        return False
status, elapsed = int(status), int(elapsed)
ok = status == 0

lines = [f'RL training | arena = {arena} | run = {tag}',
         f'  exit status : {status} ({"ok" if ok else "FAILED"})',
         f'  elapsed     : {elapsed // 3600}h {(elapsed % 3600) // 60}m',
         f'  job         : {os.environ.get("SLURM_JOB_ID", "local")} on '
         f'{os.environ.get("SLURMD_NODENAME", "?")}',
         '']

for name in ('config.json', 'result.json'):
    path = os.path.join(out_dir, name)
    if not os.path.exists(path) or not from_this_run(path):
        continue
    try:
        with open(path) as f:
            d = json.load(f)
        lines.append(name)
        for k, v in d.items():
            if isinstance(v, dict):
                lines.append(f'  {k}:')
                lines += [f'    {kk}: {vv}' for kk, vv in v.items()]
            else:
                lines.append(f'  {k}: {v}')
        lines.append('')
    except Exception as exc:                                # noqa: BLE001
        lines.append(f'({name} unreadable: {exc})')

# The verdict, stated rather than left to be inferred from the attachment.
try:
    rp = os.path.join(out_dir, 'result.json')
    if not from_this_run(rp):
        raise FileNotFoundError(rp)
    with open(rp) as f:
        r = json.load(f)
    before, after = r.get('success_before'), r.get('success_after')
    if before is not None and after is not None:
        lines.append(f'VERDICT: success {before:.0%} -> {after:.0%}')
        lines.append('  the agent learned' if after > before + 0.15
                     else '  NO CLEAR LEARNING -- check the curve and whether '
                          'the goal was ever reached during exploration')
except Exception:                                           # noqa: BLE001
    lines.append('VERDICT: no result.json -- the run did not finish')

if stale:
    lines.append('')
    lines.append(f'{len(stale)} file(s) in {out_dir} predate this job and are '
                 f'NOT reported above:')
    lines.append('  ' + ', '.join(sorted(stale)))
    lines.append('  They are from an earlier run under the same tag.')

lines.append('')
figs = [a for a in attachments if a.endswith('.png')]
lines.append(f'{len(figs)} figure(s) attached' if figs
             else 'NO FIGURES -- check the log')

body = '\n'.join(lines)
print(body)
sent = send_email(f'[REALM-VPCE-RL] training — {tag}' + ('' if ok else ' [FAILED]'),
                  body, attachments=attachments)

wanted = bool(os.environ.get('EMAIL_TO'))
if wanted and not sent:
    print('ERROR: the report was not delivered -- see the [report] line above.')
    sys.exit(1)
PYMAIL

exit ${STATUS}
