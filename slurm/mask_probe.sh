#!/bin/bash
#
# Walk a trained policy to the goal and record, at every state, the smallest
# set of place cells whose removal changes the action it takes.
#
# Online, in Webots, through the same camera and encoder the policy trained
# on. Nothing cached, nothing replayed -- which is the claim the experiment
# has to be able to make, and the reason this is a job rather than a script
# over a saved array.
#
#   sbatch slurm/mask_probe.sh circ_lm10_r10_o10
#   REALM_RUN_TAG=circ_lm8_r10_ppo_s0 sbatch slurm/mask_probe.sh circ_lm8_r10
#   REALM_MASK_L1=1e-2 sbatch slurm/mask_probe.sh circ_lm10_r10_o10
#
# Needs a trained run and its fitted fields:
#   data/vpce/rl_runs/<tag>/model.zip
#   data/vpce/place_fields/<arena>_visual.h5  and  _bank.csv
#
# The bank is not optional. It is what turns a cell index into a scale and a
# place, and without it this produces a list of integers.
#
#SBATCH --job-name=maskprobe
#SBATCH --partition=general
#SBATCH --time=04:00:00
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
# `sbatch --exclusive slurm/train_rl.sh ...` is the answer when a run comes
# back slow. It is not the default because it holds a whole GPU node and
# queues accordingly, and most runs do not need it.
#SBATCH --mem=32G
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
# Same card as training -- --gres=gpu:1080Ti:1 -- so a mask probe's timings
# are comparable with the run it probes. A step is about 0.25 s of rendering plus 0.3 s of mask optimisation,
# so a converged four-start run is minutes. Four hours is for the case where
# the policy wanders to the step cap.
# --------------------------------------------------------------------------

set -euo pipefail

ARENA="${1:-circ_lm10_r10_o10}"
shift || true
WEBOTS_EXTRA=("$@")

REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"
mkdir -p slurm/logs data/vpce/mask_probe

SINGULARITY=/apps/singularity/bin/singularity

# shellcheck disable=SC1091
source "$REPO_DIR/slurm/_webots_env.sh"
# Names the .sif from container/image.env, the same file
# container/pull.sh reads. WEBOTS_SIF still overrides it.
resolve_sif
resolve_python
container_binds || exit 1

ALGO="${REALM_ALGO:-PPO}"
LOWER="$(echo "$ALGO" | tr 'A-Z' 'a-z')"
TAG="${REALM_RUN_TAG:-${ARENA}_${LOWER}_s0}"
OUT_DIR="data/vpce/mask_probe/$TAG"
WORLD="$REPO_DIR/simulation/worlds/mask_probe.wbt"

if [[ -z "${EMAIL_TO:-}" && "${ALLOW_NO_EMAIL:-0}" != "1" ]]; then
    {
        echo "ERROR: EMAIL_TO is not set, so the CSVs would be written to"
        echo "       $OUT_DIR/ and never sent."
        echo "  For this job:  EMAIL_TO=you@usf.edu sbatch slurm/mask_probe.sh $ARENA"
        echo "  Files only:    ALLOW_NO_EMAIL=1 sbatch slurm/mask_probe.sh $ARENA"
    } >&2
    exit 1
fi

[[ -f "$SIF"   ]] || { echo "ERROR: image not found: $SIF" >&2; exit 1; }
[[ -f "$WORLD" ]] || { echo "ERROR: world not found: $WORLD" >&2; exit 1; }
if [[ ! -f "data/vpce/rl_runs/$TAG/model.zip" ]]; then
    {
        echo "ERROR: no trained model at data/vpce/rl_runs/$TAG/model.zip"
        echo "       Train one first:  sbatch slurm/train_rl.sh $ARENA"
    } >&2
    exit 1
fi

XVFB_SCREEN="${XVFB_SCREEN:-320x240x24}"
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
echo "Run tag : $TAG   ->  $OUT_DIR"
echo "Mask    : l1=${REALM_MASK_L1:-3e-3} steps=${REALM_MASK_STEPS:-300} ref=${REALM_MASK_REF:-uniform}"
echo "Motion  : drive=${REALM_DRIVE:-0}  (0 = teleport, as trained)"
# Provenance: a dataset collected under one renderer is not comparable
# with one collected under the other, and the log is the only record.
echo "Render  : ${REALM_RENDER}${VGL[0]:+   (${VGL[*]})}"
# What the policy network runs on, which is a SEPARATE question from what
# draws -- see gpu_args() in _webots_env.sh. "driver" says whether --nv was
# passed at all, because torch seeing no card while REALM_DEVICE=cuda is the
# exact failure this pair of lines exists to make visible.
echo "Device  : ${REALM_DEVICE:-cpu}   driver ${GPU_ARGS[0]:-not bound}"
echo "Webots  : extra flags [${WEBOTS_EXTRA[*]:-none}]"
echo "Started : $(date -Is)"
echo "Git     : $(git rev-parse --short HEAD 2>/dev/null || echo 'no git')"
echo "===================================================================="

preflight || { echo 'PREFLIGHT FAILED - not launching Webots' >&2; exit 1; }
write_runtime_ini

export LP_NUM_THREADS="${LP_NUM_THREADS:-${SLURM_CPUS_ON_NODE:-${SLURM_CPUS_PER_TASK:-8}}}"
export PYTHONUNBUFFERED=1
# A marker to date this job's own output against; see the attach
# filter below, and the same device in train_rl.sh.
T_MARK="$(mktemp "${TMPDIR:-/tmp}/maskprobe.XXXXXX")"
trap 'rm -f "$T_MARK"' EXIT
T_START=$(date +%s)

WEBOTS_TIMEOUT="${WEBOTS_TIMEOUT:-14000}"
set +e
timeout --signal=TERM --kill-after=60 "$WEBOTS_TIMEOUT" \
"$SINGULARITY" exec "${BINDS[@]+"${BINDS[@]}"}" "${GPU_ARGS[@]+"${GPU_ARGS[@]}"}" \
    --env REALM_MAZE="$ARENA" \
    --env REALM_ARENA_DIR="${REALM_ARENA_DIR:-}" \
    --env REALM_RUN_TAG="$TAG" \
    --env REALM_ALGO="$ALGO" \
    --env REALM_ENSEMBLE="${REALM_ENSEMBLE:-}" \
    --env REALM_DRIVE="${REALM_DRIVE:-0}" \
    --env REALM_STARTS="${REALM_STARTS:-}" \
    --env REALM_MAX_STEPS="${REALM_MAX_STEPS:-200}" \
    --env REALM_MASK_L1="${REALM_MASK_L1:-3e-3}" \
    --env REALM_MASK_STEPS="${REALM_MASK_STEPS:-300}" \
    --env REALM_MASK_REF="${REALM_MASK_REF:-uniform}" \
    --env REALM_MASK_CAP="${REALM_MASK_CAP:-400}" \
    --env REALM_SAVE_PANO="${REALM_SAVE_PANO:-1}" \
    --env REALM_PANO_QUALITY="${REALM_PANO_QUALITY:-88}" \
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

# Only files this job wrote: the output directory is reused per run tag,
# and a job that produces nothing would otherwise mail the previous run's
# CSVs as its own. See the same fix in train_rl.sh.
#
# observations.npz IS ON THIS LIST, and has to be: analysis/mask_state_figure.py
# cannot draw a single panel without it, so a run whose CSVs arrive without it
# can be summarised but not plotted. That is why the only mask_process.png in
# the repo came off a 14-state laptop run while the 207-state cluster run has
# none. About 5 KB a state, so a full run is around a megabyte against
# send_email's 18 MB budget -- and if it ever does not fit, send_email names it
# in the [report] line rather than dropping it silently.
ATTACH=()
for f in "$OUT_DIR/mask_steps.csv" "$OUT_DIR/mask_cells.csv" \
         "$OUT_DIR/config.json" "$OUT_DIR/observations.npz"; do
    [[ -f "$f" ]] || continue
    if [[ ! "$f" -nt "$T_MARK" ]]; then
        echo "  skipping $(basename "$f"): older than this job, left by an earlier one"
        continue
    fi
    ATTACH+=("$f")
done

# The panoramas are the one output too big to mail -- tens of megabytes of
# JPEG against an 18 MB budget -- so the job says how to fetch them instead
# of failing to send them.
if [[ -d "$OUT_DIR/pano" ]]; then
    N_PANO=$(find "$OUT_DIR/pano" -name '*.jpg' | wc -l | tr -d ' ')
    SZ_PANO=$(du -sh "$OUT_DIR/pano" 2>/dev/null | cut -f1)
    echo
    echo "--- camera strips: $N_PANO states, $SZ_PANO (not mailed) ---"
    echo "  Pull them down, then render and index them locally:"
    echo "    scp -r '$USER@gaivi.cse.usf.edu:$REPO_DIR/$OUT_DIR' data/vpce/mask_probe/"
    echo "    python analysis/mask_state_figure.py --run $TAG --all"
    echo "    python analysis/mask_frames_viewer.py --run $TAG"
fi

"$PYTHON_BIN" - "$ARENA" "$TAG" "$STATUS" "$ELAPSED" "$OUT_DIR" \
    "${ATTACH[@]+"${ATTACH[@]}"}" <<'PYMAIL'
import os
import sys

sys.path.insert(0, os.getcwd())
from realm_tools.experiment_lib.reporting import send_email

arena, tag, status, elapsed, out_dir = sys.argv[1:6]
attachments = sys.argv[6:]
status, elapsed = int(status), int(elapsed)
ok = status == 0

lines = [f'mask probe | arena = {arena} | run = {tag}',
         f'  exit status : {status} ({"ok" if ok else "FAILED"})',
         f'  elapsed     : {elapsed // 60}m {elapsed % 60}s',
         f'  job         : {os.environ.get("SLURM_JOB_ID", "local")} on '
         f'{os.environ.get("SLURMD_NODENAME", "?")}',
         '']

# The summary worth reading in the mail itself: how big the sets are and
# which scales they draw on, against what the bank holds. The enrichment
# column is the only one that means anything on its own -- a big field is
# active at more positions than a small one, so a raw count over-selects
# them whatever the policy is doing.
try:
    import pandas as pd
    steps = pd.read_csv(f'{out_dir}/mask_steps.csv')
    cells = pd.read_csv(f'{out_dir}/mask_cells.csv')
    lines.append(f'{len(steps)} states, {len(cells)} selected-cell rows')
    lines.append(f'  set size   : median {steps.set_size.median():.0f}, '
                 f'range {steps.set_size.min()}-{steps.set_size.max()}')
    lines.append(f'  mask time  : {steps.mask_seconds.mean():.2f}s mean')
    lines.append('')
    import json
    with open(f'{out_dir}/config.json') as fh:
        cfg = json.load(fh)
    bank = pd.read_csv(cfg['bank'])
    sel = cells.scale.value_counts(normalize=True).sort_index()
    pop = bank.scale.value_counts(normalize=True).sort_index()
    lines.append('scale   in bank   selected   enrichment')
    for s in sorted(pop.index):
        lines.append(f'  {s}      {pop.get(s, 0)*100:5.1f}%     '
                     f'{sel.get(s, 0)*100:5.1f}%      '
                     f'{(sel.get(s, 0)/pop[s]) if pop[s] else float("nan"):.2f}x')
    lines.append('')
    lines.append('Enrichment above 1 means that scale appears in the chosen')
    lines.append('sets more than its share of the bank. It is NOT yet evidence')
    lines.append('about the policy: a larger field is active at more positions,')
    lines.append('so it has more chances to be chosen. The comparison that')
    lines.append('would settle it is against the cells ACTIVE at each state,')
    lines.append('not against the bank. This is a proof of concept.')
except Exception as exc:                                    # noqa: BLE001
    lines.append(f'(could not summarise: {exc.__class__.__name__}: {exc})')

lines.append('')
lines.append(f'{len(attachments)} file(s) attached')
body = '\n'.join(lines)
print(body)
sent = send_email(f'[REALM-VPCE-RL] mask probe — {tag}'
                  + ('' if ok else ' [FAILED]'), body, attachments=attachments)
if os.environ.get('EMAIL_TO') and not sent:
    print('ERROR: the report was not delivered -- see the [report] line above.')
    sys.exit(1)
PYMAIL

exit ${STATUS}
