#!/bin/bash
#
# Which rendering paths work on this node, and on this card?
#
# Software rendering is the whole cost of an environment step and its speed
# is a property of the NODE: 158 ms a frame on the 32-core Xeon E5-2620 v4
# machines, 15 ms on 64-core EPYC, and 24 s under contention (job 637610).
# SLURM picks the node, so the run's speed is picked by the scheduler. That
# is the problem this probe exists to help close, and closing it means
# getting the rendering off the shared CPUs and onto the card -- on every
# card, not one.
#
# Three paths, and only one of them can generalise:
#
#   software   llvmpipe. Works everywhere. CPU-bound, so node-dependent and
#              contention-dependent. Today's default and every dataset.
#   gpu        hardware GLX. Needs an X server carrying the NVIDIA GLX
#              extension; Xvfb has none and a real Xorg bound to the card
#              needs root on the node. It also needs a display engine, so
#              the A100/H100/L40S nodes are out in principle, not just in
#              practice. CANNOT GENERALISE -- job 637598, one second,
#              "FATAL: Webots could not initialize the rendering system".
#   vgl        VirtualGL interposing Webots' GLX calls and servicing them
#              through EGL on the card. EGL needs no X server and no display
#              engine, so it is the only path that can work on every NVIDIA
#              card in the cluster, compute-only ones included. Needs no
#              root. Untested, which is what section 4 is for.
#
# WHAT THIS PROBE ALREADY SETTLED, job 649015 on GPU4, driver 530.30.02:
#
#   `--nv` DOES shadow the image's Mesa -- it mounts libGL, libGLX,
#   libGLdispatch, libEGL and libOpenGL from the host alongside libcuda, and
#   /.singularity.d/libs goes ahead of /usr/lib on LD_LIBRARY_PATH, so
#   webots-bin resolves libGL.so.1 to the host's copy. All true.
#
#   AND IT CHANGES NOTHING. glxinfo reported `direct rendering: Yes`,
#   `Mesa`, `llvmpipe (LLVM 15.0.7, 256 bits)`, same GL version string, with
#   and without `--nv`. Byte for byte.
#
#   Because that is exactly what GLVND is for. The libraries `--nv` mounts
#   are the VENDOR-NEUTRAL dispatch -- libGLdispatch, libGLX, libGL -- and
#   the NVIDIA-specific vendor library is libGLX_nvidia.so.0, which GLVND
#   loads only if the X server says to. Xvfb says Mesa, so GLVND loads the
#   container's libGLX_mesa.so.0 (not in nvliblist.conf, never shadowed),
#   Mesa reads LIBGL_ALWAYS_SOFTWARE=1, and llvmpipe rasterises. The
#   shadowing is real and benign.
#
#   So `--nv` is cleared: binding the driver for torch does not disturb
#   software rendering. Job 648949's 4.6-18.5 s per step was the node, which
#   is what GPU4 had already done to job 637610 with no driver bound at all.
#   train_rl.sh prints `Sharing :` now so the next one says so itself.
#
# Usage:
#   bash slurm/gl_probe.sh                     # here, now
#   sbatch --nodelist=GPU4 slurm/gl_probe.sh   # one named node
#   bash slurm/gl_probe.sh --survey            # ONE JOB PER CARD TYPE
#
# --survey is the answer to "it has to work on every node": it submits one
# probe per distinct GRES in the cluster, so the result is a table over card
# types rather than an anecdote about whichever node the queue handed over.
#
# THIS PROBE CHANGES NOTHING. It sets no variable any job reads, no job
# calls it, and it cannot stop one. That restraint is deliberate: gl_info()
# in _webots_env.sh was a pre-flight glxinfo probe with the authority to
# clear GPU_ARGS, and when it lost a race for a display number it did not
# report software rendering, it CAUSED it. Four jobs, two days. Its
# gravestone is still in that file. This reports and stops.
#
#SBATCH --job-name=glprobe
#SBATCH --partition=general
#SBATCH --time=00:10:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

set -euo pipefail

# SLURM_SUBMIT_DIR first, as the other job scripts do it. sbatch COPIES the
# script to /var/spool/slurmd/job<N>/slurm_script, so BASH_SOURCE[0] points
# into the spool and "$(dirname)/.." resolves to /var/spool/slurmd -- which
# is how job 649004 died looking for /var/spool/slurmd/slurm/_webots_env.sh.
REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"

# ------------------------------------------------------------------ survey
# One job per distinct card type, run from the login node. `sinfo -N` lists
# one line per node, so %N is a single name and never a GPU[1-4] range; the
# first node of each distinct GRES is representative of that card.
if [[ "${1:-}" == "--survey" ]]; then
    if ! command -v sinfo >/dev/null 2>&1; then
        echo "ERROR: no sinfo here. --survey is for the login node." >&2
        exit 1
    fi
    MAX_JOBS="${MAX_JOBS:-12}"
    mapfile -t TARGETS < <(sinfo -N -h -o '%N %G' 2>/dev/null \
        | awk 'NF>1 && $2 != "(null)" && $2 != "" && !seen[$2]++ {print $1, $2}' \
        | head -n "$MAX_JOBS" || true)
    if [[ ${#TARGETS[@]} -eq 0 ]]; then
        echo "ERROR: sinfo reported no nodes with a GRES. Nothing to survey." >&2
        exit 1
    fi
    echo "Submitting one probe per card type (${#TARGETS[@]} of them):"
    for t in "${TARGETS[@]}"; do
        node="${t%% *}"; gres="${t#* }"
        out="$(sbatch --nodelist="$node" --parsable slurm/gl_probe.sh 2>&1 || true)"
        printf '  %-10s %-28s job %s\n' "$node" "$gres" "$out"
    done
    echo
    echo "When they land, the one line per node that answers it:"
    echo "  grep -h VGL-RESULT slurm/logs/glprobe-*.out"
    exit 0
fi

# shellcheck disable=SC1091
source "$REPO_DIR/slurm/_webots_env.sh"
resolve_sif

SINGULARITY="${SINGULARITY:-/apps/singularity/bin/singularity}"

NODE="$(hostname -s 2>/dev/null || echo unknown)"
# Trimmed to the model name: "GPU 0: NVIDIA GeForce GTX 1080 Ti (UUID: ...)"
# becomes "NVIDIA GeForce GTX 1080 Ti", so the survey table has a column
# narrow enough to read.
CARD="$(nvidia-smi -L 2>/dev/null | head -1 | sed 's/^GPU [0-9]*: //; s/ (UUID.*//' || true)"
CARD="${CARD:-no card}"
echo "===================================================================="
echo "GL probe   node $NODE   job ${SLURM_JOB_ID:-local}"
echo "image      $SIF"
echo "driver     $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || echo 'not reported')"
echo "card       $(nvidia-smi -L 2>/dev/null | head -1 || echo 'none reported')"
echo "cpus       $(nproc 2>/dev/null || echo '?') cores, load $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null || echo '?')"
echo "===================================================================="

if [[ ! -x "$SINGULARITY" ]]; then
    echo "ERROR: no singularity at $SINGULARITY. This script is for GAIVI." >&2
    exit 1
fi
if [[ ! -f "$SIF" ]]; then
    echo "ERROR: no image at $SIF.  bash container/pull.sh" >&2
    exit 1
fi

# Display numbers from the job id, never `xvfb-run -a`: two jobs racing for
# a display is what made gl_info() fail, and its failures are the reason
# this script has no authority over anything.
DISP=$(( 300 + (${SLURM_JOB_ID:-0} % 80) ))

# --------------------------------------------------------------- section 1
echo
echo "--- 1. what --nv mounts, beyond CUDA -------------------------------"
echo "GL entries in /.singularity.d/libs (expected: many, and harmless):"
"$SINGULARITY" exec --nv "$SIF" \
    sh -c 'ls /.singularity.d/libs 2>/dev/null | grep -ciE "^lib(GL|EGL|GLES|OpenGL)" || echo 0' \
    2>/dev/null | sed 's/^/  /' || echo "  (could not list)"
echo "  libEGL_nvidia.so.0 present (vgl needs it):"
"$SINGULARITY" exec --nv "$SIF" \
    sh -c 'test -e /.singularity.d/libs/libEGL_nvidia.so.0 && echo "    yes" || echo "    NO -- vgl cannot work on this node"' \
    2>/dev/null || echo "    (could not check)"

# --------------------------------------------------------------- section 2
echo
echo "--- 2. which libGL Webots links against ----------------------------"
for mode in without with; do
    args=()
    if [[ "$mode" == with ]]; then args=(--nv); fi
    echo "$mode --nv:"
    "$SINGULARITY" exec "${args[@]+"${args[@]}"}" "$SIF" \
        sh -c 'ldd /usr/local/webots/bin/webots-bin 2>/dev/null \
               | grep -iE "libGL\.|libGLX\.|libGLdispatch" \
               | sed "s/^[[:space:]]*/    /" || echo "    (not found)"' \
        2>/dev/null || echo "    (exec failed)"
done

# --------------------------------------------------------------- section 3
# The baseline. Settled on GPU4 as identical both ways; it is kept because
# the host libraries differ per node and this is the only thing that would
# catch a node where they do not behave.
echo
echo "--- 3. software GL, with and without the driver bound --------------"
for mode in without with; do
    args=()
    if [[ "$mode" == with ]]; then args=(--nv); fi
    echo "$mode --nv:"
    "$SINGULARITY" exec "${args[@]+"${args[@]}"}" "$SIF" \
        xvfb-run -n "$DISP" -s "-screen 0 320x240x24" \
        sh -c 'glxinfo -B 2>&1 | grep -iE "direct rendering|renderer string" | sed "s/^/    /"' \
        2>/dev/null || echo "    (glxinfo failed -- itself an answer, cf. job 637598)"
    DISP=$(( DISP + 1 ))
done

# --------------------------------------------------------------- section 4
# THE ONE THAT MATTERS. Can this card render Webots' GL on the GPU, with no
# root and no NVIDIA GLX extension in the X server? That is the only path
# that can work on every card in the cluster, so it is the only path worth
# generalising to.
#
# The configuration comes from render_mode itself rather than being
# rewritten here, so this tests what a `REALM_RENDER=vgl` job would actually
# pass -- including the EGL vendor JSON bind, which --nv does not do.
echo
echo "--- 4. GPU rendering through EGL (REALM_RENDER=vgl) ----------------"
(
    set +e
    export REALM_RENDER=vgl REALM_DEVICE="${REALM_DEVICE:-cpu}"
    render_mode >/dev/null 2>&1
    echo "  args  : ${GPU_ARGS[*]+${GPU_ARGS[*]}}"
    echo "  vglrun: ${VGL[*]+${VGL[*]}}"
    # Captured rather than streamed, so the renderer string can be pulled
    # out of it for one greppable line -- that line is what --survey
    # collects into a table across card types.
    OUT="$("$SINGULARITY" exec "${GPU_ARGS[@]+"${GPU_ARGS[@]}"}" "$SIF" \
        xvfb-run -n "$DISP" -s "-screen 0 320x240x24" \
        "${VGL[@]+"${VGL[@]}"}" \
        sh -c 'glxinfo -B 2>&1' 2>&1)"
    printf '%s\n' "$OUT" \
        | grep -iE "direct rendering|renderer string|vendor string|Device:|error|cannot|fail" \
        | head -12 | sed 's/^/    /'
    REND="$(printf '%s' "$OUT" | sed -n 's/.*[Rr]enderer string: *//p' | head -1)"
    if [[ -z "$REND" ]]; then
        REND="NONE -- vglrun produced no renderer (see the lines above)"
    fi
    echo
    # One line, one marker, so --survey can grep a table out of N logs.
    echo "  VGL-RESULT  $NODE  |  $CARD  |  $REND"
)

echo
echo "===================================================================="
echo "HOW TO READ IT"
echo
echo "  Section 4 renderer string names the CARD (e.g. 'NVIDIA GeForce GTX"
echo "  1080 Ti')  -> GPU rendering works HERE, with no root. That is the"
echo "  generalised path: run REALM_RENDER=vgl and the node stops deciding"
echo "  how fast the run is."
echo
echo "  Section 4 still says llvmpipe, or vglrun errors  -> EGL is not"
echo "  usable on this card and software rendering is all there is. Then"
echo "  the only lever is --exclusive, which removes the contention but not"
echo "  the 10x spread between node classes."
echo
echo "  Sections 1-3 are the control. They were settled on GPU4: --nv"
echo "  shadows the image's Mesa and changes nothing, because GLVND picks"
echo "  the vendor from the X server and Xvfb says Mesa. A node where"
echo "  section 3 differs with and without --nv would be news."
echo
echo "  Run it everywhere, not here:  bash slurm/gl_probe.sh --survey"
echo "  Then the table, one row per card type:"
echo "    grep -h VGL-RESULT slurm/logs/glprobe-*.out"
echo "===================================================================="
