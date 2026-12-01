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
#   bash slurm/gl_probe.sh --survey            # EVERY 1080 Ti NODE, one each
#   ALL_CARDS=1 bash slurm/gl_probe.sh --survey        # every card as well
#   bash slurm/gl_probe.sh --survey-types      # one node per card type only
#
# --survey is the answer to "it has to work on every node", and it means
# every node -- not one per card model. Two machines with the same card can
# answer differently, because the driver version is per node and EGL device
# support is a driver feature, and because the EGL vendor JSON that
# render_mode binds comes from the host. --survey-types samples one node per
# distinct GRES, which is a quick first look and not the answer.
#
# The table it produces is one row per node:
#
#   VGL-RESULT  GPU4 | 530.30.02 | NVIDIA GeForce GTX 1080 Ti | <renderer>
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

# Sourced before the survey, which reads REALM_GRES_MATCH from it. This file
# only defines variables and functions at the top level, so it is safe on a
# login node; resolve_sif() prints a NOTE, so it stays below the survey's
# early exit where a login-node run never reaches it.
# shellcheck disable=SC1091
source "$REPO_DIR/slurm/_webots_env.sh"

# ------------------------------------------------------------------ survey
# EVERY GPU NODE, one job each. That is the point: "does EGL rendering work
# here" is not a question about card MODELS, because two nodes carrying the
# same card can still answer differently --
#
#   * the DRIVER VERSION is per node, and EGL device support is a driver
#     feature. GPU4 is on 530.30.02; nothing says GPU3 is.
#   * /usr/share/glvnd/egl_vendor.d/10_nvidia.json is bind-mounted FROM THE
#     HOST by render_mode. A node missing it enumerates no NVIDIA EGL device
#     and vgl falls back, on identical hardware.
#   * the software fallback's speed is a property of the node's CPUs, and
#     that spread is 10x (158 ms a frame on Xeon E5-2620 v4, 15 ms on EPYC).
#
# So the default surveys nodes. `--survey-types` samples one node per
# distinct GRES instead, which is the quick first look and NOT the answer.
#
# `sinfo -N` prints one line per node per partition, so %N is always a single
# name -- never a GPU[1-4] range -- but a node in two partitions appears
# twice and has to be deduplicated by name.
if [[ "${1:-}" == "--survey" || "${1:-}" == "--survey-types" ]]; then
    if ! command -v sinfo >/dev/null 2>&1; then
        echo "ERROR: no sinfo here. The survey runs from the login node:" >&2
        echo "       bash slurm/gl_probe.sh --survey" >&2
        exit 1
    fi
    BY_TYPE=0
    if [[ "$1" == "--survey-types" ]]; then BY_TYPE=1; fi
    # A guard against a cluster far bigger than this one, not a sampling
    # choice. Raise it if it ever truncates; the message says when it does.
    MAX_JOBS="${MAX_JOBS:-64}"

    # Pipe-delimited: a GRES string can carry colons and parentheses
    # (gpu:a100:2(S:0-1)) but never a pipe.
    #
    # States are filtered because a job pinned with --nodelist to a down or
    # drained node queues until someone fixes the node, which is not an
    # answer and not a failure either -- it is a job that never runs. The
    # trailing * (unreachable) and ~ (powered down) markers are stripped
    # before matching.
    # Only the supported card, unless ALL_CARDS=1. This repo runs Webots on
    # the 1080 Ti nodes and nothing else (REALM_CARD_MATCH in
    # _webots_env.sh), so probing an A100 answers a question nobody is going
    # to act on -- and a `vgl` result from a card no job can be scheduled
    # onto would sit in the table looking like an option.
    want="$REALM_GRES_MATCH"
    if [[ "${ALL_CARDS:-0}" == "1" ]]; then want=''; fi
    mapfile -t ROWS < <(sinfo -N -h -o '%N|%G|%T' 2>/dev/null \
        | awk -F'|' -v want="$want" '
            { gsub(/[*~#$@+]+$/, "", $3) }
            $2 == "" || $2 == "(null)" { next }
            want != "" && index($2, want) == 0 { next }
            $3 ~ /^(down|drain|drained|draining|fail|failing|unknown|unk|maint|reserved|invalid)/ { next }
            !node_seen[$1]++ { print $1 "|" $2 "|" $3 }
        ' || true)

    if [[ ${#ROWS[@]} -eq 0 ]]; then
        echo "ERROR: no usable node matching GRES '${want:-any}'." >&2
        echo "       Those nodes may all be down or drained, or the GRES" >&2
        echo "       type may be spelled differently now. Check:" >&2
        echo "         sinfo -N -o '%N %G %T'" >&2
        echo "       REALM_GRES_MATCH=<type> to change it, ALL_CARDS=1 to" >&2
        echo "       probe every card." >&2
        exit 1
    fi

    TARGETS=()
    for row in "${ROWS[@]}"; do
        gres="$(printf '%s' "$row" | cut -d'|' -f2)"
        if [[ "$BY_TYPE" == "1" ]]; then
            case " ${SEEN_GRES:-} " in
                *" $gres "*) continue ;;
            esac
            SEEN_GRES="${SEEN_GRES:-} $gres"
        fi
        TARGETS+=("$row")
    done

    TOTAL=${#TARGETS[@]}
    if [[ $TOTAL -gt $MAX_JOBS ]]; then
        echo "NOTE: $TOTAL nodes to probe, MAX_JOBS=$MAX_JOBS. Submitting the"
        echo "      first $MAX_JOBS. MAX_JOBS=$TOTAL to cover them all."
        echo
        TARGETS=("${TARGETS[@]:0:$MAX_JOBS}")
    fi

    if [[ "$BY_TYPE" == "1" ]]; then
        echo "Submitting one probe per CARD TYPE (${#TARGETS[@]}). This is a"
        echo "sample, not a survey -- driver version and the EGL vendor JSON"
        echo "are per node. Use --survey for every node."
    else
        echo "Submitting one probe per GPU NODE (${#TARGETS[@]}),"
        if [[ -n "$want" ]]; then
            echo "restricted to GRES matching '$want' -- ALL_CARDS=1 for every card."
        else
            echo "every card (ALL_CARDS=1)."
        fi
    fi
    echo "Each is 4 cpus / 8G / 1 gpu / 10 min, and queues for its own node."
    echo
    printf '  %-12s %-26s %-10s %s\n' NODE GRES STATE JOB
    ok=0
    for row in "${TARGETS[@]}"; do
        node="$(printf '%s' "$row" | cut -d'|' -f1)"
        gres="$(printf '%s' "$row" | cut -d'|' -f2)"
        state="$(printf '%s' "$row" | cut -d'|' -f3)"
        # First line only: a multi-line scheduler complaint would otherwise
        # break the one-row-per-node shape this table is read as.
        out="$(sbatch --nodelist="$node" --parsable slurm/gl_probe.sh 2>&1 \
               | head -1 || true)"
        # --parsable gives a bare job id on success; anything else is the
        # scheduler's complaint and is worth printing verbatim.
        case "$out" in
            [0-9]*) ok=$(( ok + 1 )) ;;
        esac
        printf '  %-12s %-26s %-10s %s\n' "$node" "$gres" "$state" "$out"
    done
    echo
    echo "$ok of ${#TARGETS[@]} submitted."
    echo
    echo "When they land, the table -- one row per node:"
    echo "  grep -H '^VGL-RESULT' slurm/logs/glprobe-*.out | sort -t- -k2 -n"
    echo
    echo "-H, not -h: this directory keeps EVERY survey, and the ones from"
    echo "before the image had VirtualGL in it say SKIPPED. Without the job"
    echo "id in each row, two runs' results are indistinguishable. For the"
    echo "latest run alone:"
    echo "  grep -h '^VGL-RESULT' \$(ls -t slurm/logs/glprobe-*.out | head -${#TARGETS[@]})"
    echo
    echo "A row whose renderer names the card is a node where Webots can"
    echo "render on the GPU with no root. A row saying llvmpipe is a node"
    echo "where software rendering is all there is. Nodes missing from the"
    echo "table either have not run yet or failed before section 4 --"
    echo "  grep -l '^VGL-RESULT' slurm/logs/glprobe-*.out   to see which did."
    exit 0
fi

resolve_sif

SINGULARITY="${SINGULARITY:-/apps/singularity/bin/singularity}"

NODE="$(hostname -s 2>/dev/null || echo unknown)"
# Trimmed to the model name: "GPU 0: NVIDIA GeForce GTX 1080 Ti (UUID: ...)"
# becomes "NVIDIA GeForce GTX 1080 Ti", so the survey table has a column
# narrow enough to read.
CARD="$(nvidia-smi -L 2>/dev/null | head -1 | sed 's/^GPU [0-9]*: //; s/ (UUID.*//' || true)"
CARD="${CARD:-no card}"
# On the result line too, because EGL device support is a DRIVER feature and
# the driver is per node. A table where one node with a given card works and
# another does not is answered by this column, not by the card name.
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
DRIVER="${DRIVER:-none}"
echo "===================================================================="
echo "GL probe   node $NODE   job ${SLURM_JOB_ID:-local}"
echo "image      $SIF"
echo "driver     $DRIVER"
echo "card       $CARD"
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
echo "  vglrun in the image (vgl needs it, and the r2025a tag has none):"
"$SINGULARITY" exec "$SIF" sh -c "test -x '$(vglrun_path)' && echo '    yes, at $(vglrun_path)' || echo '    NO -- this image predates the VirtualGL layer'" \
    2>/dev/null || echo "    (could not check)"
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
VGLBIN="$(vglrun_path)"

# THREE OUTCOMES, NOT TWO. The first version of this ran
#
#     singularity exec "$SIF" test -x "$VGLBIN" 2>/dev/null
#
# and read any non-zero status as "the image has no vglrun". But that status
# is also what a FAILED EXEC gives -- a transient mount failure, a loop
# device shortage, an NFS read of a .sif still being written -- and 2>/dev/null
# threw away the only evidence of which. On 2026-11-30 the survey came back
# with four nodes naming the card and GPU9 and GPU22 saying "no vglrun in
# webots_r2025a-rl1.sif", about a file on shared NFS that the other four had
# just read successfully. Those two cannot both be true of one file, so the
# check was reporting an inconclusive result as a definite negative -- the
# same mistake, in the same table, that this section exists to prevent.
#
# So let the container answer in words and keep what it says. PRESENT and
# ABSENT are conclusive; anything else is the exec failing, and gets printed
# rather than interpreted.
VGLCHK="$("$SINGULARITY" exec "$SIF" \
          sh -c "test -x '$VGLBIN' && echo PRESENT || echo ABSENT" 2>&1 || true)"

case "$VGLCHK" in
    *PRESENT*) VGLSTATE=present ;;
    *ABSENT*)  VGLSTATE=absent ;;
    *)         VGLSTATE=unknown ;;
esac

if [[ "$VGLSTATE" == "absent" ]]; then
    echo "  SKIPPED: no vglrun at $VGLBIN in $(basename "$SIF")."
    echo "           That image predates the VirtualGL layer, so this says"
    echo "           NOTHING about the card. Build this repo's image and pull:"
    echo "             gh workflow run build-webots-image.yml -f tag=r2025a-rl1"
    echo "             bash container/pull.sh"
    echo
    echo "VGL-RESULT  $NODE | $DRIVER | $CARD | SKIPPED -- no vglrun in $(basename "$SIF")"
elif [[ "$VGLSTATE" == "unknown" ]]; then
    echo "  INCONCLUSIVE: could not run anything in $(basename "$SIF") here."
    echo "           This is not a statement about vglrun or about the card."
    echo "           What singularity said:"
    printf '%s\n' "$VGLCHK" | head -6 | sed 's/^/             /'
    echo "           Re-run this one node:"
    echo "             sbatch --nodelist=$NODE slurm/gl_probe.sh"
    echo
    echo "VGL-RESULT  $NODE | $DRIVER | $CARD | INCONCLUSIVE -- exec failed, see the log"
else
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
        | grep -iE "direct rendering|renderer string|vendor string|Device:|error|cannot|fail|not found|No such file|Permission denied|denied" \
        | head -12 | sed 's/^/    /'
    REND="$(printf '%s' "$OUT" | sed -n 's/.*[Rr]enderer string: *//p' | head -1)"
    if [[ -z "$REND" ]]; then
        REND="NONE -- vglrun produced no renderer (see the lines above)"
    fi
    echo
    # One line, one marker, so --survey can grep a table out of N logs.
    # Unindented, and collected with a ^ anchor, so the "how to read it"
    # text below can quote the grep command without the grep finding itself.
    echo "VGL-RESULT  $NODE | $DRIVER | $CARD | $REND"
)
fi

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
echo "    grep -H '^VGL-RESULT' slurm/logs/glprobe-*.out | sort -t- -k2 -n"
echo "===================================================================="
