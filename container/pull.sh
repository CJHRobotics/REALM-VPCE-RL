#!/bin/bash
#
# Pull this repo's Webots image onto GAIVI, and say what arrived.
#
# There was no script for this -- the steps lived in container/README.md and
# were typed by hand, which is how the stale-image trap keeps being available:
# `singularity pull` over a tag it has seen before can serve the cached layers
# and hand back the OLD image, silently. That cost one debugging round where
# a fix had been built, pushed, pulled, and was not in the image being run.
#
# So this does three things the README could only ask you to remember:
#
#   1. reads the tag from container/image.env, the same file the job scripts
#      read, so what is pulled is what will be run;
#   2. clears that tag out of the singularity cache before pulling;
#   3. prints /etc/realm-image.json out of the RESULT -- the tag, commit and
#      build date baked in at build time. If that commit is not the one you
#      built, you are holding the wrong image and you know it now rather than
#      three jobs later.
#
# RUN IT AS A JOB. Converting the OCI layers to a .sif means mksquashfs over
# several GB of unpacked rootfs, single-threaded, for minutes. On the login
# node that is antisocial and slow -- the node is shared with everyone's
# editing and submitting. There is no GPU in this and no --gres, so it
# queues on CPU only and should start almost at once.
#
# Usage:
#   sbatch container/pull.sh                    # the pinned tag, on a node
#   FORCE=1 sbatch container/pull.sh            # replace an existing .sif
#   REALM_IMAGE_TAG=r2025a-rl2 sbatch container/pull.sh
#
#   bash container/pull.sh                      # still works, on this host
#
# sbatch exports the submitting environment by default, so FORCE and
# REALM_IMAGE_TAG pass through as written above. SUBMIT FROM THE REPO ROOT:
# the .sif is written beside container/, and the check below refuses to
# guess if it was submitted from somewhere else.
#
# FORCE=1 is required to overwrite a .sif that is already here. The images are
# ~430 MB and the whole point of tagging them is that two can sit side by side
# and be compared; silently replacing one would take away the baseline a
# render comparison is measured against.
#
#SBATCH --job-name=sifpull
#SBATCH --partition=general
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#
# NO --gres. This job unpacks and compresses an archive; it never opens a GL
# context or a CUDA context, so asking for a card would queue it behind the
# jobs that need one and hold the card while mksquashfs ran. It is the one
# piece of this pipeline that touches the image and wants no GPU at all.
#
# --mem IS RAM, AND RAM IS NOT THE CONSTRAINT. mksquashfs wants a gigabyte or
# two of it and has sixteen. What ran out on GPU22 in job 650245 was FREE
# DISK on /tmp -- 1 GB -- and no amount of --mem buys disk.
#
# SLURM's knob for that is `--tmp=<size>`: a minimum of free space in the
# node's TmpFS, used as a scheduling constraint, so the job only lands on a
# node that has it. It is NOT set here on purpose. It only works where the
# cluster tracks TmpDisk per node, and where it does not the job pends
# forever with Reason=Resources instead of failing in a way anyone would
# read as "this flag does nothing here". Check before relying on it:
#
#     sinfo -N -h -o '%n %d' | sort -k2 -rn | head
#
# %d is TmpDisk in MB, and the largest values come first. (An earlier
# version of this line read `sort -u -k2 -n | tail`, which prints NOTHING
# BUT THE HEADER: -h was missing, "TMP_DISK" sorts as numeric 0 under -k2
# -n, every node reporting 0 shares that key, and -u then keeps one line for
# the whole lot -- the header. A command that looks like it answered and did
# not is worse than one that errors.)
#
# A top row of 0 means the cluster is not tracking TmpDisk and --tmp cannot
# help. Nonzero means it can, and then:
#
#     sbatch --tmp=16G container/pull.sh
#
# Either way the script does not depend on it: pick_build_dir() below tries
# a list of directories and takes the first with room, ending at
# $HOME/.sing-build, which is NFS and slower but always there.

set -euo pipefail

# SLURM_SUBMIT_DIR under sbatch (the script is copied into /var/spool/slurmd
# and BASH_SOURCE points there), the script's own location otherwise.
REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"

# And CHECK it, which the job scripts do not need to: they only read things
# and fail visibly, while this one WRITES a 1 GB file and names it after the
# repo. Submitted from the wrong directory it would quietly deposit the image
# somewhere nothing looks for it, and resolve_sif would go on falling back to
# the old .sif with a NOTE that now reads as routine.
if [[ ! -f "$REPO_DIR/container/image.env" ]]; then
    echo "ERROR: $REPO_DIR has no container/image.env, so it is not the" >&2
    echo "       repo root. Submit from there:" >&2
    echo "         cd ~/REALM-VPCE-RL && sbatch container/pull.sh" >&2
    exit 1
fi
cd "$REPO_DIR"

# shellcheck disable=SC1091
source "$REPO_DIR/container/image.env"

SINGULARITY="${SINGULARITY:-/apps/singularity/bin/singularity}"
SIF="$REPO_DIR/webots_${REALM_IMAGE_TAG}.sif"
REF="docker://${REALM_IMAGE_REPO}:${REALM_IMAGE_TAG}"

# Singularity's default cache is under $HOME and the home quota on GAIVI is
# what filled when a venv was built inside the image. Keep it somewhere
# nameable so it can be cleared rather than guessed at.
#
# This one holds the COMPRESSED blobs, written once, so NFS costs little.
export SINGULARITY_CACHEDIR="${SINGULARITY_CACHEDIR:-$HOME/.sing-cache}"

# THE BUILD DIRECTORY IS THE EXPENSIVE ONE. The layers are unpacked into it
# in full, then mksquashfs compresses them back out of it and writes the
# .sif there before moving it to the destination -- so the peak is the whole
# rootfs plus the image, and for Webots that is several GB.
#
# It was /tmp, on the grounds that /tmp is local disk and $HOME is NFS. Both
# true, and not enough: job 650245 landed on GPU22, where /tmp had 1 GB
# free. A compute node's /tmp is small and it is shared with every other job
# on the node, so its free space is not a property of the cluster -- it is
# whatever the neighbours left.
#
# So: try a list and take the first with room. A candidate that does not
# exist is skipped, which is how this stays honest about a filesystem layout
# nothing here actually knows. $HOME is last because it is NFS and
# quota-limited -- the quota that filled when a venv was built inside the
# image -- but it is the one place that is always there.
NEED_GB="${NEED_GB:-8}"

# Free GB on the filesystem holding $1, or empty if it cannot be read. One
# helper, so every figure printed below rounds the same way; the header and
# the pre-check used %.0f and %d and disagreed with each other by a gigabyte
# on the same directory, which read as the number changing.
avail_gb() {
    [[ -d "$1" ]] || return 0
    df -k "$1" 2>/dev/null | awk 'NR==2 {printf "%d", $4/1048576}' || true
}

# First candidate with NEED_GB free; failing that, the roomiest of them, so
# the error below can say how far short the best case was.
pick_build_dir() {
    local c free best='' best_free=-1
    for c in "$@"; do
        [[ -n "$c" ]] || continue
        # Create it only where the PARENT already exists. `mkdir -p
        # /scratch/$USER` on a node with no /scratch would either fail
        # harmlessly or, with permission, leave a stray top-level directory
        # behind on someone else's machine.
        if [[ ! -d "$c" && -d "$(dirname "$c")" && -w "$(dirname "$c")" ]]; then
            mkdir -p "$c" 2>/dev/null || true
        fi
        [[ -d "$c" && -w "$c" ]] || continue
        free="$(avail_gb "$c")"
        [[ -n "$free" ]] || continue
        echo "  tried $c: ${free} GB free" >&2
        if [[ "$free" -ge "$NEED_GB" ]]; then
            printf '%s' "$c"
            return 0
        fi
        if [[ "$free" -gt "$best_free" ]]; then
            best="$c"; best_free="$free"
        fi
    done
    printf '%s' "$best"
    return 0
}

if [[ -z "${SINGULARITY_TMPDIR:-}" ]]; then
    echo "choosing a build directory with at least ${NEED_GB} GB:"
    SINGULARITY_TMPDIR="$(pick_build_dir \
        "${SLURM_TMPDIR:-}" \
        "${SCRATCH:-}" \
        "/scratch/$USER" \
        "/localscratch/$USER" \
        "/local/$USER" \
        /tmp \
        "$HOME/.sing-build")"
    if [[ -z "$SINGULARITY_TMPDIR" ]]; then
        echo "ERROR: no writable build directory found at all." >&2
        echo "       SINGULARITY_TMPDIR=/path/with/room sbatch container/pull.sh" >&2
        exit 1
    fi
fi
mkdir -p "$SINGULARITY_TMPDIR"
export SINGULARITY_TMPDIR

if [[ ! -x "$SINGULARITY" ]]; then
    echo "ERROR: no singularity at $SINGULARITY." >&2
    echo "       This script is for GAIVI. On another host, set SINGULARITY." >&2
    exit 1
fi

echo "===================================================================="
echo "image : $REF"
echo "to    : $SIF"
echo "cache : $SINGULARITY_CACHEDIR"
echo "build : $SINGULARITY_TMPDIR  ($(avail_gb "$SINGULARITY_TMPDIR") GB free, need ${NEED_GB})"
echo "dest  : $(dirname "$SIF")  ($(avail_gb "$(dirname "$SIF")") GB free)"
# An if, not a ${:+}${:-} pair: with the variable SET, `:+` gives the
# message and `:-` then gives the VALUE, so the job id printed twice.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    echo "where : node $(hostname -s 2>/dev/null || echo '?'), job $SLURM_JOB_ID"
else
    echo "where : $(hostname -s 2>/dev/null || echo '?') -- NOT a SLURM job."
    echo "        sbatch container/pull.sh keeps the mksquashfs off the login node."
fi
echo "===================================================================="

if [[ -f "$SIF" ]]; then
    if [[ "${FORCE:-0}" != "1" ]]; then
        echo "ERROR: $SIF already exists." >&2
        echo "       FORCE=1 to replace it, or bump REALM_IMAGE_TAG in" >&2
        echo "       container/image.env and pull that instead -- which is" >&2
        echo "       preferable, because it keeps this image as a baseline." >&2
        exit 1
    fi
    echo "removing the existing $(basename "$SIF") (FORCE=1)"
    rm -f "$SIF"
fi

# The cache is the whole reason a reused tag can serve a stale image. Clearing
# the blob cache for this pull makes the fetch authoritative. It is not the
# same as deleting the .sif: both have to go, which is what the README's
# two-line incantation was for.
if [[ -d "$SINGULARITY_CACHEDIR" ]]; then
    echo "clearing the singularity blob cache"
    "$SINGULARITY" cache clean --force >/dev/null 2>&1 \
        || rm -rf "$SINGULARITY_CACHEDIR"
fi

# STOP BEFORE THE DOWNLOAD, not after. This was a warning, which is the
# wrong call: the layers are fetched first and the unpack fails afterwards,
# so a run that was never going to fit still costs the whole download and
# then dies with a disk-space error from inside mksquashfs -- which is not
# obviously about disk space when you read it.
AVAIL_GB="$(avail_gb "$SINGULARITY_TMPDIR")"
if [[ -n "$AVAIL_GB" && "$AVAIL_GB" -lt "$NEED_GB" ]]; then
    {
        echo "ERROR: $SINGULARITY_TMPDIR has ${AVAIL_GB} GB free, and the"
        echo "       build needs about ${NEED_GB}. Webots unpacks to several GB"
        echo "       and the .sif is written there before being moved."
        echo
        echo "       Every candidate is listed above with its free space. A"
        echo "       compute node's /tmp is shared with the other jobs on it,"
        echo "       so this is not the same node to node."
        echo
        echo "       Point it somewhere with room:"
        echo "         SINGULARITY_TMPDIR=\$HOME/.sing-build sbatch container/pull.sh"
        echo "       or lower the estimate if you believe it:"
        echo "         NEED_GB=4 sbatch container/pull.sh"
        echo
        echo "       On \$HOME, df reports the FILESYSTEM and not your quota,"
        echo "       so it can look roomy and still refuse partway through."
    } >&2
    exit 1
fi

# "Creating SIF file..." IS SILENT AND IT IS NOT HUNG. After the layers
# unpack, singularity runs mksquashfs over the whole rootfs -- several GB
# once Webots is in it -- single-threaded, with no progress output and no
# further log line until it finishes. Several minutes on a login node is
# normal, and it looked enough like a hang to stop a run and ask.
#
# To check from another shell that it is working rather than stuck:
#   ps -o pid,etime,pcpu,args -u "$USER" | grep -i mksquashfs
# ~100% CPU means it is compressing. The source is under
# /tmp/build-temp-*/rootfs, and `du -sh` on it says how much is left to do.
echo
echo "Pulling. The layer copy reports progress; the 'Creating SIF file...'"
echo "step afterwards prints NOTHING for several minutes while mksquashfs"
echo "compresses a few GB. That is not a hang -- let it finish."
echo
"$SINGULARITY" pull "$SIF" "$REF"

echo
echo "--- what arrived ---"
ls -lh "$SIF"
STAMP="$("$SINGULARITY" exec "$SIF" cat /etc/realm-image.json 2>/dev/null || true)"
if [[ -n "$STAMP" ]]; then
    echo "stamp: $STAMP"
    echo
    echo "Check the commit above against what you built. If it is not the one,"
    echo "the registry served something older and nothing downstream will say so."
else
    echo "stamp: NONE -- this image predates /etc/realm-image.json."
    echo "       It will still run; it just cannot tell you what it is."
fi

echo
echo "Verify it on a compute node before trusting it with a long run:"
echo "  EMAIL_TO=you@usf.edu sbatch slurm/render_check.sh circ_lm8_r3"
echo
echo "And for the CUDA path, which is what the driver split was for:"
echo "  REALM_DEVICE=cuda EMAIL_TO=you@usf.edu sbatch slurm/render_check.sh circ_lm8_r3"
