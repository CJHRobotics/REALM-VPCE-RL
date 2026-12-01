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
# RUN IT ON THE LOGIN NODE. Not a preference -- it is where the disk is, and
# it took a detour to establish:
#
#   * converting the OCI layers to a .sif is mksquashfs over ~3 GB of
#     unpacked rootfs, with the .sif written beside it, so the peak is
#     ~3.5 GB of scratch;
#   * the 1080 Ti nodes have about 1 GB free on /tmp -- measured on two of
#     them -- and no /scratch, /localscratch or /local at all;
#   * `sbatch --tmp=8G` is REFUSED AT SUBMISSION ("Temporary disk
#     specification can not be satisfied"), so SLURM does track TmpDisk here
#     and no node has that much. Not a pending job: a no;
#   * $HOME has the room and is the wrong place for it. NFS, quota-limited
#     by the quota that filled when a venv was built inside the image, and
#     `df` reports the filesystem rather than the quota, so no pre-check
#     there means anything.
#
# So: the login node, once per image tag, which is where the first pull got
# through the unpack and into mksquashfs. Ten antisocial minutes.
#
# Usage:
#   bash container/pull.sh                      # the pinned tag
#   FORCE=1 bash container/pull.sh              # replace an existing .sif
#   REALM_IMAGE_TAG=r2025a-rl2 bash container/pull.sh
#
# Minutes with no output in the middle, so run it under tmux if the
# connection might drop:
#
#   tmux new -d -s sifpull 'cd ~/REALM-VPCE-RL && bash container/pull.sh 2>&1 | tee ~/sifpull.log'
#   tmux attach -t sifpull            # Ctrl-b d to detach again
#
# THE #SBATCH HEADER BELOW IS KEPT AND IS STILL CORRECT. --gres=gpu:1080Ti:1
# confines the job to nodes this account can use, which is what it was
# missing when job 650246 landed on a storage node and singularity stopped
# with "unknown userid 2281533". If the cluster ever gains local scratch,
# `sbatch container/pull.sh` works with no further edits; today it refuses
# for space, quickly and with the numbers.
#
# sbatch exports the submitting environment, so FORCE and REALM_IMAGE_TAG
# pass through there as written above. SUBMIT FROM THE REPO ROOT:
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
#SBATCH --gres=gpu:1080Ti:1
#SBATCH --exclude=GPU9,GPU22
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#
# --gres IS HERE TO CONSTRAIN THE NODE, not because this job needs a GPU. It
# does not: it unpacks and compresses an archive and never opens a GL or CUDA
# context. I left it out for exactly that reason, and that was wrong.
#
# Without it the job is eligible for every node in the partition, including
# storage and infrastructure nodes where this account does not exist. Job
# 650246 landed on one and singularity stopped with
#
#     FATAL: Couldn't determine user account information: user: unknown
#            userid 2281533
#
# -- getpwuid() failing because the node had no such user. Being scheduled
# onto a node you have no access to is not a slow job, it is a job that
# cannot run, and it is not the scheduler's place to be asked.
#
# gpu:1080Ti:1 is the constraint every other job here already uses, so it
# selects from GPU3, GPU4, GPU6, GPU8, GPU9 and GPU22 -- the six this
# account demonstrably runs singularity on. It holds one card for the few
# minutes mksquashfs takes. That is the price of landing somewhere real.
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
#
# THE COST OF NO --gres, found the hard way: without it this job is eligible
# for nodes no job in this repo had ever touched, and at least one of them
# cannot resolve the account (see the getent check below). The GPU nodes are
# proven -- every render check, training run and probe has run singularity on
# them. So if a submission comes back "unknown userid", add the card back for
# this one job:
#
#     sbatch --gres=gpu:1080Ti:1 container/pull.sh
#
# which holds a 1080 Ti for the few minutes mksquashfs takes. That is a real
# cost and the reason it is not the default; it is also the one-line way out.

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
# So: try a list and take the first with room, NODE-LOCAL ONLY.
#
# $HOME was on that list and is not any more. It has the space -- 10 TB
# reported -- but it is NFS and it is quota-limited, by the same quota that
# filled when a venv was built inside the image, and `df` reports the
# filesystem rather than the quota so the pre-check cannot even see the
# limit that matters. Pushing five gigabytes through it twice to save a
# scheduling flag is the wrong trade, and the risk lands on the home
# directory every other piece of this work lives in.
#
# If neither local candidate has room the script now REFUSES and names
# --tmp, which is the scheduler's own answer to this question. A candidate
# that does not exist is skipped, which is how this stays honest about a
# filesystem layout nothing here actually knows.
# Peak need, measured rather than guessed: Webots R2025a installs to about
# 1.5-2 GB, the Ubuntu base with Mesa, python3.11 and VirtualGL adds ~0.8 GB,
# and singularity writes the .sif in the same directory before moving it --
# 430 MB for the r2025a image on disk. So ~3.5 GB, and 6 is that with margin.
# It was 8, which would have refused a login-node run that fits.
NEED_GB="${NEED_GB:-6}"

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
        /tmp)"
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

# CAN THIS NODE RESOLVE YOUR ACCOUNT? singularity calls getpwuid() to build
# the container's passwd entry, and if that fails it stops with
#
#     WARNING: Could not lookup the current user's information: user: unknown userid 2281533
#     FATAL:   Couldn't determine user account information: user: unknown userid 2281533
#
# which names nothing you can act on. It is not the image, not the disk and
# not this script: the node could not turn your UID into a user. Accounts
# here come from AD through SSSD -- the login shell shows the realm, as
# chamilton4@forest.usf.edu -- so a node whose SSSD is down, or that is not
# joined, cannot answer, and singularity cannot run there AT ALL.
#
# getent asks the same name service getpwuid() does, so this predicts it
# exactly, costs nothing, and runs before the download rather than after.
# A refusal is right here: there is no configuration under which the pull
# could then succeed.
if command -v getent >/dev/null 2>&1; then
    if ! getent passwd "$(id -u)" >/dev/null 2>&1; then
        {
            echo "ERROR: $(hostname -s 2>/dev/null || echo 'this node') cannot"
            echo "       resolve uid $(id -u) to an account, so singularity"
            echo "       will stop with 'unknown userid' before doing anything."
            echo
            echo "       This is the NODE, not the image and not this script."
            echo "       Accounts come from AD via SSSD; this one is not"
            echo "       answering. Nothing here can work around it."
            echo
            echo "       This should not happen now that the job asks for"
            echo "       gpu:1080Ti:1, which confines it to GPU3, GPU4, GPU6,"
            echo "       GPU8, GPU9 and GPU22. If it does, name one:"
            echo "         sbatch --nodelist=GPU4 container/pull.sh"
            echo
            echo "       If it fails on all of them, the login node works and"
            echo "       is the fallback -- bash container/pull.sh -- and the"
            echo "       node wants reporting to the admins."
        } >&2
        exit 1
    fi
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
        echo "       Every candidate is listed above with its free space."
        echo
        echo "       ASK THE SCHEDULER for it, which is the right fix:"
        echo "         sbatch --tmp=${NEED_GB}G container/pull.sh"
        echo "       --tmp is a minimum of free space in the node's TmpFS,"
        echo "       used as a scheduling constraint, so the job only lands"
        echo "       where it fits. It needs the cluster to track TmpDisk:"
        echo "         sinfo -N -h -o '%n %d' | sort -k2 -rn | head"
        echo "       A top row of 0 means it is not tracked, and then a"
        echo "       --tmp job PENDS instead of running -- check with"
        echo "         squeue -j <id> -o '%t %r'"
        echo
        echo "       Or lower the estimate, if you think it is too high:"
        echo "         NEED_GB=4 sbatch container/pull.sh"
        echo
        echo "       \$HOME is deliberately NOT a candidate: it has the space"
        echo "       but it is NFS and quota-limited, and df cannot see the"
        echo "       quota, so a pre-check there proves nothing."
        echo
        echo "       WHAT THIS NODE ACTUALLY HAS, writable and over ${NEED_GB} GB."
        echo "       If one of these is scratch or project space, build there:"
        echo "         SINGULARITY_TMPDIR=<path> sbatch container/pull.sh"
        echo "       and add it to pick_build_dir() so it is found next time."
        room_found=0
        while read -r avail mount; do
            [[ -n "$mount" && -d "$mount" && -w "$mount" ]] || continue
            printf '         %-30s %s GB free\n' "$mount" "$avail"
            room_found=1
        done < <(df -kP 2>/dev/null \
                 | awk -v need="$NEED_GB" \
                       'NR>1 && $4/1048576 >= need {printf "%d %s\n", $4/1048576, $6}' \
                 | sort -rn | head -12 || true)
        [[ "$room_found" == "1" ]] \
            || echo "         (nothing writable with room; see below)"
        echo
        echo "       If nothing here has room, the login node does -- it got"
        echo "       through the unpack and into mksquashfs on 2026-11-30."
        echo "       Ten antisocial minutes once per image tag is a smaller"
        echo "       problem than a home-quota blowout:"
        echo "         bash container/pull.sh"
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
