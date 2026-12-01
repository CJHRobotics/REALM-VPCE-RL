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
# Usage:
#   bash container/pull.sh                      # the pinned tag
#   REALM_IMAGE_TAG=r2025a-rl2 bash container/pull.sh
#   FORCE=1 bash container/pull.sh              # replace an existing .sif
#
# FORCE=1 is required to overwrite a .sif that is already here. The images are
# ~430 MB and the whole point of tagging them is that two can sit side by side
# and be compared; silently replacing one would take away the baseline a
# render comparison is measured against.
#
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

# shellcheck disable=SC1091
source "$REPO_DIR/container/image.env"

SINGULARITY="${SINGULARITY:-/apps/singularity/bin/singularity}"
SIF="$REPO_DIR/webots_${REALM_IMAGE_TAG}.sif"
REF="docker://${REALM_IMAGE_REPO}:${REALM_IMAGE_TAG}"

# Singularity's default cache is under $HOME and the home quota on GAIVI is
# what filled when a venv was built inside the image. Keep it somewhere
# nameable so it can be cleared rather than guessed at.
export SINGULARITY_CACHEDIR="${SINGULARITY_CACHEDIR:-$HOME/.sing-cache}"

if [[ ! -x "$SINGULARITY" ]]; then
    echo "ERROR: no singularity at $SINGULARITY." >&2
    echo "       This script is for GAIVI. On another host, set SINGULARITY." >&2
    exit 1
fi

echo "===================================================================="
echo "image : $REF"
echo "to    : $SIF"
echo "cache : $SINGULARITY_CACHEDIR"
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
