#!/bin/bash
#
# Does `--nv` take the container's software OpenGL away?
#
# Job 648949 trained at 4.6-18.5 s per environment step where the same arena
# has done 0.10 s. It was the first training run with REALM_DEVICE=cuda, so
# the first with `--nv` on a software-rendered job, and every slow second was
# inside Webots' own step: `sim 10.7 + image 0.0 + hog 0.0 + encode 0.0`.
# Nothing slowed the network down; the simulator slowed down.
#
# THE MECHANISM THIS TESTS. `--nv` is not a CUDA switch. Singularity reads
# /etc/singularity/nvliblist.conf, and that list is not only libcuda and
# libnvidia-ml -- it also names libGL, libGLX, libGLX_nvidia, libGLdispatch,
# libEGL and libOpenGL. Every one it finds on the host is bind-mounted into
# /.singularity.d/libs in the container, and that directory goes on
# LD_LIBRARY_PATH. The dynamic linker searches LD_LIBRARY_PATH BEFORE
# /etc/ld.so.cache and before /usr/lib/x86_64-linux-gnu, so the host's NVIDIA
# GL stack shadows the Mesa one this image installs with libgl1-mesa-glx.
#
# Which is why the image's two pins may not save it. LIBGL_ALWAYS_SOFTWARE=1
# and GALLIUM_DRIVER=llvmpipe are MESA variables. If the GL entry points now
# come from NVIDIA's GLVND dispatch, Mesa is never asked and the pins have
# nothing to act on.
#
# What happens next depends on the node, because the host libraries do:
#
#   * GLVND falls back to the Mesa vendor and nothing changes.
#   * It fails outright -- "FATAL: Webots could not initialize the rendering
#     system", which is job 637598, on GPU4.
#   * GLX loses DIRECT rendering, and every GL call is marshalled through the
#     X protocol to be rasterised in the X server instead of in process.
#     That is a 10-100x on every single frame.
#
# The third is the one that looks like job 648949, and the giveaway is
# uniformity. Contention is spiky: the GPU6 render check, also under `--nv`,
# ran 17 of 19 captures at ~165 ms with two outliers at 4.8 s and 6.3 s. A
# broken GL path is slow on every frame, and 648949's first nine steps were
# ALL slow -- with REALM_SLOW_STEP=2.0 only steps over two seconds print, so
# there were no fast ones hiding between them.
#
# THIS SCRIPT CHANGES NOTHING. It sets no variable any job reads, it cannot
# stop a job, and no job calls it. That restraint is the point: gl_info() in
# _webots_env.sh was a pre-flight glxinfo probe with the authority to clear
# GPU_ARGS, and when it lost a race for a display number it did not report
# software rendering, it CAUSED it. Four jobs and two days. Read the comment
# where it used to be. This reports and stops.
#
# Usage, and the node matters -- that is half of what is being asked:
#   bash slurm/gl_probe.sh                                    # here, now
#   srun --nodelist=GPU4 --gres=gpu:1 --time=00:10:00 bash slurm/gl_probe.sh
#   sbatch --nodelist=GPU4 slurm/gl_probe.sh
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

# SLURM_SUBMIT_DIR first, exactly as the other five job scripts do it.
# sbatch COPIES the script to /var/spool/slurmd/job<N>/slurm_script before
# running it, so BASH_SOURCE[0] points there and "$(dirname)/.." resolves to
# /var/spool/slurmd -- which is how job 649004 died looking for
# /var/spool/slurmd/slurm/_webots_env.sh. The BASH_SOURCE form is the
# fallback, for `bash slurm/gl_probe.sh` where there is no submit dir.
REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"
# shellcheck disable=SC1091
source "$REPO_DIR/slurm/_webots_env.sh"
resolve_sif

SINGULARITY="${SINGULARITY:-/apps/singularity/bin/singularity}"

echo "===================================================================="
echo "GL probe   node $(hostname -s 2>/dev/null || echo unknown)   job ${SLURM_JOB_ID:-local}"
echo "image      $SIF"
echo "driver     $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || echo 'not reported')"
echo "card       $(nvidia-smi -L 2>/dev/null | head -1 || echo 'none reported')"
echo "===================================================================="

if [[ ! -x "$SINGULARITY" ]]; then
    echo "ERROR: no singularity at $SINGULARITY. This script is for GAIVI." >&2
    exit 1
fi
if [[ ! -f "$SIF" ]]; then
    echo "ERROR: no image at $SIF.  bash container/pull.sh" >&2
    exit 1
fi

# --------------------------------------------------------------- question 1
# Which GL libraries does --nv actually put in the container? This needs no
# display, no GPU allocation and no Webots, and it is the structural half of
# the answer: if libGL.so.1 is in that directory, the shadowing is real on
# this cluster whatever else happens below.
echo
echo "--- 1. what --nv mounts, beyond CUDA -------------------------------"
echo "/.singularity.d/libs, GL entries only:"
"$SINGULARITY" exec --nv "$SIF" \
    sh -c 'ls /.singularity.d/libs 2>/dev/null | grep -iE "^lib(GL|EGL|GLX|GLdispatch|OpenGL)" || echo "  (none -- --nv mounted no GL libraries)"' \
    2>/dev/null | sed 's/^/  /' || echo "  (could not list)"
echo
echo "the CUDA entries, for contrast:"
"$SINGULARITY" exec --nv "$SIF" \
    sh -c 'ls /.singularity.d/libs 2>/dev/null | grep -iE "^lib(cuda|nvidia-ml)" || echo "  (none)"' \
    2>/dev/null | sed 's/^/  /' || echo "  (could not list)"

# --------------------------------------------------------------- question 2
# Which libGL does the linker resolve for Webots itself? `ldd` answers from
# the same search order the real process uses, so this is not a guess about
# precedence -- it is the precedence.
echo
echo "--- 2. which libGL Webots links against ----------------------------"
for mode in without with; do
    args=()
    if [[ "$mode" == with ]]; then args=(--nv); fi
    echo "$mode --nv:"
    "$SINGULARITY" exec "${args[@]+"${args[@]}"}" "$SIF" \
        sh -c 'ldd /usr/local/webots/bin/webots-bin 2>/dev/null \
               | grep -iE "libGL|libEGL|libGLX|libGLdispatch" \
               | sed "s/^[[:space:]]*/    /" \
               || echo "    (webots-bin not where expected; try: ls /usr/local/webots/bin)"' \
        2>/dev/null || echo "    (exec failed)"
done

# --------------------------------------------------------------- question 3
# And what does GL itself report, under a display, which is the only test
# that exercises vendor selection. `direct rendering: No` is the finding --
# that is the 10-100x, and llvmpipe in process always says Yes.
#
# The display number comes from the job id, never `xvfb-run -a`: two jobs
# racing for a display is what made gl_info() fail, and its failures are the
# reason this script has no authority over anything.
XVFB_DISPLAY=$(( 300 + (${SLURM_JOB_ID:-0} % 90) ))
echo
echo "--- 3. what GL reports, on display :$XVFB_DISPLAY ----------------------------"
for mode in without with; do
    args=()
    if [[ "$mode" == with ]]; then args=(--nv); fi
    echo "$mode --nv:"
    "$SINGULARITY" exec "${args[@]+"${args[@]}"}" "$SIF" \
        xvfb-run -n "$XVFB_DISPLAY" -s "-screen 0 320x240x24" \
        sh -c 'glxinfo -B 2>&1 | grep -iE "direct rendering|renderer string|OpenGL version|Vendor|Device:" | sed "s/^/    /"' \
        2>/dev/null || echo "    (glxinfo failed -- which is itself an answer: see job 637598)"
    XVFB_DISPLAY=$(( XVFB_DISPLAY + 1 ))
done

echo
echo "===================================================================="
echo "HOW TO READ IT"
echo
echo "  Section 1 lists GL libraries  -> --nv is shadowing the image's Mesa."
echo "  Section 2 resolves libGL to /.singularity.d/libs  -> confirmed, for"
echo "            the Webots binary specifically."
echo "  Section 3 'direct rendering: No' under --nv, or a renderer that is"
echo "            not llvmpipe  -> THIS is the 40-180x of job 648949, and"
echo "            REALM_DEVICE=cuda cannot be used with software rendering"
echo "            on this node until it is dealt with."
echo
echo "  All three the same with and without --nv  -> the GL stack is fine"
echo "  here and job 648949 was node contention. Check 'Sharing' in the"
echo "  train_rl.sh header of the next slow run."
echo "===================================================================="
