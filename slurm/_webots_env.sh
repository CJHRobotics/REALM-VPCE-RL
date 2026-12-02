# Shared setup for the Webots jobs. Source, do not execute.
#
# Resolves the Python that Webots will launch the controller with, makes it
# visible inside the Singularity image, and checks it actually works there
# before a world is loaded.
#
# The container supplies Webots, Xvfb and Mesa. It does NOT supply the Python
# packages -- those come from a conda environment on the host, built with
# Python 3.11 to match the image's own interpreter. This repo's environment is
# `realm-vpce-rl`; the place-field paper's `realm-vpce` is deliberately left
# alone, so an upgrade here cannot change the environment its results came
# from. An earlier version of
# these scripts built a second venv inside the container on the theory that
# wheels should link against container libraries; in practice that duplicated
# several GB (torch alone is ~3 GB), filled the home quota, and bought
# nothing that the preflight below does not verify directly.
#
# DEFINE EACH FUNCTION EXACTLY ONCE. This file carried three stacked copies of
# write_runtime_ini and gpu_args, newest first, because two successive
# fixes were prepended instead of replacing the body they fixed. Bash keeps the
# LAST definition, so both fixes were dead code and the original -- the one
# they were written to correct -- was the one that actually ran, for weeks.

CONDA_ENV_NAME="${CONDA_ENV_NAME:-realm-vpce-rl}"

# THE ONLY CARD THIS REPO SUPPORTS, decided 2026-11-30: the GTX 1080 Ti
# nodes -- GPU3, GPU4, GPU6, GPU8, GPU9 and GPU22 at the time of writing,
# which SLURM reports as `gpu:1080Ti:4` and `gpu:1080Ti:8`.
#
# The four Webots job scripts ask for it positively, `--gres=gpu:1080Ti:1`,
# which replaced
#
#     --gres=gpu:1 --exclude=GPU1,GPU2,GPU45,GPU46,GPU47,GPU48,GPU49,GPU53
#
# An exclusion list has to be edited every time the cluster gains a card,
# and until then it silently lets a job onto one; and that list's stated
# reason -- "this one renders through GLX" -- stopped being true when the
# renderer went to software, so it was excluding the compute-only cards for
# a property nothing used while leaving the slow nodes in. A GRES TYPE
# request inverts both failures: a new 1080 Ti node is picked up for free
# and a new anything-else is kept out for free.
#
# It cannot be a variable in those headers. sbatch parses `#SBATCH` lines
# before any shell runs, so the string is literal in each of the four and
# this is the runtime half of the pair -- its job is to say so when they
# disagree, which is what check_card() below is for.
REALM_CARD_MATCH="${REALM_CARD_MATCH:-1080 Ti}"

# The same card as SLURM spells it, which is NOT the same string. nvidia-smi
# says "NVIDIA GeForce GTX 1080 Ti"; sinfo says `gpu:1080Ti:4`. One space,
# and matching the wrong one against the wrong source silently selects
# nothing. Hence two constants, side by side, rather than one that is subtly
# wrong half the time.
REALM_GRES_MATCH="${REALM_GRES_MATCH:-1080Ti}"

# Is this node's card the supported one? REPORTS, never refuses. A job that
# has reached this point has already been scheduled and has the node; the
# useful thing is a line in the log saying the measurement is not comparable
# with the others, not a dead job. (And see the gravestone of gl_info() for
# what happens when a check here is given authority.)
check_card() {
    local name
    name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null \
            | head -1 || true)"
    if [[ -z "$name" ]]; then
        echo "  card: nvidia-smi reported none"
        return 0
    fi
    if printf '%s' "$name" | grep -qi -- "$REALM_CARD_MATCH"; then
        echo "  card: $name"
        return 0
    fi
    echo "  card: $name"
    echo "  WARNING: this repo supports '$REALM_CARD_MATCH' nodes only, and"
    echo "           timings from this one are not comparable with the rest."
    echo "           The job scripts ask for --gres=gpu:1080Ti:1; something"
    echo "           overrode it (a --nodelist, or an sbatch --gres)."
    return 0
}

# THE RENDERER, DEFAULTED IN ONE PLACE. Nine sites across five scripts each
# wrote "${REALM_RENDER}", which spelled the default out nine times
# and pinned it in none -- the same shape of problem resolve_sif() below was
# written to fix for the image. Everything now reads $REALM_RENDER and this
# line is the only thing that decides what it is when the caller says
# nothing.
#
# DEFAULT CHANGED 2026-12-02: software -> vgl.
#
# What that buys: vgl renders on the card through EGL at roughly 22 ms per
# collected position against llvmpipe's 1154 ms on a 32-core node, so a
# collection is under an hour rather than over a day, and the walltime stops
# being the binding constraint.
#
# WHAT IT COSTS, AND IT IS NOT SMALL. A dataset collected under one renderer
# is not comparable with one collected under another: the renderer decides
# the pixels, the pixels decide the descriptors, and the descriptors decide
# the place fields. Every dataset in this repo before today was software.
# Mixing a vgl arena with a software one in the same comparison is a
# confound, not a convenience. The switch is deliberate and lands with a
# re-collection of all four r = 15 arenas, which is the only honest moment
# to make it.
#
# THERE IS STILL NO RENDERER CHECK. Nothing verifies after the fact that the
# card was actually used -- a silent fall back to software produces a dataset
# of exactly the right shape, 25x slower, and nothing downstream notices. The
# job log prints the renderer it asked for on its "Render :" line, and
# render_check.sh is the way to confirm the frames are real before committing
# a long run to it.
#
# REALM_RENDER=software restores the old behaviour for a comparison run.
REALM_RENDER="${REALM_RENDER:-vgl}"
export REALM_RENDER


# Which .sif to run, named in one place. Four job scripts each defaulted to
# "$REPO_DIR/webots_r2025a.sif", so the image this repo runs on was named in
# four files and pinned in none.
#
# container/image.env holds the registry path and the tag, and
# container/pull.sh reads the same file -- so what gets pulled and what gets
# run cannot drift apart.
#
# WEBOTS_SIF still wins outright, which is how two images get compared.
#
# The fallback matters more than it looks. The driver fix below needs no new
# image, so a tree that has been updated but not re-pulled should keep
# running on the .sif already on disk rather than refuse to start -- with a
# line in the log saying what it fell back to.
resolve_sif() {
    if [[ -n "${WEBOTS_SIF:-}" ]]; then
        SIF="$WEBOTS_SIF"
        return 0
    fi
    local env_file="$REPO_DIR/container/image.env"
    if [[ -f "$env_file" ]]; then
        # shellcheck disable=SC1090
        source "$env_file"
    fi
    SIF="$REPO_DIR/webots_${REALM_IMAGE_TAG:-r2025a}.sif"
    [[ -f "$SIF" ]] && return 0

    local legacy
    for legacy in "$REPO_DIR/webots_r2025a.sif" "$REPO_DIR"/webots_*.sif; do
        [[ -f "$legacy" ]] || continue
        echo "NOTE: $(basename "$SIF") is not here; using $(basename "$legacy")."
        echo "      Pull the pinned image when you need the tag it names:"
        echo "        bash container/pull.sh"
        SIF="$legacy"
        return 0
    done
    # Nothing on disk at all. Leave SIF at the pinned name, so each job
    # script's own [[ -f "$SIF" ]] check names the file that SHOULD be there.
    return 0
}
resolve_python() {
    if [[ -n "${REALM_PY:-}" ]]; then
        PYTHON_BIN="$REALM_PY"
        return
    fi
    local base
    base="$(conda info --base 2>/dev/null || echo /apps/anaconda3)"
    # shellcheck disable=SC1091
    source "$base/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV_NAME"
    PYTHON_BIN="${CONDA_PREFIX:?conda activate $CONDA_ENV_NAME failed}/bin/python3"
}

# Singularity auto-mounts $HOME, $PWD and /tmp but nothing else, so a conda
# environment living under, say, /apps is invisible inside the image unless
# bound. Only ever bind a NON-system top-level directory: binding /usr or
# /lib mounts the host's system tree over the container's own and destroys
# it -- the visible symptom is singularity failing to open /bin/sh.
SYSTEM_DIRS=" /usr /bin /sbin /lib /lib64 /etc /var /proc /sys /dev / "

container_binds() {
    BINDS=()
    local top
    top="/$(printf '%s' "${PYTHON_BIN#/}" | cut -d/ -f1)"
    case "$PYTHON_BIN" in
        "$HOME"/*|/tmp/*|"$REPO_DIR"/*)
            return 0 ;;                     # auto-mounted already
    esac
    if [[ " $SYSTEM_DIRS " == *" $top "* ]]; then
        echo "ERROR: $PYTHON_BIN lives under the system directory $top." >&2
        echo "       Binding that into the image would overwrite the" >&2
        echo "       container's own system tree. Point REALM_PY at a conda" >&2
        echo "       environment instead." >&2
        return 1
    fi
    BINDS=(--bind "$top")
    return 0
}

# What image is this, actually? The .sif is pulled by hand and a reused tag
# can hand back cached layers, so "which image ran" has been answerable only
# by inference. Every image built since 2026-11-30 carries its tag, commit and
# build date in /etc/realm-image.json, and every job log now prints it. This
# is what the retired webots_smoke.sh was reaching for at stage 1b when it
# listed the Qt xcb packages, done where it cannot be forgotten.
image_stamp() {
    local stamp=''
    # `|| true` is load-bearing. A failing command substitution carries its
    # status to the ASSIGNMENT, and every job script here runs under
    # `set -e`, so without it an image that has no stamp does not print
    # "NONE" -- it kills the job, before Webots is ever launched. Which is
    # to say: the stamp would have broken every run on exactly the image it
    # was added to identify.
    stamp="$("$SINGULARITY" exec "$SIF" cat /etc/realm-image.json 2>/dev/null || true)"
    if [[ -z "$stamp" ]]; then
        echo "  image stamp: NONE -- this image predates the stamp."
        echo "               Rebuild and re-pull (bash container/pull.sh) if"
        echo "               you need to know which image this is."
        return 0
    fi
    echo "  image stamp: $stamp"
    return 0
}

# Fail here, clearly, rather than inside Webots. A missing interpreter or an
# unimportable binding surfaces from Webots as a controller that exits
# immediately with no useful message.
# WHERE vglrun IS, WHICH IS NOT ON PATH. VirtualGL's .deb unpacks under
# /opt/VirtualGL and adds nothing to PATH, so `vglrun` is not a command even
# in an image that contains it. Nothing in container/Dockerfile extended PATH
# either -- it sets WEBOTS_HOME's bin and no more.
#
# That is half of why REALM_RENDER=vgl had never produced a frame, and the
# half that made it look like a hardware answer: the survey of 2026-11-30
# came back "no renderer" from six 1080 Ti nodes on driver 530.30.02, which
# reads as "EGL does not work on this card" and was nothing of the kind. The
# other half was __GLX_VENDOR_LIBRARY_NAME, fixed in gpu_args().
#
# An absolute path rather than a PATH lookup, because the .deb's layout is
# the thing that is actually stable here. VGL_BIN overrides for an image that
# puts it somewhere else.
vglrun_path() {
    printf '%s' "${VGL_BIN:-/opt/VirtualGL/bin/vglrun}"
}

# CAN THIS NODE RESOLVE YOUR ACCOUNT? singularity calls getpwuid() to build
# the container's passwd entry, and when the node cannot answer it stops with
#
#     WARNING: Could not lookup the current user's information: user: unknown userid 2281533
#     FATAL:   Couldn't determine user account information: user: unknown userid 2281533
#
# which names nothing actionable. Accounts here come from AD through SSSD --
# the login shell shows the realm, chamilton4@forest.usf.edu -- so a node
# whose SSSD is not answering cannot run ANY container, and that is a
# property of the node, not of the image or the job.
#
# Measured 2026-11-30: GPU9 and GPU22 both fail this way. Every section of
# gl_probe.sh failed on GPU9 (jobs 650497, 650498) while GPU3, GPU4, GPU6 and
# GPU8 ran the same .sif from the same NFS path without complaint. It is
# almost certainly also what killed the pull job that landed outside the
# 1080 Ti set.
#
# getent asks the same name service getpwuid() does, so this predicts the
# failure exactly and costs nothing. It FAILS the preflight, because there is
# no configuration under which the job could then run.
check_account() {
    command -v getent >/dev/null 2>&1 || return 0
    getent passwd "$(id -u)" >/dev/null 2>&1 && return 0
    {
        echo "  ERROR: $(hostname -s 2>/dev/null || echo 'this node') cannot"
        echo "         resolve uid $(id -u) to an account. singularity will"
        echo "         stop with 'unknown userid' before loading a world."
        echo
        echo "         THE NODE, not the image and not this job. Accounts come"
        echo "         from AD via SSSD and this one is not answering; nothing"
        echo "         here can work around it."
        echo
        echo "         Known bad as of 2026-11-30: GPU9, GPU22. The Webots job"
        echo "         scripts exclude them. If this fires on another node,"
        echo "         add it there and tell the admins -- it affects every"
        echo "         container job on that machine, not just this one."
    } >&2
    return 1
}

preflight() {
    echo "--- preflight: $PYTHON_BIN inside the image ---"
    check_account || return 1
    image_stamp
    check_card

    # vglrun lives in the image, not on the host, and only images built since
    # e9c03ea have it. Without this check REALM_RENDER=vgl fails as a bare
    # exec error from inside singularity, naming neither vglrun nor the image.
    #
    # Tests the PATH it will actually be invoked by, not `command -v vglrun`.
    # That was the old check and it would have failed on a correctly built
    # image too, because /opt/VirtualGL/bin is not on PATH -- see
    # vglrun_path() above.
    if [[ "${REALM_RENDER}" == "vgl" ]]; then
        local vgl_bin
        vgl_bin="$(vglrun_path)"
        if "$SINGULARITY" exec "$SIF" test -x "$vgl_bin"; then
            echo "  vglrun present at $vgl_bin"
        else
            echo "  ERROR: REALM_RENDER=vgl but no vglrun at $vgl_bin" >&2
            echo "         inside $(basename "$SIF")." >&2
            echo "         The r2025a tag predates the VirtualGL layer" >&2
            echo "         entirely. Build this repo's own image and pull it:" >&2
            echo "           gh workflow run build-webots-image.yml -f tag=r2025a-rl1" >&2
            echo "           bash container/pull.sh" >&2
            echo "         VGL_BIN=/path/to/vglrun if it is elsewhere." >&2
            return 1
        fi
    fi

    # GPU_ARGS so "cuda" below reports what the RUN sees; without them the
    # container has no driver and the line is misleading. REALM_DEVICE is
    # passed in so the check can FAIL when cuda was asked for and is not
    # there -- which, until the driver was unwelded from the GL overrides,
    # was every single time.
    "$SINGULARITY" exec "${BINDS[@]+"${BINDS[@]}"}" "${GPU_ARGS[@]+"${GPU_ARGS[@]}"}" \
        --env REALM_DEVICE="${REALM_DEVICE:-cpu}" \
        "$SIF" "$PYTHON_BIN" - <<'PYCHK'
import os
import sys
print('  python', sys.version.split()[0], 'at', sys.executable)
missing = []
# Collection needs the first group; RL training needs the second. A missing
# package surfaces from Webots as a controller that exits with no message, so
# check here where the failure can say what is wrong.
for m in ('numpy', 'pandas', 'h5py', 'cv2', 'matplotlib', 'PIL', 'tqdm',
          'torch', 'gymnasium', 'stable_baselines3'):
    try:
        __import__(m)
    except Exception as e:
        missing.append(f'{m} ({e.__class__.__name__})')

want = os.environ.get('REALM_DEVICE', 'cpu').lower()
try:
    import torch
    # is_available() is NOT the question. pick_device() in
    # realm_tools/place_cell_lib/rules.py says why, at length and from
    # experience: counting devices and reading their properties both succeed
    # on a card that cannot give THIS process a context, and the first real
    # ALLOCATION is what fails. On the fit that allocation came a minute
    # later and seven gigabytes in, so the run died long after it could have
    # chosen differently (job 635169). One float costs nothing and asks the
    # question properly.
    seen = torch.cuda.is_available()
    have, why = False, 'no card visible (is --nv bound?)'
    if seen:
        try:
            torch.zeros(1, device='cuda')
            have, why = True, ''
        except Exception as exc:                            # noqa: BLE001
            why = f'{exc.__class__.__name__}: {str(exc).splitlines()[0]}'
    name = torch.cuda.get_device_name(0) if have else '-'
    print(f'  torch {torch.__version__}  cuda {have}  wanted {want}  {name}')
    if seen and not have:
        print(f'  cuda: a card is visible but unusable -- {why}')
    # Asking for cuda and not getting it is worth failing on. The policy
    # falls back to CPU without comment, and the run then takes an hour
    # longer than the one it is being compared against with nothing in the
    # log to say why.
    if want == 'cuda' and not have:
        missing.append(f'cuda: REALM_DEVICE=cuda but no usable card -- {why}'
                       ' (see gpu_args in slurm/_webots_env.sh)')
except Exception as e:                                      # noqa: BLE001
    print('  torch: unavailable --', e)

try:
    import controller                      # Webots bindings, from PYTHONPATH
    print('  controller module OK')
except Exception as e:
    missing.append(f'controller ({e})')
if missing:
    print('  MISSING:', ', '.join(missing))
    sys.exit(1)
print('  all imports OK')
PYCHK
}

write_runtime_ini() {
    # Webots launches the controller itself and takes the interpreter from
    # here, so a stale path fails looking like a Webots fault. Rewritten every
    # run; the file is gitignored and machine specific.
    local d
    for d in simulation/controllers/*/; do
        printf '[python]\nCOMMAND = %s\n' "$PYTHON_BIN" > "$d/runtime.ini"
    done
    echo "runtime.ini -> $PYTHON_BIN"
}


# --- the GPU is two questions, not one -----------------------------------
#
# Binding the host NVIDIA driver into the image and RENDERING on the GPU were
# the same switch until 2026-11-30, and that is why REALM_DEVICE=cuda has
# never worked inside the container.
#
# `--nv` is what binds libcuda.so.1, libnvidia-ml and nvidia-smi. The image
# does not carry them, so without it torch.cuda.is_available() is False
# whatever REALM_DEVICE says. gpu_args() returned an empty array unless
# USE_GPU=1, and only REALM_RENDER=gpu/vgl set that -- so the only way to get
# a driver was to ALSO flip GL to the NVIDIA vendor, and that configuration
# dies in one second with "FATAL: Webots could not initialize the rendering
# system" (job 637598, GPU4). The choice was CUDA with a Webots that will not
# start, or a Webots that starts with no CUDA. Every training run so far took
# the second one and trained on CPU while holding a card it could not reach.
#
# The two are derived separately now:
#
#   RENDER_GPU=1        the RENDERER wants hardware GL (REALM_RENDER=gpu or
#                       vgl)  ->  --nv AND the three GL overrides
#
#   REALM_DEVICE=cuda   TORCH wants the card  ->  --nv, and the image's
#                       software-GL pins are LEFT ALONE
#
# Under software + cuda, LIBGL_ALWAYS_SOFTWARE=1 and GALLIUM_DRIVER=llvmpipe
# stay exactly as the image set them at build time, so Mesa still rasterises.
# GLVND's GLX dispatch lands back on Mesa in any case, because Xvfb advertises
# no NVIDIA GLX extension -- the mechanism this file already blames for
# REALM_RENDER=gpu failing. Rendering is unchanged; torch gets the card.
#
# This needs no new image: --nv binds from the host, so it works against the
# r2025a .sif already on disk.
#
# REALM_BIND_DRIVER=0|1 overrides the derivation. 0 passes no --nv at all and
# so reproduces the behaviour of every run before this change. That is the way
# back if binding the host driver disturbs the container's Mesa stack, which
# is a real possibility and a measurement rather than a prediction -- compare
# the render check's pixel std against a software baseline before trusting it.
#
# --- which renderer the job asks for -------------------------------------
#
#   REALM_RENDER=software   Mesa llvmpipe inside the image. No GPU is bound
#                           FOR RENDERING. Every dataset in this repo before
#                           2026-12-02 was collected with it, and it starts
#                           every time. It was the default until that date.
#
#   REALM_RENDER=gpu        --nv and the GL overrides, no vglrun. What the
#                           run of 2026-11-24 used. Dies on a node whose
#                           Xvfb cannot serve NVIDIA GLX; costs a second to
#                           find out, and needs no new image.
#
#   REALM_RENDER=vgl        (default) VirtualGL with the EGL back end, on
#                           the GPU.
#                           Binds --nv, overrides the image's software-GL
#                           pins, and wraps Webots in `vglrun -d egl0`.
#                           NEEDS AN IMAGE BUILT SINCE e9c03ea: vglrun is not
#                           in the r2025a tag, and preflight() says so rather
#                           than letting singularity fail on exec.
#
# Changing this changes the IMAGES, and therefore the descriptors and the
# place fields built from them. A dataset collected under one renderer is
# not comparable with one collected under the other -- the same rule
# container/README.md states for moving collection between machines. Switch
# deliberately, between experiments, and re-collect.
#
# REALM_DEVICE is deliberately not in that paragraph: it moves the policy
# network between CPU and GPU and touches no pixel, so it cannot invalidate a
# comparison the way the renderer can.
#
# Sets RENDER_GPU, calls gpu_args, and leaves the wrapper in VGL for the job
# script to put in front of webots.
render_mode() {
    VGL=()
    RENDER_GPU=0
    # Does the renderer drive GLX DIRECTLY? Only `gpu` does. `vgl` wants the
    # card too but reaches it through EGL, and the difference decides whether
    # __GLX_VENDOR_LIBRARY_NAME is set -- see gpu_args().
    RENDER_GLX=0
    case "${REALM_RENDER}" in
        software)
            RENDER_GPU=0
            ;;
        gpu)
            # EXACTLY the configuration the 2026-11-24 run converged under:
            # --nv plus the overrides for the image's software-GL pins, and
            # no vglrun. That run had USE_GPU=1 and STRICT_GPU=1, so it
            # would have aborted had its probe reported software; it did
            # not abort, it ran 96 minutes and converged. Deleting the
            # probe on 2026-11-25 took this configuration away with it and
            # left no way to ask for it back, which is why every run since
            # has rendered in software at about 560 ms a simulated step
            # against roughly 2 ms.
            #
            # It dies with "FATAL: Webots could not initialize the
            # rendering system" on a node whose Xvfb cannot serve NVIDIA
            # GLX -- GPU4 did, job 637598. Whether any node can is the
            # question this mode exists to answer, and it costs one second
            # to find out.
            RENDER_GPU=1
            RENDER_GLX=1
            ;;
        vgl)
            # The only path that can work on EVERY card here. EGL needs no X
            # server and no display engine, so it is not shut out of the
            # A100/H100/L40S nodes the way hardware GLX is -- those cards
            # have no display engine at all and `gpu` cannot ever reach
            # them. RENDER_GLX stays 0 on purpose.
            RENDER_GPU=1
            VGL=("$(vglrun_path)" -d "${VGL_DEVICE:-egl0}")
            ;;
        *)
            echo "ERROR: REALM_RENDER must be 'software', 'gpu' or 'vgl'," \
                 "not" \
                 "'${REALM_RENDER}'" >&2
            return 1
            ;;
    esac

    # Kept as an alias because the comments above, container/README.md and
    # two job logs all speak of USE_GPU. It now means "the renderer wants the
    # GPU" and no longer decides on its own whether a driver is bound.
    USE_GPU="$RENDER_GPU"

    gpu_args || return 1

    if [[ "${REALM_RENDER}" == "vgl" ]]; then
        # GLVND finds its EGL vendors through JSON files in /usr/share,
        # which --nv does not bind -- it handles libraries, not this.
        # Without the host's 10_nvidia.json, libEGL enumerates no NVIDIA
        # device and vglrun falls back or fails, which would look like a
        # VirtualGL problem and would not be one.
        if [[ -d /usr/share/glvnd/egl_vendor.d ]]; then
            GPU_ARGS+=(--bind /usr/share/glvnd/egl_vendor.d)
        else
            echo "WARNING: no /usr/share/glvnd/egl_vendor.d on this host;" >&2
            echo "         EGL may not find the NVIDIA driver inside the image." >&2
        fi
    fi
    return 0
}


# Builds the singularity arguments for whichever of the two questions above
# came back yes. Call it through render_mode, which sets RENDER_GPU first.
gpu_args() {
    GPU_ARGS=()

    local want_driver=0
    [[ "${RENDER_GPU:-0}" == "1" ]] && want_driver=1
    # tr rather than ${var,,}: lowercase expansion is bash 4 and macOS ships
    # 3.2, so a dry run on the laptop would silently differ from the cluster.
    [[ "$(printf '%s' "${REALM_DEVICE:-cpu}" | tr 'A-Z' 'a-z')" == "cuda" ]] \
        && want_driver=1
    case "${REALM_BIND_DRIVER:-}" in
        0|1) want_driver="$REALM_BIND_DRIVER" ;;
        '')  ;;
        *)   echo "ERROR: REALM_BIND_DRIVER must be 0 or 1, not" \
                  "'${REALM_BIND_DRIVER}'" >&2
             return 1 ;;
    esac

    [[ "$want_driver" == "1" ]] || return 0

    # The driver: for CUDA, for GL, or for both.
    GPU_ARGS=(--nv)

    # `--nv` SHADOWS THE IMAGE'S MESA AND THAT IS FINE, measured. It mounts
    # libGL, libGLX, libGLdispatch, libEGL and libOpenGL from the host
    # alongside libcuda -- nvliblist.conf names them all -- into
    # /.singularity.d/libs, which goes ahead of /usr/lib on LD_LIBRARY_PATH,
    # so webots-bin really does resolve libGL.so.1 to the host's copy.
    #
    # And glxinfo reports `direct rendering: Yes`, `Mesa`, `llvmpipe (LLVM
    # 15.0.7)` either way, byte for byte (job 649015, GPU4, driver
    # 530.30.02). Because the shadowed libraries are GLVND's VENDOR-NEUTRAL
    # dispatch; the NVIDIA-specific vendor is libGLX_nvidia.so.0, which
    # GLVND loads only when the X server asks for it. Xvfb says Mesa, so
    # GLVND loads the container's libGLX_mesa.so.0 -- not in nvliblist.conf,
    # never shadowed -- and Mesa reads LIBGL_ALWAYS_SOFTWARE=1 as always.
    #
    # So binding the driver for torch does not touch rendering. Job 648949's
    # 4.6-18.5 s per step was the node; GPU4 had already done 234x to job
    # 637610 with nothing bound.
    [[ "${RENDER_GPU:-0}" == "1" ]] || return 0

    # Off the image's software pins, for either GPU path.
    GPU_ARGS+=(--env LIBGL_ALWAYS_SOFTWARE=0
               --env GALLIUM_DRIVER=)

    # AND THE GLX VENDOR OVERRIDE IS FOR `gpu` ALONE.
    #
    # It tells GLVND to load libGLX_nvidia.so.0 for the application's own
    # GLX connection. That connection goes to Xvfb, which carries no NVIDIA
    # GLX extension, which is precisely why REALM_RENDER=gpu dies in one
    # second with "FATAL: Webots could not initialize the rendering system"
    # (job 637598, GPU4).
    #
    # `vgl` must NOT have it. Under vglrun, libvglfaker interposes Webots'
    # GLX calls and services them through EGL on the card; the X connection
    # that still reaches Xvfb is the 2D one, and it has to stay on a vendor
    # Xvfb can serve. Setting this for vgl made the one path that can work
    # on every card inherit the failure of the one that cannot -- which is
    # what it did from the day the vgl branch was added until 2026-11-30,
    # and is reason enough that it was never seen to work.
    [[ "${RENDER_GLX:-0}" == "1" ]] || return 0
    GPU_ARGS+=(--env __GLX_VENDOR_LIBRARY_NAME=nvidia)
    return 0
}

# gl_info() WAS HERE, AND IS GONE.
#
# It ran glxinfo under its own Xvfb before Webots started, to report which
# renderer was in use and, under STRICT_GPU, to refuse the job if that
# renderer was software. It cost four jobs and most of two days, and every
# one of those failures was the probe, not the GL stack.
#
# The mechanism is worse than a false alarm. When the probe came back
# without a renderer line -- a lost race for a display number, which is what
# `xvfb-run -a` makes likely when two jobs start on one node -- gl_info
# CLEARED GPU_ARGS and set XVFB_SCREEN to 320x240 before returning. So a
# failed probe did not report software rendering, it CAUSED it: Webots was
# then launched with no --nv at all, having been told the hardware was
# unavailable by a test that never asked Webots anything.
#
# Deriving the display from the job id and retrying fixed neither the
# BadValue nor the aborts. At that point the probe had cost more than it
# could ever save, and the collection jobs -- which use the GPU perfectly
# well -- had been doing so while this function was predicting they could
# not.
#
# What replaces it is nothing. gpu_args() still binds --nv and overrides the
# image's software-GL pins, Webots reports its own renderer in the job log
# where it can be read after the fact, and the jobs that render are left to
# find out from the thing that actually does the rendering. A pre-flight
# guess about what Webots will do is not worth the authority to stop a job
# from running.
