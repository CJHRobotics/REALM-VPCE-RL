# Webots R2025a for GAIVI.
#
# Built by USF's container builder service, which converts this Dockerfile
# into a Singularity image (GAIVI runs singularity 3.6.3 and does not allow
# unprivileged `singularity build`):
#
#   container-builder-client -uwd container/Dockerfile webots_r2025a.sif
#
# The image carries Webots, Python 3.11, and a SOFTWARE OpenGL stack (Mesa
# llvmpipe). The HamBot camera is 224x224 and the lidar is 360x1, so no GPU
# is needed to render them -- which keeps jobs off the contended gpu
# partitions entirely.
#
# The REALM repo and its venv deliberately stay OUTSIDE the image and are
# bind-mounted at run time, so editing code never means rebuilding.

FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=America/New_York

# Python 3.11 (jammy ships 3.10; REALM pins 3.11) via deadsnakes.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates wget gnupg software-properties-common \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3.11-dev python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Xvfb supplies the X display Webots' Qt front end expects; the mesa
# packages supply the llvmpipe software rasterizer behind it.
# Webots R2025a ships Qt 6.5+, which made xcb-cursor a HARD requirement of
# the xcb platform plugin -- without libxcb-cursor0 the plugin refuses to
# load and webots aborts before it ever reaches the display. The rest of
# the libxcb-* set are the plugin's long-standing dependencies.
RUN apt-get update && apt-get install -y --no-install-recommends \
        xvfb xauth \
        libgl1-mesa-dri libgl1-mesa-glx libglu1-mesa mesa-utils \
        libxkbcommon-x11-0 \
        libxcb-cursor0 libxcb-xinerama0 libxcb-icccm4 libxcb-image0 \
        libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-xkb1 \
        libxcb-shape0 libxcb-sync1 libxcb-xfixes0 libxcb-glx0 libxcb-util1 \
        libdbus-1-3 libnss3 libasound2 \
        locales \
        procps psmisc \
    && rm -rf /var/lib/apt/lists/*

# VirtualGL, for the headless-with-a-GPU path.
#
# xvfb-run alone cannot reach the GPU: Xvfb is a software X server with no
# NVIDIA GLX extension, so Webots renders through Mesa's llvmpipe at about
# 11 ms a frame against 2 ms on hardware. Every dataset in this repo was
# collected that way.
#
# The usual fix is an Xorg server bound to the GPU's BusID, which needs root
# on the node and is therefore out on a cluster. VirtualGL 2.6 and later can
# instead use EGL directly as its rendering back end -- `vglrun -d egl0` --
# and needs no X server for the 3D side at all. Xvfb still supplies the 2D
# display Qt insists on; VirtualGL interposes the GLX calls Webots makes and
# renders them on the GPU through EGL.
#
# That works here because the compute nodes carry libEGL_nvidia, which
# `singularity --nv` binds. See container/README.md, "Reference".
#
# Installed unconditionally and used only when REALM_RENDER=vgl asks for it,
# so this image still runs the software path exactly as before.
# The .deb unpacks under /opt/VirtualGL and extends no PATH, so `vglrun` is
# not a command in an image that has it. The job scripts invoke it by
# absolute path (vglrun_path() in slurm/_webots_env.sh) and do not depend on
# this, but a PATH entry means an interactive `singularity shell` finds it
# too -- and that is where anyone debugging this will look first.
ARG VGL_VERSION=3.1.1
RUN apt-get update && apt-get install -y --no-install-recommends \
        libegl1 libgles2 libxtst6 libxv1 \
    && wget -q "https://github.com/VirtualGL/virtualgl/releases/download/${VGL_VERSION}/virtualgl_${VGL_VERSION}_amd64.deb" \
        -O /tmp/virtualgl.deb \
    && dpkg -i /tmp/virtualgl.deb \
    && rm -f /tmp/virtualgl.deb \
    && rm -rf /var/lib/apt/lists/*

# Qt warns and falls back when the locale is plain "C"; set a UTF-8 one so
# the logs stay clean and string handling is predictable.
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8

# Webots R2025a. `apt-get install ./file.deb` resolves the .deb's own
# dependency tree, which is long and version-specific -- do not replace
# this with `dpkg -i`.
#
# VERIFY THIS URL before the first build; the release asset naming has
# shifted between Webots releases and a 404 here is the most likely
# reason for a failed build.
ARG WEBOTS_VERSION=R2025a
ARG WEBOTS_DEB=webots_2025a_amd64.deb
RUN wget -q "https://github.com/cyberbotics/webots/releases/download/${WEBOTS_VERSION}/${WEBOTS_DEB}" -O /tmp/webots.deb \
    && apt-get update && apt-get install -y --no-install-recommends /tmp/webots.deb \
    && rm -f /tmp/webots.deb && rm -rf /var/lib/apt/lists/*

ENV WEBOTS_HOME=/usr/local/webots
ENV PATH="${WEBOTS_HOME}:/opt/VirtualGL/bin:${PATH}"
ENV LD_LIBRARY_PATH="${WEBOTS_HOME}/lib/controller:${LD_LIBRARY_PATH}"
ENV PYTHONPATH="${WEBOTS_HOME}/lib/controller/python:${PYTHONPATH}"

# Force software rendering and keep Webots from trying to phone home or
# pop dialogs on a node with no user attached.
ENV LIBGL_ALWAYS_SOFTWARE=1
ENV GALLIUM_DRIVER=llvmpipe
ENV QT_X11_NO_MITSHM=1
ENV WEBOTS_DISABLE_SAVE_SCREEN_PERSPECTIVE_ON_CLOSE=true

# --- bind points ---------------------------------------------------------
#
# Singularity binds a host path ONTO a path that must already exist in the
# image. A read-only .sif can only invent a missing one if the node's
# singularity has overlay support, and GAIVI's is 3.6.3 (2020) -- so a bind
# whose destination is absent is a coin toss that fails as "destination is
# not available", which reads like a permissions problem and is not one.
#
# Two are needed by scripts already in this repo:
#
#   /usr/share/glvnd/egl_vendor.d   render_mode() binds the host's EGL vendor
#                                   JSON here under REALM_RENDER=vgl, because
#                                   --nv binds libraries and not this.
#   /apps                           where GAIVI keeps anaconda3. Only used
#                                   when the resolved interpreter lives
#                                   outside $HOME, $PWD and /tmp -- see
#                                   container_binds() -- but it costs an
#                                   empty directory to make that work.
#
# Add to this list rather than discovering the failure in a job log.
RUN mkdir -p /usr/share/glvnd/egl_vendor.d /apps

# --- what image is this? -------------------------------------------------
#
# The .sif is pulled by hand, and reusing a tag can hand back cached layers,
# so "which image ran" used to be answerable only by inference -- which cost
# one confused debugging round already (see container/README.md, "The stale
# image trap"). The stamp makes it a fact: preflight() in slurm/_webots_env.sh
# cats this file, so every job log names the image that actually ran.
#
# The build args come from .github/workflows/build-webots-image.yml. A local
# `docker build` with none of them produces "unknown", which is itself
# informative -- it means the image did not come from the workflow.
ARG IMAGE_TAG=unknown
ARG GIT_SHA=unknown
ARG BUILD_DATE=unknown
RUN printf '{"tag":"%s","commit":"%s","built":"%s","webots":"%s","virtualgl":"%s","python":"%s","repo":"REALM-VPCE-RL"}\n' \
        "${IMAGE_TAG}" "${GIT_SHA}" "${BUILD_DATE}" \
        "${WEBOTS_VERSION}" "${VGL_VERSION}" \
        "$(python3.11 -c 'import sys; print(".".join(map(str, sys.version_info[:3])))')" \
        > /etc/realm-image.json \
    && cat /etc/realm-image.json

LABEL org.opencontainers.image.title="REALM-VPCE-RL Webots runtime" \
      org.opencontainers.image.description="Webots R2025a, Python 3.11, Mesa llvmpipe and VirtualGL, for headless RL on GAIVI. Carries no Python packages: those come from a conda environment on the host." \
      org.opencontainers.image.source="https://github.com/CJHRobotics/REALM-VPCE-RL" \
      org.opencontainers.image.revision="${GIT_SHA}" \
      org.opencontainers.image.version="${IMAGE_TAG}" \
      org.opencontainers.image.created="${BUILD_DATE}"

CMD ["/bin/bash"]
