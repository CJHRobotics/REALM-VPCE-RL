# Webots on GAIVI — container setup and status

Status as of **2026-11-30**. Webots R2025a runs headless on GAIVI compute
nodes, batch data collection runs there against the real VPCE arenas, and RL
training runs and converges — in software rendering, on CPU, at about 103 ms
per environment step.

Two things changed on 2026-11-30, both of them configuration this repo had
inherited from REALM-VPCE and outgrown:

- **This repo has its own image.** It pushes `realm-webots-rl`, not
  `realm-webots`. See "Two images, two papers" below.
- **Binding the GPU driver and rendering on the GPU are no longer the same
  switch**, which is why `REALM_DEVICE=cuda` never worked inside the
  container. See "The GPU is two questions" below.

The sections below carry their dates on purpose. The container facts, the
problems hit and fixed, and the smoke-test results are the original
2026-08-24 record and still hold. What is done or not done was corrected on
2026-11-18, when this repo was forked for the RL work, and again on
2026-11-30.

This exists to set up **reinforcement learning**, which needs many
simulator instances running for a long time. Batch data collection was the
near-term use and the convenient way to prove the setup works.

---

## The problem

Webots is not one binary — it is a binary plus a large dependency tree
(Qt 6, X11 client libs, an OpenGL implementation). Three things collide on
GAIVI:

1. **No root**, so its dependencies cannot be installed.
2. **No display** on compute nodes, and no Xvfb or Mesa there either.
3. **The workload renders anyway.** `capture_pov_images` drives a camera
   and a lidar, which Webots draws through OpenGL. No GL context, no
   observations. Physics alone would have been easy; rendering is the
   hard part.

## The solution

A container image carries a complete Ubuntu 22.04 userspace with Webots,
Python 3.11, Mesa, and Xvfb inside. Nothing is installed on GAIVI.

Building an image needs root, which we do not have on GAIVI, and GAIVI's
`singularity` is **3.6.3** (2020) which cannot build unprivileged. GAIVI
ships a `container-builder-client` for exactly this, but its build daemon
(`eregion.cse.usf.edu:80`) is **unreachable** — connection times out from
the login node. A helpdesk ticket was filed on 2026-08-24; no reply yet.
It is probably a retired service.

So the build happens on GitHub Actions instead — a throwaway x86_64 VM
where we do have root — and the result is shipped through a registry.
`singularity pull` needs no privileges.

```
container/Dockerfile
      │  GitHub Actions: x86_64 runner, root, runs the RUN steps
      ▼
ghcr.io/cjhrobotics/realm-webots-rl:<tag>        ← tag from container/image.env
      │  bash container/pull.sh   (singularity pull, no privileges needed)
      ▼
~/REALM-VPCE-RL/webots_<tag>.sif                 (~430 MB, read-only)
```

Building on the Mac is not an option: it is arm64, GAIVI is x86_64.

### Two images, two papers

Until 2026-11-30 this repo's workflow was a byte-for-byte copy of
REALM-VPCE's: same package (`realm-webots`), same default tag (`r2025a`).
The Dockerfiles had already diverged by a whole VirtualGL layer. One run of
**build-webots-image** from here at the default tag would have replaced the
image the place-field paper's datasets were rendered with, and nothing
anywhere would have reported it.

That is the same accident `PROTECTED_ENVS=realm-vpce` exists to prevent on
the conda side — one repo's upgrade silently changing the environment another
paper's results came from — and it gets the same answer: a separate name.

| repo | package | its images |
|---|---|---|
| REALM-VPCE | `ghcr.io/cjhrobotics/realm-webots` | `r2025a` — what every place-field dataset was rendered with |
| REALM-VPCE-RL | `ghcr.io/cjhrobotics/realm-webots-rl` | `r2025a-rl1` and on |

The workflow refuses the tags `r2025a` and `latest` outright, so a hurried
run cannot reach for the other paper's image by muscle memory.

### Rendering: software, on purpose

`LIBGL_ALWAYS_SOFTWARE=1` and `GALLIUM_DRIVER=llvmpipe` force OpenGL onto
the CPU via Mesa. This is viable because the render load is tiny — a
224x224 camera, a 360x1 single-layer lidar, and a scene of one cylinder
plus a handful of flat panels.

The payoff is scheduling: these jobs need **no GPU**, so they do not queue
behind the cluster's GPU work. That matters much more for RL (dozens of
parallel envs) than for one collection run.

---

## Files

| file | what it is |
|---|---|
| `container/Dockerfile` | the image recipe: Ubuntu 22.04, Python 3.11 (deadsnakes), Xvfb, Mesa, VirtualGL, Webots R2025a `.deb` |
| `container/image.env` | the package and the tag — the ONE place either is named. Read by `pull.sh` and by `resolve_sif()` in `slurm/_webots_env.sh`, so what is pulled and what is run cannot drift |
| `container/pull.sh` | pulls that tag onto GAIVI, clears the cache first, and prints the stamp out of what arrived |
| `.github/workflows/build-webots-image.yml` | builds it on Actions, pushes to GHCR; manual trigger only; stamps the image with tag, commit and date |
| `slurm/render_check.sh` | staged headless render check — is the renderer producing images? Replaced `webots_smoke.sh`, whose results are recorded below |

The REALM repo and its venv deliberately stay **outside** the image and are
bind-mounted at run time (singularity auto-mounts `$HOME`, `$PWD`, `/tmp`).
Editing code never means rebuilding the image.

---

## How to rebuild and redeploy

1. Edit `container/Dockerfile`, commit, push.
2. GitHub → Actions → `build-webots-image` → Run workflow. **Use a new tag**
   (`r2025a-rl2`, ...) rather than reusing one — see the stale-image trap
   below. ~10-15 min. Free: the repo is public. The workflow refuses
   `r2025a` and `latest`, and warns if the tag is not the one
   `container/image.env` pins.
3. First time only: repo → Packages → `realm-webots-rl` → visibility
   **public**, or the pull needs credentials on GAIVI.
4. Bump `REALM_IMAGE_TAG` in `container/image.env` to the tag you built,
   commit it. That is what makes the jobs use it.
5. On GAIVI:

```bash
bash container/pull.sh
```

It reads the tag from `image.env`, clears the blob cache, pulls to
`webots_<tag>.sif`, and prints the stamp. **Check the commit it prints
against the one you built** — if it is older, the registry served something
stale and nothing downstream will say so.

6. Verify it before spending a long run on it:

```bash
EMAIL_TO=you@usf.edu sbatch slurm/render_check.sh circ_lm8_r3
```

### The stale-image trap

Reusing a tag means `singularity pull` may hand back the cached layers and
silently give you the **old** image. This cost us one confused debugging
round. Either use a fresh tag each build, or clear both artifacts:

```bash
rm -f webots_<tag>.sif && rm -rf ~/.sing-cache
```

`container/pull.sh` does both, which is why it exists.

### The stamp, which answers it properly

The retired `webots_smoke.sh` printed the image's Qt xcb packages at stage 1b
specifically so a stale image was visible at a glance in the log.
`render_check.sh` never did, which left a fresh tag as the only guard — and a
guard you have to remember is not one.

Every image built since 2026-11-30 carries `/etc/realm-image.json`:

```json
{"tag":"r2025a-rl1","commit":"2eb8407...","built":"2026-11-30T17:04:11Z",
 "webots":"R2025a","virtualgl":"3.1.1","python":"3.11.15","repo":"REALM-VPCE-RL"}
```

`preflight()` in `slurm/_webots_env.sh` cats it, so **every job log names the
image that actually ran** — tag, commit and build date — with nothing to
remember. An image built before the stamp prints `image stamp: NONE`, which
is itself the answer.

```bash
singularity exec webots_<tag>.sif cat /etc/realm-image.json
```

---

## What has been tested

Smoke test job `451104` (2026-08-24, the retired `webots_smoke.sh`) on node
GPU6, 16 CPUs, **no GPU**, all stages pass:

| check | result |
|---|---|
| image runs, Webots version | `R2025a` |
| Python | `3.11.15` |
| Webots install size | 433 MB in `/usr/local/webots` |
| Qt xcb deps | `libxcb-cursor0`, `libxcb-xinerama0`, `libxkbcommon-x11-0` present |
| offscreen GL | Mesa `llvmpipe`, **OpenGL 4.5** (Webots needs 3.3) |
| headless world load | sample camera world loads, controller starts, **camera frames render** ("found a blue blob" etc.) |
| singularity 3.6.3 vs GHCR manifest | pulls and converts fine |

`llvmpipe` reports **256 bits** SIMD on compute nodes vs 128 on the login
node — the compute nodes are meaningfully faster. Benchmark there, not on
a login node.

### Problems hit and fixed

- **Registry tag rejected.** `CJHRobotics` is uppercase; registries require
  lowercase. Workflow now lowercases `github.repository_owner`. (`899dff0`)
- **Webots aborted at startup.** Webots R2025a ships Qt 6.5+, which made
  `xcb-cursor` a hard requirement of the xcb platform plugin. Failed before
  ever reaching a display, so Xvfb was not the issue. (`9190d0d`)
- **Smoke test aborted at stage 1.** `webots --version` initialises Qt and
  needs a display; under `set -e` that killed the job before the
  informative stages ran. Now runs under `xvfb-run`. (`911dc3a`)

### Harmless noise in the logs

- `Cannot initialize the sound engine / OpenAL` — no audio device on a
  compute node. Nothing we use touches audio.
- `WARNING: System below the minimal requirements` — Webots noticing it is
  software rendering. Expected. But see the confound below.

---

## Open issue: render quality is machine-dependent

On detecting software rendering, Webots **silently downgraded** itself:

```
- Shadows have been deactivated.
- Anti-aliasing has been deactivated.
- Main 3D view global ambient occlusion has been de-activated.
- Texture quality has been reduced.
```

A GPU-equipped Mac does none of this. So the same pose in the same world
does **not** produce identical pixels on the two machines — and HOG and
colour-histogram features are computed straight from those pixels.

**Consequence:** datasets collected on the Mac are not strictly comparable
to datasets collected on GAIVI. For the landmark-count experiment
(4/6/8/10) that would put a rendering difference directly on top of the
independent variable.

**Current decision (2026-08-24):** all four datasets were collected on the
**Mac** and will be copied to GAIVI. Comparability is preserved because
every condition shares one renderer. GAIVI is used for analysis only, for
now.

**When collection moves to GAIVI, re-collect every condition there.** Do
not mix. The `.h5`-exists skip in `collect_data.py` makes a partial
re-collection easy to get wrong — delete deliberately.

Worth doing regardless: pin the render settings explicitly in Webots
preferences rather than letting a per-machine heuristic choose them. The
features were disabled by a *speed heuristic*, not a hardware limit —
llvmpipe implements OpenGL 4.5 and can do shadows and AA, just slowly.
Auto-selected fidelity is a bad property for reproducible data collection.

---

## Using the GPUs — this section was wrong

It previously argued that a bound GPU would go unused, on the reasoning that
Webots renders through GLX, GLX acceleration comes from the X server, and
Xvfb is a software X server with no NVIDIA GLX extension. That reasoning
predicted `--nv` would change nothing.

**It was wrong.** Measured per collection position on `circ_lm8_r0`:

| configuration | bare step | per position | per arena |
|---|---|---|---|
| 32-core node, llvmpipe | 158 ms | 1154 ms | 9.7 h |
| 64-core node, llvmpipe | 15 ms | 288 ms | 2.4 h |
| **32-core node, `--nv`** | **2.1 ms** | **22 ms** | **0.2 h** |

75x on the same node class, and faster than the Mac that produced the
original datasets. Two things are needed together, and either alone does
nothing:

- `singularity --nv`, which binds the host driver.
- Overriding the image's `LIBGL_ALWAYS_SOFTWARE=1` and
  `GALLIUM_DRIVER=llvmpipe`, which are pinned at build time and would
  otherwise keep GL in software however many GPUs were bound.

`slurm/_webots_env.sh` does both under `USE_GPU=1`.

VirtualGL is therefore not needed. Keep the note only as the record of a
prediction that empirical measurement overturned.

### The GPU path that should work, and how to try it

Added 2026-11-25, untested on the cluster at the time of writing.

`xvfb-run` cannot reach the GPU: Xvfb is a software X server with no NVIDIA
GLX extension. The usual remedy is an Xorg server bound to the card's BusID,
which needs root on the node and is therefore out here.

VirtualGL 2.6+ can use **EGL** as its rendering back end instead, so it
needs no X server for the 3D side at all — `vglrun -d egl0`. Xvfb still
supplies the 2D display Qt insists on. The compute nodes carry
`libEGL_nvidia` (see Reference below), which `--nv` binds, so the pieces are
present.

The image now installs VirtualGL, and `render_mode()` in
`slurm/_webots_env.sh` selects the path:

(The two-row table that was here listed only `software` and `vgl`. It
predates `REALM_RENDER=gpu` and the driver split — the full matrix is in
"The GPU is two questions" below.)

To try it:

1. Run the **build-webots-image** workflow with a new tag, e.g.
   `r2025a-rl-vgl`. A new tag, never a reused one, and on
   `realm-webots-rl` — the place-field repo keeps pulling its own package.
2. Pull it beside the current image rather than over it, so the software
   baseline it has to be compared against stays on disk:

```bash
REALM_IMAGE_TAG=r2025a-rl-vgl bash container/pull.sh
```

3. `WEBOTS_SIF=$PWD/webots_r2025a-rl-vgl.sif REALM_RENDER=vgl EMAIL_TO=... sbatch slurm/render_check.sh circ_lm8_r3`

   `preflight()` checks for `vglrun` inside that image first, so an image
   without the VirtualGL layer fails with a line that says so instead of a
   bare exec error from inside singularity.

Read the render check's own numbers, not the absence of an error: **ms per
capture against the software run, and pixel std beside it**. A path that
makes capture instant by returning blank frames is not a speedup, which is
what that job was built to catch.

One gotcha already handled: GLVND finds its EGL vendors through JSON files
in `/usr/share/glvnd/egl_vendor.d`, and `--nv` binds libraries, not those.
`render_mode` binds the directory explicitly under `vgl`, and warns if the
host has not got it.

**Switching renderers invalidates comparisons across the switch.** Different
rasterisation and filtering means different frames, different descriptors,
different place fields — the same rule this file states for moving
collection between machines. Switch between experiments, and re-collect.

### And this correction was itself wrong, 2026-11-25

`USE_GPU` now defaults to **0**, and the renderer probe is deleted. On this
cluster, today, `--nv` plus those overrides makes Webots die in one second
with `FATAL: Webots could not initialize the rendering system` — job 637598
on GPU4. The original reasoning in `gpu_args()`, that Xvfb serves no NVIDIA
GLX extension so the vendor dispatch lands back on Mesa or errors, is what
actually happens here.

The 75x table above stays as the record of a measurement, but nothing in
this repo reproduces it now, and **no run that ever produced data used it**.
Every working run — the collections, the fitted ensembles, the trained
policies — rendered in software, and reached that state through a probe
that failed and cleared `GPU_ARGS` on its way out. The training run of
2026-11-24 measures 11.4 ms per render against the 2.1 ms claimed above:
llvmpipe on a fast node, not hardware GL.

Software rendering is now chosen rather than fallen into — 103 ms per
environment step, 96 minutes for a full training run — which is a cost
worth paying for a configuration that starts every time.

The lesson this file keeps having to learn is about where a claim comes
from. "`--nv` changes nothing" was a prediction, and was treated as fact
until a measurement contradicted it. The 75x was a measurement, and was
treated as a property of the cluster until it stopped reproducing. Both
deserved a date and a job number attached, which is why this section has
them.

### The GPU is two questions, 2026-11-30

Everything above argues about one switch: does this job use the GPU. There
were always two questions inside it, and conflating them is why
`REALM_DEVICE=cuda` has never worked inside the container.

`--nv` is what binds `libcuda.so.1`, `libnvidia-ml` and `nvidia-smi` from the
host. The image carries none of them, so without `--nv` there is no CUDA in
the container at all, whatever `REALM_DEVICE` says. And `gpu_args()` returned
an empty array unless `USE_GPU=1`, which only `REALM_RENDER=gpu`/`vgl` set —
so the only way to get a driver was to **also** flip GL to the NVIDIA vendor,
which is the configuration that dies in one second with *FATAL: Webots could
not initialize the rendering system* (job 637598, GPU4).

The choice on offer was therefore: CUDA with a Webots that will not start, or
a Webots that starts with no CUDA. Every training run so far took the second
one — requesting `--gres=gpu:1`, holding a card, and training on CPU beside
it.

They are separate now:

| `REALM_RENDER` | `REALM_DEVICE` | `--nv` | GL overrides | what happens |
|---|---|---|---|---|
| `software` (default) | `cpu` (default) | no | no | exactly the path every dataset was collected with |
| `software` | `cuda` | **yes** | **no** | llvmpipe draws, torch gets the card |
| `gpu` | either | yes | yes | the 2026-11-24 configuration |
| `vgl` | either | yes | yes, + `vglrun -d egl0` | VirtualGL, still untested on the cluster |

Under `software` + `cuda` the image's build-time `LIBGL_ALWAYS_SOFTWARE=1`
and `GALLIUM_DRIVER=llvmpipe` are left exactly as they are, so Mesa still
rasterises. GLVND's GLX dispatch lands back on Mesa in any case, because Xvfb
advertises no NVIDIA GLX extension — the very mechanism this file already
blames for `REALM_RENDER=gpu` failing. Rendering is unchanged; torch gets the
driver.

**This needs no new image.** `--nv` binds from the host, so it works against
the `r2025a` `.sif` already on disk.

Two guards, because the lesson of the three sections above is that a claim
about this cluster's GL stack is worth nothing without a measurement beside
it:

- `preflight()` prints `torch <ver> cuda <bool> wanted <cpu|cuda> <card>` and
  **fails the job** when `cuda` was wanted and is not there. Falling back to
  CPU without comment would make a run an hour slower than the one it is
  being compared against, with nothing in the log to say why.
- `REALM_BIND_DRIVER=0` passes no `--nv` at all, reproducing the behaviour of
  every run before this change. Binding the host driver into a container
  whose GL is Mesa could disturb that stack; that is a possibility, not a
  prediction, and the way to settle it is the render check's **pixel std
  against a software baseline**, not the absence of an error.

`REALM_DEVICE` is deliberately absent from the "switching renderers
invalidates comparisons" rule above. It moves the policy network between CPU
and GPU and touches no pixel, so it cannot invalidate a comparison the way
the renderer can.

What it buys is an open question and should be measured, not assumed: the
network is 0.15 ms of a 118 ms environment step, so the honest expectation is
"no worse".

### It was not "no worse", and it was not `--nv` either. 2026-11-30

Two things happened in one afternoon. Keeping them apart matters, because
the first one is a retraction.

**Job 648949: 4.6–18.5 seconds per environment step**, against the 0.10 s
this arena has done, killed nine steps into the baseline evaluation. It was
the first training run with `REALM_DEVICE=cuda`, so the first with `--nv` on
a software-rendered job.

**I blamed `--nv`, with a mechanism, and the mechanism was wrong.** The
argument was: `--nv` is not a CUDA switch. Singularity takes its library
list from `/etc/singularity/nvliblist.conf`, which names `libGL`, `libGLX`,
`libGLdispatch`, `libEGL` and `libOpenGL` alongside `libcuda`; each is
mounted into `/.singularity.d/libs`, which goes ahead of `/usr/lib` on
`LD_LIBRARY_PATH`; so the host's GL shadows the image's Mesa and
`LIBGL_ALWAYS_SOFTWARE=1` — a *Mesa* variable — stops applying.

Every step of that is true. **And it changes nothing.** Job 649015 on GPU4,
driver 530.30.02:

```
                       without --nv                with --nv
libGL.so.1       /lib/x86_64-linux-gnu/      /.singularity.d/libs/
libGLX.so.0      /lib/x86_64-linux-gnu/      /.singularity.d/libs/
libGLdispatch.so.0  /lib/x86_64-linux-gnu/   /.singularity.d/libs/

direct rendering        Yes                        Yes
OpenGL vendor           Mesa                       Mesa
OpenGL renderer    llvmpipe (LLVM 15.0.7)     llvmpipe (LLVM 15.0.7)
OpenGL version    4.5 Mesa 23.2.1-1ubuntu3    4.5 Mesa 23.2.1-1ubuntu3
```

The shadowing is real and completely benign, because that is precisely what
GLVND exists to do. The libraries `--nv` mounts are the **vendor-neutral
dispatch**; the NVIDIA-specific vendor library is `libGLX_nvidia.so.0`,
which GLVND loads *only when the X server asks for it*. Xvfb says Mesa, so
GLVND loads the container's `libGLX_mesa.so.0` — which is not in
`nvliblist.conf` and is never shadowed — Mesa reads
`LIBGL_ALWAYS_SOFTWARE=1`, and llvmpipe rasterises. As designed.

**So `--nv` is cleared.** Binding the driver so torch can see the card does
not disturb software rendering, on this node, with this driver.

I also argued that *uniform* slowness ruled out contention, since the GPU6
render check had been spiky — 17 of 19 captures at 165 ms with two outliers.
That was bad reasoning. Spikiness is the signature of *intermittent*
contention; sustained load gives sustained slowness, and nine consecutive
slow steps is what a node saturated for two minutes looks like. The
discriminating feature I claimed to have found was not one.

Job 648949 was the node. GPU4, which this file already recorded at 24 s per
step for job 637610 — same arena, two days after 0.10 s, with nothing bound.
`train_rl.sh` now prints `Sharing : N other job(s) on <node>` with the load
average, so the next one says so in its own log instead of starting this
argument again.

### Which leaves the real problem: the scheduler picks the run's speed

Software rendering is the entire cost of an environment step, and its speed
is a property of the node — 158 ms a frame on the 32-core Xeon E5-2620 v4
machines, 15 ms on 64-core EPYC, 24 s under contention. SLURM chooses the
node. So SLURM chooses how long the run takes, and `--exclusive` only
removes the contention term, not the 10x spread between node classes.

The way out is to stop rasterising on the shared CPUs. Of the three paths,
only one can generalise:

| path | needs | works on every card? |
|---|---|---|
| `software` | nothing | yes, and it is the problem |
| `gpu` (hardware GLX) | an X server carrying the NVIDIA GLX extension — Xvfb has none, and a real Xorg bound to the BusID needs **root on the node** | **no.** It also needs a display engine, so the A100/H100/L40S nodes are excluded in principle, not just in practice |
| `vgl` (VirtualGL → EGL) | `libEGL_nvidia` (bound by `--nv`) and the EGL vendor JSON (bound by `render_mode`) | **yes, in principle.** EGL needs no X server and no display engine, so compute-only cards are reachable. No root |

This is also the standard answer outside this repo: the Webots documentation's
own check is `glxinfo | grep OpenGL` — if the renderer names the card,
acceleration is live; if it says Mesa or llvmpipe, it is on the CPU — and the
usual remedies given are a headless Xorg tied to the GPU's BusID *or*
wrapping with `vglrun`. The first needs root. So VirtualGL is the remaining
option, which is why it is in the image.

**Two things were wrong with the `vgl` path, which is why it had never been
seen to work.** It set `__GLX_VENDOR_LIBRARY_NAME=nvidia`, inherited from the
`gpu` branch. That tells GLVND to load `libGLX_nvidia.so.0` for the
application's own GLX connection — the one that goes to Xvfb, which carries
no NVIDIA GLX extension. In other words the one path that *can* work on every
card was configured to fail in exactly the way the one that *cannot* does
(job 637598, one second, *FATAL: Webots could not initialize the rendering
system*). `gpu_args()` now keys that override off `RENDER_GLX`, which only
`REALM_RENDER=gpu` sets.

And nothing had ever measured it. `slurm/gl_probe.sh` section 4 now runs
`vglrun -d egl0 glxinfo -B` under Xvfb with exactly the arguments a
`REALM_RENDER=vgl` job would pass, and prints one greppable line:

```
VGL-RESULT  GPU4  |  NVIDIA GeForce GTX 1080 Ti  |  <renderer string>
```

If that renderer names the card, GPU rendering works there with no root. If
it still says llvmpipe, EGL is not usable on that card.

**And it has to be every node, which is what the survey is for:**

```bash
bash slurm/gl_probe.sh --survey                  # one job per GPU node
grep -h '^VGL-RESULT' slurm/logs/glprobe-*.out | sort -u
```

```
VGL-RESULT  GPU4 | 530.30.02 | NVIDIA GeForce GTX 1080 Ti | <renderer string>
```

Per node, not per card model, because two machines carrying the same card can
answer differently:

- the **driver version** is per node, and EGL device support is a driver
  feature. GPU4 is on 530.30.02; nothing says the other 1080 Ti nodes are.
- `/usr/share/glvnd/egl_vendor.d/10_nvidia.json` is bind-mounted **from the
  host** by `render_mode`. A node missing it enumerates no NVIDIA EGL device
  and `vgl` falls back, on identical hardware. That is why the driver is a
  column in the table.
- the software fallback's speed is a property of the node's CPUs, and that
  spread is 10x on its own.

`sinfo -N` prints one line per node per partition, so the list is
deduplicated by node name and nodes in a `down`/`drained`/`fail`/`maint`
state are skipped — a job pinned with `--nodelist` to a drained node queues
until someone repairs it, which is neither an answer nor a failure.
`--survey-types` samples one node per distinct GRES instead; that is a quick
first look, not the answer. `MAX_JOBS` (default 64) is a guard against a
larger cluster, and the run says so when it truncates.

**Until that table exists**, training stays on `software` + `cpu`, which
passes no gpu arguments at all and is byte for byte what the 2026-11-24 run
converged under. Nothing was reverted to get there, because nothing needed
to be: that was always the default. Job 648949 was slow because it was
*asked* for `REALM_DEVICE=cuda`, and the card buys nothing for an MlpPolicy
— SB3 says so itself on every such run, and the network is 0.15 ms of a
118 ms step.

### What the software-rendering path taught us anyway

Under llvmpipe the node matters far more than the allocation: a bare step is
158 ms on the 32-core dual Xeon E5-2620 v4 nodes and 15 ms on 64-core EPYC,
which is clock plus roughly 3x the memory bandwidth that a software
rasteriser is bound by. Shrinking the Xvfb screen from 1280x1024 to 320x240
bought 2.4x on the slow nodes and nothing on the fast ones. Both are moot
with a GPU, but they are the levers if one is ever unavailable.

## Running several instances on one node

Not wired up — `WebotsEnv` is one env per Webots today. This is what the
image is ready for, recorded here so the launcher does not have to rediscover
it.

The image is prepared for it: `procps` and `psmisc` are installed (Ubuntu
22.04 ships neither, so there was no `ps` or `pkill` inside the image to find
an orphaned Webots with), and the bind points `singularity` needs are
pre-created rather than left to overlay support that 3.6.3 may not have.

Three things must be **per instance**, and all three are the launcher's job,
not the image's:

| per instance | why |
|---|---|
| `XDG_CONFIG_HOME` / `XDG_CACHE_HOME` | Webots writes `Webots-R2025a.conf` on exit. N processes sharing one `$HOME` race on it. `WEBOTS_DISABLE_SAVE_SCREEN_PERSPECTIVE_ON_CLOSE=true` is in the image for this reason and only covers part of it |
| `TMPDIR` | Webots keeps per-instance state under `/tmp`; singularity binds the host's |
| display and `--port` | already derived from `SLURM_JOB_ID` in the job scripts, which is unique **per job** — N envs inside one job need N of each, and `xvfb-run -a` is the probe that races and produces the GLX `BadValue` this repo has already chased once |

Webots does not exit when its controller dies, so the parent must reap:
`timeout` in each job script is the outer backstop, and the controllers call
`simulationQuit` themselves (`realm_tools/simulation_lib/webots_exit.py`).
With N children, a leaked Webots holds a render context and, under hardware
GL, the CUDA memory with it.

---

## It renders on the GPU. 2026-11-30

```
GPU3  | 530.30.02 | NVIDIA GeForce GTX 1080 Ti | NVIDIA GeForce GTX 1080 Ti/PCIe/SSE2
GPU4  | 530.30.02 | NVIDIA GeForce GTX 1080 Ti | NVIDIA GeForce GTX 1080 Ti/PCIe/SSE2
GPU6  | 530.30.02 | NVIDIA GeForce GTX 1080 Ti | NVIDIA GeForce GTX 1080 Ti/PCIe/SSE2
GPU8  | 530.30.02 | NVIDIA GeForce GTX 1080 Ti | NVIDIA GeForce GTX 1080 Ti/PCIe/SSE2
GPU9  | 530.30.02 | NVIDIA GeForce GTX 1080 Ti | SKIPPED -- no vglrun (see below)
GPU22 | 530.30.02 | NVIDIA GeForce GTX 1080 Ti | SKIPPED -- no vglrun (see below)
```

Four of six nodes report **the card** as the OpenGL renderer under
`vglrun -d egl0`, on Xvfb, with no root and no Xorg. That is the first time
anything in this project has rendered on a GPU, and it is the check the
Webots documentation itself gives: renderer names the card, or you are on
the CPU.

Everything above this section is the record of how long that took, and the
four retractions it cost. What finally made it work was two bugs, neither
about hardware:

- `__GLX_VENDOR_LIBRARY_NAME=nvidia` was being set for `vgl`, inherited from
  the `gpu` branch. It tells GLVND to load `libGLX_nvidia.so.0` for the
  application's own GLX connection — the one that goes to Xvfb, which has no
  NVIDIA GLX extension. The only path that *can* work on every card was
  configured to fail exactly the way the one that cannot does.
- `vglrun` was never on `PATH`. VirtualGL's `.deb` unpacks under
  `/opt/VirtualGL` and extends no `PATH`, and the Dockerfile only ever added
  `$WEBOTS_HOME`, so `command -v vglrun` failed even in an image that had it.

### GPU9 and GPU22 cannot resolve this account

Not a hardware result, and not about VirtualGL. The re-probe (jobs 650497,
650498) came back `INCONCLUSIVE` and said why — **every** section had failed,
with the same two lines each time:

```
WARNING: Could not lookup the current user's information: user: unknown userid 2281533
FATAL:   Couldn't determine user account information: user: unknown userid 2281533
```

singularity calls `getpwuid()` to build the container's passwd entry. Accounts
here come from AD through SSSD — the login shell shows the realm,
`chamilton4@forest.usf.edu` — and on those two nodes it is not answering, so
**no container runs there at all**. GPU3, GPU4, GPU6 and GPU8 read the same
`.sif` from the same NFS path in the same hour and reported the card.

This is almost certainly also what killed the pull job earlier, which was
read at the time as having landed on a storage node with no access. It did
not need to have: a compute node in `general` does this.

Two consequences:

- **`check_account()` runs first in `preflight()`**, so any Webots job on
  such a node stops in seconds saying the node cannot resolve the account,
  instead of leaving singularity's `unknown userid` to be interpreted. It
  asks `getent passwd $(id -u)`, which is the same name service
  `getpwuid()` uses, so it predicts the failure exactly.
- **The four Webots job scripts carried `--exclude=GPU9,GPU22` until
  2026-12-15,** when it was lifted on the report that both resolve the
  account again, putting the 1080 Ti pool back to six nodes. That exclusion was *broken nodes*, a different thing
  from the card-capability list `--gres=gpu:1080Ti:1` replaced, and it was
  always meant to be temporary.

  **It had been removed once before, on 2026-12-01, and restored the same
  day.** Worth knowing if this returns, because the argument for removing
  it is sound and was still wrong at the time. The argument is that
  `check_account()` covers these nodes better than an exclusion does — it
  runs on the host before singularity and exits in seconds naming the node,
  so a bad node costs a resubmit, not a walltime. What that misses is which
  node the scheduler picks: broken nodes are not busy, so they sit **idle**,
  and idle is what SLURM reaches for first. Two collections submitted to run
  in parallel put one on GPU8 and one on GPU9, where it died (job 652391). A
  cheap failure that happens on every submission is just a broken node kept
  in the pool.

  To test whether the account resolves:

  ```bash
  srun --nodelist=GPU9 --gres=gpu:1080Ti:1 --time=00:02:00 getent passwd "$(id -u)"
  ```

  Output means fixed. **The cause is known** (measured 2026-12-01, jobs
  652406 and 652408) and it is `nsswitch.conf` drift between nodes, not AD
  being down:

  | node | `passwd:` line | resolves? |
  |---|---|---|
  | GPU8 | `files slurm` | yes |
  | GPU9 | `files sss systemd` | no |

  The working nodes go through `nss_slurm`, which reads the user out of the
  job credential `slurmd` already holds, so they never query AD at all.
  GPU9 and GPU22 were left on the stock SSSD path and SSSD is not answering
  there. `id` shows it precisely: GPU8 prints
  `uid=2281533(chamilton4@forest.usf.edu)`, GPU9 prints the same uid as a
  bare number. SLURM delivers the right uid, gid and groups on both; only
  the mapping to names is missing. So the fix is one line per node rather
  than a domain-join investigation, and it breaks every container job on
  those machines rather than only these.

  `container/pull.sh` keeps its `--exclude=GPU9,GPU22`, for a reason the
  account fix does not touch: GPU22 ran job 650245 out of free disk on
  `/tmp` at 1 GB, and mksquashfs needs the space. Its `--gres` is a
  separate guard again, there to keep the pull off storage and
  infrastructure nodes where this account does not exist at all (job
  650246), not to select a card.

And the check that produced the earlier `SKIPPED` rows was wrong too: it read
any non-zero exit from `singularity exec ... test -x` as "the binary is
absent", which is also what a failed exec gives, and `2>/dev/null` discarded
the distinction. It is three-way now — PRESENT, ABSENT, INCONCLUSIVE — and an
exec failure prints what singularity said rather than being interpreted.
Without that fix this would still read as a VirtualGL problem.

### What this does NOT establish

`glxinfo` under `vglrun` is not Webots under `vglrun`. The renderer string
says the EGL path works for a trivial GL client; it says nothing yet about
whether Webots' own rendering gets faster, and the number that matters is
milliseconds per environment step against the 103 ms on record. That is a
render check away:

```bash
REALM_RENDER=vgl EMAIL_TO=you@usf.edu sbatch slurm/render_check.sh circ_lm8_r3
```

And switching renderers invalidates comparisons — see the rule above. A
dataset collected under llvmpipe and one collected under EGL are not the
same dataset, so this is a decision about future runs, not a free upgrade to
the ones on disk.

## One card: the GTX 1080 Ti nodes, 2026-11-30

Every job with Webots in it now asks for `--gres=gpu:1080Ti:1` — GPU3, GPU4,
GPU6, GPU8, GPU9 and GPU22, which SLURM reports as `gpu:1080Ti:4` and
`gpu:1080Ti:8`. `fit_place_fields.sh` deliberately does not: it is one large
matrix product, never opens a GL context, and the compute-only cards are the
best nodes for it.

This replaced `--gres=gpu:1` plus

```
--exclude=GPU1,GPU2,GPU45,GPU46,GPU47,GPU48,GPU49,GPU53
```

and the swap is worth recording, because the exclusion list was wrong in both
directions by the end. Its stated reason was that Webots renders through GLX
and a card with no display engine cannot provide it — true, and measured: on
an A100 `nvidia-smi` lists the device, `glxinfo` reports `Vendor: Mesa`, and
rendering drops to llvmpipe. But once the renderer went to software, *every*
card rendered through llvmpipe, so the list was keeping jobs off the A100s
for a property nothing used, while leaving in the slow Xeon nodes that
actually cost 10x. It also had to be edited by hand whenever the cluster
gained a card, and silently admitted jobs until someone did.

A GRES type request inverts both failures: a new 1080 Ti node is picked up
for free, a new anything-else is kept out for free. And it makes a sweep's
arms comparable by construction rather than by luck in what the queue handed
over, which matters more than queue time for a measurement.

It cannot be a variable. `sbatch` parses `#SBATCH` lines before any shell
runs, so the string is literal in each of the four scripts, and
`REALM_CARD_MATCH` in `slurm/_webots_env.sh` is the runtime half of the pair:
`preflight()` prints the card the job actually got and warns when it is not a
1080 Ti. It warns and does not refuse — a job that has reached the preflight
already holds the node, and the useful output is a line saying the timings
are not comparable, not a dead job. (See the gravestone of `gl_info()` for
what a check with authority costs here.)

`SLURM`'s spelling and `nvidia-smi`'s differ — `1080Ti` against `NVIDIA
GeForce GTX 1080 Ti` — so there are two constants side by side rather than
one that is subtly wrong half the time. `gl_probe.sh --survey` uses the
first, and surveys only these nodes unless `ALL_CARDS=1`.

### Why the survey came back empty, and it was not the cards

The first survey returned, from all six nodes, driver 530.30.02:

```
VGL-RESULT  GPU22 | 530.30.02 | NVIDIA GeForce GTX 1080 Ti | NONE -- vglrun produced no renderer
```

That reads like a hardware verdict. It was not. Two stacked bugs, neither
about the card:

1. **The image has no VirtualGL.** Every one of those logs opens with `NOTE:
   webots_r2025a-rl1.sif is not here; using webots_r2025a.sif` — the
   place-field paper's image, which predates the VirtualGL layer entirely.
   The `vgl` documentation in `_webots_env.sh` had warned about exactly this
   ("NEEDS AN IMAGE BUILT SINCE e9c03ea") and the probe did not check it.
2. **`vglrun` is not on `PATH` even in an image that has it.** VirtualGL's
   `.deb` unpacks under `/opt/VirtualGL` and extends no `PATH`, and the
   Dockerfile only ever added `$WEBOTS_HOME`. So `vglrun` was never a
   command, and `preflight()`'s `command -v vglrun` check would have failed
   on a correctly built image too.

Both fixed: `vglrun_path()` resolves `/opt/VirtualGL/bin/vglrun` by absolute
path (`VGL_BIN` overrides), the Dockerfile adds it to `PATH` so an
interactive `singularity shell` finds it as well, and the probe now reports
`SKIPPED -- no vglrun in <image>` instead of `NONE`. A missing binary is not
a verdict about a card, and the table must not be able to say otherwise.

**So the pending step is the image**, which has been pending since the
package was split:

```bash
gh workflow run build-webots-image.yml -f tag=r2025a-rl1
bash container/pull.sh
bash slurm/gl_probe.sh --survey
```

## Where things stand

**Done:** image builds and deploys; Webots runs headless on a compute node
and renders camera frames; no GPU needed.

**Done since, and corrected here on 2026-11-18** — this list previously
said all of the following was outstanding:

- **REALM's own controller runs headless.** `slurm/collect_data.sh` launches
  `simulation/worlds/collect_data.wbt` against the VPCE arenas in
  `simulation/worlds/environments/vpce/`. The claim that there was "no
  obvious VPCE `.wbt`" is stale: `collect_data.wbt`, `render_check.wbt` and
  `perf_probe.wbt` all exist.
- **No venv is built inside the container.** That was tried and abandoned —
  `slurm/_webots_env.sh` records why: it duplicated several GB (torch alone
  is ~3 GB), filled the home quota, and bought nothing the preflight does
  not verify directly. The interpreter comes from a **conda environment on
  the host**, named by `CONDA_ENV_NAME` (default `realm-vpce-rl`; the
  place-field paper's `realm-vpce` is deliberately left alone), bind-mounted
  into the image.
- **`runtime.ini` is no longer a hardcoded Mac path.** `write_runtime_ini()`
  in `_webots_env.sh` rewrites one per controller on every run, pointing at
  whichever interpreter that job resolved. The files are gitignored and
  machine-specific.
- **Webots' Python bindings are verified under 3.11.** The `preflight()`
  function imports `controller` inside the image before any world loads,
  alongside numpy, pandas, h5py, cv2, matplotlib, PIL and tqdm. A missing
  binding fails there with a clear message instead of as a Webots fault.
- **llvmpipe is benchmarked on the real world.** The numbers are in "Using
  the GPUs" below, measured per collection position on `circ_lm8_r0`.

**Done since, and corrected here on 2026-11-30:**

- **The preflight covers the RL packages.** It imports `torch`, `gymnasium`
  and `stable_baselines3` alongside the collection group, and reports the
  torch version, whether CUDA is visible, and which device was asked for.
- **RL training runs inside the container, and converges.** Software
  rendering, CPU policy, ~103 ms per environment step, 96 minutes for a run.
  The claim that `WebotsEnv` "has not yet run inside the container" is stale.
- **The image says what it is.** `/etc/realm-image.json`, printed by the
  preflight in every job log.
- **A job log says what else was on the machine.** `train_rl.sh` prints the
  number of other SLURM jobs on the node and the load average beside the core
  count. Job 637610's 234x and job 648949's 40-180x both had to be argued
  about after the fact because neither log recorded it.
- **The image is this repo's own.** `realm-webots-rl`, so a rebuild here
  cannot touch the place-field paper's image.

**Still not done:**

- **Separate `--nv` from node contention.** The one training run with
  `REALM_DEVICE=cuda` (648949) came back 40-180x slow, on GPU4, which had
  already done the same thing to a run with no driver bound. Two sufficient
  explanations, no controlled comparison. The test is two 20-episode runs on
  one node under `--exclusive`, identical but for `REALM_DEVICE`. Until it is
  run, training stays on `cpu` and `train_rl.sh` warns if asked otherwise.
  See "It was not 'no worse'" above.
- **`REALM_RENDER=vgl` is the default from 2026-12-02, and has still not
  been confirmed to produce a frame on a card.** Those two facts belong in
  one sentence. The survey of 2026-11-30 ran against an image with no
  VirtualGL in it, so it proved nothing either way; the bugs behind it are
  fixed and neither fix is confirmed. Jobs since have *asked* for vgl and
  logged it on their `Render :` line, which is not the same as a frame.

  There is no renderer check anywhere in the pipeline. A silent fall back to
  llvmpipe writes a dataset of exactly the right shape at 25× the cost, and
  a renderer that returns blank frames writes one whose features are
  identical everywhere — neither is noticed downstream. **Confirm with
  `render_check.sh` before committing a long run to the default**: it prints
  `pixels min/max/mean/std` per frame, and a std near zero is a blank
  render. That job exists for this and takes minutes.
- **RL: extern controllers.** `realm_tools/rl_lib/webots_env.py` is
  implemented and runs one env per Webots.
  Build it **extern-controller-first** (`WEBOTS_CONTROLLER_URL` +
  `webots-controller`), so the training script is the parent process and
  Webots is a subprocess it manages. That inversion is what allows SB3
  vectorised envs, N parallel instances each with its own Xvfb display and
  port, and checkpointing untied to Webots' process lifetime. Retrofitting
  it later means rewriting the process/lifecycle layer.
- **Helpdesk ticket** on the dead build service — still open. A working
  institutional builder, or a modern Apptainer module, would be cleaner
  than routing images through a public registry.

## Reference

Cluster facts worth not rediscovering:

- `singularity` at `/apps/singularity/bin/singularity`, version **3.6.3**.
  No `apptainer`. No unprivileged build.
- Compute nodes have `libGL`, `libX11`, and `libEGL_nvidia` — but **no**
  Xvfb, Mesa, or `glxinfo`. Those come from the container.
- Outbound HTTPS to `ghcr.io` works from compute nodes (401 on `/v2/` is a
  pass — the registry is asking for auth, which proves the path).
- Webots R2025a release assets: `webots_2025a_amd64.deb` (used here) and
  `webots-R2025a-x86-64.tar.bz2` (the no-container fallback: the tarball
  needs no root and bundles its own Qt).
