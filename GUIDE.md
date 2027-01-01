# Diffucore UI guide

Everything beyond the [README](README.md) quick start: the full feature list,
model setup, all three generation modes, the detailer, X/Y/Z sweeps, the gallery,
network/share flags, architecture, and status.

## Highlights

- **Seven model families, one interface**: Stable Diffusion 1.5, SDXL,
  **Anima** (a 2 B DiT built on Cosmos-Predict2, plus the 40-block
  Anima-2.9B), **FLUX** (FLUX.1 and
  FLUX.2 Klein), **Krea 2** (Raw and Turbo), **MOSS-Image**, and **Z-Image**
  (Turbo and Base). All seven do txt2img, img2img,
  and inpaint; the DiT families use
  soft, latent-mask inpaint (no dedicated inpaint model). Switch between them
  from the model bar.
- **Unified Generate workspace**: prompt and inputs on the left, the image in
  the middle, settings on the right, all on one screen without page scrolling.
  Switching between txt2img / img2img / inpaint keeps your prompt and settings.
  A closed settings section lists what is switched on inside it.
- **Runs, Compare and Timeline**: results are listed under the image by what
  changed between them, any two can be compared, and guidance windows can be
  dragged on a picture of the run. See [Under the image](#under-the-image).
- **X/Y/Z parameter sweep**: toggle it on inside txt2img to render a comparison
  grid across samplers, schedulers, steps, CFG, or seed. The assembled grid and
  every individual cell are saved to `outputs/`, sharing one seed for a fair
  comparison.
- **Prompt-based LoRA loading**: embed `<lora:name:mult>` directly in your
  prompt to load adapters on the fly.
- **Detailer**: an ADetailer-style toggle (and a standalone "Detail" action on
  any result or gallery image) that detects faces/hands with a YOLO model and
  inpaints each region at native resolution after generation. Works on
  UNet (SD/SDXL) and DiT (Anima, FLUX, Krea 2, MOSS-Image, Z-Image) backbones.
- **Tiled upscaler**: an Ultimate-SD-Upscale-style toggle (and a standalone
  "Upscale" action on any result or gallery image) that enlarges 2×/4× by
  re-running low-denoise img2img over overlapping tiles and feather-blending them
  back, so large factors fit in modest VRAM. Optional **ESRGAN** base (via
  `spandrel`) for genuine detail; Lanczos otherwise. Works on every family.
- **Prompt X-ray (Anima)**: open any saved image and see which part of it each tag
  drew, and which tags did little. See [Prompt X-ray](#prompt-x-ray-anima).
- **Live preview**: watch the image form during sampling. A fast latent→RGB
  approximation (no VAE decode) streams a rough preview each step; toggle it off
  in the Generate view. SD/SDXL and Anima. The result fits the window; turn off
  Settings → Display → "Fit to window" to see it at its actual pixels.
- **TeaCache**: opt-in sampling speedup for Anima that reuses the DiT's output on
  low-change steps, with a fidelity/speed threshold, a σ floor and optional
  calibration.
- **CFG guidance interval**: opt-in speedup for Anima and SD/SDXL that applies
  CFG only in a middle fraction of the sampling run and skips the negative-prompt
  model pass outside it (Settings → Sampler defaults).
- **DeepCache**: opt-in sampling speedup for SD/SDXL (under Speed,
  with an interval of 2 to 5). Every Nth UNet evaluation runs in full and the others
  reuse the deep up-path features, recomputing only the shallow blocks. The chip
  also applies to the detailer and the upscaler's tile passes, including the
  standalone Detail and Upscale actions.
- **Half-res layout steps (Anima)**: opt-in Generate setting. While σ is at or above
  the chosen value (default 0.95, the band where the layout is decided) every DiT
  call runs on a 2× downsampled latent and returns a full-res velocity; the sampler
  and later steps stay full res. Measured ~1.5× end to end at 1024×1536 on an RTX
  2060 and blind-tested as equal quality, but it changes the image for a given
  seed. Not with CUDA Graphs or torch.compile; TeaCache only caches the full-res steps.
- **Calibrated half-res (Anima).** Half-res steps tell the model a calibrated
  noise level instead of the pooled one, following NoiseShift (arXiv 2510.02307)
  re-fit for the pooled band: the shift that makes the half-res x0 closest to the
  full-res model's, measured on AnimaFranken v1.3 (9-26% lower error, largest at
  the top of the band). Only acts while half-res steps run (the chip, or
  `secant_onset` / `cogent3_pump_onset`). Off by default; old seeds change when on.
- **EWMA forecasting.** Opt-in Generate setting for every model family (SD 1.5,
  SDXL, Anima, FLUX, Krea 2, MOSS-Image, Z-Image) in txt2img, img2img and inpaint,
  ported from galpt's infinity-diffusion. The same two settings also apply to the
  detailer and to the upscaler's tile passes. On "share of steps" of the steps below
  "below σ" (defaults 0.15 and 0.75), spread evenly, the model is not called at all
  (cond, uncond and SLG passes). The sampler gets an exponentially weighted average
  (0.8 new, 0.2 old) of the x0 estimates from earlier steps instead. The first and
  last step always run. A higher share is faster but softens fine detail, and it
  changes the image for a given seed. Works with TeaCache, DeepCache, half-res,
  SLG and CUDA Graphs.
  - "below σ" is a flow-equivalent noise level, so one value means the same point
    of the run on every family. SD 1.5 and SDXL use a σ that goes well above 1,
    so the engine compares σ/(1+σ) with it. Their cutoff is σ = s/(1-s), so the
    default 0.75 is σ 3.0.
  - Shifted flow schedules keep most of their steps above 0.75. FLUX.2 klein
    forecasts none of its 4 default steps and 1 of 12 at 12 steps, so raise
    "below σ" there to see a speedup.
  - Anima: the share is capped by how many steps fall below σ (on pump_taper@32,
    8 of 32). Above 0.15 there, forecast steps run back to back (all 8 from 0.25
    up) and fine detail (irises, hair strands) smears.
- **Frequency guidance (Anima)** splits the CFG push into coarse shapes and fine detail (Sadat et al. 2025, FDG). Below σ 0.90 the coarse part gets "coarse CFG ×" times your CFG scale while fine detail keeps the full scale; above σ 0.90, where the layout is decided, guidance is unchanged. At CFG 7 the paper's SD3 setting is about 0.45 (3 coarse / 7 fine), aimed at less over-saturation and more detail. No extra model calls.
- **Reference image (Anima)**: with **Add reference** under the prompt, give one picture of a
  character, outfit or logo and the model copies its details without a LoRA (training-free reference
  attention). Each step the DiT also attends to the reference, noised to that
  step's level. **Side** places it next to the image and copies details (an
  outfit, a print) while keeping your prompt's scene; draw the item about as big
  as it will be in the output. **Frame** places it on the image's own grid and
  copies its pose and framing; it is read only while σ >= 0.8, because on later
  steps the overlaid reference leaves see-through ghosts. txt2img, img2img and
  inpaint, though in img2img/inpaint it can't change shapes the input already
  fixes (and Frame does nothing below strength ~0.8). About 1.4x slower at
  1024x1536 and ~2 GB more VRAM; not with TeaCache, CUDA Graphs or torch.compile.
  Detailer and upscaler passes run without it.
- **fp16 accumulation**: opt-in per-load perf flag. fp16-accumulated matmuls
  run at 2× the tensor-core rate on consumer GPUs (measured ~1.17× end-to-end
  on Anima on an RTX 2060, slight precision trade-off). All families.
- **fp16 vae**: opt-in per-load perf flag that runs the VAE in fp16 instead of
  fp32 (measured ~2.8× faster decode on Anima's Qwen-Image VAE on an RTX 2060,
  max pixel difference under 3/255). Also trims decode VRAM by 18-29%, so some
  decodes that would fall back to (slower) tiling fit untiled. Safe by construction:
  if a checkpoint's VAE overflows fp16 (rare, the A1111 `--no-half-vae` cases)
  the non-finite output is detected and that model's VAE permanently drops
  back to fp32: one retried decode, never a black image. All families.
- **fa2 attention (Turing GPUs)**: opt-in per-load perf flag for Anima, FLUX
  and SD/SDXL on Turing cards (RTX 20-series / GTX 16-series, sm75), where
  PyTorch has no flash-attention kernel. Swaps the attention for a community
  FlashAttention-2 port, measured ~1.5× on the attention kernel and ~1.10×
  end-to-end at 1024² for Anima on an RTX 2060 with fp16 accumulation on
  (stacks with it; grows with resolution). SDXL gains less (~1.03× per step):
  most of its attention is short cross-attention or 1024-token self-attention.
  SD1.5's head sizes (40/80/160) aren't supported and stay on SDPA. Anima's
  cross-attention under fa2 (also with int8 attn) skips the text context's zero
  padding to 512 tokens and corrects the softmax for it, the same result up to
  rounding: ~20 ms of a 670 ms step at 1024×1536 on an RTX 2060. Not bit-exact; incompatible with
  torch.compile. The chip only appears when the kernel is installed; it's a
  local-build optional extra, never required:
  `pip install` the [flash-attention-turing](https://github.com/ssiu/flash-attention-turing)
  repo into the app venv with `--no-build-isolation` (needs nvcc; on GCC 15+
  hosts add `-std=c++20` and `-Xcompiler -fpermissive` to `nvcc_flags` in its
  `setup.py`). Newer GPUs (sm80+) don't need it: they already use PyTorch's
  built-in flash attention, and this flag never engages there.
- **int8 attention (RTX 20-series and newer)**: opt-in per-load perf flag for
  DiT families. In-tree kernels (one for sm75, one for sm80+) that run Q·Kᵀ on
  INT8 tensor cores and P·V on fp16-accumulate tensor cores, the two formats
  GeForce cards run 4× and 2× faster than the fp32-accumulate math
  FlashAttention-2 uses. Measured on an RTX 2060 (Anima 1024×1536): ~1.75×
  faster than fa2 per self-attention call. On an RTX 5090: ~1.85× faster than
  PyTorch attention per call, and per Anima image (1024×1024, 30 steps, fp16
  acc + fused glue + fp16 VAE) 5.45 to 4.92 s, or 4.38 to 3.81 s together
  with the int8 flag. Not exact: per-call attention error is ~20× fa2's
  (cosine ≥ 0.9998 on real Anima layers), which on the ancestral samplers shows
  up as a different sample of the same quality rather than a softer one. It is
  deterministic, so a seed reproduces its image. Anima's cross-attention stays exact (fa2 when installed, else
  SDPA). Needs nvcc (12.8+ for RTX 50-series), ninja and a C++ compiler (MSVC
  Build Tools on Windows, untested there); the first load builds the kernel
  (~1 min, then cached). Incompatible with torch.compile. GTX 16-series cards
  are sm75 but have no tensor cores; untested there.
- **fused glue (Anima)**: opt-in per-load perf flag. Each DiT block's chain of
  small steps (LayerNorm, scale/shift modulation, casts, gated residual add, and
  the q/k RMSNorm + RoPE) runs as a few Triton kernels instead of ~40 separate
  passes over the activations. Measured on an RTX 2060 with int8 attn and fp16
  accumulation: ~1.38× per step at 1024×1536 (1104 to 801 ms), ~1.43× at
  832×1216. Within one fp16 rounding step of the unfused math (a whole step moves
  about as much as nudging 0.01% of the latent by one ulp), so not bit-exact.
  Works on any CUDA GPU with Triton (bundled with PyTorch on Linux); resolution
  changes never recompile. No effect under torch.compile, which fuses on its own.
- **INT8 models (Anima)**: ComfyUI's INT8 checkpoints (`int8_tensorwise`, with
  or without ConvRot, e.g. the Anima-ConvRot files on Hugging Face) load as-is
  from the DiT dropdown, and the opt-in **int8** load flag quantizes a normal
  bf16/fp16 Anima DiT the same way at load (about a second). The attention and
  MLP linears of every block but the first and last get int8 weights and
  per-token int8 activations (W8A8): the GEMM runs on int8 tensor cores
  (cuBLASLt), quantize and rescale are Triton kernels, and each MLP's GELU is
  fused into the hop between its two GEMMs. On Turing (RTX 20-series) a CUTLASS
  int8 GEMM applies the rescale itself and writes fp16, bit-identical to the
  separate pass and ~1.12× per step on top (1024×1536, all perf flags: 655 to
  580 ms; 38 to 33 s per 32-step image together with the cross-attention change
  under fa2 attention). It needs the `nvidia-cutlass` package from
  requirements.txt (C++ headers only) and the same toolchain as int8 attn; the
  first load builds it (~1 min, then cached), and without it the cuBLASLt path
  runs. Measured on an RTX 2060 with fp16
  accumulation, fused glue, int8 attn and fp16 VAE (1024×1024, 30 steps, CFG
  4.5): 32.7 to 28.5 s per image (×1.11-1.15 across runs), DiT weights 4.2 to
  2.5 GB, peak VRAM 7.7 to 6.1 GB. Images keep composition and quality but are
  not identical (a different sample, like int8 attn). LoRAs work: each touched
  layer is re-quantized with seeded stochastic rounding, since rounding to
  nearest would erase most of a LoRA's small deltas, and removing the LoRA
  restores the original int8 bytes. Needs an RTX 20-series or newer with Triton;
  elsewhere an INT8 file is converted back to fp16 at load (no speedup). Only
  `int8_tensorwise` is read; fp8 and nvfp4 files are rejected with an error.
- **35+ samplers, multiple schedulers**: Euler, Heun, DPM++ family, ER-SDE,
  SECANT, UniPC, cogent; Karras, exponential, sgm_uniform, flow, and more.
- **Gallery with metadata round-trip**: every generated image saves its full
  generation parameters as PNG metadata, with the names of the model, VAE and text
  encoder files. Browse past outputs grouped by date
  (phone-gallery style) in a swipeable fullscreen carousel and load any
  generation's settings back into the Generate view.
- **Metadata reader**: drop in any PNG to inspect its AUTO1111 / Forge or
  ComfyUI parameters and send them straight to txt2img.
- **Anima auto-defaults**: switching to Anima mode sets sampler / steps / CFG
  to sensible values (er_sde, 30, 4.0) automatically.
- **Seed recycle & randomize**: reuse the last seed or roll a new one with one
  click.
- **Selectable CPU offload & tiled VAE**: the offload default is auto-picked
  from your GPU's VRAM on startup (24 GB → keep everything resident, 16 GB → park
  encoders, 6–12 GB → full offload, ≤6 GB → `stream`), and you can override it
  per load (full / encoders / none / stream) to fit the model on your GPU.
  `stream` is the low-VRAM mode (ComfyUI `--lowvram` analog): it shuttles the
  backbone's blocks on/off the GPU one at a time, so SDXL's UNet or Anima's DiT
  fit a ~4 GB card where whole-backbone staging would OOM, at the cost of some
  speed. Works for SD/SDXL, FLUX, and Anima (FLUX always uses it). Because
  `stream` moves the backbone on and off the GPU per step, it can't be combined
  with `torch.compile`: enabling both auto-disables compile (with a one-line
  notice in the server log) instead of failing the load.
  Tiled VAE decode triggers automatically when a full-resolution decode
  wouldn't fit free VRAM, keeping large images within budget, or set the
  **VAE decode** mode in Settings to *Always tiled* to force it every time
  (Anima and SD/SDXL; FLUX always tiles).
- **Live progress**: sampling step/total streams to a real progress bar as the
  image is generated.
- **Multi-device & job queue**: drive it from several devices at once. Jobs
  (generate, sweeps, calibrations, and model loads) run one at a time through a
  shared FIFO queue, and one live event stream keeps every device in sync:
  queue contents, progress, previews, and which model is loaded. A second device
  (or a refresh) picks up the already-loaded model without reloading weights, and
  any job can be cancelled from any device.
- **Custom darkroom theme**: warm amber safelight aesthetics on a hand-rolled
  dark UI, Fraunces serif + Inter + JetBrains Mono fonts.
- **Extensions**: an AUTO1111 / ComfyUI-style extension platform. Drop a
  folder under `extensions/` (or install from a git/zip URL in Settings →
  Extensions) to add API endpoints, hook into generation and model loads, queue
  jobs on the shared worker, and add tabs/panels to the UI. A reference
  `example-watermark` extension ships with the app; see
  [`docs/EXTENSIONS.md`](docs/EXTENSIONS.md) for the full API.

## Install

```bash
# 1. Clone with submodules
git clone --recurse-submodules https://github.com/nawka12/diffucore-ui.git
cd diffucore-ui

# 2. Create a venv and install dependencies
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e ./diffucore

# 3. Install the CUDA build of torch for your GPU
#    cu130 for RTX 20-series and newer on an NVIDIA driver 580+; otherwise
#    cu124 (cu128 for an RTX 50-series on an older driver).
pip install torch --index-url https://download.pytorch.org/whl/cu130
```

Or run `./setup.sh` to do all of the above automatically. On Windows, run
`setup.bat` instead (double-click it or run it from a terminal).

### Update

To pull the latest UI code, sync the `diffucore` submodule to its pinned
revision, and refresh dependencies:

```bash
./update.sh          # Linux / macOS
```

```bat
update.bat           REM Windows
```

Both reuse the existing `.venv`, so run setup first if you don't have one yet.

If you update with a plain `git pull` instead, the launch script has a safety
net: it re-syncs `requirements.txt` whenever it changes (hash-gated, so it's a
no-op otherwise), so a newly added dependency won't surface as a runtime error.

## Usage

### Place your models

```
models/
├── checkpoints/             # SD/SDXL .safetensors or .ckpt (+ FLUX all-in-one)
├── diffusion-models/        # Anima / FLUX / Krea 2 / MOSS-Image / Z-Image DiT .safetensors
├── vae/                     # Anima / FLUX / Krea 2 / MOSS-Image / Z-Image VAE .safetensors
├── text-encoders/           # Anima / FLUX / Krea 2 / MOSS-Image / Z-Image text encoders .safetensors
├── loras/                   # LoRA adapters (.safetensors)
├── detailers/               # YOLO detection models for the detailer (.pt)
└── upscalers/               # ESRGAN-family models for the upscaler base (.pth)
```

The detailer needs `ultralytics` (installed via `requirements.txt`) and at least
one YOLO model in `detailers/`, e.g. ADetailer's `face_yolov8n.pt` / `hand_yolov8n.pt`.

The upscaler's ESRGAN base is optional: it needs `spandrel` (installed via
`requirements.txt`) and an ESRGAN-family model in `upscalers/`, e.g.
`4x-UltraSharp.pth`, or an anime model like `4x_IllustrationJaNai`. Without one
the upscaler falls back to a Lanczos base.

### Start the UI

```bash
./launch.sh          # Linux / macOS
```

```bat
launch.bat           REM Windows
```

Or, manually:

```bash
source .venv/bin/activate
python backend/app.py
```

By default the UI binds to `127.0.0.1` (localhost only). Flags passed to
`launch.sh` are forwarded to `backend/app.py`:

```bash
./launch.sh --listen        # bind 0.0.0.0, reachable from other machines on the network
./launch.sh --port 8000     # serve on a different port (default: 7860)
./launch.sh --listen --port 8000
./launch.sh --share         # public link via a Cloudflare quick tunnel
```

The launch scripts also pass `--autolaunch`, which opens the UI in your default
browser once the server is up; running `python backend/app.py` directly skips it.

With `--listen`, several devices can use the UI at once. They share one job
queue and one live event stream, so any device sees the running queue and
progress, and a device that opens the page after a model is loaded starts
already loaded, with no reload. Generations from different devices simply queue up
and run one at a time.

With `--share`, the UI is exposed over a public `trycloudflare.com` URL (printed
to the console) so you can reach it from anywhere, with no Cloudflare account or
login needed. The `cloudflared` binary is used from your `PATH` if present,
otherwise downloaded once and cached in `.cloudflared/`. The tunnel closes when
you stop the server. Anyone with the link can reach your UI, so treat it as
public.

### Load a model

1. Open the model panel from the model name at the left of the status bar (it
   opens by itself when nothing is loaded) and pick a file in the **Model**
   dropdown. It lists everything in `checkpoints/`
   and `diffusion-models/`, sorted into sections by architecture (SDXL, SD 1.5,
   Anima, Krea 2, FLUX.1, FLUX.2, MOSS-Image, Z-Image), which is read from the file's header, so
   picking a file also picks the model type. Type to search. A file whose
   architecture isn't recognized (a `.ckpt`, say) gets a **Load as** dropdown
   instead.
2. For a split model (Anima, Krea 2, MOSS-Image, Z-Image, or a FLUX DiT), check the VAE and text
   encoder dropdowns. Each lists the files that fit the picked model first, and
   switching models swaps in a fitting file when the current one is for another
   architecture. A FLUX all-in-one checkpoint needs nothing else; CLIP-L is for
   FLUX.1 only.
3. Click **Load**. The status bar shows the model and its VRAM usage. Loading a
   large model (e.g. Anima's multi-GB files) prints per-stage progress to the
   server terminal, so a slow load is distinguishable from a stuck one. With a
   split model, changing one file and clicking **Load** again reads only that file.

### Generate

In the **Generate** view, pick a mode (**txt2img**, **img2img**, or
**inpaint**), enter a prompt, adjust your sampler / steps / CFG, and click
**Generate**. The sampler and scheduler dropdowns are grouped into sections and
searchable: focus one and start typing (`2m sde` finds `dpmpp_2m_sde`), then
pick with the arrow keys and Enter. **Add LoRA** puts a LoRA's tag at the end of the prompt. Progress streams to a live bar, a rough **live preview** updates in
the canvas as it samples (toggle it off above the image), and the final result
takes its place. The status bar shows the running job; click it for the whole queue.

On a phone, **Prompt**, **Image** and **Settings** are three views beside the
**Generate** button.

#### Under the image

**Runs.** Each result joins the list under the image until the page is reloaded.
Results that differ only by seed share a card, and a card's title is what changed
since the generation before it, with the old value struck through: "Scheduler
trifocal ~~beta_mix~~". Prompts list only the tags or sentences that changed.
**Use settings** puts a card's settings back into the form, including the CFG
window in Settings, and keeps your seed and the loaded model. The settings are read
from the image's own metadata, so upscales and detailer passes are listed too. The
knobs under Settings → Sampler & scheduler that it doesn't record (curvature, eta_max,
the beta and linear_quadratic values) can't show up as a change.

**Compare** splits the image: the shown result on the left of the line, the
one before it on the right. Drag the line, or click another result to put it on
the right. Below it are the settings that differ, each side's value under its own
image, plus the time each took. The right side stays when you generate again, so you
can keep testing against one reference.

**Timeline** (Anima and MOSS-Image) draws the next run step by step: the noise
curve, and a bar for every step CFG, SLG, Frequency guidance, Half-res, TeaCache or
EWMA forecasting acts on. Drag a bar's end, or a whole CFG or SLG bar, and it snaps to
the steps; the arrow keys do the same on a focused end. The number fields follow.
Moving the CFG bar saves to Settings → Sampler & scheduler, since that is where the
CFG window lives.

For **img2img** and **inpaint**, drag an image onto the input zone (or click to
browse); in **inpaint**, paint over the region to repaint; tune the brush size
or clear the mask to start over.

LoRAs can be activated inline: `a castle in autumn, <lora:autumn_style:0.8>`.
The tag set stays loaded between images, so only the first image after a change
of LoRAs or weights pays the load.

Parentheses in a tag work with or without the A1111 backslash:
`enterprise (azur lane)` and `enterprise \(azur lane\)` are the same prompt on
every family. On SD and SDXL keep the backslash, since a bare `(` means emphasis
there.

> Before 2026-12-24, Anima, Krea 2, MOSS-Image, Z-Image and FLUX read the
> backslashes as part of the name, and Anima drew some characters as someone else
> because of it. An old seed with `\(` in its prompt therefore gives a different image now;
> type `\\(` for the old reading.

`(red scarf:1.3)` gives a tag more weight on Anima, SD and SDXL, and `:0.7` less.
On Anima going up is a gentle nudge that acts mostly in the first steps, and does
next to nothing for a character name; going down to 0 is the same as deleting the
tag. The other families read it as plain text.

> **The first image is slower**, and so is the first image at each new
> resolution. The first generation pays a one-time GPU warmup (CUDA kernel
> loading + cuDNN autotune) that later images reuse, so subsequent images at the
> same size are noticeably faster. This is expected, not a stall.

**Generating again with the same seed and settings only redoes what you changed.**
The info line lists what was `reused`:

| You changed | What runs again |
| --- | --- |
| VAE (split models, txt2img) | the decode |
| Upscaler settings | the upscaler and the detailers after it |
| Detailer settings | the detailers |
| One stacked detailer's model or prompt | that detailer and the ones after it |

The image is identical to a full run. Two cases still sample again after a VAE
change: img2img, inpaint, Edit and runs with a reference image, because the VAE also
reads their input, and a `_reward` sampler when the new VAE makes it pick another
candidate (5 of 24 changes in a test). Seed -1 always makes a new image. The last
images are kept in RAM, up to 512 MB.

### Working with Anima

Anima is an LLM-conditioned DiT, and its `shift = 3` flow schedule makes a few
settings behave differently from SD/SDXL. A few things worth knowing (none are
bugs, just how the model responds):

- **Don't write extremely short prompts.** Anima reads its prompt through
  Qwen3-0.6B and an LLM adapter (T5 is only a tokenizer there; there is no
  T5-XXL model). Danbooru tags, natural language and a mix all work: tags go in
  the order quality/meta/year/safety, 1girl/1boy, character, series, `@artist`,
  then general tags, and a natural-language part should be at least two
  sentences. A one-line prompt gives weak guidance and drifty results, most of
  all in img2img and inpaint, where the prompt has to carry more of the image.

- **+ Tags** and **+ Sentences** (under the prompt) add to your prompt and keep what
  you typed; **Tags → Sentences** replaces it. The same button again gives another
  variation, another one builds on the result (**+ Tags**, then **Tags → Sentences**
  works well), and **Undo** goes back a step. Tags suit one character;
  with two or more, sentences can say whose hair is purple.
  - Characters named by their Danbooru tag are looked up in a table of 34,000, so
    their hair, eyes, ears, tail, horns and skin come out right. Hair and eye tags
    you type yourself win over the table, and it says nothing about clothes.
  - **+ Tags** adds up to 15 real Danbooru tags (plus the character's looks),
    suggested by [TIPO v2.1](https://huggingface.co/KBlueLeaf/TIPO-v2.1-1B-A200M).
    The first click downloads it (2 GB, Kohaku License 1.0: commercial use above
    $25,000 revenue needs the author's permission after three months). It runs on
    the CPU, so it takes no VRAM: a few seconds a click, longer for the first.
  - **+ Sentences** adds two or three descriptive sentences. Anima's own text
    encoder is too small to write them well, so this runs the model set in
    **Settings > Prompt enhance**: by default Krea 2's
    `qwen3vl_4b_bf16.safetensors` (Comfy-Org), any Qwen3, Qwen3-VL or Qwen3.5-9B file
    works. About 9 s on an RTX 2060. The **INT8** option there runs it in 4.4 GB of
    VRAM instead of 7.7 GB, for 8 GB cards.
  - **Tags → Sentences** says your whole prompt in plain English and adds next to
    nothing: names with their series, looks, clothes, pose, camera. Quality, year,
    safety and `@artist` tags have no words in a sentence, so they stay in front as
    typed, and LoRA tags stay too; weights like `(smile:1.3)` are lost. The result is
    checked against your tags, and the model gets one more try at what it left out.
    It runs the same model as **+ Sentences** (Qwen3-VL-4B, Qwen3-4B or Qwen3.5-9B;
    Anima's own 0.6B can't do it).
  - **Change** does what you tell it to the prompt that is there: `change her clothes to
    a maid outfit`, `replace the cat with a dog`, `change to frieren`. Only the tags and
    sentences that have to change do; weights, `@artist` and LoRA tags stay as typed. A
    message says what changed, **Undo** takes it back, and Enter again gives another try
    at the same request. A character swap also swaps the series, `1girl`/`1boy` and any
    hair and eye tags, and leaves clothes, pose and place alone. On a prompt of tags it
    comes from the character table, so it is instant and needs no model. Anything else
    takes about 5 s on an RTX 2060 with the model from **Settings > Prompt enhance**;
    Qwen3.5-9B follows requests better than Qwen3-VL-4B. Krea 2 has it too, with its
    own encoder.
  - Qwen3.5-9B misreads sloppy prompts a little less often than Qwen3-VL-4B (1 of 20
    against 3 of 20 in our test) at the same speed. Use an INT8 file: 9.8 GB on disk,
    8.6 GB of VRAM. The
    [uncensored one](https://huggingface.co/mdevoz/qwen3.5_9b_ultra_uncensored_heretic_int8_convrot)
    also writes explicit prompts, which the official model mostly refuses; its
    uploader states no license.

- **Experimental: Qwen3.5 text encoder.** Anima ships with a Qwen3-0.6B semantic
  encoder, but the newer `cosmos-qwen3.5` hybrid (Mamba2-SSM + gated-attention)
  encoders are also supported: the Anima-packaged **4B** (`qwen35_4b.safetensors`)
  and the raw **0.8B base** (`qwen_3_5_08b_base.safetensors`). Drop either into
  `models/text-encoders/` and select it as the Anima text encoder; the right
  architecture and vocab are auto-detected (no other setting changes). The 0.8B
  is the lighter pick (≈0.8 B params, BF16, closer to the stock 0.6 B); the 4B
  is heavier (fp8, higher VRAM/RAM, slower encoding). Treat output quality as
  experimental and uncalibrated for both.

- **Anima-2.9B.** The 40-block layer expansion of Anima loads like any other
  Anima DiT (same VAE and text encoder; the depth is read from the file). It is
  ~1.5× slower per image than the 2 B base. LoRAs trained on the 28-block Anima
  are remapped onto 2.9B's original blocks automatically (the status line says
  "28-block LoRA remapped"); the 12 inserted blocks get no LoRA delta.

- **Anime-tuned VAE (Qwen2D).** [Anzhc](https://github.com/Anzhc)'s
  [Qwen2D-Anime-VAE](https://huggingface.co/Anzhc/Qwen2D-Anime-VAE) is a decoder
  tune of Anima's VAE that reduces oversharpening and noise. Drop its
  `.safetensors` into `models/vae/` and pick it as the Anima VAE; the 2D layout
  is converted on load. Same latent space and speed as the stock VAE; the
  result is a slightly softer, cleaner decode.

- **img2img strength is more aggressive than the number suggests.** The
  `shift = 3` schedule front-loads noise, so a given strength injects far more
  than the same value on SD/SDXL: around `0.6` already noises away most of the
  input's structure. To restyle while keeping the composition, use a **low
  strength (~0.2–0.4)** and a detailed prompt; reserve higher values for
  near-full regeneration. If img2img seems to "lose" your input, lower the
  strength.

- **Inpaint wants high denoise.** Anima has no dedicated inpaint conditioning, so
  at partial denoise the original content bleeds into the masked region and
  ghosts through the fill. For a clean repaint use **denoise ~0.9–1.0**; drop to
  ~0.35–0.45 only for subtle, structure-preserving edits.

- **For fast, low-step sampling, prefer a deterministic multistep sampler.**
  Anima's rectified-flow trajectory converges fine detail (faces, small text)
  faster under a deterministic 2nd-order solver than under the ancestral /
  annealed samplers (`er_sde`, `secant_anneal`). The ancestral noise injection
  needs more steps to settle, so it can garble small details at low step counts.
  **`dpmpp_2m` on the `beta` schedule stays clean and coherent down to ~16–20
  steps**, where `er_sde` / `secant_anneal` want ~24–30 for the same result, at
  the same per-step cost. `res_multistep` and `gradient_estimation` are
  equivalent, and the scheduler barely matters for these (`beta`, `flow`,
  `sgm_uniform`, `simple` all work). Avoid `lcm`, `dpmpp_sde`, `lms`, `ipndm_v`,
  and `dpmpp_3m_sde` at low steps; they go muddy or break.

- **`exp_heun_2_x0`** is a deterministic 2nd-order option in the same family: a
  true single-step exponential Heun (two model evaluations per step, no multistep
  history) instead of `dpmpp_2m`'s one-eval history-reuse multistep. It costs one
  extra evaluation per step but needs no warm-up history, which can help at very
  low step counts; image-quality A/B versus `dpmpp_2m` is still pending.

- **`seeds_2` / `seeds_3`** (SEEDS, Gonzalez et al., NeurIPS 2023,
  arXiv:2305.14267, clean-room from the paper) are stochastic single-step
  solvers for the reverse SDE: exponential Runge–Kutta in half-logSNR with
  2 (`seeds_2`, midpoint) or 3 (`seeds_3`) model evaluations per step. What sets
  them apart from `dpmpp_sde` is the noise: every stage of a step reads the same
  Brownian path, so the step's total noise is the exact SDE's. On a Gaussian
  test at 20 steps, `seeds_3` lands within 0.5% of the true variance, while
  independent per-stage noise loses about a quarter of it. (`dpmpp_sde` did
  exactly that until 2026-10-11 and came out too smooth; it now chains its two
  noise draws too.) Like any SDE sampler they want more evaluations than the deterministic
  multistep solvers (the paper's wins are at 90–270 evaluations), so compare
  `seeds_3` at 10 steps with a 30-step deterministic run, not at equal steps.
  All families. Image-quality A/B on Anima is still pending.

- **`uni_pc` / `uni_pc_bh2`** (UniPC, a unified predictor-corrector multistep
  solver) are deterministic and, like `dpmpp_2m`, stay ~one model evaluation per
  step, because the corrector's evaluation doubles as the next step's history. The
  corrector gives them an edge over `dpmpp_2m` at the same step count, so they're
  a strong low-step default. `uni_pc` uses the `bh1` solver variant and
  `uni_pc_bh2` the `bh2` variant (often a touch better at very low steps); both
  default to 3rd order and ramp the order down over the final steps.

- **`sa_solver` / `sa_solver_pece`** (SA-Solver, Xue et al., NeurIPS 2023,
  arXiv:2309.05019) are a stochastic Adams *predictor-corrector* multistep in
  half-logSNR space, one of ComfyUI's core few-step workhorses. Each step first
  re-derives the current latent from the x0 history (the corrector, more
  accurate than the raw prediction), then predicts the next latent with
  exponential-integrator coefficients; the SDE form re-injects seeded Gaussian
  noise on a middle 20–80% band of the schedule, and `eta=0` makes it the pure
  deterministic ODE. Offered for every family (flow-aware, like the DPM++
  family). `sa_solver_pece` adds the final "E", a re-evaluation of the
  corrected state, for a few extra NFEs of accuracy.

- **`cogent`** is this project's own sampler, and the one to try if you like
  `secant_anneal`. It keeps that family's σ-annealed ancestral burn-in (noise at
  high σ, vanishing as σ→0) but replaces two things. The deterministic core is the
  full 2nd-order exponential integrator (`dpmpp_2m`'s, in half-logSNR space)
  instead of σ-space Euler plus a capped secant nudge. And the weight on that
  2nd-order correction is **measured every step** rather than hardcoded:
  `psi = max((1 + 2·rho)/3, 1 − e^−h)`, where `rho` is the cosine between the last
  two changes in the model's x0 estimate. That reads how much of the correction is
  real signal versus noise (a merged or imperfect model damps itself
  automatically, a clean one keeps the full textbook coefficient), and the
  `1 − e^−h` term is the integrator's own step weight acting as a floor, so a
  coarse step never loses the correction it needs. Two dot products per step; no
  extra model evaluations.

  On an analytically-solvable flow benchmark it tracks the exact trajectory ~2.3×
  more accurately than `secant_anneal` at matched steps, and lands 12–25% closer
  to the target distribution under a deliberately imperfect model at 8 and at
  24–32 steps (it gives up a few percent in the 12–16 step band). **Use 24+ steps**,
  where its margin is largest; at ≤12 steps a deterministic solver like
  `stork2` or `uni_pc_bh2` is still the better pick. It honours the shared
  `eta_max` knob (`eta_max=0` makes it fully deterministic), and unlike the rest
  of the `*_anneal` family it is **not flow-only**: it is offered for SD/SDXL and
  FLUX too. Benchmarked offline against a known ground truth; not yet A/B'd on
  real images. See `docs/cogent.md`.

  **Scheduler: use `flow` (or the near-identical `simple` / `sgm_uniform`), or
  `linear_quadratic` at 24–32 steps.** This is the one place cogent does *not*
  follow its siblings. `secant_anneal` and `euler_ancestral_anneal` want a
  high-σ-dense schedule; cogent inherits the exponential core's preference for
  fine, smooth steps at the *low*-σ end instead. On the benchmark, `beta`,
  `beta_mix` and `smoothstep` cost it 2–4× (after the shift map they leave a
  coarser minimum λ-step, which also pins the gate's floor too high to damp), and
  `normal`, `infinity`, `infinity_htds` and `kl_optimal` are worse still. That
  ordering is a property of the shared DPM++(2M) core rather than of the gate:
  the same core with the gate pinned to 1 degrades on exactly the same schedules
  and by roughly twice as much. So treat it as "cogent likes what `dpmpp_2m` likes", not as a quirk. Note
  the absolute cross-scheduler ranking is the weaker half of the offline evidence:
  which σ placement suits a real model depends on where that model's error lives,
  so it is worth an A/B on your own checkpoint.

- **`cogent3`** is `cogent`'s idea carried to third order: the same measured
  gate on the 2nd-order term (`psi_1 = max((1+2·rho_1)/3, 1 − e^−h)`) plus a
  second measured gate on the 3rd-order term (a difference of differences, the
  noisiest quantity in the family), scaled by `psi_2 = (2+3·rho_2)/5`, the
  Wiener shrink on the coherence of consecutive *second* differences of the x0
  history. With both gates pinned to 1 and `eta_max=0` it is bit-for-bit the
  deterministic DPM-Solver++(3M) flow integrator (`dpmpp_3m_sde` with `eta=0`);
  the point of the second gate is that on a rough / merged velocity field the
  3rd-order term damps itself back to cogent's 2nd-order behaviour instead of
  amplifying the model's error (the failure mode that made 3rd-order samplers
  "go muddy or break" at low steps). **`psi_2` deliberately has no floor**: the
  term is never load-bearing, so turning it fully off is not a failure mode,
  and the first 3rd-order-capable step bootstraps `psi_2` from `psi_1`. Same
  family knobs as cogent (`eta_max`, shared panel knob; `eta_max=0` is
  deterministic), one model evaluation per step, all families, prefer 24+
  steps. Offline benchmarked against a known ground truth. See
  `docs/cogent3.md`.

  **Cogent4 is the optional per-channel form of these measured gates.** In
  **Settings → Sampler & scheduler defaults → Cogent gate**, `global`
  keeps the original gate and remains the default; `per-channel`
  estimates a separate shrink for every latent channel over its spatial axes.
  It applies to `cogent`, `cogent3`, and `cogent3_pump`, and the selected arm is
  written to PNG metadata as `Gate reduce`. It needs a 4-D spatial latent
  (SD/SDXL or Anima); token-packed FLUX falls back to the global gate. The
  offline toy gives Cogent4 a
  small deterministic win at every tested step count and a rough-model win at
  8–16 steps, but a loss at 24–32. On the real-image review sheets the plain
  `cogent3` cells were ties; the clear visual win was
  `cogent3_pump` + `beta` at 24 steps, where per-channel produced the more
  coherent dress and arms. Treat it as a checkpoint/step-dependent option, not
  a universal upgrade.

- **`rsi` (Recursive Self-Improvement, Anima only)** is a deterministic,
  self-tuning 2M multistep solver with no visible refinement loop: one model
  evaluation per step, no reward model or tagger, and no half-res pass. It uses
  the same flow-aware exponential integrator in half-logSNR λ-space as
  `dpmpp_2m`, with a second-order correction whose coefficient is measured
  online: `c = clamp(g · c_lin(h) · psi, −rsi_trust, rsi_trust)`. The gain
  `g` starts at 1.0 and is EMA-learned per image from the realized x0 slopes
  (`g ← (1−rsi_rate)·g + rsi_rate·g_obs`, skipping near-zero slopes) and never
  goes below 0; the first step has no history and takes the plain base step. So
  do the steps where CFG or SLG switches on or off, or frequency guidance takes
  over: x0 jumps there, which is not a trend to extrapolate or learn from.
  `rsi_gate` applies the coherence gate `psi` to the correction; with
  `rsi_rate=0` and `rsi_gate=False` it reduces to the fixed 2M flow core. On the
  default deterministic path (`eta_max=0`) output is bit-reproducible for a seed. Its
  three knobs live in **Settings → Sampler & scheduler defaults**:
  `rsi_rate` (default 0.25, online gain EMA), `rsi_trust` (1.0, clamp ±), and
  `rsi_gate` (on). Use **24+ steps**, where the measured correction has room
  to work. The info line and PNG metadata report the corrected-step range as
  `RSI: c=c_min..c_max`; `info` also carries `c_min`, `c_max`, `c_mean`, `g`
  and the corrected-step count (`steps`). Offline benchmarked; real-image A/B
  pending.

- **`cogent3_pump`** is `cogent3` plus a **high-σ coherence pump**, the one
  mechanism `infinity_aether` actually owes its coarse-structure strength to,
  isolated from the band-pass stack it ships with and given a hard low-σ
  shutoff. Aether adds grain scaled by `1 − C` (the structure-tensor coherence
  of the denoised prediction) *on top of* a completed step, so the next model
  call sees a latent noisier than the σ it is handed and has to explain the
  excess as signal: a structure-generation pump aimed at exactly the regions
  that have not committed yet, held off the contours that have. At high σ the
  nearby modes it hops between differ in coarse properties (mass, pose,
  proportion, which is why aether reads character stature well); at low σ they differ in
  texture, which is why the same mechanism turns skin and gradients to mush.
  So here it is gated: full strength above `sigma_frac` 0.70, ramped to zero at
  0.45, **off below**, and it lives in the `σ_next != 0` branch so it can never
  touch the final latent. Two constants are the whole difference from aether,
  which pins both to SD-tuned absolutes: the *gate* uses the family-invariant
  `σ` (flow) / `σ/(1+σ)` (VE) coordinate, and the *amplitude* scales with
  absolute σ. (Measured: on a 24-step `flow` schedule aether's terminal floor
  injects 0.0289 into the *finished* latent, 34× what the same code does on an
  SDXL karras schedule, where the tail sits below its `σ > 0.02` gate. Running
  aether under `beta_mix` or `smoothstep` avoids this, since both land their
  last σ at 0.003–0.015; under plain `flow` it does not.) `pump_strength=0` is
  bit-for-bit plain `cogent3`. 4-D only, so not available on FLUX. Same
  `eta_max` panel knob as the rest of the family, at 28–32 steps. **Scheduler
  pairing is a real trade, measured on images:** `beta_mix` wins prompt
  coherency, `smoothstep` wins fine detail. The detail half is explained:
  beta_mix's final λ steps are 1.90–2.10 against smoothstep's 1.373, 38–53%
  coarser exactly where fine detail resolves, despite reaching a lower terminal
  σ (0.0030 vs 0.0086). The coherency half is **not** explained: beta_mix
  delivers *less* pump energy (0.88×) and fewer high-σ steps. The surviving
  candidate is that it covers the same λ distance in the pumped band (10.5–10.7
  for both) in fewer, bigger steps, so each injection gets 10–15% more
  denoising before the next. That is a modest effect for a large perceptual gap,
  so treat it as unproven.

  **In practice the standout is prompt coherency**, not the character stature it
  was built to chase (that improved too, but it is not the headline). That fits
  the mechanism better than the original target: stature belongs to an object
  the model has already decided to draw, so it lives in *coherent* structure the
  `1 − C` weighting deliberately protects, whereas prompt adherence is about
  what gets drawn at all in still-ambiguous regions, which is exactly what the
  pump perturbs, forcing the CFG-guided model to re-answer "what belongs here?"
  many more times than an accurate solver ever asks. A solver that commits to a
  partly prompt-compliant layout will then refine *that* layout faithfully; it
  has no mechanism to restructure. Two knock-on rules: if detail feels soft,
  **raise** `pump_end` first (shut the pump off earlier; it earns its keep at
  high σ), and don't set a CFG guidance interval that drops the uncond pass
  inside the pumped band, since CFG re-deciding is the whole point.

  Offline the coarse-structure gain sits inside noise (the toy never tested
  prompt adherence); what does reproduce offline is that the low-σ shutoff costs
  no coverage and gains sharpness over pumping all the way down.

- **`cogent3_pump_rate` + the `pump_taper` scheduler** aim to get the look of
  `cogent3_pump` + `pump_dual` at 50 steps in about **30 steps**. Both come from
  measurements of that 50-step run:

  *The tail can be short.* Replaying the 50-step run and swapping only its
  refinement tail (σ < 0.45) on the same scene: 8 steps down to σ 0.058 vs 5
  steps down to 0.094 was judged "almost identical" (RMSE ~5/255). 4 steps moved
  it ~11/255 and 3 steps ~17/255. 2 steps visibly thickened and darkened line
  art.

  *The band's work is at the top.* The model's x0 prediction changes fastest
  where CFG switches on (σ ≈ 0.98) and through σ ≈ 0.9, and about 10× slower by
  σ 0.7–0.45. `pump_dual` spaces its band evenly in λ, so at 30 steps the top
  gets 0.19 λ per step instead of the 50-step run's 0.115.

  So `pump_taper` keeps `pump_dual`'s layout (burn-in step, pumped band down to
  σ 0.45, tail ending at `flow`'s σ(t = 1/steps)), with two changes. The tail is
  about 13% of the run (4 steps at 30). The band's steps start at the 50-step
  density (0.12 λ) and widen to 0.35 λ at the knee.

  *The pump dose depends on step count.* `cogent3_pump` adds a fixed amount of
  noise per step, so fewer steps means less pump: 30 `pump_dual` steps deliver
  about 0.8× the 50-step dose. `cogent3_pump_rate` scales each injection by the
  exact variance of an Ornstein–Uhlenbeck step of that λ size, calibrated so a
  `pump_dual`@50 band step gets exactly today's amount. It delivers the same dose
  at any step count, including `pump_taper`'s wider lower-band steps. Everything
  else is `cogent3_pump`, with the same panel knobs.

  **Set the CFG interval end to 0.8 with `pump_taper`.** The interval is a
  fraction of the *steps*, and the tapered grid packs more steps at high σ, so
  0.75 stops CFG at σ ≈ 0.69 (vs 0.555 on `pump_dual`@50). 0.8 stops it at
  ≈ 0.54.

  **Status: the design is measured, the result is not.** Each piece was
  measured separately, but `cogent3_pump_rate` + `pump_taper` @30 has not yet
  been judged against the 50-step run across seeds. On one seed, whether small
  accessories came out right depended on the noise draw even at 50 and 100
  steps, so judge coherency over several seeds.

- **`cogent3_pump_onset` (Anima only)** is `cogent3_pump_rate` with the layout
  band (σ ≥ 0.90) sub-stepped ×2 and run at half resolution. It takes your
  normal step count: only the steps that lie wholly in the band are split in two
  (in λ), and the first step from σ 1 is never split. The extra steps are cheap
  because the band runs at half res, so it is faster than `cogent3_pump_rate`
  at the same step count. It aims at prompt coherence and hands/anatomy, which
  are decided in that band. It switches "Half-res layout steps" on by itself
  (at σ 0.90, or at your own threshold if that is lower).

- **`secant_onset` (Anima only)** is `secant_anneal` with the layout band
  (σ ≥ 0.90) sub-stepped ×2 and run at half resolution, like `cogent3_pump_onset`.
  Below σ 0.90 it is `secant_anneal` on your grid, so use it with `beta_mix` and
  your usual CFG interval and SLG window; they land where they did. About 15%
  faster than `secant_anneal` at the same step count. It switches "Half-res
  layout steps" on by itself (at σ 0.90, or your own threshold if lower).

- **`cogent3_reward` (Anima only)** is plain `cogent3` plus a
  best-of-6 pick of the layout: 6 particles run the half-res layout band
  (σ ≥ 0.90), each from the same noise with its own random stream. At σ 0.90 each
  one is scored by the WD tagger on a cheap half-res lookahead, using your
  prompt's own danbooru tags (mean log probability), and the best one is finished
  at full res. Sentences count too: "sits by a window with long red hair" gives it
  `sitting`, `window`, `long hair` and `red hair`. Needs at least 3 non-count tags
  in the prompt (`1girl`, `solo` don't count), else it is plain `cogent3`. Costs about 1.5x a plain run; the
  Metadata and info line say which particle won. Not with
  "EWMA forecasting"; img2img and inpaint run plain `cogent3`.

- **`secant_anneal_reward` (Anima only)** is `secant_anneal` with the same
  best-of-6 layout pick as `cogent3_reward` (same scoring and limits; without
  enough prompt tags it is plain `secant_anneal`).

- **`cogent3_pump_onset_reward` (Anima only)** is `cogent3_pump_onset` with the
  same best-of-6 layout pick as `cogent3_reward` (same scoring and limits; plain
  `cogent3_pump_onset` without enough prompt tags).

- **`secant_onset_reward` (Anima only)** is `secant_onset` with the same
  best-of-6 layout pick as `secant_anneal_reward` (same scoring and limits;
  plain `secant_onset` without enough prompt tags). Its layout band takes twice
  the steps, so each particle costs a bit more than in `secant_anneal_reward`.

- **`cogent3_pump_rate_reward` (Anima only)** is `cogent3_pump_rate` with the
  same best-of-6 layout pick as `cogent3_reward` (same scoring and limits; plain
  `cogent3_pump_rate` without enough prompt tags). Pairs with `pump_taper`.

- **Avoid negative tags (Anima reward samplers).** The pick also scores against
  the negative prompt's danbooru tags: each one the WD tagger finds on a particle's
  lookahead costs log(1 - p), so one clearly present item outweighs the prompt
  tags. Tags that are also in the prompt are ignored, and quality words
  (`worst quality`, `jpeg artifacts`) aren't tagger tags, so they do nothing. On 12
  saved runs, items that were in 34% of the plain picks were in 5% with the
  penalty, for a small loss in prompt-tag score. Off by default; the metadata
  lists the penalized tags after `avoid=`.

- **Fast reward read (Anima reward samplers).** Each particle's lookahead to the
  finished image takes 3 model calls instead of 6. On 16 saved runs it picked as
  well as the 6-call read and was about 3.6 s faster per image (k=6, 1024×1536,
  RTX 2060). The preview comes out a little different, so some seeds pick a
  different particle. Off by default; the metadata shows `read=3`.

- **The `secant_tilt` scheduler** is built for `secant_anneal` and replaces
  `beta_mix` as its pairing. It came from measuring where AnimaFranken v1.3
  decides what (1024×1536, CFG 5, CFG interval 0.1–0.75):

  *Above σ ≈ 0.98 nothing happens.* Before CFG switches on, the x0 prediction
  barely moves.

  *Anatomy is decided at the top.* Coarse layout is half decided by σ 0.89, and
  mid-size parts (hands, faces) by σ 0.82. The x0 prediction changes fastest
  right after CFG switches on.

  *Detail is decided inside the CFG band, not in the tail.* Fine detail is half
  decided by σ 0.68 and 80% by σ 0.33. Swapping only `beta_mix`'s last 8 steps
  (σ < 0.29, after CFG ends) for evenly spaced ones moved the image by RMSE
  1–3/255 on the same scene, with no change in sharpness.

  So `secant_tilt` starts at σ 0.985 and spaces its steps by a λ-density
  `0.6·exp(−0.4·λ) + 0.4·uniform` down to σ 0.01. At 32 steps it moves 5 steps
  from σ 0.3–0.75 into σ 0.98–0.89, where the structure forms, and keeps the
  CFG interval's σ range almost exactly `beta_mix`'s ((0.276, 0.979] vs
  (0.287, 0.979] at 0.1–0.75). The `shift` slider does not affect it.

  On a 12-image A/B it matched `beta_mix` on detail and sharpness. In normal
  use it was judged better on **niche anatomy**, the kind generic prompts rarely
  stress. Use it with `secant_anneal` at 30–32 steps.

- **The `relay_tilt` scheduler** pairs with `cogent3_pump_rate` and aims to
  keep its prompt coherency while getting the anatomy of `secant_anneal` +
  `secant_tilt`.

  *What the two combos share.* From σ 0.985 down to 0.45, `secant_tilt` and
  `pump_taper` place their steps almost alike (at 50 steps: 21 vs 22 in
  σ 0.985–0.89, 13 vs 15 in 0.89–0.45).

  *Where they differ.* With a step-fraction CFG interval of 0.1–0.75,
  `pump_taper` turns CFG off at σ ≈ 0.67, while `secant_tilt` keeps it on to
  ≈ 0.27, through the mid σ where hands and limbs settle. `relay_tilt` takes
  the second: 28% of its steps run uniform in λ from the pump cutoff (0.45) to
  σ 0.01, which puts the end of a 0.1–0.75 interval at σ ≈ 0.24. Above the
  cutoff its λ-density is `0.8·exp(−0.4·λ) + 0.2·uniform`, so σ 0.985–0.89,
  where anatomy forms right after CFG switches on, keeps as many steps as
  `pump_taper` (14 at 32, 22 at 50), and σ 0.89–0.45, where fine detail
  settles, as many as `secant_tilt` (13 at 50, 8 vs 9 at 32). The `shift`
  slider does not affect it.

  *What was tried and dropped.* A first version used `exp(−0.25·λ)`, which left
  the anatomy band 12 steps at 32, fewer than either parent; anatomy broke on
  niche prompts. The pure `exp(−0.4·λ)` that fixed it left σ 0.89–0.45 only 7
  evaluations at 32, and `secant_anneal` came out softer than on
  `secant_tilt` (about 8% less fine-detail energy over 6 images). Giving the
  same run `secant_tilt`'s mid band, everything above σ 0.89 unchanged,
  sharpened 5 of 6 same-scene pairs. A `relay` sampler that turned off
  `cogent3`'s multistep correction while pumping changed images so little
  (same seed, near-identical result) that it was removed. Running the pump under CFG in
  σ 0.70–0.45 also turned out not to matter: stopping it at 0.70 gave
  near-identical images.

  **Status:** the mid-band fix is new; being judged in normal use.

- **The `trifocal` scheduler** (Anima) gives each of the three stages of an
  image its own step spacing. At 32 steps and shift 3 it puts 10 / 13 / 9 steps in Layout
  (σ ≥ 0.95), Shapes (0.95 to 0.3) and Detail (below 0.3); `beta_mix` puts
  6 / 18 / 8.
  - **Layout** is densest at σ 1: 5 of its 10 steps start above σ 0.985 (3 on
    `beta_mix`), and the first one goes from σ 1 to 0.997.
  - **Shapes** crowds both ends of its band and spreads out in the middle. Two
    of its steps then split the two widest gaps, near σ 0.80 and 0.72, where
    prints and about half the fine detail settle.
  - **Detail** stays even down to σ 0.249, then gets denser up to the last stop
    (0.003).

  Steps is the real step count, and it needs at least 9. Like `beta_mix`, the
  `shift` slider moves its stops.

  **Status:** new. It came out of by-eye rounds against ten other designs, which
  were dropped.

- **`stork2`** (STORK-2, ICLR 2026, arXiv:2505.24210, clean-room) is a
  deterministic multistep solver built from a stabilized Runge–Kutta–Gegenbauer
  stage cascade driven by Taylor-extrapolated "virtual" stage velocities, still
  one model evaluation per step, like `dpmpp_2m`. In effect it is a 2-step
  Adams–Bashforth whose derivative correction (the noisiest term of any
  multistep solver) is slightly *damped* (≈0.463 instead of 0.5 at the default
  9 stages), trading a sliver of formal accuracy for robustness. On
  flow-matching benchmarks (SANA, FLUX.1-dev) the paper measures it beating
  Flow-UniPC and Flow-DPM-Solver++ at 7–10 steps, which makes it worth an A/B
  against `uni_pc` at low step counts here. Works on all families (SD/SDXL,
  Anima, FLUX); pair with `beta`/`flow` like the other multistep solvers.
  Image-quality A/B on Anima is still pending.

- **`stork4`** (STORK-4, same paper, clean-room) is the paper's stronger
  variant: it swaps the stage cascade for ROCK4, a fourth-order
  Runge–Kutta–Chebyshev method. With the virtual stage velocities the cascade
  integrates the velocity's Taylor polynomial exactly (checked against the
  ROCK4 tables to 2.5e-4), so it runs in closed form and the stage count
  drops out. The result is `stork2` *without* the damping: a variable-step
  2-step Adams–Bashforth (identical to `ipndm_v` held at order 2). The paper
  measures it ahead of `stork2` on SANA at 7–10 steps (MJHQ FID 6.67 vs 7.59
  at 8 steps); at 30–50 steps the two should be close. One model evaluation
  per step, deterministic, all families.

- **`infinity`** is an implementation of
  [Infinity Diffusion](https://github.com/galpt/infinity-diffusion)'s sampler
  (MIT, tracking the 2026-07-17 upstream rework): Euler plus an
  invariant-gated IIR correction that tracks both the *velocity* (first
  difference) and, from the third step, the *acceleration* (second
  difference) of the denoising derivative through EMA filters: deterministic,
  one model evaluation per step, all families. Before each step three
  invariants gate the correction: its magnitude is clamped to 50% of the
  derivative's, it is halved if the derivative reversed direction, and it
  drops to a pure Euler step when both trigger, so the correction only acts
  where the trajectory is smooth enough to trust it.

  One deliberate deviation from upstream: each difference is divided by the
  step size it was measured over *before* it enters the EMA, and the filter
  output is multiplied by the current step size after. On a uniform sigma grid
  those factors cancel and the recursion is upstream's bit-for-bit; on a
  nonuniform one it is the step-size-consistent form of the same filter, which
  upstream's raw fixed gains are not. Measured against a converged reference,
  that is a ~3× accuracy gain on `flow`/`normal` and `infinity`, and it turns
  `karras` from a grid this sampler could not integrate (worse than plain
  Euler) into one it handles comfortably. The trade is real but small:
  `sgm_uniform`/`simple`, `kl_optimal` and `linear_quadratic` give some
  accuracy back, while staying well ahead of Euler. **Pair it with the matching
  `infinity` scheduler** (upstream's recommended combo) or `normal`/`flow`.
  Note this changes `infinity`'s output for a given seed versus earlier
  releases. Image-quality A/B on Anima is still pending.

- **`infinity_realism`** is the same project's `realism` branch. Upstream
  rewrote it wholesale on 2026-07-21, and what ships here now is that rewrite:
  the same first-order step as `infinity` (upstream writes it as
  `x ← r·x − (r−1)·x0`, which is Euler in σ space) plus a **variance
  stabiliser**: before each step, every channel's spatial standard deviation
  is pulled toward its running average by a fraction that ramps smoothly with
  three things: how far the spread has drifted, how far into the trajectory you
  are, and the step count. The last of those is a Turbo/LCM guard: at 4 steps
  the running average has nothing useful to correct toward, so the correction
  is held to a third of its strength.

  Everything that used to define this branch is gone: the x0-space EMA filter,
  the invariant gates, and the `0.2·σ` noise injection that gave it its grain.
  It is **deterministic** now, and the gentlest member of the family rather
  than the grainiest: plain Euler with a spread correction that is deliberately
  inert for the first third of the run. If you were using it for texture, use
  `infinity_aether` instead.

  The upside of losing the injection is that the flow restriction goes with it.
  That injection was an absolute `0.2·σ` that ignored how far the step
  travelled: on Anima at flow shift=3.0 over 32 steps the first step injected
  18.8× what it removed (46× under the `infinity` scheduler, whose sine warp
  shrinks that gap further), and 28 of 32 steps over-injected, which is why the
  sampler was SD/SDXL-only. With it deleted there is no absolute noise scale
  left, so **Anima offers it again**. FLUX still does not: the stabiliser takes
  a per-channel statistic over the spatial axes, and FLUX packs its latent into
  a token sequence before sampling.

- **`infinity_omega`** is the same project's `omega` branch, and it is a
  different kind of thing from the two above. **Its integrator is plain Euler**:
  both `infinity`'s invariant-gated correction and the intermediate `micro`
  branch's second-order term were dropped upstream along the way, so as an ODE
  solver it is strictly weaker. What it adds is a per-step *spatial* filter.
  Each step's velocity field is split into three bands with a Gaussian pyramid,
  and the finest band is amplified by up to 25% where a local standard-deviation
  map says high-frequency structure already exists (plus a
  difference-of-Gaussians term that, at ≤3.8% strength on an already-small band,
  is close to a no-op). Below 7 steps the whole filter is bypassed and it is
  exactly `euler`.

  Two stabilizers sit alongside it, and **which of them runs depends on the
  family**. NQVP holds the denoised prediction's per-channel spread near its
  running average and is **SD/SDXL only**: upstream gates it on `sigmas[0] ≥ 5`
  as an explicit "not a flow model" test, since it exists to tame the large
  early-step swings that `σ·ε` produces on variance-exploding models. AVN damps
  each channel's *velocity* spread toward its running average and runs on
  **every family**; it can only ever shrink a spread, never grow one, which is
  upstream's current answer to CFG oversaturation.

  AVN is new as of upstream's 2026-07-25 rework and it replaced ACS, which is
  worth knowing if you have used this sampler before. ACS pulled each channel's
  spatial *mean* halfway to an early-seeded average every step, a DC-level
  correction, and on a 16-channel flow latent that is how you manufacture a
  colour cast. An earlier build here dropped upstream's `σ_max < 8` gate,
  which left ACS running on Anima where ComfyUI never ran it, and produced
  exactly that: a heavy cyan cast and a flat, fogged image. Upstream reached
  the same conclusion from the other end, first excluding flow models from
  ACS, then deleting ACS outright in favour of AVN, which touches only the
  spread, only downward, and acts on the velocity rather than the prediction.
  The gate is gone because nothing left in the stack can cast.

  The practical consequence: **on Anima, omega now stabilizes something.**
  Through the previous build it was LPVD + AHFRI + DoG on Euler with nothing
  held back at all. Any Anima impression of this sampler formed before
  2026-08-09 describes that older build. One caution on upstream's evidence
  either way: its benchmark measures FFT power density, which the band gain
  inflates by construction, so it is not independent support for the detail
  claims.

  **SD/SDXL and Anima only**: the band split is 2-D convolution over the
  latent's spatial axes, and FLUX packs its latent into a token sequence before
  sampling, so omega is absent from the FLUX dropdown. Costs about 6 ms/step of
  extra CPU work on a 1024px Anima latent, i.e. well under 1% of a real step.

- **`infinity_aether`** is upstream's newest branch (added 2026-07-30), built
  on omega's stack. Everything omega does is still there (Euler, the pyramid,
  the nano-band gain, NQVP on SD/SDXL, AVN everywhere), and the isotropic
  difference-of-Gaussians term is replaced by a **material-aware** one. Each
  step, nine Laws texture-energy filters label every pixel as flat, skin,
  line art, or fabric, a contrast-invariant edge map scores faint edges as
  strongly as bold ones, and the band-pass is weighted per class: line art
  follows the edge maps, skin and fabric blend in an isotropic term to lift
  micro-texture, flat regions are suppressed. On top of that: directional
  shading on the coarse band masked to coherent structure, a normalization that
  rescales the enhanced velocity back to its original energy so none of this
  can push the trajectory, a decay that fades every enhancement to zero below
  σ 0.15, and **stochastic grain** gated to low-coherence regions: the flat
  walls and backgrounds where models tend to go smooth.

  It is the closest thing in this family to what `realism` used to be, and the
  right place to go for texture now. Seeds reproduce here (upstream's do not).

  **Treat Anima results as unvalidated.** Every threshold in the branch (the
  σ 0.80/0.15 decay knees, the σ ≥ 0.80 shading window, the grain's `0.25·σ`
  capped at 0.08) is an absolute number compared against raw sigma, and the
  decay band alone spans nearly two thirds of a flow model's entire σ range
  against under 5% of an SD model's. This is the same construction that made
  old `realism` unusable on flow, though not the same severity: the grain here
  is capped absolutely and gated to flat pixels, where realism's `0.2·σ` was
  neither. Still, on flow this is substantially a different sampler from the
  one upstream tuned, and the grain is proportionally much heavier relative to
  what each step removes. **SD/SDXL and Anima only**, same 4-D reason as omega.
  The most expensive sampler here (roughly 20 depthwise convolutions plus nine
  5×5 Laws filters per step), though still small next to a real forward pass.

  The **`infinity` scheduler** (same project, all families) is `normal`'s
  linear timestep ramp warped by a sine perturbation: the first step's gap
  shrinks (a gentler start) and the last step's grows (more room for the
  final cleanup), with the strength adapting to the step count: near-linear
  at low steps, fully perturbed from 30 up. Every sigma still comes from the
  model's native σ(t), so unlike sigma-space schedules (`karras`,
  `exponential`) it never asks the model to denoise at a noise level it was
  not trained on.

  The **`infinity_htds` scheduler** (from `omega`/`nano`, all families) bends
  that same linear ramp with a hyperbolic tangent whose curvature grows with
  the step count, flattening back to linear at 4 steps or fewer. Upstream
  calls it a "tail-density" schedule and claims it spends up to 45% of the
  budget at low noise; the formula it ships does the opposite: the curve is
  convex, so sigma is held high through the early trajectory and plunges at
  the end. At 50 flow steps it puts 7 sigmas below half of σ_max where
  `normal` puts 13. It is ported as upstream wrote it, since that is what
  upstream's comparisons were made against, and it does pair coherently with
  `infinity_omega` (whose detail gain is also strongest at high sigma). Just
  reach for it to spend steps on structure, not on texture.

### Working with Krea 2

Krea 2 is a 12.8 B single-stream DiT from Krea, in two checkpoints that share
one network: **Raw** (the pretrained base, 28+ steps with CFG) and **Turbo**
(distilled, 8 steps, no CFG pass). Get the files from
[Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2):

- DiT: `krea2_turbo_int8_convrot.safetensors` or `krea2_raw_int8_convrot.safetensors`
  (13.5 GB; the bf16 files are 26 GB) into `diffusion-models/`
- text encoder: `qwen3vl_4b_bf16.safetensors` (Qwen3-VL-4B) into `text-encoders/`
- VAE: `qwen_image_vae.safetensors`, the same file Anima uses

Things worth knowing:

- **Variant.** The load form picks Raw or Turbo from the DiT filename; override
  it if a renamed file guesses wrong. Changing it resets steps / CFG / sampler
  to that variant's defaults (Raw: 28 steps, CFG 5.5; Turbo: 8 steps, CFG 1).
- **CFG is offset by one from Krea's docs.** Krea's guidance g is CFG g + 1
  here: Krea's 4.5 is 5.5. CFG 1 skips the negative-prompt pass (Turbo).
- **Scheduler `krea2`** is each checkpoint's own shift (Raw scales it with
  resolution; Turbo was distilled at a fixed one). The shift slider only
  applies to `flow`.
- **Raw was trained up to about 1 MP**; Turbo handles 1 to 2 MP.
- **Low RAM / VRAM.** Krea 2 always streams its DiT. When the files don't fit
  in free RAM, the DiT and text encoder are read straight from the files
  (page cache) instead of RAM copies, so the 13.5 GB INT8 DiT runs on a 12 GB
  GPU with 23 GB of RAM (RTX 2060: about 29 s per Turbo image at 1024²,
  about 4.7 min per Raw image).
- **LoRA** works in both formats in circulation (ComfyUI `diffusion_model.*`
  and diffusers `transformer.*`). Krea 2 LoRAs are applied as a side branch
  instead of being merged into the weights, so they need no extra RAM and
  switching them is instant. Tip: Raw with Comfy-Org's
  `krea2_turbo_lora_rank_64_bf16` and the **Turbo** variant setting gives
  Turbo-speed images from Raw (and lets Raw-trained LoRAs run at 8 steps).
- img2img, inpaint, the detailer and the upscaler work as for Anima. TeaCache
  is not available for Krea 2.
- **Enhance** (under the prompt) rewrites a short prompt or a tag list
  into the detailed description Krea 2 reads best, using Krea 2's own text
  encoder (Qwen3-VL-4B-Instruct) as a chat model, so nothing extra to
  download. `<lora:…>` tags are kept, each click gives a new variation, and
  **Undo** restores your prompt. It queues like a generation (ahead of
  waiting images) and takes about 25 s on an RTX 2060, where it briefly moves
  the GPU-resident DiT blocks to RAM to make room for the 8 GB model (the
  **INT8** option in Settings > Prompt enhance needs 4.4 GB instead).
- **License.** The weights are under the Krea 2 Community License (commercial
  use only below $1M annual revenue; deployers must run content filtering).
  Diffucore ships no weights. The UI's NSFW filter can be part of that
  filtering; whether it is enough for your deployment is yours to judge.

### TeaCache: faster Anima sampling

**TeaCache** (opt-in, Anima only) skips recomputing the 28-block DiT on steps
where its output barely changes, reusing the cached result instead, a large
speedup over the smooth middle of a trajectory. Enable it in the Generate panel.

- **Incompatible with CUDA Graphs.** TeaCache's cached tensors live inside the
  compiled forward, and each graph replay overwrites them, so the request is
  rejected with a clear error at submit. Pick one: TeaCache (with plain
  `torch.compile` or no compile) for stochastic/varied work, or CUDA Graphs for
  maximum raw throughput at a fixed resolution.

- **Threshold is the speed/fidelity knob.** TeaCache accumulates how much the
  step input drifts and forces a real recompute once that crosses the threshold;
  higher = more skipping = faster but lower fidelity. There is no universal sweet
  spot; it depends on your sampler and step count. High step counts with
  single-step or secant-family samplers stay near-lossless up to ~0.3–0.5. Start
  low and raise it until quality dips.

- **Never skip below σ (default 0 = off).** Steps below this noise level always
  run the full DiT. Late steps drift least, so the accumulator treats them as the
  safest skips, yet they are the steps that clear the last injected noise:
  skipping them leaves grain and mottling in flat areas. Noise-injecting samplers
  cannot avoid that without a floor. Measured on `cogent3_pump_rate` +
  `pump_taper` at 50 steps (AnimaFranken v1.3, 1024×1536, CFG 4.5, three
  prompts): the pump and ancestral noise hold the raw per-step drift at
  0.34–0.45 through the whole band, so any raw threshold above ~0.34 also skips
  one of the last two calls, and anything lower skips nothing. Calibrated
  coefficients map that drift to 1.4–6 and skip only the final two calls: no
  speedup, only grain. With the floor at 0.45 (the scheduler's detail tail) and
  calibration off:

  | threshold (raw) | floor | speedup | result |
  |---|---|---|---|
  | 0.5 | off | 1.83× | mild grain |
  | 0.8 | off | 2.15× | heavy grain |
  | 0.5 | 0.45 | 1.65× | clean |
  | **0.8** | **0.45** | **1.88×** | **clean** |
  | 1.0 | 0.45 | 2.21× | loses prompt details (hair color, streaks) |

  Past ~0.8 so much of the pumped band is skipped that the pump stops
  re-deciding the image. Any setting that skips in the band also changes the
  fine sample for a seed, so a cached render is a different, equally clean
  image rather than a faster copy of the uncached one.

- **Multistep solvers (`dpmpp_2m`, `res_multistep`, `ipndm`) have essentially no
  usable TeaCache window; get their speed from fewer steps instead.** These
  linearly combine the current and previous model evaluations, so reusing a stale
  one on a skipped step breaks the update. The drift between their steps is also
  tiny, so the threshold scale is far smaller than for other samplers: even
  `≤0.012` only skips ~1 step (~4%, negligible), and pushing higher corrupts the
  image in stages (color cast at ~2 skips → distorted anatomy at ~5 → blur at
  ~7+) long before you get a real speedup. Since `dpmpp_2m` already stays coherent at
  16–20 steps (see *Working with Anima*), lowering the step count is the clean,
  controlled way to go faster with it; reserve TeaCache for the single-step /
  ancestral samplers that tolerate skipping.

- **Calibration (Settings → TeaCache).** Calibrating fits a per-architecture
  polynomial that remaps the raw per-step *input* drift into an estimate of the
  *output* change, so the threshold tracks what actually matters for fidelity. It
  runs once for the Anima family, is cached to `models/teacache_cache/anima.json`,
  and is then reused for every Anima checkpoint. The fit depends on depth, so
  Anima-2.9B gets its own (`anima_40blocks.json`); calibrate once with 2.9B
  loaded.

- **Use calibrated coefficients (toggle, on by default).** When on, generation
  applies that fitted polynomial. Turn it **off** to gate on the raw estimate
  instead; the threshold then *means* something different, so re-tune it.

- **Forecast basis (dropdown, HiCache by default).** Skipped steps don't freeze
  the cached residual; they extrapolate it from its recent history. **HiCache**
  (arXiv:2508.16984) weights that history with damped Hermite polynomials
  (order 2, σ=0.5), which track the curved, turning trajectories where a linear
  forecast overshoots; **TaylorSeer** is the previous linear (order-1)
  extrapolation. The skip *decisions* (threshold, calibration) are identical
  under both; only what a skipped step outputs changes, so no re-tuning is
  needed when switching. Measured on Anima (RMSE vs the uncached image, same
  skip pattern): HiCache is clearly better with ancestral samplers (6–15%
  lower error on `euler_ancestral`, TeaCache's recommended pairing); on
  deterministic `euler`+`flow` it's a wash to marginally worse, so pick
  TaylorSeer there if you're chasing exactness. Images written before this
  option record TaylorSeer in their metadata and restore with it.

- **Decision rule (dropdown, "Input drift" by default). The EasyCache option is
  experimental and measured to be worse.** The rule decides *when* to skip, and
  is independent of the forecast basis above (which decides what a skip
  outputs). **Input drift** is TeaCache's own rule, described throughout this
  section. **Output change** is EasyCache ([arXiv:2507.02860](https://arxiv.org/abs/2507.02860)):
  it measures the model's transformation rate on computed steps and accumulates
  a *predicted output change* per step, recomputing once that reaches the
  threshold (which it reads as the paper's τ; calibration does not apply and its
  chip is hidden). It is kept as an option because the theory is sound and it may
  suit samplers not tested here, but on this repo's Anima setups the drift rule
  won, so **leave this on Input drift unless you are experimenting**. Measured at
  768², CFG 4.5, three seeds, RMSE against the same config's uncached image:

  | config | drift | easy (matched skips) |
  |---|---|---|
  | `secant_anneal`/`beta_mix`/32 | 4 skips, RMSE **1.6**, 1.06× | 7 skips, RMSE 19.4, 1.20× |
  | `secant_anneal`/`beta_mix`/32 | 15 skips, RMSE 28.9, 1.59× | 13 skips, RMSE 30.5, 1.52× |
  | `euler_ancestral`/`flow`/28 | 12 skips, RMSE 24.0, 1.53× | 13 skips, RMSE 29.8, 1.64× |
  | `cogent3_pump`/`beta_mix`/28 | 2 skips, RMSE 11.3, 1.04× | 4 skips, RMSE **10.9**, 1.12× |
  | `dpmpp_2m`/`flow`/25 | 19 skips, RMSE 45.8 | 17 skips, RMSE 119.4 |

  Two things are worth knowing if you do experiment with it. **The paper's τ is
  the wrong scale for Anima**: 0.05 skips *nothing* here; the useful range is
  roughly **0.2–0.9** on ancestral samplers and around **0.05** on `dpmpp_2m`, so
  it does not transfer across that divide the way it is supposed to. And the
  skips it does buy land in the wrong place: the predicted change falls
  monotonically along an ancestral trajectory, so the rule spends its whole
  budget recomputing early and puts **every skip in the low-noise half**, where
  fine detail is being resolved. The one place it beat the drift rule on all
  three seeds is `cogent3_pump` at τ 0.4 (and, on one seed, `dpmpp_2m` at τ 0.05,
  which gets a slightly wider usable window than it has under drift). Those are small
  wins, not a reason to switch. Images written before this option record `drift`
  in their metadata and restore with it.

- **Uncond threshold scale (Settings → TeaCache, default 1 = off).** Multiplies
  the threshold for the *negative-prompt* cache stream only, so it skips more
  than the positive one. Off by default and worth understanding before raising:
  the uncond pass is not the less important one. At CFG *s* the guided velocity
  is `v_uncond + s·(v_cond − v_uncond)`, so an error in the uncond branch enters
  with weight `|1 − s|`: 3.5 at CFG 4.5, against the positive branch's 4.5. It
  is only empirically *smoother*, which is why it already skips more than the
  cond stream at an equal threshold (measured here: it skipped on 4.9% more
  steps than the cond stream did, across 88 cached runs). Raise it only if your
  own A/B says the extra skips cost nothing.

- **When to turn calibration off.** Calibration is fit on a single *deterministic
  Euler* trajectory over the flow schedule, so it matches deterministic samplers
  best. Stochastic / second-order samplers (e.g. `secant_anneal` on the `beta`
  schedule) run a trajectory the fit never saw, where it can both recompute
  *more* (slower) and place those recomputes on the wrong steps (lower fidelity,
  i.e. "seed-breaking"). If a calibrated run is somehow **slower and worse** than
  uncalibrated, that's the mismatch: turn calibration off for that sampler and
  tune the raw threshold directly. Re-calibrating won't fix it: the calibration
  loop is deterministic and can't reproduce an ancestral sampler's dynamics.

### CFG guidance interval: skip the negative-prompt pass

Every CFG step normally runs the model twice (positive + negative prompt).
Research on guidance ([Kynkäänniemi et al., 2024](https://arxiv.org/abs/2404.07724))
shows CFG only earns its keep in a middle band of noise levels, so the **CFG
start / CFG end** knobs (Settings → Sampler & scheduler defaults) let you apply
it only between those fractions of the run. Outside the band the negative-prompt
pass is skipped entirely: each skipped step costs half as much.

- `0 / 1` (the defaults) guide every step, so behavior is unchanged.
- `0 / 0.75` is a good first try: full guidance while composition and palette
  form, conditioned-only for the final quarter, where CFG mostly sharpens what's
  already decided. At 12 steps on Anima that measured ~1.12× end-to-end.
- **Raising `start` above 0 is a further free speedup, measured, and the
  recommended tuning.** This is the paper's headline direction (skip guidance at
  the *highest* noise). Measured at 768², 3 seeds × 2 prompts × `secant_anneal`
  and `cogent3_pump`, TeaCache off, against `0 / 1`:

  | interval | speedup |
  |---|---|
  | `0 / 0.75` (today's suggestion) | 1.13× |
  | `0.1 / 0.75` | 1.19× |
  | `0.2 / 0.75` | **1.25×** |

  No visible quality loss at either start value, on any seed, including on a
  deliberately *short* prompt, which is where Anima's reliance on its LLM
  conditioning made a loss most likely. What does change is the **composition**:
  guidance at high noise is what decides framing and pose, so raising `start`
  gives you a genuinely different sample from the same seed, and on the detailed
  prompt a composition tag like `full body` held less reliably at `0.2` than at
  `0.1`. So: **`0.1 / 0.75` if you lean on composition tags or want to stay near
  your existing seeds, `0.2 / 0.75` for the most speed.** The shipped default is
  still `0 / 1` (off); these are your knobs to set.
- Applies to Anima and SD/SDXL (t2i, img2img, inpaint) and composes with
  TeaCache. FLUX is guidance-distilled (no CFG pass), so it's unaffected. When
  active it's recorded in PNG metadata as `CFG interval: start-end`.
- **By noise level (Anima).** A share of steps lands on different noise levels
  for every scheduler and step count: `0.1 / 0.69` ends CFG at σ 0.392 on
  `beta_mix` at 32 steps, 0.363 on `trifocal` at 32 and 0.331 on `trifocal`
  at 30. Set **CFG interval by** to *noise level (σ)* to pin the window instead,
  so comparing schedulers or step counts compares only that. The SLG skip window has the same switch (**Skip window by**, under Guidance).
  - A step is guided when it *starts* inside the window (above "down to σ", at
    or below "from σ"), and it carries that guidance to the next stop. Put the
    edges between two stops, not on one, or a rounding digit decides the step.
    The prefilled values do that on `trifocal` at 32 steps: CFG 0.993 down to
    0.35 guides 20 of them and SLG 0.88 down to 0.555 covers 7, the same steps as
    `0.1 / 0.72` and `0.41 / 0.62`.
  - img2img and inpaint use the same σ window. They start at a lower σ, so at a
    low denoise it covers few of their steps or none. The detailer and the
    upscaler always run at a low denoise, so they keep **CFG start / CFG end**.
  - Recorded as `CFG sigma: low-high` and `SLG sigma: low-high`.

### Detailer (after generate)

Enable **Detailer** in the Generate view, or use the standalone **Detail**
button on a result or any gallery image, to run an ADetailer-style refinement
pass. A YOLO model detects regions (faces, hands, …); each is
cropped, inpainted at the model's native resolution, and composited back: the
fix for soft, low-detail small faces. Unlike ADetailer it drives Diffucore's
own inpaint, so it works for **UNet (SD/SDXL)** and **DiT (Anima, FLUX)** alike.

**Stack multiple detection models**: add a pass per model (e.g. a face model
then a hand model); each runs in sequence, refining the previous result, and
carries its own optional prompt (blank reuses the main prompt). Confidence,
denoise strength, and the mask padding / blur / dilation are shared across passes.

**The standalone button refines an image that already exists** (a finished
result, or any PNG in the gallery) without re-sampling it. It opens with the
Generate-view detailer settings pre-filled, and a gallery image supplies its own
sampler/steps/CFG from its metadata so the passes match how it was made.

**Denoise strength is model-aware**: the flow-matching DiTs (Anima, FLUX)
front-load high σ, so a given strength turns into far more effective noise than
SD/SDXL's EDM and regenerates much more of the face. Loading an Anima model
therefore defaults the detailer strength to **0.25** (a true refine); SD/SDXL and
FLUX keep **0.4**, so on FLUX you'll usually want to lower it by hand. Lower it to
preserve more of the original, raise it to regenerate more.

### Upscaler (after generate)

Enable **Upscaler** in the Generate view, or use the standalone **Upscale ⬆**
button on a result or any gallery image, to enlarge with an
Ultimate-SD-Upscale-style pass: the image is pre-upscaled, then refined by
low-denoise img2img over overlapping tiles and feather-blended back. Because each
tile is only ~1024², 2× **and** 4× both fit in modest VRAM.

**Pick a base upscaler.** With **Lanczos** (the default) the base is soft, so the
refine needs high denoise to add detail, but high denoise makes each tile redraw
the whole prompt and duplicate the subject. Drop an **ESRGAN** model into
`models/upscalers/` and select it instead: it synthesises real per-pixel detail,
so the refine only needs a low denoise (~0.2) to clean it up: sharp, with no
duplication. ESRGAN is the recommended path; Lanczos is a fallback. (ESRGAN runs
through `spandrel`; see [Place your models](#place-your-models).)

**TeaCache is separate here.** The upscale pass has its own TeaCache control
(default **off**), independent of the main generation: caching is more
detail-costly on a low-denoise refine, so leave it off (or low) for the sharpest
result. Tile size, overlap, denoise, and an optional per-pass prompt (blank
reuses the main prompt) round out the controls; all upscale settings are written
into the output PNG's metadata.

### Re-running the post passes is cheap

The upscaler and the detailer run *after* sampling and don't change the base
image, so generating, then enabling one of them and hitting **Generate** again,
reuses the base you already have instead of re-sampling it. The same holds while
you re-tune them: change the detailer strength or the upscale denoise, hit
Generate, and only the post passes run.

This needs a **locked seed**: `-1` means "give me a new image", so it always
samples. A random-seed run still stores its base under the seed it landed on, so
clicking ♻ (recycle) and then adding a post pass is a reuse, not a second
generation. Anything that changes the base (a word in the prompt, the step
count, the size, a LoRA, a sampler knob, loading a different model) samples
fresh, as before.

### Sweep parameters (X/Y/Z)

In txt2img mode, enable **X/Y/Z sweep** to compare a grid of settings. Each axis
picks a parameter (Sampler, Scheduler, Steps, CFG, Seed, Prompt S/R,
Checkpoint, Text Encoder, VAE); Sampler, Scheduler and the file axes get a
multi-select dropdown, the others take a comma-separated list. Prompt S/R replaces
the list's first entry, wherever it appears in the prompt, with each entry in turn.
A file axis reloads the model you had loaded when the sweep ends. A VAE axis samples
each image once and only decodes it again per VAE (2.4 s instead of 16 s a cell in a
test), and a Checkpoint axis loads each file once, on X, Y or Z alike. On Anima and MOSS-Image,
an SLG Scale axis compares Skip Layer Guidance strengths, `0` being off (for
example `0, 1.5` for off vs on), and an SLG Blocks axis compares which blocks are
skipped: commas separate cells and `+` joins blocks within one, so `10, 14, 14+24`
is three cells. Whatever an SLG axis doesn't set (blocks, scale, skip window) comes
from the form, and without SLG axes cells run the form's SLG and uncond skip, as
Generate does. The assembled grid and every individual cell are saved to `outputs/`.

### Browse past outputs

The **Gallery** shows every image you've generated, grouped by date (newest
first) like a phone gallery. Click or tap a thumbnail to
open it in a fullscreen carousel: step through your outputs with the on-screen
arrows, the ←/→ keys, or a swipe on touch; toggle **Info** to read the image's
metadata, and hit **Load to Generate** to pull that generation's settings into
the Generate view, or **To img2img** / **To inpaint** to send the image itself in
as the input. The **Metadata** view reads parameters out of any PNG you drop in
(AUTO1111 / Forge or ComfyUI) and can send them to txt2img.

The gallery search box matches every word you type (`1girl sword` needs both).
A `"quoted phrase"` matches whole words only, `-word` excludes, and
`field:value` scopes a term: `prompt:`, `neg:`, `model:`, `sampler:`,
`scheduler:` and `lora:` match text, while `seed:`, `steps:`, `cfg:` and
`size:` match exactly. The negative prompt is searched only through `neg:`.
**Filters** opens exact-match dropdowns (model, sampler, scheduler, LoRA, size,
each with its image count), a seed box, a date range and rating chips; they
combine with the search box.

### Prompt X-ray (Anima)

**X-ray**, on a result or in the gallery viewer, shows what each piece of the
image's own prompt is responsible for. Hover a tag to light up its region, or
hover the image to see which tag drew that spot; click or tap to keep one. The
prompt is split at commas, sentence ends and newlines, so prose works too.

How it reads the image: at three noise levels (σ 0.6, 0.75 and 0.88) the model
looks at the noised image with the full prompt, then again with one piece deleted.
Where its x0 estimate moves is what that piece was holding in place. Any edit to a
prompt stirs the areas the model is unsure about, so every map is divided by what
two meaningless edits do (an extra comma, a leading space). A tag's bar is its peak
as a multiple of that, on a log scale; under 3× it is listed as **Little effect**.

- **Load to Generate without these** loads the image's settings, seed included, with
  the "Little effect" tags taken out of the prompt.
- "Little effect" means the image survives without that tag. Two tags that say the
  same thing can both land there, since each covers for the other.
- It uses the loaded model and the image's own LoRA tags. When another model made
  the image, the viewer says so.
- It runs at half size: about 0.4 s per tag plus 1 s on an RTX 2060 at 1024×1536
  (int8 and fused glue on). It joins the queue ahead of waiting generations.
- Not with CUDA Graphs or torch.compile, which are fixed to one size.

### Extend the UI

**Settings → Extensions** lists every extension under `extensions/`, lets you
install new ones from a git URL or a `.zip` archive URL, and enable/disable,
reload (handy while developing), or uninstall each one. A broken extension is
shown with its error and never blocks the app.

An extension is just a folder with an `extension.json` manifest, a Python entry
point, and an optional `web/` directory of JS that gets injected into the UI.
Extensions can add API endpoints, hook into generation and model loading, queue
jobs on the shared worker, broadcast SSE events, store their own settings, and
add tabs and panels to the frontend. A reference `example-watermark`
extension ships with the app; read it alongside
[`docs/EXTENSIONS.md`](docs/EXTENSIONS.md) for the full API.

## Project structure

```
├── backend/            Python backend (FastAPI server + engine glue)
│   ├── app.py          Entry point: launches the FastAPI server (uvicorn)
│   ├── server.py       FastAPI app: REST, a job queue, and a shared SSE event stream over the engine
│   ├── engine.py       Engine singleton: model lifecycle, generation, LoRA, detailer, upscaler
│   ├── auth.py         Token gate and CSRF/Origin checks for --share / --listen
│   ├── share.py        Cloudflare quick tunnel for --share
│   ├── extensions.py   Extension loader, hooks and management API
│   ├── detailer.py     YOLO detection + crop/expand geometry for the detailer
│   ├── upscale.py      Tile geometry + feather-blend helpers for the tiled upscaler
│   ├── metadata.py     PNG metadata: write params, read/parse AUTO1111 & ComfyUI
│   ├── model_hash.py   Model/LoRA file hashes (AutoV2) for Civitai-compatible metadata
│   ├── tagger.py       WD tagger NSFW rating for the gallery blur
│   ├── utils.py        Directory scanning helpers (checkpoints, LoRAs, outputs)
│   ├── xyz_grid.py     X/Y/Z plot grid assembly
│   ├── log_setup.py    Logging format and the optional --log-file
│   ├── calibrate_oss.py      Headless CLI to calibrate an Anima OSS schedule
│   └── calibrate_teacache.py Headless CLI to fit Anima TeaCache coefficients
├── static/             Frontend: index.html, app.js (Alpine), style.css
├── extensions/         Drop-in extensions (AUTO1111/ComfyUI-style); ships example-watermark
├── docs/               EXTENSIONS.md and feature design notes
├── requirements.txt    Python dependencies
├── setup.sh / setup.bat    One-shot setup, Linux / Windows (submodule init, venv, pip install)
├── launch.sh / launch.bat  Activate venv and run `python backend/app.py` (Linux / Windows)
├── update.sh / update.bat  Pull latest, sync submodule, refresh deps (Linux / Windows)
├── diffucore/          Git submodule: the Diffucore inference engine
├── models/             Model weight directories (user-provided)
└── outputs/            Generated images, organised by date
```

## Architecture

The project has two layers:

| Layer | Location | Responsibility |
|---|---|---|
| **Engine** | `diffucore/` (submodule) | Checkpoint loading, text conditioning, sampling loop, VAE decode, LoRA fusion |
| **UI** | Root project | FastAPI server, browser frontend, model management, prompt parsing, PNG metadata, gallery |

The [`Engine`](backend/engine.py) class is the bridge: it holds the loaded model,
exposes `generate_t2i`, `generate_i2i`, and `generate_inpaint` methods, and
handles LoRA lifecycle. [`server.py`](backend/server.py) wraps it in a FastAPI app:
jobs (generate, sweeps, calibrations, model loads) run one at a time on a single
background worker thread, and every connected device subscribes to one shared
Server-Sent-Events stream that broadcasts the queue, sampling progress, live
previews, and model-load status. The frontend in [`static/`](static/) is plain
HTML/CSS/JS with Alpine.js and no build step. No ML logic lives in the web layer.

## Status

Diffucore UI is at **v0.3.1** (its first tagged release was v0.1.0). The interface is
functional end-to-end across its model families, with full metadata
round-trip, LoRA support, and X/Y/Z sweeps, and the feature surface has been
verified on real hardware. It's an early release, so expect the occasional
rough edge and please report issues. The engine itself is seed-reproducible
and verified against reference implementations.
