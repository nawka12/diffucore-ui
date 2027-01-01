"""Model manager: keeps the loaded model in memory across generations."""

from __future__ import annotations

import ctypes
import ctypes.util
import gc
import json
import logging
import math
import os
import re
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Callable, List, Optional, Tuple

log = logging.getLogger("diffucore.engine")


def _resolve_malloc_trim():
    """glibc ``malloc_trim``, or None. Offload round-trips churn GBs of CPU
    weights, and glibc otherwise grows RSS indefinitely."""
    try:
        libc_path = ctypes.util.find_library("c")
        if not libc_path:
            return None
        libc = ctypes.CDLL(libc_path)
        if not hasattr(libc, "malloc_trim"):
            return None
        libc.malloc_trim.argtypes = [ctypes.c_size_t]
        libc.malloc_trim.restype = ctypes.c_int
        return libc.malloc_trim
    except OSError:
        return None


_MALLOC_TRIM = _resolve_malloc_trim()

_ROOT = Path(__file__).resolve().parent.parent
_LOCAL_DIFFUCORE_SRC = _ROOT / "diffucore" / "src"
if _LOCAL_DIFFUCORE_SRC.exists():
    sys.path.insert(0, str(_LOCAL_DIFFUCORE_SRC))

import numpy as np
import torch
from PIL import Image, ImageFilter

# Optional ESRGAN-family base upscalers; without spandrel only Lanczos is offered.
try:
    import spandrel as _spandrel
except Exception:
    _spandrel = None

from diffucore import (
    anima_calibrate_oss,
    anima_calibrate_teacache,
    anima_prompt_xray,
    anima_reward_pick,
    apply_lora,
    clear_loras as clear_bundle_loras,
    decode_latent,
    fa2_turing_available,
    fused_glue_available,
    int8_fast_available,
    int8_turing_available,
    load_anima_checkpoint,
    load_checkpoint,
    load_flux_checkpoint,
    load_krea2_checkpoint,
    load_moss_checkpoint,
    load_prompt_enhancer,
    load_vae,
    load_zimage_checkpoint,
    ImageToImage,
    Inpaint,
    TextToImage,
)
from diffucore.models._int8 import Int8Linear
from diffucore.pipelines._flux import _flux2_unpatchify_latents
from diffucore.pipelines._moss import MOSS_UNCOND_SKIP, moss_schedule
from diffucore.loading import read_header
from diffucore.runtime import ConditioningCache, DevicePolicy
from diffucore.sampling import flow_matching_dynamic_shift, flow_matching_schedule, flow_table_schedule
from diffucore.sampling.samplers import REWARD_SAMPLERS

from utils import checkpoint_path, lora_path, diffusion_model_path, vae_path, te_path
from character_looks import describe_characters
from prompt_edit import edit_prompt, swap_character
from prompt_rewrite import to_sentences
from reward import reward_fn_for
from tag_suggest import add_tags

# Lookahead model calls per reward particle with "Fast reward read" on (the pipeline default is 6).
REWARD_FAST_READ_EVALS = 3


LORA_PROMPT_RE = re.compile(r"<lora:([^:]+):([^>]+)>")

# Flow families (Anima, FLUX, Krea 2, MOSS-Image, Z-Image) drive everything except "ddpm" (VP/VE-only).
# Keep these lists in sync with the pipelines' _ANIMA_SAMPLERS / _FLUX_SAMPLERS /
# _KREA2_SAMPLERS and _KREA2_SCHEDULERS, _MOSS_SAMPLERS and _MOSS_SCHEDULERS,
# _ZIMAGE_SAMPLERS and _ZIMAGE_SCHEDULERS.
# GUIDE.md describes each sampler and scheduler.
SAMPLERS_SD = [
    "euler",
    "euler_ancestral",
    "heun",
    "heunpp2",
    "dpm_2",
    "dpm_2_ancestral",
    "dpmpp_2s_ancestral",
    "dpmpp_2m",
    "dpmpp_2m_sde",
    "dpmpp_2m_sde_heun",
    "dpmpp_sde",
    "dpmpp_3m_sde",
    "ipndm",
    "ipndm_v",
    "res_multistep",
    "res_multistep_ancestral",
    "gradient_estimation",
    "stork2",
    "stork4",
    "infinity",
    "infinity_realism",
    "infinity_omega",
    "infinity_aether",
    "lms",
    "er_sde",
    "ddpm",
    "lcm",
    "sa_solver",
    "sa_solver_pece",
    "secant",
    "exp_heun_2_x0",
    "seeds_2",
    "seeds_3",
    "uni_pc",
    "uni_pc_bh2",
    "cogent",
    "cogent3",
    "cogent3_pump",
    "cogent3_pump_rate",
]
_SAMPLERS_SD_ONLY = set()
SAMPLERS_FLOW = [s for s in SAMPLERS_SD if s != "ddpm" and s not in _SAMPLERS_SD_ONLY]
# These need a [B, C, H, W] latent (2-D convolutions, per-channel spatial
# statistics). FLUX samples a patchified token sequence, so it doesn't get them.
_SAMPLERS_4D_ONLY = {"infinity_omega", "infinity_realism",
                     "infinity_aether", "cogent3_pump", "cogent3_pump_rate", "cogent3_pump_onset"}
# Anima-only additions.
SAMPLERS_ANIMA = SAMPLERS_FLOW + ["euler_ancestral_anneal", "secant_anneal"]
SAMPLERS_FLUX = [s for s in SAMPLERS_FLOW if s not in _SAMPLERS_4D_ONLY]
# Krea 2 samples the same 4-D latents as Anima.
SAMPLERS_KREA2 = SAMPLERS_ANIMA
# MOSS-Image too: a 4-D [B, 128, H/16, W/16] latent.
SAMPLERS_MOSS = SAMPLERS_ANIMA
# Z-Image samples a plain 4-D 16-ch latent.
SAMPLERS_ZIMAGE = SAMPLERS_ANIMA
# Rebinds after the lists above took the old one: the onset sampler needs Anima's half-res
# layout band, which no other family has.
SAMPLERS_ANIMA = SAMPLERS_ANIMA + ["cogent3_pump_onset", "secant_onset", "cogent3_reward",
                                  "secant_anneal_reward", "cogent3_pump_onset_reward", "cogent3_pump_rate_reward",
                                  "secant_onset_reward", "rsi"]

SCHEDULERS_SD = ["karras", "exponential", "polyexponential", "kl_optimal",
                 "align_your_steps", "sgm_uniform", "simple", "normal",
                 "infinity", "infinity_htds", "ddim_uniform", "linear_quadratic"]
# align_your_steps is SD/SDXL only (its tables are VE-scale). "oss" needs a
# one-time calibration per (model, steps, resolution, shift); see calibrate_oss.
# Flow families omit "ddim_uniform": it starts below σ_max, and the flow
# pipelines init from pure noise (σ_max == 1).
SCHEDULERS_ANIMA = ["flow", "flow_dyn", "oss", "sgm_uniform", "simple",
                    "normal", "infinity", "infinity_htds", "kl_optimal",
                    "linear_quadratic", "smoothstep", "beta", "beta_mix",
                    "pump_dual", "pump_taper", "secant_tilt", "relay_tilt",
                    "trifocal"]
SCHEDULERS_FLUX = ["flux", "flux2", "flow", "sgm_uniform", "simple", "normal",
                   "infinity", "infinity_htds", "kl_optimal", "linear_quadratic"]
# "krea2" is the checkpoint's own shift; the shift slider only applies to "flow".
SCHEDULERS_KREA2 = ["krea2", "flow", "flow_dyn", "sgm_uniform", "simple", "normal",
                    "infinity", "infinity_htds", "kl_optimal", "linear_quadratic",
                    "smoothstep", "beta", "beta_mix", "pump_dual", "pump_taper",
                    "secant_tilt", "relay_tilt"]
# "moss" is the checkpoint's own grid-snapped schedule (fixed shift 5, ignores the
# shift slider); "flow_dyn" derives its own shift, the rest take the slider.
SCHEDULERS_MOSS = ["moss", "flow", "flow_dyn", "sgm_uniform", "simple", "normal",
                   "infinity", "infinity_htds", "kl_optimal", "linear_quadratic",
                   "smoothstep", "beta", "beta_mix", "pump_dual", "pump_taper",
                   "secant_tilt", "relay_tilt"]
# "zimage" is the variant's own shift (Turbo 3, Base 6, ignores the shift slider);
# "flow_dyn" derives its own shift, the rest take the slider.
SCHEDULERS_ZIMAGE = ["zimage", "flow", "flow_dyn", "sgm_uniform", "simple", "normal",
                     "infinity", "infinity_htds", "kl_optimal", "linear_quadratic",
                     "smoothstep", "beta", "beta_mix", "pump_dual", "pump_taper",
                     "secant_tilt", "relay_tilt"]

# Sections of the UI's sampler / scheduler dropdowns; a test keeps every name above in one.
SAMPLER_GROUPS = {
    "Classic": ["euler", "euler_ancestral", "heun", "heunpp2", "dpm_2",
                "dpm_2_ancestral", "lms", "ddpm", "lcm"],
    "DPM++": ["dpmpp_2s_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_2m_sde_heun",
              "dpmpp_sde", "dpmpp_3m_sde"],
    "Higher-order": ["ipndm", "ipndm_v", "res_multistep", "res_multistep_ancestral",
                     "uni_pc", "uni_pc_bh2", "stork2", "stork4", "exp_heun_2_x0",
                     "gradient_estimation"],
    "SDE": ["er_sde", "sa_solver", "sa_solver_pece", "seeds_2", "seeds_3"],
    "Infinity": ["infinity", "infinity_realism", "infinity_omega", "infinity_aether"],
    "Diffucore": ["cogent", "cogent3", "cogent3_reward", "cogent3_pump",
                  "cogent3_pump_rate", "cogent3_pump_rate_reward", "cogent3_pump_onset",
                  "cogent3_pump_onset_reward", "secant", "secant_anneal", "secant_anneal_reward",
                  "secant_onset", "secant_onset_reward", "euler_ancestral_anneal", "rsi"],
}
SCHEDULER_GROUPS = {
    "Model default": ["flow", "flow_dyn", "flux", "flux2", "krea2", "moss", "zimage", "oss"],
    "Classic": ["karras", "exponential", "polyexponential", "normal", "simple",
                "sgm_uniform", "ddim_uniform", "kl_optimal", "align_your_steps",
                "linear_quadratic", "beta"],
    "Infinity": ["infinity", "infinity_htds"],
    "Diffucore": ["smoothstep", "beta_mix", "pump_dual", "pump_taper", "secant_tilt",
                  "relay_tilt"],
    "Scheduler Lab": ["trifocal"],
}

# Calibrated OSS schedules: one JSON of descending sigmas per
# (model, steps, resolution, shift), written by calibrate_oss.py.
_OSS_CACHE_DIR = _ROOT / "models" / "oss_cache"


def oss_cache_path(name: str, steps: int, width: int, height: int, shift: float) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
    return _OSS_CACHE_DIR / f"{safe}__{steps}s_{width}x{height}_shift{shift:g}.json"

# TeaCache coefficients are per architecture: one JSON per family (and Anima
# depth), with an optional per-checkpoint override.
_TEACACHE_CACHE_DIR = _ROOT / "models" / "teacache_cache"


def teacache_cache_path(family: str) -> Path:
    return _TEACACHE_CACHE_DIR / f"{family}.json"


def teacache_override_path(name: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
    return _TEACACHE_CACHE_DIR / f"{safe}.json"


def _write_cache_json(path: Path, values: list) -> None:
    """Write a calibration cache atomically (temp file + os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    try:
        tmp.write_text(json.dumps(values))
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _read_cache_json(path: Path) -> Optional[list]:
    """Load a calibration cache, or None if it's absent, unreadable, or not a
    list of finite numbers."""
    try:
        with open(path) as f:
            values = json.load(f)
    except (OSError, ValueError):
        log.warning("ignoring unreadable calibration cache %s", path.name)
        return None
    if not _finite_series(values):
        log.warning("ignoring non-finite calibration cache %s", path.name)
        return None
    return values


def _finite_series(values) -> bool:
    """True if ``values`` is a non-empty list of finite real numbers."""
    return (isinstance(values, list) and len(values) > 0
            and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v) for v in values))

MODEL_FAMILY_SD15 = "sd15"
MODEL_FAMILY_SDXL = "sdxl"
MODEL_FAMILY_ANIMA = "anima"

# TeaCache keeps tensors from inside the compiled forward alive across steps.
# Under CUDA Graphs every replay overwrites them, and no call-site clone can fix
# state stored inside the graph.
_TEACACHE_CUDA_GRAPHS_ERROR = (
    "TeaCache is incompatible with CUDA Graphs (its cached tensors are "
    "overwritten by each graph replay). Disable TeaCache, or reload the "
    "model without the CUDA Graphs flag."
)
MODEL_FAMILY_FLUX1 = "flux1"
MODEL_FAMILY_FLUX2 = "flux2"
_FLUX_FAMILIES = (MODEL_FAMILY_FLUX1, MODEL_FAMILY_FLUX2)
MODEL_FAMILY_KREA2 = "krea2"
MODEL_FAMILY_MOSS = "moss_image"
MODEL_FAMILY_ZIMAGE = "z_image"

# Latent→RGB preview factors from ComfyUI's comfy/latent_formats.py, as
# (factors[C][3], bias[3] | None). Anima uses the Wan2.1 latent format.
_PREVIEW_RGB = {
    MODEL_FAMILY_SD15: (
        [[0.3512, 0.2297, 0.3227], [0.3250, 0.4974, 0.2350],
         [-0.2829, 0.1762, 0.2721], [-0.2120, -0.2616, -0.7177]],
        None,
    ),
    MODEL_FAMILY_SDXL: (
        [[0.3651, 0.4232, 0.4341], [-0.2533, -0.0042, 0.1068],
         [0.1076, 0.1111, -0.0362], [-0.3165, -0.2492, -0.2188]],
        [0.1084, -0.0175, -0.0011],
    ),
    MODEL_FAMILY_ANIMA: (
        [[-0.1299, -0.1692, 0.2932], [0.0671, 0.0406, 0.0442],
         [0.3568, 0.2548, 0.1747], [0.0372, 0.2344, 0.1420],
         [0.0313, 0.0189, -0.0328], [0.0296, -0.0956, -0.0665],
         [-0.3477, -0.4059, -0.2925], [0.0166, 0.1902, 0.1975],
         [-0.0412, 0.0267, -0.1364], [-0.1293, 0.0740, 0.1636],
         [0.0680, 0.3019, 0.1128], [0.0032, 0.0581, 0.0639],
         [-0.1251, 0.0927, 0.1699], [0.0060, -0.0633, 0.0005],
         [0.3477, 0.2275, 0.2950], [0.1984, 0.0913, 0.1861]],
        [-0.1835, -0.0868, -0.3360],
    ),
}
# Krea 2 shares Anima's latent space (same Qwen-Image VAE statistics).
_PREVIEW_RGB[MODEL_FAMILY_KREA2] = _PREVIEW_RGB[MODEL_FAMILY_ANIMA]
# MOSS-Image samples in FLUX.2's patchified 128-ch space; ComfyUI's Flux2 factors
# are per unpatchified channel (32), so _latent_to_preview unpatchifies first.
_PREVIEW_RGB[MODEL_FAMILY_MOSS] = (
    [[0.0058, 0.0113, 0.0073], [0.0495, 0.0443, 0.0836],
     [-0.0099, 0.0096, 0.0644], [0.2144, 0.3009, 0.3652],
     [0.0166, -0.0039, -0.0054], [0.0157, 0.0103, -0.0160],
     [-0.0398, 0.0902, -0.0235], [-0.0052, 0.0095, 0.0109],
     [-0.3527, -0.2712, -0.1666], [-0.0301, -0.0356, -0.0180],
     [-0.0107, 0.0078, 0.0013], [0.0746, 0.0090, -0.0941],
     [0.0156, 0.0169, 0.0070], [-0.0034, -0.0040, -0.0114],
     [0.0032, 0.0181, 0.0080], [-0.0939, -0.0008, 0.0186],
     [0.0018, 0.0043, 0.0104], [0.0284, 0.0056, -0.0127],
     [-0.0024, -0.0022, -0.0030], [0.1207, -0.0026, 0.0065],
     [0.0128, 0.0101, 0.0142], [0.0137, -0.0072, -0.0007],
     [0.0095, 0.0092, -0.0059], [0.0000, -0.0077, -0.0049],
     [-0.0465, -0.0204, -0.0312], [0.0095, 0.0012, -0.0066],
     [0.0290, -0.0034, 0.0025], [0.0220, 0.0169, -0.0048],
     [-0.0332, -0.0457, -0.0468], [-0.0085, 0.0389, 0.0609],
     [-0.0076, 0.0003, -0.0043], [-0.0111, -0.0460, -0.0614]],
    [-0.0329, -0.0718, -0.0851],
)
# Z-Image samples in the FLUX.1 VAE's scaled 16-ch space (ComfyUI's Flux format).
_PREVIEW_RGB[MODEL_FAMILY_ZIMAGE] = (
    [[-0.0346, 0.0244, 0.0681], [0.0034, 0.0210, 0.0687],
     [0.0275, -0.0668, -0.0433], [-0.0174, 0.0160, 0.0617],
     [0.0859, 0.0721, 0.0329], [0.0004, 0.0383, 0.0115],
     [0.0405, 0.0861, 0.0915], [-0.0236, -0.0185, -0.0259],
     [-0.0245, 0.0250, 0.1180], [0.1008, 0.0755, -0.0421],
     [-0.0515, 0.0201, 0.0011], [0.0428, -0.0012, -0.0036],
     [0.0817, 0.0765, 0.0749], [-0.1264, -0.0522, -0.1103],
     [-0.0280, -0.0881, -0.0499], [-0.1262, -0.0982, -0.0778]],
    [-0.0329, -0.0718, -0.0851],
)


def _bundle_to(bundle, device) -> None:
    """Move a resident bundle's modules. ModelBundle itself has no ``.to()``."""
    for attr in ("text_encoder", "text_encoder_2", "backbone", "vae"):
        module = getattr(bundle, attr, None)
        if module is not None:
            module.to(device)


@dataclass
class LoadedModel:
    name: str
    family: str
    model: object
    native_res: int
    applied_loras: List[str] = field(default_factory=list)
    # Split-file companions (Anima DiT + VAE + TE; FLUX adds CLIP-L), so swapping
    # one triggers a reload.
    vae_name: Optional[str] = None
    te_name: Optional[str] = None
    clip_name: Optional[str] = None
    variant: Optional[str] = None       # Krea 2: "raw" | "turbo"; Z-Image: "turbo" | "base"
    # Staging settings it was loaded under (offload, vae_tile, …), so an LRU
    # restore can check the placement still matches.
    stage_settings: Optional[tuple] = None
    # The prompt-tag LoRA set fused into the weights (see apply_temp_loras) and
    # its report; None = unknown (a permanent LoRA was fused on top).
    temp_lora_key: Optional[tuple] = ()
    temp_lora_msg: str = "No LoRAs"



@dataclass
class T2ISample:
    """What :meth:`Engine.redecode` needs to redo a t2i run's decode on another VAE."""
    latent: torch.Tensor
    # Reward samplers only: they read their particles through the VAE to pick one.
    looks: list = field(default_factory=list)
    pick: Optional[int] = None
    reward_prompts: tuple = ()


def _rsi_note(rsi: "dict | None") -> str:
    """Format a pipeline's RSI stats for the info line and PNG metadata."""
    if not rsi:
        return ""
    return f"c={float(rsi['c_min']):.2f}..{float(rsi['c_max']):.2f}"


class Engine:
    # X/Y/Z Checkpoint-axis LRU cache of swept models, kept off-GPU. Only fully
    # resident (offload=False, the UI's "none") non-FLUX models qualify; any
    # torch error falls back to a disk reload.
    CKPT_CACHE_MAX = 2

    def __init__(self, device: str = "cuda", dtype_str: str = "float16"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = getattr(torch, dtype_str)
        self._loaded: Optional[LoadedModel] = None
        self._offload: bool | str = True
        self._vae_tile = True
        self._compile = False
        self._cuda_graphs = False
        self._channels_last = False
        self._tf32 = False
        self._fp16_accumulation = False
        self._vae_fp16 = False
        self._fused_glue = False
        self._int8 = False
        self._attention = "sdpa"
        self._last_seed: int = -1
        self._last_reward: str = ""
        self._last_rsi: str = ""
        self._last_upscale_seed: int = -1
        self._last_sample: Optional[T2ISample] = None
        self._weights_epoch: int = 0
        self._vae_epoch: int = 0
        self._anima_defaults_applied: bool = False
        self._ckpt_cache: "OrderedDict[str, LoadedModel]" = OrderedDict()

    # ── state queries ──────────────────────────────────────────────

    @property
    def loaded_name(self) -> Optional[str]:
        return self._loaded.name if self._loaded else None

    @property
    def loaded_family(self) -> Optional[str]:
        return self._loaded.family if self._loaded else None

    @property
    def cuda_graphs_enabled(self) -> bool:
        """Whether the current load baked CUDA Graphs into the backbone."""
        return self._cuda_graphs

    @property
    def compile_enabled(self) -> bool:
        """Whether the current load compiled the backbone."""
        return self._compile

    @property
    def active_offload(self) -> "bool | str":
        """The offload mode the current load actually runs with. Unlike
        :meth:`recommended_offload` it reflects the UI's choice and FLUX's
        forced ``"stream"``."""
        return self._offload

    @property
    def loaded_variant(self) -> Optional[str]:
        return self._loaded.variant if self._loaded else None

    @property
    def loaded_companions(self) -> dict:
        """File names of the VAE and text encoders, by UI label; none for a
        checkpoint that carries its own."""
        lm = self._loaded
        names = {"VAE": lm.vae_name, "Text encoder": lm.te_name, "CLIP-L": lm.clip_name} if lm else {}
        return {label: name for label, name in names.items() if name}

    @property
    def applied_loras(self) -> List[str]:
        return list(self._loaded.applied_loras) if self._loaded else []

    @property
    def weights_epoch(self) -> int:
        """Counter bumped whenever the loaded weights change identity (load,
        restore, unload, permanent LoRA fuse), for result caches keyed on it.

        Not bumped by temp LoRAs, which bracket every tagged generation and
        would churn it; callers key the requested LoRA set separately."""
        return self._weights_epoch

    @property
    def vae_epoch(self) -> int:
        """Counter bumped when only the VAE was swapped (``weights_epoch`` stays), for
        result caches whose images were decoded by the old one."""
        return self._vae_epoch

    @property
    def last_sample(self) -> Optional[T2ISample]:
        """The last run's latent for :meth:`redecode`; None when the VAE fed its sampling
        (img2img, inpaint, edit, a reference image)."""
        return self._last_sample

    @property
    def last_seed(self) -> int:
        return self._last_seed

    @property
    def last_reward(self) -> str:
        """The last t2i run's reward pick ("k=6, pick=3, tags=..."); empty when it had none."""
        return self._last_reward

    @property
    def last_rsi(self) -> str:
        """The last run's RSI gain stats ("c=-0.18..0.42"); empty when it had none."""
        return self._last_rsi

    @property
    def last_upscale_seed(self) -> int:
        """Base seed of the last ``upscale()`` tile passes. ``upscale()`` leaves
        ``last_seed`` alone so a post-gen upscale keeps its generation's seed."""
        return self._last_upscale_seed

    @property
    def can_inpaint(self) -> bool:
        """Whether the detailer (per-region ``Inpaint``) can run; every family
        can."""
        return bool(self._loaded)

    @staticmethod
    def fa2_attention_available() -> bool:
        """Whether the locally built FA2-Turing kernel is installed and the GPU
        is sm75."""
        return fa2_turing_available()

    @staticmethod
    def int8_attention_available() -> bool:
        """Whether the in-tree INT8 attention kernel can be built and run here
        (sm75 or sm80+ GPU plus nvcc and ninja; the build happens at model load)."""
        return int8_turing_available()

    @staticmethod
    def fused_glue_available() -> bool:
        """Whether the Triton fused Anima glue can run (Triton + CUDA)."""
        return fused_glue_available()

    @staticmethod
    def int8_weights_available() -> bool:
        """Whether INT8 (W8A8) Anima layers run fast here (CUDA sm75+ and Triton)."""
        return int8_fast_available()

    def recommended_offload(self) -> str:
        """Default offload mode from the GPU's VRAM: ``none`` > ``encoders`` >
        ``full`` > ``stream`` as VRAM shrinks. CPU-only gets ``full``."""
        if self.device.type != "cuda":
            return "full"
        vram_gb = torch.cuda.get_device_properties(self.device).total_memory / 1024**3
        if vram_gb >= 23:      # 24 GB class: everything resident
            return "none"
        if vram_gb >= 11:      # 12/16 GB: backbone resident, park encoders + VAE
            return "encoders"
        if vram_gb >= 6:
            return "full"
        return "stream"        # full staging OOMs once 1024² activations land

    @property
    def available_schedulers(self) -> List[str]:
        if self._loaded and self._loaded.family == MODEL_FAMILY_ANIMA:
            return SCHEDULERS_ANIMA
        if self._loaded and self._loaded.family in _FLUX_FAMILIES:
            return SCHEDULERS_FLUX
        if self._loaded and self._loaded.family == MODEL_FAMILY_KREA2:
            return SCHEDULERS_KREA2
        if self._loaded and self._loaded.family == MODEL_FAMILY_MOSS:
            return SCHEDULERS_MOSS
        if self._loaded and self._loaded.family == MODEL_FAMILY_ZIMAGE:
            return SCHEDULERS_ZIMAGE
        return SCHEDULERS_SD

    def status_text(self) -> str:
        if not self._loaded:
            return "No model loaded"
        vram = ""
        if torch.cuda.is_available():
            used = torch.cuda.memory_allocated() / 1024**3
            vram = f"  |  VRAM {used:.1f} GB"
        lora_str = ""
        if self._loaded.applied_loras:
            lora_str = f"  |  LoRAs: {', '.join(self._loaded.applied_loras)}"
        flags = self._perf_flag_summary().strip()
        return f"{self._loaded.name} ({self._loaded.family}, {self._loaded.native_res}){vram}{lora_str}{'  ' + flags if flags else ''}"

    # ── temporary LoRA (via prompt tags) ─────────────────────────

    @staticmethod
    def parse_lora_prompt(prompt: str) -> tuple[str, list[tuple[str, float]]]:
        loras = []
        def _extract(m):
            name = m.group(1)
            raw = m.group(2)
            try:
                mult = float(raw)
            except ValueError:
                raise ValueError(
                    f"Invalid LoRA weight in <lora:{name}:{raw}>: "
                    f"{raw!r} is not a number (expected e.g. <lora:{name}:0.8>)")
            loras.append((name, mult))
            return ""
        cleaned = LORA_PROMPT_RE.sub(_extract, prompt)
        return cleaned, loras

    @staticmethod
    def _temp_lora_key(loras: list[tuple[str, float]]) -> tuple:
        """Identity of a tag set, file mtimes included so an overwritten LoRA
        file is re-read."""
        def mtime(name):
            try:
                return lora_path(name).stat().st_mtime_ns
            except (ValueError, OSError):
                return None
        return tuple((name, float(mult), mtime(name)) for name, mult in loras)

    def apply_temp_loras(self, loras: list[tuple[str, float]]) -> str:
        """Fuse the prompt-tag LoRA set. The set stays fused afterwards, so a
        repeat (a batch, or a re-roll) skips the re-fuse and keeps the
        conditioning cache; :meth:`clear_temp_loras` drops it."""
        if not self._loaded:
            return "No model loaded"
        key = self._temp_lora_key(loras)
        if key == self._loaded.temp_lora_key:
            return self._loaded.temp_lora_msg
        self._loaded.temp_lora_key = None   # unknown until the fuse below finishes
        clear_bundle_loras(self._loaded.model)
        self._loaded.applied_loras.clear()
        msgs = []
        for name, mult in loras:
            # An unusable name in a prompt tag is reported, not raised.
            try:
                path = lora_path(name)
            except ValueError:
                path = None
            if path is None or not path.exists():
                msgs.append(f"LoRA '{name}' not found")
                continue
            report = apply_lora(self._loaded.model, str(path), multiplier=mult)
            self._loaded.applied_loras.append(name)
            msgs.append(f"{name}@{mult}: {report.applied} matched"
                        + (" (28-block LoRA remapped)" if report.remapped else ""))
        self._invalidate_cond_cache()  # LoRA patches the TE/adapter
        msg = " | ".join(msgs) if msgs else "No LoRAs"
        self._loaded.temp_lora_key, self._loaded.temp_lora_msg = key, msg
        return msg

    def clear_temp_loras(self) -> None:
        if self._loaded and self._loaded.temp_lora_key != ():
            clear_bundle_loras(self._loaded.model)
            self._loaded.applied_loras.clear()
            self._loaded.temp_lora_key, self._loaded.temp_lora_msg = (), "No LoRAs"
            self._invalidate_cond_cache()

    # ── model loading ──────────────────────────────────────────────

    def _settings_match(
        self, offload: bool | str, vae_tile: bool, compile: bool,
        cuda_graphs: bool, channels_last: bool, tf32: bool,
        fp16_accumulation: bool, attention: str = "sdpa",
        vae_fp16: bool = False, fused_glue: bool = False, int8: bool = False,
    ) -> bool:
        """Whether the requested staging settings equal the loaded model's.
        They're baked in at load, so a same-name reload must re-stage otherwise."""
        return (
            self._offload == offload
            and self._vae_tile == vae_tile
            and self._compile == compile
            and self._cuda_graphs == cuda_graphs
            and self._channels_last == channels_last
            and self._tf32 == tf32
            and self._fp16_accumulation == fp16_accumulation
            and self._attention == attention
            and self._vae_fp16 == vae_fp16
            and self._fused_glue == fused_glue
            and self._int8 == int8
        )

    def _components_match(
        self, vae_name: str, te_name: str, clip_name: Optional[str] = None,
    ) -> bool:
        """Whether the loaded split-file model's VAE / TE / CLIP equal the
        requested ones. Assumes ``self._loaded``."""
        lm = self._loaded
        return (
            lm.vae_name == vae_name
            and lm.te_name == te_name
            and lm.clip_name == clip_name
        )

    def _keep_loaded(
        self, label: str, vae_name: str, te_name: str, clip_name: Optional[str] = None, *,
        variant: Optional[str] = None, offload: bool | str, vae_tile: bool, vae_fp16: bool,
        compile: bool, cuda_graphs: bool = False, fp16_accumulation: bool, attention: str,
        fused_glue: bool = False, int8: bool = False,
    ) -> tuple[Optional[str], dict]:
        """``(status, keep)``. ``status`` is set when the loaded split-file model already
        is the requested one, or becomes it by loading only its VAE, which keeps the
        fused LoRAs, the conditioning cache and ``weights_epoch``. Otherwise the caller
        does a real load, and ``keep`` holds the parts it doesn't have to read again."""
        lm = self._loaded
        if lm is None or not self._settings_match(offload, self._vae_tile, compile, cuda_graphs, False, False,
                                                  fp16_accumulation, attention, self._vae_fp16, fused_glue, int8):
            return None, {}
        same_dit = lm.name == label
        same_te = self._components_match(lm.vae_name, te_name, clip_name)
        same_vae = lm.vae_name == vae_name and self._vae_fp16 == vae_fp16
        if not (same_dit and same_te and variant in (None, lm.variant)):
            # A stashed DiT takes its text encoder and VAE along to the CPU.
            if lm.name.split("(")[0] != label.split("(")[0] or (not same_dit and self._cacheable_for_stash()):
                return None, {}
            fields = [*(("backbone",) if same_dit else ()),
                      *(("text_encoder", "text_encoder_2", "tokenizer") if same_te else ()),
                      *(("vae",) if same_vae else ())]
            clear_bundle_loras(lm.model)
            return None, {f: getattr(lm.model, f) for f in ("spec", *fields)} if fields else {}
        if same_vae and self._vae_tile == vae_tile:
            return f"Model already loaded: {label}", {}
        path = vae_path(vae_name)
        if not path.exists():
            raise FileNotFoundError(f"VAE file not found: {path}")
        policy = replace(lm.model.policy, vae_tile=vae_tile)
        status = f"Loaded {label}"
        if not same_vae:
            t0 = time.time()
            policy.vae_dtype = self._vae_dtype(vae_fp16)
            lm.model.vae = load_vae(str(path), lm.model.spec, policy)
            self._vae_epoch += 1
            status = f"Loaded VAE in {time.time() - t0:.1f}s  ({vae_name}; kept {label})"
        lm.model.policy = policy
        lm.vae_name, self._vae_fp16, self._vae_tile = vae_name, vae_fp16, vae_tile
        self._reclaim_memory()
        log.info("[load] %s", status)
        return status, {}

    @staticmethod
    def _kept_note(keep: dict) -> str:
        names = {"backbone": "DiT", "text_encoder": "TE", "vae": "VAE"}
        kept = [name for field, name in names.items() if field in keep]
        return f"  [kept: {', '.join(kept)}]" if kept else ""

    def _vae_dtype(self, vae_fp16: bool) -> torch.dtype:
        """DevicePolicy ``vae_dtype``. fp16 VAE is CUDA-only; overflow is handled
        by the pipelines' non-finite fp32 fallback."""
        return torch.float16 if (vae_fp16 and self.device.type == "cuda") else torch.float32

    def load_model(
        self, model_name: str, offload: bool | str = True, vae_tile: bool = True,
        compile: bool = False, cuda_graphs: bool = False,
        channels_last: bool = False, tf32: bool = False,
        fp16_accumulation: bool = False, attention: str = "sdpa",
        vae_fp16: bool = False,
    ) -> str:
        if compile and offload is True:
            offload = "encoders"
        elif compile and offload == "stream":
            # stream is the only mode that fits a tiny card, so drop compile
            # (and cuda_graphs, which needs it) instead of the offload mode.
            compile = False
            cuda_graphs = False
            log.warning("compile disabled: incompatible with offload='stream' "
                         "(backbone is block-streamed to fit VRAM)")
        if (self._loaded and self._loaded.name == model_name
                and self._settings_match(offload, vae_tile, compile,
                                         cuda_graphs, channels_last, tf32,
                                         fp16_accumulation, attention, vae_fp16)):
            return f"Model already loaded: {model_name}"

        # Swap in from the Checkpoint LRU cache; the previous model is stashed
        # or unloaded either way.
        restored = self._try_cache_restore(model_name, offload, vae_tile,
                                           compile, cuda_graphs, channels_last, tf32,
                                           fp16_accumulation, attention, vae_fp16)
        if restored is not None:
            self._offload = offload
            self._vae_tile = vae_tile
            self._compile = compile
            self._cuda_graphs = cuda_graphs
            self._channels_last = channels_last
            self._tf32 = tf32
            self._fp16_accumulation = fp16_accumulation
            self._attention = attention
            self._vae_fp16 = vae_fp16
            self._fused_glue = False
            self._int8 = False
            self._loaded = restored
            self._attach_cond_cache()
            self._reclaim_memory()
            log.info("[load] %s (%s) restored from ckpt cache", model_name, restored.family)
            return f"Loaded {model_name} ({restored.family}) (from cache)"
        self._offload = offload
        self._vae_tile = vae_tile
        self._compile = compile
        self._cuda_graphs = cuda_graphs
        self._channels_last = channels_last
        self._tf32 = tf32
        self._fp16_accumulation = fp16_accumulation
        self._attention = attention
        self._vae_fp16 = vae_fp16
        self._fused_glue = False
        self._int8 = False

        path = checkpoint_path(model_name)
        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}")

        policy = DevicePolicy(
            device=self.device, compute_dtype=self.dtype,
            vae_dtype=self._vae_dtype(vae_fp16),
            offload=offload, vae_tile=vae_tile,
            compile=compile, cuda_graphs=cuda_graphs,
            channels_last=channels_last, tf32=tf32,
            fp16_accumulation=fp16_accumulation, attention=attention,
            # Overlap block-streaming copies with compute.
            stream_prefetch=(offload == "stream"),
        )

        t0 = time.time()
        model = load_checkpoint(str(path), policy=policy)
        elapsed = time.time() - t0

        # Detected architecture, so an all-in-one FLUX checkpoint works here too.
        family = model.spec.architecture
        self._loaded = LoadedModel(
            name=model_name,
            family=family,
            model=model,
            native_res=self._native_res(family),
        )
        self._attach_cond_cache()
        flags = self._perf_flag_summary()
        return f"Loaded {model_name} ({family}) in {elapsed:.1f}s{flags}"

    def reload_model(self, name: Optional[str] = None, te_name: Optional[str] = None,
                     vae_name: Optional[str] = None) -> str:
        """Swap the model file, the text encoder (Anima, Krea 2) and/or the VAE
        (split-file models) for an X/Y/Z sweep, keeping the current staging settings
        and the rest of the split files. ``None`` keeps the current one. The loaders
        no-op when nothing changed."""
        lm = self._loaded
        if lm is None and (name is None or te_name is not None or vae_name is not None):
            raise RuntimeError("No model loaded")
        if vae_name is not None and lm.vae_name is None:
            raise ValueError("The VAE axis needs a model with its own VAE file")
        if te_name is not None and lm.family not in (MODEL_FAMILY_ANIMA, MODEL_FAMILY_KREA2):
            raise ValueError("The Text Encoder axis needs an Anima or Krea 2 model")
        vae = vae_name or (lm and lm.vae_name)
        if name is None and lm.family in _FLUX_FAMILIES and "(" in lm.name:
            return self.load_flux(
                lm.name.split("(", 1)[1][:-1], vae, lm.te_name, lm.clip_name,
                offload=self._offload, vae_tile=self._vae_tile,
                compile=self._compile, cuda_graphs=self._cuda_graphs,
                fp16_accumulation=self._fp16_accumulation,
                attention=self._attention,
                vae_fp16=self._vae_fp16,
            )
        if name is None:
            # Split-file labels are "Anima(<dit>)" / "Krea2(<dit>)" / "MOSS(<dit>)" / "ZImage(<dit>)".
            name = lm.name.split("(", 1)[1][:-1] if "(" in lm.name else lm.name
        if lm and lm.family == MODEL_FAMILY_ANIMA:
            return self.load_anima(
                name, vae, te_name or lm.te_name,
                offload=self._offload, vae_tile=self._vae_tile,
                compile=self._compile, cuda_graphs=self._cuda_graphs,
                fp16_accumulation=self._fp16_accumulation,
                attention=self._attention,
                vae_fp16=self._vae_fp16,
                fused_glue=self._fused_glue,
                int8=self._int8,
            )
        if lm and lm.family == MODEL_FAMILY_KREA2:
            # The variant is re-read from each DiT's filename.
            return self.load_krea2(
                name, vae, te_name or lm.te_name,
                offload=self._offload, vae_tile=self._vae_tile,
                compile=self._compile,
                fp16_accumulation=self._fp16_accumulation,
                attention=self._attention,
                vae_fp16=self._vae_fp16,
                int8=self._int8,
            )
        if lm and lm.family == MODEL_FAMILY_MOSS:
            return self.load_moss(
                name, vae, lm.te_name,
                offload=self._offload, vae_tile=self._vae_tile,
                compile=self._compile,
                fp16_accumulation=self._fp16_accumulation,
                attention=self._attention,
                vae_fp16=self._vae_fp16,
                int8=self._int8,
            )
        if lm and lm.family == MODEL_FAMILY_ZIMAGE:
            # The variant is re-read from each DiT's filename.
            return self.load_zimage(
                name, vae, lm.te_name,
                offload=self._offload, vae_tile=self._vae_tile,
                compile=self._compile,
                fp16_accumulation=self._fp16_accumulation,
                attention=self._attention,
                vae_fp16=self._vae_fp16,
                int8=self._int8,
            )
        return self.load_model(
            name,
            offload=self._offload, vae_tile=self._vae_tile,
            compile=self._compile, cuda_graphs=self._cuda_graphs,
            channels_last=self._channels_last, tf32=self._tf32,
            fp16_accumulation=self._fp16_accumulation,
            attention=self._attention,
            vae_fp16=self._vae_fp16,
        )

    def load_anima(
        self, dit_name: str, vae_name: str, te_name: str,
        offload: bool | str = True, vae_tile: bool = True,
        compile: bool = False, cuda_graphs: bool = False,
        fp16_accumulation: bool = False, attention: str = "sdpa",
        vae_fp16: bool = False, fused_glue: bool = False, int8: bool = False,
    ) -> str:
        label = f"Anima({dit_name})"
        if compile and offload is True:
            offload = "encoders"
        elif compile and offload == "stream":
            # stream is the only mode that fits a tiny card, so drop compile
            # (and cuda_graphs, which needs it) instead of the offload mode.
            compile = False
            cuda_graphs = False
            log.warning("compile disabled: incompatible with offload='stream' "
                         "(backbone is block-streamed to fit VRAM)")
        status, keep = self._keep_loaded(label, vae_name, te_name, offload=offload, vae_tile=vae_tile,
                                         vae_fp16=vae_fp16, compile=compile, cuda_graphs=cuda_graphs,
                                         fp16_accumulation=fp16_accumulation, attention=attention,
                                         fused_glue=fused_glue, int8=int8)
        if status is not None:
            return status

        # A cached entry for this DiT with a different VAE/TE is stale.
        cached = self._ckpt_cache.get(label)
        if cached is not None and (cached.vae_name != vae_name or cached.te_name != te_name):
            self._ckpt_cache.pop(label, None)
            try: del cached.model
            except Exception: pass  # noqa: BLE001
        if "backbone" in keep:
            self._unload()
            restored = None
        else:
            restored = self._try_cache_restore(label, offload, vae_tile,
                                               compile, cuda_graphs, False, False,
                                               fp16_accumulation, attention, vae_fp16, fused_glue, int8)
        if restored is not None:
            self._offload = offload
            self._vae_tile = vae_tile
            self._compile = compile
            self._cuda_graphs = cuda_graphs
            self._channels_last = False
            self._tf32 = False
            self._fp16_accumulation = fp16_accumulation
            self._attention = attention
            self._vae_fp16 = vae_fp16
            self._fused_glue = fused_glue
            self._int8 = int8
            self._loaded = restored
            self._attach_cond_cache()
            self._reclaim_memory()
            log.info("[load] %s restored from ckpt cache", label)
            return f"Loaded Anima (from cache)  (DiT: {dit_name}, VAE: {vae_name}, TE: {te_name})"
        self._offload = offload
        self._vae_tile = vae_tile
        self._compile = compile
        self._cuda_graphs = cuda_graphs
        self._channels_last = False
        self._tf32 = False
        self._fp16_accumulation = fp16_accumulation
        self._attention = attention
        self._vae_fp16 = vae_fp16
        self._fused_glue = fused_glue
        self._int8 = int8

        dit_path = diffusion_model_path(dit_name)
        vae_file = vae_path(vae_name)
        te_file = te_path(te_name)
        for p in (dit_path, vae_file, te_file):
            if not p.exists():
                raise FileNotFoundError(f"Anima file not found: {p}")

        policy = DevicePolicy(
            device=self.device, compute_dtype=self.dtype,
            vae_dtype=self._vae_dtype(vae_fp16),
            offload=offload, vae_tile=vae_tile,
            compile=compile, cuda_graphs=cuda_graphs,
            fp16_accumulation=fp16_accumulation, attention=attention,
            fused_glue=fused_glue, int8=int8,
            # Overlap block-streaming copies with compute.
            stream_prefetch=(offload == "stream"),
        )

        log.info("[load] Anima: DiT=%s VAE=%s TE=%s offload=%s compile=%s",
                 dit_name, vae_name, te_name, offload, compile)
        t0 = time.time()
        model = load_anima_checkpoint(
            str(dit_path), str(vae_file), str(te_file), policy=policy, keep=keep,
        )
        elapsed = time.time() - t0

        self._loaded = LoadedModel(
            name=label,
            family=MODEL_FAMILY_ANIMA,
            model=model,
            native_res=1024,
            vae_name=vae_name,
            te_name=te_name,
        )
        self._attach_cond_cache()
        flags = self._perf_flag_summary() + self._kept_note(keep)
        return f"Loaded Anima in {elapsed:.1f}s{flags}  (DiT: {dit_name}, VAE: {vae_name}, TE: {te_name})"

    def load_flux(
        self, dit_name: str, vae_name: str, te_name: str, clip_name: str | None = None,
        offload: bool | str = True, vae_tile: bool = True,
        compile: bool = False, cuda_graphs: bool = False,
        fp16_accumulation: bool = False, attention: str = "sdpa",
        vae_fp16: bool = False,
    ) -> str:
        """Load a split-file FLUX model. ``te_name`` is T5-XXL (FLUX.1) or
        Mistral-3 (FLUX.2); ``clip_name`` is CLIP-L, FLUX.1 only."""
        label = f"FLUX({dit_name})"
        if compile and offload is True:
            offload = "encoders"
        elif compile and offload == "stream":
            # stream is the only mode that fits a tiny card, so drop compile
            # (and cuda_graphs, which needs it) instead of the offload mode.
            compile = False
            cuda_graphs = False
            log.warning("compile disabled: incompatible with offload='stream' "
                         "(backbone is block-streamed to fit VRAM)")
        status, keep = self._keep_loaded(label, vae_name, te_name, clip_name, offload=offload, vae_tile=vae_tile,
                                         vae_fp16=vae_fp16, compile=compile, cuda_graphs=cuda_graphs,
                                         fp16_accumulation=fp16_accumulation, attention=attention)
        if status is not None:
            return status

        self._unload()
        self._offload = offload
        self._vae_tile = vae_tile
        self._compile = compile
        self._cuda_graphs = cuda_graphs
        self._channels_last = False
        self._tf32 = False
        self._fp16_accumulation = fp16_accumulation
        self._attention = attention
        self._vae_fp16 = vae_fp16
        self._fused_glue = False
        self._int8 = False

        dit_path = diffusion_model_path(dit_name)
        vae_file = vae_path(vae_name)
        te_file = te_path(te_name)
        for p in (dit_path, vae_file, te_file):
            if not p.exists():
                raise FileNotFoundError(f"FLUX file not found: {p}")
        clip_file = None
        if clip_name and not clip_name.startswith("("):
            clip_file = te_path(clip_name)
            if not clip_file.exists():
                raise FileNotFoundError(f"FLUX CLIP file not found: {clip_file}")

        policy = DevicePolicy(
            device=self.device, compute_dtype=self.dtype,
            vae_dtype=self._vae_dtype(vae_fp16),
            offload=offload, vae_tile=vae_tile,
            compile=compile, cuda_graphs=cuda_graphs,
            fp16_accumulation=fp16_accumulation, attention=attention,
            # Overlap block-streaming copies with compute.
            stream_prefetch=(offload == "stream"),
        )

        t0 = time.time()
        # te_file serves as both T5 and Mistral candidate; the detected
        # architecture picks.
        model = load_flux_checkpoint(
            transformer_path=str(dit_path), vae_path=str(vae_file),
            t5_path=str(te_file), mistral_path=str(te_file),
            clip_path=str(clip_file) if clip_file else None,
            policy=policy, keep=keep,
        )
        elapsed = time.time() - t0

        family = model.spec.architecture
        self._loaded = LoadedModel(
            name=label, family=family, model=model, native_res=1024,
            vae_name=vae_name, te_name=te_name, clip_name=clip_name,
        )
        self._attach_cond_cache()
        flags = self._perf_flag_summary() + self._kept_note(keep)
        return f"Loaded {family} in {elapsed:.1f}s{flags}  (DiT: {dit_name}, VAE: {vae_name}, TE: {te_name})"

    def load_krea2(
        self, dit_name: str, vae_name: str, te_name: str,
        variant: str | None = None,
        offload: bool | str = True, vae_tile: bool = True,
        compile: bool = False,
        fp16_accumulation: bool = False, attention: str = "sdpa",
        vae_fp16: bool = False, int8: bool = False,
    ) -> str:
        """Load a split-file Krea 2 model. ``variant`` is "raw" | "turbo"; None
        infers it from the DiT filename."""
        label = f"Krea2({dit_name})"
        offload, forced_stream = self._krea2_fit_offload(diffusion_model_path(dit_name), offload, int8)
        if compile and offload is True:
            offload = "encoders"
        elif compile and offload == "stream":
            compile = False
            log.warning("compile disabled: incompatible with offload='stream' "
                         "(backbone is block-streamed to fit VRAM)")
        status, keep = self._keep_loaded(label, vae_name, te_name, variant=variant, offload=offload,
                                         vae_tile=vae_tile, vae_fp16=vae_fp16, compile=compile,
                                         fp16_accumulation=fp16_accumulation, attention=attention,
                                         int8=int8)
        if status is not None:
            return status

        # Two Krea 2 copies never fit side by side, so no checkpoint-cache stash.
        self._unload()
        self._offload = offload
        self._vae_tile = vae_tile
        self._compile = compile
        self._cuda_graphs = False
        self._channels_last = False
        self._tf32 = False
        self._fp16_accumulation = fp16_accumulation
        self._attention = attention
        self._vae_fp16 = vae_fp16
        self._fused_glue = False
        self._int8 = int8

        dit_path = diffusion_model_path(dit_name)
        vae_file = vae_path(vae_name)
        te_file = te_path(te_name)
        for p in (dit_path, vae_file, te_file):
            if not p.exists():
                raise FileNotFoundError(f"Krea 2 file not found: {p}")

        policy = DevicePolicy(
            device=self.device, compute_dtype=self.dtype,
            vae_dtype=self._vae_dtype(vae_fp16),
            offload=offload, vae_tile=vae_tile,
            compile=compile,
            fp16_accumulation=fp16_accumulation, attention=attention,
            int8=int8,
            # Overlap block-streaming copies with compute.
            stream_prefetch=(offload == "stream"),
        )

        log.info("[load] Krea2: DiT=%s VAE=%s TE=%s variant=%s offload=%s",
                 dit_name, vae_name, te_name, variant or "auto", offload)
        t0 = time.time()
        model = load_krea2_checkpoint(
            str(dit_path), str(te_file), str(vae_file),
            variant=variant, policy=policy, keep=keep,
        )
        elapsed = time.time() - t0

        self._loaded = LoadedModel(
            name=label, family=MODEL_FAMILY_KREA2, model=model, native_res=1024,
            vae_name=vae_name, te_name=te_name, variant=model.spec.variant,
        )
        self._attach_cond_cache()
        flags = self._perf_flag_summary() + self._kept_note(keep)
        note = "  [offload switched to stream: the DiT doesn't fit in VRAM]" if forced_stream else ""
        return (f"Loaded Krea 2 {model.spec.variant} in {elapsed:.1f}s{flags}{note}  "
                f"(DiT: {dit_name}, VAE: {vae_name}, TE: {te_name})")

    def load_moss(
        self, dit_name: str, vae_name: str, te_name: str,
        offload: bool | str = True, vae_tile: bool = True,
        compile: bool = False,
        fp16_accumulation: bool = False, attention: str = "sdpa",
        vae_fp16: bool = False, int8: bool = False,
    ) -> str:
        """Load a split-file MOSS-Image model (Base and SFT are one network, so
        there is no variant)."""
        label = f"MOSS({dit_name})"
        offload, forced_stream = self._krea2_fit_offload(
            diffusion_model_path(dit_name), offload, int8, tag="MOSS")
        if compile and offload is True:
            offload = "encoders"
        elif compile and offload == "stream":
            compile = False
            log.warning("compile disabled: incompatible with offload='stream' "
                         "(backbone is block-streamed to fit VRAM)")
        status, keep = self._keep_loaded(label, vae_name, te_name, offload=offload, vae_tile=vae_tile,
                                         vae_fp16=vae_fp16, compile=compile,
                                         fp16_accumulation=fp16_accumulation, attention=attention,
                                         int8=int8)
        if status is not None:
            return status

        self._unload()
        self._offload = offload
        self._vae_tile = vae_tile
        self._compile = compile
        self._cuda_graphs = False
        self._channels_last = False
        self._tf32 = False
        self._fp16_accumulation = fp16_accumulation
        self._attention = attention
        self._vae_fp16 = vae_fp16
        self._fused_glue = False
        self._int8 = int8

        dit_path = diffusion_model_path(dit_name)
        vae_file = vae_path(vae_name)
        te_file = te_path(te_name)
        for p in (dit_path, vae_file, te_file):
            if not p.exists():
                raise FileNotFoundError(f"MOSS-Image file not found: {p}")

        policy = DevicePolicy(
            device=self.device, compute_dtype=self.dtype,
            vae_dtype=self._vae_dtype(vae_fp16),
            offload=offload, vae_tile=vae_tile,
            compile=compile,
            fp16_accumulation=fp16_accumulation, attention=attention,
            int8=int8,
            stream_prefetch=(offload == "stream"),
        )

        log.info("[load] MOSS: DiT=%s VAE=%s TE=%s offload=%s", dit_name, vae_name, te_name, offload)
        t0 = time.time()
        model = load_moss_checkpoint(
            str(dit_path), str(te_file), str(vae_file), policy=policy, keep=keep,
        )
        elapsed = time.time() - t0

        self._loaded = LoadedModel(
            name=label, family=MODEL_FAMILY_MOSS, model=model, native_res=1024,
            vae_name=vae_name, te_name=te_name,
        )
        self._attach_cond_cache()
        flags = self._perf_flag_summary() + self._kept_note(keep)
        note = "  [offload switched to stream: the DiT doesn't fit in VRAM]" if forced_stream else ""
        return (f"Loaded MOSS-Image in {elapsed:.1f}s{flags}{note}  "
                f"(DiT: {dit_name}, VAE: {vae_name}, TE: {te_name})")

    def load_zimage(
        self, dit_name: str, vae_name: str, te_name: str,
        variant: str | None = None,
        offload: bool | str = True, vae_tile: bool = True,
        compile: bool = False,
        fp16_accumulation: bool = False, attention: str = "sdpa",
        vae_fp16: bool = False, int8: bool = False,
    ) -> str:
        """Load a split-file Z-Image model. ``variant`` is "turbo" | "base"; None
        infers it from the DiT filename."""
        label = f"ZImage({dit_name})"
        offload, forced_stream = self._krea2_fit_offload(
            diffusion_model_path(dit_name), offload, int8, tag="Z-Image")
        if compile and offload is True:
            offload = "encoders"
        elif compile and offload == "stream":
            compile = False
            log.warning("compile disabled: incompatible with offload='stream' "
                         "(backbone is block-streamed to fit VRAM)")
        status, keep = self._keep_loaded(label, vae_name, te_name, variant=variant, offload=offload,
                                         vae_tile=vae_tile, vae_fp16=vae_fp16, compile=compile,
                                         fp16_accumulation=fp16_accumulation, attention=attention,
                                         int8=int8)
        if status is not None:
            return status

        self._unload()
        self._offload = offload
        self._vae_tile = vae_tile
        self._compile = compile
        self._cuda_graphs = False
        self._channels_last = False
        self._tf32 = False
        self._fp16_accumulation = fp16_accumulation
        self._attention = attention
        self._vae_fp16 = vae_fp16
        self._fused_glue = False
        self._int8 = int8

        dit_path = diffusion_model_path(dit_name)
        vae_file = vae_path(vae_name)
        te_file = te_path(te_name)
        for p in (dit_path, vae_file, te_file):
            if not p.exists():
                raise FileNotFoundError(f"Z-Image file not found: {p}")

        policy = DevicePolicy(
            device=self.device, compute_dtype=self.dtype,
            vae_dtype=self._vae_dtype(vae_fp16),
            offload=offload, vae_tile=vae_tile,
            compile=compile,
            fp16_accumulation=fp16_accumulation, attention=attention,
            int8=int8,
            stream_prefetch=(offload == "stream"),
        )

        log.info("[load] Z-Image: DiT=%s VAE=%s TE=%s variant=%s offload=%s",
                 dit_name, vae_name, te_name, variant or "auto", offload)
        t0 = time.time()
        model = load_zimage_checkpoint(
            str(dit_path), str(te_file), str(vae_file),
            variant=variant, policy=policy, keep=keep,
        )
        elapsed = time.time() - t0

        self._loaded = LoadedModel(
            name=label, family=MODEL_FAMILY_ZIMAGE, model=model, native_res=1024,
            vae_name=vae_name, te_name=te_name, variant=model.spec.variant,
        )
        self._attach_cond_cache()
        flags = self._perf_flag_summary() + self._kept_note(keep)
        note = "  [offload switched to stream: the DiT doesn't fit in VRAM]" if forced_stream else ""
        return (f"Loaded Z-Image {model.spec.variant} in {elapsed:.1f}s{flags}{note}  "
                f"(DiT: {dit_name}, VAE: {vae_name}, TE: {te_name})")

    def _krea2_fit_offload(self, dit_path: Path, offload: bool | str, int8: bool,
                           tag: str = "Krea2") -> tuple[bool | str, bool]:
        """``(offload, forced)``: "stream" when the requested mode would keep a
        DiT resident that can't fit in VRAM (the 13.5 GB INT8 file on a 12 GB
        card), else the request unchanged. Resident size: the file's, halved
        when a bf16 file is quantized to INT8 at load."""
        if offload == "stream" or self.device.type != "cuda" or not dit_path.exists():
            return offload, False
        need = dit_path.stat().st_size
        if int8 and not any(k.endswith(".comfy_quant") for k in read_header(str(dit_path))):
            need //= 2
        total = torch.cuda.get_device_properties(self.device).total_memory
        if need + 3 * 1024**3 <= total:
            return offload, False
        log.warning("[load] %s: %.1f GB DiT can't stay resident in %.1f GB VRAM; offload=stream",
                    tag, need / 1024**3, total / 1024**3)
        return "stream", True

    def _perf_flag_summary(self) -> str:
        flags = []
        if self._compile:
            flags.append("compile")
        if self._cuda_graphs:
            flags.append("cuda_graphs")
        if self._channels_last:
            flags.append("channels_last")
        if self._tf32:
            flags.append("tf32")
        if self._fp16_accumulation:
            flags.append("fp16_acc")
        if self._vae_fp16:
            flags.append("fp16_vae")
        if self._attention == "fa2_turing":
            flags.append("fa2_attn")
        elif self._attention == "int8_turing":
            flags.append("int8_attn")
        if self._fused_glue:
            flags.append("fused_glue")
        if self._int8_loaded():
            flags.append("int8")
        if self._offload is True:
            flags.append("offload=full")
        elif self._offload == "encoders":
            flags.append("offload=encoders")
        elif self._offload == "stream":
            flags.append("offload=stream")
        elif not self._offload:
            flags.append("no-offload")
        return f"  [{', '.join(flags)}]" if flags else ""

    def _int8_loaded(self) -> bool:
        """The loaded backbone has INT8 layers (the int8 chip or an INT8 file)."""
        bb = getattr(getattr(self._loaded, "model", None), "backbone", None)
        return bb is not None and any(isinstance(m, Int8Linear) for m in bb.modules())

    @property
    def perf_flags_str(self) -> str:
        parts = []
        if self._compile:
            parts.append("compile")
        if self._cuda_graphs:
            parts.append("cuda_graphs")
        if self._channels_last:
            parts.append("channels_last")
        if self._tf32:
            parts.append("tf32")
        if self._fp16_accumulation:
            parts.append("fp16_acc")
        if self._vae_fp16:
            parts.append("fp16_vae")
        if self._attention == "fa2_turing":
            parts.append("fa2_attn")
        elif self._attention == "int8_turing":
            parts.append("int8_attn")
        if self._fused_glue:
            parts.append("fused_glue")
        if self._int8_loaded():
            parts.append("int8")
        return ", ".join(parts) if parts else "default"

    def _unload(self) -> None:
        if self._loaded is not None:
            del self._loaded.model
            self._loaded = None
            self._weights_epoch += 1
        self._reclaim_memory()

    # ── conditioning cache ─────────────────────────────────────────
    def _attach_cond_cache(self) -> None:
        """Give the (re)activated model an empty conditioning cache, so entries
        can't go stale across models."""
        if self._loaded is not None:
            self._loaded.model.cond_cache = ConditioningCache()
            self._weights_epoch += 1

    def _invalidate_cond_cache(self) -> None:
        """Drop cached conditioning after a LoRA change (LoRAs can patch the text
        encoders and the Anima LLM-Adapter)."""
        if self._loaded is not None:
            cache = getattr(self._loaded.model, "cond_cache", None)
            if cache is not None:
                cache.clear()

    # ── X/Y/Z Checkpoint LRU cache ─────────────────────────────────
    def _cacheable_for_stash(self) -> bool:
        """Only fully resident, non-FLUX models can be parked: offloaded models
        sit behind a staging proxy that ``.to()`` would break, CUDA graphs keep
        the old weight addresses, and FLUX / Krea 2 / MOSS-Image / Z-Image are too
        large for a second copy."""
        if self._loaded is None or self._offload is not False or self._cuda_graphs:
            return False
        if self._loaded.family in (*_FLUX_FAMILIES, MODEL_FAMILY_KREA2, MODEL_FAMILY_MOSS,
                                   MODEL_FAMILY_ZIMAGE):
            return False
        return True

    def _current_stage_settings(self) -> tuple:
        """The staging settings the currently-loaded model was loaded under."""
        return (self._offload, self._vae_tile, self._compile, self._cuda_graphs,
                self._channels_last, self._tf32, self._fp16_accumulation,
                self._attention, self._vae_fp16, self._fused_glue, self._int8)

    def _stash_loaded(self) -> bool:
        """Park ``self._loaded`` on CPU in the LRU cache, evicting the oldest on
        overflow. Returns whether it stashed; on success the model is detached
        (the caller must not ``_unload``)."""
        if not self._cacheable_for_stash():
            return False
        lm = self._loaded
        try:
            # LoRA snapshots alias the on-device storage, so unfuse before it
            # moves. A restore then matches a fresh load from disk.
            clear_bundle_loras(lm.model)
            lm.applied_loras.clear()
            lm.temp_lora_key, lm.temp_lora_msg = (), "No LoRAs"
            _bundle_to(lm.model, "cpu")
        except Exception as e:  # noqa: BLE001  proxy/wrapper can't be moved wholesale
            log.debug("ckpt cache: can't move %s to CPU (%s); dropping", lm.name, e)
            return False
        # Record now, while the engine's flags still describe this model.
        lm.stage_settings = self._current_stage_settings()
        cache = self._ckpt_cache
        cache.pop(lm.name, None)
        cache[lm.name] = lm
        while len(cache) > self.CKPT_CACHE_MAX:
            _key, evicted = cache.popitem(last=False)
            try: del evicted.model
            except Exception: pass  # noqa: BLE001
            log.debug("ckpt cache: evicted %s (max %d)", _key, self.CKPT_CACHE_MAX)
        self._loaded = None
        self._reclaim_memory()
        return True

    def _try_cache_restore(self, key: str,
                           offload, vae_tile, compile, cuda_graphs,
                           channels_last, tf32, fp16_accumulation,
                           attention="sdpa", vae_fp16=False,
                           fused_glue=False, int8=False) -> Optional[LoadedModel]:
        """Stash (or unload) the current model, then move the cached model for
        ``key`` back to the device if the settings it was staged under match the
        request. Otherwise (or on a restore error) drop it and return ``None``.

        Popping before stashing keeps an alternating A/B axis from evicting the
        entry it is about to restore, and stashing before the move keeps two
        models out of VRAM at once."""
        lm = self._ckpt_cache.pop(key, None)
        if not self._stash_loaded():
            self._unload()
        if lm is None:
            return None
        if lm.stage_settings != (offload, vae_tile, compile, cuda_graphs,
                                 channels_last, tf32, fp16_accumulation,
                                 attention, vae_fp16, fused_glue, int8):
            try: del lm.model
            except Exception: pass  # noqa: BLE001
            return None
        try:
            _bundle_to(lm.model, self.device)
        except Exception as e:  # noqa: BLE001
            log.debug("ckpt cache: can't restore %s (%s); reloading", key, e)
            try: del lm.model
            except Exception: pass  # noqa: BLE001
            return None
        return lm

    def _reclaim_memory(self) -> None:
        """Drop dead refs and hand free heap pages back to the OS."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if _MALLOC_TRIM is not None:
            _MALLOC_TRIM(0)

    @staticmethod
    def _native_res(family: str) -> int:
        if family in (MODEL_FAMILY_SDXL, MODEL_FAMILY_ANIMA, MODEL_FAMILY_KREA2, MODEL_FAMILY_MOSS,
                      MODEL_FAMILY_ZIMAGE, *_FLUX_FAMILIES):
            return 1024
        return 512

    # ── LoRA ───────────────────────────────────────────────────────

    def apply_lora(self, lora_name: str, multiplier: float = 1.0) -> str:
        if not self._loaded:
            raise RuntimeError("No model loaded")
        path = lora_path(lora_name)
        if not path.exists():
            raise FileNotFoundError(f"LoRA not found: {path}")
        report = apply_lora(self._loaded.model, str(path), multiplier=multiplier)
        self._loaded.applied_loras.append(lora_name)
        self._invalidate_cond_cache()
        self._weights_epoch += 1       # fused in permanently
        return f"Applied {lora_name}: {report}"

    def clear_loras(self) -> str:
        if not self._loaded:
            return "No model loaded"
        # Fused LoRAs can only be dropped by discarding the model.
        self._unload()
        return "All LoRAs cleared. Load the model again to generate."

    # ── generation ─────────────────────────────────────────────────

    def _resolve_seed(self, seed: int) -> int:
        if seed == -1:
            seed = int(torch.randint(0, 2**32 - 1, (1,)).item())
        self._last_seed = seed
        return seed

    def _load_oss_sigmas(self, steps: int, width: int, height: int, shift: float):
        """Calibrated OSS sigmas for the current model/config, or None."""
        if not self._loaded:
            return None
        p = oss_cache_path(self._loaded.name, steps, width, height, shift)
        if not p.exists():
            return None
        return _read_cache_json(p)

    def schedule_sigmas(self, family: str, scheduler: str, steps: int, width: int, height: int,
                        shift: float, strength: float = 1.0, **knobs) -> list[float]:
        """The σ stops an Anima or MOSS-Image run with these settings uses, built as
        the pipelines build them. Empty for an OSS schedule not calibrated yet."""
        if scheduler == "oss" and strength >= 1.0:
            sigmas = [float(s) for s in self._load_oss_sigmas(steps, width, height, shift) or []]
            return sigmas + [0.0] if sigmas and sigmas[-1] else sigmas
        scheduler = "flow" if scheduler == "oss" else scheduler   # as _degrade_oss
        total = int(steps / strength)
        if family == MODEL_FAMILY_MOSS:
            sigmas, _ = moss_schedule(scheduler, total, width, height, shift, "cpu", **knobs)
        elif scheduler in ("flow", "flow_dyn"):
            if scheduler == "flow_dyn":
                shift = flow_matching_dynamic_shift((height // 16) * (width // 16))
            sigmas = flow_matching_schedule(total, shift=shift, device="cpu", dtype=torch.float32)
        else:
            sigmas = flow_table_schedule(scheduler, shift, total, **knobs)
        return sigmas[-(steps + 1):].tolist()

    def _degrade_oss(self, scheduler: str) -> str:
        """Swap ``oss`` for a plain scheduler outside full-trajectory t2i
        (img2img/inpaint and the refine passes), where no matching calibration
        can exist."""
        if scheduler != "oss":
            return scheduler
        family = self._loaded.family if self._loaded else None
        return "flow" if family == MODEL_FAMILY_ANIMA else "karras"

    def oss_calibrated(self, steps: int, width: int, height: int, shift: float) -> bool:
        """Whether a calibrated OSS schedule already exists for this config."""
        if not self._loaded:
            return False
        return oss_cache_path(self._loaded.name, steps, width, height, shift).exists()

    def enhance_prompt(
        self, prompt: str, seed: int | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        enhancer_model: str = "", int8: bool = False, style: str = "sentences", request: str = "",
    ) -> str:
        """Rewrite ``prompt`` with a Qwen3 / Qwen3-VL / Qwen3.5 LM. Krea 2 runs its own
        text encoder (Qwen3-VL-4B Instruct) into one descriptive paragraph;
        Anima runs ``enhancer_model`` (a text-encoders file) as a few-shot
        completion that keeps the prompt verbatim and adds sentences after it,
        told what the prompt's characters look like (``character_looks``), or with
        ``style="tags"`` adds Danbooru tags (``tag_suggest``), or with
        ``style="rewrite"`` turns the whole prompt into sentences (``prompt_rewrite``).
        On both, ``style="edit"`` changes what ``request`` says (``prompt_edit``).
        ``<lora:…>`` tags are set aside and re-appended."""
        family = self.loaded_family
        if family not in (MODEL_FAMILY_KREA2, MODEL_FAMILY_ANIMA):
            raise RuntimeError("Prompt enhance needs a loaded Krea 2 or Anima model")
        tags = [m.group(0) for m in LORA_PROMPT_RE.finditer(prompt)]
        text = " ".join(LORA_PROMPT_RE.sub(" ", prompt).split())
        if not text:
            raise ValueError("Write a prompt to enhance first")
        if family == MODEL_FAMILY_ANIMA and style == "tags":
            out = add_tags(LORA_PROMPT_RE.sub(" ", prompt).strip(), seed=seed, progress_callback=progress_callback)
            return " ".join([out, *tags])
        if style == "edit" and (swapped := swap_character(prompt, request)):
            return swapped
        if family == MODEL_FAMILY_KREA2:
            path = te_path(self._loaded.te_name)
        else:
            if not enhancer_model:
                raise ValueError("Pick an enhancer model in Settings > Prompt enhance")
            path = te_path(enhancer_model)
            if not path.exists():
                raise FileNotFoundError(f"Enhancer model not found: {path} (Settings > Prompt enhance)")
        model = self._loaded.model
        policy = model.policy or DevicePolicy(device=self.device, compute_dtype=self.dtype)
        # CUDA Graphs bake the backbone's addresses in, so it never moves.
        room = [m for m in (model.backbone, model.vae, model.text_encoder, model.text_encoder_2)
                if m is not None and not (m is model.backbone and self._cuda_graphs)]
        enhancer = load_prompt_enhancer(str(path), policy, int8=int8)
        if style == "edit":   # LoRA tags stay where they are
            run, text, tags = partial(edit_prompt, request=request, revise=enhancer.revise), prompt, []
        elif family == MODEL_FAMILY_KREA2:
            run = enhancer.enhance
        elif style == "rewrite":
            run, text = partial(to_sentences, describe=enhancer.describe), LORA_PROMPT_RE.sub(",", prompt)
        else:
            run = partial(enhancer.expand, looks=describe_characters(LORA_PROMPT_RE.sub(",", prompt)))
        try:
            out = run(text, seed=seed, progress_callback=progress_callback, make_room=room)
        finally:
            del enhancer, run
            self._reclaim_memory()
        return " ".join([out, *tags])

    def prompt_xray(self, image: Image.Image, prompt: str,
                    progress_callback: Callable[[int, int], None] | None = None):
        """Which part of ``image`` each piece of ``prompt`` is responsible for (a
        diffucore ``PromptXray``). Reads with the weights as they are now, so fuse the
        image's own LoRAs first."""
        if self.loaded_family != MODEL_FAMILY_ANIMA:
            raise RuntimeError("Prompt X-ray needs a loaded Anima model")
        try:
            return anima_prompt_xray(self._loaded.model, image, prompt,
                                     progress_callback=progress_callback)
        finally:
            self._reclaim_memory()

    def calibrate_oss(
        self, *, prompt: str, negative_prompt: str = "",
        steps: int, width: int, height: int, shift: float,
        cfg_scale: float = 4.0, seed: int = 0, grid: int = 80,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> str:
        """Calibrate and cache an OSS schedule for the current Anima model/config."""
        if not self._loaded or self._loaded.family != MODEL_FAMILY_ANIMA:
            raise RuntimeError("Load an Anima model first")
        try:
            sigmas = anima_calibrate_oss(
                self._loaded.model, prompt, negative_prompt,
                steps=steps, width=width, height=height, shift=shift,
                cfg_scale=cfg_scale, grid=grid, seed=seed,
                progress_callback=progress_callback,
            )
        finally:
            self._reclaim_memory()
        values = [round(float(s), 8) for s in sigmas]
        if not _finite_series(values):
            raise RuntimeError(
                "OSS calibration produced a non-finite schedule and was not "
                "cached (try different steps/resolution)")
        p = oss_cache_path(self._loaded.name, steps, width, height, shift)
        _write_cache_json(p, values)
        return f"Calibrated OSS: {steps} steps @ {width}x{height}, shift={shift:g} → {p.name}"

    def apply_vae_tiling(self, always: bool) -> None:
        """Set the loaded model's tiled-VAE preference live (``True`` = always
        tiled, ``False`` = auto). FLUX is always tiled and left alone."""
        # Called from a request thread: snapshot the reference against a
        # concurrent unload.
        lm = self._loaded
        if lm is None or lm.family in _FLUX_FAMILIES:
            return
        lm.model.policy.vae_tile = always
        self._vae_tile = always

    def _teacache_key(self) -> str:
        """The family, except a non-28-block Anima (2.9B = 40) gets its own fit:
        the curve depends on depth, so the 28-block one does not transfer."""
        lm = self._loaded
        if lm.family == MODEL_FAMILY_ANIMA:
            depth = len(lm.model.backbone.blocks)
            if depth != 28:
                return f"{lm.family}_{depth}blocks"
        return lm.family

    def _load_teacache_coeffs(self) -> "list[float] | None":
        """Per-checkpoint override, else the family fit, else None (identity)."""
        if not self._loaded:
            return None
        for p in (teacache_override_path(self._loaded.name),
                  teacache_cache_path(self._teacache_key())):
            if p.exists():
                coeffs = _read_cache_json(p)
                if coeffs is not None:
                    return coeffs
        return None

    def teacache_status(self) -> dict:
        """TeaCache calibration state of the loaded family for the settings panel."""
        family = self.loaded_family
        return {
            "loaded": bool(family),
            "family": family,
            "calibratable": family == MODEL_FAMILY_ANIMA,
            "coefficients": self._load_teacache_coeffs(),
        }

    def calibrate_teacache(
        self, *, prompt: str, negative_prompt: str = "",
        steps: int = 50, width: int = 1024, height: int = 1024, shift: float = 3.0,
        cfg_scale: float = 4.0, seed: int = 0,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> str:
        """Fit and cache TeaCache coefficients for the loaded Anima family
        (``teacache_cache/<key>.json``, shared by every Anima checkpoint of that
        depth; see :meth:`_teacache_key`)."""
        if not self._loaded or self._loaded.family != MODEL_FAMILY_ANIMA:
            raise RuntimeError("Load an Anima model first")
        if self._cuda_graphs:
            # The calibration probe is TeaCache's own recording stream.
            raise RuntimeError(_TEACACHE_CUDA_GRAPHS_ERROR)
        try:
            coeffs = anima_calibrate_teacache(
                self._loaded.model, prompt, negative_prompt,
                steps=steps, width=width, height=height, shift=shift,
                cfg_scale=cfg_scale, seed=seed,
                progress_callback=progress_callback,
            )
        finally:
            self._reclaim_memory()
        values = [round(float(c), 10) for c in coeffs]
        # A degenerate fit makes np.polyfit return NaN, which json round-trips
        # silently. Refuse to cache it.
        if not _finite_series(values):
            raise RuntimeError(
                "TeaCache calibration produced non-finite coefficients and was "
                "not cached (try more steps)")
        key = self._teacache_key()
        p = teacache_cache_path(key)
        _write_cache_json(p, values)
        return f"Calibrated TeaCache for {key}: {steps} steps → {p.name}"

    # ── live preview (latent→RGB approximation) ────────────────────

    def _latent_to_preview(self, latent) -> Optional[Image.Image]:
        """Render the sampler's x0 estimate as a rough RGB preview (no VAE decode),
        or None if the family has no factor table."""
        entry = _PREVIEW_RGB.get(self._loaded.family) if self._loaded else None
        if entry is None:
            return None
        factors, bias = entry
        x = latent
        if x.ndim == 5:                 # (B, C, 1, H, W) → (B, C, H, W)
            x = x[:, :, 0]
        if self._loaded.family == MODEL_FAMILY_MOSS:
            x = _flux2_unpatchify_latents(x)
        x = x[0].float()                # [C, H, W]
        w = torch.tensor(factors, device=x.device, dtype=x.dtype).t()  # [3, C]
        b = torch.tensor(bias, device=x.device, dtype=x.dtype) if bias else None
        img = torch.nn.functional.linear(x.movedim(0, -1), w, b)       # [H, W, 3]
        img = ((img + 1.0) / 2.0).clamp(0, 1).mul(255).to(torch.uint8).cpu().numpy()
        return Image.fromarray(img)

    def _make_preview_cb(self, out_cb, min_interval: float = 0.12):
        """Wrap ``out_cb(PIL.Image)`` as the pipeline's ``preview_callback(latent)``,
        throttled to ``min_interval`` seconds. Preview errors are swallowed."""
        state = {"last": 0.0}

        def cb(latent):
            now = time.perf_counter()
            if now - state["last"] < min_interval:
                return
            try:
                img = self._latent_to_preview(latent)
            except Exception:  # noqa: BLE001  a preview must never fail the job
                img = None
            if img is not None:
                state["last"] = now
                out_cb(img)

        return cb

    # ── Anima resolution snapping ───────────────────────────────────
    # Anima was trained on the SDXL ÷64 grid; ÷16-only sizes (848×1200 → 53×75
    # tokens) misregister in img2img/inpaint. Generate on the ÷64 grid and map
    # the result back. MOSS-Image and Z-Image only need their 16 px token grid (the
    # UI rounds loaded images to ÷8).
    def _anima_gen_size(self, width, height) -> Tuple[int | None, int | None, bool]:
        """Generation size to run at, plus whether it was snapped. Snaps up, so
        mapping back is a downscale."""
        family = self._loaded.family if self._loaded else None
        if (family in (MODEL_FAMILY_ANIMA, MODEL_FAMILY_MOSS, MODEL_FAMILY_ZIMAGE)
                and width is not None and height is not None):
            if family == MODEL_FAMILY_ANIMA:
                snap = lambda n: max(512, ((n + 63) // 64) * 64)
            else:
                snap = lambda n: ((n + 15) // 16) * 16
            gen_w, gen_h = snap(width), snap(height)
            return gen_w, gen_h, (gen_w, gen_h) != (width, height)
        return width, height, False

    @staticmethod
    def _fit_inpaint(generated, init_image, mask_image, width, height) -> Image.Image:
        """Resize a snapped inpaint result to the requested size and re-paste the
        original pixels outside the mask (hard edge)."""
        resized = generated.convert("RGB").resize((width, height), Image.LANCZOS)
        original = init_image.convert("RGB").resize((width, height), Image.LANCZOS)
        mask = (mask_image.convert("L").resize((width, height), Image.NEAREST)
                .point(lambda v: 255 if v >= 128 else 0))
        return Image.composite(resized, original, mask)

    def _sigma_window_kwargs(self, **windows) -> dict:
        """The CFG / SLG windows given in σ; empty when neither is. Anima only."""
        windows = {k: v for k, v in windows.items() if v is not None}
        if windows and self._loaded.family != MODEL_FAMILY_ANIMA:
            raise RuntimeError("σ windows need an Anima model")
        return windows

    def _reference_kwargs(self, image: "Image.Image | None", placement: str) -> dict:
        """Anima reference attention kwargs; empty without a reference."""
        if image is None:
            return {}
        if self._loaded.family != MODEL_FAMILY_ANIMA:
            raise RuntimeError("A reference image needs an Anima model")
        if placement not in ("side", "frame"):
            raise RuntimeError(f"Reference placement must be 'side' or 'frame', got {placement!r}")
        return {"reference_image": image, "reference_placement": placement}

    def generate_t2i(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        steps: int = 25,
        cfg_scale: float = 6.0,
        cfg_interval_start: float = 0.0,
        cfg_interval_end: float = 1.0,
        cfg_sigmas: "tuple[float, float] | None" = None,
        sampler: str = "dpmpp_2m",
        scheduler: str = "karras",
        seed: int = -1,
        shift: float = 1.0,
        curvature: float = 0.25,
        eta_max: float = 1.0,
        rsi_rate: float = 0.25,
        rsi_trust: float = 1.0,
        rsi_gate: bool = True,
        gate_reduce: str = "all",
        beta_alpha: float = 0.6,
        beta_beta: float = 0.6,
        lq_threshold: float = 0.025,
        bm_weight: float = 0.5,
        bm_alpha1: float = 0.8, bm_beta1: float = 2.0,
        bm_alpha2: float = 3.0, bm_beta2: float = 0.7,
        teacache_thresh: float = 0.0,
        teacache_use_coeffs: bool = True,
        teacache_forecast: str = "hermite",
        teacache_rule: str = "drift",
        teacache_uncond_scale: float = 1.0,
        teacache_sigma_floor: float = 0.0,
        deepcache_interval: int = 1,
        uncond_skip_layers: "list[int] | None" = None,
        slg_layers: "list[int] | None" = None,
        slg_scale: float = 0.0,
        slg_start: float = 0.0,
        slg_stop: float = 1.0,
        slg_sigmas: "tuple[float, float] | None" = None,
        lowres_sigma: float = 0.0,
        lowres_calibrated: bool = False,
        fdg_low: float = 1.0,
        forecast_ratio: float = 0.0,
        forecast_sigma: float = 0.75,
        reward_negative: bool = False,
        reward_fast_read: bool = False,
        reference_image: "Image.Image | None" = None,
        reference_placement: str = "side",
        progress_callback: Callable[[int, int], None] | None = None,
        preview_callback: Callable[[Image.Image], None] | None = None,
    ) -> Tuple[Image.Image, str]:
        if not self._loaded:
            raise RuntimeError("No model loaded")
        if (teacache_thresh > 0 and self._cuda_graphs
                and self._loaded.family == MODEL_FAMILY_ANIMA):
            raise RuntimeError(_TEACACHE_CUDA_GRAPHS_ERROR)
        seed = self._resolve_seed(seed)
        gen = TextToImage(self._loaded.model)
        kwargs: dict = dict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            steps=steps,
            cfg_scale=cfg_scale,
            cfg_interval_start=cfg_interval_start,
            cfg_interval_end=cfg_interval_end,
            width=width,
            height=height,
            sampler=sampler,
            scheduler=scheduler,
            seed=seed,
            teacache_thresh=teacache_thresh,
            teacache_coefficients=(self._load_teacache_coeffs() if teacache_use_coeffs else None),
            teacache_forecast=teacache_forecast,
            teacache_rule=teacache_rule,
            teacache_uncond_scale=teacache_uncond_scale,
            teacache_sigma_floor=teacache_sigma_floor,
            deepcache_interval=deepcache_interval,
            curvature=curvature, eta_max=eta_max, gate_reduce=gate_reduce,
            rsi_rate=rsi_rate, rsi_trust=rsi_trust, rsi_gate=rsi_gate,
            beta_alpha=beta_alpha,
            beta_beta=beta_beta, lq_threshold=lq_threshold,
            bm_weight=bm_weight, bm_alpha1=bm_alpha1, bm_beta1=bm_beta1,
            bm_alpha2=bm_alpha2, bm_beta2=bm_beta2,
            progress_callback=progress_callback,
            preview_callback=self._make_preview_cb(preview_callback) if preview_callback else None,
            return_info=True,
        )
        if self._loaded.family in (MODEL_FAMILY_ANIMA, MODEL_FAMILY_KREA2, MODEL_FAMILY_MOSS,
                                   MODEL_FAMILY_ZIMAGE, *_FLUX_FAMILIES):
            kwargs["shift"] = shift
        if self._loaded.family == MODEL_FAMILY_ANIMA and scheduler == "oss":
            kwargs["oss_sigmas"] = self._load_oss_sigmas(steps, width, height, shift)
        if self._loaded.family in (MODEL_FAMILY_MOSS, MODEL_FAMILY_ANIMA):
            kwargs["uncond_skip_layers"] = uncond_skip_layers
            kwargs.update(slg_layers=slg_layers, slg_scale=slg_scale, slg_start=slg_start, slg_stop=slg_stop)
        if self._loaded.family == MODEL_FAMILY_ANIMA and lowres_sigma > 0:
            kwargs["lowres_sigma"] = lowres_sigma
        if self._loaded.family == MODEL_FAMILY_ANIMA and lowres_calibrated:
            kwargs["lowres_calibrated"] = True
        if self._loaded.family == MODEL_FAMILY_ANIMA and fdg_low < 1.0:
            kwargs["fdg_low"] = fdg_low
        if forecast_ratio > 0:
            kwargs.update(forecast_ratio=forecast_ratio, forecast_sigma=forecast_sigma)
        kwargs.update(self._reference_kwargs(reference_image, reference_placement))
        kwargs.update(self._sigma_window_kwargs(cfg_sigmas=cfg_sigmas, slg_sigmas=slg_sigmas))
        self._last_reward = ""
        self._last_rsi = ""
        self._last_sample = None
        reward_prompts = (prompt, negative_prompt if reward_negative else "")
        reward_fn = (reward_fn_for(*reward_prompts)
                     if self._loaded.family == MODEL_FAMILY_ANIMA and sampler in REWARD_SAMPLERS else None)
        if reward_fn is not None:
            kwargs["reward_fn"] = reward_fn
            if reward_fast_read:
                kwargs["reward_evals"] = REWARD_FAST_READ_EVALS
        try:
            image, pipeline_info = gen(**kwargs)
        finally:
            self._reclaim_memory()
        info = f"Seed: {seed} | {width}x{height} | {steps} steps | VAE: {pipeline_info.vae_decode_mode}"
        if reference_image is not None:
            info += f" | Reference: {reference_placement}"
        r = getattr(pipeline_info, "reward", None)
        latent = getattr(pipeline_info, "latent", None)
        if latent is not None:
            self._last_sample = (T2ISample(latent, r.get("looks", []), r["pick"], reward_prompts) if r
                                 else T2ISample(latent))
        if r:
            read = f"read={REWARD_FAST_READ_EVALS}, " if reward_fast_read else ""
            self._last_reward = f"k={r['k']}, {read}pick={r['pick']}, tags={', '.join(reward_fn.tags)}"
            if getattr(reward_fn, "avoid", None):
                self._last_reward += f", avoid={', '.join(reward_fn.avoid)}"
            info += f" | Reward: {self._last_reward}"
        rsi = getattr(pipeline_info, "rsi", None)
        if rsi:
            self._last_rsi = _rsi_note(rsi)
            info += f" | RSI: {self._last_rsi}"
        return image, info

    def redecode(self, sample: T2ISample) -> Optional[Tuple[Image.Image, str]]:
        """``(image, decode mode)`` of an earlier t2i run on the VAE loaded now, without
        sampling. None when its reward sampler would finish another particle on this
        VAE, so only a new run gives the right image."""
        model = self._loaded.model
        try:
            if sample.looks and (anima_reward_pick(model, sample.looks, reward_fn_for(*sample.reward_prompts))
                                 != sample.pick):
                return None
            return decode_latent(model, sample.latent)
        finally:
            self._reclaim_memory()

    def generate_edit(
        self,
        prompt: str,
        reference_images: "list[Image.Image]",
        width: int | None = None,
        height: int | None = None,
        steps: int = 4,
        cfg_scale: float = 1.0,
        sampler: str = "euler",
        scheduler: str = "flux2",
        seed: int = -1,
        shift: float = 3.0,
        progress_callback: Callable[[int, int], None] | None = None,
        preview_callback: Callable[[Image.Image], None] | None = None,
    ) -> Tuple[Image.Image, str]:
        """FLUX.2 reference-image editing. ``width``/``height`` of None follow
        the first reference's processed size."""
        if not self._loaded:
            raise RuntimeError("No model loaded")
        if self._loaded.family != MODEL_FAMILY_FLUX2:
            raise RuntimeError("Edit needs a FLUX.2 model")
        if not reference_images:
            raise RuntimeError("Provide a reference image")
        seed = self._resolve_seed(seed)
        self._last_sample = None
        gen = TextToImage(self._loaded.model)
        try:
            image, pipeline_info = gen(
                prompt=prompt, steps=steps, cfg_scale=cfg_scale,
                width=width, height=height, sampler=sampler, scheduler=scheduler,
                seed=seed, shift=shift, reference_images=reference_images,
                progress_callback=progress_callback,
                preview_callback=self._make_preview_cb(preview_callback) if preview_callback else None,
                return_info=True,
            )
        finally:
            self._reclaim_memory()
        n = len(reference_images)
        info = (f"Seed: {seed} | {n} ref{'s' if n != 1 else ''} | {steps} steps"
                f" | VAE: {pipeline_info.vae_decode_mode}")
        return image, info

    def generate_i2i(
        self,
        prompt: str,
        input_image: Image.Image,
        negative_prompt: str = "",
        strength: float = 0.6,
        steps: int = 25,
        cfg_scale: float = 6.0,
        cfg_interval_start: float = 0.0,
        cfg_interval_end: float = 1.0,
        cfg_sigmas: "tuple[float, float] | None" = None,
        sampler: str = "dpmpp_2m",
        scheduler: str = "karras",
        seed: int = -1,
        width: int | None = None,
        height: int | None = None,
        curvature: float = 0.25,
        eta_max: float = 1.0,
        rsi_rate: float = 0.25,
        rsi_trust: float = 1.0,
        rsi_gate: bool = True,
        gate_reduce: str = "all",
        beta_alpha: float = 0.6,
        beta_beta: float = 0.6,
        lq_threshold: float = 0.025,
        bm_weight: float = 0.5,
        bm_alpha1: float = 0.8, bm_beta1: float = 2.0,
        bm_alpha2: float = 3.0, bm_beta2: float = 0.7,
        teacache_thresh: float = 0.0,
        teacache_use_coeffs: bool = True,
        teacache_forecast: str = "hermite",
        teacache_rule: str = "drift",
        teacache_uncond_scale: float = 1.0,
        teacache_sigma_floor: float = 0.0,
        deepcache_interval: int = 1,
        uncond_skip_layers: "list[int] | None" = None,
        slg_layers: "list[int] | None" = None,
        slg_scale: float = 0.0,
        slg_start: float = 0.0,
        slg_stop: float = 1.0,
        slg_sigmas: "tuple[float, float] | None" = None,
        lowres_sigma: float = 0.0,
        lowres_calibrated: bool = False,
        fdg_low: float = 1.0,
        forecast_ratio: float = 0.0,
        forecast_sigma: float = 0.75,
        reference_image: "Image.Image | None" = None,
        reference_placement: str = "side",
        progress_callback: Callable[[int, int], None] | None = None,
        preview_callback: Callable[[Image.Image], None] | None = None,
    ) -> Tuple[Image.Image, str]:
        if not self._loaded:
            raise RuntimeError("No model loaded")
        if (teacache_thresh > 0 and self._cuda_graphs
                and self._loaded.family == MODEL_FAMILY_ANIMA):
            raise RuntimeError(_TEACACHE_CUDA_GRAPHS_ERROR)
        scheduler = self._degrade_oss(scheduler)
        seed = self._resolve_seed(seed)
        gen_w, gen_h, snapped = self._anima_gen_size(width, height)
        gen = ImageToImage(self._loaded.model)
        gen_kwargs = dict(
            prompt=prompt,
            init_image=input_image,
            negative_prompt=negative_prompt,
            strength=strength,
            steps=steps,
            cfg_scale=cfg_scale,
            cfg_interval_start=cfg_interval_start,
            cfg_interval_end=cfg_interval_end,
            sampler=sampler,
            scheduler=scheduler,
            seed=seed,
            width=gen_w,
            height=gen_h,
            teacache_thresh=teacache_thresh,
            teacache_coefficients=(self._load_teacache_coeffs() if teacache_use_coeffs else None),
            teacache_forecast=teacache_forecast,
            teacache_rule=teacache_rule,
            teacache_uncond_scale=teacache_uncond_scale,
            teacache_sigma_floor=teacache_sigma_floor,
            deepcache_interval=deepcache_interval,
            curvature=curvature, eta_max=eta_max, gate_reduce=gate_reduce,
            rsi_rate=rsi_rate, rsi_trust=rsi_trust, rsi_gate=rsi_gate,
            beta_alpha=beta_alpha,
            beta_beta=beta_beta, lq_threshold=lq_threshold,
            bm_weight=bm_weight, bm_alpha1=bm_alpha1, bm_beta1=bm_beta1,
            bm_alpha2=bm_alpha2, bm_beta2=bm_beta2,
            progress_callback=progress_callback,
            preview_callback=self._make_preview_cb(preview_callback) if preview_callback else None,
            return_info=True,
        )
        if self._loaded.family in (MODEL_FAMILY_MOSS, MODEL_FAMILY_ANIMA):
            gen_kwargs["uncond_skip_layers"] = uncond_skip_layers
            gen_kwargs.update(slg_layers=slg_layers, slg_scale=slg_scale, slg_start=slg_start, slg_stop=slg_stop)
        if self._loaded.family == MODEL_FAMILY_ANIMA and lowres_sigma > 0:
            gen_kwargs["lowres_sigma"] = lowres_sigma
        if self._loaded.family == MODEL_FAMILY_ANIMA and lowres_calibrated:
            gen_kwargs["lowres_calibrated"] = True
        if self._loaded.family == MODEL_FAMILY_ANIMA and fdg_low < 1.0:
            gen_kwargs["fdg_low"] = fdg_low
        if forecast_ratio > 0:
            gen_kwargs.update(forecast_ratio=forecast_ratio, forecast_sigma=forecast_sigma)
        gen_kwargs.update(self._reference_kwargs(reference_image, reference_placement))
        gen_kwargs.update(self._sigma_window_kwargs(cfg_sigmas=cfg_sigmas, slg_sigmas=slg_sigmas))
        self._last_rsi = ""
        self._last_sample = None
        try:
            image, pipeline_info = gen(**gen_kwargs)
        finally:
            self._reclaim_memory()
        if snapped:
            image = image.resize((width, height), Image.LANCZOS)
        grid = f" | grid {gen_w}×{gen_h}" if snapped else ""
        info = f"Seed: {seed} | strength={strength} | {steps} steps{grid} | VAE: {pipeline_info.vae_decode_mode}"
        if reference_image is not None:
            info += f" | Reference: {reference_placement}"
        rsi = getattr(pipeline_info, "rsi", None)
        if rsi:
            self._last_rsi = _rsi_note(rsi)
            info += f" | RSI: {self._last_rsi}"
        return image, info

    def generate_inpaint(
        self,
        prompt: str,
        input_image: Image.Image,
        mask_image: Image.Image,
        negative_prompt: str = "",
        strength: float = 0.6,
        steps: int = 25,
        cfg_scale: float = 6.0,
        cfg_interval_start: float = 0.0,
        cfg_interval_end: float = 1.0,
        cfg_sigmas: "tuple[float, float] | None" = None,
        sampler: str = "dpmpp_2m",
        scheduler: str = "karras",
        seed: int = -1,
        width: int | None = None,
        height: int | None = None,
        curvature: float = 0.25,
        eta_max: float = 1.0,
        rsi_rate: float = 0.25,
        rsi_trust: float = 1.0,
        rsi_gate: bool = True,
        gate_reduce: str = "all",
        beta_alpha: float = 0.6,
        beta_beta: float = 0.6,
        lq_threshold: float = 0.025,
        bm_weight: float = 0.5,
        bm_alpha1: float = 0.8, bm_beta1: float = 2.0,
        bm_alpha2: float = 3.0, bm_beta2: float = 0.7,
        teacache_thresh: float = 0.0,
        teacache_use_coeffs: bool = True,
        teacache_forecast: str = "hermite",
        teacache_rule: str = "drift",
        teacache_uncond_scale: float = 1.0,
        teacache_sigma_floor: float = 0.0,
        deepcache_interval: int = 1,
        uncond_skip_layers: "list[int] | None" = None,
        slg_layers: "list[int] | None" = None,
        slg_scale: float = 0.0,
        slg_start: float = 0.0,
        slg_stop: float = 1.0,
        slg_sigmas: "tuple[float, float] | None" = None,
        lowres_sigma: float = 0.0,
        lowres_calibrated: bool = False,
        fdg_low: float = 1.0,
        forecast_ratio: float = 0.0,
        forecast_sigma: float = 0.75,
        reference_image: "Image.Image | None" = None,
        reference_placement: str = "side",
        progress_callback: Callable[[int, int], None] | None = None,
        preview_callback: Callable[[Image.Image], None] | None = None,
    ) -> Tuple[Image.Image, str]:
        if not self._loaded:
            raise RuntimeError("No model loaded")
        if (teacache_thresh > 0 and self._cuda_graphs
                and self._loaded.family == MODEL_FAMILY_ANIMA):
            raise RuntimeError(_TEACACHE_CUDA_GRAPHS_ERROR)
        scheduler = self._degrade_oss(scheduler)
        seed = self._resolve_seed(seed)
        gen_w, gen_h, snapped = self._anima_gen_size(width, height)
        gen = Inpaint(self._loaded.model)
        gen_kwargs = dict(
            prompt=prompt,
            init_image=input_image,
            mask_image=mask_image,
            negative_prompt=negative_prompt,
            strength=strength,
            steps=steps,
            cfg_scale=cfg_scale,
            cfg_interval_start=cfg_interval_start,
            cfg_interval_end=cfg_interval_end,
            sampler=sampler,
            scheduler=scheduler,
            seed=seed,
            width=gen_w,
            height=gen_h,
            teacache_thresh=teacache_thresh,
            teacache_coefficients=(self._load_teacache_coeffs() if teacache_use_coeffs else None),
            teacache_forecast=teacache_forecast,
            teacache_rule=teacache_rule,
            teacache_uncond_scale=teacache_uncond_scale,
            teacache_sigma_floor=teacache_sigma_floor,
            deepcache_interval=deepcache_interval,
            curvature=curvature, eta_max=eta_max, gate_reduce=gate_reduce,
            rsi_rate=rsi_rate, rsi_trust=rsi_trust, rsi_gate=rsi_gate,
            beta_alpha=beta_alpha,
            beta_beta=beta_beta, lq_threshold=lq_threshold,
            bm_weight=bm_weight, bm_alpha1=bm_alpha1, bm_beta1=bm_beta1,
            bm_alpha2=bm_alpha2, bm_beta2=bm_beta2,
            progress_callback=progress_callback,
            preview_callback=self._make_preview_cb(preview_callback) if preview_callback else None,
            return_info=True,
        )
        if self._loaded.family in (MODEL_FAMILY_MOSS, MODEL_FAMILY_ANIMA):
            gen_kwargs["uncond_skip_layers"] = uncond_skip_layers
            gen_kwargs.update(slg_layers=slg_layers, slg_scale=slg_scale, slg_start=slg_start, slg_stop=slg_stop)
        if self._loaded.family == MODEL_FAMILY_ANIMA and lowres_sigma > 0:
            gen_kwargs["lowres_sigma"] = lowres_sigma
        if self._loaded.family == MODEL_FAMILY_ANIMA and lowres_calibrated:
            gen_kwargs["lowres_calibrated"] = True
        if self._loaded.family == MODEL_FAMILY_ANIMA and fdg_low < 1.0:
            gen_kwargs["fdg_low"] = fdg_low
        if forecast_ratio > 0:
            gen_kwargs.update(forecast_ratio=forecast_ratio, forecast_sigma=forecast_sigma)
        gen_kwargs.update(self._reference_kwargs(reference_image, reference_placement))
        gen_kwargs.update(self._sigma_window_kwargs(cfg_sigmas=cfg_sigmas, slg_sigmas=slg_sigmas))
        self._last_rsi = ""
        self._last_sample = None
        try:
            image, pipeline_info = gen(**gen_kwargs)
        finally:
            self._reclaim_memory()
        if snapped:
            image = self._fit_inpaint(image, input_image, mask_image, width, height)
        grid = f" | grid {gen_w}×{gen_h}" if snapped else ""
        info = f"Seed: {seed} | inpainted | {steps} steps{grid} | VAE: {pipeline_info.vae_decode_mode}"
        if reference_image is not None:
            info += f" | Reference: {reference_placement}"
        rsi = getattr(pipeline_info, "rsi", None)
        if rsi:
            self._last_rsi = _rsi_note(rsi)
            info += f" | RSI: {self._last_rsi}"
        return image, info

    # ── detailer (ADetailer-style region refinement) ───────────────

    def detail(
        self,
        image: Image.Image,
        *,
        detector_path: str,
        prompt: str = "",
        negative_prompt: str = "",
        confidence: float = 0.3,
        strength: float = 0.4,
        steps: int = 25,
        cfg_scale: float = 6.0,
        cfg_interval_start: float = 0.0,
        cfg_interval_end: float = 1.0,
        sampler: str = "dpmpp_2m",
        scheduler: str = "karras",
        curvature: float = 0.25,
        eta_max: float = 1.0,
        rsi_rate: float = 0.25,
        rsi_trust: float = 1.0,
        rsi_gate: bool = True,
        gate_reduce: str = "all",
        beta_alpha: float = 0.6,
        beta_beta: float = 0.6,
        lq_threshold: float = 0.025,
        dilation: int = 4,
        padding: int = 32,
        blur: int = 4,
        max_det: int = 0,
        seed: int = -1,
        teacache_thresh: float = 0.0,
        teacache_use_coeffs: bool = True,
        teacache_forecast: str = "hermite",
        teacache_rule: str = "drift",
        teacache_uncond_scale: float = 1.0,
        teacache_sigma_floor: float = 0.0,
        forecast_ratio: float = 0.0,
        forecast_sigma: float = 0.75,
        deepcache_interval: int = 1,
        progress_callback: Callable[[int, int], None] | None = None,
        preview_callback: Callable[[Image.Image], None] | None = None,
    ) -> Tuple[Image.Image, str]:
        """ADetailer-style: detect regions with a YOLO model, inpaint each at
        native resolution and composite it back. Leaves ``last_seed`` alone."""
        if not self._loaded:
            raise RuntimeError("No model loaded")
        if not self.can_inpaint:
            raise RuntimeError("Detailer needs inpaint, unavailable for this model")
        if (teacache_thresh > 0 and self._cuda_graphs
                and self._loaded.family == MODEL_FAMILY_ANIMA):
            raise RuntimeError(_TEACACHE_CUDA_GRAPHS_ERROR)

        scheduler = self._degrade_oss(scheduler)

        from detailer import (
            bbox_to_mask, detect_regions, dilate_mask,
            expand_crop_region, get_crop_region,
        )

        dets = detect_regions(detector_path, image, confidence)
        if max_det and max_det > 0:
            dets = dets[:max_det]
        n = len(dets)
        if n == 0:
            return image, "Detailer: no detections"

        base_seed = seed if seed is not None and seed >= 0 else \
            int(torch.randint(0, 2**32 - 1, (1,)).item())

        result = image.convert("RGB")
        W, H = result.size
        gen = Inpaint(self._loaded.model)
        # thresh 0 = off (Anima-only at the pipeline level).
        tc_coeffs = self._load_teacache_coeffs() if teacache_use_coeffs else None
        forecast = ({"forecast_ratio": forecast_ratio, "forecast_sigma": forecast_sigma}
                    if forecast_ratio > 0 else {})
        # Previews show the region crop being refined.
        preview_cb = self._make_preview_cb(preview_callback) if preview_callback else None
        try:
            for i, (bbox, _conf) in enumerate(dets):
                mask = dilate_mask(bbox_to_mask(bbox, (W, H)), dilation)
                region = get_crop_region(mask, padding)
                if region is None:
                    continue
                # Square the region so the native-res inpaint doesn't distort it.
                region = expand_crop_region(region, 1, 1, W, H)
                crop = result.crop(region)
                crop_mask = mask.crop(region)

                def sub_cb(step, total, _i=i):
                    if progress_callback:
                        progress_callback(_i * total + step, n * total)

                out, _ = gen(
                    prompt=prompt, init_image=crop, mask_image=crop_mask,
                    negative_prompt=negative_prompt, strength=strength,
                    steps=steps, cfg_scale=cfg_scale,
                    cfg_interval_start=cfg_interval_start,
                    cfg_interval_end=cfg_interval_end, sampler=sampler,
                    scheduler=scheduler, seed=base_seed + i,
                    curvature=curvature, eta_max=eta_max, gate_reduce=gate_reduce,
                    rsi_rate=rsi_rate, rsi_trust=rsi_trust, rsi_gate=rsi_gate,
                    beta_alpha=beta_alpha, beta_beta=beta_beta,
                    lq_threshold=lq_threshold,
                    teacache_thresh=teacache_thresh, teacache_coefficients=tc_coeffs,
                    teacache_forecast=teacache_forecast,
                    teacache_rule=teacache_rule,
                    teacache_uncond_scale=teacache_uncond_scale,
                    teacache_sigma_floor=teacache_sigma_floor,
                    deepcache_interval=deepcache_interval,
                    progress_callback=sub_cb, preview_callback=preview_cb,
                    return_info=True,
                    **forecast,
                )
                out = out.resize(crop.size, Image.LANCZOS)
                alpha = crop_mask.filter(ImageFilter.GaussianBlur(blur)) if blur else crop_mask
                result.paste(out, region, alpha)
                self._reclaim_memory()
        finally:
            self._reclaim_memory()
        return result, f"Detailer: refined {n} region(s)"

    # ── tiled upscaler (Ultimate SD Upscale style) ────────────────

    def upscale(
        self,
        image: Image.Image,
        *,
        scale: float = 2.0,
        tile: int = 1024,
        overlap: int = 128,
        denoise: float = 0.35,
        base_upscaler: str = "",
        prompt: str = "",
        negative_prompt: str = "",
        steps: int = 25,
        cfg_scale: float = 6.0,
        cfg_interval_start: float = 0.0,
        cfg_interval_end: float = 1.0,
        sampler: str = "dpmpp_2m",
        scheduler: str = "karras",
        curvature: float = 0.25,
        eta_max: float = 1.0,
        rsi_rate: float = 0.25,
        rsi_trust: float = 1.0,
        rsi_gate: bool = True,
        gate_reduce: str = "all",
        beta_alpha: float = 0.6,
        beta_beta: float = 0.6,
        lq_threshold: float = 0.025,
        seed: int = -1,
        teacache_thresh: float = 0.0,
        teacache_use_coeffs: bool = True,
        teacache_forecast: str = "hermite",
        teacache_rule: str = "drift",
        teacache_uncond_scale: float = 1.0,
        teacache_sigma_floor: float = 0.0,
        forecast_ratio: float = 0.0,
        forecast_sigma: float = 0.75,
        deepcache_interval: int = 1,
        progress_callback: Callable[[int, int], None] | None = None,
        preview_callback: Callable[[Image.Image], None] | None = None,
    ) -> Tuple[Image.Image, str]:
        """Upscale (ESRGAN base or Lanczos), then refine overlapping tiles with a
        low-denoise img2img pass and feather-blend them. Leaves ``last_seed``
        alone."""
        if not self._loaded:
            raise RuntimeError("No model loaded")
        if (teacache_thresh > 0 and self._cuda_graphs
                and self._loaded.family == MODEL_FAMILY_ANIMA):
            raise RuntimeError(_TEACACHE_CUDA_GRAPHS_ERROR)

        scheduler = self._degrade_oss(scheduler)

        from upscale import feather_weights, tile_grid, tile_starts

        W, H = image.size
        target_w, target_h = round(W * scale), round(H * scale)
        rgb = image.convert("RGB")
        # An ESRGAN base lets the refine run at low denoise; a soft Lanczos base
        # needs high denoise, which duplicates subjects per tile.
        if base_upscaler:
            base = self._esrgan_upscale(base_upscaler, rgb)
            if base.size != (target_w, target_h):
                base = base.resize((target_w, target_h), Image.LANCZOS)
            base_note = base_upscaler
        else:
            base = rgb.resize((target_w, target_h), Image.LANCZOS)
            base_note = "Lanczos"

        base_seed = seed if seed is not None and seed >= 0 else \
            int(torch.randint(0, 2**32 - 1, (1,)).item())
        self._last_upscale_seed = base_seed

        boxes = tile_grid(target_w, target_h, tile, overlap)
        n = len(boxes)
        # Feather over the actual per-axis overlap (tile - stride), not the
        # requested one: 2x of 1024 packs 3 tiles/axis with 512px overlaps.
        xs = tile_starts(target_w, tile, overlap)
        ys = tile_starts(target_h, tile, overlap)
        ov_x = tile - (xs[1] - xs[0]) if len(xs) > 1 else 0
        ov_y = tile - (ys[1] - ys[0]) if len(ys) > 1 else 0

        acc = np.zeros((target_h, target_w, 3), dtype=np.float64)
        wsum = np.zeros((target_h, target_w, 1), dtype=np.float64)

        gen = ImageToImage(self._loaded.model)
        tc_coeffs = self._load_teacache_coeffs() if teacache_use_coeffs else None
        forecast = ({"forecast_ratio": forecast_ratio, "forecast_sigma": forecast_sigma}
                    if forecast_ratio > 0 else {})
        preview_cb = self._make_preview_cb(preview_callback) if preview_callback else None

        try:
            for i, (x1, y1, x2, y2) in enumerate(boxes):
                crop = base.crop((x1, y1, x2, y2))
                tw, th = x2 - x1, y2 - y1
                # Anima ÷64 snap; only sub-size edge tiles are affected.
                gen_w, gen_h, snapped = self._anima_gen_size(tw, th)

                def sub_cb(step, total, _i=i):
                    if progress_callback:
                        progress_callback(_i * total + step, n * total)

                out, _ = gen(
                    prompt=prompt, init_image=crop,
                    negative_prompt=negative_prompt, strength=denoise,
                    steps=steps, cfg_scale=cfg_scale,
                    cfg_interval_start=cfg_interval_start,
                    cfg_interval_end=cfg_interval_end, sampler=sampler,
                    scheduler=scheduler, seed=base_seed + i,
                    curvature=curvature, eta_max=eta_max, gate_reduce=gate_reduce,
                    rsi_rate=rsi_rate, rsi_trust=rsi_trust, rsi_gate=rsi_gate,
                    beta_alpha=beta_alpha, beta_beta=beta_beta,
                    lq_threshold=lq_threshold,
                    width=gen_w, height=gen_h,
                    teacache_thresh=teacache_thresh, teacache_coefficients=tc_coeffs,
                    teacache_forecast=teacache_forecast,
                    teacache_rule=teacache_rule,
                    teacache_uncond_scale=teacache_uncond_scale,
                    teacache_sigma_floor=teacache_sigma_floor,
                    deepcache_interval=deepcache_interval,
                    progress_callback=sub_cb, preview_callback=preview_cb,
                    return_info=True,
                    **forecast,
                )
                if snapped:
                    out = out.resize((tw, th), Image.LANCZOS)
                out_arr = np.array(out.convert("RGB"), dtype=np.float64) / 255.0
                w = feather_weights(tw, th, ov_x, ov_y)[..., None]
                acc[y1:y2, x1:x2] += out_arr * w
                wsum[y1:y2, x1:x2] += w
                self._reclaim_memory()
        finally:
            self._reclaim_memory()

        result = np.clip(acc / np.clip(wsum, 1e-6, None), 0, 1)
        result = (result * 255).astype(np.uint8)
        result_img = Image.fromarray(result)
        info = (
            f"Upscale: {W}×{H} → {target_w}×{target_h}, "
            f"{n} tiles @ denoise {denoise} (base {base_note})"
        )
        return result_img, info

    def _esrgan_upscale(
        self, model_name: str, image: Image.Image,
        in_tile: int = 512, in_overlap: int = 32,
    ) -> Image.Image:
        """Run an ESRGAN-family model (spandrel) over the image in feather-blended
        tiles, so it fits next to a resident diffusion model. Returns the
        model-scale upscale; the caller resizes to the target."""
        if _spandrel is None:
            raise RuntimeError(
                "spandrel is not installed. Run `pip install spandrel` to use an "
                "ESRGAN base, or pick Lanczos."
            )
        from upscale import feather_weights, tile_grid, tile_starts
        from utils import upscaler_path

        path = upscaler_path(model_name)
        if not path.is_file():
            raise RuntimeError(f"Upscaler model not found: {model_name}")

        desc = _spandrel.ModelLoader().load_from_file(str(path))
        desc.to(self.device).eval()
        sf = int(desc.scale)
        mdtype = next(desc.model.parameters()).dtype

        W, H = image.size
        out_w, out_h = W * sf, H * sf
        acc = np.zeros((out_h, out_w, 3), dtype=np.float64)
        wsum = np.zeros((out_h, out_w, 1), dtype=np.float64)

        xs = tile_starts(W, in_tile, in_overlap)
        ys = tile_starts(H, in_tile, in_overlap)
        ov_x = (in_tile - (xs[1] - xs[0])) * sf if len(xs) > 1 else 0
        ov_y = (in_tile - (ys[1] - ys[0])) * sf if len(ys) > 1 else 0

        try:
            with torch.inference_mode():
                for (x1, y1, x2, y2) in tile_grid(W, H, in_tile, in_overlap):
                    crop = image.crop((x1, y1, x2, y2))
                    t = torch.from_numpy(np.asarray(crop, dtype=np.float32) / 255.0)
                    t = t.permute(2, 0, 1).unsqueeze(0).to(self.device, mdtype)
                    out = desc(t).clamp(0, 1).squeeze(0).permute(1, 2, 0)
                    out = out.float().cpu().numpy()
                    oh, ow = out.shape[:2]
                    ox, oy = x1 * sf, y1 * sf
                    w = feather_weights(ow, oh, ov_x, ov_y)[..., None]
                    acc[oy:oy + oh, ox:ox + ow] += out * w
                    wsum[oy:oy + oh, ox:ox + ow] += w
                    self._reclaim_memory()
        finally:
            del desc
            self._reclaim_memory()

        result = np.clip(acc / np.clip(wsum, 1e-6, None), 0, 1)
        return Image.fromarray((result * 255).astype(np.uint8))


# ── singleton ──────────────────────────────────────────────────────
ENGINE = Engine()
