"""PNG metadata: write generation params, read them back, parse foreign formats
(AUTO1111/Forge ``parameters`` text, SwarmUI JSON, ComfyUI workflow JSON)."""

from __future__ import annotations

import json
import re
import subprocess
from datetime import date
from math import gcd
from pathlib import Path

from PIL import Image

import model_hash
from diffucore import __version__ as _DIFFUCORE_VERSION

_ROOT = Path(__file__).resolve().parent.parent

# ── NSFW content rating (gallery blur) ─────────────────────────────
# Keyword rating of the prompt, tiered like Civitai's and checked most
# restrictive first. A trailing "-" marks a prefix stem ("masturbat-").
_RATING_TIERS: tuple = (
    ("XXX", ("guro", "snuff", "necrophil-", "zoophil-", "bestiality", "scat",
             "coprophag-", "gore", "lolita", "loli", "shota", "lolicon",
             "shotacon", "underage", "child porn", "rape", "raped")),
    ("X", ("nsfw", "18+", "explicit", "porn", "porno", "pornstar", "sex",
           "sexual", "sexuality", "intercourse", "penetrat-", "fuck",
           "fucking", "blowjob", "cunnilingus", "fellatio", "handjob",
           "masturbat-", "orgasm", "ejaculat-", "cum", "cumshot", "creampie",
           "pussy", "cock", "dick", "penis", "vagina", "vulva", "clitoris",
           "anal", "boobjob", "titfuck", "paizuri", "bukkake",
           "gangbang", "hentai", "ahegao", "incest", "bdsm", "domination",
           "erotica", "xxx", "x-rated", "hardcore")),
    ("R", ("nude", "nudity", "nudist", "topless", "bottomless", "nipple",
           "areola", "lingerie", "underwear", "panties", "thong", "cleavage",
           "sexy", "seduct-", "risque", "skimpy", "scantily", "sensual",
           "striptease", "burlesque", "naked", "booty", "ass",
           "spanking")),
)


def _rating_alt(word: str) -> str:
    """Regex alternative for one rating word. A trailing "-" makes a prefix stem;
    a word ending in punctuation ("18+") gets no trailing ``\\b``, which could
    never match there.
    """
    if word.endswith("-"):
        return rf"\b{re.escape(word[:-1])}\w*"
    tail = r"\b" if word[-1].isalnum() else ""
    return rf"\b{re.escape(word)}{tail}"


_RATING_RES: list = [
    (tier, re.compile("|".join(_rating_alt(w) for w in words), re.IGNORECASE))
    for tier, words in _RATING_TIERS
]


def prompt_rating(prompt: str) -> str:
    """Classify a prompt as ``"PG" | "PG13" | "R" | "X" | "XXX"``. Only the
    positive prompt counts."""
    text = prompt or ""
    # Callers may pass a whole parameters string; drop the negative prompt.
    text = text.split("\nNegative prompt: ", 1)[0]
    # Tags glue words with underscores (nsfw_art_style); split them so \b fires.
    text = re.sub(r"[_]", " ", text)
    for tier, res in _RATING_RES:
        if res.search(text):
            return tier
    if re.search(r"\b(?:adult|mature)\b", text, re.IGNORECASE):
        return "PG13"
    return "PG"


def prompt_is_nsfw(prompt: str) -> bool:
    """``True`` when :func:`prompt_rating` lands on R or above (blur-worthy)."""
    return prompt_rating(prompt) in ("R", "X", "XXX")


def _git_short(cwd: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd, stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return ""


_UI_VERSION = "0.3.1"
_UI_COMMIT = _git_short(_ROOT)
_DIFF_COMMIT = _git_short(_ROOT / "diffucore")

UI_ID = f"diffucore-ui+{_UI_VERSION}" + (f"+{_UI_COMMIT}" if _UI_COMMIT else "")
DIFF_ID = f"diffucore+{_DIFF_COMMIT}" if _DIFF_COMMIT else f"diffucore+{_DIFFUCORE_VERSION}"


def _quote(text) -> str:
    """Wrap a value in JSON double-quotes only when it would otherwise break the
    flat comma/colon parser (free-text prompts). Mirrors AUTO1111's ``quote()``."""
    text = str(text)
    if any(c in text for c in (",", "\n", '"')):
        return json.dumps(text, ensure_ascii=False)
    return text


def _unquote(text: str):
    """Inverse of :func:`_quote`: decode a JSON-quoted value, else return as-is."""
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    return text


def _ordinal(n: int) -> str:
    """``2`` -> ``"2nd"``. Matches the per-unit suffix ADetailer writes."""
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _detailer_fields(detail: dict) -> list[str]:
    """ADetailer-compatible ``Key: value`` pairs. ADetailer stores knobs per
    detection unit, so each model repeats the shared knobs under its own
    ``2nd``/``3rd`` suffix."""
    neg = detail.get("neg", "")
    fields: list[str] = []
    for i, m in enumerate(detail.get("models") or []):
        s = "" if i == 0 else f" {_ordinal(i + 1)}"
        fields.append(f"ADetailer model{s}: {_quote(m.get('model', ''))}")
        if m.get("prompt"):
            fields.append(f"ADetailer prompt{s}: {_quote(m['prompt'])}")
        if neg:
            fields.append(f"ADetailer negative prompt{s}: {_quote(neg)}")
        fields.append(f"ADetailer confidence{s}: {detail.get('confidence')}")
        fields.append(f"ADetailer dilate erode{s}: {detail.get('dilation')}")
        fields.append(f"ADetailer mask blur{s}: {detail.get('blur')}")
        fields.append(f"ADetailer denoising strength{s}: {detail.get('strength')}")
        fields.append(f"ADetailer inpaint only masked{s}: True")
        fields.append(f"ADetailer inpaint padding{s}: {detail.get('padding')}")
        fields.append(f"ADetailer mask only top k largest{s}: {detail.get('maxDet')}")
    return fields


def _upscale_fields(upscale: dict) -> list[str]:
    """Upscale-compatible ``Key: value`` pairs for the ``parameters`` line."""
    fields = [
        f"Upscale scale: {upscale.get('scale')}",
        f"Upscale tile: {upscale.get('tile')}",
        f"Upscale overlap: {upscale.get('overlap')}",
        f"Upscale denoise: {upscale.get('denoise')}",
        f"Upscale TeaCache: {upscale.get('teacache')}",
        f"Upscale base: {upscale.get('base')}",
    ]
    if upscale.get("prompt"):
        fields.append(f"Upscale prompt: {_quote(upscale['prompt'])}")
    return fields


def _companion_fields(engine) -> list[str]:
    return [f"{label}: {_quote(name)}" for label, name in getattr(engine, "loaded_companions", {}).items()]


def _skip_layers_text(layers) -> str:
    """MOSS-Image's uncond skip blocks as written to the parameters line:
    "22" or "22, 30", "none" for an empty list."""
    return ", ".join(str(int(i)) for i in layers) or "none"


def _window_text(window) -> str:
    """A σ window ``(lo, hi)`` as "lo-hi"."""
    return "{:g}-{:g}".format(*window)


_ONSET_SAMPLERS = ("cogent3_pump_onset", "secant_onset", "cogent3_pump_onset_reward", "secant_onset_reward")
_GATE_SAMPLERS = ("cogent", "cogent3", "cogent3_pump", "cogent3_pump_rate", "cogent3_pump_onset",
                  "cogent3_reward", "cogent3_pump_onset_reward", "cogent3_pump_rate_reward")


def _lowres_calibrated_runs(gen_kwargs: dict) -> bool:
    """Calibration only acts while the half-res band runs: the chip's, an onset sampler's own,
    or the one a reward pick forced."""
    return bool(gen_kwargs.get("lowres_calibrated")) and (
        gen_kwargs.get("lowres_sigma", 0.0) > 0 or gen_kwargs.get("sampler") in _ONSET_SAMPLERS
        or bool(gen_kwargs.get("reward")))


def format_metadata(gen_kwargs: dict, engine, detailer: dict | None = None,
                    upscale: dict | None = None, seed: int | None = None) -> str:
    """Build the AUTO1111-style ``parameters`` string for a finished generation.
    ``seed`` overrides ``engine.last_seed`` (a standalone upscale uses its own)."""
    prompt = gen_kwargs.get("prompt", "")
    neg = gen_kwargs.get("negative_prompt", "")
    model = model_hash.clean_model_name(engine.loaded_name or "unknown")
    # AutoV2 (full-file SHA256[:10]) is what Civitai matches resources on.
    # Read from the startup-scan cache; None until hashed.
    model_av2 = model_hash.get_autov2(
        model_hash.resolve_model_file(engine.loaded_name) if engine.loaded_name else None)
    lora_hashes = []
    for name, _w in _split_loras(prompt)[1] + _split_loras(neg)[1]:
        av2 = model_hash.get_autov2(model_hash.resolve_lora_file(name))
        if av2:
            lora_hashes.append(f"{name}: {av2}")
    fields = []
    if "steps" in gen_kwargs:
        fields.append(f"Steps: {gen_kwargs['steps']}")
    fields.append(f"Sampler: {gen_kwargs.get('sampler', 'euler')}")
    fields.append(f"Scheduler: {gen_kwargs.get('scheduler', 'karras')}")
    fields.append(f"CFG scale: {gen_kwargs.get('cfg_scale', 7.0)}")
    # Only present when the interval restricted CFG.
    if "cfg_interval_start" in gen_kwargs:
        fields.append(f"CFG interval: {gen_kwargs['cfg_interval_start']}-"
                      f"{gen_kwargs.get('cfg_interval_end', 1.0)}")
    if gen_kwargs.get("cfg_sigmas"):
        fields.append(f"CFG sigma: {_window_text(gen_kwargs['cfg_sigmas'])}")
    if (gen_kwargs.get("sampler") in _GATE_SAMPLERS and "gate_reduce" in gen_kwargs):
        fields.append(f"Gate reduce: {gen_kwargs['gate_reduce']}")
    fields.append(f"Seed: {engine.last_seed if seed is None else seed}")
    if "width" in gen_kwargs and "height" in gen_kwargs:
        fields.append(f"Size: {gen_kwargs['width']}x{gen_kwargs['height']}")
    if model_av2:
        fields.append(f"Model hash: {model_av2}")
    fields.append(f"Model: {model}")
    variant = getattr(engine, "loaded_variant", None)
    if variant:
        label = "Z Image" if getattr(engine, "loaded_family", None) == "z_image" else "Krea2"
        fields.append(f"{label} variant: {variant}")
    fields.extend(_companion_fields(engine))
    if "uncond_skip_layers" in gen_kwargs:
        fields.append(f"Uncond skip layers: {_quote(_skip_layers_text(gen_kwargs['uncond_skip_layers']))}")
    if "slg_layers" in gen_kwargs:
        fields.append(f"SLG layers: {_quote(_skip_layers_text(gen_kwargs['slg_layers']))}")
        fields.append(f"SLG scale: {gen_kwargs['slg_scale']}")
    if "slg_start" in gen_kwargs:
        fields.append(f"SLG start: {gen_kwargs['slg_start']}")
        fields.append(f"SLG stop: {gen_kwargs['slg_stop']}")
    if gen_kwargs.get("slg_sigmas"):
        fields.append(f"SLG sigma: {_window_text(gen_kwargs['slg_sigmas'])}")
    if gen_kwargs.get("lowres_sigma", 0.0) > 0:
        fields.append(f"Half-res layout: {gen_kwargs['lowres_sigma']:.2f}")
    if _lowres_calibrated_runs(gen_kwargs):
        fields.append("Half-res calibration: on")
    if gen_kwargs.get("fdg_low", 1.0) < 1.0:
        fields.append(f"Frequency guidance: {gen_kwargs['fdg_low']:.2f}")
    if gen_kwargs.get("forecast_ratio", 0.0) > 0:
        fields.append(f"Forecast steps: {gen_kwargs['forecast_ratio']:g}")
        fields.append(f"Forecast sigma: {gen_kwargs['forecast_sigma']:g}")
    if gen_kwargs.get("reward"):
        fields.append(f"Reward: {_quote(gen_kwargs['reward'])}")
    if gen_kwargs.get("rsi"):
        fields.append(f"RSI: {_quote(gen_kwargs['rsi'])}")
    if lora_hashes:
        # Forge always quotes this map, even with one entry, and Civitai expects it.
        fields.append(f"Lora hashes: {json.dumps(', '.join(lora_hashes), ensure_ascii=False)}")
    if "strength" in gen_kwargs:
        fields.append(f"Denoising strength: {gen_kwargs['strength']}")
    if gen_kwargs.get("reference_images"):
        fields.append(f"Edit references: {len(gen_kwargs['reference_images'])}")
    if gen_kwargs.get("reference_image") is not None:
        fields.append(f"Reference attention: {gen_kwargs.get('reference_placement', 'side')}")
    if "shift" in gen_kwargs:
        fields.append(f"Shift: {gen_kwargs['shift']}")
    if gen_kwargs.get("teacache_thresh", 0):
        calib = "" if gen_kwargs.get("teacache_use_coeffs", True) else " (raw)"
        fields.append(f"TeaCache: {gen_kwargs['teacache_thresh']}{calib}")
        # Always written, so a missing key marks an older image (taylor / drift).
        fields.append(f"TeaCache forecast: {gen_kwargs.get('teacache_forecast', 'hermite')}")
        fields.append(f"TeaCache rule: {gen_kwargs.get('teacache_rule', 'drift')}")
        if gen_kwargs.get("teacache_sigma_floor", 0.0) > 0:
            fields.append(f"TeaCache sigma floor: {gen_kwargs['teacache_sigma_floor']}")
        # Settings-level: recorded, never restored on load.
        if gen_kwargs.get("teacache_uncond_scale", 1.0) != 1.0:
            fields.append(f"TeaCache uncond scale: {gen_kwargs['teacache_uncond_scale']}")
    if gen_kwargs.get("deepcache_interval", 1) > 1:
        fields.append(f"DeepCache: {gen_kwargs['deepcache_interval']}")
    if detailer:
        fields.extend(_detailer_fields(detailer))
    if upscale:
        fields.extend(_upscale_fields(upscale))
    fields.append(f"diffucore-ui: {UI_ID}")
    fields.append(DIFF_ID)
    flags = engine.perf_flags_str
    if flags != "default":
        fields.append(f"Perf flags: {flags}")
    return f"{prompt}\nNegative prompt: {neg}\n{', '.join(fields)}"


def _aspect_ratio(w, h) -> str:
    """Reduced ``W:H`` string for SwarmUI's ``aspectratio`` (1024x1024 -> "1:1")."""
    w, h = int(w), int(h)
    g = gcd(w, h) or 1
    return f"{w // g}:{h // g}"


# Same pattern as engine.LORA_PROMPT_RE.
_LORA_TAG_RE = re.compile(r"<lora:([^:]+):([^>]+)>")


def _split_loras(text: str) -> tuple[str, list[tuple[str, str]]]:
    """``(text_without_tags, [(name, weight), …])`` from a prompt/negative string."""
    pairs: list[tuple[str, str]] = []
    def _grab(m):
        pairs.append((m.group(1).strip(), m.group(2).strip()))
        return ""
    return _LORA_TAG_RE.sub(_grab, text), pairs


def _extra_pairs_to_dict(fields: list[str]) -> dict:
    """Fold the ``"Key: value"`` lines the A1111 field builders emit into a
    ``snake_case -> value`` dict, matching :func:`parse_metadata`'s key
    normalisation so :func:`parse_swarmui_metadata` restores them identically."""
    out = {}
    for f in fields:
        key, _, val = f.partition(": ")
        out[key.strip().lower().replace(" ", "_")] = _unquote(val.strip())
    return out


def format_swarmui_metadata(gen_kwargs: dict, engine, detailer: dict | None = None,
                            upscale: dict | None = None, seed: int | None = None) -> str:
    """Build a SwarmUI-format ``parameters`` JSON blob. App-specific extras go in
    ``sui_extra_data`` under the A1111 reader's snake_case keys, so
    :func:`parse_swarmui_metadata` restores them losslessly."""
    loaded = engine.loaded_name or "unknown"
    # SwarmUI stores LoRAs structurally, not as inline <lora:…> tags.
    clean_prompt, prompt_loras = _split_loras(gen_kwargs.get("prompt", ""))
    clean_neg, neg_loras = _split_loras(gen_kwargs.get("negative_prompt", ""))
    lora_pairs = prompt_loras + neg_loras
    # SwarmUI's ``model`` param carries no extension; ``sui_models`` name keeps it.
    params: dict = {
        "prompt": clean_prompt.strip(),
        "negativeprompt": clean_neg.strip(),
        "model": model_hash.clean_model_name(loaded, strip_ext=True),
        "seed": engine.last_seed if seed is None else seed,
        "sampler": gen_kwargs.get("sampler", "euler"),
        "scheduler": gen_kwargs.get("scheduler", "karras"),
        "cfgscale": gen_kwargs.get("cfg_scale", 7.0),
    }
    if lora_pairs:
        # Comma-joined, index-aligned lists, not JSON arrays.
        params["loras"] = ",".join(
            model_hash.clean_model_name(n, strip_ext=True) for n, _ in lora_pairs)
        params["loraweights"] = ",".join(w for _, w in lora_pairs)
    if "steps" in gen_kwargs:
        params["steps"] = gen_kwargs["steps"]
    if "width" in gen_kwargs and "height" in gen_kwargs:
        params["width"] = gen_kwargs["width"]
        params["height"] = gen_kwargs["height"]
        params["aspectratio"] = _aspect_ratio(gen_kwargs["width"], gen_kwargs["height"])

    extra: dict = {"date": date.today().isoformat(), "diffucore_ui": UI_ID, "diffucore": DIFF_ID}
    variant = getattr(engine, "loaded_variant", None)
    if variant:
        key = "z_image_variant" if getattr(engine, "loaded_family", None) == "z_image" else "krea2_variant"
        extra[key] = variant
    extra.update(_extra_pairs_to_dict(_companion_fields(engine)))
    if "uncond_skip_layers" in gen_kwargs:
        extra["uncond_skip_layers"] = _skip_layers_text(gen_kwargs["uncond_skip_layers"])
    if "slg_layers" in gen_kwargs:
        extra["slg_layers"] = _skip_layers_text(gen_kwargs["slg_layers"])
        extra["slg_scale"] = gen_kwargs["slg_scale"]
    if "slg_start" in gen_kwargs:
        extra["slg_start"] = gen_kwargs["slg_start"]
        extra["slg_stop"] = gen_kwargs["slg_stop"]
    if gen_kwargs.get("slg_sigmas"):
        extra["slg_sigma"] = _window_text(gen_kwargs["slg_sigmas"])
    if gen_kwargs.get("lowres_sigma", 0.0) > 0:
        extra["lowres_sigma"] = round(gen_kwargs["lowres_sigma"], 2)
    if _lowres_calibrated_runs(gen_kwargs):
        extra["lowres_calibrated"] = True
    if gen_kwargs.get("fdg_low", 1.0) < 1.0:
        extra["fdg_low"] = round(gen_kwargs["fdg_low"], 2)
    if gen_kwargs.get("forecast_ratio", 0.0) > 0:
        extra["forecast_ratio"] = gen_kwargs["forecast_ratio"]
        extra["forecast_sigma"] = gen_kwargs["forecast_sigma"]
    if gen_kwargs.get("reward"):
        extra["reward"] = gen_kwargs["reward"]
    if gen_kwargs.get("rsi"):
        extra["rsi"] = gen_kwargs["rsi"]
    if "strength" in gen_kwargs:
        extra["denoising_strength"] = gen_kwargs["strength"]
    if gen_kwargs.get("reference_images"):
        extra["edit_references"] = len(gen_kwargs["reference_images"])
    if gen_kwargs.get("reference_image") is not None:
        extra["reference_attention"] = gen_kwargs.get("reference_placement", "side")
    if "shift" in gen_kwargs:
        extra["shift"] = gen_kwargs["shift"]
    if "cfg_interval_start" in gen_kwargs:
        extra["cfg_interval"] = (f"{gen_kwargs['cfg_interval_start']}-"
                                 f"{gen_kwargs.get('cfg_interval_end', 1.0)}")
    if gen_kwargs.get("cfg_sigmas"):
        extra["cfg_sigma"] = _window_text(gen_kwargs["cfg_sigmas"])
    if (gen_kwargs.get("sampler") in _GATE_SAMPLERS and "gate_reduce" in gen_kwargs):
        extra["gate_reduce"] = gen_kwargs["gate_reduce"]
    if gen_kwargs.get("teacache_thresh", 0):
        raw = "" if gen_kwargs.get("teacache_use_coeffs", True) else " (raw)"
        extra["teacache"] = f"{gen_kwargs['teacache_thresh']}{raw}"
        extra["teacache_forecast"] = gen_kwargs.get("teacache_forecast", "hermite")
        extra["teacache_rule"] = gen_kwargs.get("teacache_rule", "drift")
        if gen_kwargs.get("teacache_sigma_floor", 0.0) > 0:
            extra["teacache_sigma_floor"] = gen_kwargs["teacache_sigma_floor"]
        if gen_kwargs.get("teacache_uncond_scale", 1.0) != 1.0:
            extra["teacache_uncond_scale"] = gen_kwargs["teacache_uncond_scale"]
    if gen_kwargs.get("deepcache_interval", 1) > 1:
        extra["deepcache"] = gen_kwargs["deepcache_interval"]
    if detailer:
        extra.update(_extra_pairs_to_dict(_detailer_fields(detailer)))
    if upscale:
        extra.update(_extra_pairs_to_dict(_upscale_fields(upscale)))
    flags = engine.perf_flags_str
    if flags != "default":
        extra["perf_flags"] = flags

    # Hashes come from the startup-scan cache so saving never blocks; null until
    # the scan reaches that file.
    models = [{
        "name": model_hash.clean_model_name(loaded),
        "param": "model",
        "hash": model_hash.get_hash(model_hash.resolve_model_file(loaded)),
    }]
    for name, _ in lora_pairs:
        path = model_hash.resolve_lora_file(name)
        models.append({
            "name": path.name if path else name,
            "param": "loras",
            "hash": model_hash.get_hash(path),
        })
    blob = {"sui_image_params": params, "sui_extra_data": extra, "sui_models": models}
    return json.dumps(blob, ensure_ascii=False, indent=4)


def read_png_metadata(path: str) -> str:
    """Return the AUTO1111 ``parameters`` chunk of a PNG, or ``""``."""
    with Image.open(path) as img:
        return img.info.get("parameters", "")


# key: value, where value is JSON-quoted or a bare run up to the next comma.
_PARAM_RE = re.compile(r'\s*([\w \-/]+?):\s*("(?:\\.|[^"\\])*"|[^,]*)\s*(?:,|$)')


def parse_metadata(params_str: str) -> dict:
    """Parse an AUTO1111 / Forge ``parameters`` string into a flat dict.

    Keys are lowercased with spaces turned to underscores
    (``"CFG scale"`` -> ``"cfg_scale"``).
    """
    if not params_str:
        return {}
    # SwarmUI writes its JSON blob into the same chunk.
    if params_str.lstrip().startswith("{"):
        swarm = parse_swarmui_metadata(params_str)
        if swarm:
            return swarm
    result = {}
    neg_marker = "\nNegative prompt: "
    if neg_marker in params_str:
        prompt, rest = params_str.split(neg_marker, 1)
        result["prompt"] = prompt.strip()
        if "\n" in rest:
            neg, fields_str = rest.split("\n", 1)
            result["negative_prompt"] = neg.strip()
        else:
            result["negative_prompt"] = rest.strip()
            fields_str = ""
    else:
        lines = params_str.split("\n", 1)
        result["prompt"] = lines[0].strip()
        fields_str = lines[1] if len(lines) > 1 else ""
        result["negative_prompt"] = ""
    for m in _PARAM_RE.finditer(fields_str):
        key = m.group(1).strip().lower().replace(" ", "_")
        result[key] = _unquote(m.group(2).strip())
    return result


def parse_swarmui_metadata(json_str: str) -> dict:
    """Parse a SwarmUI ``parameters`` JSON blob into :func:`parse_metadata`'s
    flat dict shape. ``{}`` if it isn't SwarmUI JSON."""
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError:
        return {}
    params = data.get("sui_image_params") if isinstance(data, dict) else None
    if not isinstance(params, dict):
        return {}
    result = {
        "prompt": str(params.get("prompt", "")).strip(),
        "negative_prompt": str(params.get("negativeprompt", "")).strip(),
    }
    for src, dst in (("model", "model"), ("seed", "seed"), ("steps", "steps"),
                     ("cfgscale", "cfg_scale"), ("sampler", "sampler"),
                     ("scheduler", "scheduler")):
        if src in params:
            result[dst] = params[src]
    if "width" in params and "height" in params:
        result["size"] = f"{params['width']}x{params['height']}"
    # Rebuild <lora:name:weight> tags into the prompt, as an A1111 image has them.
    loras = [s for s in str(params.get("loras", "")).split(",") if s]
    if loras:
        weights = str(params.get("loraweights", "")).split(",")
        tags = "".join(
            f"<lora:{n}:{weights[i].strip() if i < len(weights) and weights[i].strip() else '1'}>"
            for i, n in enumerate(loras))
        result["prompt"] = f"{result['prompt']} {tags}".strip() if result["prompt"] else tags
    extra = data.get("sui_extra_data")
    if isinstance(extra, dict):
        for k, v in extra.items():
            result.setdefault(k, v)
    return result


def parse_comfyui_metadata(prompt_json: str) -> dict:
    """Parse a ComfyUI workflow (the ``prompt`` PNG chunk) into a flat dict."""
    try:
        data = json.loads(prompt_json)
    except json.JSONDecodeError:
        return {}
    result = {}
    for node in data.values():
        if not isinstance(node, dict):
            continue
        class_type = node.get("class_type", "")
        inputs = node.get("inputs", {})
        if class_type == "KSampler":
            for key in ("seed", "steps", "cfg"):
                if key in inputs:
                    result[key] = inputs[key]
            if "sampler_name" in inputs:
                result["sampler"] = inputs["sampler_name"]
            if "scheduler" in inputs:
                result["scheduler"] = inputs["scheduler"]
            if "denoise" in inputs:
                result["denoising_strength"] = inputs["denoise"]
        if class_type == "CLIPTextEncode":
            text = inputs.get("text", "")
            if text:
                if "prompt" not in result:
                    result["prompt"] = text
                else:
                    result["negative_prompt"] = text
        if class_type == "EmptyLatentImage":
            if "width" in inputs and "height" in inputs:
                result["size"] = f"{inputs['width']}x{inputs['height']}"
    return result


def extract_detailer(meta: dict) -> dict:
    """Rebuild the detailer settings from ADetailer keys; ``{}`` when none ran.
    Shared knobs and the negative are read from the first unit."""
    if "adetailer_model" not in meta:
        return {}
    models = []
    i = 0
    while True:
        suf = "" if i == 0 else f"_{_ordinal(i + 1)}"
        if f"adetailer_model{suf}" not in meta:
            break
        models.append({
            "model": meta[f"adetailer_model{suf}"],
            "prompt": meta.get(f"adetailer_prompt{suf}", ""),
        })
        i += 1
    det = {
        "enabled": True,
        "models": models,
        "neg": meta.get("adetailer_negative_prompt", ""),
    }
    for key, src, cast in (
        ("confidence", "adetailer_confidence", float),
        ("strength", "adetailer_denoising_strength", float),
        ("dilation", "adetailer_dilate_erode", int),
        ("padding", "adetailer_inpaint_padding", int),
        ("blur", "adetailer_mask_blur", int),
        ("maxDet", "adetailer_mask_only_top_k_largest", int),
    ):
        try:
            det[key] = cast(meta[src])
        except (KeyError, TypeError, ValueError):
            pass
    return det


def extract_upscale(meta: dict) -> dict:
    """Rebuild the upscaler settings from ``Upscale …`` keys; ``{}`` when none ran.
    ``base`` "Lanczos" maps back to the form's empty default."""
    if "upscale_scale" not in meta:
        return {}
    up = {"enabled": True}
    for key, src, cast in (
        ("scale", "upscale_scale", float),
        ("denoise", "upscale_denoise", float),
        ("tile", "upscale_tile", int),
        ("overlap", "upscale_overlap", int),
        ("teacache", "upscale_teacache", float),
    ):
        try:
            up[key] = cast(meta[src])
        except (KeyError, TypeError, ValueError):
            pass
    base = meta.get("upscale_base", "")
    up["base"] = "" if base == "Lanczos" else base
    up["prompt"] = meta.get("upscale_prompt", "")
    return up


def workspace_fields(meta: dict) -> dict:
    """Typed workspace form values for the keys present and parseable in ``meta``."""
    out: dict = {}
    if meta.get("prompt"):
        out["prompt"] = meta["prompt"]
    if "negative_prompt" in meta:
        out["neg"] = meta["negative_prompt"]
    try:
        steps = int(meta.get("steps", 0))
        if steps:
            out["steps"] = steps
    except (TypeError, ValueError):
        pass
    try:
        cfg = float(meta.get("cfg_scale", 0))
        if cfg:
            out["cfg"] = cfg
    except (TypeError, ValueError):
        pass
    if meta.get("sampler"):
        out["sampler"] = meta["sampler"]
    if meta.get("scheduler"):
        out["scheduler"] = meta["scheduler"]
    try:
        out["seed"] = int(meta["seed"])
    except (TypeError, ValueError, KeyError):
        pass
    try:
        out["shift"] = float(meta["shift"])
    except (TypeError, ValueError, KeyError):
        pass
    try:
        out["strength"] = float(meta["denoising_strength"])
    except (TypeError, ValueError, KeyError):
        pass
    # Only written when TeaCache ran; absence leaves the form's toggle alone.
    tc = meta.get("teacache")
    if tc is not None:
        raw = str(tc).strip()
        try:
            thresh = float(raw.split()[0])
        except (ValueError, IndexError):
            thresh = 0.0
        if thresh > 0:
            out["teacacheOn"] = True
            out["teacache"] = thresh
            out["teacacheCalibrated"] = not raw.endswith("(raw)")
            # Absent on pre-HiCache images, which used taylor.
            fc = str(meta.get("teacache_forecast", "taylor")).strip()
            out["teacacheForecast"] = fc if fc in ("hermite", "taylor") else "hermite"
            # Absent on pre-EasyCache images, which all used the drift rule.
            rl = str(meta.get("teacache_rule", "drift")).strip()
            out["teacacheRule"] = rl if rl in ("drift", "easy") else "drift"
            # Absent when off, and on every image from before the floor existed.
            try:
                out["teacacheFloor"] = min(max(float(meta.get("teacache_sigma_floor", 0.0)), 0.0), 1.0)
            except (TypeError, ValueError):
                out["teacacheFloor"] = 0.0
    dc = meta.get("deepcache")
    if dc is not None:
        try:
            interval = int(str(dc).strip())
        except (TypeError, ValueError):
            interval = 1
        if interval > 1:
            out["deepcacheOn"] = True
            out["deepcache"] = interval
    size_str = meta.get("size", "")
    if "x" in size_str:
        try:
            w_str, h_str = size_str.split("x")[:2]
            w, h = int(w_str), int(h_str)
            if 256 <= w <= 2048 and 256 <= h <= 2048:
                out["width"], out["height"] = w, h
        except ValueError:
            pass
    skip = meta.get("uncond_skip_layers")
    if skip is not None:
        ids = [t.strip() for t in str(skip).split(",") if t.strip() and t.strip() != "none"]
        if all(t.isdigit() for t in ids):
            out["uncondSkip"] = ", ".join(ids)
    # Missing SLG keys mean it was off, so restoring an image reproduces it.
    out["slgScale"] = float(meta.get("slg_scale", 0.0))
    out["slgStart"] = float(meta.get("slg_start", 0.0))
    out["slgStop"] = float(meta.get("slg_stop", 1.0))
    lo, dash, hi = str(meta.get("slg_sigma", "")).partition("-")
    out["slgUnit"] = "sigma" if dash else "steps"
    if dash:
        out["slgSigmaLo"], out["slgSigmaHi"] = float(lo), float(hi)
    if "slg_layers" in meta:
        out["slgLayers"] = str(meta["slg_layers"])
    # Absent means off; the A1111 key is the text label, SwarmUI's the extra field.
    try:
        lowres = float(meta.get("half-res_layout", meta.get("lowres_sigma", 0.0)))
    except (TypeError, ValueError):
        lowres = 0.0
    out["lowresOn"] = lowres > 0
    if lowres > 0:
        out["lowresSigma"] = min(lowres, 1.0)
    # The A1111 key is the text label ("on"), SwarmUI's the extra field.
    cal = meta.get("half-res_calibration", meta.get("lowres_calibrated", False))
    out["lowresCal"] = str(cal).strip().lower() in ("on", "true", "1")
    try:
        fdg = float(meta.get("frequency_guidance", meta.get("fdg_low", 1.0)))
    except (TypeError, ValueError):
        fdg = 1.0
    out["fdgOn"] = fdg < 1.0
    if fdg < 1.0:
        out["fdgLow"] = max(fdg, 0.0)
    try:
        fc = float(meta.get("forecast_steps", meta.get("forecast_ratio", 0.0)))
        fc_sigma = float(meta.get("forecast_sigma", 0.75))
    except (TypeError, ValueError):
        fc, fc_sigma = 0.0, 0.75
    out["forecastOn"] = fc > 0
    if fc > 0:
        out["forecastRatio"] = min(fc, 0.99)
        out["forecastSigma"] = min(max(fc_sigma, 0.05), 1.0)
    # The reward note lists the penalized negative tags only when the penalty ran.
    out["rewardNeg"] = "avoid=" in str(meta.get("reward", ""))
    # ... and "read=" only when the fast read ran.
    out["rewardFast"] = "read=" in str(meta.get("reward", ""))
    detailer = extract_detailer(meta)
    if detailer:
        out["detailer"] = detailer
    upscale = extract_upscale(meta)
    if upscale:
        out["upscale"] = upscale
    return out


def run_settings(meta: dict) -> list[dict]:
    """What the run list compares between images: ``{label, value}`` under the UI's own
    labels, the same for both metadata formats. ``sub`` marks a detail of another entry,
    comparable only when both images have it; ``set`` holds the Settings values behind an
    entry the form doesn't own. A standalone upscale or detailer pass has no Size."""
    if not meta:
        return []
    f = workspace_fields(meta)
    full = "size" in meta
    out: list[dict] = []

    def add(label, value, **extra):
        try:
            value = f"{float(value):g}"
        except (TypeError, ValueError):
            value = str(value).strip()
        if value:
            out.append({"label": label, "value": value, **extra})

    def window(start, stop, by_sigma):
        return f"σ {start:g} to {stop:g}" if by_sigma else f"{start:g} to {stop:g} of steps"

    if meta.get("model"):
        add("Model", model_hash.clean_model_name(str(meta["model"]), strip_ext=True))
    for label, key in (("VAE", "vae"), ("Text encoder", "text_encoder"), ("CLIP-L", "clip-l")):
        # Images from before these were recorded have none, which is not a change.
        add(label, model_hash.clean_model_name(str(meta.get(key, "")), strip_ext=True), sub=True)
    for label, key in (("Sampler", "sampler"), ("Scheduler", "scheduler"), ("Steps", "steps"),
                       ("CFG scale", "cfg_scale"), ("Shift", "shift"), ("Size", "size"),
                       ("Denoising strength", "denoising_strength"),
                       ("Reference image", "reference_attention"),
                       ("Reference images", "edit_references")):
        add(label, meta.get(key, ""))
    if full:
        by_sigma = "cfg_sigma" in meta
        lo, _, hi = str(meta.get("cfg_sigma") or meta.get("cfg_interval") or "0-1").rpartition("-")
        lo, hi = float(lo), float(hi)
        if by_sigma:
            add("CFG window", window(hi, lo, True), set={
                "cfg_interval_unit": "sigma", "cfg_sigma_lo": lo, "cfg_sigma_hi": hi})
        else:
            add("CFG window", "all steps" if (lo, hi) == (0.0, 1.0) else window(lo, hi, False), set={
                "cfg_interval_unit": "steps", "cfg_interval_start": lo, "cfg_interval_end": hi})
    add("Cogent gate", meta.get("gate_reduce", ""), sub=True)

    slg = f["slgScale"] > 0 and bool(f.get("slgLayers"))
    if slg:
        add("SLG scale", f["slgScale"])
        add("SLG blocks", f["slgLayers"], sub=True)
    if f.get("uncondSkip"):
        add("Uncond skip blocks", f["uncondSkip"])
    if slg or f.get("uncondSkip"):
        by_sigma = f["slgUnit"] == "sigma"
        add("Skip window", window(f["slgSigmaHi"], f["slgSigmaLo"], True) if by_sigma
            else window(f["slgStart"], f["slgStop"], False), sub=True)
    if f["fdgOn"]:
        add("Frequency guidance", f"coarse CFG × {f['fdgLow']:g}")
    if "reward" in meta:
        add("Avoid negative tags", "on" if f["rewardNeg"] else "off", sub=True)
        add("Fast reward read", "on" if f["rewardFast"] else "off", sub=True)
    if f["lowresOn"]:
        add("Half-res layout steps", f"until σ {f['lowresSigma']:g}")
    if f["lowresCal"]:
        add("Calibrated half-res", "on")
    if f.get("teacacheOn"):
        add("TeaCache", f["teacache"])
        add("Never skip below σ", f["teacacheFloor"], sub=True)
        add("Decision rule", f["teacacheRule"], sub=True)
        if f["teacacheRule"] == "drift":
            add("Calibrated coefficients", "on" if f["teacacheCalibrated"] else "off", sub=True)
        add("Forecast basis", f["teacacheForecast"], sub=True)
        add("Uncond threshold scale", meta.get("teacache_uncond_scale", 1), sub=True)
    if f.get("deepcacheOn"):
        add("DeepCache interval", f["deepcache"])
    if f["forecastOn"]:
        add("EWMA forecasting", f"{f['forecastRatio']:g} of steps below σ {f['forecastSigma']:g}")

    det = f.get("detailer")
    if det:
        add("Detailer", ", ".join(m["model"] for m in det["models"]))
        for label, key in (("confidence", "confidence"), ("strength", "strength"), ("padding", "padding"),
                           ("mask blur", "blur"), ("dilation", "dilation"), ("max found", "maxDet"),
                           ("negative", "neg")):
            add(f"Detailer {label}", det.get(key, ""), sub=True)
        add("Detailer prompt", " / ".join(m["prompt"] for m in det["models"] if m["prompt"]), sub=True)
    up = f.get("upscale")
    if up:
        add("Upscaler", f"{up.get('scale', 0):g}×")
        add("Upscaler base", up["base"] or "Lanczos", sub=True)
        for label, key in (("denoise", "denoise"), ("tile size", "tile"), ("overlap", "overlap"),
                           ("TeaCache", "teacache"), ("prompt", "prompt")):
            add(f"Upscaler {label}", up.get(key, ""), sub=True)

    prompt, loras = _split_loras(f.get("prompt", ""))
    neg, neg_loras = _split_loras(f.get("neg", ""))
    add("LoRA", ", ".join(f"{name} {weight}" for name, weight in loras + neg_loras))
    add("Prompt", prompt)
    add("Negative prompt", neg)
    return out
