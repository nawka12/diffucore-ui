"""Tests for the base-image cache (a re-run that only changes the post-gen
passes skips re-sampling) and the standalone detailer endpoint, against a stub
engine."""

from __future__ import annotations

import base64
import io

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from engine import Engine, T2ISample
import server


# ── stub engine ─────────────────────────────────────────────────────

class _StubEngine:
    """Minimal stand-in for ``engine.ENGINE``: counts base generations."""

    def __init__(self):
        self.loaded_name = "stub.safetensors"
        self.loaded_family = "anima"
        self.can_inpaint = True
        self.weights_epoch = 0
        self.last_seed = -1
        self.gen_calls = 0
        self.upscale_calls = 0
        self.detail_calls = 0
        self.applied = []

    # Real parser: the LoRA tags it strips must be keyed separately.
    parse_lora_prompt = staticmethod(Engine.parse_lora_prompt)

    def apply_temp_loras(self, loras):
        self.applied = list(loras)
        return "loras"

    def clear_temp_loras(self):
        self.applied = []

    def _make(self, tint):
        return Image.new("RGB", (64, 64), tint)

    def generate_t2i(self, **kwargs):
        self.gen_calls += 1
        seed = kwargs["seed"]
        self.last_seed = 4242 if seed == -1 else seed
        return self._make((self.gen_calls, 0, 0)), f"gen#{self.gen_calls}"

    generate_i2i = generate_inpaint = generate_t2i

    def upscale(self, image, **kwargs):
        self.upscale_calls += 1
        self.upscale_kwargs = kwargs
        return image.resize((128, 128)), "upscaled"

    def detail(self, image, **kwargs):
        self.detail_calls += 1
        self.detail_kwargs = kwargs
        return image.copy(), "Detailer: 1 region"


@pytest.fixture
def stub(monkeypatch):
    eng = _StubEngine()
    monkeypatch.setattr(server, "ENGINE", eng)
    monkeypatch.setattr(server, "_save_output",
                        lambda *a, **k: server.OUTPUTS_DIR / "stub.png")
    server._BASE_CACHE.clear()
    yield eng
    server._BASE_CACHE.clear()


def _run(**overrides):
    p = server.GeneratePayload(**overrides)
    return server._run_generation(p, lambda *a: None, None)


# ── the cache ───────────────────────────────────────────────────────

def test_post_pass_toggle_reuses_the_base(stub):
    _run(prompt="a cat", seed=7)
    assert stub.gen_calls == 1

    _run(prompt="a cat", seed=7, upscale_enabled=True, upscale_scale=2.0)
    assert stub.gen_calls == 1, "the base was re-sampled"
    assert stub.upscale_calls == 1


def test_retuning_a_post_pass_keeps_reusing(stub):
    """The saving is in the tweak loop, not the single toggle."""
    _run(prompt="a cat", seed=7)
    for strength in (0.3, 0.5, 0.7):
        _run(prompt="a cat", seed=7, detail_enabled=True,
             detail_models=[{"model": "face.pt", "prompt": ""}],
             detail_strength=strength)
    assert stub.gen_calls == 1
    assert stub.detail_calls == 3


@pytest.mark.parametrize("field,value", [
    ("prompt", "a dog"),
    ("neg", "blurry"),
    ("steps", 30),
    ("cfg", 7.5),
    ("width", 512),
    ("height", 512),
    ("sampler", "euler"),
    ("scheduler", "beta"),
    ("shift", 4.0),
    ("teacache", 0.2),
    ("seed", 8),
])
def test_changing_the_base_re_samples(stub, field, value):
    base = dict(prompt="a cat", seed=7)
    _run(**base)
    _run(**{**base, field: value})
    assert stub.gen_calls == 2, f"{field} must invalidate the base"


@pytest.mark.parametrize("family, calls", [("sdxl", 2), ("anima", 1)])
def test_deepcache_re_samples_only_on_a_unet(stub, family, calls):
    stub.loaded_family = family
    _run(prompt="a cat", seed=7)
    _run(prompt="a cat", seed=7, deepcache=2)
    assert stub.gen_calls == calls


def test_random_seed_never_reuses(stub):
    """seed == -1 is a request for a *new* image."""
    _run(prompt="a cat", seed=-1)
    _run(prompt="a cat", seed=-1)
    assert stub.gen_calls == 2


def test_random_seed_stores_under_the_seed_it_resolved(stub):
    """Recycling a random run's seed then hits."""
    r = _run(prompt="a cat", seed=-1)
    assert r["seed"] == 4242
    _run(prompt="a cat", seed=4242, upscale_enabled=True)
    assert stub.gen_calls == 1


def test_weights_change_invalidates(stub):
    """A model swap or a LoRA change bumps the epoch; the old base is dead."""
    _run(prompt="a cat", seed=7)
    stub.weights_epoch += 1
    _run(prompt="a cat", seed=7)
    assert stub.gen_calls == 2


def test_a_whole_batch_is_reused(stub):
    """A batch is one job per seed; re-running it with a post pass keeps every base."""
    for extra in ({}, dict(upscale_enabled=True)):
        for seed in range(7, 11):
            _run(prompt="a cat", seed=seed, **extra)
    assert stub.gen_calls == 4


def test_the_cache_drops_its_oldest_entries_over_the_byte_limit(stub, monkeypatch):
    monkeypatch.setattr(server, "CACHE_MAX_BYTES", 2 * 64 * 64 * 4)
    for prompt in ("a cat", "a dog", "a cat", "a bird"):   # the cat is used again before the bird
        _run(prompt=prompt, seed=7)
    assert stub.gen_calls == 3 and len(server._BASE_CACHE) == 2
    _run(prompt="a cat", seed=7)
    assert stub.gen_calls == 3
    _run(prompt="a dog", seed=7)
    assert stub.gen_calls == 4


# ── a VAE swap ──────────────────────────────────────────────────────

def _swap_vae(stub, redecode):
    stub.vae_epoch = getattr(stub, "vae_epoch", 0) + 1
    stub.redecoded = []
    stub.redecode = lambda sample: (stub.redecoded.append(sample), redecode)[1]


def _sample():
    return T2ISample(torch.zeros(1, 16, 8, 8))


def test_a_vae_swap_decodes_the_same_latent(stub, monkeypatch):
    stub.last_sample = sample = _sample()
    _run(prompt="a cat", seed=7)
    _swap_vae(stub, (Image.new("RGB", (64, 64), (0, 0, 99)), "untiled"))
    saved = []
    monkeypatch.setattr(server, "_save_output", lambda image, *a, **k: (saved.append(image), server.OUTPUTS_DIR / "stub.png")[1])
    r = _run(prompt="a cat", seed=7)
    assert stub.gen_calls == 1 and stub.redecoded == [sample]
    assert saved[0].getpixel((0, 0)) == (0, 0, 99)
    assert r["seed"] == 7 and "reused: latent" in r["info"]
    r = _run(prompt="a cat", seed=7)            # the new decode is cached too
    assert stub.redecoded == [sample] and "reused: base image" in r["info"]


@pytest.mark.parametrize("sample", [None, _sample])
def test_a_vae_swap_samples_again_when_the_latent_depends_on_the_vae(stub, sample):
    """No stored latent (img2img, a reference), or a reward pick the new VAE changes."""
    stub.last_sample = sample and sample()
    _run(prompt="a cat", seed=7)
    _swap_vae(stub, None)
    r = _run(prompt="a cat", seed=7)
    assert stub.gen_calls == 2 and "reused" not in r["info"]


_CHAIN = dict(seed=5, upscale_enabled=True, detail_enabled=True,
              detail_models=[{"model": "face.pt"}, {"model": "hand.pt"}])


@pytest.mark.parametrize("change, ran, reused", [
    (dict(), (0, 0), "base image, upscale, face.pt, hand.pt"),
    (dict(detail_models=[{"model": "face.pt"}, {"model": "hand.pt", "prompt": "hands"}]), (0, 1),
     "base image, upscale, face.pt"),
    (dict(detail_models=[{"model": "face.pt"}]), (0, 0), "base image, upscale, face.pt"),
    (dict(detail_strength=0.55), (0, 2), "base image, upscale"),
    (dict(upscale_denoise=0.44), (1, 2), "base image"),
    (dict(seed=6), (1, 2), None),
])
def test_a_re_run_starts_at_the_first_changed_pass(stub, change, ran, reused):
    # Each pass draws its own mark, so a pass that got another image is told apart.
    def mark(fn):
        def run(image, **kw):
            image, note = fn(image, **kw)
            image.putpixel((stub.upscale_calls + stub.detail_calls, 0), (9, 9, 9))
            return image, note
        return run
    stub.upscale, stub.detail = mark(stub.upscale), mark(stub.detail)
    _run(**_CHAIN)
    before = stub.upscale_calls, stub.detail_calls
    out = _run(**_CHAIN | change)
    assert (stub.upscale_calls - before[0], stub.detail_calls - before[1]) == ran
    assert out["info"].partition("reused: ")[2].partition("  |")[0] == (reused or "")


def test_a_failed_pass_runs_again(stub):
    good = stub.upscale
    def broken(image, **kw):
        raise RuntimeError("out of memory")
    stub.upscale = broken
    assert "UPSCALE FAILED" in _run(upscale_enabled=True)["info"]
    stub.upscale = good
    assert "FAILED" not in _run(upscale_enabled=True)["info"] and stub.upscale_calls == 1


@pytest.mark.parametrize("epoch", ["weights_epoch", "vae_epoch"])
def test_a_post_pass_is_not_reused_on_another_model(stub, epoch):
    image = stub._make((1, 2, 3))
    for _ in range(2):
        server._post_pass("upscale", stub.upscale, image, [], [], scale=2.0)
    assert stub.upscale_calls == 1
    setattr(stub, epoch, getattr(stub, epoch, 0) + 1)
    server._post_pass("upscale", stub.upscale, image, [], [], scale=2.0)
    assert stub.upscale_calls == 2


def test_reuse_does_not_hand_out_the_cached_object(stub):
    """A ``post_generate`` extension may draw on its image, so the cache must
    never hand out the entry it holds."""
    _run(prompt="a cat", seed=7)
    held = next(iter(server._BASE_CACHE.values()))[0]
    _run(prompt="a cat", seed=7, upscale_enabled=True)
    still = next(iter(server._BASE_CACHE.values()))[0]
    assert still is held
    assert still.size == (64, 64), "the upscale leaked into the cached base"


def test_reused_run_reports_the_locked_seed(stub):
    """``last_seed`` is stale on a hit, so the seed comes from the payload."""
    _run(prompt="a cat", seed=7)
    stub.last_seed = 999           # another device generated in between
    r = _run(prompt="a cat", seed=7, upscale_enabled=True)
    assert r["seed"] == 7


def test_i2i_source_is_part_of_the_key(stub):
    def b64(color):
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), color).save(buf, "PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    _run(mode="i2i", prompt="a cat", seed=7, input_image=b64((10, 10, 10)))
    _run(mode="i2i", prompt="a cat", seed=7, input_image=b64((10, 10, 10)))
    assert stub.gen_calls == 1, "the same source image should reuse"
    _run(mode="i2i", prompt="a cat", seed=7, input_image=b64((200, 10, 10)))
    assert stub.gen_calls == 2, "a different source image must re-sample"


def test_settings_panel_knob_invalidates(stub, monkeypatch):
    """Settings knobs change the base; the key is built from the engine's
    actual kwargs, so they're covered without being listed."""
    monkeypatch.setitem(server.SETTINGS, "gate_reduce", "all")
    _run(prompt="a cat", seed=7, sampler="cogent")
    monkeypatch.setitem(server.SETTINGS, "gate_reduce", "per_channel")
    _run(prompt="a cat", seed=7, sampler="cogent")
    assert stub.gen_calls == 2


# ── fingerprint ─────────────────────────────────────────────────────

_POST_PASSES = dict(upscale_enabled=True, upscale_scale=2.0, detail_enabled=True,
                    detail_models=[{"model": "face.pt", "prompt": ""}])


def test_post_passes_get_the_settings_panel_knobs(stub, monkeypatch):
    """The refine passes sample with the same panel knobs as the base."""
    monkeypatch.setitem(server.SETTINGS, "eta_max", 0.4)
    monkeypatch.setitem(server.SETTINGS, "cfg_interval_start", 0.1)
    monkeypatch.setitem(server.SETTINGS, "cfg_interval_end", 0.75)
    monkeypatch.setitem(server.SETTINGS, "gate_reduce", "per_channel")
    _run(prompt="a cat", seed=7, sampler="cogent3_pump", **_POST_PASSES)
    for kw in (stub.upscale_kwargs, stub.detail_kwargs):
        assert kw["eta_max"] == 0.4
        assert (kw["cfg_interval_start"], kw["cfg_interval_end"]) == (0.1, 0.75)
        assert kw["gate_reduce"] == "per_channel"


def test_post_passes_use_the_resolved_seed(stub):
    """With seed -1 the passes must use the seed the PNG records."""
    _run(prompt="a cat", seed=-1, **_POST_PASSES)
    assert stub.upscale_kwargs["seed"] == 4242
    assert stub.detail_kwargs["seed"] == 4242


def test_fingerprint_ignores_the_callbacks(stub):
    a = server._base_fingerprint(
        {"prompt": "x", "seed": 1, "progress_callback": lambda *a: None}, "t2i", [])
    b = server._base_fingerprint(
        {"prompt": "x", "seed": 1, "progress_callback": print,
         "preview_callback": print}, "t2i", [])
    assert a == b


def test_fingerprint_separates_modes(stub):
    kw = {"prompt": "x", "seed": 1}
    assert (server._base_fingerprint(kw, "t2i", [])
            != server._base_fingerprint(kw, "i2i", []))


def test_fingerprint_keys_the_lora_set(stub):
    """The engine gets the stripped prompt, so LoRA tags are keyed separately."""
    kw = {"prompt": "x", "seed": 1}
    assert (server._base_fingerprint(kw, "t2i", [("a", 1.0)])
            != server._base_fingerprint(kw, "t2i", [("b", 1.0)]))
    assert (server._base_fingerprint(kw, "t2i", [("a", 1.0)])
            != server._base_fingerprint(kw, "t2i", [("a", 0.5)]))
    assert (server._base_fingerprint(kw, "t2i", [("a", 1.0), ("b", 0.5)])
            == server._base_fingerprint(kw, "t2i", [("b", 0.5), ("a", 1.0)]))


# ── LoRA prompts ────────────────────────────────────────────────────

def test_lora_prompt_still_reuses(stub):
    """Temp LoRA churn must not bump the epoch, or LoRA prompts never hit."""
    prompt = "a cat <lora:style:0.8>"
    _run(prompt=prompt, seed=7)
    _run(prompt=prompt, seed=7, upscale_enabled=True)
    assert stub.gen_calls == 1


def test_changing_only_the_lora_re_samples(stub):
    _run(prompt="a cat <lora:style:0.8>", seed=7)
    _run(prompt="a cat <lora:other:0.8>", seed=7)
    assert stub.gen_calls == 2
    _run(prompt="a cat <lora:other:0.4>", seed=7)
    assert stub.gen_calls == 3


# ── the engine contract the cache key rests on ──────────────────────

class _FakeLoaded:
    """Enough of a ``LoadedModel`` for the cond-cache helpers and ``_unload``."""
    def __init__(self):
        self.model = type("Bundle", (), {})()
        self.applied_loras = []


def _engine_with_fake_model():
    eng = Engine()
    eng._loaded = _FakeLoaded()
    return eng


def test_temp_lora_cycle_does_not_move_the_epoch():
    """Temp LoRAs bracket every LoRA generation; moving the epoch would make
    the base cache miss on every tagged prompt."""
    eng = _engine_with_fake_model()
    before = eng.weights_epoch
    eng._invalidate_cond_cache()
    eng._invalidate_cond_cache()
    assert eng.weights_epoch == before


def test_load_and_unload_move_the_epoch():
    eng = _engine_with_fake_model()
    before = eng.weights_epoch
    eng._attach_cond_cache()             # every load/restore ends in this
    assert eng.weights_epoch == before + 1
    eng._unload()
    assert eng.weights_epoch == before + 2


# ── prompt-tag LoRAs stay fused across repeats ──────────────────────

@pytest.fixture
def lora_engine(monkeypatch, tmp_path):
    """A real Engine over a fake bundle; counts fuses and unfuses."""
    import engine as engine_mod
    from types import SimpleNamespace
    from diffucore.runtime import ConditioningCache

    calls = {"fuse": 0, "clear": 0}
    files = {}

    def fake_lora_path(name):
        if name not in files:
            files[name] = tmp_path / f"{name}.safetensors"
            files[name].touch()
        return files[name]

    def fake_apply(bundle, path, multiplier=1.0):
        calls["fuse"] += 1
        return SimpleNamespace(applied=3, remapped=False)

    def fake_clear(bundle):
        calls["clear"] += 1

    monkeypatch.setattr(engine_mod, "lora_path", fake_lora_path)
    monkeypatch.setattr(engine_mod, "apply_lora", fake_apply)
    monkeypatch.setattr(engine_mod, "clear_bundle_loras", fake_clear)
    eng = Engine()
    eng._loaded = engine_mod.LoadedModel(
        name="m", family="anima", model=SimpleNamespace(cond_cache=ConditioningCache()),
        native_res=1024)
    eng.calls, eng.files = calls, files
    return eng


def test_repeating_a_tag_set_skips_the_refuse(lora_engine):
    """A batch or re-roll with the same tags must not pay the 3-5 s fuse and
    the unfuse again, and keeps the conditioning cache."""
    eng = lora_engine
    msg = eng.apply_temp_loras([("style", 0.8)])
    eng._loaded.model.cond_cache.put(("p", "n"), {})
    assert eng.apply_temp_loras([("style", 0.8)]) == msg
    assert eng.calls["fuse"] == 1
    assert eng._loaded.model.cond_cache.get(("p", "n")) is not None
    assert eng.applied_loras == ["style"]


@pytest.mark.parametrize("second", [[("style", 0.5)], [("other", 0.8)],
                                    [("style", 0.8), ("other", 0.8)]])
def test_a_different_tag_set_refuses(lora_engine, second):
    eng = lora_engine
    eng.apply_temp_loras([("style", 0.8)])
    eng._loaded.model.cond_cache.put(("p", "n"), {})
    eng.apply_temp_loras(second)
    assert eng.calls["fuse"] == 1 + len(second)
    assert eng._loaded.model.cond_cache.get(("p", "n")) is None


def test_an_overwritten_lora_file_refuses(lora_engine):
    import os
    eng = lora_engine
    eng.apply_temp_loras([("style", 0.8)])
    st = eng.files["style"].stat()
    os.utime(eng.files["style"], ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    eng.apply_temp_loras([("style", 0.8)])
    assert eng.calls["fuse"] == 2


def test_clear_is_a_no_op_with_nothing_fused(lora_engine):
    """Untagged runs call clear every time; with nothing fused it must not
    restore weights or drop the conditioning cache."""
    eng = lora_engine
    eng._loaded.model.cond_cache.put(("p", "n"), {})
    eng.clear_temp_loras()
    assert eng.calls["clear"] == 0
    assert eng._loaded.model.cond_cache.get(("p", "n")) is not None
    eng.apply_temp_loras([("style", 0.8)])
    eng.clear_temp_loras()
    eng.clear_temp_loras()
    assert eng.applied_loras == []
    assert eng.calls["clear"] == 2           # apply's reset + one real clear
    eng.apply_temp_loras([("style", 0.8)])
    assert eng.calls["fuse"] == 2            # cleared, so the next run re-fuses


def test_a_failed_fuse_is_cleared_next_time(lora_engine, monkeypatch):
    """A fuse that raises midway leaves partial deltas, so the recorded set
    must not claim the weights are clean."""
    import engine as engine_mod
    eng = lora_engine
    monkeypatch.setattr(engine_mod, "apply_lora",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bad file")))
    with pytest.raises(RuntimeError):
        eng.apply_temp_loras([("style", 0.8)])
    before = eng.calls["clear"]
    eng.clear_temp_loras()
    assert eng.calls["clear"] == before + 1


def test_untagged_run_drops_the_previous_tags(stub):
    _run(prompt="a cat <lora:style:0.8>", seed=7)
    assert stub.applied == [("style", 0.8)]
    _run(prompt="a cat", seed=7)
    assert stub.applied == []


@pytest.mark.parametrize("kind,drops", [
    ("generate", False), ("xyz", False), ("tag", False),
    ("load", False), ("upscale", True), ("detail", True), ("calibrate", True),
    ("ext:manual-detailer", True),
])
def test_jobs_that_sample_plain_weights_drop_tag_loras(stub, kind, drops):
    stub.applied = [("style", 0.8)]
    server._drop_tag_loras_for(server.Job(kind, "t", lambda j: {}))
    assert (stub.applied == []) is drops


# ── standalone detailer ─────────────────────────────────────────────

def test_detail_route_rejects_an_empty_model_stack():
    """An empty detector pick fails fast instead of occupying the worker."""
    with TestClient(server.app) as c:
        r = c.post("/api/detail", json={"input_image": "", "models": []})
        assert r.status_code == 400
        r = c.post("/api/detail", json={"input_image": "",
                                        "models": [{"model": "(none)"}]})
        assert r.status_code == 400


def test_detail_payload_bounds():
    with pytest.raises(ValidationError):
        server.DetailPayload(strength=2.0)
    with pytest.raises(ValidationError):
        server.DetailPayload(steps=0)
    assert server.DetailPayload(models=[{"model": "face.pt"}]).confidence == 0.3


# ── EWMA forecast reaches the post passes ───────────────────────────

_FORECAST = dict(forecast_ratio=0.3, forecast_sigma=0.6)


def _forecast_of(kwargs):
    return kwargs.get("forecast_ratio"), kwargs.get("forecast_sigma")


@pytest.mark.parametrize("family", ["sdxl", "anima"])
def test_post_passes_get_the_forecast_when_on(stub, family):
    stub.loaded_family = family
    _run(prompt="a cat", seed=7, **_POST_PASSES)
    assert _forecast_of(stub.upscale_kwargs) == (None, None)
    assert _forecast_of(stub.detail_kwargs) == (None, None)
    _run(prompt="a cat", seed=7, **_POST_PASSES, **_FORECAST)
    assert _forecast_of(stub.upscale_kwargs) == (0.3, 0.6)
    assert _forecast_of(stub.detail_kwargs) == (0.3, 0.6)


def test_changing_the_forecast_re_samples_the_base(stub):
    """The forecast changes the base too, so the post passes run on a new base."""
    _run(prompt="a cat", seed=7)
    _run(prompt="a cat", seed=7, **_FORECAST)
    assert stub.gen_calls == 2


@pytest.mark.parametrize("form", [dict(), _FORECAST])
def test_standalone_passes_use_the_forecast(stub, monkeypatch, form):
    queued = []
    monkeypatch.setattr(server, "_enqueue", queued.append)
    monkeypatch.setattr(server, "detector_path", lambda name: name)
    monkeypatch.setattr(server, "_decode_image", lambda data: Image.new("RGB", (64, 64)))
    stub.last_upscale_seed = 1
    stub.cuda_graphs_enabled = False
    with TestClient(server.app) as c:
        assert c.post("/api/upscale", json={"input_image": "x", **form}).status_code == 200
        assert c.post("/api/detail", json={"input_image": "x", "models": [{"model": "face.pt"}],
                                           **form}).status_code == 200
    for job in queued:
        job.run(job)
    want = (form.get("forecast_ratio"), form.get("forecast_sigma"))
    assert _forecast_of(stub.upscale_kwargs) == want
    assert _forecast_of(stub.detail_kwargs) == want


# ── guidance windows given in sigma ─────────────────────────────────

def _post_pass_kwargs(stub):
    _run(prompt="a cat", seed=7, sampler="euler", **_POST_PASSES)
    return stub.upscale_kwargs, stub.detail_kwargs


def test_the_cfg_sigma_window_replaces_the_interval_on_anima_only(stub, monkeypatch):
    for k, v in dict(cfg_interval_start=0.1, cfg_interval_end=0.75, cfg_interval_unit="sigma",
                     cfg_sigma_lo=0.35, cfg_sigma_hi=0.993).items():
        monkeypatch.setitem(server.SETTINGS, k, v)
    interval = {"cfg_interval_start": 0.1, "cfg_interval_end": 0.75}

    def window(family):
        monkeypatch.setattr(stub, "loaded_family", family)
        knobs = server._settings_knobs("euler", "beta_mix", 0.0)
        return {k: v for k, v in knobs.items() if k.startswith("cfg_")}

    assert window("anima") == {"cfg_sigmas": (0.35, 0.993)}
    for kw in _post_pass_kwargs(stub):
        assert {k: v for k, v in kw.items() if k in interval or k == "cfg_sigmas"} == interval
    assert window("sdxl") == window("krea2") == interval
    assert window("flux2") == {}
    monkeypatch.setitem(server.SETTINGS, "cfg_interval_unit", "steps")
    assert window("anima") == interval


def test_settings_reject_a_reversed_sigma_window():
    with pytest.raises(ValueError):
        server.Settings(cfg_sigma_lo=0.9, cfg_sigma_hi=0.5)
