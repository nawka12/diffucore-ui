"""A same-DiT load that swaps the VAE, TE or CLIP must reload, not be skipped
as "already loaded". A reload shows up as a ``FileNotFoundError`` from the
companion-file check; a true skip returns before touching the filesystem.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import engine as engine_mod
from engine import Engine, LoadedModel

_MISSING = "____nonexistent____.safetensors"


def _engine_with(loaded: LoadedModel | None, offload: bool | str = True) -> Engine:
    eng = Engine(device="cpu")
    eng._loaded = loaded
    # The engine stores the bundle offload value (True/False/"encoders"/
    # "stream"), so only the component change is under test.
    eng._offload = offload
    eng._vae_tile = True
    return eng


def _parts(**kw):
    """A bundle whose parts are all distinct objects."""
    fields = ("spec", "backbone", "text_encoder", "text_encoder_2", "tokenizer", "vae")
    return SimpleNamespace(**{f: torch.nn.Module() for f in fields} | kw)


def _anima(dit="d.safetensors", vae="v.safetensors", te="t.safetensors") -> LoadedModel:
    return LoadedModel(name=f"Anima({dit})", family="anima", model=_parts(),
                       native_res=1024, vae_name=vae, te_name=te)


# ── the component-equality helper ──────────────────────────────────────────

def test_components_match_anima():
    eng = _engine_with(_anima(vae="v", te="t"))
    assert eng._components_match("v", "t")
    assert not eng._components_match("v2", "t")     # VAE changed
    assert not eng._components_match("v", "t2")     # TE changed


def test_components_match_flux_includes_clip():
    eng = _engine_with(LoadedModel(name="FLUX(d)", family="flux1", model=object(),
                                   native_res=1024, vae_name="v", te_name="t", clip_name="c"))
    assert eng._components_match("v", "t", "c")
    assert not eng._components_match("v", "t", "c2")   # CLIP changed
    assert not eng._components_match("v", "t", None)   # CLIP cleared


# ── load_anima skip vs reload ──────────────────────────────────────────────

def test_load_anima_skips_when_everything_matches():
    eng = _engine_with(_anima())
    msg = eng.load_anima("d.safetensors", "v.safetensors", "t.safetensors",
                         offload=True, vae_tile=True)
    assert msg.startswith("Model already loaded")


@pytest.mark.parametrize("vae,te", [
    (_MISSING, "t.safetensors"),   # VAE swapped
    ("v.safetensors", _MISSING),   # TE swapped
])
def test_load_anima_reloads_when_component_changes(vae, te):
    eng = _engine_with(_anima())
    # Same DiT, changed component: must reach the companion-file check.
    with pytest.raises(FileNotFoundError):
        eng.load_anima("d.safetensors", vae, te, offload=True, vae_tile=True)


def test_load_anima_drops_stale_cache_entry_on_component_change():
    """A cached DiT with a different VAE/TE must be invalidated, not restored."""
    eng = _engine_with(None)
    label = f"Anima({_MISSING})"
    eng._ckpt_cache[label] = _anima(dit=_MISSING, vae="v_old.safetensors", te="t.safetensors")
    with pytest.raises(FileNotFoundError):
        eng.load_anima(_MISSING, "v_new.safetensors", "t.safetensors",
                       offload=True, vae_tile=True)
    assert label not in eng._ckpt_cache


# ── a VAE-only change loads only the VAE ───────────────────────────────────

@pytest.fixture
def swap_engine(monkeypatch, tmp_path):
    """An Engine with a loaded Anima whose VAE files exist; ``load_vae`` returns their names."""
    from diffucore.runtime import ConditioningCache, DevicePolicy

    for name in ("v.safetensors", "v2.safetensors"):
        (tmp_path / name).touch()
    monkeypatch.setattr(engine_mod, "vae_path", lambda name: tmp_path / name)
    monkeypatch.setattr(engine_mod, "load_vae", lambda path, spec, policy: (Path(path).name, policy.vae_dtype))
    eng = _engine_with(_anima())
    eng._loaded.model = SimpleNamespace(
        spec=None, vae="old", backbone=object(), text_encoder=object(), cond_cache=ConditioningCache(),
        policy=DevicePolicy(device=torch.device("cpu"), offload=True, vae_tile=True))
    eng._loaded.model.cond_cache.put(("p", "n"), {})
    eng._loaded.temp_lora_key = (("style", 0.8, None),)
    return eng


def test_a_vae_change_keeps_everything_else(swap_engine):
    eng = swap_engine
    model, parts = eng._loaded.model, (eng._loaded.model.backbone, eng._loaded.model.text_encoder)
    epochs = eng.weights_epoch, eng.vae_epoch
    msg = eng.load_anima("d.safetensors", "v2.safetensors", "t.safetensors", offload=True, vae_tile=True)
    assert msg.startswith("Loaded VAE") and "v2.safetensors" in msg
    assert eng._loaded.model is model and (model.backbone, model.text_encoder) == parts
    assert model.vae == ("v2.safetensors", torch.float32) and eng._loaded.vae_name == "v2.safetensors"
    assert (eng.weights_epoch, eng.vae_epoch) == (epochs[0], epochs[1] + 1)
    assert model.cond_cache.get(("p", "n")) is not None and eng._loaded.temp_lora_key
    assert eng.load_anima("d.safetensors", "v2.safetensors", "t.safetensors",
                          offload=True, vae_tile=True).startswith("Model already loaded")


def test_the_vae_fp16_toggle_is_a_vae_change(swap_engine):
    eng = swap_engine
    msg = eng.load_anima("d.safetensors", "v.safetensors", "t.safetensors", offload=True, vae_tile=True,
                         vae_fp16=True)
    assert msg.startswith("Loaded VAE") and eng._vae_fp16


def test_a_vae_that_fails_to_load_leaves_the_model_usable(swap_engine, monkeypatch):
    eng = swap_engine
    def bad(*a):
        raise ValueError("not a VAE")
    monkeypatch.setattr(engine_mod, "load_vae", bad)
    with pytest.raises(ValueError):
        eng.load_anima("d.safetensors", "v2.safetensors", "t.safetensors", offload=True, vae_tile=True)
    assert eng._loaded.model.vae == "old" and eng._loaded.vae_name == "v.safetensors" and eng.vae_epoch == 0


@pytest.mark.parametrize("change", [dict(offload=False), dict(int8=True), dict(attention="int8_turing")])
def test_a_vae_change_with_another_setting_is_a_full_load(swap_engine, monkeypatch, change):
    monkeypatch.setattr(engine_mod, "load_vae", lambda *a: pytest.fail("swapped only the VAE"))
    kw = dict(offload=True, vae_tile=True) | change
    with pytest.raises(FileNotFoundError):
        swap_engine.load_anima("d.safetensors", "v2.safetensors", "t.safetensors", **kw)


# ── a real load reads only the files that changed ──────────────────────────

@pytest.fixture
def part_engine(monkeypatch, tmp_path):
    """``(engine, calls)``: an Engine with a loaded Anima; a real load is recorded as its ``keep``."""
    for attr in ("diffusion_model_path", "vae_path", "te_path"):
        monkeypatch.setattr(engine_mod, attr, lambda name: tmp_path / name)
    for name in ("d", "d2", "v", "v2", "t", "t2"):
        (tmp_path / f"{name}.safetensors").touch()
    calls = []
    def load(*paths, policy, keep):
        calls.append(keep)
        return _parts(**keep)
    monkeypatch.setattr(engine_mod, "load_anima_checkpoint", load)
    monkeypatch.setattr(engine_mod, "_bundle_to", lambda model, device: None)
    return _engine_with(_anima()), calls


def _load(eng, dit="d", vae="v", te="t", **kw):
    names = (f"{n}.safetensors" for n in (dit, vae, te))
    return eng.load_anima(*names, **dict(offload=True, vae_tile=True) | kw)


@pytest.mark.parametrize("change, kept, note", [
    (dict(te="t2"), {"backbone", "vae"}, "[kept: DiT, VAE]"),
    (dict(dit="d2"), {"text_encoder", "text_encoder_2", "tokenizer", "vae"}, "[kept: TE, VAE]"),
    (dict(te="t2", vae="v2"), {"backbone"}, "[kept: DiT]"),
    (dict(dit="d2", vae_fp16=True), {"text_encoder", "text_encoder_2", "tokenizer"}, "[kept: TE]"),
])
def test_a_load_keeps_the_unchanged_parts(part_engine, change, kept, note):
    eng, calls = part_engine
    old, epoch = eng._loaded.model, eng.weights_epoch
    weight = torch.nn.Linear(2, 2, bias=False)
    clean = weight.weight.detach().clone()
    old._lora_state = {"stack": ["style"], "base": {0: (weight, "weight", clean.clone())}}
    weight.weight.data.add_(1)
    msg = _load(eng, **change)
    assert msg.startswith("Loaded Anima") and note in msg
    assert set(calls[0]) == {"spec", *kept}
    assert all(getattr(eng._loaded.model, f) is calls[0][f] for f in kept)
    assert torch.equal(weight.weight, clean)      # a kept part must not carry the old LoRA
    assert eng.weights_epoch > epoch and eng._loaded.model is not old
    assert _load(eng, **change).startswith("Model already loaded")


@pytest.mark.parametrize("change", [
    dict(te="t2", int8=True), dict(te="t2", offload="encoders"), dict(te="t2", attention="int8_turing"),
    dict(dit="d2", te="t2", vae="v2"),
])
def test_nothing_is_kept_across_other_settings_or_files(part_engine, change):
    eng, calls = part_engine
    assert "kept" not in _load(eng, **change) and calls == [{}]


def test_nothing_is_kept_across_families(part_engine):
    eng, calls = part_engine
    eng._loaded.name = "Krea2(d.safetensors)"
    _load(eng)
    assert calls == [{}]


def test_offload_none_parks_the_old_dit_but_not_for_a_te_change(part_engine):
    """The parked model takes its TE and VAE along to the CPU, so they can't be shared."""
    eng, calls = part_engine
    eng._offload = False
    _load(eng, te="t2", offload=False)
    assert set(calls[0]) == {"spec", "backbone", "vae"} and not eng._ckpt_cache
    _load(eng, dit="d2", te="t2", offload=False)
    assert calls[1] == {} and list(eng._ckpt_cache) == ["Anima(d.safetensors)"]
    assert "from cache" in _load(eng, te="t2", offload=False) and len(calls) == 2


# ── load_flux skip vs reload (CLIP is a component too) ─────────────────────

def test_load_flux_reloads_when_clip_changes():
    eng = _engine_with(LoadedModel(name=f"FLUX({_MISSING})", family="flux1", model=_parts(),
                                   native_res=1024, vae_name="v.safetensors",
                                   te_name="t.safetensors", clip_name="c.safetensors"))
    with pytest.raises(FileNotFoundError):
        eng.load_flux(_MISSING, "v.safetensors", "t.safetensors",
                      clip_name="c_new.safetensors", offload=True, vae_tile=True)


# ── reload_model: the X/Y/Z Checkpoint / Text Encoder swap ─────────────────

def test_reload_model_te_keeps_current_dit():
    eng = _engine_with(_anima())
    assert eng.reload_model(te_name="t.safetensors").startswith("Model already loaded")
    with pytest.raises(FileNotFoundError):
        eng.reload_model(te_name=_MISSING)


@pytest.mark.parametrize("family, label, loader", [
    ("anima", "Anima", "load_anima"), ("krea2", "Krea2", "load_krea2"), ("moss_image", "MOSS", "load_moss"),
    ("z_image", "ZImage", "load_zimage"), ("flux2", "FLUX", "load_flux"),
])
def test_reload_model_swaps_only_the_vae(monkeypatch, family, label, loader):
    eng = _engine_with(LoadedModel(name=f"{label}(d.safetensors)", family=family, model=_parts(), native_res=1024,
                                   vae_name="v.safetensors", te_name="t.safetensors", clip_name="c.safetensors"))
    seen = []
    monkeypatch.setattr(eng, loader, lambda *names, **kw: seen.append(names) or "Loaded")
    eng.reload_model(vae_name="v2.safetensors")
    clip = ("c.safetensors",) if family == "flux2" else ()
    assert seen == [("d.safetensors", "v2.safetensors", "t.safetensors", *clip)]


def test_reload_model_vae_needs_a_vae_file():
    eng = _engine_with(LoadedModel(name="m.safetensors", family="sdxl", model=object(), native_res=1024))
    with pytest.raises(ValueError, match="VAE"):
        eng.reload_model(vae_name="v.safetensors")


def test_reload_model_keeps_int8():
    """Dropping int8 made every swept reload a full non-int8 reload."""
    eng = _engine_with(_anima())
    eng._int8 = True
    assert eng.reload_model("d.safetensors").startswith("Model already loaded")


def test_reload_model_te_rejects_builtin_encoders():
    eng = _engine_with(LoadedModel(name="m.safetensors", family="sdxl",
                                   model=object(), native_res=1024))
    with pytest.raises(ValueError, match="Text Encoder"):
        eng.reload_model(te_name="t.safetensors")


def test_loaded_companions_name_the_files_in_use():
    assert _engine_with(_anima(vae="v", te="t")).loaded_companions == {"VAE": "v", "Text encoder": "t"}
    flux = LoadedModel(name="FLUX(d)", family="flux1", model=object(), native_res=1024,
                       vae_name="v", te_name="t", clip_name="c")
    assert _engine_with(flux).loaded_companions == {"VAE": "v", "Text encoder": "t", "CLIP-L": "c"}
    sdxl = LoadedModel(name="x.safetensors", family="sdxl", model=object(), native_res=1024)
    assert _engine_with(sdxl).loaded_companions == {} == _engine_with(None).loaded_companions
