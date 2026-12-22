"""RSI (Recursive Self-Improvement) sampler wiring: Anima-only lists, settings
knobs, engine info/metadata and the base-image cache note."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PIL import Image
from pydantic import ValidationError

import engine
import metadata as md
import server


class _Eng:
    loaded_name = "anima-test"
    loaded_family = "anima"
    last_seed = 5
    perf_flags_str = "default"


_BASE = {
    "prompt": "a fox", "negative_prompt": "", "steps": 32, "sampler": "rsi",
    "scheduler": "flow", "cfg_scale": 5.0, "width": 1024, "height": 1536,
}


def test_rsi_is_anima_only_and_in_the_diffucore_group():
    from diffucore.pipelines._anima import _ANIMA_SAMPLERS, _FLOW_AWARE_SAMPLERS
    from diffucore.sampling import get_sampler
    assert get_sampler("rsi").__name__ == "sample_rsi"
    assert "rsi" in engine.SAMPLERS_ANIMA
    for other in (engine.SAMPLERS_SD, engine.SAMPLERS_FLUX, engine.SAMPLERS_FLOW,
                  engine.SAMPLERS_KREA2, engine.SAMPLERS_MOSS, engine.SAMPLERS_ZIMAGE):
        assert "rsi" not in other
    assert "rsi" in engine.SAMPLER_GROUPS["Diffucore"]
    assert "rsi" in _ANIMA_SAMPLERS and "rsi" in _FLOW_AWARE_SAMPLERS


def test_rsi_settings_defaults_and_validation():
    s = server.Settings()
    assert (s.rsi_rate, s.rsi_trust, s.rsi_gate) == (0.25, 1.0, True)
    with pytest.raises(ValidationError):
        server.Settings(rsi_rate=1.5)
    with pytest.raises(ValidationError):
        server.Settings(rsi_rate=-0.1)
    with pytest.raises(ValidationError):
        server.Settings(rsi_trust=-0.1)


def test_rsi_knobs_are_sent_only_for_rsi_on_anima(monkeypatch):
    monkeypatch.setattr(server, "SETTINGS", {
        **server.SETTINGS, "rsi_rate": 0.4, "rsi_trust": 0.5, "rsi_gate": False,
    })
    monkeypatch.setattr(server.ENGINE, "_loaded", engine.LoadedModel(
        name="Anima(x)", family="anima", native_res=1024, model=None))
    knobs = server._settings_knobs("rsi", "flow", 0.0)
    assert {k: knobs[k] for k in ("rsi_rate", "rsi_trust", "rsi_gate")} == {
        "rsi_rate": 0.4, "rsi_trust": 0.5, "rsi_gate": False}
    assert not any(k.startswith("rsi_") for k in server._settings_knobs("euler", "flow", 0.0))

    monkeypatch.setattr(server.ENGINE, "_loaded", engine.LoadedModel(
        name="Krea2(x)", family="krea2", native_res=1024, model=None))
    assert not any(k.startswith("rsi_") for k in server._settings_knobs("rsi", "flow", 0.0))


def test_engine_forwards_rsi_knobs_and_reports_the_note(monkeypatch):
    seen = {}

    class FakePipeline:
        def __init__(self, model):
            pass

        def __call__(self, **kw):
            seen.clear()
            seen.update(kw)
            rsi = ({"c_min": -0.18, "c_max": 0.42, "c_mean": 0.05,
                    "g": 1.1, "steps": 10} if kw.get("sampler") == "rsi" else None)
            return Image.new("RGB", (8, 8)), SimpleNamespace(
                vae_decode_mode="full", rsi=rsi)

    monkeypatch.setattr(engine, "TextToImage", FakePipeline)
    eng = engine.Engine(device="cpu")
    eng._loaded = engine.LoadedModel(name="Anima(x)", family="anima", native_res=1024,
                                     model=SimpleNamespace(backbone=SimpleNamespace(blocks=[0] * 28)))
    _, info = eng.generate_t2i("a fox", sampler="rsi", scheduler="flow", steps=24,
                               rsi_rate=0.4, rsi_trust=0.5, rsi_gate=False)
    assert (seen["rsi_rate"], seen["rsi_trust"], seen["rsi_gate"]) == (0.4, 0.5, False)
    assert "RSI: c=-0.18..0.42" in info
    assert eng.last_rsi == "c=-0.18..0.42"

    _, info = eng.generate_t2i("a fox", sampler="euler", scheduler="flow", steps=8)
    assert eng.last_rsi == "" and "RSI:" not in info


def test_engine_rsi_knobs_reach_i2i_and_inpaint(monkeypatch):
    seen = {}

    class FakePipeline:
        def __init__(self, model):
            pass

        def __call__(self, **kw):
            seen.clear()
            seen.update(kw)
            return Image.new("RGB", (64, 64)), SimpleNamespace(
                vae_decode_mode="full",
                rsi={"c_min": -0.1, "c_max": 0.2, "c_mean": 0.0, "g": 1.0, "steps": 5})

    monkeypatch.setattr(engine, "ImageToImage", FakePipeline)
    monkeypatch.setattr(engine, "Inpaint", FakePipeline)
    eng = engine.Engine(device="cpu")
    eng._loaded = engine.LoadedModel(name="Anima(x)", family="anima", native_res=1024,
                                     model=SimpleNamespace(backbone=SimpleNamespace(blocks=[0] * 28)))
    img = Image.new("RGB", (64, 64))
    _, info = eng.generate_i2i("a fox", img, sampler="rsi", scheduler="flow", steps=8,
                               width=64, height=64, rsi_rate=0.3, rsi_trust=0.6,
                               rsi_gate=False)
    assert (seen["rsi_rate"], seen["rsi_trust"], seen["rsi_gate"]) == (0.3, 0.6, False)
    assert "RSI: c=-0.10..0.20" in info
    _, info = eng.generate_inpaint("a fox", img, img, sampler="rsi", scheduler="flow",
                                   steps=8, width=64, height=64, rsi_rate=0.2,
                                   rsi_trust=0.4, rsi_gate=True)
    assert (seen["rsi_rate"], seen["rsi_trust"], seen["rsi_gate"]) == (0.2, 0.4, True)
    assert "RSI: c=-0.10..0.20" in info


def test_rsi_note_roundtrips_metadata():
    gen = {**_BASE, "rsi": "c=-0.18..0.42"}
    text = md.format_metadata(gen, _Eng())
    assert "RSI: c=-0.18..0.42" in text
    assert md.parse_metadata(text)["rsi"] == "c=-0.18..0.42"
    assert md.parse_metadata(md.format_swarmui_metadata(gen, _Eng()))["rsi"] == "c=-0.18..0.42"
    assert "RSI:" not in md.format_metadata(_BASE, _Eng())
    assert "rsi" not in md.parse_metadata(md.format_swarmui_metadata(_BASE, _Eng()))


class _StubEngine:
    loaded_name = "stub.safetensors"
    loaded_family = "anima"
    can_inpaint = True
    weights_epoch = 0
    last_seed = -1
    last_reward = ""
    last_rsi = ""
    parse_lora_prompt = staticmethod(engine.Engine.parse_lora_prompt)

    def __init__(self):
        self.gen_calls = 0
        self.gen_kwargs = None
        self.upscale_kwargs = None
        self.detail_kwargs = None

    def apply_temp_loras(self, loras):
        return ""

    def clear_temp_loras(self):
        pass

    def generate_t2i(self, **kwargs):
        self.gen_calls += 1
        self.gen_kwargs = dict(kwargs)
        self.last_seed = 7
        self.last_rsi = "c=-0.18..0.42"
        return Image.new("RGB", (64, 64), (1, 2, 3)), "gen"

    generate_i2i = generate_inpaint = generate_t2i

    def upscale(self, image, **kwargs):
        self.upscale_kwargs = dict(kwargs)
        return image.resize((128, 128)), "upscaled"

    def detail(self, image, **kwargs):
        self.detail_kwargs = dict(kwargs)
        return image, "Detailer: 1 region"


def test_server_sends_rsi_knobs_to_base_detail_upscale_and_reuses_the_note(monkeypatch):
    stub = _StubEngine()
    saved = []
    monkeypatch.setattr(server, "ENGINE", stub)
    monkeypatch.setattr(server, "SETTINGS", {
        **server.SETTINGS, "rsi_rate": 0.4, "rsi_trust": 0.5, "rsi_gate": False,
    })
    monkeypatch.setattr(server, "_save_output",
                        lambda image, gen_kwargs, **kw: (
                            saved.append(dict(gen_kwargs)) or server.OUTPUTS_DIR / "stub.png"))
    server._BASE_CACHE.clear()
    try:
        p = server.GeneratePayload(
            prompt="a fox", seed=7, sampler="rsi", scheduler="flow",
            detail_enabled=True, detail_models=[{"model": "face.pt", "prompt": ""}],
            upscale_enabled=True, upscale_scale=2.0)
        server._run_generation(p, lambda *a: None, None)
        knobs = {"rsi_rate": 0.4, "rsi_trust": 0.5, "rsi_gate": False}
        for got in (stub.gen_kwargs, stub.upscale_kwargs, stub.detail_kwargs):
            assert {k: got[k] for k in knobs} == knobs
        assert saved[-1]["rsi"] == "c=-0.18..0.42"

        # Same base, only a post-pass changed: cached base still carries its RSI note.
        p2 = server.GeneratePayload(
            prompt="a fox", seed=7, sampler="rsi", scheduler="flow",
            detail_enabled=True, detail_models=[{"model": "face.pt", "prompt": ""}],
            upscale_enabled=True, upscale_scale=3.0)
        server._run_generation(p2, lambda *a: None, None)
        assert stub.gen_calls == 1
        assert saved[-1]["rsi"] == "c=-0.18..0.42"
    finally:
        server._BASE_CACHE.clear()


def test_xyz_cells_carry_their_rsi_note(monkeypatch):
    import xyz_grid
    notes = iter(["c=-0.10..0.30", "c=0.05..0.20"])

    class _XYZEng(_Eng):
        last_rsi = ""

        def parse_lora_prompt(self, text):
            return text, []

        def apply_temp_loras(self, loras):
            return ""

        def clear_temp_loras(self):
            pass

        def generate_t2i(self, **kw):
            self.last_rsi = next(notes)
            return Image.new("RGB", (kw["width"], kw["height"])), "info"

    monkeypatch.setattr(xyz_grid, "ENGINE", _XYZEng())
    saved = []
    _, info = xyz_grid.generate_xyz_grid(
        {**_BASE, "width": 64, "height": 64, "seed": 1, "shift": 3.0},
        "Scheduler", "beta_mix, simple", "None", "", "None", "",
        save_callback=lambda img, kw: saved.append(kw))
    assert [kw["rsi"] for kw in saved] == ["c=-0.10..0.30", "c=0.05..0.20"]
    assert "RSI: beta_mix c=-0.10..0.30, simple c=0.05..0.20" in info
