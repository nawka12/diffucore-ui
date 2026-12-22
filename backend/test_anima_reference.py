"""Anima reference attention: payload, dispatch for t2i / i2i / inpaint, base-cache
fingerprint, metadata and the engine wrapper. No model is loaded.

    .venv/bin/python -m pytest backend/test_anima_reference.py -v
"""

from __future__ import annotations

import base64
import io
import json
from types import SimpleNamespace

import pytest
from PIL import Image
from pydantic import ValidationError

import engine as engine_mod
import metadata as md
import server
from engine import Engine, LoadedModel


def _b64(color, size=(64, 64)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class _StubEngine:
    def __init__(self, family="anima"):
        self.loaded_name = "anima.safetensors"
        self.loaded_family = family
        self.can_inpaint = True
        self.weights_epoch = 0
        self.last_seed = 5
        self.calls = []

    parse_lora_prompt = staticmethod(Engine.parse_lora_prompt)

    def apply_temp_loras(self, loras):
        return "loras"

    def clear_temp_loras(self):
        pass

    def _gen(self, mode, kwargs):
        self.calls.append((mode, kwargs))
        self.last_seed = kwargs["seed"]
        return Image.new("RGB", (64, 64), (len(self.calls), 0, 0)), f"{mode}-info"

    def generate_t2i(self, **kw):
        return self._gen("t2i", kw)

    def generate_i2i(self, **kw):
        return self._gen("i2i", kw)

    def generate_inpaint(self, **kw):
        return self._gen("inpaint", kw)


@pytest.fixture
def stub(monkeypatch):
    eng = _StubEngine()
    monkeypatch.setattr(server, "ENGINE", eng)
    monkeypatch.setattr(server, "_save_output", lambda *a, **k: server.OUTPUTS_DIR / "stub.png")
    server._BASE_CACHE.clear()
    yield eng
    server._BASE_CACHE.clear()


def _run(**overrides):
    return server._run_generation(server.GeneratePayload(**overrides), lambda *a: None, None)


_MODES = {
    "t2i": {},
    "i2i": {"input_image": _b64((1, 1, 1))},
    "inpaint": {"input_image": _b64((1, 1, 1)), "mask_image": _b64((255, 255, 255))},
}


def test_payload_defaults_to_no_reference_and_side():
    p = server.GeneratePayload(prompt="x")
    assert p.reference_image is None and p.reference_placement == "side"
    with pytest.raises(ValidationError):
        server.GeneratePayload(prompt="x", reference_placement="top")


@pytest.mark.parametrize("mode", list(_MODES))
def test_reference_reaches_the_engine_in_every_mode(stub, mode):
    _run(mode=mode, prompt="x", seed=1, reference_image=_b64((9, 9, 9), (48, 32)),
         reference_placement="frame", **_MODES[mode])
    called, kw = stub.calls[0]
    assert called == mode
    assert isinstance(kw["reference_image"], Image.Image) and kw["reference_image"].size == (48, 32)
    assert kw["reference_placement"] == "frame"


@pytest.mark.parametrize("mode", list(_MODES))
def test_no_reference_sends_no_keys(stub, mode):
    _run(mode=mode, prompt="x", seed=1, **_MODES[mode])
    kw = stub.calls[0][1]
    assert "reference_image" not in kw and "reference_placement" not in kw


def test_reference_is_refused_off_anima(stub):
    stub.loaded_family = "sdxl"
    with pytest.raises(RuntimeError, match="Anima"):
        _run(mode="t2i", prompt="x", seed=1, reference_image=_b64((9, 9, 9)))


def test_a_new_reference_or_placement_resamples_the_base(stub):
    a, b = _b64((10, 10, 10)), _b64((20, 20, 20))
    _run(mode="t2i", prompt="x", seed=7, reference_image=a)
    _run(mode="t2i", prompt="x", seed=7, reference_image=a, upscale_enabled=False)
    assert len(stub.calls) == 1
    _run(mode="t2i", prompt="x", seed=7, reference_image=b)
    _run(mode="t2i", prompt="x", seed=7, reference_image=b, reference_placement="frame")
    _run(mode="t2i", prompt="x", seed=7)
    assert len(stub.calls) == 4


class _MetaEngine:
    loaded_name = "anima.safetensors"
    last_seed = 3
    perf_flags_str = "default"


_GEN = {"prompt": "1girl", "negative_prompt": "", "steps": 30, "sampler": "euler",
        "scheduler": "flow", "cfg_scale": 5.0, "width": 1024, "height": 1536,
        "reference_image": Image.new("RGB", (8, 8)), "reference_placement": "side"}


def test_metadata_records_the_placement_and_no_image_data():
    params = md.format_metadata(_GEN, _MetaEngine())
    assert "Reference attention: side" in params
    assert "base64" not in params and "PNG" not in params
    blob = json.loads(md.format_swarmui_metadata(_GEN, _MetaEngine()))
    assert blob["sui_extra_data"]["reference_attention"] == "side"
    plain = {k: v for k, v in _GEN.items() if not k.startswith("reference")}
    assert "Reference attention" not in md.format_metadata(plain, _MetaEngine())
    assert "reference_attention" not in json.loads(
        md.format_swarmui_metadata(plain, _MetaEngine()))["sui_extra_data"]


def _anima(family="anima") -> LoadedModel:
    return LoadedModel(name="Anima", family=family, model=object(), native_res=1024,
                       vae_name="v.safetensors", te_name="t.safetensors")


@pytest.mark.parametrize("method, pipe, args", [
    ("generate_t2i", "TextToImage", ("x",)),
    ("generate_i2i", "ImageToImage", ("x", Image.new("RGB", (64, 64)))),
    ("generate_inpaint", "Inpaint", ("x", Image.new("RGB", (64, 64)), Image.new("L", (64, 64), 255))),
])
def test_engine_passes_the_reference_to_every_pipeline(monkeypatch, method, pipe, args):
    seen = []

    class FakePipeline:
        def __init__(self, model):
            pass

        def __call__(self, **kw):
            seen.append(kw)
            return Image.new("RGB", (64, 64)), SimpleNamespace(vae_decode_mode="full")

    monkeypatch.setattr(engine_mod, pipe, FakePipeline)
    eng = Engine(device="cpu")
    eng._loaded = _anima()
    ref = Image.new("RGB", (32, 32))
    _, info = getattr(eng, method)(*args, width=64, height=64, seed=3, reference_image=ref,
                                   reference_placement="frame", teacache_use_coeffs=False)
    assert seen[0]["reference_image"] is ref and seen[0]["reference_placement"] == "frame"
    assert info.endswith("| Reference: frame")
    _, info = getattr(eng, method)(*args, width=64, height=64, seed=3, teacache_use_coeffs=False)
    assert "reference_image" not in seen[1] and "Reference" not in info
    eng._loaded = _anima("sdxl")
    with pytest.raises(RuntimeError, match="Anima"):
        getattr(eng, method)(*args, width=64, height=64, seed=3, reference_image=ref,
                             teacache_use_coeffs=False)
