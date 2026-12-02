"""DeepCache reaches the detailer and the upscaler's tile passes: the engine
hands the interval to every Inpaint / ImageToImage call, and the server sends
the Generate chip's interval for generations and the standalone actions."""

from __future__ import annotations

import base64
import io
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import engine as engine_mod
import server
from engine import Engine, LoadedModel


# ── engine ──────────────────────────────────────────────────────────

@pytest.fixture
def pipeline_calls(monkeypatch):
    """A real Engine whose pipelines record each call's kwargs."""
    calls = []

    class FakePipeline:
        def __init__(self, model):
            pass

        def __call__(self, **kw):
            calls.append(kw)
            return kw["init_image"].copy(), SimpleNamespace(vae_decode_mode="full")

    for name in ("Inpaint", "ImageToImage"):
        monkeypatch.setattr(engine_mod, name, FakePipeline)
    import detailer
    monkeypatch.setattr(detailer, "detect_regions",
                        lambda path, image, confidence: [((8, 8, 40, 40), 0.9)])
    eng = Engine(device="cpu")
    eng._loaded = LoadedModel(name="x", family="sdxl", model=object(), native_res=1024)
    eng._reclaim_memory = lambda: None
    return eng, calls


@pytest.mark.parametrize("kwargs, want", [({}, 1), ({"deepcache_interval": 3}, 3)])
def test_detail_passes_the_interval_to_inpaint(pipeline_calls, kwargs, want):
    eng, calls = pipeline_calls
    eng.detail(Image.new("RGB", (64, 64)), detector_path="face.pt", **kwargs)
    assert [c["deepcache_interval"] for c in calls] == [want]


@pytest.mark.parametrize("kwargs, want", [({}, 1), ({"deepcache_interval": 3}, 3)])
def test_upscale_passes_the_interval_to_every_tile(pipeline_calls, kwargs, want):
    eng, calls = pipeline_calls
    eng.upscale(Image.new("RGB", (64, 64)), scale=2.0, tile=128, overlap=0,
                seed=1, **kwargs)
    assert calls and {c["deepcache_interval"] for c in calls} == {want}


# ── server: generation passes ───────────────────────────────────────

class _Engine:
    """Stand-in for ``server.ENGINE`` that records the pass kwargs."""

    loaded_name = "stub.safetensors"
    can_inpaint = True
    weights_epoch = 0
    last_seed = 5
    last_upscale_seed = 5
    cuda_graphs_enabled = False
    parse_lora_prompt = staticmethod(Engine.parse_lora_prompt)

    def __init__(self, family):
        self.loaded_family = family
        self.seen = {}

    def apply_temp_loras(self, loras):
        return ""

    def clear_temp_loras(self):
        pass

    def generate_t2i(self, **kw):
        self.seen["generate"] = kw
        return Image.new("RGB", (64, 64)), "gen"

    def upscale(self, image, **kw):
        self.seen["upscale"] = kw
        return image.resize((128, 128)), "upscaled"

    def detail(self, image, **kw):
        self.seen["detail"] = kw
        return image.copy(), "Detailer: 1 region"


@pytest.fixture
def stub(monkeypatch):
    def make(family):
        eng = _Engine(family)
        monkeypatch.setattr(server, "ENGINE", eng)
        return eng

    monkeypatch.setattr(server, "_save_output",
                        lambda *a, **k: server.OUTPUTS_DIR / "stub.png")
    monkeypatch.setattr(server, "detector_path", lambda name: name)
    server._BASE_CACHE.clear()
    yield make
    server._BASE_CACHE.clear()


_PASSES = dict(upscale_enabled=True, upscale_scale=2.0, detail_enabled=True,
               detail_models=[{"model": "face.pt", "prompt": ""}])


@pytest.mark.parametrize("family, deepcache, want", [
    ("sdxl", 3, 3), ("sd15", 2, 2), ("sdxl", 1, 1), ("anima", 3, 1)])
def test_generation_sends_the_interval_to_both_passes(stub, family, deepcache, want):
    eng = stub(family)
    p = server.GeneratePayload(prompt="a cat", seed=7, deepcache=deepcache, **_PASSES)
    server._run_generation(p, lambda *a: None, None)
    assert eng.seen["generate"]["deepcache_interval"] == want
    assert eng.seen["upscale"]["deepcache_interval"] == want
    assert eng.seen["detail"]["deepcache_interval"] == want


def test_changing_the_interval_re_samples_the_base_and_reruns_the_passes(stub):
    eng = stub("sdxl")
    for interval in (2, 3):
        server._run_generation(
            server.GeneratePayload(prompt="a cat", seed=7, deepcache=interval, **_PASSES),
            lambda *a: None, None)
        assert eng.seen["generate"]["deepcache_interval"] == interval
        assert eng.seen["upscale"]["deepcache_interval"] == interval
        assert eng.seen["detail"]["deepcache_interval"] == interval


# ── server: standalone Upscale and Detail ───────────────────────────

def _png_b64():
    buf = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _run_standalone(monkeypatch, path, body):
    jobs = []
    monkeypatch.setattr(server, "_enqueue", jobs.append)
    saved = {}
    monkeypatch.setattr(server, "_save_output",
                        lambda image, gen_kwargs, **k: saved.update(gen_kwargs=gen_kwargs)
                        or server.OUTPUTS_DIR / "stub.png")
    with TestClient(server.app) as c:
        assert c.post(path, json={"input_image": _png_b64(), **body}).status_code == 200
    jobs[0].run(jobs[0])
    return saved["gen_kwargs"]


@pytest.mark.parametrize("path, key, extra", [
    ("/api/upscale", "upscale", {}),
    ("/api/detail", "detail", {"models": [{"model": "face.pt"}]}),
])
@pytest.mark.parametrize("family, deepcache, want", [
    ("sdxl", 3, 3), ("sdxl", 1, 1), ("flux1", 3, 1)])
def test_standalone_actions_send_the_interval(stub, monkeypatch, path, key, extra,
                                              family, deepcache, want):
    eng = stub(family)
    meta = _run_standalone(monkeypatch, path, {"deepcache": deepcache, **extra})
    assert eng.seen[key]["deepcache_interval"] == want
    assert meta["deepcache_interval"] == want
