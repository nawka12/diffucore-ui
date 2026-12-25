"""Prompt X-ray endpoint: what reaches the engine from a saved image, and what comes
back. No model is loaded.

    .venv/bin/python -m pytest backend/test_xray.py -v
"""

from __future__ import annotations

import asyncio
import base64

import pytest
import torch
from fastapi import HTTPException
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import server
from diffucore import PromptXray
from engine import Engine


class _StubEngine:
    loaded_name = "anima.safetensors"
    loaded_family = "anima"
    parse_lora_prompt = staticmethod(Engine.parse_lora_prompt)

    def __init__(self):
        self.log = []

    def apply_temp_loras(self, loras):
        self.log.append(("loras", loras))

    def clear_temp_loras(self):
        self.log.append(("loras", []))

    def prompt_xray(self, image, prompt, progress_callback=None):
        self.log.append(("xray", image.size, prompt))
        progress_callback(1, 2)
        regions = torch.zeros(2, 3, 2)
        regions[1, 2, 1] = 1.0
        return PromptXray(prompt, ["moon", "solo"], [12.345, 1.2], regions)


@pytest.fixture
def stub(monkeypatch, tmp_path):
    eng, jobs = _StubEngine(), []
    monkeypatch.setattr(server, "ENGINE", eng)
    monkeypatch.setattr(server, "OUTPUTS_DIR", tmp_path)
    monkeypatch.setattr(server, "_enqueue", jobs.append)
    monkeypatch.setattr(server, "APP_LOOP", None)   # a TestClient elsewhere leaves a closed one
    eng.jobs, eng.dir = jobs, tmp_path
    return eng


def _save(folder, parameters=None, name="a.png"):
    info = PngInfo()
    if parameters:
        info.add_text("parameters", parameters)
    Image.new("RGB", (64, 96)).save(folder / name, pnginfo=info)
    return name


def _post(path):
    return asyncio.run(server.api_xray(server.XrayPayload(path=path)))


PARAMS = ("moon, solo <lora:style:0.8>\nNegative prompt: blurry <lora:neg:0.5>\n"
          "Steps: 8, Sampler: euler, CFG scale: 4.0, Seed: 1, Size: 64x96")


def test_reads_the_images_own_prompt_and_loras(stub):
    _post(_save(stub.dir, PARAMS))
    job, = stub.jobs
    assert job.kind == "xray" and job.priority > 0
    out = job.run(job)["xray"]
    assert stub.log[0] == ("loras", [("style", 0.8), ("neg", 0.5)])
    kind, size, prompt = stub.log[1]
    assert size == (64, 96) and prompt.strip() == "moon, solo"
    assert out["tags"] == [{"text": "moon", "strength": 12.3, "weak": False},
                           {"text": "solo", "strength": 1.2, "weak": True}]
    raw = base64.b64decode(out["regions"])
    assert (out["w"], out["h"], len(raw)) == (2, 3, 12) and out["reader"] == ""
    assert [i for i, b in enumerate(raw) if b] == [11] and raw[11] == 255


@pytest.mark.parametrize("made_by, reader", [("anima", ""), ("anima.safetensors", ""), ("other.safetensors", "anima")])
def test_names_the_reader_only_when_another_model_made_the_image(stub, made_by, reader):
    _post(_save(stub.dir, PARAMS + f", Model: {made_by}"))
    assert stub.jobs[0].run(stub.jobs[0])["xray"]["reader"] == reader


def test_an_image_without_loras_drops_the_fused_ones(stub):
    _post(_save(stub.dir, PARAMS.replace(" <lora:style:0.8>", "").replace(" <lora:neg:0.5>", "")))
    stub.jobs[0].run(stub.jobs[0])
    assert stub.log[0] == ("loras", [])
    # The worker must not clear them first, or a repeat would re-fuse.
    assert "xray" in server._KEEPS_TAG_LORAS


def test_trimmed_prompt_keeps_its_own_lora_tags_only(stub):
    """The negative's LoRA stays in the negative, which loads with the rest."""
    _post(_save(stub.dir, PARAMS))
    assert stub.jobs[0].run(stub.jobs[0])["xray"]["trimmed"] == "moon <lora:style:0.8>"


def test_nothing_strong_leaves_no_trimmed_prompt(stub, monkeypatch):
    monkeypatch.setattr(PromptXray, "trimmed", "")
    _post(_save(stub.dir, PARAMS))
    assert stub.jobs[0].run(stub.jobs[0])["xray"]["trimmed"] == ""


def test_cancel_stops_the_pass(stub):
    _post(_save(stub.dir, PARAMS))
    job = stub.jobs[0]
    job.cancel.set()
    with pytest.raises(server._Cancelled):
        job.run(job)


@pytest.mark.parametrize("setup, path, code", [
    (None, "missing.png", 404),
    (None, "../outside.png", 404),
    ("", "a.png", 400),
])
def test_refuses_what_it_cannot_read(stub, setup, path, code):
    _save(stub.dir.parent, PARAMS, "outside.png")
    if setup is not None:
        _save(stub.dir, setup)
    with pytest.raises(HTTPException) as e:
        _post(path)
    assert e.value.status_code == code and not stub.jobs


def test_refuses_other_families(stub):
    stub.loaded_family = "sdxl"
    with pytest.raises(HTTPException, match="Anima"):
        _post(_save(stub.dir, PARAMS))
