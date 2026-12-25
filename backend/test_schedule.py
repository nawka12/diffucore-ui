"""GET /api/schedule: the Timeline draws the σ stops the pipelines sample with."""

from __future__ import annotations

import pytest
import torch
from fastapi.testclient import TestClient

import engine
import server
from diffucore.pipelines._moss import moss_schedule
from diffucore.sampling import flow_matching_dynamic_shift, flow_matching_schedule, flow_table_schedule

BASE = dict(family="Anima", scheduler="trifocal", steps=32, shift=3.0, width=1024, height=1536)


@pytest.fixture(scope="module")
def get():
    with TestClient(server.app) as c:
        yield lambda **kw: c.get("/api/schedule", params={**BASE, **kw})


def close(a, b):
    return torch.allclose(torch.tensor(a), b.float().cpu(), atol=1e-6)


@pytest.mark.parametrize("name", [s for s in engine.SCHEDULERS_ANIMA if s not in ("oss",)])
def test_every_anima_scheduler_has_a_descending_schedule_ending_at_zero(get, name):
    s = get(scheduler=name).json()["sigmas"]
    assert len(s) == 33 and s[-1] == 0.0
    assert all(a > b for a, b in zip(s, s[1:]))


def test_the_stops_are_the_samplers_own(get):
    assert close(get().json()["sigmas"], flow_table_schedule("trifocal", 3.0, 32))
    assert close(get(scheduler="flow").json()["sigmas"], flow_matching_schedule(32, shift=3.0))
    dyn = flow_matching_dynamic_shift((1536 // 16) * (1024 // 16))
    assert close(get(scheduler="flow_dyn").json()["sigmas"], flow_matching_schedule(32, shift=dyn))
    assert close(get(family="MOSS", scheduler="moss", steps=50).json()["sigmas"],
                 moss_schedule("moss", 50, 1024, 1536, 3.0, "cpu")[0])


def test_strength_keeps_the_last_steps_of_the_longer_schedule(get):
    s = get(strength=0.5).json()["sigmas"]
    assert close(s, flow_table_schedule("trifocal", 3.0, 64)[-33:])


def test_the_settings_knobs_shape_their_own_scheduler(get, monkeypatch):
    monkeypatch.setitem(server.SETTINGS, "beta_alpha", 0.9)
    assert close(get(scheduler="beta").json()["sigmas"],
                 flow_table_schedule("beta", 3.0, 32, alpha=0.9, beta=float(server.SETTINGS["beta_beta"])))


def test_oss_is_empty_until_calibrated(get):
    assert get(scheduler="oss").json() == {"sigmas": []}


@pytest.mark.parametrize("bad", [dict(scheduler="nope"), dict(steps=0), dict(shift=0), dict(strength=0), dict(family="FLUX"),
                                 dict(scheduler="trifocal", steps=8)])
def test_bad_input_is_refused(get, bad):
    assert get(**bad).status_code in (400, 422)
