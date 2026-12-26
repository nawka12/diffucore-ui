"""What "+ Tags" tells TIPO about a prompt, and which of its tags it keeps.

    .venv/bin/python -m pytest backend/test_tag_suggest.py -v
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tag_suggest as ts
from tag_suggest import Request


def test_request_sorts_the_prompt_for_tipo():
    r = Request(r"masterpiece, safe, reading, 1girl, fern \(sousou no frieren\), @wlop, (library:1.2)")
    assert r.characters == "fern (sousou no frieren)" and r.series == "sousou no frieren"
    assert r.tags == ["1girl", "reading", "library"]
    assert r.looks == ["long hair", "purple hair", "blunt bangs", "purple eyes"]
    assert Request("1girl, akiyama mio, k-on!").series == "k-on!"
    assert Request("A lone knight on a cliff at sunset.").tags == ["knight", "cliff", "sunset"]


def test_known_characters_get_the_table_not_guesses():
    r = Request("1girl, fern (sousou no frieren), library")
    assert r.keep(["pink hair", "green eyes", "twintails", "cat ears", "book", "book", "library"]) == [
        "long hair", "purple hair", "blunt bangs", "purple eyes", "book"]
    assert Request("1girl, fern (sousou no frieren), short hair, from behind").keep([]) == ["purple hair", "blunt bangs"]


def test_what_the_prompt_says_wins():
    assert Request("1girl, blonde hair, cafe").keep(["black hair", "short hair", "long hair", "tray"]) == [
        "short hair", "tray"]
    # A name nobody knows may have any hair: no guessing.
    assert Request("1girl, raelina starfall, cafe").keep(["black hair", "ahoge", "tray"]) == ["tray"]


@pytest.mark.parametrize("prompt, solo", [
    ("1girl, cafe", True), ("1boy, cafe", True), ("2girls, cafe", False), ("1girl, 1boy, cafe", False),
    ("cafe", False), ("fern (sousou no frieren), frieren, 1girl", False)])
def test_head_count_is_the_prompts(prompt, solo):
    kept = Request(prompt).keep(["solo", "2girls", "multiple girls", "no humans"])
    assert [t for t in kept if t in ("solo", "2girls", "multiple girls", "no humans")] == (["solo"] if solo else [])


def test_unwanted_and_fake_tags_are_dropped():
    r = Request("1girl, maid, cafe")
    assert r.keep(["breasts", "large breasts", "cleavage", "virtual youtuber", "alternate costume", "english text",
                   "artist name", "fox girl", "halo", "dark-skinned female", "golden light", "hatsune miku",
                   "maid headdress", "holding tray"]) == ["maid headdress", "holding tray"]
    assert r.keep(["holding", "holding tray", "dress", "black dress", "tray"]) == ["holding tray", "black dress"]
    many = [t.replace("_", " ") for t, kind in list(ts.vocabulary().items())[:3000] if kind == ts.GENERAL]
    assert len(r.keep(many)) == ts.MAX_TAGS


def test_add_tags_keeps_the_prompt_as_typed(monkeypatch):
    seen = {}
    class Fake:
        def suggest(self, tags, **kw):
            seen.update(tags=tags, **kw)
            return ["book", "smile"]
    monkeypatch.setattr(ts, "_files", lambda: ("m", "t"))
    monkeypatch.setattr(ts, "load_tag_suggester", lambda *a: Fake())
    assert ts.add_tags("1girl,\n(maid:1.2), ", seed=1) == "1girl,\n(maid:1.2), book, smile"
    assert seen["tags"] == "1girl, maid" and seen["seed"] == 1
    assert ts.add_tags("1girl, maid. She pours tea.") == "1girl, maid. She pours tea. book, smile"
    with pytest.raises(ValueError):
        ts.add_tags("@wlop, masterpiece")
