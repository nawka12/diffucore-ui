"""Which characters a prompt names and what the enhancer is told about them.

    .venv/bin/python -m pytest backend/test_character_looks.py -v
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import character_looks as cl
from build_tag_data import looks, related_tags

FERN = "Fern has long purple hair, blunt bangs, purple eyes."


@pytest.fixture
def table(tmp_path, monkeypatch):
    (tmp_path / "t.csv").write_text(
        "tag,aliases,color,length,style,eyes,features\n"
        "fern_(sousou_no_frieren),,purple hair,long,blunt bangs,purple eyes,\n"
        "gojo_satoru,gojou_satoru,white hair,short,,blue eyes,\n"
        "moona_hoshinova,,purple hair with blonde inner hair,long,,purple eyes,\n"
        "nekomata_okayu,,purple hair,short,ahoge,purple eyes,\"cat ears, cat tail\"\n"
        "balding_man,,,short,,brown eyes,\n")
    monkeypatch.setattr(cl, "TABLE", tmp_path / "t.csv")
    cl._table.cache_clear()
    yield
    cl._table.cache_clear()


@pytest.mark.parametrize("prompt", [
    "1girl, fern (sousou no frieren), reading",
    r"1girl, fern \(sousou no frieren\), reading",
    r"1girl, (fern \(sousou no frieren\):1.2), reading",
    "1girl, (Fern_(sousou_no_frieren), smile:1.2)",
    "1girl, fern, sousou no frieren",
    "1girl\nfern (sousou no frieren).",
])
def test_finds_a_character_however_it_is_typed(table, prompt):
    assert cl.describe_characters(prompt) == FERN


def test_other_names_pairs_and_strangers(table):
    assert cl.describe_characters("gojou satoru") == "Gojo Satoru has short white hair, blue eyes."
    assert cl.describe_characters("Satoru Gojo.") == "Gojo Satoru has short white hair, blue eyes."
    assert cl.describe_characters("2girls, moona hoshinova, nekomata okayu, someone new") == (
        "Moona Hoshinova has long purple hair with blonde inner hair, purple eyes. "
        "Nekomata Okayu has short purple hair, ahoge, purple eyes, cat ears, cat tail.")
    assert cl.describe_characters("1girl, fern, forest") == ""      # the plant
    assert cl.describe_characters("balding man") == "Balding Man has short hair, brown eyes."


@pytest.mark.parametrize("typed, left", [
    ("short hair", "Fern has purple hair, blunt bangs, purple eyes."),
    ("messy blonde hair", "Fern has long hair, blunt bangs, purple eyes."),
    ("short black hair, green eyes, ponytail", ""),
    ("alternate hairstyle", "Fern has purple hair, purple eyes."),
    ("red hair ribbon", FERN),
    ("closed eyes", "Fern has long purple hair, blunt bangs."),
    ("from behind", "Fern has long purple hair, blunt bangs."),
    ("from behind, looking back", FERN),
])
def test_the_prompt_overrules_the_table(table, typed, left):
    assert cl.describe_characters(f"fern (sousou no frieren), {typed}") == left


def test_builder_columns():
    assert looks("1girl, purple eyes, purple hair, colored inner hair, blonde hair, long hair".split(", ")) == {
        "color": "purple hair with blonde inner hair", "length": "long", "style": "", "eyes": "purple eyes",
        "features": ""}
    row = looks("animal ears, fox ears, tail, fox tail, braid, single braid, long hair, very long hair, "
                "white hair, grey hair, dark-skinned female".split(", "))
    assert row == {"color": "white hair", "length": "very long", "style": "single braid", "eyes": "",
                   "features": "fox ears, fox tail, dark skin"}
    assert looks(["heterochromia", "red eyes", "blue eyes"])["eyes"] == "one red eye and one blue eye"
    assert related_tags([("black hair", 0.3), ("long hair", 0.9), ("cat ears", 0.2), ("very long hair", 0.3)]) == [
        "long hair", "black hair"]


def test_shipped_table():
    cl._table.cache_clear()
    rows, _ = cl._table()
    assert len(rows) > 30000
    assert cl.describe_characters("fujiwara no mokou, houraisan kaguya") == (
        "Fujiwara no Mokou has very long white hair, red eyes. "
        "Houraisan Kaguya has very long black hair, hime cut, red eyes.")
