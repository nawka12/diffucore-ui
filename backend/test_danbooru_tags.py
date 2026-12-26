"""The tags a sentence mentions.

    .venv/bin/python -m pytest backend/test_danbooru_tags.py -v
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from danbooru_tags import sentences, tags_in, vocabulary


@pytest.mark.parametrize("text, want", [
    ("She sits by a window with very long, purple hair, reading.",
     ["sitting", "window", "very_long_hair", "long_hair", "purple_hair", "reading"]),
    ("Her hair is pink. She has pink and blue hair.", ["pink_hair", "blue_hair"]),
    ("She holds an open book and looks directly at the viewer.", ["holding_book", "open_book", "looking_at_viewer"]),
    ("They hold hands, seen from the side, smiling.", ["holding_hands", "from_side", "smile"]),
    ("Her mouth is closed. Her eyes are closed.", ["closed_mouth", "closed_eyes"]),
    ("The background is simple and white.", ["simple_background", "white_background"]),
    ("Two girls and a boy make a v sign.", ["2girls", "1boy", "v"]),
    # Not there, or not meant.
    ("A room without a hat, and no humans are present.", ["no_humans"]),
    ("Her fingers rest in the light as she watches, like a sign.", []),
    ("A wolf cut and a black robe.", ["robe"]),
])
def test_tags_in(text, want):
    known = {*vocabulary()} - {"wolf_cut", "black_robe", "indoors"}
    found = tags_in(text, known)
    assert [t for t in found if t in want] == want
    assert not {"ass", "fingering", "wolf", "hat", "light", "sign", "watch", "straight_hair", "one_eye_closed"} & set(found)


def test_names_are_people_not_things():
    known = vocabulary()
    assert tags_in("Fern from Sousou no Frieren reads. Fern smiles.", known) == ["fern_(sousou_no_frieren)", "reading", "smile"]
    assert tags_in("Fern leaves cover the forest.", known)[-1] == "forest"
    assert "fern_(sousou_no_frieren)" not in tags_in("Fern leaves cover the forest.", known)
    assert tags_in("Frieren and Anthy Himemiya hug.", known) == ["frieren", "himemiya_anthy", "hug"]
    assert tags_in("Makise Kurisu from Steins;Gate.", known) == ["makise_kurisu"]


def test_sentences_leaves_tag_lists_alone():
    assert sentences("masterpiece, 1girl, looking at viewer, the legend of zelda, hand on own hip, some unknown words.\nsmile") == []
    assert sentences("1girl, holding a cup, smile") == []
    assert sentences("best quality, @the artist, 1girl. A girl smiles. She sits in a cafe, smile, alone\nhat") == [
        "A girl smiles.", "She sits in a cafe, alone"]
