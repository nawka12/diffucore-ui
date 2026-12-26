"""What "Tags → Sentences" keeps as typed, what it tells the LM, and what it accepts back.

    .venv/bin/python -m pytest backend/test_prompt_rewrite.py -v
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_rewrite import split_lead, to_sentences


@pytest.mark.parametrize("prompt, lead, rest", [
    (r"masterpiece, score_7, safe, 1girl, @gaou \(umaiyo puyoman\), smile", r"masterpiece, score_7, safe, @gaou \(umaiyo puyoman\)",
     "a girl, smile"),
    ("(best quality, highres:1.2), (@wlop:0.8), 2girls, (blue_eyes:1.4)", "(best quality, highres:1.2), (@wlop:0.8)",
     "two girls, blue eyes"),
    ("best quality, @wlop. Fern reads, alone. It rains.\n1boy", "best quality, @wlop", "Fern reads, alone. It rains. a boy"),
    ("1girl, solo, ;d, ^_^, from behind, watercolor (medium), 6+girls", "",
     "a girl, winking with an open-mouth smile, happy closed eyes, seen from behind, watercolor, many girls"),
])
def test_split_lead(prompt, lead, rest):
    assert split_lead(prompt) == (lead, rest)


def test_said_twice_goes_once_but_no_one_disappears():
    assert split_lead("1girl, skirt, red skirt, holding, holding bag, animal ears, cat ears, maid, maid headdress, cat")[1] == (
        "a girl, red skirt, holding bag, cat ears, maid, maid headdress, cat")
    # "sousou no frieren" does not stand in for frieren.
    assert split_lead("frieren, sousou no frieren")[1] == "frieren, sousou no frieren"


@pytest.mark.parametrize("prompt, rest", [
    ("1boy, adult man, reading", "a man, reading"),
    ("1girl, mature female, 1boy", "a woman, mature female, a boy"),
    ("2girls, 1boy, adults, cafe", "two women, a man, adults, cafe"),
    ("1girl, aged_up, hug", "a woman, aged up, hug"),
    ("1boy, old man, fishing", "a man, old man, fishing"),
    # Never the other way: a child stays one.
    ("1girl, child, adult woman, park", "a girl, child, adult woman, park"),
    ("1girl, snowman, manga", "a girl, snowman, manga"),
])
def test_a_grown_up_is_not_a_second_person(prompt, rest):
    assert split_lead(prompt)[1] == rest


def _describe(*texts):
    """A stand-in LM: gives the next text whenever the review objects."""
    def describe(tags, *, characters, review):
        describe.tags, describe.characters, describe.notes = tags, characters, []
        out = [texts[0]]
        if note := review(texts[0]):
            describe.notes.append(note)
            out += texts[1:2]
        return out
    return describe


def test_one_character_gets_its_looks_as_tags_a_group_in_brackets():
    lm = _describe("Fern from Sousou no Frieren reads. She has long purple hair, blunt bangs and purple eyes.")
    assert to_sentences("safe, 1girl, fern (sousou no frieren), reading", lm).startswith("safe. Fern from")
    assert lm.tags == "a girl, fern (sousou no frieren), reading, long purple hair, blunt bangs, purple eyes"
    assert lm.characters == "Fern" and lm.notes == []
    lm = _describe("x.", "y.")
    to_sentences("2girls, frieren, fern (sousou no frieren)", lm)
    assert lm.characters == ("Frieren (long white hair, twintails, green eyes); "
                             "Fern (long purple hair, blunt bangs, purple eyes)")
    to_sentences(r"hoshimachi suisei, hoshimachi suisei \(1st costume\), blue hair", lm)
    assert lm.characters == "Hoshimachi Suisei"


def test_the_better_text_wins():
    lm = _describe("A girl smiles.", "Fern smiles in a red dress.")
    assert to_sentences("1girl, fern (sousou no frieren), short hair, blue hair, closed eyes, ponytail, red dress, smile", lm) == (
        "Fern smiles in a red dress.")
    assert "You left out: Fern, " in lm.notes[0] and "red dress" in lm.notes[0]
    # The second try made something up: the first stays.
    lm = _describe("A girl smiles.", "A girl with long silver hair smiles in a hat.")
    assert to_sentences("1girl, smile, hat", lm) == "A girl smiles."
    lm = _describe("A girl with long silver hair smiles.", "A girl smiles.")
    assert to_sentences("1girl, smile", lm) == "A girl smiles."
    assert "The tags do not say: " in lm.notes[0]
    # What Qwen3-VL makes of "closed mouth" now and then.
    lm = _describe("A girl reads, mouth closed. Her eyes are closed.", "A girl reads, mouth closed.")
    assert to_sentences("1girl, reading, closed mouth", lm) == "A girl reads, mouth closed."


def test_a_broken_text_never_replaces_the_prompt():
    loop = "A girl smiles. " + "She is lively. " * 9
    for bad in ("A girl and her friend Fujiwara no M", loop.strip()):
        with pytest.raises(RuntimeError, match="Settings"):
            to_sentences("1girl, smile", _describe(bad, bad))
        assert to_sentences("1girl, smile", _describe(bad, "A girl smiles.")) == "A girl smiles."
    assert to_sentences('1girl, sign with text "HI"', _describe("A girl holds a sign with text “HI.”"))
    with pytest.raises(ValueError):
        to_sentences("masterpiece, @wlop", _describe("x."))
