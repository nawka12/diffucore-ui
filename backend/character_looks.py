"""What the characters named in a prompt look like, for Enhance on Anima.

The table is ``character_looks.csv`` (see ``build_tag_data.py``): hair, eyes,
ears, tail, horns, wings and dark skin, never clothes.
"""

from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path

from diffucore.conditioning.emphasis import parse_emphasis

TABLE = Path(__file__).with_name("character_looks.csv")

_COLOR = (r"(?:black|brown|blonde?|red|pink|purple|blue|aqua|green|white|gr[ea]y|silver|orange|yellow|"
          r"multicolored|two-tone|gradient|streaked|rainbow|split-color)")
# Not "red hair ribbon".
_HAIR = r"hair\b(?! (?:ribbon|bow|ornament|flower|tie|scrunchie|bobble|bell|tube|clip|pin|band))"
# What the prompt says itself, by the table column it overrules.
TYPED = {
    "color": re.compile(rf"\b{_COLOR} {_HAIR}|\bblonde?\b|alternate hair color"),
    "length": re.compile(rf"\b(?:long|short|medium|shoulder-length)\b[\w\s-]*\b{_HAIR}|\bbald\b|"
                         r"alternate hair(?:style| length)"),
    "style": re.compile(r"twintails|ponytail|braid|\bbuns?\b|\bdrills?\b|(?:bob|hime) cut|bangs|updo|side up|"
                        r"hair (?:down|up)\b|(?:wavy|curly|straight|spiked) hair|alternate hairstyle"),
    "eyes": re.compile(rf"\b{_COLOR} eyes?\b|heterochromia|alternate eye color"),
}
_NO_EYES = re.compile(r"closed eyes|eyes closed|covered eyes|no eyes|blindfold|facing away|faceless|head out of frame")
_SMALL_WORDS = {"no", "of", "the", "de", "von", "la"}


@lru_cache(maxsize=1)
def _table() -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """``(tag -> its row, other name -> tag)``."""
    with open(TABLE, newline="", encoding="utf-8") as f:
        rows = {r["tag"]: r for r in csv.DictReader(f)}
    return rows, {a: t for t, r in rows.items() for a in r["aliases"].split() if a not in rows}


def split_prompt(prompt: str) -> list[str]:
    """A prompt's tags and clauses, in lowercase and without prompt syntax."""
    text = parse_emphasis(prompt)[0].lower().replace("_", " ").strip()
    # "k-on!" and "c.c." keep their marks before a comma.
    pieces = (" ".join(p.split()) for p in re.split(r"[,，、\n]|[.!?;](?=\s)|\.$", text))
    return [p for p in pieces if p]


def find_characters(pieces: list[str]) -> dict[str, str]:
    """piece -> table tag, for the pieces that name a known character."""
    rows, aliases = _table()
    names = [p.replace(" ", "_") for p in pieces]
    found = {}
    for piece, name in zip(pieces, names):
        # Danbooru has "himemiya anthy"; "fern, sousou no frieren" is fern_(sousou_no_frieren).
        for tag in (name, name + ".", "_".join(reversed(name.split("_", 1))), *(f"{name}_({s})" for s in names)):
            tag = tag if tag in rows else aliases.get(tag)
            if tag:
                found[piece] = tag
                break
    return found


def typed_looks(pieces: list[str]) -> set[str]:
    """The table's columns the prompt settles itself, eyes it hides included."""
    text = ", ".join(pieces)
    typed = {col for col, pattern in TYPED.items() if any(pattern.search(p) for p in pieces)}
    if _NO_EYES.search(text) or ("from behind" in text and "looking back" not in text):
        typed.add("eyes")
    return typed


def _looks(prompt: str) -> dict[str, dict[str, str]]:
    """Table tag -> its columns, for the characters in ``prompt``. Blank where the
    prompt says it itself (for all of them: whose hair it means is anyone's guess)."""
    pieces = split_prompt(prompt)
    typed = typed_looks(pieces)
    return {tag: {k: "" if k in typed else v for k, v in _table()[0][tag].items()}
            for tag in find_characters(pieces).values()}


def _display_name(tag: str) -> str:
    words = re.sub(r"_\(.*", "", tag).split("_")
    return " ".join(w if i and w in _SMALL_WORDS else w[:1].upper() + w[1:] for i, w in enumerate(words))


def _in_words(look: dict[str, str]) -> str:
    hair = " ".join(filter(None, (look["length"], look["color"] or (look["length"] and "hair"))))
    return ", ".join(p for p in (hair, look["style"], look["eyes"], look["features"]) if p)


def named_looks(prompt: str) -> list[tuple[str, str]]:
    """``("Fern", "long purple hair, blunt bangs, purple eyes")`` for every known
    character in ``prompt``; no looks where the prompt gives them itself."""
    out: dict[str, str] = {}
    for tag, look in _looks(prompt).items():   # "x" and "x (1st costume)" are one person
        out[_display_name(tag)] = out.get(_display_name(tag)) or _in_words(look)
    return list(out.items())


def describe_characters(prompt: str) -> str:
    """"Fern has long purple hair, blunt bangs, purple eyes." for every known
    character in ``prompt``, or ""."""
    return " ".join(f"{name} has {looks}." for name, looks in named_looks(prompt) if looks)


def look_tags(prompt: str) -> list[str]:
    """The same looks as Danbooru tags: "long hair", "purple hair", ..."""
    out = []
    for look in _looks(prompt).values():
        color = look["color"]
        two = re.fullmatch(r"(.+?)(?: hair with| and) (.+?) (inner hair|streaks|hair)", color)
        if two:
            kind = {"inner hair": "colored inner hair", "streaks": "streaked hair", "hair": "two-tone hair"}[two[3]]
            color = f"{two[1]} hair, {two[2]} hair, {kind}"
        eyes = re.sub(r"one (.+) eye and one (.+) eye", r"\1 eyes, \2 eyes, heterochromia", look["eyes"])
        out += [look["length"] and look["length"] + " hair", *color.split(", "), *look["style"].split(", "),
                *eyes.split(", "), *look["features"].split(", ")]
    return list(dict.fromkeys(t for t in out if t))
