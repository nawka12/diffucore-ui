"""The Danbooru tag list, and the tags a sentence mentions: "Fern sits by a window with
long purple hair" has sitting, window, long_hair and purple_hair.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Container, Iterator

VOCABULARY = Path(__file__).with_name("danbooru_tags.csv")
GENERAL, SERIES, CHARACTER = "0", "3", "4"

# Tags whose own words don't work in a sentence.
IN_WORDS = {
    "from behind": "seen from behind", "from below": "seen from below", "from above": "seen from above",
    "from side": "seen from the side", "full body": "full-body view", "upper body": "upper-body view",
    "closed mouth": "mouth closed", "v": "v sign",
    ":d": "open-mouth smile", ";d": "winking with an open-mouth smile", ":3": "cat-like smile", ":p": "tongue out",
    ":o": "surprised open mouth", ":<": "small frown", ";)": "winking", ":)": "smile", ":(": "frown",
    "^ ^": "happy closed eyes", "> <": "eyes squeezed shut", "+ +": "sparkling eyes", "@ @": "dizzy eyes",
    "= =": "tired half-closed eyes", "...": "speechless", "!": "surprised", "?": "puzzled",
}

# Left out of tags and sentences alike: "looks at the viewer", "hand on own hip".
_SMALL = {"a", "an", "the", "her", "his", "their", "its", "own"}
# May stand inside a tag: "long PURPLE hair", "holding an OPEN book", "looks DIRECTLY at the viewer".
_BETWEEN = {"black", "brown", "blonde", "red", "pink", "purple", "blue", "aqua", "green", "white", "grey", "gray", "silver",
            "orange", "yellow", "dark", "light", "bright", "pale", "long", "short", "medium", "length", "small", "large", "big",
            "very", "open", "closed", "frilled", "single", "wide", "simple", "plain", "resting", "rests", "falls", "falling",
            "directly", "straight"}
_JOINS = {",", "and"}   # the same, before another such word: "pink and blue hair"
_VERBS = {v + end: g for v, g in {
    "sit": "sitting", "stand": "standing", "kneel": "kneeling", "squat": "squatting", "sleep": "sleeping", "walk": "walking",
    "run": "running", "jump": "jumping", "read": "reading", "write": "writing", "eat": "eating", "laugh": "laughing",
    "sing": "singing", "dance": "dancing", "swim": "swimming", "ride": "riding", "hold": "holding", "look": "looking",
    "lean": "leaning", "stare": "staring", "talk": "talking", "shout": "shouting", "scream": "screaming", "pray": "praying",
    "yawn": "yawning", "climb": "climbing"}.items() for end in ("", "s")}
_VERBS |= {"cry": "crying", "cries": "crying", "lies": "lying", "seated": "sitting", "hugging": "hug", "smiling": "smile",
           "blushing": "blush", "grinning": "grin", "smirking": "smirk", "frowning": "frown", "pouting": "pout",
           "kissing": "kiss", "sighing": "sigh", "sweating": "sweat", "reflecting": "reflection", "reflects": "reflection"}
# Tags that mostly mean something else in a sentence, when alone.
_EVERYDAY = set(
    "abstract back band bored bound broken can cast caught center child cold contrast costume counter cover crack crazy "
    "cut cuts damaged dark dated energy everyone fading falling family fat figure flashing floating focus friends giving height "
    "hiding hole hot interior invisible key land light lights lock map medieval name nature net old outline pain "
    "painterly path patterned people point pointing record recording remembering screen sign sketch space spill "
    "spirit split square stats stream string stuck surrounded symmetry tag tall thread torn touch track truth waving watch "
    "waves what yes blending breaking spilling dissolving expressions".split())
_NOT = {"no", "without", "not", "never"}
_NUMBERS = {"a": "1", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5"}
_COUNTED = re.compile(r"\b(a|one|two|three|four|five) (?:young |little )?(girl|boy)(s?)\b", re.I)
_SENTENCE = re.compile(r"\b(?:an?|the|her|his|their|its|she|he|they|it|is|are)\b", re.I)


@lru_cache(maxsize=1)
def vocabulary() -> dict[str, str]:
    """tag -> its Danbooru category (general, series, character)."""
    with open(VOCABULARY, newline="", encoding="utf-8") as f:
        return {r[0]: r[1] for r in csv.reader(f)}


def _words(text: str) -> list[str]:
    """Words as written, and the punctuation that parts them."""
    text = re.sub(r"['’]s\b", "", text).replace("_", " ")
    text = _COUNTED.sub(lambda m: f"{_NUMBERS[m[1].lower()]}{m[2]}{m[3]}", text)
    text = re.sub(r"\b(eyes|mouth)(?: is| are)? (closed|open)\b", r"\2 \1", text)
    text = re.sub(r"\beye is closed\b", "eye closed", text)
    text = re.sub(r"\bbackground is (\w+)(?: and (\w+))?", lambda m: " , ".join(f"{w} background" for w in m.groups() if w), text)
    return [w for w in re.findall(r"[^\W_]+|[,.!?;:]", text) if w.lower() not in _SMALL]


def _key(tag: str) -> tuple[str, ...]:
    return tuple(w.lower() for w in _words(tag) if w[0].isalnum())


@lru_cache(maxsize=1)
def _names() -> dict[tuple[str, ...], list[str]]:
    """The words of every character's and series' name, series suffix aside -> its tags."""
    names = defaultdict(list)
    for tag, kind in vocabulary().items():
        if kind != GENERAL and (key := _key(re.sub(r"_\(.*", "", tag))):
            names[key].append(tag)
            if kind == CHARACTER and len(key) == 2:
                names[key[::-1]].append(tag)
    return names


def _find_names(words: list[str]) -> tuple[list[str], set[int]]:
    """``(character tags, the words that belong to names)``."""
    low, text, tags, used = [w.lower() for w in words], " ".join(words).lower(), [], set()
    for i, word in enumerate(words):
        if i in used or not word[0].isupper():
            continue
        for n in range(min(6, len(words) - i), 0, -1):
            # "Fern" may be the plant, unless her series is named too.
            hits = [t for t in _names().get(tuple(low[i:i + n]), ())
                    if (s := re.search(r"\(([^()]+)\)$", t)) is None or " ".join(_key(s[1])) in text]
            sure = n > 1 or (i and words[i - 1] not in ".!?") or vocabulary().get(low[i]) != GENERAL or any("(" in t for t in hits)
            if hits and sure:
                used.update(range(i, i + n))
                tags += [t for t in hits if vocabulary()[t] == CHARACTER]
                break
    return tags, used


@lru_cache(maxsize=1)
def _index() -> tuple[dict[tuple[str, ...], str], set[tuple[str, ...]]]:
    """``(words -> the general tag they make, every beginning of those)``."""
    index: dict[tuple[str, ...], str] = {}
    for tag, kind in vocabulary().items():
        if kind == GENERAL and (key := _key(tag)) and (len(key) > 1 or len(key[0]) > 2 and key[0] not in _EVERYDAY):
            index.setdefault(key, tag)
    for tag, words in IN_WORDS.items():
        if len(key := _key(words)) > 1:
            index.setdefault(key, tag.replace(" ", "_"))
    return index, {k[:n] for k in index for n in range(1, len(k))}


def _at(words: list[str], i: int, key: tuple[str, ...] = ()) -> Iterator[tuple[int, str]]:
    """``(end, tag)`` of every tag that starts at ``words[i]``."""
    if i == len(words):
        return
    (index, starts), word = _index(), words[i]
    for form in {word, _VERBS.get(word, word)}:
        if (*key, form) in starts:
            yield from _at(words, i + 1, (*key, form))
    for form in (word, _VERBS.get(word, ""), word[:-1] if word.endswith("s") and word not in _BETWEEN else ""):
        if (*key, form) in index:
            yield i + 1, index[(*key, form)]
            break
    if key and (word in _BETWEEN or word in _JOINS and words[i + 1:i + 2] and words[i + 1] in _BETWEEN):
        yield from _at(words, i + 1, key)


def tags_in(text: str, known: Container[str]) -> list[str]:
    """The tags from ``known`` that the sentences in ``text`` mention, characters first."""
    written = _words(text)
    people, named = _find_names(written)
    words = ["" if i in named else w.lower() for i, w in enumerate(written)]
    long, short, used = [], [], set()
    for i, word in enumerate(words):
        if not word or _NOT & set(words[max(0, i - 2):i]):
            continue
        for end, tag in _at(words, i):
            if end > i + 1:
                long.append((i, tag))
                # A "wolf cut" is no wolf, but a "black robe" is a robe.
                used.update(range(i, end if tag in known else end - 1))
            elif not (written[i].istitle() and i and written[i - 1] not in ".!?"):   # else part of a name
                short.append((i, tag))
    found = sorted(long + [(i, t) for i, t in short if i not in used])
    return [t for t in dict.fromkeys(people + [t for _, t in found]) if t in known]


def sentences(prompt: str) -> list[str]:
    """The parts of ``prompt`` that are sentences, without the tags and ``@artist`` among
    them. "holding a cup" in a list of tags is not one."""
    out = []
    for part in re.split(r"(?<=[.!?])\s+|\n", prompt):
        pieces = [p.strip() for p in part.split(",") if p.strip()]
        rest = [p for p in pieces if not p.startswith("@") and p.strip(".").lower().replace(" ", "_") not in vocabulary()]
        short = len(rest) == len(pieces) and part.rstrip()[-1:] in tuple(".!?")
        if any(_SENTENCE.search(p) and (short or len(p.split()) > 4) for p in rest):
            out.append(", ".join(rest))
    return out
