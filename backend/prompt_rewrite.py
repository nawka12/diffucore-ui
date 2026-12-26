"""Turn an Anima prompt into sentences: what "→ Sentences" does.

Quality, date, safety and ``@artist`` tags have no words in a sentence, so they stay
in front as typed (Anima's card allows it). The rest goes to the LM in plain words,
and what comes back is checked against the prompt.
"""

from __future__ import annotations

import re
from typing import Callable

from character_looks import _COLOR, TYPED, find_characters, named_looks, split_prompt
from danbooru_tags import GENERAL, IN_WORDS, SERIES, vocabulary
from diffucore.conditioning.emphasis import parse_emphasis
from tag_suggest import _QUALITY

_LEAD = re.compile(rf"@|{_QUALITY.pattern}|[\w ]*\b(?:quality|aesthetic)$|(?:anime screenshot|official art|jpeg artifacts|"
                   r"\d+k)$|(?:highly|ultra|extremely|very|insanely)[ -]detailed\b")
_NUMBERS = {"1": "a", "2": "two", "3": "three", "4": "four", "5": "five", "6+": "many"}
_COUNT = re.compile(r"(\d\+?)(girl|boy|other)s?$")
# "1boy, adult man" is one person: "a boy" next to "adult man" would be read as two.
_GROWN = {"girl": re.compile(r"\b(?:wom[ae]n|adult female|mature female|milf|lady|adults?|aged up)\b"),
          "boy": re.compile(r"\b(?:m[ae]n|adult male|mature male|dilf|salaryman|adults?|aged up)\b")}
_YOUNG = re.compile(r"\b(?:child(?:ren)?|kids?|baby|toddler|loli|shota|teen(?:age\w*|s)?|young(?:er)?|little (?:girl|boy)s?)\b")
_PLURAL = {"person": "people", "woman": "women", "man": "men"}
_SAME = {"woman": {"woman", "adult woman", "adult female", "adult"}, "man": {"man", "adult man", "adult male", "adult"}}
_SHUT_EYES = re.compile(r"\bclosed eyes\b|\beyes\b(?: \w+){0,2} (?:closed|shut)\b")
_SEPARATOR = re.compile(r"[,，、\n]|[.!?;](?=\s)|\.$")


def in_brackets(prompt: str) -> set[int]:
    """The positions inside parentheses, where a prompt is not cut."""
    inside, stack = set(), []
    for i, c in enumerate(prompt):
        if c == "(":
            stack.append(i)
        elif c == ")" and stack:
            inside.update(range(stack.pop(), i))
    return inside


def _chunks(prompt: str) -> list[tuple[str, str]]:
    """``(tag or clause, the separator after it)``; none is cut inside parentheses."""
    inside, out, start = in_brackets(prompt), [], 0
    for m in _SEPARATOR.finditer(prompt):
        if m.start() not in inside:
            out.append((prompt[start:m.start()].strip(), m[0]))
            start = m.end()
    return [(c, s) for c, s in [*out, (prompt[start:].strip(), "")] if c]


def _is_lead(chunk: str) -> bool:
    pieces = split_prompt(chunk)
    return bool(pieces) and all(_LEAD.match(p) for p in pieces)


def _grown(prompt: str) -> set[str]:
    """Which of "girl" and "boy" the prompt's other tags call grown up."""
    low = prompt.lower().replace("_", " ")
    return set() if _YOUNG.search(low) else {who for who, says in _GROWN.items() if says.search(low)}


def _in_words(tag: str, grown: set[str] = frozenset()) -> str:
    """A tag as a sentence would say it, or "" where it wouldn't."""
    tag = tag.replace("_", " ").strip()
    low = tag.lower()
    count = _COUNT.match(low)
    if count:
        n, who = _NUMBERS.get(count[1], count[1]), {"other": "person"}.get(count[2], count[2])
        if who in grown:
            who = {"girl": "woman", "boy": "man"}[who]
        return f"{n} {who}" if n == "a" else f"{n} {_PLURAL.get(who, who + 's')}"
    if low == "solo":
        return ""
    tag = re.sub(r" \((?:medium|symbol|object|style|animal|food|flower)\)$", "", tag)
    return IN_WORDS.get(low, tag if re.search(r"\w", tag) else "")


def split_lead(prompt: str) -> tuple[str, str]:
    """``(what stays as typed, the rest in plain words)``."""
    lead, body, grown = [], [], _grown(prompt)
    for chunk, sep in _chunks(prompt):
        if _is_lead(chunk):
            lead.append(chunk)
            continue
        for part in parse_emphasis(chunk)[0].split(","):
            if _is_lead(part):
                lead.append(part.strip())
            elif words := _in_words(part, grown):
                body.append((words, sep))
    names, vocab = [w.lower() for w, _ in body], vocabulary()
    same = set().union(*(tags for who, tags in _SAME.items() if f"a {who}" in names))

    def said(i: int, name: str) -> bool:
        """"red skirt" already says "skirt", "holding bag" "holding", "cat ears" "animal ears"."""
        return name in names[:i] or name in same or vocab.get(name.replace(" ", "_")) == GENERAL and any(
            n.endswith(" " + name) or (name == "holding" and n.startswith("holding "))
            or (name == "animal ears" and n != name and n.endswith(" ears")) for n in names)

    body = [part for i, part in enumerate(body) if not said(i, names[i])]
    text = "".join(w + (s if s in ".!?;" and s else ",") + " " for w, s in body)
    return ", ".join(lead), text.strip(" ,")


_FILLER = {"the", "and", "with", "from", "her", "his", "their", "she", "girl", "boy", "girls", "boys", "people", "person", "two",
           "three", "four", "five", "many", "background", "scenery", "humans", "holding", "seen", "view",
           "woman", "women", "man", "men"}


def _said(piece: str, sentences: list[str]) -> bool:
    """Whether one of ``sentences`` has all the words of ``piece``, whatever their endings."""
    words = [w for w in re.findall(r"[^\W\d_]{3,}", piece.lower()) if w not in _FILLER]
    stems = [w[:max(3, len(w) - (4 if w.endswith("ing") else 3))] for w in words]
    return any(all(s in sentence for s in stems) for sentence in sentences)


def _problems(source: str, names: list[str], text: str) -> tuple[bool, list[str], list[str], list[str]]:
    """What is wrong with ``text`` as a rewrite of ``source``, worst first: it breaks off
    or repeats itself, characters not named, looks made up, tags left out."""
    known, low = source.lower(), text.lower()
    sentences = re.split(r"(?<=[.!?])\s", low)
    made_up = [m[0] for m in re.finditer(rf"\b({_COLOR})\b[\w\s,-]{{0,20}}\b(?:hair|eyes)\b", low) if m[1] not in known]
    made_up += [m[0] for p in (*TYPED.values(), _SHUT_EYES) if (m := p.search(low)) and not p.search(known)]
    pieces, vocab = list(dict.fromkeys(split_prompt(source))), vocabulary()
    people = find_characters(pieces)
    lost = [p for p in pieces if len(p.split()) <= 5 and p not in people
            and vocab.get(p.replace(" ", "_")) != SERIES and not _said(p, sentences)]
    broken = not re.search(r"[.!?][\"')”’]*$", text) or len(sentences) - len(set(sentences)) > 1
    return (broken, [n for n in names if not _said(n, sentences)],
            list(dict.fromkeys(made_up)), lost)


def to_sentences(prompt: str, describe: Callable[..., list[str]], **kwargs) -> str:
    """``prompt`` said in sentences by ``describe`` (``PromptEnhancer.describe``)."""
    lead, source = split_lead(prompt)
    if not source:
        raise ValueError("Nothing to turn into sentences yet")
    people = named_looks(prompt)
    if len(people) == 1 and people[0][1]:
        source += (" " if source[-1] in ".!?" else ", ") + people[0][1]
        people = [(people[0][0], "")]
    names = [name for name, _ in people]
    known = ", ".join([source, *(looks for _, looks in people if looks)])

    def review(text: str) -> str:
        broken, unnamed, made_up, lost = _problems(known, names, text)
        notes = ["Your text breaks off."] if broken else []
        if unnamed or lost:
            notes.append(f"You left out: {', '.join(unnamed + lost)}.")
        if made_up:
            notes.append(f"The tags do not say: {', '.join(made_up)}.")
        return " ".join([*notes, "Write it again with everything the tags say."]) if notes else ""

    def faults(text: str) -> tuple[int, ...]:
        broken, *lists = _problems(known, names, text)
        return (broken, *map(len, lists))

    text = min(describe(source, characters="; ".join(n + (f" ({looks})" if looks else "") for n, looks in people),
                        review=review, **kwargs), key=faults)
    if faults(text)[0]:
        raise RuntimeError("the model lost the thread. Qwen3-VL-4B or Qwen3.5-9B can do this (Settings > Prompt enhance)")
    return f"{lead}. {text}" if lead else text
