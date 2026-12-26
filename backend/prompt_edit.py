"""Change a prompt as told: "change her clothes to a maid outfit", "replace the cat with
a dog", "change the character to Fern". What "Change" under the prompt does.

The LM names only the tags and sentences that change, so the rest stays as typed. It
is told who the characters in the request are, and what it says about them is checked
(both from ``character_looks``).
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Callable

from character_looks import _COLOR, TYPED, _display_name, _in_words, _table, find_characters, look_tags, split_prompt
from danbooru_tags import _BETWEEN, CHARACTER, GENERAL, SERIES, _key, _names, _words, sentences, tags_in, vocabulary
from diffucore.pipelines.prompt_enhance import read_edits
from prompt_rewrite import _is_lead, in_brackets

TEMPERATURE = 0.4

_LORA = re.compile(r"<lora:[^>]*>")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\s*\n\s*")
_WEIGHT = re.compile(r"(\(+)(.+?)((?::[\d.]+)?\)+)")
# Never a character on their own ("make it red" is no Pokemon trainer), and what may follow one.
_WORDS = _BETWEEN | {"a", "an", "add", "one", "it", "her", "him", "them", "she", "he", "the", "this", "that", "to", "with", "character", "girl", "boy"}
_SWAP = re.compile(r"\b(?:change|switch|swap|turn|replace|make|become|ganti|ubah|jadi(?:kan|in)?|menjadi)\b", re.I)
_SWAP_WORDS = set("change switch swap turn replace make become set use to into with by be as is the a this that character char girl boy "
                  "woman man person her him it she he them instead of please from now current ganti ubah jadi jadikan jadiin menjadi "
                  "karakter karakternya ke dengan dia tolong".split())
_PEOPLE = re.compile(r"\d\+?(?:girl|boy|other)s?|multiple (?:girls|boys)")
_LOOK = re.compile(rf"(?:light |dark |platinum )?{_COLOR} (?:inner )?(?:hair|eyes)|(?:very |absurdly )?(?:long|short|medium) hair|"
                   r"colored inner hair|hair (?:between eyes|intakes|over (?:one|both) eyes?)|sidelocks|ahoge|slit pupils|mole\b.*|"
                   r"(?!fake )(?:\w+ )?(?:ears|tail|horns?|wings|halo)|dark skin|dark-skinned (?:fe)?male|\w+ breasts|flat chest")
_CLOTHES = re.compile(r"\b(?:cloth\w*|outfit\w*|costume|uniform|dress\w*|wear\w*|baju\w*|pakaian\w*)\b", re.I)
_ABOUT_LEAD = re.compile(r"@|\b(?:artist|quality|score|safe|nsfw|sensitive|explicit|rating|year|newest|masterpiece|remove|delete|hapus)\b", re.I)
_AFTER_NAME = {"wearing", "with", "in", "instead", "and", "from", "but", "as", "on", "at", "holding", "please", "then", "or"}
_FEATURES = re.compile(r"(?:pointy|(?<!pointy )animal|cat|fox|dog|wolf|rabbit|horse|tiger|cow) ears|\b(?:tail|horns?|wings|halo)\b")


def _is_sentence(text: str) -> bool:
    pieces = [p.strip(" .").lower().replace(" ", "_") for p in text.split(",")]
    return bool(sentences(text)) and 3 * sum(p in vocabulary() for p in pieces) <= len(pieces)


class Parts:
    """A prompt's tags and sentences, and everything between them. LoRA tags are
    between: they stay where they are."""

    def __init__(self, prompt: str, request: str = ""):
        self.request = request
        inside = in_brackets(prompt)
        spans, start = [], 0
        for m in [*_LORA.finditer(prompt), None]:
            spans += self._cut(prompt, start, m.start() if m else len(prompt), inside)
            start = m.end() if m else 0
        self.texts = [prompt[a:b] for a, b in spans]
        self.before = prompt[:spans[0][0]] if spans else prompt
        self.after = [prompt[b:n] for (_, b), n in zip(spans, [*(a for a, _ in spans[1:]), len(prompt)])]
        self.is_sentence = [_is_sentence(t) for t in self.texts]
        self.tagged = any(not s and not _is_lead(t) for t, s in zip(self.texts, self.is_sentence))
        self._weights = [m if (m := _WEIGHT.fullmatch(t)) and self._even(m[2]) else None for t in self.texts]
        self.shown = [" ".join((m[2] if m else t).replace("\\(", "(").replace("\\)", ")").split())
                      for t, m in zip(self.texts, self._weights)]

    @staticmethod
    def _even(text: str) -> bool:
        return text.count("(") == text.count(")")

    @staticmethod
    def _cut(prompt: str, start: int, end: int, inside: set[int]) -> list[tuple[int, int]]:
        def split(pattern: re.Pattern, a: int, b: int) -> list[tuple[int, int]]:
            cuts = [m for m in pattern.finditer(prompt, a, b) if m.start() not in inside]
            return list(zip([a, *(m.end() for m in cuts)], [*(m.start() for m in cuts), b]))

        out = []
        for a, b in split(_SENTENCE_END, start, end):
            whole = _is_sentence(prompt[a:b])
            for a, b in [(a, b)] if whole else split(re.compile("[,，、]"), a, b):
                text = prompt[a:b].rstrip() if whole else re.sub(r"(?<![.])[.\s]*$", "", prompt[a:b])
                if text.strip():
                    out.append((b - len(prompt[a:b].lstrip()), a + len(text)))
        return out

    def with_edits(self, changed: dict[int, str], added: list[str]) -> str:
        out: list[list[str]] = []
        lead = self.before
        kept = {t.lower() for i, t in enumerate(self.shown) if i not in changed and not self.is_sentence[i]}
        for i, (text, gap) in enumerate(zip(self.texts, self.after)):
            if i in changed:
                text = self._new(i, changed[i], kept)
            if text:
                out.append([text, gap])
            elif not out:
                lead += "".join(_LORA.findall(gap))
            elif re.search(r"[.\n<]", gap) or i == len(self.texts) - 1:
                out[-1][1] = gap if not _LORA.search(out[-1][1]) else out[-1][1].rstrip(", ") + gap
        tags = [i for i, (t, _) in enumerate(out) if not _is_sentence(t)]
        for new in added:
            if _is_sentence(new) or not tags:
                new = new[:1].upper() + new[1:] + ("" if new[-1] in ".!?" else ".")
                if out:
                    out[-1][1] = (out[-1][1].rstrip() or ("" if out[-1][0][-1] in ".!?" else ".")) + " "
                out.append([new, ""])
            elif new := self._tags(new, kept):
                out.insert(tags[-1] + 1, [new, out[tags[-1]][1]])
                out[tags[-1]][1] = ", "
                tags.append(tags[-1] + 1)
        return (lead + "".join(t + gap for t, gap in out)).strip()

    def find(self, edits: dict[str, str], added: list[str]) -> tuple[dict[int, str], list[str]]:
        """Which part each edit is about. In a prompt with tags for what is in the image,
        one about none of them is added, unless others did find their part."""
        where = {f"s{n}": i for n, i in enumerate((i for i, s in enumerate(self.is_sentence) if s), 1)}
        where = {t.lower(): i for i, t in reversed(list(enumerate(self.shown)))} | where
        changed, extra = {}, []

        def cut(new: str) -> str:   # a small LM may not find the end of its tags
            return new if _is_sentence(new) else ",".join(new.split(",")[:10])

        for old, new in edits.items():
            old, new = old.lower().strip(" .\""), new if re.fullmatch(r"[Ss]\d+", old) else cut(new)
            # "black robe, white dress -> maid" is about two.
            at = [where[old]] if old in where else [where[t] for t in map(str.strip, old.split(",")) if t in where]
            for i in at:
                changed[i], new = new, ""
            extra += [new] if new else []
        if not _ABOUT_LEAD.search(self.request):
            changed = {i: new for i, new in changed.items() if not _is_lead(self.texts[i])}
        if _CLOTHES.search(self.request):   # LMs take the staff away with the robe
            changed = {i: new for i, new in changed.items() if new or not self.shown[i].lower().startswith("holding ")
                       or set(_key(self.shown[i])[1:]) & set(_key(self.request))}
        return {i: new for i, new in changed.items() if new != self.shown[i]}, list(map(cut, added if changed or not self.tagged else extra + added))

    def _new(self, i: int, new: str, kept: set[str]) -> str:
        if self.is_sentence[i] or _is_sentence(new):
            return new if not new or new[-1] in ".!?" or self.texts[i][-1] not in ".!?" else new + "."
        new = self._tags(new.rstrip("."), kept, _is_character(self.shown[i]))
        weight = self._weights[i]
        return weight[1] + new + weight[3] if weight and new else new

    def _tags(self, new: str, kept: set[str], for_character: bool = False) -> str:
        """``new`` without the tags the prompt has already, characters by their Danbooru name."""
        out = []
        for tag in (t.strip() for t in new.split(",")):
            # "storm" is weather, unless it takes a character's place or the request says "to storm".
            if for_character or re.search(rf"\b(?:to|into|with|as|be|by|character) {re.escape(tag)}\b", self.request, re.I):
                tag = _character_tag(tag) or tag
            if tag and tag.lower() not in kept:
                kept.add(tag.lower())
                out.append(tag)
        return ", ".join(out)


@lru_cache(maxsize=1)
def _rank() -> dict[str, int]:
    """tag -> its place in the list, which runs from the most used down."""
    return {tag: i for i, tag in enumerate(vocabulary())}


@lru_cache(maxsize=1)
def _by_word() -> dict[str, str]:
    """"miku" -> hatsune_miku: the most used character with that word in the name."""
    out: dict[str, str] = {}
    for words, tags in _names().items():
        for tag in tags:
            if len(words) > 1 and vocabulary()[tag] == CHARACTER:
                for w in words:
                    out[w] = min(out.get(w, tag), tag, key=_rank().__getitem__)
    for alias, tag in _table()[1].items():   # bocchi_(bocchi_the_rock!)
        if (w := re.sub(r"_\(.*", "", alias)) and "_" not in w and tag in _rank():
            out[w] = min(out.get(w, tag), tag, key=_rank().__getitem__)
    return out


def _is_character(tag: str) -> bool:
    return bool(find_characters([tag.lower()])) or vocabulary().get(tag.lower().replace(" ", "_")) == CHARACTER


def _character_tag(name: str) -> str:
    """"Fern" -> "fern (sousou no frieren)": the most used character of that name, "" if
    it is a tag already or better known as something else."""
    plain, rank = name.lower().replace(" ", "_"), _rank()
    if plain in rank and vocabulary()[plain] != GENERAL:
        return ""
    key = _key(re.sub(r"\(.*", "", name))
    best = min((t for t in _names().get(key, ()) if vocabulary()[t] == CHARACTER), key=rank.__getitem__, default="")
    known = _by_word().get(plain, "")
    if known and rank[known] * 5 < rank.get(best, len(rank)):
        best = known
    series = re.search(r"\(([^()]+)\)$", name)
    if not best or rank.get(plain, len(rank)) < rank[best] or series and _key(series[1]) != _key(best.partition("(")[2]):
        return ""
    return best.replace("_", " ")


def _characters(prompt: str) -> set[str]:
    """The ones in the looks table that a prompt's tags and sentences name."""
    names = [*find_characters(split_prompt(prompt)).values(), *tags_in(prompt, vocabulary())]
    return {t for t in names if t in _table()[0]}


def _stated_looks(text: str) -> dict[str, set[str]]:
    """What ``text`` says about anyone's hair, eyes and animal parts."""
    low = text.lower().replace("_", " ")
    return {"color": set(re.findall(rf"\b({_COLOR})\b(?=[\w\s-]{{0,25}}\bhair\b(?! (?:ribbon|bow|ornament|flower|clip|pin|band)))", low)),
            "eyes": set(re.findall(rf"\b({_COLOR})\b(?= eyes?\b)", low)),
            "style": {m[0] for m in TYPED["style"].finditer(low)},
            "features": {m[0] for m in _FEATURES.finditer(low)}}


def _series(tag: str) -> str:
    named = re.search(r"\(([^()]+(?:\(series\))?)\)$", tag)
    return named[1] if named and vocabulary().get(named[1]) == SERIES else _table()[0].get(tag, {}).get("series", "")


def _facts(tag: str) -> str:
    """"gojo satoru from jujutsu kaisen: 1boy, short white hair, blue eyes"."""
    row = _table()[0].get(tag, {})
    facts = ", ".join(filter(None, (row.get("gender"), row and _in_words(row))))
    series = _series(tag)
    return (tag + (f" from {series}" if series else "") + (f": {facts}" if facts else "")).replace("_", " ")


def _asked_for(request: str, prompt: str) -> list[str]:
    """The characters ``request`` wants in, by table tag."""
    if re.search(r"\bcosplay", request, re.I):
        return []
    words, out, i = re.findall(r"[^\s,;]+", request.lower().rstrip(".!? ")), [], 0
    here = _characters(prompt)
    while i < len(words):
        for n in range(min(6, len(words) - i), 0, -1):
            name = " ".join(words[i:i + n])
            # "a storm", "the white dress", "miku's hat", "from re:zero"
            if {words[i], words[i + n - 1]} & _WORDS or name.endswith("s") and name[-2:-1] in "'’" or (
                    words[i - 1:i] and words[i - 1] in ("a", "an", "from")):
                continue
            tag = next(iter(find_characters([name]).values()), "") or _character_tag(name).replace(" ", "_")
            rank = _rank().get(name.replace(" ", "_"), len(_rank())) if n == 1 and vocabulary().get(name) == GENERAL else len(_rank())
            alone = n > 1 or i + 1 == len(words) or words[i + 1] in _AFTER_NAME
            if tag and alone and _rank().get(tag, len(_rank())) < rank:
                out += [tag] if tag not in here else []
                i += n - 1
                break
        i += 1
    return list(dict.fromkeys(out))


def _is_look(tag: str) -> bool:
    return bool(_LOOK.fullmatch(tag) or TYPED["style"].search(tag) and "ribbon" not in tag)


def _swap(parts: Parts, request: str) -> tuple[dict[int, str], bool] | None:
    """One character for another in the tags, from the tables: ``(what changes, whether
    that is all the request asks for)``. None when it asks for something else, or it
    isn't clear who goes."""
    asked = _asked_for(request, ", ".join(parts.shown))
    if len(asked) != 1:
        return None
    new, words = asked[0], set(_key(request))
    tags = [(i, t) for i, (text, s) in enumerate(zip(parts.shown, parts.is_sentence)) if not s for t in split_prompt(text)]
    everyone = find_characters([t for _, t in tags])
    everyone |= {t: t.replace(" ", "_") for _, t in tags if t not in everyone and _is_character(t)}
    named = [t for t in everyone.values() if words & set(_key(re.sub(r"\(.*", "", t)))]
    old = {_display_name(t) for t in named or everyone.values()}
    counts = [t for _, t in tags if _PEOPLE.fullmatch(t)]
    alone = len(counts) < 2 and counts != ["multiple girls"] and not any(c[0] in "23456" for c in counts)
    if len(old) > 1 or not old and not (alone and counts) or not _only_swap(_up_to(request, new), [new, *everyone.values()]):
        return None
    gone = {p: t for p, t in everyone.items() if _display_name(t) in old}
    stay = [t for p, t in everyone.items() if p not in gone]
    row = _table()[0].get(new, {})
    gender = row.get("gender")
    if not alone and gender and any(_table()[0].get(t, {}).get("gender") not in ("", gender) for t in gone.values()):
        return None
    old_series = {_series(t).replace("_", " ") for t in gone.values()} - {_series(t).replace("_", " ") for t in stay}
    series, name = _series(new).replace("_", " "), new.replace("_", " ")
    costume = any("fake animal" in t or "bunny" in t for _, t in tags)
    kinds = {t: "name" if t in gone else "series" if vocabulary().get(t.replace(" ", "_")) == SERIES and (alone or t in old_series)
             else "look" if _is_look(t) and not (costume and t.endswith(("ears", "tail"))) and (alone or t in look_tags(", ".join(gone)) and t not in look_tags(", ".join(stay)))
             else "" for _, t in tags}
    has = set(kinds.values())
    if "series" not in has and series and "(" not in name:
        name += f", {series}"
    rest = [t for t in kinds if alone and not kinds[t]]   # "closed eyes" leaves out their color
    put = {"name": [name], "series": [series], "look": look_tags(", ".join([new, *rest])) if row else []}
    out: dict[int, list[str]] = {}
    touched = {i for i, t in tags if kinds[t] or alone and t in ("1girl", "1boy") and (not gone or gender not in (None, "", t))}
    for i, t in tags:
        kind = kinds[t]
        if kind:
            out.setdefault(i, []).extend(put.pop(kind, []))
        elif t in ("1girl", "1boy") and alone:
            out.setdefault(i, []).append(gender or t)
            if not gone:
                out[i] += put.pop("name", [])
        else:
            out.setdefault(i, []).append(t)
    return {i: ", ".join(filter(None, out[i])) for i in touched}, _only_swap(request, [new, *everyone.values()])


def _up_to(request: str, character: str) -> str:
    """The part of ``request`` that ends in ``character``: "change to saber" of "make it
    night and change to saber wearing armor"."""
    names = {w for n in (character, *_table()[0].get(character, {}).get("aliases", "").split()) for w in _key(re.sub(r"\(.*", "", n))}
    words = _words(request.lower())
    end = next((i for i, w in enumerate(words) if w in names), len(words) - 1)
    while words[end + 1:end + 2] and words[end + 1] in names:
        end += 1
    start = max((i + 1 for i, w in enumerate(words[:end]) if w in (",", ".", ";", "and", "then", "dan", "terus")), default=0)
    return " ".join(words[start:end + 1])


def _only_swap(request: str, characters: list[str]) -> bool:
    """Whether ``request`` is nothing but "change it to that character"."""
    names = [n for t in characters for n in (t, _series(t), *_table()[0].get(t, {}).get("aliases", "").split())]
    return bool(_SWAP.search(request)) and not set(_words(request.lower())) - _SWAP_WORDS - {w for n in names for w in _key(n)} - set(",.!?;:")


def _problems(prompt: str, result: str, request: str, asked: list[str]) -> list[str]:
    """What ``result`` gets wrong about the characters who came in, and what the tags
    dropped that a sentence still has."""
    old, now, out = _characters(prompt), _characters(result), []
    text = " ".join(_words(result)).lower()
    for t in old | now | set(asked):   # "Sousou no Frieren" is not Frieren
        text = text.replace(" ".join(_key(_series(t))) or "\n", "")
    out += [f"{_display_name(t)} is missing." for t in asked if not set(_key(_display_name(t))) <= set(text.split())]
    if asked and len(old) == 1 and _SWAP.search(request):
        out += [f"{_display_name(t)} is still there." for t in old if set(_key(_display_name(t))) & set(text.split())]
    if now - old:
        mine, asks = _stated_looks(", ".join(_in_words(_table()[0][t]) for t in now)), _stated_looks(request)
        noun = {"color": " hair", "eyes": " eyes"}
        wrong = [w + noun.get(kind, "") for kind, words in _stated_looks(result).items() for w in sorted(words)
                 if mine[kind] and w not in mine[kind] | asks[kind]]
        out += [f"Wrong: {', '.join(wrong)}. {'; '.join(_facts(t) for t in sorted(now - old))}."] if wrong else []
    before, after = Parts(prompt), Parts(result)
    if asked and _only_swap(request, [*asked, *old]):
        left_out = _SWAP_WORDS | _BETWEEN | {"hair", "eyes"} | {w for t in old for w in _key(f"{t} {_series(t)} {_in_words(_table()[0][t])}")}
        dropped = [w for t, s in zip(before.shown, before.is_sentence) if s for w in _key(t)
                   if w not in left_out and len(w) > 3 and not re.search(rf"\b{re.escape(w[:4])}", result.lower())]
        out += [f"The sentence must still mention: {', '.join(dropped)}."] if dropped else []
    kept = {t.split()[-1].lower() for t, s in zip(after.shown, after.is_sentence) if not s}
    lost = {t.split()[-1].lower() for t, s in zip(before.shown, before.is_sentence) if not s} - kept
    for text in (t for t, s in zip(after.shown, after.is_sentence) if s and t in before.shown):
        stale = [w for w in sorted(lost) if len(w) > 2 and re.search(rf"\b{re.escape(w)}\b", text.lower())]
        out += [f"This sentence still says {', '.join(stale)}: {text}"] if stale else []
    return out


def swap_character(prompt: str, request: str) -> str:
    """``prompt`` with the character ``request`` wants, "" where that takes an LM."""
    parts = Parts(prompt, request)
    swap, only = _swap(parts, request) or ({}, False)
    return parts.with_edits(swap, []) if swap and only and not any(parts.is_sentence) else ""


def edit_prompt(prompt: str, request: str, revise: Callable[..., list[str]], **kwargs) -> str:
    """``prompt`` changed as ``request`` says by ``revise`` (``PromptEnhancer.revise``)."""
    request = " ".join(request.split())
    if swapped := swap_character(prompt, request):
        return swapped
    parts = Parts(prompt, request)
    swap, only = _swap(parts, request) or ({}, False)
    said = [t for t, s in zip(parts.shown, parts.is_sentence) if s]
    asked = _asked_for(request, prompt)
    nothing = "That changes nothing in the prompt" + (f": it is all in the sentences, S1 to S{len(said)}." if said and not parts.tagged else ".")

    def result(text: str) -> str:
        changed, added = parts.find(*read_edits(text))
        if only or not parts.tagged and _only_swap(request, [*asked, *_characters(prompt)]):
            changed, added = {i: t for i, t in changed.items() if parts.is_sentence[i]}, []
        return parts.with_edits(changed | swap, added)

    no_tags = "The tags must say it too."

    def problems(text: str) -> list[str]:
        new = result(text)
        if new == prompt.strip():
            return [nothing]
        changed, added = parts.find(*read_edits(text))
        removed = [parts.shown[i] for i, t in changed.items() if not t and i not in swap]
        silent = parts.tagged and not added and not swap and all(parts.is_sentence[i] for i in changed)
        many = len(removed) > 2 and not _CLOTHES.search(request) and not only
        return _problems(prompt, new, request, asked) + (
            [f"You removed {', '.join(removed)}. Keep each one that still fits the request."] if many else []) + (
            [no_tags] if silent else [])

    def review(text: str) -> str:
        found = problems(text)
        return " ".join([*found, "Write the lines for everything that changes again, with that put right."]) if found else ""

    drafts = revise(", ".join(t for t, s in zip(parts.shown, parts.is_sentence) if not s), said, request,
                    characters="; ".join(map(_facts, asked)), review=review, temperature=TEMPERATURE, **kwargs)
    if no_tags in problems(drafts[0]):   # the second may have only the tags
        drafts = [*drafts, "\n".join(drafts)]
    # The later one, if they are equally good.
    best = result(min(reversed(drafts), key=lambda text: (problems(text) == [nothing], len(problems(text)))))
    if best == prompt.strip():
        raise RuntimeError("the model found nothing to change. Try saying it another way")
    return best
