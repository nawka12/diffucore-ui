"""More Danbooru tags for an Anima prompt: what "+ Tags" adds.

TIPO v2.1 proposes them; this module tells it what the prompt says and keeps the
proposals that are real tags and don't argue with the prompt. Known characters get
their hair, eyes and so on from ``character_looks`` instead.
"""

from __future__ import annotations

import re
from typing import Callable

import torch

from character_looks import TYPED, find_characters, look_tags, split_prompt, typed_looks
from danbooru_tags import CHARACTER, GENERAL, SERIES, tags_in, vocabulary
from diffucore import load_tag_suggester
from diffucore.runtime import DevicePolicy

# Kohaku License 1.0: fetched by whoever uses it, never shipped.
REPO_ID = "KBlueLeaf/TIPO-v2.1-1B-A200M"
REVISION = "f5a318524a4ab30cdbbf51816cf406170f454e65"
MAX_TAGS = 15

# Anima's own leading tags; TIPO has other words for them.
_QUALITY = re.compile(r"(?:masterpiece|(?:best|great|good|normal|low|worst) quality|score \d.*|year \d+|newest|recent|"
                      r"mid|early|old|highres|absurdres|safe|sensitive|nsfw|questionable|explicit)$")
_COUNT = re.compile(r"\d\+?(?:girl|boy|other)s?$|multiple (?:girls|boys|others)$|solo(?: focus)?$|no humans$")
_ONE_PERSON = re.compile(r"1(?:girl|boy|other)$")
# Body tags TIPO adds even when told "safe", text and logos, and tags about the post.
_UNWANTED = re.compile(
    r"breast|cleavage|sideboob|underboob|nipple|areola|\bass\b|crotch|groin|cameltoe|panties|pantyshot|underwear|"
    r"lingerie|\bbra\b|nude|naked|topless|bottomless|upskirt|spread legs|pubic|"
    r"\btext\b|username|signature|watermark|logo|\bname$|dated|web address|speech bubble|spoken|sound effects|"
    r"virtual youtuber|costume|cosplay|enmaided|official|translat|commentary|border|\d?koma|comic|multiple views")
# Would turn a plain girl into something else.
_SPECIES = re.compile(r"\b(?:ears?|tails?|horns?|antlers|wings|halo|fangs?)\b|(?!young|old)\b\w+ (?:girl|boy)$|"
                      r"\b\w+ skin\b|\w+-skinned\b")
_LOOKS = re.compile(r"\bhair$|\beyes$|\bpupils$|twintails|ponytail|braid|\bbuns?$|\bdrills?$|hair bun|bangs|"
                    r"\b(?:bob|hime) cut|updo|side up$|ahoge|sidelocks|heterochromia|hair (?:over|between|intakes|rings)|"
                    r"inner hair|\bmole\b")


class Request:
    """What TIPO is told about a prompt, and what may be added to it."""

    def __init__(self, prompt: str):
        vocab = vocabulary()
        self.pieces = split_prompt(prompt)
        found = find_characters(self.pieces)
        kinds = {p: CHARACTER if tag else vocab.get(p.replace(" ", "_")) for p, tag in
                 ((p, found.get(p)) for p in self.pieces)}
        named = list(dict.fromkeys(found.get(p, p.replace(" ", "_")) for p in self.pieces if kinds[p] == CHARACTER))
        self.characters = ", ".join(t.replace("_", " ") for t in named)
        # "fern (sousou no frieren)" names its series too.
        series = [p for p in self.pieces if kinds[p] == SERIES]
        series += [s for t in named for s in re.findall(r"\(([^()]+)\)$", t.replace("_", " "))
                   if vocab.get(s.replace(" ", "_")) == SERIES]
        self.series = ", ".join(dict.fromkeys(series))
        self.looks = look_tags(prompt)
        self._typed = typed_looks(self.pieces)
        strangers = [p for p in self.pieces if kinds[p] is None and not p.startswith("@") and not _QUALITY.match(p)]
        tags = [p for p in self.pieces if kinds[p] == GENERAL]
        tags += [t.replace("_", " ") for p in strangers for t in tags_in(p, vocab) if vocab[t] == GENERAL]
        self.tags = sorted(dict.fromkeys(tags), key=lambda t: not _COUNT.match(t))   # TIPO reads the head count first
        # A name nobody knows, or a sentence that may describe someone: no guessing.
        self._guess_looks = not (found or strangers)
        counts = [p for p in self.pieces if _COUNT.match(p)]
        self._one_person = len(named) < 2 and sum(bool(_ONE_PERSON.match(c)) for c in counts) == 1 and all(
            _ONE_PERSON.match(c) or c == "solo" for c in counts)

    def keep(self, suggested: list[str]) -> list[str]:
        """The tags to add: the characters' looks, then the usable suggestions."""
        vocab = vocabulary()
        have, typed = {*self.pieces, *self.tags}, set(self._typed)
        out = [t for t in self.looks if t not in have]
        have.update(out)
        more = []
        for tag in suggested:
            slots = {s for s, pattern in TYPED.items() if pattern.search(tag)}
            if (tag in have or vocab.get(tag.replace(" ", "_")) != GENERAL or _UNWANTED.search(tag)
                    or _SPECIES.search(tag) or slots & typed
                    or (_COUNT.match(tag) and not (tag == "solo" and self._one_person))
                    or (_LOOKS.search(tag) and not self._guess_looks)):
                continue
            typed |= slots   # one hair colour, one length, one pair of eyes
            have.add(tag)
            more.append(tag)
        # "holding book" and "black dress" already say "holding" and "dress".
        more = [t for t in more if not any(h.startswith(t + " ") or h.endswith(" " + t) for h in have)]
        return out + more[:MAX_TAGS]


def _files() -> list[str]:
    from huggingface_hub import hf_hub_download
    return [hf_hub_download(REPO_ID, name, revision=REVISION) for name in ("model.safetensors", "tokenizer.json")]


def downloaded() -> bool:
    from huggingface_hub import try_to_load_from_cache
    return isinstance(try_to_load_from_cache(REPO_ID, "model.safetensors", revision=REVISION), str)


def add_tags(prompt: str, *, seed: int | None = None,
             progress_callback: Callable[[int, int], None] | None = None) -> str:
    """``prompt`` as typed, with more tags after it."""
    request = Request(prompt)
    known = [*request.tags, *request.looks]
    if not (known or request.characters):
        raise ValueError("Write a tag or two first")
    # On the CPU: about 4 s there, and the image model keeps all of its VRAM.
    tipo = load_tag_suggester(*_files(), DevicePolicy(device=torch.device("cpu"), compute_dtype=torch.float32))
    more = request.keep(tipo.suggest(", ".join(known),
                                     characters=request.characters, series=request.series,
                                     seed=seed, progress_callback=progress_callback))
    if not more:
        raise RuntimeError("No tags to add to this prompt")
    head = prompt.rstrip(" ,\n")
    return head + (" " if head.endswith((".", "!", "?")) else ", ") + ", ".join(more)
