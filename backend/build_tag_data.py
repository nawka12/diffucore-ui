"""Builds the tables behind + Tags and + Sentences on Anima, from tagcomplete's
Danbooru tag list: ``danbooru_tags.csv`` (which tags are real) and
``character_looks.csv`` (what characters look like, their series and gender).

    .venv/bin/python backend/build_tag_data.py fetch   # about an hour, resumable
    .venv/bin/python backend/build_tag_data.py build

Looks come from the ``core_tags`` of Laxhar/noob-wiki on Hugging Face (Apache-2.0,
Danbooru as of November 2024). Characters it lacks come from Danbooru's related tags,
over solo images only: group images credit a character with their partner's looks.
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parent.parent
TAGS = ROOT / "extensions/tagcomplete/tags/danbooru.csv"
CACHE = ROOT / "models/_cache/character_looks"
NOOB = CACHE / "noob_wiki.csv"
RELATED = CACHE / "related.jsonl"
ORIGINS = CACHE / "origins.jsonl"
OUT = Path(__file__).with_name("character_looks.csv")
VOCABULARY = Path(__file__).with_name("danbooru_tags.csv")
NOOB_URL = "https://huggingface.co/datasets/Laxhar/noob-wiki/resolve/main/danbooru_character_webui.csv"
API = "https://danbooru.donmai.us/related_tag.json?"

MIN_POSTS = 200      # Danbooru is asked only about characters with this many
MIN_TAG_POSTS = 100  # for a tag to count as real
CHECK_SAMPLE = 80    # characters noob-wiki has, asked about anyway to compare the two

COLORS = ("light blue", "dark blue", "light brown", "dark brown", "light green", "dark green",
          "light purple", "dark purple", "platinum blonde", "black", "brown", "blonde", "red", "pink",
          "purple", "blue", "aqua", "green", "white", "grey", "silver", "orange", "yellow")
LENGTHS = ("absurdly long", "very long", "long", "medium", "short", "very short")
# Specific before general: a side ponytail is also tagged ponytail.
STYLES = ("low twintails", "short twintails", "twintails", "side ponytail", "high ponytail", "low ponytail",
          "braided ponytail", "ponytail", "twin braids", "single braid", "side braid", "french braid",
          "crown braid", "braid", "twin drills", "drill hair", "double bun", "single hair bun",
          "single side bun", "cone hair bun", "hair bun", "two side up", "one side up", "half updo", "hime cut",
          "bob cut", "wavy hair", "curly hair", "spiked hair", "blunt bangs", "hair over one eye", "ahoge")
_KINDS = {"twintails": "twintails", "ponytail": "ponytail", "braids": "braid", "braid": "braid",
          "drills": "drill", "drill hair": "drill", "bun": "bun", "side up": "side up"}
ANIMALS = r"(?:cat|fox|dog|wolf|rabbit|horse|bear|mouse|tiger|lion|cow|raccoon|sheep|goat|deer|squirrel|leopard|" \
          r"panda|bat|pig|monkey|snake|lizard|dragon|demon|fish|shark|mermaid|scorpion|bird)"
FEATURES = re.compile(rf"{ANIMALS} (?:ears|girl tail|tail)|animal ears|pointy ears|multiple tails|tail|"
                      rf"(?:demon|dragon|oni|goat|cow|sheep|curled|single|black|red) horns?|horns|antlers|"
                      rf"(?:angel|demon|bat|dragon|fairy|butterfly|insect|feathered|bird|mechanical|head) wings|wings|"
                      rf"dark-skinned (?:female|male)")
_LOOK = re.compile(r"hair|eyes|ears|tail|horn|antlers|braid|bun$|bangs|cut$|ahoge|wings|drills|side up|updo|"
                   r"dark-skinned|heterochromia")


def spaced(tag: str) -> str:
    return tag.replace("_", " ")


def characters() -> dict[str, tuple[int, list[str]]]:
    """tag -> (posts, other names) from the tag list."""
    with open(TAGS, newline="", encoding="utf-8") as f:
        return {r[0]: (int(r[2]), [a for a in r[3].split(",") if a and not a.startswith("/")])
                for r in csv.reader(f) if len(r) > 3 and r[1] == "4"}


def noob() -> dict[str, list[str]]:
    with open(NOOB, newline="", encoding="utf-8") as f:
        return {r["character"]: r["core_tags"].split(", ") for r in csv.DictReader(f) if r["core_tags"]}


def origins() -> dict[str, tuple[str, str]]:
    """character -> (series, 1girl or 1boy), "" where nobody says."""
    out = {}
    if ORIGINS.exists():
        out = {r["tag"]: (r["series"], r["gender"]) for r in map(json.loads, ORIGINS.read_text().splitlines())}
    with open(NOOB, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gender = next((g for g in ("1girl", "1boy") if g in r["core_tags"].split(", ")), "")
            series, asked = out.get(r["character"], ("", ""))
            out[r["character"]] = (r["copyright"] or series, gender or asked)
    return out


def looks(tags: list[str]) -> dict[str, str]:
    """The table's columns from a character's tags, most frequent first."""
    have = set(tags)
    hair = [c for t in tags for c in COLORS if t == f"{c} hair"]
    color = f"{hair[0]} hair" if hair else ""
    if len(hair) > 1:
        if "colored inner hair" in have:
            color = f"{hair[0]} hair with {hair[1]} inner hair"
        elif "streaked hair" in have:
            color = f"{hair[0]} hair with {hair[1]} streaks"
        elif have & {"two-tone hair", "gradient hair", "split-color hair", "multicolored hair"}:
            color = f"{hair[0]} and {hair[1]} hair"
    # The longer tags imply "long hair", so they are never the most frequent.
    length = next((n for n in LENGTHS[:2] if f"{n} hair" in have), None) or next(
        (n for t in tags for n in LENGTHS if t == f"{n} hair"), "")
    styles, kinds = [], set()
    for s in STYLES:
        kind = next((v for k, v in _KINDS.items() if s.endswith(k)), s)
        if s in have and kind not in kinds:
            styles.append(s)
            kinds.add(kind)
    eyes = [c for t in tags for c in COLORS if t == f"{c} eyes"]
    eye = f"one {eyes[0]} eye and one {eyes[1]} eye" if "heterochromia" in have and len(eyes) > 1 else (
        f"{eyes[0]} eyes" if eyes else "")
    features = [t for t in tags if FEATURES.fullmatch(t)]
    for general, end in (("animal ears", " ears"), ("tail", " tail"), ("horns", " horns"), ("wings", " wings")):
        if any(f.endswith(end) and f not in (general, "pointy ears") for f in features):
            features = [f for f in features if f != general]
    features = ["dark skin" if f.startswith("dark-skinned") else f for f in features]
    return {"color": color, "length": length, "style": ", ".join(styles[:2]), "eyes": eye,
            "features": ", ".join(dict.fromkeys(features))}


def related() -> dict[str, list[tuple[str, float]]]:
    if not RELATED.exists():
        return {}
    return {r["tag"]: r["related"] for r in map(json.loads, RELATED.read_text().splitlines())}


def related_tags(pairs: list[tuple[str, float]]) -> list[str]:
    """Danbooru's related tags cut down the way noob-wiki's core tags are."""
    return [t for t, f in sorted(pairs, key=lambda p: -p[1])
            if f >= (0.4 if t in ("very long hair", "absurdly long hair") else
                     0.25 if t.endswith((" hair", " eyes")) else 0.45)]


def _usable(row: dict[str, str]) -> bool:
    return bool(row["color"] or row["eyes"])


def fetch() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    if not NOOB.exists():
        urllib.request.urlretrieve(NOOB_URL, NOOB)
    known = {t for t, tags in noob().items() if _usable(looks(tags))}
    chars = characters()
    popular = [t for t, (n, _) in chars.items() if n >= MIN_POSTS]
    sample = random.Random(0).sample([t for t in popular if t in known], CHECK_SAMPLE)
    missing = [t for t in popular if t not in known and not known & set(chars[t][1])]
    done = related()
    todo = [t for t in sample + missing if t not in done]
    print(f"{len(missing)} missing + {CHECK_SAMPLE} to compare, {len(todo)} left to ask", flush=True)
    with open(RELATED, "a", encoding="utf-8") as out:
        for tag, d in _ask_danbooru(todo, {"category": 0}):
            pairs = [(spaced(r["tag"]["name"]), round(r["frequency"], 3)) for r in d["related_tags"]]
            out.write(json.dumps({"tag": tag, "posts": d.get("post_count"),
                                  "related": [p for p in pairs if p[1] >= 0.15 and _LOOK.search(p[0])]}) + "\n")
            out.flush()
    fetch_origins(popular)
    print("fetch done", flush=True)


def _ask_danbooru(tags: list[str], params: dict) -> Iterator[tuple[str, dict]]:
    """Danbooru's tags related to each character, over its solo images."""
    start = time.time()
    for i, tag in enumerate(tags):
        t0 = time.time()
        query = urllib.parse.urlencode({"query": f"{tag} solo", "limit": 60, **params})
        for wait in (5, 30, 120, None):
            try:
                req = urllib.request.Request(API + query, headers={"User-Agent": "tag-table-builder/1.0"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    d = json.load(r)
                break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                print(f"{tag}: {e}", flush=True)
                if wait is None:
                    raise
                time.sleep(wait)
        yield tag, d
        if i % 20 == 0:
            left = (time.time() - start) / (i + 1) * (len(tags) - i - 1)
            print(f"{i + 1}/{len(tags)}  {tag}  ~{left / 60:.0f} min left", flush=True)
        time.sleep(max(0.0, 1.0 - (time.time() - t0)))   # the rate Danbooru asks for


def fetch_origins(popular: list[str]) -> None:
    """Series and gender of the ``popular`` characters noob-wiki has none for."""
    have = {t for t, (series, gender) in origins().items() if series and gender}
    asked = {json.loads(line)["tag"] for line in ORIGINS.read_text().splitlines()} if ORIGINS.exists() else set()
    chars = characters()
    todo = [t for t in popular if t not in asked and not have & {t, *chars[t][1]}]
    print(f"{len(todo)} without series or gender", flush=True)
    with open(ORIGINS, "a", encoding="utf-8") as out:
        for tag, d in _ask_danbooru(todo, {}):
            related = [(r["tag"]["name"], r["tag"]["category"], r["frequency"]) for r in d["related_tags"]]
            # "honkai: star rail" and "honkai (series)" are on the same images.
            series = max((r for r in related if r[1] == 3 and r[2] > 0.5), default=("",),
                         key=lambda r: (tag.endswith(f"_({r[0]})"), r[2], not r[0].endswith("_(series)")))[0]
            gender = next((n for n, _, f in related if n in ("1girl", "1boy") and f > 0.7), "")
            out.write(json.dumps({"tag": tag, "series": series, "gender": gender}) + "\n")
            out.flush()


def build() -> None:
    with open(TAGS, newline="", encoding="utf-8") as f, open(VOCABULARY, "w", newline="", encoding="utf-8") as out:
        csv.writer(out, lineterminator="\n").writerows(   # general, series, character
            r[:2] for r in csv.reader(f) if len(r) > 2 and r[1] in "034" and int(r[2]) >= MIN_TAG_POSTS)
    chars, old, new = characters(), noob(), related()
    rows = {t: looks(tags) for t, tags in old.items()}
    rows = {t: r for t, r in rows.items() if _usable(r)}
    from_noob = len(rows)
    for tag, pairs in new.items():
        r = looks(related_tags(pairs))
        if tag not in rows and _usable(r):
            rows[tag] = r
    # noob-wiki's names are from 2024: a tag renamed since is one of today's aliases.
    today = {a: t for t, (_, aliases) in chars.items() for a in aliases}
    came_from = origins()
    names: dict[str, set[str]] = {}
    final: dict[str, dict[str, str]] = {}
    for tag, r in rows.items():
        now = tag if tag in chars else today.get(tag, tag)
        if now not in final or now == tag:
            final[now] = r
        names.setdefault(now, set()).update({tag, *chars.get(now, (0, []))[1]} - {now})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["tag", "aliases", "color", "length", "style", "eyes", "features", "series", "gender"])
        for tag in sorted(final):
            origin = next((came_from[t] for t in (tag, *sorted(names[tag])) if t in came_from), ("", ""))
            w.writerow([tag, " ".join(sorted(names[tag])), *final[tag].values(), *origin])
    print(f"{len(final)} characters ({from_noob} from noob-wiki), {OUT.stat().st_size / 1e6:.2f} MB")
    both = [t for t in new if t in old]
    for col in ("color", "length", "eyes"):
        pairs = [(looks(old[t])[col], looks(related_tags(new[t]))[col], t) for t in both]
        pairs = [p for p in pairs if p[0] and p[1]]
        off = [p for p in pairs if p[0] != p[1]]
        print(f"{col}: {len(pairs) - len(off)}/{len(pairs)} agree", off[:12])


if __name__ == "__main__":
    {"fetch": fetch, "build": build}[sys.argv[1]]()
