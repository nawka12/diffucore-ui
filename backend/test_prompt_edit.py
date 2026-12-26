"""What "Change" may touch in a prompt, how it swaps characters, and when it objects.

    .venv/bin/python -m pytest backend/test_prompt_edit.py -v
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_edit import Parts, _asked_for, edit_prompt, swap_character

FERN = (r"masterpiece, @wlop, 1girl, fern \(sousou no frieren\), sousou no frieren, (purple hair:1.2), long hair, purple eyes, "
        "<lora:a:0.8>, white dress, holding staff, forest")


def _lm(*answers):
    """A stand-in LM: gives the next answer whenever the review objects."""
    def revise(tags, sentences, request, *, characters, review, **kwargs):
        revise.tags, revise.sentences, revise.characters, revise.notes = tags, sentences, characters, []
        out = [answers[0]]
        if note := review(answers[0]):
            revise.notes.append(note)
            out += answers[1:2]
        return out
    return revise


def _never(*args, **kwargs):
    raise AssertionError("this needs no LM")


@pytest.mark.parametrize("prompt", [
    FERN, "1girl,,  smile ,\n\n solo", "a girl stands in the rain, holding an umbrella", "1girl, smile <lora:a:1>",
    "masterpiece, 1girl, k-on!, c.c., :d, (blue eyes, smile:1.2), library.\nFern sits by the window, her dress white. It rains."])
def test_untouched_parts_stay_as_typed(prompt):
    parts = Parts(prompt)
    assert parts.with_edits({}, []) == prompt.strip()
    for i in range(len(parts.shown)):
        assert Parts(parts.with_edits({i: ""}, [])).shown == parts.shown[:i] + parts.shown[i + 1:]


def test_edits_go_in_place_and_keep_weight_lora_and_ends():
    out = edit_prompt("1girl, (white dress:1.3) <lora:a:1>, hat, library. She reads in the library.",
                      "a red kimono instead of the dress, in a garden, and rain",
                      _lm("white dress -> red kimono, 1girl\nHat -> remove\nlibrary -> garden\nS1 -> She reads in the garden\n+ rain, garden"))
    assert out == "1girl, (red kimono:1.3) <lora:a:1>, garden, rain. She reads in the garden."
    lm = _lm("S1 -> A boy sleeps under a tree\n+ it rains")
    assert edit_prompt("A boy reads under a tree.", "let him sleep in the rain", lm) == "A boy sleeps under a tree. It rains."
    assert (lm.tags, lm.sentences) == ("", ["A boy reads under a tree."])


def test_quality_tags_and_what_she_holds_need_asking():
    lm = _lm("masterpiece -> remove\n@wlop -> remove\nwhite dress -> maid\nholding staff -> remove")
    assert edit_prompt(FERN, "change her clothes", lm) == FERN.replace("white dress", "maid")
    assert "@kantoku" in edit_prompt(FERN, "use the artist @kantoku", _lm("@wlop -> @kantoku"))
    assert "staff" not in edit_prompt(FERN, "remove the staff", _lm("holding staff -> remove"))


def test_swap_from_the_tables_alone():
    assert edit_prompt(FERN, "change to miku", _never) == (
        "masterpiece, @wlop, 1girl, hatsune miku, vocaloid, (very long hair, aqua hair, twintails, aqua eyes:1.2), "
        "<lora:a:0.8>, white dress, holding staff, forest")
    out = swap_character(FERN, "ganti karakternya jadi gojo satoru")
    assert "1boy, gojo satoru, jujutsu kaisen, (short hair, white hair, blue eyes:1.2)" in out and "1girl" not in out
    # No looks were typed, so none are added; a nameless girl gets the name after the count.
    assert swap_character("1girl, hatsune miku, vocaloid, cafe", "make her fern") == "1girl, fern (sousou no frieren), sousou no frieren, cafe"
    assert swap_character("1girl, solo, brown hair, closed eyes, cafe", "change the character to Frieren") == (
        "1girl, frieren, sousou no frieren, solo, long hair, white hair, twintails, closed eyes, cafe")


def test_swap_touches_only_the_character():
    many = ", ".join(f"thing {i}" for i in range(12))
    assert swap_character(f"1girl, hatsune miku, vocaloid, [blue sky], White_Dress, ({many}, aqua eyes:1.2)", "change to frieren") == (
        f"1girl, frieren, sousou no frieren, [blue sky], White_Dress, ({many}, long hair, white hair, twintails, green eyes:1.2)")
    assert swap_character("1girl, hatsune miku, playboy bunny, rabbit ears, cat tail", "change to kafuu chino") == (
        "1girl, kafuu chino, gochuumon wa usagi desu ka?, playboy bunny, rabbit ears, cat tail")
    # Not the girl.
    lm = _lm("dog -> hatsune miku")
    assert edit_prompt("1girl, brown hair, dog, park", "replace the dog with hatsune miku", lm) == "1girl, brown hair, hatsune miku, park"
    out = edit_prompt("1girl, brown hair, dog, park", "make it night and change to hatsune miku wearing a hat", _lm("+ night, hat"))
    assert out == "1girl, hatsune miku, vocaloid, very long hair, aqua hair, twintails, aqua eyes, dog, park, night, hat"


def test_swap_leaves_the_other_girl_alone():
    two = "2girls, frieren, fern (sousou no frieren), sousou no frieren, white hair, purple hair, forest"
    assert swap_character(two, "replace fern with hatsune miku") == (
        "2girls, frieren, hatsune miku, vocaloid, sousou no frieren, white hair, very long hair, aqua hair, twintails, aqua eyes, forest")
    for request in ("change to hatsune miku", "replace fern with himmel"):   # which one? and it changes the count
        assert swap_character(two, request) == ""


def test_a_swap_with_more_to_it_still_needs_the_lm():
    lm = _lm("1girl -> 1girl, makima\nforest -> office\n+ suit")
    out = edit_prompt(FERN, "change to makima in an office", lm)
    assert "1girl, makima (chainsaw man), chainsaw man, (long hair, red hair" in out and out.endswith("holding staff, office, suit")
    assert lm.characters == "makima (chainsaw man) from chainsaw man: 1girl, long red hair, braided ponytail, yellow eyes"


@pytest.mark.parametrize("request_, asked", [
    ("change to fern", ["fern_(sousou_no_frieren)"]), ("replace gojo with megumi fushiguro", ["gojo_satoru", "fushiguro_megumi"]),
    ("switch to marin kitagawa in a swimsuit", ["kitagawa_marin"]), ("make it bocchi instead.", ["gotoh_hitori"]),
    ("replace the hat with a red one", []), ("make it a storm", []), ("add a black cat", []), ("make her a maid", []),
    ("add neon lights", []), ("wearing hatsune miku's outfit", []), ("hatsune miku cosplay", []), ("a rose in her hair", [])])
def test_who_the_request_names(request_, asked):
    assert _asked_for(request_, "1girl") == asked


def test_the_review_says_what_is_wrong_and_the_better_answer_wins():
    fern = "Fern from Sousou no Frieren reads in a red coat. She has long purple hair and purple eyes."
    lm = _lm("S1 -> Himmel from Sousou no Frieren reads.",
             "S1 -> Himmel from Sousou no Frieren reads in a red coat.\nS2 -> He has short blue hair and blue eyes.")
    assert edit_prompt(fern, "change to himmel", lm) == (
        "Himmel from Sousou no Frieren reads in a red coat. He has short blue hair and blue eyes.")
    assert "Wrong: purple hair, purple eyes." in lm.notes[0] and "must still mention: coat." in lm.notes[0]
    lm = _lm("cat -> dog", "cat -> dog\nS1 -> The dog sleeps.")
    assert edit_prompt("1girl, cat, sofa. The cat sleeps.", "replace the cat with a dog", lm) == "1girl, dog, sofa. The dog sleeps."
    assert "still says cat" in lm.notes[0]
    lm = _lm("S1 -> The cat runs.", "+ running")
    assert edit_prompt("1girl, cat, sofa. The cat sleeps.", "let the cat run", lm).startswith("1girl, cat, sofa, running. The cat runs")
    lm = _lm("S1 -> The cat runs.", "")   # nothing to add to: only quality tags
    assert edit_prompt("best quality, @wlop. The cat sleeps.", "let it run", lm) == "best quality, @wlop. The cat runs." and lm.notes == []
    lm = _lm("sofa -> bench\n1girl -> remove\ncat -> remove\nrain -> remove", "sofa -> bench")
    assert edit_prompt("1girl, cat, sofa, rain", "a bench, not a sofa", lm) == "1girl, cat, bench, rain"


def test_the_lms_remarks_stay_out():
    kept = "She makes a V sign while looking at the viewer."
    out = edit_prompt(f"score_9, @eromame. Hatsune Miku from Vocaloid stands in a field. {kept}", "change to otonose kanade", _lm(
        "S1 -> Otonose Kanade from Hololive stands in a field. (No change needed as per instructions to only list changes).\n"
        f"S2 -> {kept} (No change needed)."))
    assert out == f"score_9, @eromame. Otonose Kanade from Hololive stands in a field. {kept}"
    assert edit_prompt(f"1girl, hat. {kept}", "remove the hat", _lm("hat -> remove\nS1 -> No change needed.")) == f"1girl. {kept}"


def test_a_swap_in_sentences_drops_the_old_series_and_adds_no_tags():
    lm = _lm("+ 1girl, otonose kanade\nS1 -> Otonose Kanade from Hololive stands in a field.\nS2 -> She has long blonde hair and red eyes.")
    assert edit_prompt("score_9, @wlop. Fern from Sousou no Frieren stands in a field. She has long purple hair and purple eyes.",
                       "change to otonose kanade", lm) == (
        "score_9, @wlop. Otonose Kanade from Hololive stands in a field. She has long blonde hair and red eyes.")
    assert lm.notes == []


def test_no_change_is_an_error():
    lm = _lm("dress -> remove", "Sure!")
    with pytest.raises(RuntimeError, match="nothing to change"):
        edit_prompt("A boy reads.", "remove the dress", lm)
    assert "all in the sentences, S1 to S1" in lm.notes[0]
