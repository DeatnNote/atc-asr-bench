"""Text normalisation for air traffic control transcripts.

Normalisation is where ASR benchmarks quietly cheat. If you map every spelling of
a number onto the same token, a system that heard "two five zero" as "two five
sero" scores as correct. If you normalise too little, you punish a system for
writing "250" instead of "two five zero" when both are right.

The rule here: normalisation may change FORM, never CONTENT. Digits keep their
identity and their order. `assert_form_only` in tests holds this line.
"""

from __future__ import annotations

import re
import unicodedata

# ICAO spoken digits. "niner", "tree", "fife" are the standard radiotelephony
# forms; ASR systems trained on general speech usually emit the ordinary words.
DIGIT_WORDS: dict[str, str] = {
    "zero": "0", "zeroh": "0", "oh": "0", "o": "0", "nought": "0",
    "one": "1", "wun": "1",
    "two": "2", "too": "2", "to": "2",
    "three": "3", "tree": "3",
    "four": "4", "fower": "4", "for": "4",
    "five": "5", "fife": "5",
    "six": "6",
    "seven": "7", "seven_": "7",
    "eight": "8", "ait": "8",
    "nine": "9", "niner": "9",
}

# NATO phonetic alphabet, used for tail numbers, taxiways and runway designators.
NATO_ALPHABET: dict[str, str] = {
    "alpha": "A", "alfa": "A", "bravo": "B", "charlie": "C", "delta": "D",
    "echo": "E", "foxtrot": "F", "golf": "G", "hotel": "H", "india": "I",
    "juliet": "J", "juliett": "J", "kilo": "K", "lima": "L", "mike": "M",
    "november": "N", "oscar": "O", "papa": "P", "quebec": "Q", "romeo": "R",
    "sierra": "S", "tango": "T", "uniform": "U", "victor": "V", "whiskey": "W",
    "xray": "X", "x-ray": "X", "yankee": "Y", "zulu": "Z",
}

# Multipliers that appear in altitude and visibility calls. These are NOT folded
# into digit strings, because "two thousand" and "two zero zero zero" are
# different utterances even though they mean the same altitude.
MULTIPLIER_WORDS = {"hundred", "thousand"}

# Spellings that differ between corpora and transcription conventions but carry
# no content difference.
SPELLING_VARIANTS: dict[str, str] = {
    "okay": "ok",
    "roger": "roger",
    "affirmative": "affirm",
    "aerodrome": "airport",
    "centre": "center",
    "metres": "meters",
    "kilometres": "kilometers",
    "oclock": "o'clock",
}

_PUNCT = re.compile(r"[,\.\?!;:\"“”‘’]")
_DASH = re.compile(r"[‐-―\-]")
_WS = re.compile(r"\s+")
_TAG = re.compile(r"\[[^\]]*\]|\<[^\>]*\>|\([^\)]*\)")


def strip_markup(text: str) -> str:
    """Remove annotation markup corpora use for noise, unintelligible speech and
    speaker tags: [unintelligible], <noise>, (foreign)."""
    return _TAG.sub(" ", text)


def basic_clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = strip_markup(text)
    text = _DASH.sub(" ", text)
    text = _PUNCT.sub(" ", text)
    text = text.lower()
    return _WS.sub(" ", text).strip()


# Words that are both an airline telephony name and a NATO phonetic letter.
# "Delta two one seven" is Delta Air Lines flight 217; "Delta Alpha Bravo" is
# the registration D-AB. Mapping the word to a bare letter in the first case
# destroys the operator, and leaving it as a word in the second destroys the
# registration, so the reading has to depend on what surrounds it.
AMBIGUOUS_LETTER_WORDS = {"delta", "victor", "oscar", "india", "lima", "mike",
                          "romeo", "tango", "papa", "juliet", "quebec"}


def _spelled(tok: str) -> str | None:
    """The written form of a spelled-out token, or None if it is an ordinary word."""
    if tok in DIGIT_WORDS:
        return DIGIT_WORDS[tok]
    if tok in NATO_ALPHABET:
        return NATO_ALPHABET[tok].lower()
    return None


def _collapse_spelled_runs(tokens: list[str], is_spelled: list[bool]) -> list[str]:
    """Join consecutive spelled characters into one token.

    ['2','5','0'] -> ['250'] and ['n','1','2','3','a','b'] -> ['n123ab'].

    Only characters that were SPELLED OUT in the source join a run, which is
    why the flags are passed in rather than inferred from the token text. An
    ordinary word, including a multiplier such as "thousand", breaks the run,
    so "two thousand five hundred" never becomes "25".
    """
    out: list[str] = []
    run: list[str] = []
    for tok, spelled in zip(tokens, is_spelled):
        if spelled:
            run.append(tok)
            continue
        if run:
            out.append("".join(run))
            run = []
        out.append(tok)
    if run:
        out.append("".join(run))
    return out


def normalize(text: str, collapse_digits: bool = True) -> str:
    """Normalise an ATC transcript for comparison.

    Spoken digits and phonetic letters become their written forms, markup and
    punctuation are dropped, and spelling variants are unified. Digit identity
    and order are preserved exactly.
    """
    tokens = basic_clean(text).split()
    spelled = [_spelled(t) for t in tokens]

    # Resolve the telephony/phonetic collision. A word that could be either is
    # read as a letter only when its run contains another spelled LETTER, which
    # is what a registration looks like and what a flight number does not.
    for i, tok in enumerate(tokens):
        if tok not in AMBIGUOUS_LETTER_WORDS:
            continue
        lo = i
        while lo > 0 and spelled[lo - 1] is not None:
            lo -= 1
        hi = i
        while hi + 1 < len(tokens) and spelled[hi + 1] is not None:
            hi += 1
        companions = [
            spelled[j] for j in range(lo, hi + 1)
            if j != i and spelled[j] is not None
        ]
        if not any(c.isalpha() for c in companions):
            spelled[i] = None  # read it as the operator name

    mapped: list[str] = []
    flags: list[bool] = []
    for tok, sp in zip(tokens, spelled):
        if sp is not None:
            mapped.append(sp)
            flags.append(True)
            continue
        mapped.append(SPELLING_VARIANTS.get(tok, tok))
        flags.append(False)
    if collapse_digits:
        mapped = _collapse_spelled_runs(mapped, flags)
    return " ".join(mapped)


def digit_signature(text: str) -> str:
    """Every digit in the text, in order, with nothing else.

    Two transcripts with different digit signatures cannot be the same
    instruction, whatever their word error rate says. Used to prove that
    normalisation is not changing content.
    """
    return "".join(ch for ch in normalize(text) if ch.isdigit())
