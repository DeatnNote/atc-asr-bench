"""A stand-in corpus with known errors planted in it.

Real audio lives behind Hugging Face and runs on a machine that can reach it.
This module builds transcript pairs instead, where the error in each hypothesis
is chosen deliberately, so the scoring can be checked against ground truth
before it is ever pointed at a model.

If a metric cannot find an error that was planted on purpose, the metric is
broken. That is easier to establish here than on real output, where a missed
error looks like a correct transcription.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .data import Utterance

OPERATORS = [
    ("speedbird", "BAW"), ("lufthansa", "DLH"), ("ryanair", "RYR"),
    ("united", "UAL"), ("delta", "DAL"), ("klm", "KLM"),
    ("swiss", "SWR"), ("american", "AAL"),
]
SPEAKERS = ["gf1", "gf2", "gm1", "gm3", "sm2", "sf4"]
ACCENTS = ["germanic", "romance", "nordic", "native_en"]

DIGIT_NAMES = ["zero", "one", "two", "three", "four", "five", "six", "seven",
               "eight", "niner"]


def _say_digits(value: str) -> str:
    return " ".join(DIGIT_NAMES[int(ch)] for ch in value)


@dataclass
class PlantedError:
    """What was done to a hypothesis, so a test can assert it was caught."""

    uid: str
    kind: str
    detail: str


def _utterance_text(rng: random.Random) -> tuple[str, dict]:
    op, _ = rng.choice(OPERATORS)
    flight = f"{rng.randint(1, 9)}{rng.randint(0, 9)}{rng.randint(0, 9)}"
    fields: dict[str, str] = {"operator": op, "flight": flight}
    parts = [op, _say_digits(flight)]

    form = rng.randrange(4)
    if form == 0:
        fl = f"{rng.randint(1, 3)}{rng.randint(0, 9)}0"
        parts += ["descend", "flight", "level", _say_digits(fl)]
        fields["flight_level"] = fl
    elif form == 1:
        hdg = f"{rng.randint(0, 3)}{rng.randint(0, 9)}{rng.randint(0, 9)}"
        parts += ["turn", "right", "heading", _say_digits(hdg)]
        fields["heading"] = hdg
    elif form == 2:
        rwy = f"{rng.randint(0, 3)}{rng.randint(0, 9)}"
        side = rng.choice(["left", "right", "center"])
        parts += ["cleared", "to", "land", "runway", _say_digits(rwy), side]
        fields["runway"] = f"{rwy}{side}"
    else:
        sq = "".join(str(rng.randint(0, 7)) for _ in range(4))
        parts += ["squawk", _say_digits(sq)]
        fields["squawk"] = sq
    return " ".join(parts), fields


def build_corpus(
    n: int = 120, seed: int = 0, silent_fraction: float = 0.1
) -> tuple[list[Utterance], dict[str, str], list[PlantedError]]:
    """Return (references, hypotheses, planted errors).

    `silent_fraction` of the corpus has an empty reference, standing in for
    squelch bursts with no speech. A system that emits words on those is
    hallucinating, which is the failure that matters most on a live channel.
    """
    rng = random.Random(seed)
    refs: list[Utterance] = []
    hyps: dict[str, str] = {}
    planted: list[PlantedError] = []

    n_silent = int(n * silent_fraction)
    for i in range(n):
        uid = f"u{i:04d}"
        speaker = SPEAKERS[i % len(SPEAKERS)]
        accent = ACCENTS[i % len(ACCENTS)]

        if i < n_silent:
            refs.append(Utterance(uid, "", speaker, accent,
                                  audio_path=f"{speaker}/{speaker}_{uid}.wav",
                                  duration_s=0.4))
            if rng.random() < 0.4:
                hyps[uid] = "lufthansa one two three contact tower"
                planted.append(PlantedError(uid, "hallucination",
                                            "words emitted on a silent segment"))
            else:
                hyps[uid] = ""
            continue

        text, fields = _utterance_text(rng)
        refs.append(Utterance(uid, text, speaker, accent,
                              audio_path=f"{speaker}/{speaker}_{uid}.wav",
                              duration_s=round(rng.uniform(1.5, 6.0), 2)))

        roll = rng.random()
        if roll < 0.18:
            # One digit of the flight number heard wrong. Small WER cost,
            # total operational failure.
            flight = fields["flight"]
            pos = rng.randrange(len(flight))
            wrong = str((int(flight[pos]) + rng.randint(1, 9)) % 10)
            bad = flight[:pos] + wrong + flight[pos + 1:]
            hyps[uid] = text.replace(_say_digits(flight), _say_digits(bad), 1)
            planted.append(PlantedError(uid, "callsign_digit",
                                        f"{flight} heard as {bad}"))
        elif roll < 0.30 and len(fields) > 2:
            # A readback-critical value heard wrong.
            key = next(k for k in fields if k not in ("operator", "flight"))
            val = fields[key]
            digits = "".join(ch for ch in val if ch.isdigit())
            pos = rng.randrange(len(digits))
            wrong = str((int(digits[pos]) + rng.randint(1, 9)) % 10)
            bad = digits[:pos] + wrong + digits[pos + 1:]
            hyps[uid] = text.replace(_say_digits(digits), _say_digits(bad), 1)
            planted.append(PlantedError(uid, f"critical_{key}",
                                        f"{digits} heard as {bad}"))
        elif roll < 0.40:
            # Callsign dropped entirely, as when the transmitter keys late.
            hyps[uid] = text.split(" ", 1 + len(fields["flight"]))[-1]
            planted.append(PlantedError(uid, "callsign_dropped",
                                        "onset clipped, callsign missing"))
        elif roll < 0.52:
            # Filler and function words wrong. Moves WER, changes nothing.
            hyps[uid] = text.replace("turn", "turn uh").replace(
                "descend", "uh descend").replace("cleared", "clear")
            planted.append(PlantedError(uid, "benign_wer",
                                        "disfluency only, content intact"))
        else:
            hyps[uid] = text

    return refs, hyps, planted
