"""Scoring for ATC transcription.

Word error rate is reported because everyone reports it, not because it answers
the question. Four other numbers answer the question:

  callsign accuracy      did the transcript name the right aircraft
  critical token recall  did it get the altitude, heading, runway, squawk right
  digit fidelity         did any digit change identity or position
  hallucination rate     did it emit words where there was no speech

A system can move WER by two points while callsign accuracy collapses, and
nothing in a WER-only report would show it.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

import jiwer

from .callsign import same_aircraft
from .normalize import digit_signature, normalize

# Readback-required items under ICAO Doc 4444 radiotelephony procedures. These
# are the values a pilot must read back, which makes them the values a
# transcription system must not get wrong.
CRITICAL_PATTERNS: dict[str, re.Pattern] = {
    "flight_level": re.compile(r"\bflight level (\d+)\b"),
    "altitude": re.compile(r"\b(?:climb|descend|maintain)\w*\s+(?:to\s+)?(\d+)\b"),
    "heading": re.compile(r"\bheading (\d+)\b"),
    "runway": re.compile(r"\brunway (\d+\s*(?:left|right|center)?)\b"),
    "squawk": re.compile(r"\bsquawk (\d+)\b"),
    "speed": re.compile(r"\b(?:speed|knots) (\d+)\b"),
    "frequency": re.compile(r"\b(?:contact|monitor)\s+\w+\s+(\d+(?:\.\d+)?)\b"),
    "qnh": re.compile(r"\b(?:qnh|altimeter) (\d+)\b"),
}


@dataclass
class SampleScore:
    """Per-utterance result. `callsign_correct` is None when either side had no
    extractable callsign; those samples are excluded from the rate and counted
    separately rather than being scored as right or wrong."""

    uid: str
    wer: float
    callsign_correct: bool | None
    digits_match: bool
    critical_total: int
    critical_correct: int
    hallucinated_words: int
    reference_empty: bool


@dataclass
class Aggregate:
    n: int = 0
    wer: float = 0.0
    callsign_accuracy: float | None = None
    callsign_scored: int = 0
    callsign_unparseable: int = 0
    digit_fidelity: float = 0.0
    critical_recall: float | None = None
    critical_total: int = 0
    hallucination_rate: float | None = None
    silent_samples: int = 0
    notes: list[str] = field(default_factory=list)


def _critical_items(text: str) -> list[tuple[str, str]]:
    norm = normalize(text)
    items: list[tuple[str, str]] = []
    for name, pat in CRITICAL_PATTERNS.items():
        for m in pat.finditer(norm):
            items.append((name, re.sub(r"\s+", "", m.group(1))))
    return items


def score_sample(uid: str, reference: str, hypothesis: str) -> SampleScore:
    ref_n = normalize(reference)
    hyp_n = normalize(hypothesis)
    ref_empty = not ref_n.strip()

    if ref_empty:
        # No speech in the reference. WER is undefined, and every word the
        # system emitted is a hallucination.
        return SampleScore(
            uid=uid,
            wer=float("nan"),
            callsign_correct=None,
            digits_match=not hyp_n.strip(),
            critical_total=0,
            critical_correct=0,
            hallucinated_words=len(hyp_n.split()),
            reference_empty=True,
        )

    wer = jiwer.wer(ref_n, hyp_n) if hyp_n.strip() else 1.0

    ref_items = _critical_items(reference)
    hyp_items = set(_critical_items(hypothesis))
    correct = sum(1 for it in ref_items if it in hyp_items)

    return SampleScore(
        uid=uid,
        wer=wer,
        callsign_correct=same_aircraft(reference, hypothesis),
        digits_match=digit_signature(reference) == digit_signature(hypothesis),
        critical_total=len(ref_items),
        critical_correct=correct,
        hallucinated_words=0,
        reference_empty=False,
    )


def aggregate(scores: list[SampleScore]) -> Aggregate:
    spoken = [s for s in scores if not s.reference_empty]
    silent = [s for s in scores if s.reference_empty]

    agg = Aggregate(n=len(scores), silent_samples=len(silent))
    if spoken:
        agg.wer = sum(s.wer for s in spoken) / len(spoken)
        agg.digit_fidelity = sum(s.digits_match for s in spoken) / len(spoken)

    scored = [s for s in spoken if s.callsign_correct is not None]
    agg.callsign_scored = len(scored)
    agg.callsign_unparseable = len(spoken) - len(scored)
    if scored:
        agg.callsign_accuracy = sum(s.callsign_correct for s in scored) / len(scored)
    if agg.callsign_unparseable:
        share = agg.callsign_unparseable / len(spoken)
        agg.notes.append(
            f"{agg.callsign_unparseable} of {len(spoken)} utterances "
            f"({share:.1%}) had no extractable callsign on one side or the other "
            "and are excluded from callsign accuracy, not counted as errors."
        )
        if share > 0.5:
            agg.notes.append(
                "More than half the utterances were unparseable. Callsign "
                "accuracy here describes a minority of the data and should not "
                "be quoted as a headline figure."
            )

    crit_total = sum(s.critical_total for s in spoken)
    agg.critical_total = crit_total
    if crit_total:
        agg.critical_recall = sum(s.critical_correct for s in spoken) / crit_total
    else:
        agg.notes.append(
            "No readback-critical items were found in the references, so "
            "critical token recall is undefined rather than perfect."
        )

    if silent:
        emitted = sum(1 for s in silent if s.hallucinated_words > 0)
        agg.hallucination_rate = emitted / len(silent)
    return agg


def bootstrap_ci(
    scores: list[SampleScore],
    statistic,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float] | None:
    """Percentile bootstrap interval over utterances.

    Returns None when the statistic is undefined on the sample, rather than a
    zero-width interval, because a zero-width interval on four utterances reads
    like certainty.
    """
    usable = [s for s in scores if statistic([s]) is not None]
    if len(usable) < 2:
        return None
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_boot):
        resample = [usable[rng.randrange(len(usable))] for _ in usable]
        val = statistic(resample)
        if val is not None:
            draws.append(val)
    if len(draws) < 2:
        return None
    draws.sort()
    lo = draws[int((alpha / 2) * len(draws))]
    hi = draws[min(len(draws) - 1, int((1 - alpha / 2) * len(draws)))]
    return lo, hi


def callsign_statistic(scores: list[SampleScore]) -> float | None:
    scored = [s for s in scores if s.callsign_correct is not None]
    if not scored:
        return None
    return sum(s.callsign_correct for s in scored) / len(scored)


def wer_statistic(scores: list[SampleScore]) -> float | None:
    spoken = [s for s in scores if not s.reference_empty]
    if not spoken:
        return None
    return sum(s.wer for s in spoken) / len(spoken)
