"""Corpus loading and splitting.

The split matters more here than in most benchmarks. ATCOSIM has a small number
of speakers each recording many utterances, so a random split puts the same
voice on both sides and measures speaker memorisation rather than recognition.
`speaker_split` groups by speaker; if speaker identity cannot be recovered, it
REFUSES rather than falling back to a random split.

That refusal is the whole point. A grouped split that silently degrades into a
random one reports a higher number and passes every check, because there is no
leakage to find when every utterance is its own group.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class Utterance:
    uid: str
    text: str
    speaker: str | None = None
    accent: str | None = None
    audio_path: str | None = None
    duration_s: float | None = None


class SplitRefused(RuntimeError):
    """Raised when a grouped split cannot be made honestly."""


# ATCOSIM filenames carry the speaker in the path: .../gf1/gf1_01/gf1_01_001.wav
_ATCOSIM_SPEAKER = re.compile(r"\b([a-z]{2}\d)[_/]", re.IGNORECASE)


def parse_speaker(audio_path: str | None, fallback: str | None = None) -> str | None:
    """Recover the speaker id from a path, or return None.

    Returns None, never a hash of the filename and never the utterance id. A
    per-utterance identifier makes every utterance its own speaker, which turns
    a grouped split into a random one.
    """
    if fallback:
        return fallback
    if not audio_path:
        return None
    m = _ATCOSIM_SPEAKER.search(Path(audio_path).name)
    return m.group(1).lower() if m else None


def speaker_coverage(utterances: list[Utterance]) -> float:
    """Share of utterances with a known speaker."""
    if not utterances:
        return 0.0
    return sum(u.speaker is not None for u in utterances) / len(utterances)


def grouping_is_meaningful(utterances: list[Utterance], min_ratio: float = 2.0) -> bool:
    """Is there more than one utterance per speaker, on average?

    If the ratio is near 1.0 the 'speakers' are really utterance ids, and a
    grouped split would be a random split wearing a label.
    """
    known = [u for u in utterances if u.speaker is not None]
    if not known:
        return False
    n_speakers = len({u.speaker for u in known})
    return n_speakers > 0 and (len(known) / n_speakers) >= min_ratio


@dataclass
class Split:
    train: list[Utterance]
    test: list[Utterance]
    kind: str
    notes: list[str]

    def summary(self) -> dict:
        return {
            "kind": self.kind,
            "n_train": len(self.train),
            "n_test": len(self.test),
            "train_speakers": sorted({u.speaker for u in self.train if u.speaker}),
            "test_speakers": sorted({u.speaker for u in self.test if u.speaker}),
            "notes": self.notes,
        }


def random_split(utterances: list[Utterance], frac: float = 0.8, seed: int = 0) -> Split:
    rng = random.Random(seed)
    items = list(utterances)
    rng.shuffle(items)
    cut = int(len(items) * frac)
    return Split(
        items[:cut],
        items[cut:],
        "random",
        [
            "Random split. The same speaker appears on both sides, so this "
            "number includes speaker memorisation and is an upper bound, not an "
            "estimate of performance on a new voice."
        ],
    )


def speaker_split(
    utterances: list[Utterance], frac: float = 0.8, seed: int = 0,
    min_speakers: int = 3,
) -> Split:
    """Split so that no speaker appears on both sides.

    Refuses when speaker identity is missing, when grouping is not meaningful,
    or when there are too few speakers to put at least one on each side.
    """
    coverage = speaker_coverage(utterances)
    if coverage < 1.0:
        raise SplitRefused(
            f"only {coverage:.1%} of utterances have a known speaker. A grouped "
            "split cannot be made honestly on partially identified data; either "
            "supply speaker ids or use random_split and label the result as such."
        )
    if not grouping_is_meaningful(utterances):
        raise SplitRefused(
            "speaker ids are close to one per utterance, so grouping by them "
            "would produce a random split under another name."
        )
    speakers = sorted({u.speaker for u in utterances})
    if len(speakers) < min_speakers:
        raise SplitRefused(
            f"{len(speakers)} speakers is too few for a grouped split; "
            f"at least {min_speakers} are needed."
        )

    rng = random.Random(seed)
    rng.shuffle(speakers)
    cut = max(1, min(len(speakers) - 1, int(len(speakers) * frac)))
    train_sp = set(speakers[:cut])
    train = [u for u in utterances if u.speaker in train_sp]
    test = [u for u in utterances if u.speaker not in train_sp]
    return Split(
        train, test, "speaker",
        [
            f"Grouped by speaker: {len(train_sp)} speakers in train, "
            f"{len(speakers) - len(train_sp)} held out.",
            "No speaker appears on both sides.",
        ],
    )


def accent_split(
    utterances: list[Utterance], held_out: str, seed: int = 0
) -> Split:
    """Hold out one accent group entirely.

    ATC is international and accented speech is a documented failure mode, so
    the number that matters is performance on an accent the model has not been
    tuned on.
    """
    labelled = [u for u in utterances if u.accent is not None]
    if len(labelled) != len(utterances):
        raise SplitRefused(
            f"{len(utterances) - len(labelled)} utterances have no accent label; "
            "an accent split on partially labelled data would silently mix the "
            "held-out group into training."
        )
    test = [u for u in utterances if u.accent == held_out]
    train = [u for u in utterances if u.accent != held_out]
    if not test:
        raise SplitRefused(f"no utterances carry accent label {held_out!r}.")
    if not train:
        raise SplitRefused(f"every utterance carries accent {held_out!r}.")
    return Split(
        train, test, f"accent:{held_out}",
        [
            f"Held out all {len(test)} utterances labelled {held_out!r}.",
            "Training saw no example of this accent group.",
        ],
    )


def leaked_speakers(split: Split) -> list[str] | None:
    """Speakers appearing on both sides, or None when identity is unknown.

    None is reported as unknown, not as zero. Zero leakage on unidentified data
    means the check could not run, which is a different statement from the data
    being clean.
    """
    tr = {u.speaker for u in split.train if u.speaker}
    te = {u.speaker for u in split.test if u.speaker}
    if not tr or not te:
        return None
    return sorted(tr & te)


def load_jsonl(path: str | Path) -> list[Utterance]:
    out: list[Utterance] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(Utterance(**json.loads(line)))
    return out


def save_jsonl(utterances: list[Utterance], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for u in utterances:
            fh.write(json.dumps(asdict(u)) + "\n")


def provenance(utterances: list[Utterance]) -> dict:
    """What this corpus actually is, recorded beside every result."""
    return {
        "n_utterances": len(utterances),
        "n_speakers": len({u.speaker for u in utterances if u.speaker}),
        "speaker_coverage": round(speaker_coverage(utterances), 4),
        "grouping_meaningful": grouping_is_meaningful(utterances),
        "accents": sorted({u.accent for u in utterances if u.accent}),
        "has_audio": sum(u.audio_path is not None for u in utterances),
        "total_duration_s": round(
            sum(u.duration_s or 0.0 for u in utterances), 1
        ),
    }
