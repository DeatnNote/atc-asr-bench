"""Run an arm and collect results."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .data import Utterance, provenance
from .metrics import (
    Aggregate, SampleScore, aggregate, bootstrap_ci,
    callsign_statistic, score_sample, wer_statistic,
)


@dataclass
class ArmResult:
    name: str
    aggregate: Aggregate
    wer_ci: tuple[float, float] | None
    callsign_ci: tuple[float, float] | None
    n: int
    seconds: float
    config: dict = field(default_factory=dict)
    sample_scores: list[SampleScore] = field(default_factory=list)

    def to_dict(self, include_samples: bool = False) -> dict:
        out = {
            "name": self.name,
            "n": self.n,
            "seconds": round(self.seconds, 2),
            "config": self.config,
            "aggregate": asdict(self.aggregate),
            "wer_ci": list(self.wer_ci) if self.wer_ci else None,
            "callsign_ci": list(self.callsign_ci) if self.callsign_ci else None,
        }
        if include_samples:
            out["samples"] = [asdict(s) for s in self.sample_scores]
        return out


def run_arm(
    name: str,
    references: list[Utterance],
    hypotheses: dict[str, str],
    config: dict | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> ArmResult:
    """Score one set of hypotheses against the references."""
    started = time.time()
    missing = [u.uid for u in references if u.uid not in hypotheses]
    scores = [
        score_sample(u.uid, u.text, hypotheses.get(u.uid, ""))
        for u in references
    ]
    agg = aggregate(scores)
    if missing:
        agg.notes.append(
            f"{len(missing)} of {len(references)} utterances had no hypothesis "
            "and were scored as empty output, not dropped."
        )
    return ArmResult(
        name=name,
        aggregate=agg,
        wer_ci=bootstrap_ci(scores, wer_statistic, n_boot=n_boot, seed=seed),
        callsign_ci=bootstrap_ci(scores, callsign_statistic, n_boot=n_boot, seed=seed),
        n=len(references),
        seconds=time.time() - started,
        config=config or {},
        sample_scores=scores,
    )


def compare(baseline: ArmResult, candidate: ArmResult) -> dict:
    """What changed, and whether the headline metric and the operational one
    moved in the same direction.

    The interesting case is when they do not."""
    b, c = baseline.aggregate, candidate.aggregate
    wer_delta = c.wer - b.wer
    cs_delta = None
    if b.callsign_accuracy is not None and c.callsign_accuracy is not None:
        cs_delta = c.callsign_accuracy - b.callsign_accuracy

    verdict = "inconclusive"
    if cs_delta is not None:
        wer_better = wer_delta < -1e-9
        cs_better = cs_delta > 1e-9
        if wer_better and not cs_better and cs_delta < -1e-9:
            verdict = "wer_improved_callsign_regressed"
        elif wer_better and cs_better:
            verdict = "both_improved"
        elif not wer_better and cs_better:
            verdict = "callsign_improved_wer_regressed"
        elif abs(wer_delta) < 1e-9 and abs(cs_delta) < 1e-9:
            verdict = "no_change"
        else:
            verdict = "both_regressed_or_flat"

    return {
        "baseline": baseline.name,
        "candidate": candidate.name,
        "wer": {"baseline": b.wer, "candidate": c.wer, "delta": wer_delta},
        "callsign_accuracy": {
            "baseline": b.callsign_accuracy,
            "candidate": c.callsign_accuracy,
            "delta": cs_delta,
        },
        "critical_recall": {
            "baseline": b.critical_recall,
            "candidate": c.critical_recall,
        },
        "hallucination_rate": {
            "baseline": b.hallucination_rate,
            "candidate": c.hallucination_rate,
        },
        "verdict": verdict,
    }


def save_results(
    path: str | Path,
    arms: list[ArmResult],
    references: list[Utterance],
    extra: dict | None = None,
    include_samples: bool = False,
) -> None:
    payload = {
        "provenance": provenance(references),
        "arms": [a.to_dict(include_samples=include_samples) for a in arms],
    }
    if extra:
        payload.update(extra)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
