"""Markdown report. Numbers come from the result objects, never from memory."""

from __future__ import annotations

from pathlib import Path

from .data import Utterance, provenance
from .evaluate import ArmResult


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def _ci(ci: tuple[float, float] | None, as_pct: bool = False, n: int = 0) -> str:
    """Render an interval, and say WHY it is zero width when it is.

    A zero-width interval has two very different causes. Every resample scoring
    identically because the arm is perfect is a real result. Every resample
    scoring identically because there were four utterances is not. Printing
    "[1.000, 1.000]" for both invites the second to be read as the first.
    """
    if ci is None:
        return "not computable"
    lo, hi = ci
    if abs(hi - lo) < 1e-12:
        if n >= 30:
            return "zero width (every resample identical: no variation to measure)"
        return f"zero width (only {n} samples; not informative)"
    return f"[{lo:.1%}, {hi:.1%}]" if as_pct else f"[{lo:.3f}, {hi:.3f}]"


def arms_table(arms: list[ArmResult]) -> str:
    head = (
        "| Arm | WER | WER 95% CI | Callsign acc. | Callsign 95% CI | "
        "Critical recall | Digit fidelity | Hallucination |\n"
        "|---|---|---|---|---|---|---|---|\n"
    )
    rows = []
    for a in arms:
        g = a.aggregate
        rows.append(
            f"| {a.name} | {g.wer:.3f} | {_ci(a.wer_ci, n=a.n)} | "
            f"{_pct(g.callsign_accuracy)} | "
            f"{_ci(a.callsign_ci, as_pct=True, n=g.callsign_scored)} | "
            f"{_pct(g.critical_recall)} | {_pct(g.digit_fidelity)} | "
            f"{_pct(g.hallucination_rate)} |"
        )
    return head + "\n".join(rows) + "\n"


def build_report(
    arms: list[ArmResult],
    references: list[Utterance],
    comparisons: list[dict] | None = None,
    title: str = "ATC transcription benchmark",
) -> str:
    prov = provenance(references)
    out: list[str] = [f"# {title}\n"]

    out.append("## Corpus\n")
    out.append(
        f"- {prov['n_utterances']} utterances, "
        f"{prov['n_speakers']} identified speakers "
        f"({prov['speaker_coverage']:.0%} coverage)\n"
        f"- Speaker grouping meaningful: {prov['grouping_meaningful']}\n"
        f"- Accent groups: {', '.join(prov['accents']) or 'none labelled'}\n"
        f"- Audio attached to {prov['has_audio']} utterances, "
        f"{prov['total_duration_s']} seconds total\n"
    )
    if not prov["grouping_meaningful"] and prov["n_speakers"]:
        out.append(
            "\n> Speaker ids are close to one per utterance. Any result labelled "
            "as a grouped split on this corpus would be a random split under "
            "another name.\n"
        )

    out.append("\n## Results\n")
    out.append(arms_table(arms))

    notes = [(a.name, n) for a in arms for n in a.aggregate.notes]
    if notes:
        out.append("\n### What the numbers exclude\n")
        for name, note in notes:
            out.append(f"- **{name}**: {note}\n")

    if comparisons:
        out.append("\n## Comparisons\n")
        for c in comparisons:
            wer = c["wer"]
            cs = c["callsign_accuracy"]
            cs_delta = "n/a" if cs["delta"] is None else f"{cs['delta']:+.1%}"
            out.append(
                f"\n### {c['candidate']} against {c['baseline']}\n\n"
                f"- WER {wer['baseline']:.3f} to {wer['candidate']:.3f} "
                f"({wer['delta']:+.3f})\n"
                f"- Callsign accuracy {_pct(cs['baseline'])} to "
                f"{_pct(cs['candidate'])} ({cs_delta})\n"
                f"- Verdict: `{c['verdict']}`\n"
            )
            if c["verdict"] == "wer_improved_callsign_regressed":
                out.append(
                    "\n> The headline metric improved while the operational one "
                    "got worse. A report that carried WER alone would have "
                    "recommended this change.\n"
                )

    out.append(
        "\n## How to read these\n\n"
        "WER treats every word as equally important. On an ATC channel it is "
        "not: a transcript that renders every word correctly except one digit "
        "of the callsign has a low WER and routes an instruction to the wrong "
        "aircraft. Callsign accuracy and critical token recall are the numbers "
        "that describe whether the output is usable. Hallucination rate is "
        "measured on segments with no speech in them, where the correct output "
        "is nothing.\n"
    )
    return "".join(out)


def save_report(text: str, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
