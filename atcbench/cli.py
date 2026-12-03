"""Command line interface.

Note on --quick: the flag is applied as DEFAULTS ON THE SUBPARSER before
parsing, not by overwriting values afterwards. Overwriting afterwards silently
discards anything the user passed explicitly, so `--quick --boot 50` would
ignore the 50. A subparser's own defaults also take precedence over defaults set
on the parent, so they have to be set on the subparser itself.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

QUICK_DEFAULTS = {
    "n": 60,
    "boot": 100,
    "model": "openai/whisper-tiny.en",
    "limit": 20,
}


def _add_common(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--out", default="results", help="output directory")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--boot", type=int, default=1000,
                    help="bootstrap resamples for confidence intervals")


def build_parser(quick: bool = False) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="atcbench",
        description="Benchmark ATC transcription on the errors that matter.",
    )
    p.add_argument("--quick", action="store_true",
                   help="small, fast settings for a smoke run")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("standin", help="run the whole bench on planted errors")
    _add_common(s)
    s.add_argument("--n", type=int, default=240)
    s.add_argument("--silent-fraction", type=float, default=0.1)

    t = sub.add_parser("transcribe", help="run Whisper over a corpus")
    _add_common(t)
    t.add_argument("--corpus", required=True, help="references jsonl")
    t.add_argument("--model", default="openai/whisper-small.en")
    t.add_argument("--prompt", action="store_true",
                   help="supply an ATC vocabulary prompt")
    t.add_argument("--degradation", default="clean")
    t.add_argument("--limit", type=int, default=None)

    st = sub.add_parser("stress", help="transcribe across every degradation")
    _add_common(st)
    st.add_argument("--corpus", required=True)
    st.add_argument("--model", default="openai/whisper-small.en")
    st.add_argument("--limit", type=int, default=None)

    sc = sub.add_parser("score", help="score hypotheses against references")
    _add_common(sc)
    sc.add_argument("--corpus", required=True)
    sc.add_argument("--hypotheses", required=True, nargs="+",
                    help="one or more name=path.json files")

    sp = sub.add_parser("split", help="inspect how a corpus can be split")
    _add_common(sp)
    sp.add_argument("--corpus", required=True)

    if quick:
        # Defaults live on the subparser, which is what argparse consults last.
        for name, action in sub.choices.items():
            for key, value in QUICK_DEFAULTS.items():
                if any(a.dest == key for a in action._actions):
                    action.set_defaults(**{key: value})
    return p


def cmd_standin(args) -> int:
    from .evaluate import compare, run_arm, save_results
    from .report import build_report, save_report
    from .standin import build_corpus

    refs, hyps, planted = build_corpus(
        n=args.n, seed=args.seed, silent_fraction=args.silent_fraction
    )
    arm = run_arm("stand-in ASR", refs, hyps,
                  config={"source": "planted errors"},
                  n_boot=args.boot, seed=args.seed)

    perfect = {u.uid: u.text for u in refs}
    oracle = run_arm("oracle (reference as hypothesis)", refs, perfect,
                     config={"source": "references"},
                     n_boot=args.boot, seed=args.seed)

    out = Path(args.out)
    save_results(out / "standin_results.json", [oracle, arm], refs,
                 extra={"planted_errors": [p.__dict__ for p in planted]})
    text = build_report([oracle, arm], refs,
                        comparisons=[compare(oracle, arm)],
                        title="ATC transcription benchmark (stand-in corpus)")
    save_report(text, out / "standin_report.md")

    print(f"utterances        : {len(refs)}")
    print(f"planted errors    : {len(planted)}")
    print(f"WER               : {arm.aggregate.wer:.3f}")
    cs = arm.aggregate.callsign_accuracy
    print(f"callsign accuracy : {'n/a' if cs is None else f'{cs:.1%}'}")
    hr = arm.aggregate.hallucination_rate
    print(f"hallucination rate: {'n/a' if hr is None else f'{hr:.1%}'}")
    print(f"written to        : {out.resolve()}")
    return 0


def cmd_split(args) -> int:
    from .data import (SplitRefused, accent_split, leaked_speakers, load_jsonl,
                       provenance, random_split, speaker_split)

    refs = load_jsonl(args.corpus)
    print(json.dumps(provenance(refs), indent=2))
    rnd = random_split(refs, seed=args.seed)
    print(f"\nrandom split: {len(rnd.train)} train / {len(rnd.test)} test")
    leaked = leaked_speakers(rnd)
    print(f"  speakers on both sides: "
          f"{'unknown (no speaker ids)' if leaked is None else len(leaked)}")
    try:
        sp = speaker_split(refs, seed=args.seed)
        print(f"\nspeaker split: {len(sp.train)} train / {len(sp.test)} test")
        print(f"  leaked: {leaked_speakers(sp)}")
    except SplitRefused as exc:
        print(f"\nspeaker split REFUSED: {exc}")
    accents = sorted({u.accent for u in refs if u.accent})
    for acc in accents:
        try:
            asp = accent_split(refs, acc)
            print(f"\naccent split holding out {acc!r}: "
                  f"{len(asp.train)} train / {len(asp.test)} test")
        except SplitRefused as exc:
            print(f"\naccent split {acc!r} REFUSED: {exc}")
    return 0


def cmd_transcribe(args) -> int:
    import numpy as np
    from .asr import ATC_PROMPT, WhisperASR, available
    from .audio import DEGRADATIONS
    from .data import load_jsonl

    ok, why = available()
    if not ok:
        print(f"cannot transcribe: {why}", file=sys.stderr)
        return 2
    if args.degradation not in DEGRADATIONS:
        print(f"unknown degradation {args.degradation!r}; "
              f"choose from {', '.join(DEGRADATIONS)}", file=sys.stderr)
        return 2

    import soundfile as sf

    refs = load_jsonl(args.corpus)
    if args.limit:
        refs = refs[: args.limit]
    asr = WhisperASR(args.model, prompt=ATC_PROMPT if args.prompt else None)
    degrade = DEGRADATIONS[args.degradation]

    hyps: dict[str, str] = {}
    skipped = 0
    for i, u in enumerate(refs, 1):
        if not u.audio_path or not Path(u.audio_path).exists():
            skipped += 1
            continue
        audio, sr = sf.read(u.audio_path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = degrade(np.asarray(audio), seed=args.seed)
        hyps[u.uid] = asr.transcribe_array(audio) if len(audio) else ""
        if i % 25 == 0:
            print(f"  {i}/{len(refs)}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{Path(args.model).name}_{args.degradation}"
    if args.prompt:
        tag += "_prompted"
    path = out / f"hyp_{tag}.json"
    path.write_text(json.dumps(hyps, indent=2), encoding="utf-8")
    print(f"transcribed {len(hyps)} utterances, skipped {skipped} with no audio")
    print(f"written to {path}")
    return 0


def cmd_stress(args) -> int:
    from .audio import DEGRADATIONS

    rc = 0
    for name in DEGRADATIONS:
        print(f"\n=== {name} ===", flush=True)
        sub = argparse.Namespace(**vars(args))
        sub.degradation = name
        sub.prompt = False
        rc |= cmd_transcribe(sub)
    return rc


def cmd_score(args) -> int:
    from .evaluate import compare, run_arm, save_results
    from .data import load_jsonl
    from .report import build_report, save_report

    refs = load_jsonl(args.corpus)
    arms = []
    for spec in args.hypotheses:
        if "=" in spec:
            name, path = spec.split("=", 1)
        else:
            name, path = Path(spec).stem, spec
        hyps = json.loads(Path(path).read_text(encoding="utf-8"))
        arms.append(run_arm(name, refs, hyps, config={"file": path},
                            n_boot=args.boot, seed=args.seed))

    comparisons = [compare(arms[0], a) for a in arms[1:]] if len(arms) > 1 else []
    out = Path(args.out)
    save_results(out / "results.json", arms, refs,
                 extra={"comparisons": comparisons})
    save_report(build_report(arms, refs, comparisons), out / "report.md")
    for a in arms:
        cs = a.aggregate.callsign_accuracy
        print(f"{a.name:40s} WER {a.aggregate.wer:.3f}  "
              f"callsign {'n/a' if cs is None else f'{cs:.1%}'}")
    print(f"written to {out.resolve()}")
    return 0


COMMANDS = {
    "standin": cmd_standin,
    "transcribe": cmd_transcribe,
    "stress": cmd_stress,
    "score": cmd_score,
    "split": cmd_split,
}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    quick = "--quick" in argv
    args = build_parser(quick=quick).parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
