"""Pull ATCO2 and ATCOSIM down from the hub and write them as a corpus.

Run this on a machine that can reach huggingface.co. It writes a references
jsonl plus the audio files, which everything else in the package consumes.

    python scripts/prepare_corpus.py --dataset atcosim --out data/atcosim

Both corpora are released for research use. ATCOSIM comes from the University
of Innsbruck; ATCO2 from the ATCO2 project consortium, whose test set is public
while the full corpus is licensed. Check the terms on the dataset page before
using either for anything beyond evaluation, and do not redistribute the audio.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atcbench.data import Utterance, parse_speaker, provenance, save_jsonl  # noqa: E402

# Candidate mirrors, tried in order. Hub contents move, so a failure here is a
# reason to check the dataset page rather than to assume the corpus is gone.
SOURCES = {
    "atcosim": ["jlvdoorn/atcosim", "Jzuluaga/atcosim_corpus"],
    "atco2": ["Jzuluaga/atco2_corpus_1h", "luigisaetta/atco2_atcosim"],
    "combined": ["luigisaetta/atco2_atcosim"],
}

TEXT_FIELDS = ("text", "transcript", "transcription", "sentence")


def _first_present(row: dict, names) -> str | None:
    for n in names:
        if n in row and row[n]:
            return str(row[n])
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=sorted(SOURCES), default="atcosim")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="data/corpus")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--accent-field", default=None,
                    help="column holding an accent or L1 label, if the "
                         "dataset has one")
    args = ap.parse_args()

    try:
        import soundfile as sf
        from datasets import load_dataset
    except ImportError as exc:
        print(f"missing dependency: {exc}. pip install datasets soundfile",
              file=sys.stderr)
        return 2

    ds = None
    errors = []
    for name in SOURCES[args.dataset]:
        try:
            ds = load_dataset(name, split=args.split)
            print(f"loaded {name} [{args.split}]: {len(ds)} rows")
            break
        except Exception as exc:  # noqa: BLE001 - report and try the next
            errors.append(f"  {name}: {exc}")
    if ds is None:
        print("could not load any source for "
              f"{args.dataset!r}:\n" + "\n".join(errors), file=sys.stderr)
        return 1

    out = Path(args.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)

    utterances: list[Utterance] = []
    no_text = 0
    no_speaker = 0
    for i, row in enumerate(ds):
        if args.limit and i >= args.limit:
            break
        text = _first_present(row, TEXT_FIELDS)
        if not text:
            no_text += 1
            continue

        audio = row.get("audio")
        path = None
        duration = None
        if isinstance(audio, dict) and "array" in audio:
            path = out / "audio" / f"u{i:06d}.wav"
            sf.write(str(path), audio["array"], audio.get("sampling_rate", 16000))
            duration = len(audio["array"]) / audio.get("sampling_rate", 16000)
        elif isinstance(audio, dict) and audio.get("path"):
            path = Path(audio["path"])

        src_path = (audio or {}).get("path") if isinstance(audio, dict) else None
        speaker = parse_speaker(
            src_path or (str(path) if path else None),
            fallback=row.get("speaker_id") or row.get("speaker"),
        )
        if speaker is None:
            no_speaker += 1

        utterances.append(Utterance(
            uid=f"u{i:06d}",
            text=text,
            speaker=speaker,
            accent=row.get(args.accent_field) if args.accent_field else None,
            audio_path=str(path) if path else None,
            duration_s=round(duration, 3) if duration else None,
        ))

    save_jsonl(utterances, out / "references.jsonl")
    prov = provenance(utterances)
    print(f"\nwrote {len(utterances)} utterances to {out / 'references.jsonl'}")
    print(f"skipped {no_text} rows with no transcript")
    if no_speaker:
        print(f"\n{no_speaker} of {len(utterances)} utterances have NO speaker id.")
        print("A speaker-grouped split will refuse on this corpus, which is "
              "correct: it cannot be made honestly without identity.")
    print(f"\nprovenance: {prov}")
    if not prov["grouping_meaningful"] and prov["n_speakers"]:
        print("\nWARNING: speaker ids look close to one per utterance. Grouping "
              "by them would be a random split under another name.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
