# ATC transcription benchmark

Speech recognition on air traffic control audio, scored on the errors that
matter operationally rather than on word error rate alone.

The argument is one sentence: **a transcript that renders every word correctly
except one digit of the callsign has a low WER and routes an instruction to the
wrong aircraft.** WER cannot see that, because it treats "descend" and "123" as
equally important tokens. So this bench reports WER, and then reports four
things WER hides.

| Metric | What it answers |
|---|---|
| Word error rate | the number everybody quotes |
| **Callsign accuracy** | did the transcript name the right aircraft |
| **Critical token recall** | did it get the flight level, heading, runway, squawk right |
| **Digit fidelity** | did any digit change identity or position |
| **Hallucination rate** | did it emit words where there was no speech |

## Quick start

```bash
pip install jiwer numpy scipy pytest
python -m pytest tests/ -q                  # 66 tests
python -m atcbench.cli standin --n 400      # whole bench, no network needed
```

On Windows:

```powershell
.\run_all.ps1 -QuickOnly                    # stand-in only
.\run_all.ps1 -Dataset atcosim -Limit 300   # download, transcribe, score
```

## What runs where

The scoring layer is the deliverable, and it runs anywhere. It is validated
against a stand-in corpus with errors planted on purpose, so each metric can be
checked before it is ever pointed at a model: if a metric cannot find an error
that was deliberately inserted, the metric is broken, and that is far easier to
establish here than on real output where a missed error looks like a correct
transcription.

The ASR arms need `torch`, `transformers` and reachable model weights, plus a
GPU for anything above `whisper-tiny`. `scripts/prepare_corpus.py` pulls
**ATCOSIM** (University of Innsbruck) and the public **ATCO2** test set from the
model hub. Neither corpus is redistributed here, and both carry their own terms.

## Results on the stand-in corpus

400 utterances, errors planted by category, scored by the same code path the
real arms use:

```
| Arm            | WER   | Callsign acc. | Critical recall | Digit fidelity | Hallucination |
|----------------|-------|---------------|-----------------|----------------|---------------|
| oracle         | 0.000 | 100.0%        | 100.0%          | 100.0%         | 0.0%          |
| stand-in ASR   | 0.104 | 75.5%         | 89.7%           | 58.3%          | 22.5%         |
```

A word error rate of 0.104 reads as a system that is working. One transcript in
four names the wrong aircraft, two in five contain a digit that changed, and on
segments with no speech in them the system invents an instruction 22.5% of the
time.

That gap is the entire point. It is manufactured here, deliberately and
transparently, so that the measurement can be trusted before it is used on a
real model where the gap has to be discovered rather than planted.

## Design decisions worth naming

**The callsign parser fails closed.** When no callsign can be extracted,
`extract` returns `None`, and those utterances are excluded from callsign
accuracy with the exclusion counted and printed. They are not scored as correct,
not scored as errors, and above all not given a synthetic identifier. A parser
that invents an identifier when it cannot find one turns every utterance into
its own aircraft, and every consistency check downstream then passes for the
wrong reason.

**The speaker-grouped split refuses rather than degrading.** ATCOSIM has few
speakers and many utterances each, so a random split puts the same voice on both
sides and measures memorisation. `speaker_split` raises `SplitRefused` when
speaker identity is missing, when identifiers are close to one per utterance, or
when there are too few speakers to hold any out. A grouped split that silently
becomes a random split reports a better number and passes every leakage check,
because nothing can be shared when every group has one member.

**Zero leakage on unidentified data is reported as unknown.** `leaked_speakers`
returns `None`, not an empty list. "The check could not run" and "the data is
clean" are different statements and must not print the same way.

**Normalisation may change form, never content.** Spoken digits become written
ones and phonetic letters become letters, but digit identity and order are
preserved, and `digit_signature` exists so a test can prove it. Over-aggressive
normalisation is how an ASR benchmark quietly scores a wrong transcript as right.

**Zero-width confidence intervals say why they are zero width.** Every resample
scoring identically because the arm is perfect is a result. Every resample
scoring identically because there were four utterances is not. Printing
`[1.000, 1.000]` for both invites the second to be read as the first.

**Degradations are exact.** `add_noise(x, 10.0)` produces a 10 dB SNR, and a
test measures it back out of the signal to 0.25 dB. The VHF filter is the real
300–3400 Hz voice channel, which removes most of the energy distinguishing
"five" from "nine", which is why ICAO says "fife" and "niner" in the first
place.

## A bug this found in itself

"Delta" is Delta Air Lines' telephony callsign. It is also the NATO phonetic
word for the letter D.

The first normaliser mapped every phonetic word to a bare letter, so
`delta two one seven` became `d217`, which the callsign extractor read as an
aircraft registration rather than a flight number. Reference and hypothesis then
both parsed as tail numbers and never matched the airline reading, so every
Delta utterance silently dropped out of callsign accuracy. It surfaced only
because the planted-error test asserts that a deliberately corrupted callsign is
caught, and it was being reported as **unknown** rather than as wrong.

The fix reads an ambiguous word as a letter only when its spelled run contains
another spelled letter, which is what a registration looks like and what a
flight number does not:

```
delta two one seven       -> delta 217     (operator + flight number)
delta alpha bravo one two -> dab12         (registration)
```

Both readings are now regression tested by name.

## Layout

```
atcbench/
  normalize.py   ATC text normalisation; form may change, content may not
  callsign.py    callsign extraction and comparison, fails closed
  metrics.py     WER, callsign accuracy, critical tokens, hallucination, bootstrap CIs
  audio.py       VHF bandpass, exact-SNR noise, clipping, late keying, squelch tails
  data.py        corpus loading, random / speaker / accent splits, refusals
  standin.py     corpus with errors planted by category
  asr.py         Whisper wrapper, imports deferred so the rest runs without it
  evaluate.py    arm runner and baseline comparison
  report.py      markdown report
  cli.py         standin / transcribe / stress / score / split
scripts/
  prepare_corpus.py   ATCOSIM and ATCO2 from the model hub
tests/
  test_atcbench.py    66 tests
run_all.ps1      Windows runner
```

## Limitations

- **The headline numbers above are from a stand-in corpus**, not from a model.
  They demonstrate that the scoring works; they say nothing about Whisper.
- **The telephony table is not exhaustive.** It covers the carriers that
  dominate the public corpora. An unlisted operator is still captured as a
  callsign, it just has no ICAO code to compare through.
- **Critical token patterns assume standard phraseology.** Non-standard
  transmissions, and there are many, will not match.
- **No fine-tuning arm is included.** The baseline and prompted arms are
  implemented; fine-tuning is the obvious next step and is not here.
- **Accent labels depend on the corpus having them.** Where they are absent, the
  accent split refuses rather than inventing groups.
- **Hallucination is measured on empty-reference segments only.** Hallucination
  inside speech, where a model invents a plausible instruction over a real one,
  is harder to detect and is not measured here.

## Data

ATCOSIM: University of Innsbruck. ATCO2: the ATCO2 project consortium; the 1-hour
test set is public and the full corpus is licensed separately. Check the terms on
each dataset page. Neither is redistributed in this repository.

Code: MIT.
