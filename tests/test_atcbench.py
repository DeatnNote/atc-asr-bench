"""Tests for atcbench.

Three kinds live here:

1. Does the scoring find errors that were planted on purpose.
2. Does normalisation change form without changing content.
3. Do the guards refuse when they should, rather than failing open.

The third kind is the reason this file exists. A check that quietly succeeds on
data it cannot actually check is worse than no check.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from atcbench import audio as A
from atcbench import callsign as C
from atcbench import data as D
from atcbench import evaluate as E
from atcbench import metrics as M
from atcbench import normalize as N
from atcbench import standin as S


# --------------------------------------------------------------------------
# normalisation: form may change, content may not
# --------------------------------------------------------------------------

def test_spoken_digits_become_written():
    assert N.normalize("flight level two five zero") == "flight level 250"


def test_icao_digit_variants_agree():
    assert N.normalize("niner tree fife") == N.normalize("nine three five")


def test_nato_alphabet_maps_to_letters():
    assert N.normalize("november one two three alpha bravo") == "n123ab"


def test_multiplier_words_do_not_join_digit_runs():
    # "two thousand five hundred" must not collapse to "25".
    out = N.normalize("climb two thousand five hundred")
    assert "25" not in out.split()
    assert "thousand" in out


def test_markup_is_stripped():
    assert N.normalize("speedbird [unintelligible] one two three") == \
        "speedbird 123"


def test_normalisation_does_not_repair_a_wrong_digit():
    # The whole risk of normalisation: making a wrong transcript look right.
    assert N.normalize("heading zero niner zero") != N.normalize("heading zero eight zero")


def test_delta_is_an_operator_before_a_number_and_a_letter_in_a_registration():
    """Regression test for a collision found while building this.

    "Delta" is both Delta Air Lines' telephony callsign and the NATO word for
    D. Mapping every phonetic word to a bare letter turned "delta two one
    seven" into "d217", which the callsign extractor read as a tail number and
    which therefore never matched the reference. The planted-error test caught
    it as an uncaught error rather than as a wrong answer, which is the only
    reason it was visible at all.
    """
    assert N.normalize("delta two one seven descend") == "delta 217 descend"
    cs = C.extract("delta two one seven descend")
    assert cs is not None and cs.icao == "DAL" and cs.number == "217"

    # The other reading still has to work: inside a spelled run it is a letter.
    assert N.normalize("delta alpha bravo one two") == "dab12"


def test_ambiguous_letter_words_resolve_by_context():
    for word, icao in [("delta", "DAL"), ("india", None)]:
        out = N.normalize(f"{word} four five zero")
        assert out.startswith(word), f"{word} before a number is a name, not a letter"


def test_digit_signature_preserves_order():
    assert N.digit_signature("squawk seven four six five") == "7465"
    assert N.digit_signature("squawk four seven six five") == "4765"


@pytest.mark.parametrize("text", [
    "speedbird one two three descend flight level two five zero",
    "lufthansa four five zero turn right heading zero niner zero",
    "united eight eight squawk seven four six five",
])
def test_normalisation_is_idempotent(text):
    once = N.normalize(text)
    assert N.normalize(once) == once


# --------------------------------------------------------------------------
# callsign extraction: must fail closed
# --------------------------------------------------------------------------

def test_extracts_telephony_callsign():
    cs = C.extract("speedbird one two three descend flight level two five zero")
    assert cs is not None
    assert cs.icao == "BAW"
    assert cs.number == "123"
    assert cs.key() == "baw123"


def test_extracts_multiword_operator():
    cs = C.extract("air france three four five contact tower")
    assert cs is not None and cs.icao == "AFR" and cs.number == "345"


def test_extracts_tail_number():
    cs = C.extract("november one two three alpha bravo cleared for takeoff")
    assert cs is not None and cs.raw == "n123ab"


def test_returns_none_when_no_callsign_present():
    # This is the guard. A hash of the utterance here would make every
    # utterance its own aircraft and every comparison trivially consistent.
    assert C.extract("cleared for takeoff runway two four left") is None
    assert C.extract("") is None
    assert C.extract("[unintelligible]") is None


def test_same_aircraft_returns_none_not_false_when_unparseable():
    out = C.same_aircraft("speedbird one two three", "cleared to land")
    assert out is None, "unparseable must be unknown, not a mismatch"


def test_same_aircraft_detects_single_digit_change():
    assert C.same_aircraft(
        "speedbird one two three descend",
        "speedbird one two four descend",
    ) is False


def test_operator_synonyms_compare_equal_via_icao():
    assert C.same_aircraft("speedbird one two three", "speedbird 123") is True


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

def test_perfect_transcript_scores_perfectly():
    ref = "speedbird one two three descend flight level two five zero"
    s = M.score_sample("u1", ref, ref)
    assert s.wer == 0.0
    assert s.callsign_correct is True
    assert s.digits_match is True
    assert s.critical_correct == s.critical_total == 1


def test_small_wer_can_hide_a_callsign_error():
    ref = "speedbird one two three descend flight level two five zero"
    hyp = "speedbird one two four descend flight level two five zero"
    s = M.score_sample("u1", ref, hyp)
    assert s.wer < 0.20, "one token in six is a small WER"
    assert s.callsign_correct is False, "and the transcript is unusable"


def test_critical_token_error_is_caught():
    ref = "speedbird one two three descend flight level two five zero"
    hyp = "speedbird one two three descend flight level two four zero"
    s = M.score_sample("u1", ref, hyp)
    assert s.callsign_correct is True
    assert s.critical_correct == 0 and s.critical_total == 1
    assert s.digits_match is False


def test_disfluency_moves_wer_without_touching_content():
    ref = "speedbird one two three descend flight level two five zero"
    hyp = "speedbird one two three uh descend flight level two five zero"
    s = M.score_sample("u1", ref, hyp)
    assert s.wer > 0.0
    assert s.callsign_correct is True
    assert s.digits_match is True
    assert s.critical_correct == s.critical_total


def test_empty_reference_counts_output_as_hallucination():
    s = M.score_sample("u1", "", "lufthansa one two three contact tower")
    assert s.reference_empty is True
    # "lufthansa 123 contact tower" after normalisation
    assert s.hallucinated_words == 4
    assert math.isnan(s.wer)


def test_silence_in_silence_out_is_not_a_hallucination():
    s = M.score_sample("u1", "", "")
    assert s.hallucinated_words == 0
    assert s.digits_match is True


def test_aggregate_excludes_unparseable_from_callsign_rate():
    scores = [
        M.score_sample("a", "speedbird one two three descend", "speedbird one two three descend"),
        M.score_sample("b", "cleared for takeoff", "cleared for takeoff"),
    ]
    agg = M.aggregate(scores)
    assert agg.callsign_scored == 1
    assert agg.callsign_unparseable == 1
    assert agg.callsign_accuracy == 1.0
    assert any("excluded" in n for n in agg.notes)


def test_aggregate_warns_when_most_samples_unparseable():
    scores = [M.score_sample(str(i), "cleared for takeoff", "cleared for takeoff")
              for i in range(5)]
    scores.append(M.score_sample("x", "speedbird one two three descend",
                                 "speedbird one two three descend"))
    agg = M.aggregate(scores)
    assert any("minority of the data" in n for n in agg.notes)


def test_critical_recall_undefined_rather_than_perfect_when_no_items():
    scores = [M.score_sample("a", "roger", "roger")]
    agg = M.aggregate(scores)
    assert agg.critical_recall is None
    assert any("undefined rather than perfect" in n for n in agg.notes)


def test_bootstrap_returns_none_on_too_few_samples():
    scores = [M.score_sample("a", "speedbird one two three descend",
                             "speedbird one two three descend")]
    assert M.bootstrap_ci(scores, M.callsign_statistic, n_boot=50) is None


def test_bootstrap_interval_brackets_the_point_estimate():
    scores = []
    for i in range(40):
        ref = f"speedbird one two {['three','four','five'][i % 3]} descend"
        hyp = ref if i % 4 else ref.replace("three", "niner")
        scores.append(M.score_sample(str(i), ref, hyp))
    point = M.callsign_statistic(scores)
    ci = M.bootstrap_ci(scores, M.callsign_statistic, n_boot=400, seed=1)
    assert ci is not None
    assert ci[0] <= point <= ci[1]
    assert ci[1] - ci[0] > 0.0, "a zero-width interval would read as certainty"


# --------------------------------------------------------------------------
# audio degradations: the SNR claimed is the SNR produced
# --------------------------------------------------------------------------

@pytest.fixture
def tone() -> np.ndarray:
    t = np.arange(A.SAMPLE_RATE) / A.SAMPLE_RATE
    return (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


@pytest.mark.parametrize("snr", [20.0, 10.0, 5.0, 0.0])
def test_added_noise_hits_the_requested_snr(tone, snr):
    noisy = A.add_noise(tone, snr, seed=3)
    assert abs(A.measure_snr_db(tone, noisy) - snr) < 0.25


def test_pink_noise_also_hits_the_requested_snr(tone):
    noisy = A.add_noise(tone, 10.0, kind="pink", seed=3)
    assert abs(A.measure_snr_db(tone, noisy) - 10.0) < 0.25


def test_unknown_noise_kind_raises(tone):
    with pytest.raises(ValueError):
        A.add_noise(tone, 10.0, kind="brown")


def test_vhf_bandpass_removes_out_of_band_energy():
    t = np.arange(A.SAMPLE_RATE) / A.SAMPLE_RATE
    low = (0.5 * np.sin(2 * np.pi * 80 * t)).astype(np.float32)
    inband = (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    assert A.rms(A.vhf_bandpass(low)) < 0.05 * A.rms(low)
    assert A.rms(A.vhf_bandpass(inband)) > 0.7 * A.rms(inband)


def test_clipping_limits_the_peak(tone):
    out = A.clip(tone, 0.3)
    assert np.max(np.abs(out)) <= 0.3 * np.max(np.abs(tone)) + 1e-6


def test_clip_threshold_is_validated(tone):
    with pytest.raises(ValueError):
        A.clip(tone, 0.0)


def test_onset_clipping_removes_the_requested_duration(tone):
    out = A.clip_onset(tone, 150.0)
    assert len(out) == len(tone) - int(A.SAMPLE_RATE * 0.15)


def test_onset_clipping_longer_than_signal_returns_empty(tone):
    assert len(A.clip_onset(tone, 5000.0)) == 0


def test_squelch_tail_adds_silence_with_no_speech(tone):
    out = A.squelch_tail(tone, 400.0)
    assert len(out) == len(tone) + int(A.SAMPLE_RATE * 0.4)


def test_every_registered_degradation_runs(tone):
    for name, fn in A.DEGRADATIONS.items():
        out = fn(tone, seed=0)
        assert isinstance(out, np.ndarray), name
        assert out.dtype == np.float32, name


# --------------------------------------------------------------------------
# splits: refuse rather than fail open
# --------------------------------------------------------------------------

def _corpus(n_speakers=5, per_speaker=8, accents=True):
    out = []
    for s in range(n_speakers):
        for i in range(per_speaker):
            out.append(D.Utterance(
                uid=f"s{s}u{i}", text="speedbird one two three descend",
                speaker=f"gf{s}",
                accent=(["germanic", "romance"][s % 2] if accents else None),
                audio_path=f"gf{s}/gf{s}_{i}.wav",
            ))
    return out


def test_speaker_split_keeps_speakers_apart():
    sp = D.speaker_split(_corpus(), seed=0)
    assert D.leaked_speakers(sp) == []
    assert sp.train and sp.test


def test_speaker_split_refuses_on_partial_identity():
    corpus = _corpus()
    corpus[0].speaker = None
    with pytest.raises(D.SplitRefused, match="known speaker"):
        D.speaker_split(corpus)


def test_speaker_split_refuses_when_ids_are_one_per_utterance():
    # The failure the pathology work turned up: an identifier that is unique per
    # item turns a grouped split into a random one, and the leakage check then
    # reports zero because nothing can possibly be shared.
    corpus = _corpus()
    for i, u in enumerate(corpus):
        u.speaker = f"spk{i}"
    with pytest.raises(D.SplitRefused, match="random split under another name"):
        D.speaker_split(corpus)


def test_speaker_split_refuses_with_too_few_speakers():
    with pytest.raises(D.SplitRefused, match="too few"):
        D.speaker_split(_corpus(n_speakers=2))


def test_parse_speaker_returns_none_rather_than_a_hash():
    assert D.parse_speaker("recording_without_speaker.wav") is None
    assert D.parse_speaker(None) is None
    assert D.parse_speaker("gf1/gf1_01_003.wav") == "gf1"


def test_leaked_speakers_reports_unknown_not_zero():
    corpus = _corpus()
    for u in corpus:
        u.speaker = None
    sp = D.random_split(corpus)
    assert D.leaked_speakers(sp) is None, "unknown is not the same as clean"


def test_random_split_is_labelled_as_an_upper_bound():
    sp = D.random_split(_corpus())
    assert any("upper bound" in n for n in sp.notes)


def test_accent_split_holds_out_the_whole_group():
    sp = D.accent_split(_corpus(), "germanic")
    assert all(u.accent == "germanic" for u in sp.test)
    assert all(u.accent != "germanic" for u in sp.train)


def test_accent_split_refuses_on_partial_labels():
    corpus = _corpus()
    corpus[0].accent = None
    with pytest.raises(D.SplitRefused, match="no accent label"):
        D.accent_split(corpus, "germanic")


def test_accent_split_refuses_on_unknown_accent():
    with pytest.raises(D.SplitRefused, match="no utterances carry"):
        D.accent_split(_corpus(), "martian")


def test_grouping_meaningful_detects_degenerate_ids():
    corpus = _corpus()
    assert D.grouping_is_meaningful(corpus) is True
    for i, u in enumerate(corpus):
        u.speaker = f"x{i}"
    assert D.grouping_is_meaningful(corpus) is False


def test_provenance_records_what_the_corpus_is():
    p = D.provenance(_corpus())
    assert p["n_utterances"] == 40
    assert p["n_speakers"] == 5
    assert p["speaker_coverage"] == 1.0
    assert p["grouping_meaningful"] is True


# --------------------------------------------------------------------------
# end to end on planted errors
# --------------------------------------------------------------------------

def test_standin_corpus_is_internally_consistent():
    refs, hyps, planted = S.build_corpus(n=120, seed=1)
    assert len(refs) == 120
    assert set(hyps) == {u.uid for u in refs}
    assert planted


def test_oracle_arm_scores_perfectly():
    refs, _, _ = S.build_corpus(n=80, seed=2)
    perfect = {u.uid: u.text for u in refs}
    arm = E.run_arm("oracle", refs, perfect, n_boot=50)
    assert arm.aggregate.wer == 0.0
    assert arm.aggregate.callsign_accuracy == 1.0
    assert arm.aggregate.digit_fidelity == 1.0
    assert arm.aggregate.hallucination_rate == 0.0


def test_every_planted_callsign_error_is_caught():
    refs, hyps, planted = S.build_corpus(n=200, seed=3)
    by_uid = {u.uid: u for u in refs}
    wanted = [p for p in planted if p.kind == "callsign_digit"]
    assert wanted, "the corpus should plant some"
    for p in wanted:
        s = M.score_sample(p.uid, by_uid[p.uid].text, hyps[p.uid])
        assert s.callsign_correct is False, f"{p.uid}: {p.detail} not caught"


def test_every_planted_hallucination_is_caught():
    refs, hyps, planted = S.build_corpus(n=200, seed=3)
    by_uid = {u.uid: u for u in refs}
    wanted = [p for p in planted if p.kind == "hallucination"]
    assert wanted
    for p in wanted:
        s = M.score_sample(p.uid, by_uid[p.uid].text, hyps[p.uid])
        assert s.hallucinated_words > 0, f"{p.uid} not caught"


def test_benign_errors_do_not_trip_the_content_metrics():
    refs, hyps, planted = S.build_corpus(n=200, seed=3)
    by_uid = {u.uid: u for u in refs}
    for p in [p for p in planted if p.kind == "benign_wer"]:
        s = M.score_sample(p.uid, by_uid[p.uid].text, hyps[p.uid])
        assert s.digits_match is True, f"{p.uid} false alarm"
        assert s.callsign_correct is not False, f"{p.uid} false alarm"


def test_compare_flags_wer_improving_while_callsign_regresses():
    refs = [D.Utterance(f"u{i}", "speedbird one two three descend flight level two five zero")
            for i in range(30)]
    # Baseline: content right, disfluent. Candidate: fluent, callsign wrong.
    base = {u.uid: "speedbird one two three uh descend uh flight level two five zero"
            for u in refs}
    cand = {u.uid: "speedbird one two four descend flight level two five zero"
            for u in refs}
    b = E.run_arm("baseline", refs, base, n_boot=50)
    c = E.run_arm("candidate", refs, cand, n_boot=50)
    out = E.compare(b, c)
    assert out["wer"]["delta"] < 0, "candidate should look better on WER"
    assert out["verdict"] == "wer_improved_callsign_regressed"


def test_missing_hypotheses_are_scored_not_dropped():
    refs, hyps, _ = S.build_corpus(n=40, seed=4)
    hyps.pop(refs[0].uid)
    arm = E.run_arm("partial", refs, hyps, n_boot=50)
    assert arm.n == 40
    assert any("no hypothesis" in n for n in arm.aggregate.notes)


# --------------------------------------------------------------------------
# cli
# --------------------------------------------------------------------------

def test_quick_does_not_discard_explicit_arguments():
    # --quick applied after parsing would overwrite the 777 below.
    from atcbench.cli import build_parser

    args = build_parser(quick=True).parse_args(["standin", "--boot", "777"])
    assert args.boot == 777


def test_quick_supplies_its_defaults():
    from atcbench.cli import build_parser, QUICK_DEFAULTS

    args = build_parser(quick=True).parse_args(["standin"])
    assert args.n == QUICK_DEFAULTS["n"]
    assert args.boot == QUICK_DEFAULTS["boot"]


def test_normal_parser_keeps_full_defaults():
    from atcbench.cli import build_parser

    args = build_parser(quick=False).parse_args(["standin"])
    assert args.boot == 1000


def test_asr_reports_unavailability_rather_than_crashing():
    from atcbench.asr import available

    ok, why = available()
    assert isinstance(ok, bool) and isinstance(why, str) and why
