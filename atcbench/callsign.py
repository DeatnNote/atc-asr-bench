"""Callsign extraction and comparison.

A transcript can score 95% word accuracy and still be useless, because the one
token that routes the instruction to an aircraft is the callsign. This module
pulls the callsign out of a normalised transcript and compares two of them.

It fails CLOSED. When no callsign can be found, `extract` returns None rather
than a guess or a hash of the utterance. Anything downstream must then exclude
that sample and report the exclusion, because a parser that invents an
identifier turns a grouped evaluation into an ungrouped one while every check
still passes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .normalize import normalize

# Telephony name -> ICAO three-letter designator. Not exhaustive; it covers the
# carriers that dominate the public ATC corpora. Unknown names are still
# captured as callsigns under their spoken name, they just do not get a code.
TELEPHONY: dict[str, str] = {
    "speedbird": "BAW", "lufthansa": "DLH", "air france": "AFR",
    "klm": "KLM", "swiss": "SWR", "austrian": "AUA", "alitalia": "AZA",
    "iberia": "IBE", "ryanair": "RYR", "easy": "EZY", "shamrock": "EIN",
    "scandinavian": "SAS", "finnair": "FIN", "norwegian": "NOZ",
    "wizz air": "WZZ", "turkish": "THY", "hansa": "DLH",
    "united": "UAL", "american": "AAL", "delta": "DAL", "southwest": "SWA",
    "jetblue": "JBU", "alaska": "ASA", "spirit": "NKS", "frontier": "FFT",
    "cactus": "AWE", "envoy": "ENY", "republic": "RPA", "skywest": "SKW",
    "fedex": "FDX", "ups": "UPS", "giant": "GTI", "atlas": "GTI",
    "emirates": "UAE", "qatari": "QTR", "etihad": "ETD", "singapore": "SIA",
    "cathay": "CPA", "speedway": "VIR", "virgin": "VIR",
    "canada": "ACA", "jazz": "JZA", "westjet": "WJA",
    "qantas": "QFA", "nippon": "ANA", "japanair": "JAL",
    "aerolineas": "ARG", "tam": "TAM", "gol": "GLO", "avianca": "AVA",
}

# Multi-word telephony names have to be matched before single words.
_MULTIWORD = sorted(
    [k for k in TELEPHONY if " " in k], key=lambda s: -len(s.split())
)

# A flight number is one to five characters of digits, optionally followed by
# one or two letters: 123, 450, 1234, 23a, 9fg.
_FLIGHT_NUM = re.compile(r"^\d{1,5}[a-z]{0,2}$")
# Tail numbers: november one two three alpha bravo -> n123ab
_TAIL = re.compile(r"^[a-z]{1,2}\d{1,5}[a-z]{0,3}$")


@dataclass(frozen=True)
class Callsign:
    """A callsign found in a transcript.

    `operator` is the spoken telephony name or the tail prefix, `number` is the
    flight number or tail body, `icao` is the three-letter designator where the
    operator is known. `raw` keeps the exact matched substring so a human can
    see what the parser latched onto.
    """

    operator: str
    number: str
    icao: str | None
    raw: str

    def key(self) -> str:
        """Comparison key. Uses the ICAO code where known so that 'speedbird 123'
        and 'british airways 123' compare equal, and the spoken operator
        otherwise."""
        return f"{self.icao or self.operator}{self.number}".lower()

    def __str__(self) -> str:  # pragma: no cover - display only
        return self.key().upper()


def _match_operator(tokens: list[str], i: int) -> tuple[str, int] | None:
    """Return (operator, tokens consumed) if a telephony name starts at i."""
    for name in _MULTIWORD:
        parts = name.split()
        if tokens[i : i + len(parts)] == parts:
            return name, len(parts)
    if tokens[i] in TELEPHONY:
        return tokens[i], 1
    return None


def extract(text: str, already_normalised: bool = False) -> Callsign | None:
    """Find the callsign in a transcript, or return None.

    Returning None is a real answer and must be handled as one. It is not a
    licence to substitute a default, a hash, or the utterance index.
    """
    norm = text if already_normalised else normalize(text)
    tokens = norm.split()
    if not tokens:
        return None

    # Pass 1: a known telephony name followed by a flight number.
    i = 0
    while i < len(tokens):
        hit = _match_operator(tokens, i)
        if hit is not None:
            operator, used = hit
            j = i + used
            if j < len(tokens) and _FLIGHT_NUM.match(tokens[j]):
                raw = " ".join(tokens[i : j + 1])
                return Callsign(operator, tokens[j], TELEPHONY.get(operator), raw)
        i += 1

    # Pass 2: a tail number collapsed into one token (n123ab, dabcd).
    for tok in tokens:
        if _TAIL.match(tok) and any(ch.isdigit() for ch in tok):
            prefix = re.match(r"^[a-z]{1,2}", tok).group(0)
            return Callsign(prefix, tok[len(prefix):], None, tok)

    return None


def same_aircraft(a: str, b: str) -> bool | None:
    """Do two transcripts name the same aircraft?

    Returns True, False, or None when either side has no extractable callsign.
    None is not False: an unparseable transcript is an unknown, and counting it
    as a mismatch would overstate the error rate exactly as counting it as a
    match would understate it.
    """
    ca, cb = extract(a), extract(b)
    if ca is None or cb is None:
        return None
    return ca.key() == cb.key()
