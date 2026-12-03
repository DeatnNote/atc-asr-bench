"""Audio degradations for stress testing.

Real ATC audio is not clean speech. It arrives over a VHF AM channel band
limited to roughly 300-3400 Hz, with squelch noise, clipping from over-driven
transmitters, and clipped word onsets when a pilot keys the microphone late.
These functions reproduce each of those so a model can be measured against
them one at a time rather than against "noise" in general.

Every function here is exact enough to test: the SNR it claims is the SNR it
produces, measured back out of the signal.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

SAMPLE_RATE = 16_000
VHF_LOW_HZ = 300.0
VHF_HIGH_HZ = 3400.0


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-20))


def measure_snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    """SNR of a noisy signal given the clean original, in dB."""
    noise = noisy - clean
    return 20.0 * np.log10(rms(clean) / (rms(noise) + 1e-20))


def add_noise(
    x: np.ndarray, snr_db: float, kind: str = "white", seed: int = 0
) -> np.ndarray:
    """Add noise scaled to hit `snr_db` exactly.

    `kind` is 'white' for receiver hiss or 'pink' for the 1/f rumble closer to
    cockpit and engine noise.
    """
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(len(x))
    if kind == "pink":
        # 1/f shaping via FFT, which is exact rather than a filter approximation.
        spectrum = np.fft.rfft(noise)
        freqs = np.fft.rfftfreq(len(x), 1.0 / SAMPLE_RATE)
        scale = np.ones_like(freqs)
        scale[1:] = 1.0 / np.sqrt(freqs[1:])
        noise = np.fft.irfft(spectrum * scale, n=len(x))
    elif kind != "white":
        raise ValueError(f"unknown noise kind: {kind!r}")

    target = rms(x) / (10.0 ** (snr_db / 20.0))
    noise = noise * (target / (rms(noise) + 1e-20))
    return (x + noise).astype(np.float32)


def vhf_bandpass(x: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Band limit to the VHF voice channel, 300-3400 Hz.

    This alone removes most of the energy that distinguishes 'five' from 'nine',
    which is why ICAO uses 'fife' and 'niner' in the first place.
    """
    nyq = sample_rate / 2.0
    sos = sps.butter(
        6, [VHF_LOW_HZ / nyq, min(VHF_HIGH_HZ, nyq - 1) / nyq], btype="band", output="sos"
    )
    return sps.sosfiltfilt(sos, x).astype(np.float32)


def clip(x: np.ndarray, threshold: float = 0.3) -> np.ndarray:
    """Hard clipping, as from an over-driven transmitter.

    `threshold` is a fraction of the signal's peak, so 0.3 clips anything above
    30% of the loudest sample.
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    peak = float(np.max(np.abs(x))) or 1.0
    limit = peak * threshold
    return np.clip(x, -limit, limit).astype(np.float32)


def clip_onset(x: np.ndarray, ms: float = 150.0, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Remove the first `ms` milliseconds, as when a transmitter keys late.

    This is the degradation that eats callsigns, because the callsign is usually
    the first thing said.
    """
    n = int(sample_rate * ms / 1000.0)
    if n >= len(x):
        return np.zeros(0, dtype=np.float32)
    return x[n:].astype(np.float32)


def squelch_tail(
    x: np.ndarray, ms: float = 400.0, level: float = 0.02,
    sample_rate: int = SAMPLE_RATE, seed: int = 0,
) -> np.ndarray:
    """Append a burst of noise with no speech in it.

    This is the test for hallucination. A transcription system handed noise
    should return nothing; Whisper-family models are known to emit fluent,
    plausible text instead, and on an ATC channel that text looks exactly like
    an instruction nobody gave.
    """
    rng = np.random.default_rng(seed)
    n = int(sample_rate * ms / 1000.0)
    tail = rng.standard_normal(n).astype(np.float32) * level
    return np.concatenate([x, tail]).astype(np.float32)


DEGRADATIONS = {
    "clean": lambda x, **_: x.astype(np.float32),
    "vhf": lambda x, **_: vhf_bandpass(x),
    "snr20": lambda x, seed=0, **_: add_noise(x, 20.0, seed=seed),
    "snr10": lambda x, seed=0, **_: add_noise(x, 10.0, seed=seed),
    "snr5": lambda x, seed=0, **_: add_noise(x, 5.0, seed=seed),
    "snr0": lambda x, seed=0, **_: add_noise(x, 0.0, seed=seed),
    "pink10": lambda x, seed=0, **_: add_noise(x, 10.0, kind="pink", seed=seed),
    "clip30": lambda x, **_: clip(x, 0.3),
    "onset150": lambda x, **_: clip_onset(x, 150.0),
    "vhf_snr10": lambda x, seed=0, **_: add_noise(vhf_bandpass(x), 10.0, seed=seed),
}
