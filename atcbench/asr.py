"""Whisper inference, kept behind a thin interface.

`transformers`, `torch` with a GPU, and the Hugging Face hub are only needed
when this module is actually used. Everything else in the package imports and
tests without them, so the scoring layer can be checked on a machine that
cannot reach the hub.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000

# An initial prompt biases Whisper toward the vocabulary it is about to hear.
# Reported separately from the un-prompted arm, because a prompt that improves
# the average can also push the model to invent callsigns that were never said.
ATC_PROMPT = (
    "Air traffic control radio. Callsigns, flight levels, headings, runways, "
    "squawk codes. Speedbird, Lufthansa, Ryanair, KLM. Flight level two five "
    "zero, heading zero niner zero, runway two four left, squawk seven four "
    "six five."
)


def available() -> tuple[bool, str]:
    """Can this machine run the ASR arm?"""
    missing = [
        m for m in ("torch", "transformers")
        if importlib.util.find_spec(m) is None
    ]
    if missing:
        return False, f"missing packages: {', '.join(missing)}"
    return True, "ok"


@dataclass
class Transcription:
    uid: str
    text: str
    seconds: float


class WhisperASR:
    """Batched Whisper transcription.

    Model loading is deferred to the first call so that constructing this does
    not require network access.
    """

    def __init__(
        self, model_name: str = "openai/whisper-small.en",
        device: str | None = None, prompt: str | None = None,
        language: str | None = "en",
    ) -> None:
        self.model_name = model_name
        self.prompt = prompt
        self.language = language
        self._device = device
        self._pipe = None

    def _load(self):
        if self._pipe is not None:
            return self._pipe
        ok, why = available()
        if not ok:
            raise RuntimeError(
                f"cannot run ASR here: {why}. Install torch and transformers, "
                "or run this arm on a machine that can reach the model hub."
            )
        import torch  # noqa: WPS433 - deliberately deferred
        from transformers import pipeline  # noqa: WPS433

        device = self._device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self._pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model_name,
            device=device,
            torch_dtype=torch.float16 if "cuda" in str(device) else torch.float32,
        )
        return self._pipe

    def transcribe_array(self, audio: np.ndarray) -> str:
        pipe = self._load()
        kwargs: dict = {}
        gen: dict = {}
        if self.language:
            gen["language"] = self.language
        if self.prompt:
            tok = pipe.tokenizer.get_prompt_ids(self.prompt, return_tensors="pt")
            gen["prompt_ids"] = tok.to(pipe.model.device)
        if gen:
            kwargs["generate_kwargs"] = gen
        result = pipe({"raw": audio.astype(np.float32), "sampling_rate": SAMPLE_RATE},
                      **kwargs)
        text = result["text"] if isinstance(result, dict) else str(result)
        if self.prompt and text.startswith(self.prompt):
            # Some versions echo the prompt back into the transcript. Leaving it
            # in would score as a perfect match against a reference that happens
            # to use the same words.
            text = text[len(self.prompt):]
        return text.strip()

    def transcribe_file(self, path: str | Path) -> str:
        import soundfile as sf  # noqa: WPS433

        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SAMPLE_RATE:
            import librosa  # noqa: WPS433

            audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
        return self.transcribe_array(audio)
