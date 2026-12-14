import os
from functools import lru_cache
from pathlib import Path

import whisper


@lru_cache(maxsize=1)
def get_model():
    model_name = os.getenv("WHISPER_MODEL", "tiny")
    cached_model = Path.home() / ".cache" / "whisper" / f"{model_name}.pt"

    if cached_model.exists() and cached_model.stat().st_size == 0:
        model_name = "base"

    try:
        return whisper.load_model(model_name)
    except Exception:
        if model_name == "base":
            raise
        return whisper.load_model("base")


def transcribe(audio_path: str) -> str:
    result = get_model().transcribe(audio_path, fp16=False)
    # whisper.transcribe returns a dict; "text" should be a string but
    # type checkers sometimes infer it as List. Cast to str and strip to
    # satisfy the linter and avoid runtime errors if key missing.
    text = result.get("text", "")
    return str(text).strip()
