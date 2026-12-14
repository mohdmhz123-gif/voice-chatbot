from __future__ import annotations

import os
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write


def record_wav(out_path: str = "logs/input.wav", seconds: int = 6, sample_rate: int = 16000) -> str:
    """
    Records microphone audio and saves as a WAV file.
    Whisper works best with 16kHz mono WAV.
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    print(f"Recording for {seconds} seconds... Speak now.")
    audio = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="int16")
    sd.wait()
    # Squeeze to 1D for mono audio compatibility
    audio = np.squeeze(audio)
    write(out_path, sample_rate, audio)

    print(f"Saved recording to: {out_path}")
    return out_path