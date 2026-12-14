from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

from google.cloud import texttospeech
from google.oauth2 import service_account


# Load environment variables
load_dotenv()

def synthesize_speech(text: str, output_path: str = "logs/output.mp3") -> str:
    """
    Convert text to speech using Google Cloud TTS.
    Saves audio to output_path and returns the file path.
    """

    creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

    if not creds_path:
        raise RuntimeError("GOOGLE_APPLICATION_CREDENTIALS not set in .env")

    credentials = service_account.Credentials.from_service_account_file(creds_path)

    client = texttospeech.TextToSpeechClient(credentials=credentials)

    synthesis_input = texttospeech.SynthesisInput(text=text)

    voice = texttospeech.VoiceSelectionParams(
        language_code="en-US",
        name="en-US-Neural2-C"  # natural voice
    )

    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.MP3
    )

    response = client.synthesize_speech(
        input=synthesis_input,
        voice=voice,
        audio_config=audio_config
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "wb") as out:
        out.write(response.audio_content)

    return output_path