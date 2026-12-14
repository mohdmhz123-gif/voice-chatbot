import os
from dotenv import load_dotenv
load_dotenv()

from google.cloud import texttospeech

def main():
    client = texttospeech.TextToSpeechClient()

    synthesis_input = texttospeech.SynthesisInput(
        text="Hello! Google Text-to-Speech is now working."
    )

    voice = texttospeech.VoiceSelectionParams(
        language_code="en-GB",
        name="en-GB-Neural2-A"
    )

    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.MP3
    )

    response = client.synthesize_speech(
        input=synthesis_input,
        voice=voice,
        audio_config=audio_config
    )

    os.makedirs("logs", exist_ok=True)
    out_path = "logs/google_tts_test.mp3"
    with open(out_path, "wb") as f:
        f.write(response.audio_content)

    print("Saved:", out_path)

if __name__ == "__main__":
    main()