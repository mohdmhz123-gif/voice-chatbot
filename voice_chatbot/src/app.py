from __future__ import annotations

from src.nlp import IntentClassifier
from src.dialog import ResponseEngine
from src.stt import transcribe
from src.tts import synthesize_speech
from src.record_audio import record_wav
from src.logger import log_turn


def run_text_mode(clf: IntentClassifier, engine: ResponseEngine) -> None:
    print("Text chatbot ready. Type 'exit' to quit.\n")

    pending_slot = None  # guests, check_in_time, check_out_time

    while True:
        user = input("You: ").strip()
        if user.lower() in ("exit", "quit"):
            break

        pending_before = pending_slot

        intent, conf, method = clf.predict(user, threshold=0.40)
        reply, pending_slot = engine.respond_with_state(
            intent,
            user_text=user,
            pending_slot=pending_slot,
        )

        print(f"[intent={intent}, conf={conf:.2f}, method={method}]")
        print("Bot:", reply)
        print()

        log_turn(
            mode="text",
            user_input=user,
            recognised_text=user,
            intent=intent,
            confidence=conf,
            pending_before=pending_before,
            pending_after=pending_slot,
            reply=reply,
            method=method,
        )


def run_voice_mode(clf: IntentClassifier, engine: ResponseEngine) -> None:
    print("Voice mode selected (LIVE mic).")
    print("Press Enter to record. Type 'exit' to quit.\n")

    pending_slot = None

    while True:
        cmd = input("Press Enter to record (or type 'exit'): ").strip().lower()
        if cmd in ("exit", "quit"):
            break

        pending_before = pending_slot

        # Record microphone audio
        record_wav(out_path="logs/input.wav", seconds=6, sample_rate=16000)

        # Transcribe audio
        user_text = transcribe("logs/input.wav")
        print("Recognised:", user_text)

        # Predict intent
        intent, conf, method = clf.predict(user_text, threshold=0.40)

        # Generate reply with state handling
        reply, pending_slot = engine.respond_with_state(
            intent,
            user_text=user_text,
            pending_slot=pending_slot,
            voice=True,
        )

        print(f"[intent={intent}, conf={conf:.2f}, method={method}]")
        print("Bot:", reply)

        # Make TTS sound a bit more natural for lists
        tts_text = reply.replace(";", ".")
        out_path = synthesize_speech(tts_text, "logs/output.mp3")
        print("Response saved to:", out_path)
        print()

        log_turn(
            mode="voice",
            user_input="[live_mic]",
            recognised_text=user_text,
            intent=intent,
            confidence=conf,
            pending_before=pending_before,
            pending_after=pending_slot,
            reply=reply,
            method=method,
        )

def main() -> None:
    clf = IntentClassifier("data/intents.json")
    engine = ResponseEngine(
        clf.get_intent_responses(),
        property_path="data/property_profile.json",
    )

    print("Chatbot ready.")
    print("Type 'text' for text mode or 'voice' for voice mode.")
    mode = input("Mode: ").strip().lower()

    if mode == "text":
        run_text_mode(clf, engine)
    elif mode == "voice":
        run_voice_mode(clf, engine)
    else:
        print("Invalid mode. Please run again and type 'text' or 'voice'.")

if __name__ == "__main__":
    main()

