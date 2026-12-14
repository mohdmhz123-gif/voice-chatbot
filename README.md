# AI voice chatbot for short-term letting

A voice chatbot that answers common guest questions (check-in, Wi-Fi, house rules, parking, amenities) with property-specific replies. Built as my BSc (Hons) Computer Science final-year project at the University of West London.

## Features
- Text and voice input, through a Streamlit web app or the command line
- Speech-to-text with OpenAI Whisper
- Intent matching with Sentence-Transformers (`all-MiniLM-L6-v2`), plus a keyword fallback
- Follow-up questions, such as asking for a time for early check-in
- Five sample properties stored as JSON
- Spoken replies with Google Cloud Text-to-Speech

## How it works
```
Voice or text -> Whisper (voice only) -> intent classifier -> dialogue engine -> property data -> text or spoken reply
```

## Project structure
```
voice_chatbot/
  streamlit_chatbot_app.py   Web app
  src/
    app.py                   Command-line app
    nlp.py                   Intent classification
    dialog.py                Replies and follow-up questions
    stt.py, tts.py           Speech-to-text and text-to-speech
    record_audio.py          Microphone recording
    logger.py                Conversation logging
    evaluate.py              Evaluation on test scenarios
    test_google_tts.py       Checks your Google Cloud setup
  data/                      Intents, sample properties and test scenarios
```

## Setup
You need Python and [FFmpeg](https://ffmpeg.org/) (used by Whisper). Spoken replies also need a Google Cloud service account key with Text-to-Speech enabled.

```
pip install -r requirements.txt
cd voice_chatbot
```

Copy `.env.example` to `.env` and point it at your key file.

## Run
From the `voice_chatbot` folder:

```
python -m streamlit run streamlit_chatbot_app.py   # web app
python -m src.app                                  # command line
python -m src.evaluate                             # evaluation
```

## Evaluation
Results of `python -m src.evaluate` on 12 predefined test scenarios:

| Measure | Result |
|---|---|
| Intent classification accuracy | 100% |
| Average confidence score | 0.873 |
| Unexpected fallback rate | 0% |

When the keyword fallback is used, its confidence score is set to at least 0.60, so the average is not purely a model score.

## Limitations
- The test set is small and covers predefined questions
- Property data is simulated; all Wi-Fi passwords and door codes are made up
- No payments, reservation changes or live availability checks
- Speech recognition depends on microphone quality and background noise
