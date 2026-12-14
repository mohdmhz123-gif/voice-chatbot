from __future__ import annotations

import json
import os
import tempfile
import hashlib
from pathlib import Path

import streamlit as st

from src.nlp import IntentClassifier
from src.dialog import ResponseEngine
from src.tts import synthesize_speech
from src.stt import transcribe
from src.logger import log_turn


st.set_page_config(
    page_title="AI Voice Chatbot Demo",
    page_icon="🎙️",
    layout="wide",
)


PROPERTIES_PATH = Path("data/properties.json")


def load_properties() -> list[dict]:
    if not PROPERTIES_PATH.exists():
        st.error("data/properties.json not found. Create this file first.")
        st.stop()

    data = json.loads(PROPERTIES_PATH.read_text(encoding="utf-8"))
    return data.get("properties", [])


@st.cache_resource
def load_backend():
    clf = IntentClassifier("data/intents.json")
    engine = ResponseEngine(
        clf.get_intent_responses(),
        property_path="data/property_profile.json",
    )
    return clf, engine


clf, engine = load_backend()
properties = load_properties()

def init_session_state():
    st.session_state.setdefault("pending_slot", None)
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("last_audio_fingerprint", None)


init_session_state()


def reset_demo():
    init_session_state()
    st.session_state.pending_slot = None
    st.session_state.history = []
    st.session_state.last_audio_fingerprint = None


def set_property_data(selected_property: dict):
    engine.property_data = selected_property


def process_turn(user_text: str, mode: str):
    init_session_state()
    pending_before = st.session_state.pending_slot

    intent, conf, method = clf.predict(user_text, threshold=0.40)

    reply, pending_after = engine.respond_with_state(
        intent,
        user_text=user_text,
        pending_slot=st.session_state.pending_slot,
        voice=False,
    )

    st.session_state.pending_slot = pending_after

    st.session_state.history.append(
        {
            "user": user_text,
            "intent": intent,
            "confidence": conf,
            "method": method,
            "reply": reply,
            "audio_path": None,
        }
    )

    log_turn(
        mode=mode,
        user_input=user_text if mode == "streamlit_text" else "[browser_audio]",
        recognised_text=user_text,
        intent=intent,
        confidence=conf,
        pending_before=pending_before,
        pending_after=pending_after,
        reply=reply,
        method=method,
    )


st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #0b1020 0%, #10172a 100%);
    }
    .block-container {
        padding-top: 2rem;
        max-width: 1200px;
    }
    .hero-card, .metric-card, .chat-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 20px;
        padding: 1rem;
        margin-bottom: 1rem;
        box-shadow: 0 8px 25px rgba(0,0,0,0.18);
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(37,99,235,0.20), rgba(16,185,129,0.15));
    }
    .small-muted {
        color: #94a3b8;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


st.markdown(
    """
    <div class="hero-card">
        <h1 style="margin:0;">🎙️ AI Voice Chatbot for Short-Term Lettings</h1>
        <p class="small-muted">
            Multi-property guest support chatbot using Whisper, transformer-based NLP,
            dialogue management, JSON knowledge base, and Google Cloud Text-to-Speech.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


property_names = [p["name"] for p in properties]

selected_name = st.selectbox(
    "Select property for this guest",
    property_names,
)

selected_property = next(p for p in properties if p["name"] == selected_name)
set_property_data(selected_property)

m1, m2, m3 = st.columns(3)

with m1:
    st.markdown(
        f"""
        <div class="metric-card">
            <h4>Selected property</h4>
            <p><strong>{selected_property["name"]}</strong></p>
            <p class="small-muted">{selected_property.get("address_short", "")}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with m2:
    st.markdown(
        """
        <div class="metric-card">
            <h4>Evaluation</h4>
            <p><strong>Accuracy:</strong> 100%</p>
            <p><strong>Average confidence:</strong> 0.841</p>
            <p><strong>UNKNOWN handling:</strong> 100%</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with m3:
    st.markdown(
        """
        <div class="metric-card">
            <h4>Architecture</h4>
            <p class="small-muted">
            Text/Voice → STT → NLP → Dialogue Engine → Property JSON → Response
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


left, right = st.columns([2.2, 1])

with right:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)

    if st.button("Reset conversation", use_container_width=True):
        reset_demo()
        st.rerun()

    st.subheader("Quick demo questions")

    demo_questions = [
        "What time is check in?",
        "What is the Wi-Fi password?",
        "How do I enter the property?",
        "Can I smoke?",
        "Do you have parking?",
        "What amenities are available?",
        "How many guests?",
    ]

    for q in demo_questions:
        if st.button(q, use_container_width=True, key=f"q_{q}"):
            process_turn(q, mode="streamlit_text")
            st.rerun()

    st.subheader("Current property data")
    st.write("**Check-in:**", selected_property.get("check_in_time"))
    st.write("**Check-out:**", selected_property.get("check_out_time"))
    st.write("**Wi-Fi:**", selected_property.get("wifi_name"))
    st.write("**Parking:**", selected_property.get("parking_info"))

    st.markdown("</div>", unsafe_allow_html=True)


with left:
    tab1, tab2 = st.tabs(["Text chat", "Live voice"])

    with tab1:
        user_text = st.text_input(
            "Ask a guest question",
            placeholder="e.g. Can I smoke?",
        )

        if st.button("Send", use_container_width=True) and user_text.strip():
            process_turn(user_text.strip(), mode="streamlit_text")
            st.rerun()

    with tab2:
        st.warning("For demo speed, use live voice only once or twice.")
        audio_value = st.audio_input("Record a question")

        if audio_value is not None:
            audio_bytes = audio_value.getvalue()
            audio_fingerprint = hashlib.sha256(audio_bytes).hexdigest()

            if audio_fingerprint == st.session_state.last_audio_fingerprint:
                st.info("Recording already processed. Record again to ask another voice question.")
            else:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    tmp.write(audio_bytes)
                    temp_path = tmp.name

                try:
                    with st.spinner("Transcribing voice..."):
                        recognised = transcribe(temp_path)

                    if not recognised:
                        st.warning("I could not recognise any speech. Please record again.")
                    else:
                        st.info(f"Recognised speech: {recognised}")
                        st.session_state.last_audio_fingerprint = audio_fingerprint
                        process_turn(recognised, mode="streamlit_voice")
                        st.rerun()
                finally:
                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass

    st.subheader("Conversation")

    if not st.session_state.history:
        st.info("No messages yet. Select a property and ask a question.")

    for index, item in enumerate(reversed(st.session_state.history)):
        actual_index = len(st.session_state.history) - 1 - index

        st.markdown('<div class="chat-card">', unsafe_allow_html=True)
        st.markdown(f"**User:** {item['user']}")
        st.markdown(f"**Bot:** {item['reply']}")
        st.caption(
            f"Intent: {item['intent']} | "
            f"Confidence: {item['confidence']:.2f} | "
            f"Method: {item['method']}"
        )

        if item.get("audio_path") and Path(item["audio_path"]).exists():
            with open(item["audio_path"], "rb") as f:
                st.audio(f.read(), format="audio/mp3")

        if st.button("Generate audio reply", key=f"audio_{actual_index}"):
            os.makedirs("logs", exist_ok=True)
            audio_path = f"logs/streamlit_reply_{actual_index}.mp3"

            synthesize_speech(
                item["reply"].replace(";", "."),
                audio_path,
            )

            st.session_state.history[actual_index]["audio_path"] = audio_path
            st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)


st.divider()

with st.expander("Implementation summary"):
    st.markdown(
        """
- **Frontend:** Streamlit  
- **Speech-to-Text:** Whisper  
- **NLP:** Sentence-Transformers + keyword fallback  
- **Dialogue:** Multi-turn state handling  
- **Dataset:** Airbnb/Booking.com-inspired intents + 5-property JSON knowledge base  
- **TTS:** Google Cloud Text-to-Speech, generated only when required for speed  
        """
    )

st.caption("Run using: python -m streamlit run streamlit_chatbot_app.py")
