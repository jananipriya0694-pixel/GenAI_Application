"""
Text Translator + Text-to-Speech
"""

import io
import time
import os

import pandas as pd
import streamlit as st
from gtts import gTTS
from gtts.lang import tts_langs
from pypdf import PdfReader
from dotenv import load_dotenv

from google import genai


# ---------------------------------------------------------------------------
# API key — loaded from .env 
# ---------------------------------------------------------------------------
load_dotenv()
API_KEY = os.environ.get("GEMINI_API_KEY", "")
if not API_KEY:
    try:
        API_KEY = st.secrets.get("GEMINI_API_KEY", "")  # type: ignore[attr-defined]
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Translate & Speak",
    page_icon="🌍",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Language options
# ---------------------------------------------------------------------------
LANGUAGES = {
    "English": "en",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Italian": "it",
    "Portuguese": "pt",
    "Russian": "ru",
    "Chinese (Simplified)": "zh-CN",
    "Japanese": "ja",
    "Korean": "ko",
    "Arabic": "ar",
    "Hindi": "hi",
    "Tamil": "ta",
    "Telugu": "te",
    "Malayalam": "ml",
    "Kannada": "kn",
    "Bengali": "bn",
    "Punjabi": "pa",
    "Urdu": "ur",
    "Dutch": "nl",
    "Turkish": "tr",
    "Vietnamese": "vi",
    "Thai": "th",
    "Polish": "pl",
    "Greek": "el",
    "Hebrew": "iw",
    "Indonesian": "id",
    "Swahili": "sw",
}

MAX_CHARS = 8000  # guardrail so a single request stays fast & within limits


# ---------------------------------------------------------------------------
# Helpers: file reading
# ---------------------------------------------------------------------------
def extract_text_from_file(uploaded_file) -> str:
    """Extract plain text from an uploaded txt / pdf / csv / xlsx file."""
    name = uploaded_file.name.lower()

    try:
        if name.endswith(".txt"):
            return uploaded_file.read().decode("utf-8", errors="ignore")

        if name.endswith(".pdf"):
            reader = PdfReader(uploaded_file)
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n".join(pages).strip()
            if not text:
                raise ValueError(
                    "No extractable text found in this PDF. "
                    "It may be a scanned/image-only document."
                )
            return text

        if name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
            return df.to_csv(index=False)

        if name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(uploaded_file)
            return df.to_csv(index=False)

        raise ValueError(f"Unsupported file type: {uploaded_file.name}")

    except Exception as exc:
        raise ValueError(f"Could not read '{uploaded_file.name}': {exc}") from exc


# ---------------------------------------------------------------------------
# Helpers: Gemini translation
# ---------------------------------------------------------------------------
def get_gemini_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


# Tried in order, newest/most current first. Google has been retiring Gemini
# model IDs aggressively in 2026, so we fall back through several candidates
# rather than hardcoding a single model string.
CANDIDATE_MODELS = [
    "gemini-flash-latest",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
]


def translate_text(text: str, target_language: str, api_key: str) -> str:
    """Translate `text` into `target_language` using the Gemini API."""
    if not api_key:
        raise ValueError(
            "Missing Gemini API key. Add GEMINI_API_KEY to your .env file "
            "(local) or to Streamlit Cloud secrets (when deployed)."
        )
    if not text.strip():
        raise ValueError("There's no text to translate.")

    client = get_gemini_client(api_key)

    prompt = (
        f"Translate the following text into {target_language}. "
        "Preserve the original meaning, tone, and formatting as closely as "
        "possible. Return ONLY the translated text, with no explanations, "
        "notes, or extra commentary.\n\n"
        f"Text to translate:\n{text}"
    )

    last_error = None
    for model_name in CANDIDATE_MODELS:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                translated = (response.text or "").strip()
                if not translated:
                    raise ValueError("Gemini returned an empty response.")
                return translated
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                message = str(exc)
                if "NOT_FOUND" in message or "404" in message:
                    break
                time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(
        f"Translation failed — none of the current Gemini models responded. "
        f"Last error: {last_error}"
    )


# ---------------------------------------------------------------------------
# Helpers: Text-to-speech
# ---------------------------------------------------------------------------
def text_to_speech(text: str, lang_code: str) -> bytes:
    """Convert text to MP3 audio bytes using gTTS."""
    supported = tts_langs()
    if lang_code not in supported:
        raise ValueError(
            f"gTTS does not support the language code '{lang_code}'. "
            "Try a different target language for audio."
        )

    buffer = io.BytesIO()
    tts = gTTS(text=text, lang=lang_code)
    tts.write_to_fp(buffer)
    buffer.seek(0)
    return buffer.read()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
#with st.sidebar:
    st.header("⚙️ Settings")
    if API_KEY:
        st.success("API key loaded.")
    else:
        st.error("No API key found. Add GEMINI_API_KEY to your .env file.")
    st.divider()
    st.caption(
        "Built with Streamlit, Google Gemini, and gTTS.\n\n"
        "Supported file types: TXT, PDF, CSV, XLSX."
    )
#
# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
st.title(" Translate & Speak")
st.write(
    "Type text or upload a file, choose a target language, and get both a "
    "written translation and a downloadable audio version."
)

if "translated_text" not in st.session_state:
    st.session_state.translated_text = ""
if "audio_bytes" not in st.session_state:
    st.session_state.audio_bytes = None

input_mode = st.radio(
    "Choose input method",
    ["Type text", "Upload a file"],
    horizontal=True,
)

source_text = ""

if input_mode == "Type text":
    source_text = st.text_area(
        "Enter text to translate",
        height=200,
        max_chars=MAX_CHARS,
        placeholder="Type or paste text here...",
    )
else:
    uploaded_file = st.file_uploader(
        "Upload a file",
        type=["txt", "pdf", "csv", "xlsx", "xls"],
    )
    if uploaded_file is not None:
        try:
            source_text = extract_text_from_file(uploaded_file)
            if len(source_text) > MAX_CHARS:
                st.info(
                    f"File is long ({len(source_text)} characters) — only the "
                    f"first {MAX_CHARS} characters will be translated."
                )
                source_text = source_text[:MAX_CHARS]
            with st.expander("Preview extracted text"):
                st.text(source_text[:2000] + ("..." if len(source_text) > 2000 else ""))
        except ValueError as e:
            st.error(str(e))
            source_text = ""

col1, col2 = st.columns([2, 1])
with col1:
    target_language = st.selectbox("Translate to", list(LANGUAGES.keys()), index=0)
with col2:
    st.write("")
    st.write("")
    translate_clicked = st.button("Translate", use_container_width=True, type="primary")

if translate_clicked:
    if not source_text or not source_text.strip():
        st.error("Please enter some text or upload a file with readable text first.")
    else:
        with st.spinner(f"Translating into {target_language}..."):
            try:
                st.session_state.translated_text = translate_text(
                    source_text, target_language, API_KEY
                )
                st.session_state.audio_bytes = None
                st.success("Translation complete.")
            except Exception as e:  # noqa: BLE001
                st.session_state.translated_text = ""
                st.error(f"Translation failed: {e}")

if st.session_state.translated_text:
    st.subheader("Translated text")
    st.text_area(
        "Result",
        value=st.session_state.translated_text,
        height=200,
        label_visibility="collapsed",
    )

    st.download_button(
        "Download translation as .txt",
        data=st.session_state.translated_text.encode("utf-8"),
        file_name=f"translation_{LANGUAGES[target_language]}.txt",
        mime="text/plain",
    )

    st.subheader("Listen")
    lang_code = LANGUAGES[target_language]

    if st.button("Generate audio"):
        with st.spinner("Generating audio..."):
            try:
                st.session_state.audio_bytes = text_to_speech(
                    st.session_state.translated_text, lang_code
                )
            except Exception as e:  # noqa: BLE001
                st.session_state.audio_bytes = None
                st.error(f"Text-to-speech failed: {e}")

    if st.session_state.audio_bytes:
        st.audio(st.session_state.audio_bytes, format="audio/mp3")
        st.download_button(
            "Download audio (.mp3)",
            data=st.session_state.audio_bytes,
            file_name=f"speech_{lang_code}.mp3",
            mime="audio/mp3",
        )
else:
    st.caption("Your translated text and audio will appear here once you translate.")
