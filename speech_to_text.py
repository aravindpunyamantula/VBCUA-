import os
import logging
import streamlit as st
from groq import Groq

logger = logging.getLogger(__name__)

def speech_to_text(audio_path: str) -> str:
    """
    Transcribes an audio file to text using Groq's Whisper API with robust retry and model fallback logic.
    Retrieves the API key dynamically from Streamlit session state or environment variables.
    """
    # Try to retrieve API Key from session state first, then environment variables
    api_key = st.session_state.get("groq_api_key", "")
    if not api_key:
        api_key = os.getenv("GROQ_API_KEY", "")
        
    if not api_key:
        raise ValueError("Groq API Key is required but was not provided. Please configure it in the sidebar.")
        
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found at path: {audio_path}")

    import time
    
    # Sequence of Whisper models to try on Groq
    models_to_try = ["whisper-large-v3", "whisper-large-v3-turbo", "distil-whisper-large-v3-en"]
    last_error = None

    for model in models_to_try:
        max_retries = 3
        backoff_sec = 2.0
        for attempt in range(1, max_retries + 1):
            try:
                logger.info(f"Attempting transcription with model: {model} (attempt {attempt}/{max_retries})")
                client = Groq(api_key=api_key)
                
                with open(audio_path, "rb") as file:
                    response = client.audio.transcriptions.create(
                        file=file,
                        model=model,
                        response_format="verbose_json"
                    )
                    
                transcript_text = getattr(response, "text", "")
                
                # Store full response in session state in case segments are needed elsewhere
                st.session_state["last_transcription_response"] = response
                
                return transcript_text
            except Exception as e:
                last_error = e
                error_msg = str(e).lower()
                logger.warning(f"Error with model {model} (attempt {attempt}/{max_retries}): {str(e)}")
                
                if attempt < max_retries:
                    sleep_time = backoff_sec
                    if "rate limit" in error_msg or "429" in error_msg:
                        sleep_time = backoff_sec * 2.0
                    logger.info(f"Retrying in {sleep_time}s...")
                    time.sleep(sleep_time)
                    backoff_sec *= 2.0
                else:
                    logger.error(f"Model {model} failed all {max_retries} attempts.")
                    break

    logger.critical("All configured Groq Whisper models failed to transcribe audio.")
    raise last_error if last_error else RuntimeError("All Groq Whisper models failed.")

def transcribe_audio_groq(audio_path: str, api_key: str) -> dict:
    """
    Compatibility wrapper matching the original signature.
    """
    st.session_state["groq_api_key"] = api_key
    text = speech_to_text(audio_path)
    return {"text": text}

