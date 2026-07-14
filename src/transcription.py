import os
import logging
from groq import Groq

logger = logging.getLogger(__name__)

def transcribe_audio_groq(audio_path: str, api_key: str) -> dict:
    """
    Transcribes an audio file using Groq's Whisper API with robust retry and model fallback logic.
    
    Args:
        audio_path (str): Path to the audio file (wav, mp3, m4a, etc.)
        api_key (str): Groq API key
        
    Returns:
        dict: A dictionary containing:
            - "text": The full transcription text (str)
            - "segments": A list of segments with start, end, and text (list)
    """
    if not api_key:
        raise ValueError("Groq API Key is required but was not provided.")
        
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
                    
                # Parse output
                transcript_text = getattr(response, "text", "")
                segments_raw = getattr(response, "segments", [])
                
                segments = []
                for seg in segments_raw:
                    segments.append({
                        "text": seg.get("text", ""),
                        "start": seg.get("start", 0.0),
                        "end": seg.get("end", 0.0)
                    })
                    
                return {
                    "text": transcript_text,
                    "segments": segments
                }
            except Exception as e:
                last_error = e
                error_msg = str(e).lower()
                logger.warning(f"Error with model {model} (attempt {attempt}/{max_retries}): {str(e)}")
                
                if attempt < max_retries:
                    # Exponential backoff
                    sleep_time = backoff_sec
                    if "rate limit" in error_msg or "429" in error_msg:
                        sleep_time = backoff_sec * 2.0 # double backoff for rate limit
                    logger.info(f"Retrying in {sleep_time}s...")
                    time.sleep(sleep_time)
                    backoff_sec *= 2.0
                else:
                    logger.error(f"Model {model} failed all {max_retries} attempts.")
                    break

    logger.critical("All configured Groq Whisper models failed to transcribe audio.")
    raise last_error if last_error else RuntimeError("All Groq Whisper models failed.")
