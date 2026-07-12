import logging
from groq import Groq

logger = logging.getLogger(__name__)

def transcribe_audio_groq(audio_filepath: str, api_key: str) -> str:
    """
    Transcribes audio using a single Whisper large-v3 model.
    """
    client = Groq(api_key=api_key)
    with open(audio_filepath, "rb") as file:
        translation = client.audio.transcriptions.create(
            file=(audio_filepath, file.read()),
            model="whisper-large-v3",
            response_format="json"
        )
    return translation.text
