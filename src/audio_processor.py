# Refactored pause detection on July 13
import os
import numpy as np
import librosa
import logging

logger = logging.getLogger(__name__)

def extract_audio_features(audio_path: str, db_threshold: float = 30.0, min_pause_duration: float = 0.5) -> dict:
    """
    Extracts acoustic features from an audio file using Librosa.
    
    Args:
        audio_path (str): Path to the audio file.
        db_threshold (float): The threshold (in dB) below reference to consider as silence.
        min_pause_duration (float): Minimum duration (in seconds) to classify a silence as a pause.
        
    Returns:
        dict: A dictionary containing:
            - "duration": Total audio duration in seconds (float)
            - "rms_energy_mean": Average volume energy of the audio (float)
            - "rms_energy_var": Variance of volume energy (float)
            - "pauses": List of pause intervals as tuple (start, end)
            - "total_pause_duration": Total time spent in silence (float)
            - "pause_ratio": Proportion of silence to total duration (float)
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found at path: {audio_path}")

    try:
        # Load audio (downsample to 16kHz for uniform processing, mono channel)
        y, sr = librosa.load(audio_path, sr=16000, mono=True)
        
        # Calculate duration
        duration = float(librosa.get_duration(y=y, sr=sr))
        
        if duration == 0:
            return {
                "duration": 0.0,
                "rms_energy_mean": 0.0,
                "rms_energy_var": 0.0,
                "pauses": [],
                "total_pause_duration": 0.0,
                "pause_ratio": 0.0
            }

        # 1. Compute RMS Energy (Loudness)
        rms = librosa.feature.rms(y=y)[0]
        rms_energy_mean = float(np.mean(rms))
        rms_energy_var = float(np.var(rms))
        
        # Normalize RMS mean to a scale of 0 to 100 for user readability
        # Standardize based on general speech amplitudes
        normalized_rms_mean = min(100.0, rms_energy_mean * 1000.0)

        # 2. Detect Pauses / Silence Intervals
        # librosa.effects.split returns intervals of non-silent speech
        non_silent_intervals_samples = librosa.effects.split(y, top_db=db_threshold)
        non_silent_intervals = librosa.samples_to_time(non_silent_intervals_samples, sr=sr)
        
        pauses = []
        total_pause_duration = 0.0
        
        # If no speech was detected at all, the entire duration is a pause
        if len(non_silent_intervals) == 0:
            pauses.append((0.0, duration))
            total_pause_duration = duration
        else:
            # Check for silence before the first speech segment
            if non_silent_intervals[0][0] >= min_pause_duration:
                pauses.append((0.0, float(non_silent_intervals[0][0])))
                total_pause_duration += non_silent_intervals[0][0]
                
            # Check for silence between speech segments
            for i in range(len(non_silent_intervals) - 1):
                silence_start = non_silent_intervals[i][1]
                silence_end = non_silent_intervals[i+1][0]
                silence_dur = silence_end - silence_start
                
                if silence_dur >= min_pause_duration:
                    pauses.append((float(silence_start), float(silence_end)))
                    total_pause_duration += silence_dur
                    
            # Check for silence after the last speech segment
            if duration - non_silent_intervals[-1][1] >= min_pause_duration:
                silence_start = non_silent_intervals[-1][1]
                silence_end = duration
                pauses.append((float(silence_start), float(silence_end)))
                total_pause_duration += (silence_end - silence_start)

        pause_ratio = float(total_pause_duration / duration) if duration > 0 else 0.0

        return {
            "duration": round(duration, 2),
            "rms_energy_mean": round(normalized_rms_mean, 2),
            "rms_energy_var": round(rms_energy_var, 6),
            "pauses": [(round(p[0], 2), round(p[1], 2)) for p in pauses],
            "total_pause_duration": round(total_pause_duration, 2),
            "pause_ratio": round(pause_ratio, 3)
        }

    except Exception as e:
        logger.error(f"Error extracting audio features with Librosa: {str(e)}")
        # Return fallback metrics
        return {
            "duration": 0.0,
            "rms_energy_mean": 0.0,
            "rms_energy_var": 0.0,
            "pauses": [],
            "total_pause_duration": 0.0,
            "pause_ratio": 0.0,
            "error": str(e)
        }
