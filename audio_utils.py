import os
import numpy as np
import librosa
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import logging

logger = logging.getLogger(__name__)

def extract_audio_features(audio_path: str, db_threshold: float = 30.0, min_pause_duration: float = 0.5) -> dict:
    """
    Extracts acoustic features from an audio file using Librosa.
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
                "rms_energy": 0.0,
                "rms_energy_mean": 0.0,
                "rms_energy_var": 0.0,
                "pauses": [],
                "total_pause_duration": 0.0,
                "pause_ratio": 0.0
            }

        # Compute RMS Energy (Loudness)
        rms = librosa.feature.rms(y=y)[0]
        raw_rms_mean = float(np.mean(rms))
        rms_energy_var = float(np.var(rms))
        
        # Normalize RMS mean to a scale of 0 to 100 for display
        normalized_rms_mean = min(100.0, raw_rms_mean * 1000.0)

        # Detect Pauses
        non_silent_intervals_samples = librosa.effects.split(y, top_db=db_threshold)
        non_silent_intervals = librosa.samples_to_time(non_silent_intervals_samples, sr=sr)
        
        pauses = []
        total_pause_duration = 0.0
        
        if len(non_silent_intervals) == 0:
            pauses.append((0.0, duration))
            total_pause_duration = duration
        else:
            if non_silent_intervals[0][0] >= min_pause_duration:
                pauses.append((0.0, float(non_silent_intervals[0][0])))
                total_pause_duration += non_silent_intervals[0][0]
                
            for i in range(len(non_silent_intervals) - 1):
                silence_start = non_silent_intervals[i][1]
                silence_end = non_silent_intervals[i+1][0]
                silence_dur = silence_end - silence_start
                if silence_dur >= min_pause_duration:
                    pauses.append((float(silence_start), float(silence_end)))
                    total_pause_duration += silence_dur
                    
            if duration - non_silent_intervals[-1][1] >= min_pause_duration:
                silence_start = non_silent_intervals[-1][1]
                silence_end = duration
                pauses.append((float(silence_start), float(silence_end)))
                total_pause_duration += (silence_end - silence_start)

        pause_ratio = float(total_pause_duration / duration) if duration > 0 else 0.0

        return {
            "duration": round(duration, 2),
            "rms_energy": raw_rms_mean,  # raw float for evaluate_understanding
            "rms_energy_mean": round(normalized_rms_mean, 2),
            "rms_energy_var": round(rms_energy_var, 6),
            "pauses": [(round(p[0], 2), round(p[1], 2)) for p in pauses],
            "total_pause_duration": round(total_pause_duration, 2),
            "pause_ratio": round(pause_ratio, 3)
        }

    except Exception as e:
        logger.error(f"Error extracting audio features: {str(e)}")
        return {
            "duration": 0.0,
            "rms_energy": 0.0,
            "rms_energy_mean": 0.0,
            "rms_energy_var": 0.0,
            "pauses": [],
            "total_pause_duration": 0.0,
            "pause_ratio": 0.0,
            "error": str(e)
        }

def save_waveform(audio_path: str) -> str:
    """
    Generates a waveform visualization and saves it as an image.
    """
    output_path = "temp_waveform.png"
    try:
        y, sr = librosa.load(audio_path, sr=8000, mono=True)  # Downsample for speed
        plt.figure(figsize=(10, 2.5))
        
        plt.plot(np.linspace(0, len(y)/sr, len(y)), y, color='#3B82F6', alpha=0.8, linewidth=1)
        plt.title('Voice Waveform Visualisation', fontsize=10, color='#1E293B', fontweight='bold')
        plt.xlabel('Time (seconds)', fontsize=8, color='#475569')
        plt.ylabel('Amplitude', fontsize=8, color='#475569')
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight', transparent=True)
        plt.close()
    except Exception as e:
        logger.error(f"Error plotting waveform: {str(e)}")
        # Fallback image
        plt.figure(figsize=(10, 2.5))
        plt.text(0.5, 0.5, f"Waveform not available\n({str(e)})", ha='center', va='center')
        plt.savefig(output_path, dpi=100)
        plt.close()
    return output_path
