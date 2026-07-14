import re
import logging

logger = logging.getLogger(__name__)

# Standard English filler words
FILLER_WORDS = [r"\bum\b", r"\buh\b", r"\blike\b", r"\bso\b", r"\bactually\b", r"\bbasically\b", r"\byou know\b", r"\bessentially\b"]

def filler_word_ratio(transcript: str) -> float:
    """
    Computes the ratio of filler words to total words in the transcript.
    """
    if not transcript or not transcript.strip():
        return 0.0
    
    words = [w for w in transcript.split() if w.strip()]
    total_words = len(words)
    if total_words == 0:
        return 0.0
        
    filler_count = 0
    transcript_lower = transcript.lower()
    for filler_pat in FILLER_WORDS:
        matches = re.findall(filler_pat, transcript_lower)
        filler_count += len(matches)
        
    return float(filler_count / total_words)

def evaluate_understanding(similarity: float, filler_ratio: float, audio: dict) -> tuple:
    """
    Computes the understanding score and classification based on:
    - similarity: float (semantic similarity between 0 and 1)
    - filler_ratio: float (filler word ratio)
    - audio: dict containing "pause_ratio" and "rms_energy"
    """
    score = 0
    score += 50 if similarity > 0.7 else 30 if similarity > 0.4 else 10
    score += 20 if filler_ratio < 0.05 else 10
    score += 15 if audio.get("pause_ratio", 0.0) < 0.25 else 5
    score += 15 if audio.get("rms_energy", 0.0) > 0.01 else 5
    
    if score >= 80:
        return score, "Strong Understanding", "#2ecc71"
    elif score >= 50:
        return score, "Moderate Understanding", "#f39c12"
    return score, "Poor Understanding", "#e74c3c"

def compute_overall_score(semantic_results: dict, audio_results: dict, transcript: str) -> dict:
    """
    Combines semantic comprehension analysis and speech delivery diagnostics.
    """
    try:
        words = [w for w in transcript.split() if w.strip()]
        total_words = len(words)
        duration = audio_results.get("duration", 0.0)
        
        wpm = 0.0
        if duration > 0:
            wpm = (total_words / duration) * 60.0
            
        filler_count = 0
        filler_breakdown = {}
        
        if total_words > 0:
            transcript_lower = transcript.lower()
            for filler_pat in FILLER_WORDS:
                matches = re.findall(filler_pat, transcript_lower)
                count = len(matches)
                if count > 0:
                    clean_name = filler_pat.replace(r"\b", "")
                    filler_breakdown[clean_name] = count
                    filler_count += count
            
            f_ratio = filler_count / total_words
        else:
            f_ratio = 0.0

        # Calculate using our precise evaluate_understanding formula
        similarity = semantic_results.get("similarity_score", 0.0)
        score_val, level_str, color_hex = evaluate_understanding(similarity, f_ratio, audio_results)

        # Fluency score for details block (out of 100)
        fluency_score = 100.0
        filler_penalty = min(40.0, f_ratio * 400.0)
        fluency_score -= filler_penalty
        
        pause_ratio = audio_results.get("pause_ratio", 0.0)
        pause_penalty = 0.0
        if pause_ratio > 0.25:
            pause_penalty = min(30.0, (pause_ratio - 0.25) * 120.0)
        elif pause_ratio < 0.05 and duration > 5.0:
            pause_penalty = 10.0
        fluency_score -= pause_penalty
        
        wpm_penalty = 0.0
        if total_words > 5:
            if wpm < 100.0:
                wpm_penalty = min(30.0, (100.0 - wpm) * 0.5)
            elif wpm > 160.0:
                wpm_penalty = min(30.0, (wpm - 160.0) * 0.5)
        fluency_score -= wpm_penalty
        fluency_score = max(0.0, min(100.0, fluency_score))

        if total_words < 5 and duration > 5.0:
            fluency_score = fluency_score * (total_words / 5.0)

        comprehension_score = similarity * 100.0

        # Map understanding level to qualitative status for reports
        status = "Poor"
        if level_str == "Strong Understanding":
            status = "Strong"
        elif level_str == "Moderate Understanding":
            status = "Moderate"

        delivery_tips = []
        if wpm > 0:
            if wpm < 100:
                delivery_tips.append("Your speaking pace is slightly slow. Try to articulate a bit faster to maintain flow.")
            elif wpm > 160:
                delivery_tips.append("You are speaking quite fast. Slow down and add brief pauses to help listeners absorb complex ideas.")
            else:
                delivery_tips.append("Your speaking pace is excellent and natural.")
                
        if f_ratio > 0.08:
            delivery_tips.append("Try to reduce filler words (like 'um', 'uh', 'like'). Pause silently instead of using verbal fillers.")
        else:
            delivery_tips.append("Great control over filler words!")
            
        if pause_ratio > 0.3:
            delivery_tips.append("You have long or frequent silence pauses. Try organizing your thoughts before speaking to avoid hesitation.")
        elif pause_ratio < 0.05 and duration > 5.0:
            delivery_tips.append("Try adding short pauses between sentences to give structure to your explanation.")

        return {
            "overall_score": float(score_val),
            "comprehension_score": round(comprehension_score, 1),
            "fluency_score": round(fluency_score, 1),
            "classification": level_str,
            "status": status,
            "color": color_hex,
            "metrics": {
                "duration_seconds": duration,
                "words_count": total_words,
                "words_per_minute": round(wpm, 1),
                "filler_words_count": filler_count,
                "filler_words_ratio": round(f_ratio, 3),
                "filler_breakdown": filler_breakdown,
                "pause_ratio": round(pause_ratio, 3),
                "pauses_count": len(audio_results.get("pauses", [])),
                "rms_energy": audio_results.get("rms_energy", 0.0),
                "rms_energy_mean": audio_results.get("rms_energy_mean", 0.0)
            },
            "evaluation": {
                "covered_points": semantic_results.get("covered_points", []),
                "missing_points": semantic_results.get("missing_points", []),
                "semantic_feedback": semantic_results.get("semantic_feedback", "")
            },
            "delivery_tips": delivery_tips
        }

    except Exception as e:
        logger.error(f"Error computing overall score: {str(e)}")
        raise e
