# Refactored scoring system on July 13
import re
import logging

logger = logging.getLogger(__name__)

# Standard English filler words
FILLER_WORDS = [r"\bum\b", r"\buh\b", r"\blike\b", r"\bso\b", r"\bactually\b", r"\bbasically\b", r"\byou know\b", r"\bessentially\b"]

def compute_overall_score(semantic_results: dict, audio_results: dict, transcript: str) -> dict:
    """
    Combines semantic comprehension analysis and speech delivery diagnostics.
    
    Args:
        semantic_results (dict): Output from semantic_evaluator
        audio_results (dict): Output from audio_processor
        transcript (str): The transcript string
        
    Returns:
        dict: A comprehensive assessment containing scores, fluency metrics, and recommendations.
    """
    try:
        # 1. Word Count & Words Per Minute (WPM)
        words = [w for w in transcript.split() if w.strip()]
        total_words = len(words)
        duration = audio_results.get("duration", 0.0)
        
        wpm = 0.0
        if duration > 0:
            wpm = (total_words / duration) * 60.0
            
        # 2. Filler Word Detection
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
                    
            filler_ratio = filler_count / total_words
        else:
            filler_ratio = 0.0

        # 3. Fluency Score Calculation (Out of 100)
        # We start with 100 and penalize based on fillers, pause ratio, and speech rate.
        fluency_score = 100.0
        
        # Filler penalty: deduct up to 40 points (e.g. 10% fillers = 40 point deduction)
        # filler_ratio * 400
        filler_penalty = min(40.0, filler_ratio * 400.0)
        fluency_score -= filler_penalty
        
        # Pause ratio penalty: ideal speech pause ratio is 10% - 25% of audio.
        # Too many pauses (>30%) indicates hesitation. Too few pauses (<5%) indicates rushed, breathless speech.
        pause_ratio = audio_results.get("pause_ratio", 0.0)
        pause_penalty = 0.0
        if pause_ratio > 0.25:
            # Scale up to 30 points penalty for excessive pausing
            pause_penalty = min(30.0, (pause_ratio - 0.25) * 120.0)
        elif pause_ratio < 0.05 and duration > 5.0:
            # Small penalty for rushing without breathing
            pause_penalty = 10.0
            
        fluency_score -= pause_penalty
        
        # Speech pace (WPM) penalty: ideal pace is 110 - 150 WPM.
        # Deduct up to 30 points.
        wpm_penalty = 0.0
        if total_words > 5:  # Only evaluate WPM if they actually spoke a phrase
            if wpm < 100.0:
                wpm_penalty = min(30.0, (100.0 - wpm) * 0.5)
            elif wpm > 160.0:
                wpm_penalty = min(30.0, (wpm - 160.0) * 0.5)
                
        fluency_score -= wpm_penalty
        
        # Clip fluency score to [0.0, 100.0]
        fluency_score = max(0.0, min(100.0, fluency_score))

        # Proportional scale down for extremely sparse speech in longer recordings
        if total_words < 5 and duration > 5.0:
            fluency_score = fluency_score * (total_words / 5.0)

        # 4. Comprehension Score (Out of 100)
        similarity = semantic_results.get("similarity_score", 0.0)
        comprehension_score = similarity * 100.0

        # 5. Overall Weighted Score
        # 70% Comprehension (Content), 30% Fluency (Delivery)
        overall_score = (comprehension_score * 0.70) + (fluency_score * 0.30)
        overall_score = max(0.0, min(100.0, overall_score))

        # 6. Classification & Qualitative Level
        if overall_score >= 80.0:
            level = "Strong Understanding & Delivery"
            status = "Strong"
        elif overall_score >= 50.0:
            level = "Moderate Understanding & Delivery"
            status = "Moderate"
        else:
            level = "Poor Understanding & Delivery"
            status = "Poor"

        # 7. Delivery Feedback Recommendations
        delivery_tips = []
        if wpm > 0:
            if wpm < 100:
                delivery_tips.append("Your speaking pace is slightly slow. Try to articulate a bit faster to maintain flow.")
            elif wpm > 160:
                delivery_tips.append("You are speaking quite fast. Slow down and add brief pauses to help listeners absorb complex ideas.")
            else:
                delivery_tips.append("Your speaking pace is excellent and natural.")
                
        if filler_ratio > 0.08:
            delivery_tips.append("Try to reduce filler words (like 'um', 'uh', 'like'). Pause silently instead of using verbal fillers.")
        else:
            delivery_tips.append("Great control over filler words!")
            
        if pause_ratio > 0.3:
            delivery_tips.append("You have long or frequent silence pauses. Try organizing your thoughts before speaking to avoid hesitation.")
        elif pause_ratio < 0.05 and duration > 5.0:
            delivery_tips.append("Try adding short pauses between sentences to give structure to your explanation.")

        return {
            "overall_score": round(overall_score, 1),
            "comprehension_score": round(comprehension_score, 1),
            "fluency_score": round(fluency_score, 1),
            "classification": level,
            "status": status,
            "metrics": {
                "duration_seconds": duration,
                "words_count": total_words,
                "words_per_minute": round(wpm, 1),
                "filler_words_count": filler_count,
                "filler_words_ratio": round(filler_ratio, 3),
                "filler_breakdown": filler_breakdown,
                "pause_ratio": round(pause_ratio, 3),
                "pauses_count": len(audio_results.get("pauses", [])),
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
