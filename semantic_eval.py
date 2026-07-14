import os
import json
import time
import logging
from openai import OpenAI, RateLimitError, APIStatusError
from groq import Groq

logger = logging.getLogger(__name__)

# Try to import sentence-transformers for local similarity calculation
try:
    from sentence_transformers import SentenceTransformer, util
    SBERT_AVAILABLE = True
except ImportError:
    SBERT_AVAILABLE = False
    logger.warning("sentence-transformers is not available. Falling back to TF-IDF cosine similarity.")

# Fallback TF-IDF calculation using scikit-learn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity

def semantic_similarity(transcript: str, reference_text: str) -> float:
    """
    Computes semantic similarity score between transcript and reference text.
    Uses Sentence-BERT (S-BERT) if available, falling back to TF-IDF cosine similarity.
    """
    if not transcript.strip() or not reference_text.strip():
        return 0.0

    if SBERT_AVAILABLE:
        try:
            # Cache the model on the function object to avoid reloading on every call
            if not hasattr(semantic_similarity, "model"):
                # Use a lightweight, fast, and high-performance model
                semantic_similarity.model = SentenceTransformer("all-MiniLM-L6-v2")
            
            model = semantic_similarity.model
            embeddings1 = model.encode(transcript, convert_to_tensor=True)
            embeddings2 = model.encode(reference_text, convert_to_tensor=True)
            
            similarity = util.cos_sim(embeddings1, embeddings2)
            return float(similarity.item())
        except Exception as e:
            logger.error(f"S-BERT similarity calculation failed: {str(e)}. Falling back to TF-IDF.")
            
    # TF-IDF Cosine Similarity fallback
    try:
        vectorizer = TfidfVectorizer()
        tfidf = vectorizer.fit_transform([transcript, reference_text])
        return float(sklearn_cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0])
    except Exception as e:
        logger.error(f"TF-IDF similarity calculation failed: {str(e)}")
        # Basic word-set overlap fallback
        words1 = set(transcript.lower().split())
        words2 = set(reference_text.lower().split())
        if not words1 or not words2:
            return 0.0
        intersection = words1.intersection(words2)
        return float(intersection) / max(len(words1), len(words2))

def evaluate_concepts_openrouter(
    user_transcript: str, 
    reference_text: str, 
    key_points: list, 
    api_key: str, 
    model_name: str = "google/gemini-2.5-flash:free",
    groq_api_key: str = None
) -> dict:
    """
    Evaluates the semantic understanding of a user's transcript compared to a reference text
    and a list of key conceptual points using a free model on OpenRouter.
    Includes automatic retries with exponential backoff for rate limits, fallback models, and Groq fallback.
    """
    if not api_key:
        raise ValueError("OpenRouter API Key is required but was not provided.")
        
    if not user_transcript.strip():
        return {
            "similarity_score": 0.0,
            "covered_points": [],
            "missing_points": key_points,
            "semantic_feedback": "The explanation is empty. Please provide a spoken explanation."
        }

    # Construct standard system and user prompts
    system_prompt = (
        "You are a strict and rigorous academic evaluator. Your task is to assess a student's spoken explanation "
        "of a technical concept against a reference explanation and a set of required key points.\n\n"
        "GRADING RULES:\n"
        "1. Be highly critical. Do not give any default or sympathy points. If the student's transcript is "
        "completely out-of-topic, irrelevant, or describes a different topic, the similarity_score MUST be 0.0.\n"
        "2. If the explanation is partially correct but misses core concepts or is vague, scale the score down aggressively. "
        "Do not hesitate to give scores below 0.3 for weak attempts.\n"
        "3. To mark a key point as covered, the student must explain its meaning or context semantically. "
        "Do not mark a key point as covered if it is just a passing mention or completely unelaborated.\n"
        "4. Return all missed key points in the missing_points array.\n\n"
        "Provide your analysis strictly in JSON format. Do not write any preamble or conversational text. "
        "The output JSON must contain exactly these keys:\n"
        "1. \"similarity_score\": a float between 0.0 and 1.0 indicating the strict quality, alignment, and completeness of the student's explanation.\n"
        "2. \"covered_points\": an array of strings, containing only items from the provided key points list that the student successfully explained.\n"
        "3. \"missing_points\": an array of strings, containing items from the key points list that the student missed or did not sufficiently explain.\n"
        "4. \"semantic_feedback\": a concise paragraph summarizing what they did well, what core concepts were missing, and how to improve.\n"
    )
    
    user_prompt = f"""
    Reference Explanation:
    \"\"\"
    {reference_text}
    \"\"\"
    
    Required Key Points to Cover:
    {json.dumps(key_points, indent=2)}
    
    Student Transcript:
    \"\"\"
    {user_transcript}
    \"\"\"
    
    Evaluate the explanation. Remember to return a valid JSON object matching the requested schema.
    """

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        default_headers={
            "HTTP-Referer": "https://github.com/aravind/vbcua",
            "X-Title": "Voice-Based Concept Understanding Analyser",
        }
    )

    models_to_try = [model_name]
    primary_fallback = "openai/gpt-oss-120b:free"
    secondary_fallback = "meta-llama/llama-3.3-70b-instruct:free"
    
    if model_name != primary_fallback:
        models_to_try.append(primary_fallback)
    if model_name != secondary_fallback and primary_fallback != secondary_fallback:
        models_to_try.append(secondary_fallback)

    last_error_msg = ""
    
    for current_model in models_to_try:
        logger.info(f"Attempting evaluation with model: {current_model}")
        max_retries = 3
        backoff_sec = 2.0
        
        for attempt in range(1, max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=current_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    response_format={"type": "json_object"}
                )
                
                response_text = response.choices[0].message.content.strip()
                
                try:
                    result = json.loads(response_text)
                except json.JSONDecodeError:
                    if "```json" in response_text:
                        raw_json = response_text.split("```json")[1].split("```")[0].strip()
                        result = json.loads(raw_json)
                    elif "```" in response_text:
                        raw_json = response_text.split("```")[1].split("```")[0].strip()
                        result = json.loads(raw_json)
                    else:
                        raise ValueError("Response was not valid JSON.")
                        
                required_keys = ["similarity_score", "covered_points", "missing_points", "semantic_feedback"]
                for key in required_keys:
                    if key not in result:
                        if key == "similarity_score":
                            result[key] = 0.5
                        elif key in ["covered_points", "missing_points"]:
                            result[key] = []
                        elif key == "semantic_feedback":
                            result[key] = "Successfully processed evaluation, but detailed feedback structure was incomplete."
                            
                return result
                
            except RateLimitError as e:
                last_error_msg = f"RateLimitError (429): {str(e)}"
                logger.warning(f"Rate limited on model {current_model} (attempt {attempt}/{max_retries}). Retrying in {backoff_sec}s...")
                if attempt < max_retries:
                    time.sleep(backoff_sec)
                    backoff_sec *= 2.0
                else:
                    break
                    
            except APIStatusError as e:
                last_error_msg = f"APIStatusError (status {e.status_code}): {str(e)}"
                logger.error(f"API error on model {current_model}: {last_error_msg}")
                break
                
            except Exception as e:
                last_error_msg = f"Unexpected Error: {str(e)}"
                logger.error(f"Error on model {current_model} (attempt {attempt}/{max_retries}): {str(e)}")
                if attempt < max_retries:
                    time.sleep(1.0)
                else:
                    break

    if groq_api_key:
        groq_models = ["llama-3.3-70b-versatile", "mixtral-8x7b-32768", "llama3-8b-8192"]
        logger.info("OpenRouter models failed or rate-limited. Attempting fallback to Groq models...")
        for g_model in groq_models:
            max_retries = 2
            for attempt in range(1, max_retries + 1):
                try:
                    logger.info(f"Attempting evaluation with Groq model: {g_model} (attempt {attempt}/{max_retries})")
                    groq_client = Groq(api_key=groq_api_key)
                    response = groq_client.chat.completions.create(
                        model=g_model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt}
                        ],
                        response_format={"type": "json_object"}
                    )
                    
                    response_text = response.choices[0].message.content.strip()
                    try:
                        result = json.loads(response_text)
                    except json.JSONDecodeError:
                        if "```json" in response_text:
                            raw_json = response_text.split("```json")[1].split("```")[0].strip()
                            result = json.loads(raw_json)
                        elif "```" in response_text:
                            raw_json = response_text.split("```")[1].split("```")[0].strip()
                            result = json.loads(raw_json)
                        else:
                            raise ValueError("Response was not valid JSON.")
                            
                    required_keys = ["similarity_score", "covered_points", "missing_points", "semantic_feedback"]
                    for key in required_keys:
                        if key not in result:
                            if key == "similarity_score":
                                result[key] = 0.5
                            elif key in ["covered_points", "missing_points"]:
                                result[key] = []
                            elif key == "semantic_feedback":
                                result[key] = "Successfully processed evaluation, but detailed feedback structure was incomplete."
                    
                    logger.info(f"Groq fallback successful using {g_model}!")
                    return result
                except Exception as ge:
                    last_error_msg = f"Groq Error ({g_model}): {str(ge)}"
                    logger.warning(f"Failed Groq model {g_model} (attempt {attempt}/{max_retries}): {last_error_msg}")
                    if attempt < max_retries:
                        time.sleep(1.0)

    logger.critical("All configured OpenRouter and Groq models failed to perform AI evaluation.")
    raise RuntimeError(
        f"All configured OpenRouter and Groq models failed to perform AI evaluation. Last service error: {last_error_msg}"
    )

def generate_concept_ai(concept_name: str, api_key: str, model_name: str) -> dict:
    """
    Uses OpenRouter LLM to automatically generate a reference explanation and key points.
    """
    if not api_key:
        raise ValueError("OpenRouter API Key is required to generate concepts via AI.")

    system_prompt = (
        "You are an expert academic subject matter expert. Your task is to generate a comprehensive reference explanation "
        "and a set of required key conceptual points for a technical topic.\n\n"
        "Provide your analysis strictly in JSON format. Do not write any preamble or conversational text.\n"
        "The output JSON must contain exactly these keys:\n"
        "1. \"concept_name\": the name of the topic (e.g. \"Docker\").\n"
        "2. \"reference_text\": a detailed, high-quality, comprehensive reference explanation of the topic (2-3 paragraphs, clear, academic, and technically precise).\n"
        "3. \"key_points\": an array of 4 to 6 strings, each representing a crucial technical concept, keyword, or mechanism that a student explaining this topic MUST cover.\n"
    )

    user_prompt = f"Generate reference explanation and key points for the topic: \"{concept_name}\"."

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        default_headers={
            "HTTP-Referer": "https://github.com/aravind/vbcua",
            "X-Title": "Voice-Based Concept Understanding Analyser",
        }
    )

    models_to_try = [model_name]
    primary_fallback = "openai/gpt-oss-120b:free"
    secondary_fallback = "meta-llama/llama-3.3-70b-instruct:free"
    
    if model_name != primary_fallback:
        models_to_try.append(primary_fallback)
    if model_name != secondary_fallback and primary_fallback != secondary_fallback:
        models_to_try.append(secondary_fallback)

    last_error_msg = ""
    for current_model in models_to_try:
        try:
            response = client.chat.completions.create(
                model=current_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"}
            )
            response_text = response.choices[0].message.content.strip()
            
            try:
                result = json.loads(response_text)
            except json.JSONDecodeError:
                if "```json" in response_text:
                    raw_json = response_text.split("```json")[1].split("```")[0].strip()
                    result = json.loads(raw_json)
                elif "```" in response_text:
                    raw_json = response_text.split("```")[1].split("```")[0].strip()
                    result = json.loads(raw_json)
                else:
                    raise ValueError("Response was not valid JSON.")
            
            if "concept_name" in result and "reference_text" in result and "key_points" in result:
                return result
            else:
                raise ValueError("Generated JSON missing required keys.")
        except Exception as e:
            last_error_msg = str(e)
            logger.warning(f"Failed to generate concept with {current_model}: {last_error_msg}")

    raise RuntimeError(f"Failed to generate concept using AI. Last error: {last_error_msg}")

def generate_concept_groq(concept_name: str, api_key: str) -> dict:
    """
    Uses Groq's llama-3.3-70b-versatile model to automatically generate reference concepts.
    """
    if not api_key:
        raise ValueError("Groq API Key is required to generate concepts via Groq.")

    system_prompt = (
        "You are an expert academic subject matter expert. Your task is to generate a comprehensive reference explanation "
        "and a set of required key conceptual points for a technical topic.\n\n"
        "Provide your response strictly in JSON format. Do not write any preamble or conversational text.\n"
        "The output JSON must contain exactly these keys:\n"
        "1. \"concept_name\": the name of the topic (e.g. \"Docker\").\n"
        "2. \"reference_text\": a detailed, high-quality, comprehensive reference explanation of the topic (2-3 paragraphs, clear, academic, and technically precise).\n"
        "3. \"key_points\": an array of 4 to 6 strings, each representing a crucial technical concept, keyword, or mechanism that a student explaining this topic MUST cover.\n"
    )

    user_prompt = f"Generate reference explanation and key points for the topic: \"{concept_name}\"."

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"}
        )
        response_text = response.choices[0].message.content.strip()
        
        try:
            result = json.loads(response_text)
        except json.JSONDecodeError:
            if "```json" in response_text:
                raw_json = response_text.split("```json")[1].split("```")[0].strip()
                result = json.loads(raw_json)
            elif "```" in response_text:
                raw_json = response_text.split("```")[1].split("```")[0].strip()
                result = json.loads(raw_json)
            else:
                raise ValueError("Response was not valid JSON.")
        
        if "concept_name" in result and "reference_text" in result and "key_points" in result:
            return result
        else:
            raise ValueError("Generated JSON missing required keys.")
            
    except Exception as e:
        logger.error(f"Failed to generate concept using Groq: {str(e)}")
        raise RuntimeError(f"Failed to generate concept using Groq: {str(e)}")
