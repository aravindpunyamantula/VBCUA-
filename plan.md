# Checklist updated July 13
# Project Plan: Voice-Based Concept Understanding Analyser (VBCUA)

This plan outlines the architecture, design, tech stack selection, and step-by-step roadmap to build and deploy the **Voice-Based Concept Understanding Analyser (VBCUA)**. The goal is to build an application that is not only functional but also architected to professional production standards, making it a standout project for your resume.

---

## 1. Project Overview & Scenarios

The VBCUA is an AI-powered system that evaluates how well a user understands a conceptual topic based on their spoken explanation. It acts as an automated oral examiner and speech coach.

### Scenario 1: Semantic Understanding & Concept Evaluation
* **Upload**: A student uploads or records an explanation of a concept (e.g., "Machine Learning").
* **Transcription**: The audio is transcribed using the **free Groq Whisper-large-v3 API**, which runs in milliseconds.
* **Semantic Analysis**: The system uses the **free OpenRouter API** (requesting a free model like `google/gemini-2.5-flash:free` or `meta-llama/llama-3.1-8b-instruct:free`) to semantically compare the transcript against the reference concept.
* **Assessment**: The model checks if core concept points were covered or missed, grades the understanding, and returns structured feedback (Strong, Moderate, or Poor).

### Scenario 2: Speech Fluency & Communication Analysis
* **Acoustic Analysis**: Librosa processes the raw audio wave locally (uses <50MB RAM, perfect for Render's 512MB limit).
* **Fluency Metrics**: 
  * **Filler Words**: Counts "um", "like", "uh", "so", "you know" from the text transcript.
  * **Pause Ratio**: Detects silent intervals in the audio wave via Librosa to calculate hesitation.
  * **RMS Energy**: Measures loudness variance locally to evaluate speaking confidence and clarity.

### Scenario 3: Interactive Reporting & Performance Review
* **Dashboard**: Displays audio playback, transcription highlighting (with marked filler words), and structured performance metrics.
* **PDF Export**: Generates a professional, print-friendly PDF report detailing the transcription, scores, visualizations, and qualitative feedback using ReportLab.

---

## 2. Tech Stack & Cost Optimization for Render Free Plan

Render's Free Tier has a **512 MB RAM limit**. Running local ML models (Whisper/SBERT) will trigger Out-Of-Memory (OOM) crashes. We resolve this by using **100% Free Serverless APIs**:

* **Web Framework**: **Streamlit** (Python).
* **Theme**: **Premium Light Theme**. Clean, minimalistic, professional layout (slate/white, charcoal text, crisp grey borders, system font stacks). No cheap dark-mode neon glows or gradients.
* **Speech-to-Text**: **`Groq Whisper-large-v3 API`** (Free tier, extremely fast, provides word/segment-level timestamps).
* **Semantic Scorer & LLM**: **`OpenRouter API`** (Accessing free models like `google/gemini-2.5-flash:free` or `meta-llama/llama-3.1-8b-instruct:free`).
* **Audio Processing (Local)**: **`librosa`** & **`soundfile`** (very light CPU signal analysis; runs comfortably under 50MB RAM).
* **PDF Engine**: **`reportlab`** (local PDF generator, negligible RAM).
* **SEO Management**: Streamlit page configuration (`st.set_page_config`) combined with custom HTML headers (`title`, `description`, `keywords`, `robots`) to optimize search engine crawlers.

---

## 3. High-Level Design (HLD)

The Streamlit app acts as the user-facing interface, sending API calls to external serverless endpoints to process the audio and text:

```mermaid
graph TD
    User([User Web Browser]) -->|1. Interact / Upload Audio / Select Topic| App[app.py Streamlit Main]
    App -->|SEO Injection| HTMLConfig[HTML Header & Meta Config]
    
    subgraph Streamlit App Process (Render Free Plan < 150MB RAM)
        App -->|2. Request Analysis| Orchestrator[scorer.py / ScorerEngine]
        Orchestrator -->|3. Extract Silence & RMS| AudioProcessor[audio_processor.py / Librosa]
        
        Orchestrator -->|4. Send Audio| GroqAPI[Groq API / Whisper-large-v3]
        GroqAPI -->|Return Transcript & Timestamps| Orchestrator
        
        Orchestrator -->|5. Send Transcript & Reference| OpenRouterAPI[OpenRouter API / Free Models]
        OpenRouterAPI -->|Return JSON: Semantic Score & Key Point Check| Orchestrator
        
        Orchestrator -->|6. Calculate Overall Score| Evaluator[Evaluation Engine]
    end
    
    Evaluator -->|Evaluation Metrics JSON| App
    App -->|Generate Downloadable PDF| PDFGen[pdf_generator.py / ReportLab]
    PDFGen -->|PDF Bytes| App
    App -->|Render Metrics & Charts| User
```

---

## 4. Low-Level Design (LLD)

### Directory Structure
```text
voice-based-concept-analyzer/
│
├── app.py                      # Main entrypoint for Streamlit UI
├── plan.md                     # Project planning file
├── requirements.txt            # Python dependencies
├── .env.template               # Template for API keys (GROQ_API_KEY, OPENROUTER_API_KEY)
│
├── src/                        # Source Directory
│   ├── __init__.py
│   ├── transcription.py        # Groq Whisper API client
│   ├── semantic_evaluator.py   # OpenRouter LLM concept grader
│   ├── audio_processor.py      # Librosa feature extraction (pause, RMS)
│   ├── scorer.py               # Aggregates scores and determines category
│   ├── pdf_generator.py        # Generates structured ReportLab PDF
│   ├── concept_db.py           # Predefined reference concepts library (JSON format)
│   └── seo_helper.py           # Injects SEO metadata into the Streamlit Page
│
└── data/                       # Static resource directory
    └── concepts.json           # Stores concepts definitions and reference texts
```

### A. Core Modules API & Signatures

#### 1. `src/transcription.py`
```python
def transcribe_audio_groq(audio_path: str, api_key: str) -> dict:
    """
    Sends audio to Groq Whisper-large-v3 API.
    Returns:
        {
            "text": str,
            "segments": list of {"text": str, "start": float, "end": float}
        }
    """
```

#### 2. `src/semantic_evaluator.py`
```python
def evaluate_concepts_openrouter(user_transcript: str, reference_text: str, key_points: list[str], api_key: str, model_name: str = "google/gemini-2.5-flash:free") -> dict:
    """
    Calls OpenRouter API using standard OpenAI client.
    Instructs the LLM to act as an examiner comparing the transcript to reference_text.
    Returns JSON response:
        {
            "similarity_score": float, # 0.0 to 1.0 based on conceptual coverage
            "covered_points": list[str],
            "missing_points": list[str],
            "semantic_feedback": str
        }
    """
```

#### 3. `src/audio_processor.py`
```python
def extract_audio_features(audio_path: str) -> dict:
    """
    Uses Librosa locally to extract energy levels and silence boundaries.
    Returns:
         {
             "rms_energy_mean": float,
             "rms_energy_var": float,
             "pauses": list of (start_time, end_time),
             "total_pause_duration": float,
             "pause_ratio": float,
             "duration": float
         }
    """
```

#### 4. `src/scorer.py`
```python
def compute_overall_score(semantic_results: dict, fluency_results: dict) -> dict:
    """
    Combines semantic score (70%) and fluency score (30%).
    Outputs final dashboard data and classification (Strong, Moderate, Poor).
    """
```

#### 5. `src/pdf_generator.py`
```python
def generate_pdf_report(evaluation_data: dict, output_path: str):
    """
    Creates a clean, corporate light styled PDF with ReportLab.
    """
```

#### 6. `src/seo_helper.py`
```python
def inject_seo_meta():
    """
    Injects meta tags (title, description, keywords, viewport) for search crawler optimization.
    """
```

---

## 5. Step-by-Step Implementation Plan

### Phase 1: Environment Setup & API Connectors
* **Task 1.1**: Setup dependencies (`requirements.txt`) and `.env` template.
* **Task 1.2**: Implement `transcription.py` using `groq` client library.
* **Task 1.3**: Implement `semantic_evaluator.py` using `openai` (configured for OpenRouter).
* **Task 1.4**: Implement `audio_processor.py` using `librosa`.
* **Task 1.5**: Create local database JSON (`data/concepts.json`) containing technical reference definitions.

### Phase 2: Integration & Scoring
* **Task 2.1**: Implement `scorer.py` combining all audio and text metrics.
* **Task 2.2**: Implement `pdf_generator.py` for structured report exporting.

### Phase 3: Premium Light UI & SEO Setup
* **Task 3.1**: Build `seo_helper.py` to inject search-engine optimizations.
* **Task 3.2**: Create the Streamlit dashboard (`app.py`).
  * Layout: Sidebar for API keys and concept selection, main section for analysis dashboard.
  * Styling: Pure clean white-and-slate design, simple grey borders, standard tables/charts.
  * Integration: Playback component, transcript highlighting (color-coded filler words), and PDF download buttons.

### Phase 4: Verification & Production Setup
* **Task 4.1**: Test API latency and handling of rate limits.
* **Task 4.2**: Set up Dockerfile for deployment on Render.
