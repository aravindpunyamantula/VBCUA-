# Voice-Based Concept Understanding Analyser (VBCUA)

## System Purpose
The Voice-Based Concept Understanding Analyser (VBCUA) is a professional technical assessment tool designed to evaluate verbal explanations of technical concepts. The system supports:
- Audio uploads (WAV, MP3, M4A, AAC) and live voice recordings.
- Speech-to-text transcription with robust model fallbacks.
- Semantic analysis of user explanations compared to reference technical concepts.
- Speech diagnostics, voice quality feature extraction, and fluency scoring.
- Comprehensive, downloadable evaluation reports and dynamic session tracking.

---

## Core Architecture & ER Diagram

```mermaid
erDiagram
    USER ||--o{ AUDIO_FILE : uploads
    USER ||--o{ SESSION : belongs_to
    AUDIO_FILE ||--|| TRANSCRIPT : generates
    AUDIO_FILE ||--|| AUDIO_FEATURE : "used in"
    AUDIO_FILE ||--o{ EVALUATION_RESULT : "evaluated as"
    REFERENCE_CONCEPT ||--o{ EVALUATION_RESULT : "evaluated against"
    TRANSCRIPT ||--|| FILLER_WORD_STATS : "analyzed for"
    TRANSCRIPT ||--|| SEMANTIC_SIMILARITY : "compared with"
    REFERENCE_CONCEPT ||--o{ SEMANTIC_SIMILARITY : "compared with"
    EVALUATION_RESULT ||--|| REPORT : generates
    AUDIO_FEATURE ||--|| REPORT : generates
    SESSION ||--o{ REPORT : tracks
```

### Main Entities
1. **User**: Represents the individuals uploading explanations or configuring assessments.
2. **Audio File**: The captured voice recording being processed.
3. **Transcript**: The text transcription produced from the audio file.
4. **Audio Feature**: Acoustic features (pause ratio, energy, loudness) extracted from the audio.
5. **Reference Concept**: The target technical concept with ideal explanations and coverage points.
6. **Semantic Similarity**: The calculated semantic closeness score between the transcript and reference concept.
7. **Evaluation Result**: The final computed scoring metrics and understanding levels.
8. **Report**: The exported report (e.g. PDF) summarizing speech statistics and conceptual understanding.
9. **Session**: Tracks user session interactions and evaluation runs.

### Key Relationships
- **Users** upload **Audio Files** and initiate **Sessions**.
- An **Audio File** generates a **Transcript** and **Audio Features**.
- The **Transcript** is compared against a **Reference Concept** to calculate **Semantic Similarity** and **Filler Word Stats**.
- Both the **Audio Features** and **Semantic Similarity** determine the **Evaluation Result** and generate a final downloadable **Report**.

---

## Technical Stack & References
The VBCUA system is developed using Python and modern speech processing, semantic analysis, web application development, and report generation packages.

- **Python**: [Download Page](https://www.python.org/downloads/) - Core runtime.
- **FastAPI**: [Documentation](https://fastapi.tiangolo.com/) - Backend API engine (routing and validation).
- **Streamlit**: [Documentation](https://docs.streamlit.io/) - Web UI presentation layer.
- **Librosa**: [Documentation](https://librosa.org/doc/latest/index.html) - Audio feature extraction & acoustic analysis.
- **Whisper**: [GitHub Repository](https://github.com/openai/whisper) - Speech-to-text translation model.
- **Sentence-BERT**: [Documentation](https://www.sbert.net/docs/) - Semantic similarity computation.
- **ReportLab**: [User Guide](https://www.reportlab.com/docs/reportlab-userguide.pdf) - PDF document generation engine.
- **Visual Studio Code**: [Homepage](https://code.visualstudio.com/) - Primary development workspace.

---

## Modular Architecture & Setup

### Clean Project Structure
The project is organized into a clean and modular structure to improve maintainability and scalability:
- **`app.py`**: Streamlit front-end and main application logic.
- **`audio_utils.py`**: Audio loading, RMS energy & pause ratio extraction, and Matplotlib waveform visualization.
- **`speech_to_text.py`**: Whisper-based transcription logic with API fallback orchestrations.
- **`semantic_eval.py`**: Semantic similarity computation using Sentence-BERT (with Scikit-learn TF-IDF fallback).
- **`scoring_engine.py`**: Understanding score calculation, filler word ratio detection, and qualitative classification.
- **`report_generator.py`**: Professional PDF report generation (using ReportLab) with embedded waveform.

### Virtual Environment Setup & Installation
1. Create and activate a dedicated Python virtual environment (e.g., `vbcu_env`) to ensure dependency isolation:
   ```bash
   python3 -m venv vbcu_env
   source vbcu_env/bin/activate
   ```
2. Install all required dependencies listed in `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

---

## Development Backlog (Epics & Stories)

### Epic 1: Environment Setup
- **Story 1**: Python Environment and Dependency Installation
- **Story 2**: Project Structure Initialization
- **Story 3**: Streamlit Application Initialization

### Epic 2: Core Engine Development
- **Story 1**: Speech-to-Text Module Development (Whisper fallback chains)
- **Story 2**: Semantic Understanding and Similarity Engine Development (LLM + S-BERT fallback)
- **Story 3**: Audio Feature Extraction and Scoring Engine Development (Librosa diagnostics)

### Epic 3: UI Development
- **Story 1**: User Interface Design and Visualization (Slate-Dark / Light responsive design)
- **Story 2**: Input Handling and Session State Management
- **Story 3**: Output Rendering and Report Generation (PDF reports)

### Epic 4: Testing & Deployment
- **Story 1**: Functional Testing and Validation (Theme checks, model failover verification)
- **Story 2**: Performance Testing and Optimization
- **Story 3**: Deployment Preparation and Final Review
