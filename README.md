# Updated July 13
# Voice-Based Concept Understanding Analyser (VBCUA)

VBCUA is an AI-powered technical assessment tool designed to evaluate how effectively users explain conceptual topics through spoken speech. The platform combines serverless speech transcription, LLM-based semantic reasoning, and audio signal processing to gauge both the depth of conceptual understanding and oral delivery fluency.

## 🚀 Key Features

* **Serverless Transcription**: Leverages the **Groq Whisper-large-v3 API** to transcribe speech into text in milliseconds.
* **Semantic Concept Audit**: Evaluates the transcript against reference topics using **OpenRouter (Free Models)** to verify target key points covered, providing detailed qualitative feedback.
* **Speech Fluency Analytics**: Employs **Librosa** to measure signal features locally:
  * **Pacing**: Calculates Words Per Minute (WPM).
  * **Filler words**: Counts verbal hesitation marks (like "um", "uh", "like") and highlights them.
  * **Silence pauses**: Identifies pause intervals and pause-to-speech ratio.
  * **Energy Profile**: Calculates Root Mean Square (RMS) energy to reflect speaking confidence.
* **Premium Light Theme**: Designed with a clean, executive-level Light theme (slate/white backgrounds, crisp charcoal fonts) following professional design standards.
* **Technical SEO Integration**: Injects custom HTML head metadata (Meta descriptions, OpenGraph headers, and Schema.org JSON-LD structures) to optimize indexability.
* **PDF Report Generation**: Exports structured, print-ready performance reports using ReportLab.
* **Zero Cost / 512MB RAM Optimization**: Fully optimized to run on **Render's Free Tier** (512MB RAM limit) by offloading large model inference to external free API layers.

---

## 🛠️ Tech Stack

* **Frontend & Backend**: Streamlit (Python)
* **Audio Processing**: Librosa, SoundFile, PyDub
* **Speech-to-Text**: Groq Cloud API (`whisper-large-v3`)
* **Evaluation Model**: OpenRouter API (`google/gemini-2.5-flash:free` or `meta-llama/llama-3.1-8b-instruct:free`)
* **PDF Report**: ReportLab
* **Containerization**: Docker / Dockerfile

---

## 📁 Directory Structure

```text
voice-based-concept-analyzer/
│
├── app.py                      # Streamlit UI dashboard and entrypoint
├── requirements.txt            # Python environment dependencies
├── Dockerfile                  # Container definition for production deployment
├── plan.md                     # High-level & low-level design document
├── .env.template               # Template configuration for API credentials
│
├── src/                        # Platform Core Source Code
│   ├── __init__.py
│   ├── transcription.py        # Groq Whisper client integration
│   ├── semantic_evaluator.py   # OpenRouter LLM grading engine
│   ├── audio_processor.py      # Librosa DSP audio extractor
│   ├── scorer.py               # Scoring engine and feedback formulator
│   ├── pdf_generator.py        # ReportLab PDF design and generation
│   ├── concept_db.py           # Predefined reference concepts management
│   └── seo_helper.py           # Head meta-tag injector for Streamlit SEO
│
└── data/                       # Predefined reference definitions storage
    └── concepts.json           # technical definitions database
```

---

## ⚙️ Local Development Setup

### 1. Prerequisites
Ensure you have Python 3.9+ and `ffmpeg` installed on your machine.
* **Ubuntu/Debian**: `sudo apt install ffmpeg`
* **macOS**: `brew install ffmpeg`
* **Windows**: Download from the official website and add to PATH.

### 2. Installation
Clone the repository, initialize a virtual environment, and install dependencies:
```bash
# Clone the repository
git clone <your-repo-link>
cd voice-based-concept-analyzer

# Setup virtual environment
python3 -m venv venv
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

### 3. API Credentials
Create a `.env` file in the root directory by duplicating the template:
```bash
cp .env.template .env
```
Fill in the following keys:
* `GROQ_API_KEY`: Get a free key from the [Groq Console](https://console.groq.com).
* `OPENROUTER_API_KEY`: Get a free key from [OpenRouter](https://openrouter.ai).

### 4. Run the Platform
Start the local Streamlit development server:
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 🐳 Running with Docker

You can run the entire application inside a container, which packages the code along with its system-level dependency (`ffmpeg`):

```bash
# Build the Docker image
docker build -t vbcua .

# Run the container
docker run -p 8501:8501 --env-file .env vbcua
```

---

## ☁️ Deployment on Render (Free Plan)

To deploy VBCUA on Render:
1. Create a new **Web Service** on Render pointing to your GitHub repository.
2. Under **Runtime**, select **Docker**.
3. Under **Advanced Settings**, add your environment variables:
   * `GROQ_API_KEY`
   * `OPENROUTER_API_KEY`
4. Deploy! Render will automatically read the `Dockerfile` and spin up your service. Because we offload processing to APIs, RAM consumption will remain under 120MB, ensuring 100% stability.
