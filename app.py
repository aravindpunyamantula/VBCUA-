import os
import re
import tempfile
import streamlit as st
from dotenv import load_dotenv

# Load environment variables
load_dotenv(override=True)

# Import local modules
from scoring_engine import FILLER_WORDS, compute_overall_score
from src.seo_helper import inject_seo_meta
from src.concept_db import get_all_concepts, get_concept_details, add_new_concept
from audio_utils import extract_audio_features, save_waveform
from speech_to_text import transcribe_audio_groq
from semantic_eval import evaluate_concepts_openrouter, generate_concept_ai, generate_concept_groq
from report_generator import generate_pdf_report

# 1. Page Config & SEO Setup
inject_seo_meta(
    title="Voice-Based Concept Understanding Analyser (VBCUA)",
    description="A professional technical assessment tool for evaluating conceptual understanding and speech fluency.",
    keywords="technical evaluation, speech diagnostics, oral examiner, educational technology, OpenRouter, Groq, Librosa"
)

# 2. Premium Responsive Theme custom CSS injection
st.markdown("""
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');

    /* Global Typography and Base Styling using Streamlit variables */
    .stApp {
        font-family: 'Outfit', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Main Dashboard Cards */
    .metric-card {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.15);
        border-radius: 12px;
        padding: 24px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
        margin-bottom: 20px;
        transition: transform 0.2s, border-color 0.2s;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: var(--primary-color);
    }
    
    .metric-title {
        font-size: 0.875rem;
        font-weight: 600;
        color: var(--text-color);
        opacity: 0.7;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 8px;
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 800;
        line-height: 1;
        color: var(--text-color);
        margin-bottom: 8px;
    }
    
    .metric-desc {
        font-size: 0.85rem;
        color: var(--text-color);
        opacity: 0.6;
    }
    
    /* Highlighted transcript tags - Underline style for 100% theme compatibility */
    .filler-highlight {
        background-color: rgba(245, 158, 11, 0.08) !important;
        border-bottom: 2px dashed #F59E0B !important;
        color: var(--text-color) !important;
        font-weight: 600 !important;
        padding: 1px 4px !important;
        border-radius: 2px !important;
    }
    
    /* Info banners using blending colors */
    .status-banner {
        padding: 16px 20px;
        border-radius: 8px;
        font-weight: 700;
        margin-bottom: 25px;
        font-size: 1.1rem;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }
    
    .status-strong {
        background-color: rgba(16, 185, 129, 0.12) !important;
        color: #10B981 !important;
        border: 1px solid rgba(16, 185, 129, 0.3) !important;
    }
    
    .status-moderate {
        background-color: rgba(59, 130, 246, 0.12) !important;
        color: #3B82F6 !important;
        border: 1px solid rgba(59, 130, 246, 0.3) !important;
    }
    
    .status-poor {
        background-color: rgba(239, 68, 68, 0.12) !important;
        color: #EF4444 !important;
        border: 1px solid rgba(239, 68, 68, 0.3) !important;
    }
    
    /* Style the sidebar labels */
    .sidebar-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: var(--text-color);
        opacity: 0.8;
        display: block;
        margin-top: 14px;
        margin-bottom: 6px;
        letter-spacing: 0.025em;
    }
    
    /* Buttons Custom Styling matching primary theme color */
    .stButton>button {
        background: linear-gradient(135deg, #3B82F6 0%, #1D4ED8 100%) !important;
        border-radius: 8px !important;
        border: none !important;
        padding: 10px 20px !important;
        box-shadow: 0 4px 10px rgba(59, 130, 246, 0.15) !important;
        transition: all 0.2s ease !important;
        width: 100%;
    }
    
    .stButton>button, .stButton>button p, .stButton>button span, .stButton>button label {
        color: white !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
    
    .stButton>button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 15px rgba(59, 130, 246, 0.3) !important;
        opacity: 0.95;
    }
    
    .stButton>button:active {
        transform: translateY(1px) !important;
    }

    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: var(--background-color);
    }
    ::-webkit-scrollbar-thumb {
        background: var(--secondary-background-color);
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: rgba(128, 128, 128, 0.3);
    }

    /* Loading Card Styles */
    .loading-container {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.15);
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 25px;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05);
    }
    .loading-header {
        display: flex;
        align-items: center;
        gap: 12px;
        font-size: 1.25rem;
        font-weight: 700;
        color: var(--text-color);
        margin-bottom: 20px;
        border-bottom: 1px solid rgba(128, 128, 128, 0.15);
        padding-bottom: 12px;
    }
    .loading-icon {
        color: var(--primary-color);
    }
    .loading-steps {
        display: flex;
        flex-direction: column;
        gap: 16px;
    }
    .loading-step {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 12px 16px;
        border-radius: 8px;
        background-color: rgba(128, 128, 128, 0.02);
        border: 1px solid transparent;
        transition: all 0.3s ease;
        color: var(--text-color);
    }
    .loading-step.active {
        background-color: rgba(59, 130, 246, 0.08);
        border-color: rgba(59, 130, 246, 0.3);
        color: #3B82F6 !important;
    }
    .loading-step.completed {
        background-color: rgba(16, 185, 129, 0.08);
        border-color: rgba(16, 185, 129, 0.3);
        color: #10B981 !important;
    }
    .loading-step.failed {
        background-color: rgba(239, 68, 68, 0.08);
        border-color: rgba(239, 68, 68, 0.3);
        color: #EF4444 !important;
    }
    .loading-step.pending {
        opacity: 0.5;
    }
    .step-icon {
        font-size: 1.1rem;
        width: 24px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Helper function for premium step-by-step loading state
def update_loading_state(placeholder, step1_status, step2_status, step3_status):
    # status can be: "pending", "active", "completed", "failed"
    def get_step_html(title, icon_class, status):
        if status == "active":
            status_text = "Processing..."
            class_name = "loading-step active"
            status_icon = '<i class="fa-solid fa-spinner fa-spin" style="margin-left:auto; color:#60A5FA;"></i>'
        elif status == "completed":
            status_text = "Done"
            class_name = "loading-step completed"
            status_icon = '<i class="fa-solid fa-circle-check" style="margin-left:auto; color:#34D399;"></i>'
        elif status == "failed":
            status_text = "Failed"
            class_name = "loading-step failed"
            status_icon = '<i class="fa-solid fa-circle-xmark" style="margin-left:auto; color:#F87171;"></i>'
        else:
            status_text = "Waiting"
            class_name = "loading-step pending"
            status_icon = '<span style="margin-left:auto; color:#4B5563; font-size:0.75rem; font-weight:600;">PENDING</span>'
            
        return f'<div class="{class_name}"><i class="fa-solid {icon_class} step-icon"></i><span>{title}</span>{status_icon}</div>'

    html = (
        f'<div class="loading-container">'
        f'<div class="loading-header">'
        f'<i class="fa-solid fa-circle-notch fa-spin loading-icon" style="color: #8B5CF6;"></i>'
        f'<span>Performing Speech & Concept Analysis</span>'
        f'</div>'
        f'<div class="loading-steps">'
        f'{get_step_html("Analyzing Voice Quality & Fluency", "fa-waveform-lines", step1_status)}'
        f'{get_step_html("Transcribing Speech to Text", "fa-quote-left", step2_status)}'
        f'{get_step_html("Evaluating Conceptual Understanding", "fa-brain", step3_status)}'
        f'</div>'
        f'</div>'
    )
    placeholder.markdown(html, unsafe_allow_html=True)

# 3. Sidebar Configuration
with st.sidebar:
    st.image("https://img.icons8.com/isometric-line/100/microphone.png", width=64)
    st.markdown("<h2><i class='fa-solid fa-sliders'></i> VBCUA Control Centre</h2>", unsafe_allow_html=True)
    st.write("---")
    
    # API Credentials Section
    st.markdown("<h4><i class='fa-solid fa-key'></i> API Credentials</h4>", unsafe_allow_html=True)
    
    # Read default API keys from environment
    default_groq = os.getenv("GROQ_API_KEY", "")
    default_openrouter = os.getenv("OPENROUTER_API_KEY", "")
    
    st.markdown("<label class='sidebar-label'><i class='fa-solid fa-lock'></i> Groq API Key</label>", unsafe_allow_html=True)
    groq_api_key = st.text_input(
        "Groq API Key",
        value=default_groq,
        type="password",
        label_visibility="collapsed",
        help="Used for Whisper Speech-to-Text translation. Get a free key at console.groq.com."
    )
    
    st.markdown("<label class='sidebar-label'><i class='fa-solid fa-lock'></i> OpenRouter API Key</label>", unsafe_allow_html=True)
    openrouter_api_key = st.text_input(
        "OpenRouter API Key",
        value=default_openrouter,
        type="password",
        label_visibility="collapsed",
        help="Used to access free LLMs for grading. Get a free key at openrouter.ai."
    )
    
    # Model Selection
    default_model = os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-120b:free")
    model_options = [
        "openai/gpt-oss-120b:free",
        "meta-llama/llama-3.3-70b-instruct:free",
        "google/gemma-4-31b-it:free",
        "meta-llama/llama-3.2-3b-instruct:free"
    ]
    if default_model not in model_options:
        model_options.insert(0, default_model)
        
    if "selected_model" not in st.session_state:
        st.session_state["selected_model"] = default_model
        
    try:
        model_index = model_options.index(st.session_state["selected_model"])
    except ValueError:
        model_index = 0
    
    st.markdown("<label class='sidebar-label'><i class='fa-solid fa-brain'></i> LLM Evaluator Model</label>", unsafe_allow_html=True)
    model_name = st.selectbox(
        "LLM Evaluator Model",
        options=model_options,
        index=model_index,
        key="selected_model",
        label_visibility="collapsed",
        help="Choose a free model hosted on OpenRouter to perform the concept evaluation."
    )
    
    st.write("---")
    
    # Concept Management
    st.markdown("<h4><i class='fa-solid fa-book'></i> Concept Database</h4>", unsafe_allow_html=True)
    
    concepts_dict = get_all_concepts()
    
    st.markdown("<label class='sidebar-label'><i class='fa-solid fa-list-check'></i> Target Concept</label>", unsafe_allow_html=True)
    selected_concept_key = st.selectbox(
        "Select Concept to Evaluate",
        options=list(concepts_dict.keys()),
        format_func=lambda x: concepts_dict[x],
        label_visibility="collapsed"
    )
    
    # Fetch details for the selected concept
    concept_details = get_concept_details(selected_concept_key)
    
    st.write("---")
    
    # Create New Concept Module
    with st.expander("Add Custom Concept"):
        st.markdown("<h5><i class='fa-solid fa-circle-plus'></i> Register New Concept</h5>", unsafe_allow_html=True)
        
        concept_input_method = st.radio(
            "Registration Method",
            options=["Generate with AI", "Enter Manually"],
            horizontal=True
        )
        
        if concept_input_method == "Generate with AI":
            ai_concept_name = st.text_input("Topic Name (e.g. Docker, Kubernetes)")
            if st.button("Generate Concept with AI"):
                if not groq_api_key:
                    st.warning("Please provide your Groq API Key in the sidebar first.")
                elif not ai_concept_name.strip():
                    st.warning("Please enter a topic name.")
                else:
                    with st.spinner("Generating reference and key points using Groq..."):
                        try:
                            generated = generate_concept_groq(ai_concept_name, groq_api_key)
                            success = add_new_concept(
                                generated["concept_name"], 
                                generated["reference_text"], 
                                generated["key_points"]
                            )
                            if success:
                                st.success(f"Successfully generated and added '{generated['concept_name']}'!")
                                st.rerun()
                            else:
                                st.error("Failed to save generated concept to database.")
                        except Exception as e:
                            st.error(f"Failed to generate concept: {str(e)}")
        else:
            new_name = st.text_input("Concept Name (e.g. REST API)")
            new_ref = st.text_area("Reference Explanation", help="A detailed explanation explaining the concept fully.")
            new_points_str = st.text_area("Key Points (one per line)", help="Important terms/phrases the speaker must mention.")
            
            if st.button("Save Concept"):
                if new_name and new_ref and new_points_str:
                    new_points_list = new_points_str.split("\n")
                    success = add_new_concept(new_name, new_ref, new_points_list)
                    if success:
                        st.success("Concept added successfully! Refreshing database...")
                        st.rerun()
                    else:
                        st.error("Failed to save concept.")
                else:
                    st.warning("All fields are required.")

# 4. Main Panel
st.markdown("<h1><i class='fa-solid fa-microphone'></i> Voice-Based Concept Understanding Analyser</h1>", unsafe_allow_html=True)
st.write("This professional analytics platform evaluates how effectively technical topics are explained verbally. Upload an audio explanation below for a complete semantic and acoustic audit.")

# Display Concept Summary
if concept_details:
    st.markdown(f"""
    <div class="metric-card" style="border-left: 4px solid #3B82F6; margin-bottom: 25px;">
        <h3 style="margin-top:0;">Target Concept: {concept_details['concept_name']}</h3>
        <p><b>Expected Reference Details:</b></p>
        <p style="font-size:0.95rem; line-height:1.5; color:var(--text-color); opacity:0.9;">{concept_details['reference_text']}</p>
        <p style="margin-bottom:0;"><b>Required Points to Cover:</b></p>
        <ul style="margin-top:5px; font-size:0.9rem; color:var(--text-color); opacity:0.75;">
            {"".join(f"<li>{point}</li>" for point in concept_details['key_points'])}
        </ul>
    </div>
    """, unsafe_allow_html=True)

# Audio Input Options (Record vs Upload)
st.markdown("<h3><i class='fa-solid fa-microphone-lines'></i> Provide Your Explanation</h3>", unsafe_allow_html=True)

# Select input mode
input_mode = st.radio(
    "Choose your input method:",
    options=["Record Voice Live", "Upload Audio File"],
    horizontal=True
)

audio_file = None

if input_mode == "Record Voice Live":
    st.info("Tip: Try to explain the concept in 3 to 5 minutes. The system restricts processing to a maximum of 5 minutes.")
    audio_file = st.audio_input("Click the microphone to start recording your explanation:")
else:
    audio_file = st.file_uploader(
        "Choose a voice recording (WAV, MP3, M4A, or AAC)",
        type=["wav", "mp3", "m4a", "aac"],
        help="Record your voice explaining the concept above on your device and upload the file."
    )

if audio_file is not None:
    st.audio(audio_file)
    
    # Check if keys are filled
    api_ready = True
    if not groq_api_key:
        st.warning("Please provide a Groq API Key in the sidebar to perform speech transcription.")
        api_ready = False
    if not openrouter_api_key:
        st.warning("Please provide an OpenRouter API Key in the sidebar to perform AI grading.")
        api_ready = False
        
    if api_ready:
        if st.button("Analyze Speech & Comprehension"):
            loading_ph = st.empty()
            try:
                # Save uploaded file to a temporary file locally so librosa/ffmpeg can load it
                suffix = ".wav"
                if hasattr(audio_file, "name") and audio_file.name:
                    suffix = f".{audio_file.name.split('.')[-1]}"
                    
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_audio:
                    temp_audio.write(audio_file.read())
                    temp_audio_path = temp_audio.name
                
                # 1. Acoustic analysis
                update_loading_state(loading_ph, "active", "pending", "pending")
                audio_metrics = extract_audio_features(temp_audio_path)
                
                # Check for acoustic processing errors
                if "error" in audio_metrics:
                    update_loading_state(loading_ph, "failed", "pending", "pending")
                    st.error(f"Error processing audio signal: {audio_metrics['error']}")
                    os.unlink(temp_audio_path)
                    st.stop()
                    
                # Enforce duration limit (max 5 minutes / 300 seconds, min 5 seconds)
                duration = audio_metrics.get("duration", 0.0)
                if duration > 300.0:
                    update_loading_state(loading_ph, "failed", "pending", "pending")
                    st.error(f"⚠️ Your recording is too long ({duration:.1f} seconds). Please limit your explanation to 5 minutes (300 seconds).")
                    os.unlink(temp_audio_path)
                    st.stop()
                elif duration < 5.0:
                    update_loading_state(loading_ph, "failed", "pending", "pending")
                    st.error(f"⚠️ Your recording is too short ({duration:.1f} seconds). Please provide a more detailed explanation of at least 5 seconds.")
                    os.unlink(temp_audio_path)
                    st.stop()
                
                # 2. Speech-to-Text Transcription via Groq
                update_loading_state(loading_ph, "completed", "active", "pending")
                transcription_results = transcribe_audio_groq(temp_audio_path, groq_api_key)
                transcript_text = transcription_results["text"]
                
                if not transcript_text.strip():
                    update_loading_state(loading_ph, "completed", "failed", "pending")
                    st.warning("We couldn't hear any words. Please make sure the audio file contains spoken speech.")
                    os.unlink(temp_audio_path)
                    st.stop()
                    
                # 3. Semantic Grading via OpenRouter/Groq fallback
                update_loading_state(loading_ph, "completed", "completed", "active")
                semantic_results = evaluate_concepts_openrouter(
                    user_transcript=transcript_text,
                    reference_text=concept_details["reference_text"],
                    key_points=concept_details["key_points"],
                    api_key=openrouter_api_key,
                    model_name=model_name,
                    groq_api_key=groq_api_key
                )
                
                # 4. Score Calculation & Waveform Generation
                waveform_img_path = save_waveform(temp_audio_path)
                report_data = compute_overall_score(semantic_results, audio_metrics, transcript_text)
                report_data["transcript"] = transcript_text
                report_data["waveform_img"] = waveform_img_path
                
                # Store report details in session state
                st.session_state["evaluation_results"] = report_data
                st.session_state["concept_evaluated"] = concept_details["concept_name"]
                
                # Show completion state
                update_loading_state(loading_ph, "completed", "completed", "completed")
                import time
                time.sleep(0.8)
                loading_ph.empty()
                
                # Clean up temporary file
                os.unlink(temp_audio_path)
                st.success("Analysis complete!")
                st.rerun()
                
            except Exception as e:
                loading_ph.empty()
                st.error(f"An unexpected error occurred during analysis: {str(e)}")
                if 'temp_audio_path' in locals() and os.path.exists(temp_audio_path):
                    os.unlink(temp_audio_path)

# 5. Display Assessment Dashboard
if "evaluation_results" in st.session_state:
    results = st.session_state["evaluation_results"]
    concept_name = st.session_state["concept_evaluated"]
    
    st.write("---")
    st.markdown("<h2><i class='fa-solid fa-chart-line'></i> Speech Performance Dashboard</h2>", unsafe_allow_html=True)
    
    # Classification banner
    banner_class = "status-banner status-strong" if results["status"] == "Strong" else (
        "status-banner status-moderate" if results["status"] == "Moderate" else "status-banner status-poor"
    )
    
    st.markdown(f"""
    <div class="{banner_class}">
        Evaluation Rank: {results['classification']} (Overall Grade: {results['overall_score']}%)
    </div>
    """, unsafe_allow_html=True)
    
    # Score Cards
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Overall Score</div>
            <div class="metric-value">{results['overall_score']}%</div>
            <div class="metric-desc">Weighted average of technical coverage and speech fluency.</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Comprehension (70%)</div>
            <div class="metric-value">{results['comprehension_score']}%</div>
            <div class="metric-desc">Measures semantic alignment with target explanation concepts.</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Fluency & Pace (30%)</div>
            <div class="metric-value">{results['fluency_score']}%</div>
            <div class="metric-desc">Calculated from pause ratio, speed (WPM), and filler word counts.</div>
        </div>
        """, unsafe_allow_html=True)
        
    # Tabbed Dashboard Sections
    tab1, tab2, tab3 = st.tabs(["Semantic Analysis", "Fluency & Acoustics", "Transcript & PDF"])
    
    with tab1:
        st.subheader("Conceptual Coverage Checklist")
        
        covered_points = results["evaluation"]["covered_points"]
        missing_points = results["evaluation"]["missing_points"]
        
        # Display Checklist in two clean columns
        left_col, right_col = st.columns(2)
        
        with left_col:
            st.markdown("##### Successfully Covered")
            if covered_points:
                for pt in covered_points:
                    st.write(f"[✓] {pt}")
            else:
                st.write("*None of the key points were fully covered.*")
                
        with right_col:
            st.markdown("##### Missing or Weak")
            if missing_points:
                for pt in missing_points:
                    st.write(f"[✗] {pt}")
            else:
                st.write("*Excellent! No missing key concepts.*")
                
        st.write("---")
        st.subheader("Evaluator Semantic Feedback")
        st.info(results["evaluation"]["semantic_feedback"])
        
    with tab2:
        st.subheader("Speech Diagnostics Summary")
        
        # Audio metrics layout
        diag_col1, diag_col2, diag_col3 = st.columns(3)
        metrics = results["metrics"]
        
        with diag_col1:
            st.metric("Total Duration", f"{metrics['duration_seconds']}s")
            st.metric("Words Count", f"{metrics['words_count']} words")
            
        with diag_col2:
            st.metric("Speaking Speed", f"{metrics['words_per_minute']} WPM", 
                      help="Ideal conversational pace is between 110 and 150 WPM.")
            st.metric("Pause Ratio", f"{metrics['pause_ratio']*100:.1f}%",
                      help="Percent of audio spent in silences > 0.5s. Ideal is 10% - 25%.")
            
        with diag_col3:
            st.metric("Filler Words Count", f"{metrics['filler_words_count']}",
                      help="Count of words like 'um', 'like', 'uh', 'so' in speech.")
            st.metric("Speech Volume Mean", f"{metrics['rms_energy_mean']}",
                      help="Normalized RMS energy indicating average loudness levels.")
            
        st.write("---")
        st.subheader("Improvement Recommendations")
        for tip in results["delivery_tips"]:
            st.write(f"• {tip}")
            
        # Waveform Visualization
        waveform_img = results.get("waveform_img")
        if waveform_img and os.path.exists(waveform_img):
            st.write("---")
            st.subheader("Speech Waveform Visualisation")
            st.image(waveform_img, use_column_width=True)
            
    with tab3:
        st.subheader("Highlighted Explanation Transcript")
        st.write("Filler words (e.g. 'um', 'uh', 'like', 'so', 'actually', 'basically') are highlighted below:")
        
        # Highlight filler words in the transcript using HTML rendering
        raw_text = results["transcript"]
        
        # We replace standalone filler words with highlighted HTML spans
        highlighted_text = raw_text
        for pattern in FILLER_WORDS:
            # We compile regex case-insensitively and wrap with span
            clean_word = pattern.replace(r"\b", "")
            # Find all matches (preserving case) and replace
            matches = re.findall(pattern, highlighted_text, re.IGNORECASE)
            # Remove duplicates to avoid double replacing
            for match in set(matches):
                highlighted_text = re.sub(
                    r'\b' + match + r'\b',
                    f'<span class="filler-highlight">{match}</span>',
                    highlighted_text
                )
                
        st.markdown(f'<div style="background-color:var(--secondary-background-color); border:1px solid rgba(128,128,128,0.15); padding:15px; border-radius:6px; line-height:1.6; font-size:1.05rem; color:var(--text-color);">{highlighted_text}</div>', unsafe_allow_html=True)
        
        # PDF Generation
        st.write("---")
        st.subheader("Generate & Download Report")
        st.write("Export a clean, professional, print-friendly PDF of this transcript and evaluation score.")
        
        # Generate the PDF dynamically in memory
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as pdf_temp:
            pdf_path = pdf_temp.name
            
        try:
            generate_pdf_report(results, pdf_path, concept_name)
            
            with open(pdf_path, "rb") as f:
                pdf_data = f.read()
                
            st.download_button(
                label="Download PDF Evaluation Report",
                data=pdf_data,
                file_name=f"VBCUA_{concept_name.replace(' ', '_')}_Report.pdf",
                mime="application/pdf"
            )
            
            # Clean up
            os.unlink(pdf_path)
            
        except Exception as e:
            st.error(f"Failed to generate PDF download: {str(e)}")
            if os.path.exists(pdf_path):
                os.unlink(pdf_path)
