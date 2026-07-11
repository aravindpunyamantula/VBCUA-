import streamlit as st

def inject_seo_meta(
    title: str = "Voice-Based Concept Understanding Analyser",
    description: str = "Assess conceptual technical understanding and oral speech fluency using advanced AI voice and text analytics.",
    keywords: str = "voice concept analysis, speech evaluation, AI oral examiner, speech fluency coach, Whisper transcription, technical education",
    author: str = "Voice-Based Concept Understanding Analyser Team"
):
    """
    Sets the Streamlit page configurations and injects meta tags, OpenGraph tags,
    and structured JSON-LD data for search engine optimization.
    """
    # 1. Standard Page Configuration
    # Page config must be the very first Streamlit command called in app.py.
    # We call it here for modularity.
    try:
        st.set_page_config(
            page_title=title,
            page_icon="🎙️",
            layout="wide",
            initial_sidebar_state="expanded"
        )
    except st.errors.StreamlitAPIException:
        # If already set by streamlit main, we ignore
        pass

    # 2. Inject Meta Tags (Parsed by modern Search Engine crawlers)
    meta_html = f"""
    <!-- HTML Meta Tags -->
    <meta name="description" content="{description}">
    <meta name="keywords" content="{keywords}">
    <meta name="author" content="{author}">
    <meta name="robots" content="index, follow">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">

    <!-- Open Graph / Facebook -->
    <meta property="og:type" content="website">
    <meta property="og:title" content="{title}">
    <meta property="og:description" content="{description}">
    <meta property="og:site_name" content="VBCUA Platform">

    <!-- Twitter -->
    <meta property="twitter:card" content="summary_large_image">
    <meta property="twitter:title" content="{title}">
    <meta property="twitter:description" content="{description}">
    
    <!-- Structured Schema.org JSON-LD Metadata -->
    <script type="application/ld+json">
    {{
      "@context": "https://schema.org",
      "@type": "SoftwareApplication",
      "name": "Voice-Based Concept Understanding Analyser (VBCUA)",
      "operatingSystem": "All",
      "applicationCategory": "EducationalApplication",
      "description": "{description}",
      "features": [
        "Speech-to-Text Transcription",
        "Semantic Conceptual Assessment",
        "Acoustic Speech Fluency analysis (Librosa)",
        "Filler Word Detection",
        "Downloadable PDF Performance Reports"
      ],
      "offers": {{
        "@type": "Offer",
        "price": "0.00",
        "priceCurrency": "USD"
      }}
    }}
    </script>
    """
    st.markdown(meta_html, unsafe_allow_html=True)
