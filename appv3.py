import streamlit as st
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

st.set_page_config(page_title="Resume Analyzer", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0a0a0f;
    color: #e8e8f0;
}

/* Hide streamlit branding */
#MainMenu, footer, header { visibility: hidden; }

.block-container {
    padding: 3rem 4rem;
    max-width: 1100px;
}

/* Hero */
.hero {
    text-align: center;
    padding: 3rem 0 2rem;
}
.hero h1 {
    font-size: 3rem;
    font-weight: 700;
    background: linear-gradient(135deg, #ffffff 0%, #a78bfa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
    letter-spacing: -1px;
}
.hero p {
    color: #6b7280;
    font-size: 1.1rem;
    font-weight: 300;
}

/* Cards */
.card {
    background: #111118;
    border: 1px solid #1f1f2e;
    border-radius: 16px;
    padding: 1.8rem;
    margin-bottom: 1.5rem;
}

/* Score ring area */
.score-wrapper {
    background: #111118;
    border: 1px solid #1f1f2e;
    border-radius: 20px;
    padding: 3rem 2rem;
    text-align: center;
    margin-bottom: 1.5rem;
}
.score-number {
    font-size: 5.5rem;
    font-weight: 800;
    line-height: 1;
    letter-spacing: -3px;
}
.score-label {
    font-size: 0.95rem;
    font-weight: 400;
    margin-top: 0.75rem;
    color: #9ca3af;
}

/* Progress bar */
.progress-track {
    background: #1f1f2e;
    border-radius: 99px;
    height: 6px;
    width: 100%;
    margin: 1.5rem auto;
    max-width: 320px;
    overflow: hidden;
}
.progress-fill {
    height: 100%;
    border-radius: 99px;
    transition: width 0.6s ease;
}

/* Keywords */
.kw-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 1rem;
}
.kw-pill {
    background: #1a1a2e;
    border: 1px solid #2d2d4e;
    color: #a78bfa;
    padding: 6px 14px;
    border-radius: 99px;
    font-size: 13px;
    font-family: 'Inter', monospace;
    font-weight: 500;
    letter-spacing: 0.3px;
}

/* Section label */
.section-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #4b5563;
    margin-bottom: 1rem;
}

/* Divider */
.custom-divider {
    border: none;
    border-top: 1px solid #1f1f2e;
    margin: 2rem 0;
}

/* Upload area override */
[data-testid="stFileUploader"] {
    background: #111118;
    border: 1.5px dashed #2d2d4e;
    border-radius: 12px;
    padding: 1rem;
}
[data-testid="stFileUploader"]:hover {
    border-color: #a78bfa;
}

textarea {
    background: #111118 !important;
    border: 1.5px solid #1f1f2e !important;
    border-radius: 12px !important;
    color: #e8e8f0 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 14px !important;
}
textarea:focus {
    border-color: #a78bfa !important;
    box-shadow: 0 0 0 3px rgba(167,139,250,0.1) !important;
}

/* Analyze button */
.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #a78bfa);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.7rem 2.5rem;
    font-size: 15px;
    font-weight: 600;
    font-family: 'Inter', sans-serif;
    cursor: pointer;
    width: 100%;
    transition: opacity 0.2s;
}
.stButton > button:hover {
    opacity: 0.85;
}

/* Expander */
[data-testid="stExpander"] {
    background: #111118;
    border: 1px solid #1f1f2e;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ── HERO ──
st.markdown("""
<div class="hero">
    <h1>Resume Analyzer</h1>
    <p>Find out how well your resume matches any job description — instantly.</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

# ── INPUTS ──
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown('<div class="section-label">Your Resume</div>', unsafe_allow_html=True)
    resume_file = st.file_uploader("", type=["pdf"], label_visibility="collapsed")

with col2:
    st.markdown('<div class="section-label">Job Description</div>', unsafe_allow_html=True)
    job_description = st.text_area("", height=180, placeholder="Paste the job description here...", label_visibility="collapsed")

st.markdown("<br>", unsafe_allow_html=True)
_, btn_col, _ = st.columns([2, 1, 2])
with btn_col:
    analyze = st.button("Analyze →")

# ── FUNCTIONS ──
def extract_text_from_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def get_match_score(resume_text, jd_text):
    vectorizer = TfidfVectorizer(stop_words='english')
    vectors = vectorizer.fit_transform([resume_text, jd_text])
    score = cosine_similarity(vectors[0], vectors[1])[0][0]
    return round(score * 100, 2)

def get_missing_keywords(resume_text, jd_text):
    jd_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', jd_text.lower()))
    resume_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', resume_text.lower()))
    stopwords = {'with', 'that', 'this', 'will', 'have', 'from', 'they', 'been', 'your',
                 'their', 'what', 'when', 'team', 'work', 'able', 'also', 'should', 'must'}
    missing = jd_words - resume_words - stopwords
    return sorted(missing)[:24]

# ── RESULTS ──
if analyze:
    if not resume_file:
        st.warning("Please upload your resume.")
    elif not job_description.strip():
        st.warning("Please paste a job description.")
    else:
        resume_text = extract_text_from_pdf(resume_file)
        score = get_match_score(resume_text, job_description)
        missing = get_missing_keywords(resume_text, job_description)

        st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

        r1, r2 = st.columns([1, 1.6], gap="large")

        with r1:
            if score >= 60:
                score_color = "#34d399"
                verdict = "Strong Match"
                verdict_color = "#34d399"
            elif score >= 35:
                score_color = "#fbbf24"
                verdict = "Moderate Match"
                verdict_color = "#fbbf24"
            else:
                score_color = "#f87171"
                verdict = "Low Match"
                verdict_color = "#f87171"

            bar_width = min(score, 100)

            st.markdown(f"""
            <div class="score-wrapper">
                <div class="section-label">Match Score</div>
                <div class="score-number" style="color:{score_color};">{score}%</div>
                <div class="progress-track">
                    <div class="progress-fill" style="width:{bar_width}%; background:{score_color};"></div>
                </div>
                <div style="font-size:1rem; font-weight:600; color:{verdict_color};">{verdict}</div>
                <div class="score-label">based on keyword & content similarity</div>
            </div>
            """, unsafe_allow_html=True)

        with r2:
            st.markdown('<div class="section-label">Missing Keywords</div>', unsafe_allow_html=True)
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.caption("These words appear in the job description but not in your resume. Add the relevant ones.")
            pills = "".join([f'<span class="kw-pill">{w}</span>' for w in missing])
            st.markdown(f'<div class="kw-grid">{pills}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

        with st.expander("View extracted resume text"):
            st.text(resume_text[:2000])