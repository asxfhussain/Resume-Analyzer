import streamlit as st
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

st.markdown("<div style='padding-top: 1rem;'></div>", unsafe_allow_html=True)

st.set_page_config(page_title="Resume Analyzer", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #08080f; color: #e2e2ee; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2.5rem 5rem; max-width: 1200px; }

.hero { text-align: center; padding: 4rem 0 2.5rem; }
.hero h1 {
    font-size: 3.2rem; font-weight: 800;
   color: #ffffff;
    letter-spacing: -1.5px; margin-bottom: 0.6rem;
}
.hero p { color: #52526e; font-size: 1.05rem; font-weight: 400; }

.divider { border: none; border-top: 1px solid #16162a; margin: 2rem 0; }

.section-label {
    font-size: 10.5px; font-weight: 700; letter-spacing: 2.5px;
    text-transform: uppercase; color: #3d3d5c; margin-bottom: 0.75rem;
}

[data-testid="stFileUploader"] {
    background: #0f0f1a; border: 1.5px dashed #252540;
    border-radius: 14px; padding: 0.5rem;
    transition: border-color 0.2s;
}
[data-testid="stFileUploader"]:hover { border-color: #7c3aed; }

textarea {
    background: #0f0f1a !important; border: 1.5px solid #1e1e35 !important;
    border-radius: 14px !important; color: #e2e2ee !important;
    font-family: 'Inter', sans-serif !important; font-size: 14px !important;
    line-height: 1.6 !important; resize: none !important;
    transition: border-color 0.2s !important;
}
textarea:focus { border-color: #7c3aed !important; box-shadow: 0 0 0 3px rgba(124,58,237,0.12) !important; }

.stTextArea div[data-testid="InputInstructions"] { display: none; }

.stButton > button {
    background: linear-gradient(135deg, #6d28d9, #a78bfa);
    color: white; border: none; border-radius: 12px;
    padding: 0.75rem 2rem; font-size: 15px; font-weight: 600;
    font-family: 'Inter', sans-serif; width: 100%;
    transition: transform 0.15s, opacity 0.15s; letter-spacing: 0.3px;
}
.stButton > button:hover { opacity: 0.88; transform: translateY(-1px); }
.stButton > button:active { transform: translateY(0); }

.score-card {
    background: #0f0f1a; border: 1px solid #1a1a30;
    border-radius: 20px; padding: 2.5rem 2rem;
    text-align: center; height: 100%;
}
.score-number {
    font-size: 5rem; font-weight: 800;
    letter-spacing: -3px; line-height: 1;
}
.progress-track {
    background: #1a1a30; border-radius: 99px;
    height: 5px; width: 75%; margin: 1.5rem auto 1rem;
}
.progress-fill { height: 100%; border-radius: 99px; }
.verdict { font-size: 0.95rem; font-weight: 600; margin-bottom: 0.3rem; }
.verdict-sub { font-size: 0.8rem; color: #52526e; }

.kw-card {
    background: #0f0f1a; border: 1px solid #1a1a30;
    border-radius: 20px; padding: 2rem;
}
.kw-caption { font-size: 13px; color: #52526e; margin-bottom: 1.2rem; line-height: 1.5; }
.kw-grid { display: flex; flex-wrap: wrap; gap: 8px; }
.kw-pill {
    background: #130d2a; border: 1px solid #2d1f5e;
    color: #a78bfa; padding: 5px 14px; border-radius: 99px;
    font-size: 12.5px; font-weight: 500; letter-spacing: 0.2px;
}

[data-testid="stExpander"] {
    background: #0f0f1a !important; border: 1px solid #1a1a30 !important;
    border-radius: 14px !important; margin-top: 1rem;
}
</style>
""", unsafe_allow_html=True)

# HERO
st.markdown("""
<div class="hero">
    <h1>Resume Analyzer</h1>
    <p>See how well your resume matches any job description in seconds.</p>
</div>
<hr class="divider">
""", unsafe_allow_html=True)

# INPUTS
col1, col2 = st.columns([1, 1.2], gap="large")
with col1:
    st.markdown('<div class="section-label">Resume</div>', unsafe_allow_html=True)
    resume_file = st.file_uploader("", type=["pdf"], label_visibility="collapsed")
with col2:
    st.markdown('<div class="section-label">Job Description</div>', unsafe_allow_html=True)
    job_description = st.text_area("", height=175, placeholder="Paste the job description here...", label_visibility="collapsed")

st.markdown("<br>", unsafe_allow_html=True)
_, btn_col, _ = st.columns([2.5, 1, 2.5])
with btn_col:
    analyze = st.button("Analyze →")

# FUNCTIONS
def extract_text(file):
    reader = PdfReader(file)
    return " ".join(page.extract_text() or "" for page in reader.pages)

def match_score(r, j):
    vec = TfidfVectorizer(stop_words='english')
    v = vec.fit_transform([r, j])
    return round(cosine_similarity(v[0], v[1])[0][0] * 100, 2)

def missing_keywords(r, j):
    jd = set(re.findall(r'\b[a-zA-Z]{4,}\b', j.lower()))
    rv = set(re.findall(r'\b[a-zA-Z]{4,}\b', r.lower()))
    stop = {'with','that','this','will','have','from','they','been','your',
            'their','what','when','team','work','able','also','should','must',
            'both','some','more','such','into','over','each','just','than'}
    return sorted(jd - rv - stop)[:24]

# RESULTS
if analyze:
    if not resume_file:
        st.warning("Please upload your resume PDF.")
    elif not job_description.strip():
        st.warning("Please paste a job description.")
    else:
        with st.spinner("Analyzing..."):
            resume_text = extract_text(resume_file)
            score = match_score(resume_text, job_description)
            missing = missing_keywords(resume_text, job_description)

        st.markdown('<hr class="divider">', unsafe_allow_html=True)

        if score >= 60:
            color, verdict, sub = "#34d399", "Strong Match", "Your resume aligns well with this role."
        elif score >= 35:
            color, verdict, sub = "#fbbf24", "Moderate Match", "Consider adding more relevant keywords."
        else:
            color, verdict, sub = "#f87171", "Low Match", "Your resume needs tailoring for this role."

        r1, r2 = st.columns([1, 1.6], gap="large")

        with r1:
            st.markdown(f"""
            <div class="score-card">
                <div class="section-label">Match Score</div>
                <div class="score-number" style="color:{color};">{score}%</div>
                <div class="progress-track">
                    <div class="progress-fill" style="width:{min(score,100)}%; background:{color};"></div>
                </div>
                <div class="verdict" style="color:{color};">{verdict}</div>
                <div class="verdict-sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

        with r2:
            st.markdown('<div class="section-label">Missing Keywords</div>', unsafe_allow_html=True)
            pills = "".join(f'<span class="kw-pill">{w}</span>' for w in missing)
            st.markdown(f"""
            <div class="kw-card">
                <div class="kw-caption">These words appear in the job description but not in your resume.<br>Add the relevant ones to improve your score.</div>
                <div class="kw-grid">{pills}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<hr class="divider">', unsafe_allow_html=True)
        with st.expander("View extracted resume text"):
            st.text(resume_text[:2000])