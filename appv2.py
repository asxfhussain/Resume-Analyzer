import streamlit as st
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

st.set_page_config(page_title="Resume Analyzer", layout="centered")

st.markdown("""
    <style>
    .main { padding: 2rem; }
    .score-box { 
        text-align: center; 
        padding: 2rem; 
        border-radius: 12px; 
        margin: 1rem 0;
    }
    .keyword-pill {
        display: inline-block;
        background: #1e3a5f;
        color: #7eb8f7;
        padding: 4px 12px;
        border-radius: 20px;
        margin: 4px;
        font-size: 13px;
        font-family: monospace;
    }
    .section-title {
        font-size: 18px;
        font-weight: 600;
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

st.title("📄 Resume Analyzer")
st.caption("Upload your resume and paste a job description to see how well you match.")

st.divider()

col1, col2 = st.columns(2)
with col1:
    resume_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
with col2:
    job_description = st.text_area("Paste Job Description", height=200)

def extract_text_from_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def get_match_score(resume_text, jd_text):
    vectorizer = TfidfVectorizer(stop_words='english')
    vectors = vectorizer.fit_transform([resume_text, jd_text])
    score = cosine_similarity(vectors[0], vectors[1])[0][0]
    return round(score * 100, 2)

def get_missing_keywords(resume_text, jd_text):
    jd_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', jd_text.lower()))
    resume_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', resume_text.lower()))
    stopwords = {'with', 'that', 'this', 'will', 'have', 'from', 'they', 'been', 'your', 'their', 'what', 'when', 'team', 'work', 'able'}
    missing = jd_words - resume_words - stopwords
    return sorted(missing)[:20]

if resume_file and job_description:
    resume_text = extract_text_from_pdf(resume_file)
    score = get_match_score(resume_text, job_description)
    missing = get_missing_keywords(resume_text, job_description)

    st.divider()

    # score display
    if score >= 60:
        color = "#1a4731"
        emoji = "🟢"
        message = "Strong match — your resume aligns well with this role."
    elif score >= 35:
        color = "#4a3000"
        emoji = "🟡"
        message = "Moderate match — consider adding more relevant keywords."
    else:
        color = "#4a1010"
        emoji = "🔴"
        message = "Low match — your resume needs tailoring for this role."

    st.markdown(f"""
        <div style="background:{color}; padding: 2rem; border-radius: 12px; text-align:center;">
            <div style="font-size: 48px; font-weight: 800; color: white;">{score}%</div>
            <div style="font-size: 16px; color: #ccc; margin-top: 8px;">{emoji} {message}</div>
        </div>
    """, unsafe_allow_html=True)

    st.divider()

    # missing keywords
    st.markdown('<div class="section-title">🔍 Keywords Missing from Your Resume</div>', unsafe_allow_html=True)
    st.caption("Add these to your resume where relevant to improve your match score.")
    
    pills_html = "".join([f'<span class="keyword-pill">{w}</span>' for w in missing])
    st.markdown(f'<div style="margin-top:10px">{pills_html}</div>', unsafe_allow_html=True)

    st.divider()

    # resume text preview
    with st.expander("📋 View extracted resume text"):
        st.text(resume_text[:2000])