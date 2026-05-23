import streamlit as st
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

st.set_page_config(page_title="Resume Analyzer", layout="centered")
st.title("📄 Resume Analyzer")
st.markdown("Upload your resume and paste a job description to see how well you match.")

# inputs
resume_file = st.file_uploader("Upload your resume (PDF)", type=["pdf"])
job_description = st.text_area("Paste the job description here", height=200)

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
    
    # score
    st.subheader("Match Score")
    st.metric("", f"{score}%")
    if score >= 60:
        st.success("Strong match! Your resume aligns well with this role.")
    elif score >= 35:
        st.warning("Moderate match. Consider adding more relevant keywords.")
    else:
        st.error("Low match. Your resume needs significant tailoring for this role.")

    st.divider()

    # missing keywords
    st.subheader("Keywords Missing from Your Resume")
    st.markdown("These words appear in the job description but not in your resume:")
    cols = st.columns(4)
    for i, word in enumerate(missing):
        cols[i % 4].markdown(f"`{word}`")