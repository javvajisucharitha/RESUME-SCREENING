import re
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILLS = ["python", "java", "c++", "sql", "mysql", "html", "css", "javascript", "react",
          "spring boot", "hibernate", "jsp", "servlets", "django", "flask", "aws", "git",
          "excel", "power bi", "tableau", "pandas", "numpy", "statistics",
          "machine learning", "deep learning", "nlp", "recruitment", "sourcing",
          "screening", "onboarding", "payroll", "employee engagement", "communication"]


def read_resume(file):
    name = file.name.lower()
    if name.endswith(".pdf"):
        return " ".join(page.extract_text() or "" for page in PdfReader(file).pages)
    if name.endswith(".docx"):
        doc = Document(file)
        parts = [p.text for p in doc.paragraphs]
        parts += [c.text for t in doc.tables for r in t.rows for c in r.cells]
        return " ".join(parts)
    return file.read().decode("utf-8", errors="ignore")


def find_skills(text):
    text = " ".join(text.lower().split())
    return {s for s in SKILLS
            if re.search(rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9+])", text)}


def match(resume, job):
    """Score = 60% skill match + 40% TF-IDF text similarity."""
    tfidf = TfidfVectorizer(stop_words="english").fit_transform([resume, job])
    similarity = cosine_similarity(tfidf[0], tfidf[1])[0][0]
    have, need = find_skills(resume), find_skills(job)
    skill = len(have & need) / len(need) if need else 0
    score = 0.6 * skill + 0.4 * similarity if need else similarity
    return round(score * 100, 1), sorted(have & need), sorted(need - have)


st.set_page_config(page_title="AI Resume Screening", layout="wide")
st.title("AI-Based Resume Screening and Job Recommendation System")
jobs = pd.read_csv("jobs.csv")
tab1, tab2 = st.tabs(["Job recommendation", "Resume screening (HR)"])

with tab1:
    file = st.file_uploader("Upload your resume", type=["pdf", "docx", "txt"])
    if file:
        text = read_resume(file)
        if not text.strip():
            st.error("No text found. Upload a text-based PDF or DOCX, not a scanned image.")
        else:
            st.write("**Skills found:**", ", ".join(sorted(find_skills(text))) or "None")
            rows = []
            for _, job in jobs.iterrows():
                score, matched, missing = match(text, f"{job.title} {job.description}")
                rows.append({"Job": job.title, "Score %": score,
                             "Matched skills": ", ".join(matched),
                             "Skills to learn": ", ".join(missing)})
            st.subheader("Top 3 jobs for you")
            st.dataframe(pd.DataFrame(rows).nlargest(3, "Score %"), hide_index=True)

with tab2:
    role = st.selectbox("Job role", jobs.title)
    jd = st.text_area("Job description (editable)",
                      jobs.loc[jobs.title == role, "description"].iloc[0], key=role)
    files = st.file_uploader("Upload resumes", type=["pdf", "docx", "txt"],
                             accept_multiple_files=True)
    cutoff = st.slider("Shortlist cut-off score %", 0, 100, 50)
    if files and jd.strip():
        rows = []
        for f in files:
            score, matched, missing = match(read_resume(f), jd)
            rows.append({"Resume": f.name, "Score %": score,
                         "Status": "Shortlisted" if score >= cutoff else "Not shortlisted",
                         "Matched": ", ".join(matched), "Missing": ", ".join(missing)})
        result = pd.DataFrame(rows).sort_values("Score %", ascending=False)
        st.dataframe(result, hide_index=True)
        st.download_button("Download CSV", result.to_csv(index=False), "screening.csv")
