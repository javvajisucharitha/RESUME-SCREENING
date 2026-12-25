import re
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

jobs = pd.read_csv("jobs.csv")
SKILLS = sorted({s.strip() for d in jobs.description for s in d.lower().split(";") if s.strip()})


def read_resume(file):
    name = file.name.lower()
    if name.endswith(".pdf"):
        return "\n".join(page.extract_text() or "" for page in PdfReader(file).pages)
    if name.endswith(".docx"):
        doc = Document(file)
        parts = [p.text for p in doc.paragraphs]
        parts += [c.text for t in doc.tables for r in t.rows for c in r.cells]
        return "\n".join(parts)
    return file.read().decode("utf-8", errors="ignore")


def skills_section(text):
    out, on = [], False
    for line in text.splitlines():
        clean = line.strip(" •●▪-*:\t")
        if not clean:
            continue
        head, _, rest = clean.partition(":")
        head = head.lower().strip()
        if len(head.split()) <= 4 and re.search(r"skills|competenc|expertise", head):
            on = True
            if rest.strip():
                out.append(clean)
            continue
        if not rest and len(head.split()) <= 4 and "," not in head and re.search(
                r"experience|education|project|certif|declaration|personal|^languages|achievement|summary|objective", head):
            on = False
        if on:
            out.append(clean)
    return out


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
tab1, tab2 = st.tabs(["Job recommendation", "Resume screening (HR)"])

with tab1:
    file = st.file_uploader("Upload your resume", type=["pdf", "docx", "txt"])
    if file:
        text = read_resume(file)
        if not text.strip():
            st.error("No text found. Upload a text-based PDF or DOCX, not a scanned image.")
        else:
            found = skills_section(text) or sorted(find_skills(text))
            st.write("**Skills found:**")
            st.text("\n".join(found) or "None")
            rows = []
            for _, job in jobs.iterrows():
                score, matched, missing = match(text, f"{job.title} {job.description}")
                if matched:
                    rows.append({"Job": job.title, "Score %": score,
                                 "Matched skills": ", ".join(matched),
                                 "Skills to learn": ", ".join(missing)})
            st.subheader("Top 3 jobs for you")
            if rows:
                st.dataframe(pd.DataFrame(rows).nlargest(3, "Score %"), hide_index=True)
            else:
                st.warning("No matching jobs found for this resume.")

with tab2:
    role = st.text_input("Job role", placeholder="Enter job role")
    jd = st.text_area("Job description", placeholder="Enter job description")
    skills = st.text_input("Required skills (comma separated)",
                           placeholder="Enter required skills")
    files = st.file_uploader("Upload resumes", type=["pdf", "docx", "txt"],
                             accept_multiple_files=True)
    need = re.findall(r"(\d+(?:\.\d+)?)\s*(?:(?:-|to)\s*\d+\s*)?\+?\s*(?:years?|yrs?)", jd.lower())
    min_exp = float(need[0]) if need else 0
    cutoff = st.slider("Shortlist cut-off score %", 0, 100, 50)
    if files and (jd.strip() or skills.strip()):
        extra = [s.strip().lower() for s in skills.split(",") if s.strip()]
        SKILLS.extend([s for s in extra if s not in SKILLS])
        full_jd = f"{role} {jd} {', '.join(extra)}"
        rows = []
        for f in files:
            resume = read_resume(f)
            score, matched, missing = match(resume, full_jd)
            flat = " ".join(resume.lower().split())
            years = re.findall(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)(?:\s+of)?(?:\s+[a-z]+){0,3}?\s+experience", flat)
            years += re.findall(r"experience\s*:?\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", flat)
            exp = max((float(y) for y in years), default=None)
            if score < cutoff:
                status = "Not shortlisted"
            elif min_exp == 0 or (exp is not None and exp >= min_exp):
                status = "Shortlisted"
            elif exp is not None or "fresher" in flat:
                status = "Not shortlisted (experience)"
            else:
                status = "Check experience manually"
            rows.append({"Resume": f.name, "Score %": score, "Experience (yrs)": exp,
                         "Status": status,
                         "Matched": ", ".join(matched), "Missing": ", ".join(missing)})
        result = pd.DataFrame(rows).sort_values("Score %", ascending=False)
        st.dataframe(result, hide_index=True)
        st.download_button("Download CSV", result.to_csv(index=False), "screening.csv")
