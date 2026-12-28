import json
import os
import re
import tempfile
from pathlib import Path

import streamlit as st
from google import genai
from google.genai import types

# ---------------------------------------------------------
# Resume ATS Analyzer
# Streamlit + Gemini 3.8 Flash
# ---------------------------------------------------------

MODEL_NAME = "gemini-3.8-flash"
MAX_FILE_MB = 20
ALLOWED_TYPES = ["pdf", "docx", "txt"]

st.set_page_config(
    page_title="Resume ATS Analyzer",
    page_icon="📄",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: radial-gradient(ellipse at 8% 0%, rgba(93,87,235,.11), transparent 31rem), radial-gradient(ellipse at 98% 22%, rgba(34,197,170,.10), transparent 28rem), #f7f8fc; }
    .block-container { max-width:1180px; padding-top:2rem; padding-bottom:4rem; }
    .hero-shell { position:relative; overflow:hidden; padding:clamp(1.4rem,4vw,3rem); border-radius:28px; color:#f8faff; background:linear-gradient(125deg,#11172e,#252d58 58%,#36418b); box-shadow:0 22px 60px rgba(25,32,74,.18); margin-bottom:1.4rem; }
    .hero-shell:after { content:""; position:absolute; width:280px; height:280px; right:-70px; top:-115px; border:1px solid rgba(255,255,255,.16); border-radius:50%; box-shadow:0 0 0 28px rgba(255,255,255,.035),0 0 0 58px rgba(255,255,255,.025); animation:orbit 12s ease-in-out infinite alternate; }
    @keyframes orbit { to { transform:translate(-18px,24px) rotate(12deg); } }
    .hero-kicker { color:#a9b8ff; font-size:.76rem; text-transform:uppercase; letter-spacing:.17em; font-weight:750; }
    .hero-shell h1 { color:white; font-size:clamp(2.1rem,6vw,3.55rem); line-height:1.04; margin:.7rem 0; }
    .hero-shell p { color:#d6dcf4; max-width:690px; font-size:1.05rem; }
    .hero-pills { display:flex; flex-wrap:wrap; gap:.55rem; margin-top:1.25rem; }
    .hero-pill { border:1px solid rgba(255,255,255,.22); background:rgba(255,255,255,.08); border-radius:99px; padding:.42rem .75rem; font-size:.83rem; }
    .score-card { padding:1.5rem; border-radius:22px; border:1px solid rgba(90,102,160,.16); text-align:center; background:linear-gradient(150deg,#fff,#f5f6ff); box-shadow:0 12px 32px rgba(33,40,84,.07); transition:transform .2s ease,box-shadow .2s ease; }
    .score-card:hover { transform:translateY(-3px); box-shadow:0 18px 38px rgba(33,40,84,.12); }
    .score { font-size:clamp(2.6rem,6vw,3.6rem); font-weight:850; line-height:1.08; letter-spacing:-.06em; color:#28377f; }
    .muted { color:#66708a; font-weight:650; }
    div[data-testid="stMetric"] { border:1px solid rgba(90,102,160,.13); padding:1rem; border-radius:16px; background:white; box-shadow:0 8px 24px rgba(33,40,84,.05); }
    div[data-testid="stExpander"] { border-radius:14px; border-color:rgba(90,102,160,.16); background:rgba(255,255,255,.78); }
    div[data-testid="stFileUploader"] { border:1px dashed #929bd1; border-radius:18px; background:rgba(255,255,255,.78); padding:.35rem; }
    @media (max-width:640px) { .block-container { padding-left:1rem; padding-right:1rem; padding-top:1rem; } .hero-shell { border-radius:20px; } div[data-testid="stMetric"] { padding:.75rem; } }
    @media (prefers-reduced-motion:reduce) { *,*:before,*:after { animation-duration:.01ms!important; transition-duration:.01ms!important; } }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_api_key() -> str | None:
    """Read the Gemini key from Streamlit secrets or an environment variable."""
    try:
        key = st.secrets.get("GEMINI_API_KEY")
        if key:
            return str(key).strip()
    except Exception:
        pass

    key = os.getenv("GEMINI_API_KEY")
    return key.strip() if key else None


def get_client() -> genai.Client:
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError(
            "Gemini API key not found. Add GEMINI_API_KEY to "
            ".streamlit/secrets.toml or your environment variables."
        )
    return genai.Client(api_key=api_key)


def clean_json_text(text: str) -> str:
    """Remove common Markdown code fences if Gemini returns them."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def normalize_result(data: dict) -> dict:
    """Validate/normalize Gemini's result so the UI never crashes on missing fields."""
    if not isinstance(data, dict):
        raise RuntimeError("Gemini returned an unexpected result format. Please try again.")
    score = data.get("ats_score", 0)
    try:
        score = max(0, min(100, int(float(score))))
    except (TypeError, ValueError):
        score = 0

    categories = data.get("category_scores", {})
    if not isinstance(categories, dict):
        categories = {}

    normalized_categories = {}
    for key, value in categories.items():
        try:
            normalized_categories[str(key)] = max(0, min(100, int(float(value))))
        except (TypeError, ValueError):
            normalized_categories[str(key)] = 0

    def as_list(value):
        if isinstance(value, list):
            return [str(item) for item in value]
        return []

    improvements = data.get("improvements", [])
    if isinstance(improvements, list):
        fixed_improvements = []
        for item in improvements:
            if isinstance(item, dict):
                fixed_improvements.append(item)
            else:
                fixed_improvements.append({"issue": str(item), "recommendation": ""})
        improvements = fixed_improvements
    else:
        improvements = []

    return {
        "ats_score": score,
        "category_scores": normalized_categories,
        "summary": str(data.get("summary", "")),
        "strengths": as_list(data.get("strengths")),
        "critical_issues": as_list(data.get("critical_issues")),
        "missing_keywords": as_list(data.get("missing_keywords")),
        "improvements": improvements,
        "formatting": as_list(data.get("formatting")),
        "ats_checklist": as_list(data.get("ats_checklist")),
    }


def analyze_resume(
    uploaded_file,
    job_description: str,
) -> dict:
    """Upload the resume to Gemini and request a structured ATS analysis."""
    client = get_client()

    suffix = Path(uploaded_file.name).suffix.lower()
    mime_types = {
        ".pdf": "application/pdf",
        ".docx": (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ),
        ".txt": "text/plain",
    }
    mime_type = mime_types.get(suffix)

    if not mime_type:
        raise ValueError("Unsupported file type.")

    file_bytes = uploaded_file.getvalue()

    if len(file_bytes) > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"File is too large. Maximum size is {MAX_FILE_MB} MB.")

    # Gemini's Files API accepts a local path. Streamlit uploads are in memory,
    # so use a temporary file and delete it immediately after the API call.
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    prompt = f"""
You are an expert Applicant Tracking System (ATS) resume evaluator and technical recruiter.

Analyze the uploaded resume carefully. Do not invent experience, education, metrics,
skills, employers, certifications, or achievements that are not present.

The user may optionally provide a target job description below. If it is provided,
evaluate ATS relevance against that job description. If it is not provided, evaluate
the resume against a strong general professional ATS standard.

TARGET JOB DESCRIPTION:
{job_description.strip() if job_description.strip() else "[No job description provided]"}

Return ONLY valid JSON. No Markdown, no code fences, and no commentary.

Use this exact JSON shape:
{{
  "ats_score": 0,
  "category_scores": {{
    "keyword_relevance": 0,
    "experience": 0,
    "skills": 0,
    "structure": 0,
    "achievements": 0,
    "formatting_ats_compatibility": 0
  }},
  "summary": "Short overall assessment",
  "strengths": ["..."],
  "critical_issues": ["..."],
  "missing_keywords": ["..."],
  "improvements": [
    {{
      "priority": "High",
      "section": "Summary / Experience / Skills / Education / Formatting / Other",
      "issue": "What is wrong or weak",
      "recommendation": "Specific actionable improvement",
      "example": "A concise example rewrite when useful"
    }}
  ],
  "formatting": ["..."],
  "ats_checklist": ["..."]
}}

Scoring guidance:
- 90-100: excellent ATS readiness
- 80-89: strong, minor improvements
- 70-79: usable, several improvements recommended
- 60-69: weak, significant improvements needed
- below 60: poor ATS readiness

Important:
1. The ATS score is an estimate, not a score produced by a real ATS vendor.
2. If a job description is supplied, keyword relevance should reflect the actual
   relationship between the resume and that job description.
3. Penalize keyword stuffing, vague claims, missing outcomes, poor section structure,
   and ATS-unfriendly formatting.
4. Reward clear standard headings, relevant skills, measurable achievements,
   consistent dates, concise bullets, and role-relevant terminology.
5. Never recommend adding a keyword unless the resume owner can truthfully support it.
6. Identify missing information separately from information that is merely poorly written.
"""

    try:
        gemini_file = client.files.upload(file=tmp_path)
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=[gemini_file, prompt],
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    response_mime_type="application/json",
                ),
            )
        finally:
            if gemini_file and gemini_file.name:
                try:
                    client.files.delete(name=gemini_file.name)
                except Exception:
                    pass
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    try:
        result = json.loads(clean_json_text(response.text))
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "Gemini returned a response that was not valid JSON. "
            "Please try the analysis again."
        ) from exc

    return normalize_result(result)


def render_score(score: int):
    st.markdown(
        f"""
        <div class="score-card">
            <div class="muted">Estimated ATS Score</div>
            <div class="score">{score}/100</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# UI
# ---------------------------------------------------------

st.markdown(
    """
    <section class="hero-shell">
      <div class="hero-kicker">Career clarity, built in</div>
      <h1>Make your resume<br>ready for the next role.</h1>
      <p>Get a focused ATS-readiness estimate, clear strengths, and practical edits grounded in your resume and target job description.</p>
      <div class="hero-pills"><span class="hero-pill">Resume-first analysis</span><span class="hero-pill">Role-aware keywords</span><span class="hero-pill">Actionable feedback</span></div>
    </section>
    """,
    unsafe_allow_html=True,
)
st.caption("AI-generated guidance only. Your score is an estimate and is not an employer ATS result.")

with st.sidebar:
    st.header("Settings")
    st.caption(f"Model: `{MODEL_NAME}`")
    st.caption("Maximum upload size: 20 MB")
    st.divider()
    st.markdown(
        "**Privacy note:** Your resume is sent to the Gemini API for analysis. "
        "Do not upload documents containing information you are not comfortable "
        "sending to the configured AI provider."
    )

uploaded_file = st.file_uploader(
    "Upload your resume",
    type=ALLOWED_TYPES,
    help="Supported formats: PDF, DOCX, TXT. Maximum 20 MB.",
)

job_description = st.text_area(
    "Target job description (optional)",
    height=220,
    placeholder=(
        "Paste the job description here for a more targeted ATS score and "
        "keyword analysis. Leave empty for a general ATS review."
    ),
)

input_signature = (uploaded_file.name if uploaded_file else None, hash(uploaded_file.getvalue()) if uploaded_file else None, job_description)
if st.session_state.get("input_signature") != input_signature:
    st.session_state.pop("analysis", None)
    st.session_state.pop("filename", None)
    st.session_state["input_signature"] = input_signature

analyze_clicked = st.button(
    "Analyze Resume",
    type="primary",
    use_container_width=True,
    disabled=uploaded_file is None,
)

if analyze_clicked and uploaded_file is not None:
    with st.spinner("Analyzing your resume with Gemini 3.8 Flash..."):
        try:
            result = analyze_resume(uploaded_file, job_description)
            st.session_state["analysis"] = result
            st.session_state["filename"] = uploaded_file.name
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        except Exception:
            st.error("The analysis could not be completed. Check your API key and connection, then try again.")
            st.stop()

result = st.session_state.get("analysis")

if result:
    st.divider()
    st.subheader(f"Analysis: {st.session_state.get('filename', 'Resume')}")

    col1, col2 = st.columns([1, 2])
    with col1:
        render_score(result["ats_score"])
    with col2:
        st.markdown("### Overall assessment")
        st.write(result["summary"])

    st.subheader("Category scores")
    categories = result["category_scores"]
    if categories:
        cols = st.columns(min(3, len(categories)))
        for index, (name, score) in enumerate(categories.items()):
            with cols[index % len(cols)]:
                st.metric(name.replace("_", " ").title(), f"{score}/100")

    left, right = st.columns(2)

    with left:
        st.subheader("Strengths")
        if result["strengths"]:
            for item in result["strengths"]:
                st.success(item)
        else:
            st.info("No strengths were returned.")

        st.subheader("Missing keywords")
        if result["missing_keywords"]:
            for item in result["missing_keywords"]:
                st.warning(item)
        else:
            st.info("No major missing keywords were identified.")

    with right:
        st.subheader("Critical issues")
        if result["critical_issues"]:
            for item in result["critical_issues"]:
                st.error(item)
        else:
            st.success("No critical issues were identified.")

        st.subheader("ATS / formatting checks")
        if result["formatting"]:
            for item in result["formatting"]:
                st.write(f"• {item}")
        else:
            st.info("No additional formatting issues were returned.")

    st.subheader("Recommended improvements")
    if result["improvements"]:
        for index, item in enumerate(result["improvements"], start=1):
            priority = str(item.get("priority", "Medium"))
            section = str(item.get("section", "General"))
            issue = str(item.get("issue", ""))
            recommendation = str(item.get("recommendation", ""))
            example = str(item.get("example", ""))

            with st.expander(f"{index}. {priority} — {section}"):
                if issue:
                    st.markdown(f"**Issue:** {issue}")
                if recommendation:
                    st.markdown(f"**Recommendation:** {recommendation}")
                if example:
                    st.markdown(f"**Example:** {example}")
    else:
        st.info("No improvement items were returned.")

    st.subheader("ATS checklist")
    for item in result["ats_checklist"]:
        st.write(f"☐ {item}")

    st.caption(
        "This is an AI-generated estimate for resume improvement. "
        "It is not an official score from an ATS vendor."
    )
