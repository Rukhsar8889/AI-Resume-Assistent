import json
import os
import re
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types

MODEL_NAME = "gemini-3.8-flash"
MAX_FILE_BYTES = 20 * 1024 * 1024
ALLOWED_TYPES = {".pdf", ".docx", ".txt"}
app = FastAPI(title="Resume ATS Analyzer", docs_url=None, redoc_url=None)


@app.get("/", response_class=HTMLResponse)
async def home() -> str:
    return Path(__file__).with_name("index.html").read_text(encoding="utf-8")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


def clean_json_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^\x60\x60\x60(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\x60\x60\x60$", "", text)
    return text.strip()


def normalize_result(data: object) -> dict:
    if not isinstance(data, dict):
        raise HTTPException(status_code=502, detail="The AI provider returned an unexpected result.")
    try:
        score = max(0, min(100, int(float(data.get("ats_score", 0)))))
    except (TypeError, ValueError):
        score = 0

    categories = data.get("category_scores", {})
    normalized_categories = {}
    if isinstance(categories, dict):
        for name, value in categories.items():
            try:
                normalized_categories[str(name)] = max(0, min(100, int(float(value))))
            except (TypeError, ValueError):
                normalized_categories[str(name)] = 0

    def as_list(value: object) -> list[str]:
        return [str(item) for item in value] if isinstance(value, list) else []

    improvements = data.get("improvements", [])
    normalized_improvements = []
    if isinstance(improvements, list):
        for item in improvements:
            if isinstance(item, dict):
                normalized_improvements.append({
                    "priority": str(item.get("priority", "Medium")),
                    "section": str(item.get("section", "General")),
                    "issue": str(item.get("issue", "")),
                    "recommendation": str(item.get("recommendation", "")),
                    "example": str(item.get("example", "")),
                })
            else:
                normalized_improvements.append({
                    "priority": "Medium", "section": "General", "issue": str(item),
                    "recommendation": "", "example": "",
                })
    return {
        "ats_score": score,
        "category_scores": normalized_categories,
        "summary": str(data.get("summary", "")),
        "strengths": as_list(data.get("strengths")),
        "critical_issues": as_list(data.get("critical_issues")),
        "missing_keywords": as_list(data.get("missing_keywords")),
        "improvements": normalized_improvements,
        "formatting": as_list(data.get("formatting")),
        "ats_checklist": as_list(data.get("ats_checklist")),
    }


@app.post("/api/analyze")
async def analyze_resume(
    resume: UploadFile = File(...),
    job_description: str = Form(default=""),
) -> dict:
    suffix = Path(resume.filename or "").suffix.lower()
    if suffix not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="Upload a PDF, DOCX, or TXT resume.")
    content = await resume.read(MAX_FILE_BYTES + 1)
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="File is too large. Maximum size is 20 MB.")
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded resume is empty.")

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="Analysis is not configured. Add GEMINI_API_KEY in the Vercel project environment variables.",
        )

    prompt = f"""
You are an expert ATS resume evaluator and technical recruiter. Analyze the uploaded
resume carefully. Do not invent experience, education, metrics, skills, employers,
certifications, or achievements.

Target job description:
{job_description.strip() or "[No job description provided]"}

Return only valid JSON with this shape:
{{
  "ats_score": 0,
  "category_scores": {{"keyword_relevance": 0, "experience": 0, "skills": 0, "structure": 0, "achievements": 0, "formatting_ats_compatibility": 0}},
  "summary": "Short overall assessment",
  "strengths": ["..."], "critical_issues": ["..."], "missing_keywords": ["..."],
  "improvements": [{{"priority":"High","section":"Summary / Experience / Skills / Education / Formatting / Other","issue":"What is weak","recommendation":"Actionable improvement","example":"Optional truthful rewrite"}}],
  "formatting": ["..."], "ats_checklist": ["..."]
}}
The score is an estimate, not an actual ATS vendor score. Never recommend adding claims or keywords unless the resume owner can truthfully support them.
"""
    client = genai.Client(api_key=api_key)
    temp_path = None
    remote_file = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(content)
            temp_path = temp_file.name
        remote_file = client.files.upload(file=temp_path)
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[remote_file, prompt],
            config=types.GenerateContentConfig(temperature=0.2, response_mime_type="application/json"),
        )
        if not response.text:
            raise HTTPException(status_code=502, detail="The AI provider returned an empty response.")
        try:
            return normalize_result(json.loads(clean_json_text(response.text)))
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=502, detail="The AI provider returned invalid JSON.") from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Analysis failed. Check the Gemini API key and try again.") from exc
    finally:
        if remote_file and remote_file.name:
            try:
                client.files.delete(name=remote_file.name)
            except Exception:
                pass
        if temp_path:
            try:
                os.remove(temp_path)
            except OSError:
                pass
