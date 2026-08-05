import os
import json
import re
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import anthropic

app = FastAPI(title="SmartResume AI")

# ---------- LLM client ----------
# Reads the key from the environment. Swap to another provider by editing
# call_llm() below — the rest of the app doesn't care which model answers.
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY) if ANTHROPIC_API_KEY else None


class AnalyzeRequest(BaseModel):
    resume: str
    job_description: str


class AnalyzeResponse(BaseModel):
    semantic_match: int
    fit_score: int
    strengths: List[str]
    gaps: List[str]
    rewritten_bullets: List[str]


# ---------- Step 1: lightweight semantic match (TF-IDF cosine similarity) ----------
def compute_semantic_match(resume: str, job_description: str) -> int:
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf = vectorizer.fit_transform([resume, job_description])
        score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    except ValueError:
        score = 0.0
    return round(score * 100)


# ---------- Step 2: LLM-based fit analysis + rewriting ----------
def call_llm(resume: str, job_description: str, semantic_match: int) -> dict:
    if client is None:
        raise HTTPException(
            status_code=500,
            detail="Server is missing ANTHROPIC_API_KEY. Set it as an environment variable.",
        )

    prompt = f"""You are a career coach helping a candidate tailor their resume to a specific job.

RESUME:
{resume}

JOB DESCRIPTION:
{job_description}

A keyword/semantic similarity check already scored this pair at {semantic_match}/100.

Respond ONLY with valid JSON (no markdown fences, no preamble) matching exactly this shape:
{{
  "fit_score": <integer 0-100, your holistic judgment of how well this resume fits this job>,
  "strengths": [<2-4 short strings: what already matches well>],
  "gaps": [<2-4 short strings: missing or weak skills/experience relative to the job>],
  "rewritten_bullets": [<2-4 short strings: existing resume bullets rewritten to better match the job, each prefixed with nothing extra>]
}}"""

    message = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}],
    )

    raw_text = "".join(
        block.text for block in message.content if getattr(block, "type", None) == "text"
    )
    cleaned = re.sub(r"^```json|```$", "", raw_text.strip(), flags=re.MULTILINE).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        raise HTTPException(status_code=502, detail="Could not parse the model's response.")


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    if not req.resume.strip() or not req.job_description.strip():
        raise HTTPException(status_code=400, detail="Both resume and job description are required.")

    semantic_match = compute_semantic_match(req.resume, req.job_description)
    result = call_llm(req.resume, req.job_description, semantic_match)

    return AnalyzeResponse(
        semantic_match=semantic_match,
        fit_score=int(result.get("fit_score", semantic_match)),
        strengths=result.get("strengths", []),
        gaps=result.get("gaps", []),
        rewritten_bullets=result.get("rewritten_bullets", []),
    )


@app.get("/api/health")
def health():
    return {"status": "ok", "llm_configured": client is not None}


# ---------- Serve the frontend ----------
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def root():
    return FileResponse("static/index.html")
