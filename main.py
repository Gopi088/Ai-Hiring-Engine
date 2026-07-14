"""
main.py — FastAPI entrypoint for the AI Hiring Decision Engine

Endpoints:
  POST /screen   — upload resume + JD files, run full pipeline
  POST /screen/text — send raw text directly (for testing)
  GET  /health   — health check
"""

import os
import logging
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel

from logging_config import setup_logging
setup_logging()

from agents.parser_agent import extract_text_from_bytes
from orchestrator import run_pipeline
from config import DEFAULT_COMPANY, DEFAULT_ROLE

logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Hiring Decision Engine",
    description="Reasoning-based resume screening using LangGraph + DeepSeek",
    version="1.0.0",
)


# ── Health check ──────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse("""
<!DOCTYPE html>
<html>
<head>
  <title>AI Hiring Decision Engine</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 700px; margin: 60px auto; color: #222; }
    h1   { font-size: 1.5rem; }
    p    { color: #555; }
    .btn { display: inline-block; margin: 8px 8px 0 0; padding: 10px 22px;
           background: #1a1a2e; color: #fff; border-radius: 4px;
           text-decoration: none; font-size: 0.95rem; }
    .btn:hover { background: #16213e; }
    code { background: #f4f4f4; padding: 2px 6px; border-radius: 3px; font-size: 0.9rem; }
    .card { background: #f9f9f9; border-left: 4px solid #1a1a2e;
            padding: 14px 18px; margin: 20px 0; border-radius: 4px; }
  </style>
</head>
<body>
  <h1>AI Hiring Decision Engine</h1>
  <p>Reasoning-based resume screening powered by LangGraph and DeepSeek.</p>

  <div class="card">
    <strong>Endpoints</strong><br><br>
    <code>POST /screen</code> — upload resume + JD as files<br><br>
    <code>POST /screen/text</code> — send resume + JD as raw text (JSON)<br><br>
    <code>GET  /health</code> — check API key and server status
  </div>

  <a class="btn" href="/docs">Open Swagger UI</a>
  <a class="btn" href="/health">Health Check</a>

  <p style="margin-top:30px; font-size:0.85rem; color:#888;">
    Upload a resume and job description at <strong>/docs</strong> to run the full pipeline.
  </p>
</body>
</html>
""")


@app.get("/health")
def health():
    api_key_set = bool(os.environ.get("DEEPSEEK_API_KEY"))
    return {
        "status":      "ok",
        "api_key_set": api_key_set,
        "version":     "1.0.0",
    }


# ── File upload endpoint ──────────────────────────────────────────

@app.post("/screen")
async def screen_files(
    resume:  UploadFile = File(..., description="Resume — PDF, DOCX, TXT, JPG, PNG, TIFF (scanned)"),
    jd:      UploadFile = File(..., description="Job Description — PDF, DOCX, TXT"),
    company: str = DEFAULT_COMPANY,
    role:    str = DEFAULT_ROLE,
):
    """
    Upload resume and JD files.
    Resume supports: PDF (text or scanned), DOCX, TXT, JPG, PNG, BMP, TIFF, WEBP
    Scanned/image resumes are automatically processed via OCR.
    Runs the full LangGraph pipeline and returns the hiring decision.
    """
    logger.info(f"/screen called — company={company}, role={role}")

    resume_bytes = await resume.read()
    jd_bytes     = await jd.read()

    try:
        resume_text = extract_text_from_bytes(resume_bytes, resume.filename)
        jd_text     = extract_text_from_bytes(jd_bytes, jd.filename)
    except (ValueError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not resume_text.strip():
        raise HTTPException(status_code=400, detail="Could not extract text from resume.")
    if not jd_text.strip():
        raise HTTPException(status_code=400, detail="Could not extract text from JD.")

    try:
        result = run_pipeline(resume_text, jd_text, company, role)
    except Exception as e:
        logger.exception(f"/screen pipeline error: {e}")
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")

    return JSONResponse(content=result)


# ── Raw text endpoint (for testing without file upload) ───────────

class TextScreenRequest(BaseModel):
    resume_text: str
    jd_text:     str
    company:     str = DEFAULT_COMPANY
    role:        str = DEFAULT_ROLE


@app.post("/screen/text")
def screen_text(req: TextScreenRequest):
    """
    Send resume and JD as raw text.
    Useful for testing without file uploads.
    """
    logger.info(f"/screen/text called — company={req.company}, role={req.role}")

    if not req.resume_text.strip():
        raise HTTPException(status_code=400, detail="resume_text is empty.")
    if not req.jd_text.strip():
        raise HTTPException(status_code=400, detail="jd_text is empty.")

    try:
        result = run_pipeline(req.resume_text, req.jd_text, req.company, req.role)
    except Exception as e:
        logger.exception(f"/screen/text pipeline error: {e}")
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")

    return JSONResponse(content=result)
