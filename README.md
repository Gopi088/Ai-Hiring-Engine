# AI Hiring Decision Engine

A reasoning-based resume screening system built with LangGraph, DeepSeek, and FastAPI.
Replaces keyword-based ATS with a multi-agent pipeline that thinks like an experienced recruiter.

---

## What It Does

Traditional ATS systems match keywords. This system reasons.

- Understands **what the hiring company does** and what domain experience they need
- Checks if the candidate has experience at **credible institutions** in the right domain
- Calculates **how relevant** that experience is to the specific JD
- Returns a **plain English verdict** with scores, evidence, strengths, and weaknesses
- Handles resumes in **PDF, DOCX, TXT, JPG, PNG, and scanned PDF** formats

---

## Project Structure

```
hiring_engine/
├── main.py                              # FastAPI server — all endpoints
├── orchestrator.py                      # LangGraph pipeline — node wiring
├── config.py                            # All settings, thresholds, bank lists
├── logging_config.py                    # Rotating file + console logging
├── requirements.txt                     # Python dependencies
├── README.md                            # This file
│
├── agents/
│   ├── deepseek_client.py               # DeepSeek API wrapper with retry + JSON repair
│   ├── parser_agent.py                  # Parses resume + JD into structured JSON
│   ├── jd_intelligence_agent.py         # Interprets real JD requirements
│   ├── company_intelligence_agent.py    # Understands what the hiring company does
│   ├── business_domain_agent.py         # Enriches each employer with domain context
│   ├── experience_weight_agent.py       # Applies recency decay (pure Python, no LLM)
│   ├── resume_chunker.py                # Compresses long resumes for token efficiency
│   ├── ocr_agent.py                     # OCR for image resumes and scanned PDFs
│   ├── synthesis_agent.py               # Aggregates rule scores into final decision
│   └── audit_agent.py                   # Cross-references claims vs resume text
│
├── rules/
│   └── rule1.py                         # Rule 1: Company Domain Match
│
├── schemas/
│   ├── pipeline_state.py                # LangGraph shared state (TypedDict)
│   └── models.py                        # Pydantic models for validation
│
├── tests/
│   ├── test_rule1_deterministic.py      # 31 unit tests — no API calls needed
│   └── test_experience_weight.py        # 14 unit tests — pure deterministic logic
│
└── logs/
    └── hiring_engine.log                # Auto-created on first run
```

---

## Pipeline Architecture

```
Resume + JD
     │
     ▼
┌─────────────────────┐
│   Parser Agent      │  Extracts structured data from PDF/DOCX/TXT/Image
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ JD Intelligence     │  Interprets real function, seniority, domain from JD
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ Company Intelligence│  Understands what the hiring company does
│ Agent               │  Sets required candidate domain dynamically
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ Business Domain     │  Enriches each employer with domain, bank type,
│ Agent               │  products, regulations (lookup + LLM for unknowns)
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ Experience Weight   │  Applies recency decay weights — pure Python, no LLM
│ Agent               │  Current role = 1.0, 5yr ago = 0.70, 10yr ago = 0.20
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│     Rule 1          │  Q1: Does candidate have relevant domain experience
│ Company Domain Match│      at a credible institution for THIS company?
│                     │  Q2: If yes — what % is relevant to this JD?
└─────────┬───────────┘
          │  (Rule 2, 3... added here later)
          ▼
┌─────────────────────┐
│  Synthesis Agent    │  Aggregates scores → Selected / Needs Review / Rejected
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│   Audit Agent       │  Cross-references evidence vs resume, checks consistency
└─────────┬───────────┘
          │
          ▼
     Final JSON
```

---

## Prerequisites

### System packages (install once)

```bash
# Ubuntu / WSL / Debian
sudo apt update
sudo apt install -y tesseract-ocr poppler-utils python3-full
```

`tesseract-ocr` — OCR engine for image resumes and scanned PDFs
`poppler-utils` — converts scanned PDF pages to images for OCR

### Python version

```bash
python3 --version   # needs 3.10 or higher
```

### DeepSeek API key

Get your API key from [platform.deepseek.com](https://platform.deepseek.com)
Top up at least $2 — DeepSeek is very affordable (hundreds of screenings per dollar)

---

## Setup

### Step 1 — Download and extract

```bash
# Copy zip from Windows Downloads to Linux home
cp /mnt/c/Users/YourName/Downloads/hiring_engine_v6.zip ~/

# Extract (overwrites existing files)
unzip -o ~/hiring_engine_v6.zip -d ~/

# Go into the project
cd ~/hiring_engine
```

### Step 2 — Create virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

Your terminal prompt will show `(venv)` when the environment is active.

### Step 3 — Install Python dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Set your DeepSeek API key

```bash
export DEEPSEEK_API_KEY=your_actual_key_here
```

To make it permanent across sessions:

```bash
echo 'export DEEPSEEK_API_KEY=your_actual_key_here' >> ~/.bashrc
source ~/.bashrc
```

### Step 5 — Run tests (optional but recommended)

No API key needed for this step — all tests are deterministic.

```bash
pytest tests/ -v
```

Expected output: `43 passed`

### Step 6 — Start the server

```bash
uvicorn main:app --reload --port 8000
```

You should see:
```
INFO:     Uvicorn running on http://127.0.0.1:8000
INFO:     Application startup complete.
```

---

## Usage

### Check the server is running

Open in browser:
```
http://127.0.0.1:8000
```

Check API key is set:
```
http://127.0.0.1:8000/health
```

Expected response:
```json
{ "status": "ok", "api_key_set": true, "version": "1.0.0" }
```

If `api_key_set` is `false` — run `export DEEPSEEK_API_KEY=your_key` and restart the server.

---

### Option 1 — Swagger UI (easiest, no terminal commands)

Open:
```
http://127.0.0.1:8000/docs
```

1. Click **POST /screen** → **Try it out**
2. Upload your resume file (PDF, DOCX, TXT, JPG, PNG)
3. Upload your JD file
4. Set `company` (e.g. `Capco`) and `role` (e.g. `Data Engineering Lead`)
5. Click **Execute**
6. Read the JSON result at the bottom

---

### Option 2 — curl (file upload)

```bash
curl -X POST http://127.0.0.1:8000/screen \
  -F "resume=@/path/to/resume.pdf" \
  -F "jd=@/path/to/job_description.pdf" \
  -F "company=Capco" \
  -F "role=Data Engineering Lead"
```

For WSL users (files in Windows Downloads):
```bash
curl -X POST http://127.0.0.1:8000/screen \
  -F "resume=@/mnt/c/Users/YourName/Downloads/resume.pdf" \
  -F "jd=@/mnt/c/Users/YourName/Downloads/jd.pdf" \
  -F "company=Capco" \
  -F "role=Data Engineering Lead"
```

---

### Option 3 — Raw text (for quick testing)

```bash
curl -X POST http://127.0.0.1:8000/screen/text \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "John Smith\nSenior Data Engineer\nDeutsche Bank 2019-2024...",
    "jd_text": "We are looking for a Data Engineering Lead with capital markets experience...",
    "company": "Capco",
    "role": "Data Engineering Lead"
  }'
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Home page |
| `GET` | `/health` | Server status + API key check |
| `GET` | `/docs` | Swagger UI — interactive testing |
| `POST` | `/screen` | Upload resume + JD as files |
| `POST` | `/screen/text` | Send resume + JD as raw JSON text |

---

## Supported File Formats

| Format | Type | Notes |
|--------|------|-------|
| `.pdf` | Text PDF | Fast extraction via pdfplumber |
| `.pdf` | Scanned PDF | Auto-detected → OCR (10–20 seconds) |
| `.docx` | Word Document | Full extraction via python-docx |
| `.txt` | Plain text | Direct read |
| `.jpg` `.jpeg` | Image | OCR via pytesseract |
| `.png` | Image | OCR via pytesseract |
| `.tiff` `.bmp` `.webp` | Image | OCR via pytesseract |

---

## Output Format

```json
{
  "pipeline_id": "uuid",
  "company": "Capco",
  "role": "Data Engineering Lead",
  "pipeline_status": "passed | rejected",

  "hiring_company": {
    "name": "Capco",
    "industry": "Financial Services",
    "company_type": "Financial Services Consultancy",
    "required_background": "Financial services domain experience at international banks",
    "relevant_domains": ["Capital Markets", "Investment Banking", "Transaction Banking", "..."]
  },

  "status": "Selected | Rejected | Needs Review",
  "overall_score": 78,
  "overall_conviction": "Plain English verdict for the recruiter...",
  "borderline": false,
  "decision_confidence": 0.88,
  "recommendation": "Proceed to interview | Reject | Escalate to senior recruiter",
  "recruiter_report": "Full plain English report...",

  "rule1": {
    "status": "Selected",
    "overall_score": 78,
    "overall_conviction": "...",
    "domain_conviction": "...",
    "jd_conviction": "...",
    "international_bank_found": true,
    "international_banks_identified": ["Standard Chartered Bank", "Deutsche India Private Limited"],
    "domain_identified": "Transaction Banking",
    "jd_relevance_percent": 72,
    "jd_relevance_breakdown": { ... },
    "role_match_percent": 88,
    "role_match_breakdown": { ... },
    "evidence": ["..."],
    "strengths": ["..."],
    "weaknesses": ["..."],
    "rejection_reasons": [],
    "recommendation": "Proceed to Rule 2"
  },

  "audit": {
    "passed": true,
    "flags": []
  },

  "errors": []
}
```

---

## Configuration

All settings are in `config.py`. No code changes needed for common adjustments.

### Change company and role defaults

```python
# config.py
DEFAULT_COMPANY = "Capco"
DEFAULT_ROLE    = "Software Engineer"
```

### Adjust decision thresholds

```python
THRESHOLDS = {
    "selected":     75,   # score >= 75 → Selected
    "needs_review": 55,   # score 55-74 → Needs Review
                          # score < 55  → Rejected
}
```

### Adjust rule weights

```python
RULE_WEIGHTS = {
    "rule1": 1.0,    # currently only rule active
    # "rule2": 0.25, # uncomment when rule2 is added
}
```

### Adjust recency decay

```python
RECENCY_WEIGHTS = {
    0:  1.00,   # current role
    1:  0.95,   # 1 year ago
    2:  0.90,
    3:  0.85,
    5:  0.70,
    8:  0.40,
    10: 0.20,
}
```

---

## How Company Detection Works

The system automatically detects what the hiring company does and sets domain requirements accordingly.

| Hiring Company | Industry Detected | Candidate Must Have |
|----------------|-------------------|---------------------|
| Capco | Financial Services Consultancy | Banking/FS domain at international bank |
| Goldman Sachs | International Investment Bank | Banking/FS domain |
| BMW | Automobile | Automotive industry experience |
| Apollo Hospitals | Healthcare | Healthcare/hospital IT experience |
| Amazon | Technology / E-commerce | Tech or e-commerce experience |
| Google | Technology | Software engineering experience |

For companies not in the known list, LLM automatically infers the industry from the company name and JD.

---

## International Bank Classification

For Financial Services companies, candidates must have experience at a **proper international bank**.

### Accepted (qualify for FS roles)

Goldman Sachs, JP Morgan, Morgan Stanley, Deutsche Bank, Barclays, UBS, Credit Suisse,
Citi, HSBC, Standard Chartered, BNY Mellon, State Street, Nomura, BNP Paribas,
Societe Generale, Bank of America, Lloyds, NatWest, Macquarie, and more.

Also accepted: FinTech platforms (Murex, Calypso, Bloomberg, Fidessa, ION) and consulting
firms (Capco, Accenture FSI, Deloitte FS, PwC FS) when working on FS client projects.

### Not Accepted (domestic/regional banks)

Kotak Mahindra Bank, HDFC Bank, ICICI Bank, Axis Bank, SBI, PNB, Yes Bank,
IndusInd Bank, Federal Bank, RBL Bank, Bandhan Bank, and all other Indian domestic banks.

**Note:** HSBC India, Citi India, Standard Chartered India — these are accepted because
HSBC, Citi, and Standard Chartered are proper international banks with India offices.

---

## Adding Rule 2

The pipeline is designed so adding a new rule requires minimal changes.

### Step 1 — Create `rules/rule2.py`

```python
# rules/rule2.py
RULE_NAME = "Rule 2 — Designation & Experience Match"

def rule2_node(state):
    # Read from state
    candidate_profile = state.get("candidate_profile", {})
    jd_requirements   = state.get("jd_requirements", {})
    company_profile   = state.get("company_profile", {})

    # Your logic here
    rule_results = dict(state.get("rule_results", {}))
    rule_results["rule2"] = {
        "rule_name": RULE_NAME,
        "status": "Selected",   # or "Rejected"
        "overall_score": 85,
        "reason": "...",
        # ... other fields
    }

    return {
        **state,
        "rule_results": rule_results,
        "pipeline_status": "rejected" if rule_results["rule2"]["status"] == "Rejected"
                           else state.get("pipeline_status", "running"),
    }
```

### Step 2 — Register in `orchestrator.py`

```python
# At the top imports
from rules.rule2 import rule2_node

# In RULE_NODE_REGISTRY
RULE_NODE_REGISTRY = {
    "rule1": rule1_node,
    "rule2": rule2_node,   # add this line
}
```

### Step 3 — Activate in `config.py`

```python
RULE_PIPELINE = [
    "rule1",
    "rule2",   # add this line
]

RULE_WEIGHTS = {
    "rule1": 0.60,
    "rule2": 0.40,
}
```

That is all. The orchestrator handles sequencing, conditional stopping, and passing context automatically.

---

## Running Tests

```bash
# Activate venv first
source venv/bin/activate

# Run all tests
pytest tests/ -v

# Run only Rule 1 tests
pytest tests/test_rule1_deterministic.py -v

# Run only experience weight tests
pytest tests/test_experience_weight.py -v
```

Tests do not require the DeepSeek API key — all test cases cover deterministic logic only.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `DEEPSEEK_API_KEY not set` | Run `export DEEPSEEK_API_KEY=your_key` then restart server |
| `Insufficient Balance` | Top up DeepSeek account at platform.deepseek.com |
| `tesseract not found` | Run `sudo apt install tesseract-ocr -y` |
| `poppler not found` | Run `sudo apt install poppler-utils -y` |
| `ModuleNotFoundError` | Make sure venv is active: `source venv/bin/activate` |
| Port 8000 already in use | Use `--port 8001` instead |
| Scanned PDF taking too long | Expected: 10–20 seconds per 3-page resume — normal behaviour |
| `405 Method Not Allowed` on `/screen/text` | Use POST not GET — only works via curl or Swagger |
| Server crashes on startup | Check `logs/hiring_engine.log` for the actual error |

---

## Logs

Logs are written to `logs/hiring_engine.log` (auto-created).

```bash
# Watch live logs
tail -f logs/hiring_engine.log

# See only errors
grep "ERROR" logs/hiring_engine.log

# See pipeline decisions
grep "Rule 1" logs/hiring_engine.log
```

---

## Expected Processing Times

| Resume Type | Processing Time |
|-------------|----------------|
| Text PDF (normal) | 15–25 seconds |
| DOCX or TXT | 15–25 seconds |
| Image JPG/PNG | 20–30 seconds |
| Scanned PDF (3 pages) | 30–45 seconds |
| Scanned PDF (10 pages) | 60–90 seconds |

Most time is spent on DeepSeek API calls (6–8 calls per candidate).
OCR adds 10–20 seconds for scanned documents.

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Pipeline orchestration | LangGraph 1.2.9 |
| LLM reasoning | DeepSeek (deepseek-chat) |
| API server | FastAPI + Uvicorn |
| Data validation | Pydantic v2 |
| PDF text extraction | pdfplumber |
| DOCX extraction | python-docx |
| OCR engine | Tesseract 5 via pytesseract |
| Image processing | Pillow |
| Scanned PDF conversion | pdf2image + poppler |
| HTTP client | httpx |
| Testing | pytest |
