from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from nlp_pipeline import analyze_text, analyze_insights, ensure_nltk_data

app = FastAPI(title="TEXTMIND NLP API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For a public demo; restrict to your Netlify domain after deployment.
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    padding_length: int = Field(default=16, ge=5, le=40)

@app.on_event("startup")
def startup():
    ensure_nltk_data()

@app.get("/")
def root():
    return {"name": "TEXTMIND NLP API", "status": "online", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/analyze")
def analyze(request: AnalyzeRequest):
    try:
        return analyze_text(request.text, request.padding_length)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except LookupError as exc:
        raise HTTPException(status_code=503, detail=f"NLTK resource unavailable: {exc}")


class InsightsRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)

@app.post("/insights")
def insights(request: InsightsRequest):
    try:
        return analyze_insights(request.text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except LookupError as exc:
        raise HTTPException(status_code=503, detail=f"NLTK resource unavailable: {exc}")
