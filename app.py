"""FastAPI web application and exploration dashboard for review polarity & company reputation."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from notebook_viewer import list_available_notebooks, render_notebook  # noqa: E402
from predict import DEFAULT_CONFIDENCE_THRESHOLD, SentimentService  # noqa: E402

SAMPLE_CSV_PATH = ROOT_DIR / "data" / "sample_reviews.csv"

app = FastAPI(
    title="Analyse de Réputation des Entreprises",
    description="API REST & tableau de bord interactif pour la prédiction multilingue de polarité (Arabe, Français, Anglais).",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(ROOT_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(ROOT_DIR / "templates"))

_service: Optional[SentimentService] = None


def get_service() -> SentimentService:
    global _service
    if _service is None:
        _service = SentimentService()
    return _service


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw review text in Arabic, French, or English.")
    threshold: float = Field(DEFAULT_CONFIDENCE_THRESHOLD, ge=0.5, le=0.99, description="Confidence threshold below which a prediction is flagged 'À vérifier'.")


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request, tab: str = "tester") -> HTMLResponse:
    svc = get_service()
    active_tab = tab if tab in ("tester", "reputation", "metrics") else "tester"
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "report": svc.report,
            "default_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
            "active_tab": active_tab,
        },
    )


@app.get("/notebooks", response_class=HTMLResponse)
@app.get("/notebooks/{slug}", response_class=HTMLResponse)
def notebooks_view(request: Request, slug: Optional[str] = None) -> HTMLResponse:
    svc = get_service()
    available = list_available_notebooks()
    if not available:
        raise HTTPException(status_code=404, detail="Aucun notebook disponible.")
    target_slug = slug or available[0].slug
    try:
        rendered = render_notebook(target_slug)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail="Notebook introuvable.") from exc

    return templates.TemplateResponse(
        request=request,
        name="notebooks.html",
        context={
            "report": svc.report,
            "notebooks": available,
            "current": rendered,
        },
    )


@app.get("/notebooks/{slug}/download")
def download_notebook(slug: str) -> FileResponse:
    available = {m.slug: m for m in list_available_notebooks()}
    meta = available.get(slug)
    if meta is None:
        raise HTTPException(status_code=404, detail="Notebook introuvable.")
    nb_path = ROOT_DIR / meta.rel_path
    return FileResponse(
        path=str(nb_path),
        media_type="application/x-ipynb+json",
        filename=nb_path.name,
    )


@app.get("/health")
def health() -> JSONResponse:
    svc = get_service()
    return JSONResponse({
        "status": "ok",
        "model": svc.report.get("best_model", "Logistic Regression"),
        "sklearn_version": svc.report.get("sklearn_version"),
        "languages": svc.report.get("languages", ["arabic", "french", "english"]),
    })


@app.get("/api/metrics")
def get_metrics() -> JSONResponse:
    svc = get_service()
    return JSONResponse(svc.report)


@app.post("/predict")
def predict_single(payload: PredictRequest) -> JSONResponse:
    svc = get_service()
    try:
        result = svc.predict_one(payload.text, threshold=payload.threshold)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(result)


@app.post("/predict/batch")
async def predict_batch_csv(
    file: UploadFile = File(...),
    threshold: float = Form(DEFAULT_CONFIDENCE_THRESHOLD),
) -> JSONResponse:
    svc = get_service()
    if not file.filename:
        raise HTTPException(status_code=400, detail="Aucun fichier fourni.")

    raw_bytes = await file.read()
    df = None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
            break
        except Exception:
            continue
    if df is None:
        raise HTTPException(status_code=400, detail="Impossible de lire le fichier CSV (encodage ou format invalide).")

    try:
        result = svc.predict_batch(df, threshold=threshold)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(result)


@app.post("/predict/sample")
def predict_sample_dataset(threshold: float = DEFAULT_CONFIDENCE_THRESHOLD) -> JSONResponse:
    if not SAMPLE_CSV_PATH.exists():
        raise HTTPException(status_code=404, detail="Fichier de démonstration introuvable.")
    svc = get_service()
    df = pd.read_csv(SAMPLE_CSV_PATH, encoding="utf-8")
    return JSONResponse(svc.predict_batch(df, threshold=threshold))


@app.get("/sample-csv")
def download_sample_csv() -> FileResponse:
    if not SAMPLE_CSV_PATH.exists():
        raise HTTPException(status_code=404, detail="Fichier de démonstration introuvable.")
    return FileResponse(
        path=str(SAMPLE_CSV_PATH),
        media_type="text/csv",
        filename="sample_reviews.csv",
    )
