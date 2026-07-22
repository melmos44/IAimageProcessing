import json
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from app import orchestrator
from app.config import settings
from app.registry import build_default_registry
from app.schemas import (
    AgentDecision,
    FeedbackRequest,
    FeedbackResponse,
    ToolsResponse,
)
from app.services import raster
from app.services.feedback import feedback_stats, save_feedback

WEB_DIR = Path(__file__).parent / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build the registry (cheap — no model weights load until a tool runs).
    app.state.registry = build_default_registry()
    yield


app = FastAPI(
    title="IA Image Processing — agent de segmentation & édition",
    description="Traitement d'images de télédétection, auto-hébergé et open source.",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": settings.device,
        "tools": sorted(t["name"] for t in app.state.registry.describe()),
    }


@app.get("/tools", response_model=ToolsResponse)
def list_tools():
    reg = app.state.registry
    return ToolsResponse(tools=reg.describe(), unavailable=reg.errors)


async def _save_upload(file: UploadFile) -> str:
    suffix = os.path.splitext(file.filename or "")[1] or ".tif"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        return tmp.name


def _run_tool(tool_name: str, tmp_path: str, params: dict) -> dict:
    try:
        tool = app.state.registry.get(tool_name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    image, transform, crs = raster.load_image(tmp_path)
    try:
        return tool(image, transform, crs, **params)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/run/{tool_name}")
async def run_tool(
    tool_name: str,
    file: UploadFile = File(...),
    params: str = Form(default="{}", description="Paramètres de l'outil en JSON"),
):
    """Exécute un outil nommé explicitement (ex. 'segment_by_text')."""
    parsed = json.loads(params) if params else {}
    tmp_path = await _save_upload(file)
    try:
        result = _run_tool(tool_name, tmp_path, parsed)
    finally:
        os.remove(tmp_path)
    return JSONResponse(result)


@app.post("/agent")
async def agent(
    file: UploadFile = File(...),
    instruction: str = Form(..., description="Consigne en langage naturel"),
):
    """Reçoit une consigne en langage naturel, choisit l'outil et l'exécute."""
    decision = orchestrator.route(instruction)
    tmp_path = await _save_upload(file)
    try:
        result = _run_tool(decision.tool, tmp_path, decision.params)
    finally:
        os.remove(tmp_path)
    return JSONResponse(
        {
            "decision": AgentDecision(
                tool=decision.tool,
                params=decision.params,
                confidence=decision.confidence,
                rationale=decision.rationale,
            ).model_dump(),
            "result": result,
        }
    )


@app.post("/agent/plan", response_model=AgentDecision)
def agent_plan(instruction: str = Form(...)):
    """Dry-run du routage : renvoie l'outil choisi sans exécuter (debug/UI)."""
    d = orchestrator.route(instruction)
    return AgentDecision(
        tool=d.tool, params=d.params, confidence=d.confidence, rationale=d.rationale
    )


@app.post("/feedback", response_model=FeedbackResponse)
def feedback(req: FeedbackRequest):
    """Enregistre une correction utilisateur pour l'amélioration continue."""
    path = save_feedback(req.tool, req.correction, req.image_name)
    return FeedbackResponse(saved=path, stats=feedback_stats())


@app.get("/", response_class=HTMLResponse)
def index():
    index_file = WEB_DIR / "index.html"
    if index_file.exists():
        return HTMLResponse(index_file.read_text())
    return HTMLResponse("<h1>IA Image Processing</h1><p>Voir /docs pour l'API.</p>")
