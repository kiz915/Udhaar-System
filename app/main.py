"""FastAPI entrypoint serving the API and static PWA."""

from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"

app = FastAPI(title="Udhaar Voice", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint for container and local verification."""
    return {"status": "ok", "service": "udhaar-voice"}


@app.get("/")
def index() -> FileResponse:
    """Serve the main PWA entry page."""
    return FileResponse(WEB_DIR / "index.html")


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
