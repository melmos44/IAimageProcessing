import json
import time
import uuid
from pathlib import Path

from app.config import settings


def save_feedback(tool: str, correction: dict, image_name: str | None = None) -> str:
    """Persist a user correction so it can later feed model fine-tuning.

    Each record is a small JSON file under FEEDBACK_DIR: the tool it
    concerns, the corrected GeoJSON/labels, and provenance. The training
    scripts under training/ read this directory to build datasets — this
    is the mechanism that lets the system improve continuously on the
    user's own imagery.
    """
    out_dir = Path(settings.feedback_dir) / tool
    out_dir.mkdir(parents=True, exist_ok=True)
    record_id = f"{int(time.time())}_{uuid.uuid4().hex[:8]}"
    record = {
        "id": record_id,
        "tool": tool,
        "image_name": image_name,
        "correction": correction,
        "created_at": time.time(),
    }
    path = out_dir / f"{record_id}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    return str(path)


def feedback_stats() -> dict:
    """Count accumulated corrections per tool."""
    root = Path(settings.feedback_dir)
    if not root.exists():
        return {}
    return {
        sub.name: len(list(sub.glob("*.json")))
        for sub in root.iterdir()
        if sub.is_dir()
    }
