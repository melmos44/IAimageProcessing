import logging

from benchmark.backends.classification import (
    ClipBackend,
    RemoteClipBackend,
    SiglipBackend,
)
from benchmark.backends.detection import GroundingDinoBackend, Owlv2Backend

logger = logging.getLogger(__name__)

# All known backends, grouped by task. Add a new model here and it becomes
# part of every benchmark run automatically.
ALL_BACKENDS = {
    "detection": [GroundingDinoBackend, Owlv2Backend],
    "classification": [ClipBackend, SiglipBackend, RemoteClipBackend],
}


def available_backends(task: str) -> list:
    """Instantiate the backends for a task whose dependencies are installed."""
    if task not in ALL_BACKENDS:
        raise KeyError(f"Unknown task: {task}. Known: {sorted(ALL_BACKENDS)}")
    backends = []
    for cls in ALL_BACKENDS[task]:
        if cls.is_available():
            backends.append(cls())
        else:
            logger.warning(
                "Backend %s skipped: missing %s", cls.name, cls.requires
            )
    return backends


def catalog() -> dict:
    """Report every backend and whether its dependencies are satisfied."""
    return {
        task: [
            {"name": cls.name, "model_id": cls.model_id, "available": cls.is_available()}
            for cls in classes
        ]
        for task, classes in ALL_BACKENDS.items()
    }
