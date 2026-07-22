import importlib.util
from abc import ABC, abstractmethod


class Backend(ABC):
    """One interchangeable model implementation of a benchmark task.

    Backends for the same `task` accept the same inputs and return the same
    output shape, so the runner can score them against a common ground
    truth. `requires` lists the pip packages the backend needs; the
    registry uses `is_available()` to skip a backend whose dependencies
    aren't installed instead of crashing the whole run.
    """

    name: str
    task: str  # "detection" | "classification"
    model_id: str = ""
    requires: list[str] = []

    def __init__(self):
        self._loaded = False

    @classmethod
    def is_available(cls) -> bool:
        return all(importlib.util.find_spec(pkg) is not None for pkg in cls.requires)

    @abstractmethod
    def load(self) -> None:
        """Load weights. Called lazily, once."""

    @abstractmethod
    def predict(self, image, **task_params) -> dict:
        """Run on an RGB uint8 image; return a standardized result dict.

        detection      -> {"boxes": [[x0,y0,x1,y1], ...],
                            "scores": [...], "labels": [...]}
        classification -> {"label": str, "scores": {class_name: prob}}
        """

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()
            self._loaded = True
