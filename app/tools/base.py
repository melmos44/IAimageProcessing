from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class Tool(ABC):
    """A single AI capability exposed by the service.

    Tools declare what they do (name, description, params) so both the HTTP
    API and the agent orchestrator can discover and invoke them uniformly.
    Heavy models must be loaded lazily in `load()`, never at import time,
    so the service starts fast and one missing dependency doesn't take
    down the others.
    """

    name: str
    description: str
    # JSON-schema-ish description of accepted parameters, surfaced on /tools
    # and used by the orchestrator to fill in arguments.
    params: dict[str, str] = {}

    def __init__(self):
        self._loaded = False

    @abstractmethod
    def load(self) -> None:
        """Load model weights. Called once, lazily, on first use."""

    @abstractmethod
    def run(self, image: np.ndarray, transform, crs, **kwargs) -> dict[str, Any]:
        """Run on an RGB uint8 image; return a JSON-serializable result."""

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()
            self._loaded = True

    def __call__(self, image: np.ndarray, transform, crs, **kwargs) -> dict[str, Any]:
        self.ensure_loaded()
        return self.run(image, transform, crs, **kwargs)
