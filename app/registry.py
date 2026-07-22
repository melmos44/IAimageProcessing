import logging

from app.tools.base import Tool

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Holds every available Tool; the API and orchestrator query it.

    Tool construction failures (e.g. an optional dependency like
    deepforest not installed) are logged and skipped rather than fatal,
    so the service always comes up with whatever capabilities the
    environment supports.
    """

    def __init__(self):
        self._tools: dict[str, Tool] = {}
        self._errors: dict[str, str] = {}

    def register(self, factory) -> None:
        try:
            tool = factory()
        except Exception as exc:  # noqa: BLE001 - degrade, don't die
            name = getattr(factory, "tool_name", factory.__name__)
            logger.warning("Tool %s unavailable: %s", name, exc)
            self._errors[name] = str(exc)
            return
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}. Available: {sorted(self._tools)}")
        return self._tools[name]

    def describe(self) -> list[dict]:
        return [
            {"name": t.name, "description": t.description, "params": t.params}
            for t in self._tools.values()
        ]

    @property
    def errors(self) -> dict[str, str]:
        return dict(self._errors)


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()

    def _sam():
        from app.tools.segment import SegmentTool

        return SegmentTool()

    _sam.tool_name = "segment"

    def _text_segment():
        from app.tools.text_segment import TextSegmentTool

        return TextSegmentTool()

    _text_segment.tool_name = "segment_by_text"

    def _landcover():
        from app.tools.landcover import LandCoverTool

        return LandCoverTool()

    _landcover.tool_name = "classify_landcover"

    def _superres():
        from app.tools.superres import SuperResolutionTool

        return SuperResolutionTool()

    _superres.tool_name = "super_resolution"

    def _trees():
        from app.tools.trees import TreeDetectionTool

        return TreeDetectionTool()

    _trees.tool_name = "detect_trees"

    for factory in (_sam, _text_segment, _landcover, _superres, _trees):
        registry.register(factory)
    return registry
