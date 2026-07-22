from app.registry import ToolRegistry, build_default_registry
from app.tools.base import Tool


class DummyTool(Tool):
    name = "dummy"
    description = "test"

    def load(self):
        self.loaded_flag = True

    def run(self, image, transform, crs, **kwargs):
        return {"ok": True, "kwargs": kwargs}


def test_lazy_load_happens_once():
    tool = DummyTool()
    assert not tool._loaded
    tool(image=None, transform=None, crs=None)
    assert tool._loaded


def test_registry_skips_failing_factory():
    reg = ToolRegistry()

    def broken():
        raise RuntimeError("missing dependency")

    broken.tool_name = "broken"
    reg.register(broken)

    assert "broken" in reg.errors
    assert reg.describe() == []


def test_registry_get_unknown_raises():
    reg = ToolRegistry()
    try:
        reg.get("nope")
        assert False, "expected KeyError"
    except KeyError as exc:
        assert "Unknown tool" in str(exc)


def test_default_registry_reports_manifest_or_errors():
    # Without heavy deps installed the tools land in `errors`, not `describe`.
    # Either way the registry must build and every entry be accounted for.
    reg = build_default_registry()
    described = {t["name"] for t in reg.describe()}
    errored = set(reg.errors)
    expected = {
        "segment",
        "segment_by_text",
        "classify_landcover",
        "super_resolution",
        "detect_trees",
    }
    assert expected == described | errored
