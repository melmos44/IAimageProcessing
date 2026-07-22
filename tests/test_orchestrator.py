import pytest

from app.orchestrator import route


@pytest.mark.parametrize(
    "instruction,expected_tool",
    [
        ("Détecte les ornières sur cette image", "segment_by_text"),
        ("segmente les andains", "segment_by_text"),
        ("segmente tout", "segment"),
        ("classifie l'occupation du sol", "classify_landcover"),
        ("améliore la résolution de l'image", "super_resolution"),
        ("compte les arbres", "detect_trees"),
        ("détecte les houppiers", "detect_trees"),
    ],
)
def test_route_picks_expected_tool(instruction, expected_tool):
    assert route(instruction).tool == expected_tool


def test_text_segment_extracts_target():
    decision = route("détecte les ornières sur cette image")
    assert decision.tool == "segment_by_text"
    assert "ornières" in decision.params["prompt"]
    # Stopwords like "sur", "cette", "image" must be stripped.
    assert "image" not in decision.params["prompt"]


def test_auto_mode_when_segment_without_target():
    decision = route("segmente automatiquement")
    assert decision.tool == "segment"
    assert decision.params.get("mode") == "auto"


def test_unknown_instruction_falls_back_to_auto_segment():
    decision = route("bonjour")
    assert decision.tool == "segment"
    assert decision.confidence < 0.5
