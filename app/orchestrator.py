import re
from dataclasses import dataclass, field


@dataclass
class Decision:
    tool: str
    params: dict = field(default_factory=dict)
    confidence: float = 0.0
    rationale: str = ""


# Keyword → tool routing. Ordered by specificity: the first rule whose
# trigger words match the instruction wins. This is deliberately a plain
# rule engine so it runs with zero extra model weight; `route()` is the
# single seam where a VLM router (e.g. Qwen2.5-VL) can be dropped in later
# without touching the API layer.
_RULES = [
    (
        "detect_trees",
        ["arbre", "arbres", "tree", "trees", "houppier", "houppiers", "canopée", "canopy"],
    ),
    (
        "classify_landcover",
        ["classif", "occupation du sol", "land cover", "landcover", "land use", "cartograph"],
    ),
    (
        "super_resolution",
        ["super", "résolution", "resolution", "upscal", "agrandi", "améliore la qualité", "netteté"],
    ),
]

_TEXT_SEGMENT_TRIGGERS = ["segment", "détecte", "detecte", "detect", "trouve", "repère", "repere"]
_AUTO_TRIGGERS = ["tout", "everything", "automatique", "auto", "chaque objet"]

# Verbs/fillers stripped when extracting the target object of a text segmentation.
_STOPWORDS = {
    "segmente", "segment", "segmenter", "détecte", "detecte", "detect", "trouve",
    "repère", "repere", "les", "le", "la", "des", "de", "du", "l", "un", "une",
    "moi", "sur", "cette", "image", "l'image", "dans", "the", "on", "in", "me",
    "all", "please", "stp", "svp",
}


def _extract_object(instruction: str) -> str:
    tokens = re.findall(r"[\wàâäéèêëîïôöùûüç'-]+", instruction.lower())
    kept = [t for t in tokens if t not in _STOPWORDS]
    return " ".join(kept).strip()


def route(instruction: str) -> Decision:
    """Map a natural-language instruction to a tool + parameters."""
    text = instruction.lower()

    for tool, triggers in _RULES:
        if any(t in text for t in triggers):
            return Decision(
                tool=tool,
                confidence=0.8,
                rationale=f"Mots-clés reconnus pour '{tool}'.",
            )

    if any(t in text for t in _TEXT_SEGMENT_TRIGGERS):
        if any(t in text for t in _AUTO_TRIGGERS):
            return Decision(
                tool="segment",
                params={"mode": "auto"},
                confidence=0.75,
                rationale="Demande de segmentation globale/automatique.",
            )
        target = _extract_object(instruction)
        if target:
            return Decision(
                tool="segment_by_text",
                params={"prompt": target},
                confidence=0.7,
                rationale=f"Segmentation par texte de : '{target}'.",
            )
        return Decision(
            tool="segment",
            params={"mode": "auto"},
            confidence=0.5,
            rationale="Segmentation demandée sans cible explicite → mode auto.",
        )

    return Decision(
        tool="segment",
        params={"mode": "auto"},
        confidence=0.2,
        rationale="Aucune règle nette ; repli sur la segmentation automatique.",
    )
