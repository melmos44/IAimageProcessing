from pydantic import BaseModel, Field


class ToolInfo(BaseModel):
    name: str
    description: str
    params: dict[str, str] = {}


class ToolsResponse(BaseModel):
    tools: list[ToolInfo]
    unavailable: dict[str, str] = Field(
        default_factory=dict,
        description="Outils non chargés et la raison (dépendance manquante, etc.)",
    )


class AgentDecision(BaseModel):
    tool: str
    params: dict = {}
    confidence: float
    rationale: str


class FeedbackRequest(BaseModel):
    tool: str = Field(..., description="Outil concerné par la correction")
    correction: dict = Field(..., description="GeoJSON corrigé ou labels attendus")
    image_name: str | None = None


class FeedbackResponse(BaseModel):
    saved: str
    stats: dict[str, int]
