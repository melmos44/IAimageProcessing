import os


def _default_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class Settings:
    sam2_model_id: str = os.getenv("SAM2_MODEL_ID", "facebook/sam2-hiera-large")
    grounding_dino_model_id: str = os.getenv(
        "GROUNDING_DINO_MODEL_ID", "IDEA-Research/grounding-dino-base"
    )
    clip_model_id: str = os.getenv("CLIP_MODEL_ID", "openai/clip-vit-large-patch14")
    sr_model_id: str = os.getenv("SR_MODEL_ID", "caidas/swin2SR-classical-sr-x2-64")
    device: str = os.getenv("DEVICE") or _default_device()
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    # Directory where user feedback/corrections accumulate for later fine-tuning.
    feedback_dir: str = os.getenv("FEEDBACK_DIR", "data/feedback")
    # Detection threshold for open-vocabulary detection.
    detection_threshold: float = float(os.getenv("DETECTION_THRESHOLD", "0.3"))
    # Tile size for land-cover classification (pixels).
    landcover_tile: int = int(os.getenv("LANDCOVER_TILE", "224"))


settings = Settings()
