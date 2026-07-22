import os

import torch


class Settings:
    sam2_model_id: str = os.getenv("SAM2_MODEL_ID", "facebook/sam2-hiera-large")
    device: str = os.getenv("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))


settings = Settings()
