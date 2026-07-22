import numpy as np

from app.config import settings
from app.services.raster import labelmap_to_geojson
from app.tools.base import Tool

DEFAULT_CLASSES = [
    "dense forest canopy",
    "clear-cut or bare soil",
    "low vegetation or regrowth",
    "water",
    "road or track",
    "building",
]


class LandCoverTool(Tool):
    """Classification d'occupation du sol zero-shot par CLIP.

    L'image est découpée en tuiles, chaque tuile est comparée à des
    descriptions textuelles de classes (configurables à chaud, sans
    entraînement). Produit une carte de classes vectorisée. Là où AI Edit
    impose ses classes, ici vous définissez les vôtres en langage naturel
    et pouvez ensuite fine-tuner sur vos corrections (voir /feedback)."""

    name = "classify_landcover"
    description = (
        "Classification d'occupation du sol (CLIP zero-shot, tuilé). "
        "Classes définissables par texte, sans entraînement préalable. "
        "Retourne des polygones GeoJSON étiquetés par classe."
    )
    params = {
        "classes": "liste de descriptions de classes (optionnel, défaut = forêt/coupe/…)",
        "tile": "taille de tuile en pixels (défaut 224)",
    }

    def load(self) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.model = CLIPModel.from_pretrained(settings.clip_model_id).to(settings.device)
        self.processor = CLIPProcessor.from_pretrained(settings.clip_model_id)

    def run(self, image, transform, crs, classes=None, tile=None, **_):
        class_names = classes or DEFAULT_CLASSES
        tile = int(tile or settings.landcover_tile)
        prompts = [f"a satellite image of {c}" for c in class_names]

        text_inputs = self.processor(text=prompts, return_tensors="pt", padding=True).to(
            settings.device
        )
        with self.torch.no_grad():
            text_features = self.model.get_text_features(**text_inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        h, w = image.shape[:2]
        n_rows = max(1, h // tile)
        n_cols = max(1, w // tile)
        label_map = np.zeros((h, w), dtype=np.int32)

        from PIL import Image as PILImage

        for r in range(n_rows):
            for c in range(n_cols):
                y0, y1 = r * tile, (r + 1) * tile if r < n_rows - 1 else h
                x0, x1 = c * tile, (c + 1) * tile if c < n_cols - 1 else w
                patch = PILImage.fromarray(image[y0:y1, x0:x1])
                img_inputs = self.processor(images=patch, return_tensors="pt").to(
                    settings.device
                )
                with self.torch.no_grad():
                    img_features = self.model.get_image_features(**img_inputs)
                    img_features = img_features / img_features.norm(dim=-1, keepdim=True)
                    sims = (img_features @ text_features.T).squeeze(0)
                label_map[y0:y1, x0:x1] = int(sims.argmax().item())

        return labelmap_to_geojson(label_map, class_names, transform, crs)
