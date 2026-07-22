import numpy as np

from app.config import settings
from app.services.raster import mask_to_geojson
from app.tools.base import Tool


class TextSegmentTool(Tool):
    """Segmentation open-vocabulary : Grounding DINO localise depuis un
    prompt texte, SAM2 affine le contour. Permet 'segmente les andains'
    sans aucun clic ni entraînement — ce que fait AI Segmentation, mais
    piloté par le langage et 100% local."""

    name = "segment_by_text"
    description = (
        "Segmentation par description textuelle (Grounding DINO + SAM2). "
        "Donnez un ou plusieurs termes ('rut', 'windrow', 'tree'); l'outil "
        "détecte puis segmente chaque instance. Retourne des polygones GeoJSON."
    )
    params = {
        "prompt": "termes séparés par des virgules, ex. 'ornière, andain'",
        "box_threshold": "seuil de confiance détection (défaut 0.3)",
    }

    def load(self) -> None:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(settings.grounding_dino_model_id)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            settings.grounding_dino_model_id
        ).to(settings.device)
        self.predictor = SAM2ImagePredictor.from_pretrained(settings.sam2_model_id)
        self.predictor.model.to(settings.device)

    def _detect(self, image, prompt, threshold):
        # Grounding DINO expects lowercase, '.'-terminated queries.
        text = ". ".join(p.strip().lower() for p in prompt.split(",") if p.strip()) + "."
        inputs = self.processor(images=image, text=text, return_tensors="pt").to(
            settings.device
        )
        with self.torch.no_grad():
            outputs = self.detector(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=threshold,
            text_threshold=0.25,
            target_sizes=[image.shape[:2]],
        )[0]
        return results["boxes"], results["labels"], results["scores"]

    def run(self, image, transform, crs, prompt="", box_threshold=None, **_):
        if not prompt.strip():
            raise ValueError("le paramètre 'prompt' est requis")
        threshold = box_threshold or settings.detection_threshold
        boxes, labels, scores = self._detect(image, prompt, threshold)

        features = []
        coordinate_system = "pixel"
        if len(boxes) > 0:
            self.predictor.set_image(image)
            boxes_np = boxes.cpu().numpy()
            masks, _, _ = self.predictor.predict(box=boxes_np, multimask_output=False)
            # SAM2 returns (N, 1, H, W) for N boxes, or (1, H, W) for one.
            masks = np.asarray(masks)
            if masks.ndim == 3:
                masks = masks[None, ...]
            for mask, label, score in zip(masks, labels, scores):
                fc = mask_to_geojson(mask[0].astype(bool), transform, crs)
                coordinate_system = fc["coordinate_system"]
                for feature in fc["features"]:
                    feature["properties"]["label"] = str(label)
                    feature["properties"]["score"] = float(score)
                    features.append(feature)
        return {
            "type": "FeatureCollection",
            "features": features,
            "coordinate_system": coordinate_system,
            "prompt": prompt,
        }
