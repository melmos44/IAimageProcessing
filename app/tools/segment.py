import numpy as np

from app.config import settings
from app.services.raster import mask_to_geojson
from app.tools.base import Tool


class SegmentTool(Tool):
    name = "segment"
    description = (
        "Segmentation interactive (SAM2) : par points cliqués (mode 'point') "
        "ou automatique sur toute l'image (mode 'auto'). Retourne des polygones GeoJSON."
    )
    params = {
        "mode": "'point' ou 'auto'",
        "points": "liste de [x, y] pixels (mode point)",
        "labels": "liste de 1/0 par point, 1=objet, 0=fond (mode point, optionnel)",
    }

    def load(self) -> None:
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.predictor = SAM2ImagePredictor.from_pretrained(settings.sam2_model_id)
        self.predictor.model.to(settings.device)
        self.mask_generator = SAM2AutomaticMaskGenerator(self.predictor.model)

    def run(self, image, transform, crs, mode="auto", points=None, labels=None, **_):
        if mode == "point":
            if not points:
                raise ValueError("mode 'point' requiert le paramètre 'points'")
            pts = np.asarray(points, dtype=np.float32)
            lbl = (
                np.asarray(labels, dtype=np.int32)
                if labels
                else np.ones(len(pts), dtype=np.int32)
            )
            self.predictor.set_image(image)
            masks, scores, _ = self.predictor.predict(
                point_coords=pts, point_labels=lbl, multimask_output=True
            )
            best = masks[int(np.argmax(scores))]
            return mask_to_geojson(best.astype(bool), transform, crs)

        results = self.mask_generator.generate(image)
        features = []
        coordinate_system = "pixel"
        for m in results:
            fc = mask_to_geojson(m["segmentation"].astype(bool), transform, crs)
            coordinate_system = fc["coordinate_system"]
            for feature in fc["features"]:
                feature["properties"]["area_px"] = m.get("area")
                feature["properties"]["stability_score"] = m.get("stability_score")
                features.append(feature)
        return {
            "type": "FeatureCollection",
            "features": features,
            "coordinate_system": coordinate_system,
        }
