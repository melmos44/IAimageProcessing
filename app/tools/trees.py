import numpy as np

from app.services.raster import mask_to_geojson
from app.tools.base import Tool


class TreeDetectionTool(Tool):
    """Détection de houppiers d'arbres (DeepForest). Spécifique foresterie,
    au-delà de ce que propose TerraLab. Optionnel : si `deepforest` n'est
    pas installé, l'outil est simplement absent du registre."""

    name = "detect_trees"
    description = (
        "Détection d'arbres individuels sur imagerie RGB aérienne/drone "
        "(DeepForest). Retourne une boîte englobante par arbre, en GeoJSON."
    )
    params = {
        "patch_size": "taille de patch pour le découpage (défaut 400)",
    }

    def load(self) -> None:
        from deepforest import main as deepforest_main

        self.model = deepforest_main.deepforest()
        self.model.use_release()

    def run(self, image, transform, crs, patch_size=400, **_):
        # DeepForest expects a BGR uint8 array (OpenCV convention).
        bgr = image[:, :, ::-1].astype(np.uint8)
        boxes = self.model.predict_image(image=bgr, patch_size=patch_size)

        features = []
        coordinate_system = "EPSG:4326" if crs is not None else "pixel"
        if boxes is not None:
            for _, row in boxes.iterrows():
                mask = np.zeros(image.shape[:2], dtype=bool)
                y0, y1 = int(row["ymin"]), int(row["ymax"])
                x0, x1 = int(row["xmin"]), int(row["xmax"])
                mask[y0:y1, x0:x1] = True
                fc = mask_to_geojson(mask, transform, crs)
                coordinate_system = fc["coordinate_system"]
                for feature in fc["features"]:
                    feature["properties"]["score"] = float(row.get("score", 0.0))
                    feature["properties"]["label"] = "tree"
                    features.append(feature)
        return {
            "type": "FeatureCollection",
            "features": features,
            "coordinate_system": coordinate_system,
        }
