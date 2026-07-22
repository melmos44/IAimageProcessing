from app.services.raster import mask_to_geojson


def point_mask_to_geojson(mask, transform, crs) -> dict:
    return mask_to_geojson(mask, transform, crs)


def auto_masks_to_geojson(masks: list[dict], transform, crs) -> dict:
    features = []
    coordinate_system = "pixel"
    for m in masks:
        fc = mask_to_geojson(m["segmentation"], transform, crs)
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
