import numpy as np
import rasterio
from rasterio.features import shapes as rio_shapes
from rasterio.warp import transform_geom


def load_image(path: str):
    """Read a raster (GeoTIFF or plain PNG/JPG) as an RGB uint8 array.

    Returns (image, transform, crs). transform/crs are the rasterio
    identity transform and None when the file carries no georeferencing.
    """
    with rasterio.open(path) as src:
        arr = src.read()
        transform = src.transform
        crs = src.crs

    if arr.shape[0] == 1:
        arr = np.repeat(arr, 3, axis=0)
    image = np.transpose(arr[:3], (1, 2, 0))
    if image.dtype != np.uint8:
        image = _stretch_to_uint8(image)
    return image, transform, crs


def _stretch_to_uint8(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    lo, hi = np.percentile(image, 2), np.percentile(image, 98)
    image = np.clip((image - lo) / max(hi - lo, 1e-6), 0, 1)
    return (image * 255).astype(np.uint8)


def mask_to_geojson(mask: np.ndarray, transform, crs) -> dict:
    """Vectorize a boolean mask into a GeoJSON FeatureCollection.

    Coordinates are reprojected to EPSG:4326 when the source raster is
    georeferenced; otherwise features keep raw pixel coordinates and
    `coordinate_system` is set to "pixel" so callers don't mistake them
    for real-world coordinates.
    """
    features = []
    for geom, _value in rio_shapes(mask.astype("uint8"), mask=mask.astype(bool), transform=transform):
        if crs is not None:
            geom = transform_geom(crs, "EPSG:4326", geom)
        features.append({"type": "Feature", "geometry": geom, "properties": {}})

    return {
        "type": "FeatureCollection",
        "features": features,
        "coordinate_system": "EPSG:4326" if crs is not None else "pixel",
    }
