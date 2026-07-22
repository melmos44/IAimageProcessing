import numpy as np
from rasterio.crs import CRS
from rasterio.transform import from_origin

from app.services.raster import (
    array_to_png_base64,
    labelmap_to_geojson,
    mask_to_geojson,
    scale_transform,
)
from app.services.segmentation import auto_masks_to_geojson


def _sample_mask():
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:5, 2:5] = True
    return mask


def test_mask_to_geojson_with_crs_reprojects_to_4326():
    transform = from_origin(0, 10, 1, 1)
    crs = CRS.from_epsg(3857)

    result = mask_to_geojson(_sample_mask(), transform, crs)

    assert result["type"] == "FeatureCollection"
    assert result["coordinate_system"] == "EPSG:4326"
    assert len(result["features"]) >= 1
    assert result["features"][0]["geometry"]["type"] == "Polygon"


def test_mask_to_geojson_without_crs_keeps_pixel_coordinates():
    transform = from_origin(0, 10, 1, 1)

    result = mask_to_geojson(_sample_mask(), transform, crs=None)

    assert result["coordinate_system"] == "pixel"
    assert len(result["features"]) >= 1


def test_auto_masks_to_geojson_merges_multiple_masks():
    transform = from_origin(0, 10, 1, 1)
    mask_a = np.zeros((10, 10), dtype=bool)
    mask_a[0:2, 0:2] = True
    mask_b = np.zeros((10, 10), dtype=bool)
    mask_b[6:8, 6:8] = True
    masks = [
        {"segmentation": mask_a, "area": 4, "stability_score": 0.98},
        {"segmentation": mask_b, "area": 4, "stability_score": 0.95},
    ]

    result = auto_masks_to_geojson(masks, transform, crs=None)

    assert result["coordinate_system"] == "pixel"
    assert len(result["features"]) == 2
    assert {f["properties"]["area_px"] for f in result["features"]} == {4}


def test_labelmap_to_geojson_tags_each_class():
    from rasterio.transform import IDENTITY

    label_map = np.zeros((10, 10), dtype=np.int32)
    label_map[0:5, :] = 0
    label_map[5:10, :] = 1
    classes = ["forest", "clear-cut"]

    result = labelmap_to_geojson(label_map, classes, transform=IDENTITY, crs=None)

    assert result["classes"] == classes
    found = {f["properties"]["class"] for f in result["features"]}
    assert found == {"forest", "clear-cut"}


def test_scale_transform_halves_pixel_size_on_2x():
    transform = from_origin(0, 10, 2, 2)  # 2m pixels
    scaled = scale_transform(transform, factor=2)
    assert scaled.a == 1  # pixel width halved
    assert scaled.e == -1  # pixel height halved (north-up)


def test_scale_transform_none_passthrough():
    assert scale_transform(None, factor=2) is None


def test_array_to_png_base64_roundtrips_shape():
    import base64
    import io

    from PIL import Image

    arr = np.zeros((4, 6, 3), dtype=np.uint8)
    arr[:, :, 0] = 255
    encoded = array_to_png_base64(arr)
    decoded = Image.open(io.BytesIO(base64.b64decode(encoded)))
    assert decoded.size == (6, 4)
