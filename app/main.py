import json
import os
import tempfile
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse

from app.config import settings
from app.models.sam import SegmentationModel
from app.services import raster
from app.services.segmentation import auto_masks_to_geojson, point_mask_to_geojson


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = SegmentationModel(settings.sam2_model_id, settings.device)
    yield


app = FastAPI(title="IA Image Processing — Segmentation", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "device": settings.device, "model": settings.sam2_model_id}


async def _save_upload(file: UploadFile) -> str:
    suffix = os.path.splitext(file.filename or "")[1] or ".tif"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        return tmp.name


@app.post("/segment/point")
async def segment_point(
    file: UploadFile = File(..., description="GeoTIFF or plain image (PNG/JPG)"),
    points: str = Form(..., description='JSON list of [x, y] pixel coordinates, e.g. "[[512, 380]]"'),
    labels: str = Form(
        default="", description='JSON list of 1 (foreground) / 0 (background), same length as points'
    ),
):
    points_arr = np.array(json.loads(points), dtype=np.float32)
    labels_arr = (
        np.array(json.loads(labels), dtype=np.int32)
        if labels
        else np.ones(len(points_arr), dtype=np.int32)
    )

    tmp_path = await _save_upload(file)
    try:
        image, transform, crs = raster.load_image(tmp_path)
        mask = app.state.model.segment_from_points(image, points_arr, labels_arr)
        geojson = point_mask_to_geojson(mask, transform, crs)
    finally:
        os.remove(tmp_path)

    return JSONResponse(geojson)


@app.post("/segment/auto")
async def segment_auto(file: UploadFile = File(..., description="GeoTIFF or plain image (PNG/JPG)")):
    tmp_path = await _save_upload(file)
    try:
        image, transform, crs = raster.load_image(tmp_path)
        masks = app.state.model.segment_auto(image)
        geojson = auto_masks_to_geojson(masks, transform, crs)
    finally:
        os.remove(tmp_path)

    return JSONResponse(geojson)
