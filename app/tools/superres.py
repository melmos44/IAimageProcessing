import numpy as np

from app.config import settings
from app.services.raster import array_to_png_base64, scale_transform
from app.tools.base import Tool


class SuperResolutionTool(Tool):
    """Super-résolution (Swin2SR). Rehausse une image basse résolution ;
    le géoréférencement de sortie est recalculé pour rester correct.
    Équivalent de l'upscaling d'AI Edit, local et open source."""

    name = "super_resolution"
    description = (
        "Super-résolution x2 (Swin2SR). Retourne l'image rehaussée (PNG base64) "
        "et le géoréférencement mis à l'échelle."
    )
    params = {}

    scale_factor = 2

    def load(self) -> None:
        import torch
        from transformers import AutoImageProcessor, Swin2SRForImageSuperResolution

        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(settings.sr_model_id)
        self.model = Swin2SRForImageSuperResolution.from_pretrained(settings.sr_model_id).to(
            settings.device
        )

    def run(self, image, transform, crs, **_):
        inputs = self.processor(images=image, return_tensors="pt").to(settings.device)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        out = outputs.reconstruction.data.squeeze().float().cpu().clamp_(0, 1).numpy()
        out = np.moveaxis(out, 0, -1)  # C,H,W -> H,W,C
        out = (out * 255.0).round().astype(np.uint8)

        new_transform = scale_transform(transform, self.scale_factor)
        return {
            "type": "raster",
            "image_png_base64": array_to_png_base64(out),
            "scale_factor": self.scale_factor,
            "size": [out.shape[1], out.shape[0]],
            "coordinate_system": "EPSG-preserved" if crs is not None else "pixel",
            "transform": list(new_transform)[:6] if new_transform is not None else None,
        }
