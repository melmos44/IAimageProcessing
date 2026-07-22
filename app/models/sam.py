import numpy as np
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.sam2_image_predictor import SAM2ImagePredictor


class SegmentationModel:
    """Wraps SAM2 for point-prompted and automatic ("segment everything") use.

    Weights are pulled from the Hugging Face Hub on first use and cached
    under HF_HOME (see the hf-cache volume in docker-compose.yml) so
    restarts don't re-download several GB of checkpoints.
    """

    def __init__(self, model_id: str, device: str):
        self.predictor = SAM2ImagePredictor.from_pretrained(model_id)
        self.predictor.model.to(device)
        self.mask_generator = SAM2AutomaticMaskGenerator(self.predictor.model)

    def segment_from_points(
        self, image: np.ndarray, points: np.ndarray, labels: np.ndarray
    ) -> np.ndarray:
        self.predictor.set_image(image)
        masks, scores, _ = self.predictor.predict(
            point_coords=points, point_labels=labels, multimask_output=True
        )
        return masks[int(np.argmax(scores))]

    def segment_auto(self, image: np.ndarray) -> list[dict]:
        return self.mask_generator.generate(image)
