from benchmark.backends.base import Backend


class GroundingDinoBackend(Backend):
    name = "grounding_dino"
    task = "detection"
    model_id = "IDEA-Research/grounding-dino-base"
    requires = ["torch", "transformers"]

    def load(self) -> None:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id).to(
            self.device
        )

    def predict(self, image, prompt="", threshold=0.3, **_):
        text = ". ".join(p.strip().lower() for p in prompt.split(",") if p.strip()) + "."
        inputs = self.processor(images=image, text=text, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        res = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=threshold,
            text_threshold=0.25,
            target_sizes=[image.shape[:2]],
        )[0]
        return {
            "boxes": res["boxes"].cpu().numpy().tolist(),
            "scores": [float(s) for s in res["scores"]],
            "labels": [str(label) for label in res["labels"]],
        }


class Owlv2Backend(Backend):
    name = "owlv2"
    task = "detection"
    model_id = "google/owlv2-base-patch16-ensemble"
    requires = ["torch", "transformers"]

    def load(self) -> None:
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = Owlv2Processor.from_pretrained(self.model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(self.model_id).to(self.device)

    def predict(self, image, prompt="", threshold=0.3, **_):
        queries = [p.strip() for p in prompt.split(",") if p.strip()]
        inputs = self.processor(text=[queries], images=image, return_tensors="pt").to(
            self.device
        )
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        target_sizes = self.torch.tensor([image.shape[:2]]).to(self.device)
        res = self.processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=threshold
        )[0]
        return {
            "boxes": res["boxes"].cpu().numpy().tolist(),
            "scores": [float(s) for s in res["scores"]],
            "labels": [queries[i] for i in res["labels"].cpu().numpy()],
        }
