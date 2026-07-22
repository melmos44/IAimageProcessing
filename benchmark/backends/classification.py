from benchmark.backends.base import Backend


class _CLIPLikeBackend(Backend):
    """Shared logic for CLIP-family scene classifiers via transformers.

    Given candidate class names as text, embed image + prompts and pick the
    highest-similarity class. Subclasses only vary the model id and prompt
    template.
    """

    task = "classification"
    requires = ["torch", "transformers"]
    prompt_template = "a satellite image of {}"

    def load(self) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModel.from_pretrained(self.model_id).to(self.device)

    def predict(self, image, classes=None, **_):
        classes = classes or ["forest", "clear-cut", "water", "road", "building"]
        prompts = [self.prompt_template.format(c) for c in classes]
        from PIL import Image as PILImage

        pil = PILImage.fromarray(image)
        inputs = self.processor(
            text=prompts, images=pil, return_tensors="pt", padding=True
        ).to(self.device)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits_per_image.softmax(dim=-1).squeeze(0)
        scores = {c: float(logits[i]) for i, c in enumerate(classes)}
        best = max(scores, key=scores.get)
        return {"label": best, "scores": scores}


class ClipBackend(_CLIPLikeBackend):
    name = "clip"
    model_id = "openai/clip-vit-large-patch14"


class SiglipBackend(_CLIPLikeBackend):
    name = "siglip"
    model_id = "google/siglip-large-patch16-256"


class RemoteClipBackend(Backend):
    """RemoteCLIP : CLIP spécialisé télédétection, via open_clip.

    C'est le backend le plus pertinent pour de l'imagerie satellite, mais il
    passe par open_clip (pas transformers) et par un checkpoint téléchargé
    depuis le Hub, d'où une implémentation distincte."""

    name = "remoteclip"
    task = "classification"
    model_id = "ViT-L-14"
    requires = ["torch", "open_clip", "huggingface_hub"]
    checkpoint_repo = "chendelong/RemoteCLIP"

    def load(self) -> None:
        import open_clip
        import torch
        from huggingface_hub import hf_hub_download

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(self.model_id)
        ckpt = hf_hub_download(
            self.checkpoint_repo, f"RemoteCLIP-{self.model_id}.pt"
        )
        self.model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(self.model_id)

    def predict(self, image, classes=None, **_):
        classes = classes or ["forest", "clear-cut", "water", "road", "building"]
        from PIL import Image as PILImage

        pil = PILImage.fromarray(image)
        img_tensor = self.preprocess(pil).unsqueeze(0).to(self.device)
        text_tokens = self.tokenizer(
            [f"a satellite photo of {c}" for c in classes]
        ).to(self.device)
        with self.torch.no_grad():
            img_feat = self.model.encode_image(img_tensor)
            txt_feat = self.model.encode_text(text_tokens)
            img_feat /= img_feat.norm(dim=-1, keepdim=True)
            txt_feat /= txt_feat.norm(dim=-1, keepdim=True)
            sims = (img_feat @ txt_feat.T).softmax(dim=-1).squeeze(0)
        scores = {c: float(sims[i]) for i, c in enumerate(classes)}
        best = max(scores, key=scores.get)
        return {"label": best, "scores": scores}
