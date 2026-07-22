"""Fine-tuning de la classification d'occupation du sol sur vos corrections.

Ce script transforme les corrections capturées via l'endpoint /feedback
(dossier FEEDBACK_DIR) en un jeu d'entraînement, puis entraîne un petit
classifieur de tuiles au-dessus des features CLIP figées. C'est la boucle
d'amélioration continue : plus vous corrigez, meilleur devient le modèle
sur VOTRE imagerie — ce qu'un service cloud fermé ne permet pas.

Usage :
    python -m training.finetune_landcover --epochs 20 --out models/landcover_head.pt

Prérequis : les enregistrements de feedback doivent contenir, pour chaque
tuile corrigée, l'image (ou un chemin) et la classe attendue. Adaptez
`load_records()` au format exact que votre UI envoie.
"""

import argparse
import json
from pathlib import Path

from app.config import settings


def load_records(feedback_dir: str) -> list[dict]:
    root = Path(feedback_dir) / "classify_landcover"
    if not root.exists():
        return []
    records = []
    for path in sorted(root.glob("*.json")):
        records.append(json.loads(path.read_text()))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feedback-dir", default=settings.feedback_dir)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", default="models/landcover_head.pt")
    args = parser.parse_args()

    records = load_records(args.feedback_dir)
    if not records:
        print(
            f"Aucune correction trouvée dans {args.feedback_dir}/classify_landcover. "
            "Corrigez des classifications via l'endpoint /feedback d'abord."
        )
        return

    print(f"{len(records)} corrections chargées.")

    import torch
    from torch import nn
    from transformers import CLIPModel, CLIPProcessor

    device = settings.device
    clip = CLIPModel.from_pretrained(settings.clip_model_id).to(device).eval()
    processor = CLIPProcessor.from_pretrained(settings.clip_model_id)
    from PIL import Image

    # Build (feature, label) pairs from CLIP image embeddings of corrected tiles.
    classes = sorted({r["correction"]["class"] for r in records})
    class_to_id = {c: i for i, c in enumerate(classes)}
    feats, labels = [], []
    with torch.no_grad():
        for r in records:
            corr = r["correction"]
            img = Image.open(corr["tile_path"]).convert("RGB")
            inputs = processor(images=img, return_tensors="pt").to(device)
            emb = clip.get_image_features(**inputs)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            feats.append(emb.squeeze(0).cpu())
            labels.append(class_to_id[corr["class"]])

    X = torch.stack(feats)
    y = torch.tensor(labels)
    head = nn.Linear(X.shape[1], len(classes))
    optimizer = torch.optim.Adam(head.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        optimizer.zero_grad()
        loss = loss_fn(head(X), y)
        loss.backward()
        optimizer.step()
        print(f"epoch {epoch + 1}/{args.epochs} - loss {loss.item():.4f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": head.state_dict(), "classes": classes}, out_path)
    print(f"Tête de classification sauvegardée dans {out_path}")


if __name__ == "__main__":
    main()
