import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Sample:
    image_path: str
    # detection ground truth
    boxes: list = field(default_factory=list)  # [[x0,y0,x1,y1], ...]
    labels: list = field(default_factory=list)
    # classification ground truth
    label: str | None = None


def load_dataset(data_dir: str) -> list[Sample]:
    """Load a benchmark dataset from a directory.

    Expects an `annotations.json` next to the images:

        [
          {"image": "a.tif", "boxes": [[x0,y0,x1,y1]], "labels": ["rut"]},
          {"image": "b.tif", "label": "forest"}
        ]

    Ground truth is optional: without boxes/label a sample is still run in
    "smoke" mode (timing + output counts, no accuracy metrics).
    """
    root = Path(data_dir)
    ann_path = root / "annotations.json"
    if ann_path.exists():
        records = json.loads(ann_path.read_text())
    else:
        # No annotations: benchmark every image file in smoke mode.
        records = [
            {"image": p.name}
            for p in sorted(root.iterdir())
            if p.suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
        ]

    samples = []
    for rec in records:
        samples.append(
            Sample(
                image_path=str(root / rec["image"]),
                boxes=rec.get("boxes", []),
                labels=rec.get("labels", []),
                label=rec.get("label"),
            )
        )
    return samples
