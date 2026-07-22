"""Banc d'essai : compare les modèles de télédétection sur VOS images.

Exemples
--------
Détection open-vocabulary (Grounding DINO vs OWLv2) :
    python -m benchmark.run --task detection --data data/bench_ruts \\
        --prompt "ornière, andain" --out reports/detection.md

Classification de scène (CLIP vs SigLIP vs RemoteCLIP) :
    python -m benchmark.run --task classification --data data/bench_landcover \\
        --classes "forêt dense,coupe rase,chemin,eau" --out reports/landcover.md

Le dossier --data doit contenir des images et, idéalement, un
annotations.json (voir benchmark/datasets.py) pour obtenir des métriques de
qualité. Sans annotations, le banc tourne en mode smoke (latence + comptage).

Lister les backends et leur disponibilité :
    python -m benchmark.run --list
"""

import argparse
import json
from pathlib import Path

from benchmark import report
from benchmark.datasets import load_dataset
from benchmark.registry import available_backends, catalog
from benchmark.runner import run_task


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--task", choices=["detection", "classification"])
    parser.add_argument("--data", help="Dossier d'images (+ annotations.json)")
    parser.add_argument("--prompt", default="", help="Prompt texte (tâche detection)")
    parser.add_argument("--classes", default="", help="Classes séparées par des virgules")
    parser.add_argument("--iou", type=float, default=0.5, help="Seuil IoU (detection)")
    parser.add_argument("--out", help="Chemin du rapport markdown à écrire")
    parser.add_argument("--list", action="store_true", help="Lister les backends")
    args = parser.parse_args()

    if args.list:
        print(json.dumps(catalog(), ensure_ascii=False, indent=2))
        return

    if not args.task or not args.data:
        parser.error("--task et --data sont requis (ou utilisez --list)")

    backends = available_backends(args.task)
    if not backends:
        print(
            f"Aucun backend disponible pour '{args.task}'. "
            "Installez torch + transformers (et open_clip pour RemoteCLIP)."
        )
        return

    samples = load_dataset(args.data)
    classes = [c.strip() for c in args.classes.split(",") if c.strip()] or None

    print(
        f"Tâche '{args.task}' — {len(backends)} backend(s), {len(samples)} image(s)…"
    )
    results = run_task(
        args.task,
        backends,
        samples,
        prompt=args.prompt,
        classes=classes,
        iou_thr=args.iou,
    )

    md = report.to_markdown(args.task, results)
    print("\n" + md)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md)
        out_path.with_suffix(".json").write_text(report.to_json(results))
        print(f"Rapport écrit dans {out_path} (+ .json)")


if __name__ == "__main__":
    main()
