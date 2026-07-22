"""Génère des jeux de données synthétiques pour faire tourner le banc d'essai.

Les images sont *procédurales*, pas de la vraie imagerie satellite : elles
servent à valider la chaîne complète (chargement, backends, métriques,
rapport) et à mesurer des latences, pas à juger la qualité réelle d'un
modèle. Voir la section « Limites » du README.

    python -m benchmark.make_testdata                 # tout, dans data/
    python -m benchmark.make_testdata --out data --n 8 --size 512

Produit deux dossiers exploitables tels quels :

    data/bench_landcover/   classification (label par image)
    data/bench_ruts/        détection (boîtes englobantes)
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# Classes de la tâche classification, dans la langue des prompts du banc.
LANDCOVER_CLASSES = ["forêt dense", "coupe rase", "eau", "chemin", "bâtiment"]


def _fbm(rng: np.random.Generator, size: int, octaves: int = 6) -> np.ndarray:
    """Bruit fractal dans [0,1] : somme d'octaves de bruit de valeur lissé.

    Chaque octave est une petite grille aléatoire agrandie en bicubique, ce
    qui donne un grain naturel sans dépendance à une lib de bruit.
    """
    out = np.zeros((size, size), np.float32)
    amp, total = 1.0, 0.0
    for octave in range(octaves):
        res = 2 ** (octave + 1)
        grid = (rng.random((res, res)) * 255).astype(np.uint8)
        layer = Image.fromarray(grid).resize((size, size), Image.BICUBIC)
        out += amp * (np.asarray(layer, np.float32) / 255.0)
        total += amp
        amp *= 0.5
    return out / total


def _mix(noise: np.ndarray, lo: tuple, hi: tuple) -> np.ndarray:
    """Interpole une rampe de couleur RGB le long du bruit."""
    n = noise[..., None]
    return (np.array(lo, np.float32) * (1 - n) + np.array(hi, np.float32) * n)


def _speckle(rgb: np.ndarray, rng, count: int, radius: int, color, jitter=25):
    """Sème de petites taches (houppiers, souches, cailloux)."""
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    size = rgb.shape[0]
    for _ in range(count):
        x, y = rng.integers(0, size, 2)
        r = max(1, int(rng.integers(1, radius + 1)))
        shade = tuple(
            int(np.clip(c + rng.integers(-jitter, jitter + 1), 0, 255)) for c in color
        )
        draw.ellipse([x - r, y - r, x + r, y + r], fill=shade)
    return np.asarray(img)


def _wander(rng, size: int, thickness: int):
    """Trace une polyligne sinueuse traversant l'image ; renvoie (points, bbox)."""
    horizontal = bool(rng.integers(0, 2))
    steps = 12
    drift = rng.normal(0, size * 0.06, steps).cumsum()
    start = rng.integers(size // 5, 4 * size // 5)
    along = np.linspace(0, size, steps)
    across = np.clip(start + drift, thickness, size - thickness)

    points = (
        list(zip(along, across)) if horizontal else list(zip(across, along))
    )
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    half = thickness / 2 + 1
    bbox = [
        float(max(0, min(xs) - half)),
        float(max(0, min(ys) - half)),
        float(min(size, max(xs) + half)),
        float(min(size, max(ys) + half)),
    ]
    return [(float(x), float(y)) for x, y in points], bbox


# --- Scènes ---------------------------------------------------------------


def scene_forest(rng, size):
    canopy = _fbm(rng, size, 6)
    rgb = _mix(canopy, (28, 52, 26), (74, 118, 58)).astype(np.uint8)
    return _speckle(rgb, rng, count=size * 2, radius=3, color=(46, 84, 40))


def scene_clearcut(rng, size):
    ground = _fbm(rng, size, 5)
    rgb = _mix(ground, (118, 100, 68), (186, 166, 124)).astype(np.uint8)
    rgb = _speckle(rgb, rng, count=size // 2, radius=2, color=(92, 74, 52))
    # Andains : traînées de rémanents laissées par l'exploitation.
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    for _ in range(rng.integers(2, 5)):
        pts, _ = _wander(rng, size, thickness=6)
        draw.line(pts, fill=(96, 88, 58), width=int(rng.integers(4, 9)), joint="curve")
    return np.asarray(img.filter(ImageFilter.SMOOTH))


def scene_water(rng, size):
    ripples = _fbm(rng, size, 3)
    rgb = _mix(ripples, (18, 42, 66), (44, 88, 122)).astype(np.uint8)
    return np.asarray(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(1.5)))


def scene_path(rng, size):
    rgb = scene_forest(rng, size)
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    pts, _ = _wander(rng, size, thickness=10)
    draw.line(pts, fill=(178, 158, 116), width=int(rng.integers(7, 13)), joint="curve")
    return np.asarray(img.filter(ImageFilter.SMOOTH))


def scene_building(rng, size):
    ground = _fbm(rng, size, 4)
    rgb = _mix(ground, (128, 120, 104), (176, 168, 148)).astype(np.uint8)
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    for _ in range(rng.integers(3, 7)):
        w, h = rng.integers(size // 12, size // 5, 2)
        x, y = rng.integers(0, size - max(w, h), 2)
        tone = int(rng.integers(150, 215))
        draw.rectangle([x, y, x + w, y + h], fill=(tone, tone - 8, tone - 18))
        draw.rectangle([x, y, x + w, y + h], outline=(70, 68, 66), width=2)
    return np.asarray(img)


SCENES = {
    "forêt dense": scene_forest,
    "coupe rase": scene_clearcut,
    "eau": scene_water,
    "chemin": scene_path,
    "bâtiment": scene_building,
}


def scene_ruts(rng, size):
    """Coupe rase parcourue d'ornières ; renvoie (image, boîtes, labels)."""
    rgb = scene_clearcut(rng, size)
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    boxes, labels = [], []
    for _ in range(rng.integers(1, 4)):
        thickness = int(rng.integers(8, 15))
        pts, bbox = _wander(rng, size, thickness)
        # Ornière : sillon sombre gorgé d'eau, bordé de terre remuée.
        draw.line(pts, fill=(122, 104, 76), width=thickness + 6, joint="curve")
        draw.line(pts, fill=(58, 48, 38), width=thickness, joint="curve")
        boxes.append([round(v, 1) for v in bbox])
        labels.append("ornière")
    return np.asarray(img.filter(ImageFilter.SMOOTH)), boxes, labels


# --- Écriture des jeux ----------------------------------------------------


def build_landcover(out_dir: Path, n_per_class: int, size: int, seed: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    records = []
    for label in LANDCOVER_CLASSES:
        slug = (
            label.replace("ê", "e").replace("â", "a").replace(" ", "_")
        )
        for i in range(n_per_class):
            name = f"{slug}_{i:02d}.png"
            Image.fromarray(SCENES[label](rng, size)).save(out_dir / name)
            records.append({"image": name, "label": label})
    (out_dir / "annotations.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return len(records)


def build_ruts(out_dir: Path, n: int, size: int, seed: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 1)
    records = []
    for i in range(n):
        name = f"orniere_{i:02d}.png"
        image, boxes, labels = scene_ruts(rng, size)
        Image.fromarray(image).save(out_dir / name)
        records.append({"image": name, "boxes": boxes, "labels": labels})
    (out_dir / "annotations.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return len(records)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", default="data", help="Dossier racine de sortie")
    parser.add_argument("--n", type=int, default=6, help="Images par classe / scène")
    parser.add_argument("--size", type=int, default=512, help="Côté des images en pixels")
    parser.add_argument("--seed", type=int, default=0, help="Graine (reproductibilité)")
    args = parser.parse_args()

    root = Path(args.out)
    n_lc = build_landcover(root / "bench_landcover", args.n, args.size, args.seed)
    n_ruts = build_ruts(root / "bench_ruts", args.n, args.size, args.seed)

    print(f"{n_lc} images de classification -> {root / 'bench_landcover'}")
    print(f"{n_ruts} images de détection     -> {root / 'bench_ruts'}")
    print(
        "\nPour lancer le banc :\n"
        f"  python -m benchmark.run --task classification --data {root / 'bench_landcover'} \\\n"
        f'      --classes "{",".join(LANDCOVER_CLASSES)}"\n'
        f"  python -m benchmark.run --task detection --data {root / 'bench_ruts'} \\\n"
        '      --prompt "ornière"'
    )


if __name__ == "__main__":
    main()
