# IA Image Processing — service de segmentation auto-hébergé

Première brique d'un agent de traitement d'images et de télédétection forestière
qui tourne entièrement sur votre propre serveur : segmenter une image (satellite,
drone, orthophoto) par clic ou automatiquement, et récupérer le résultat en
polygones géoréférencés (GeoJSON), directement exploitable dans QGIS ou tout
autre SIG.

Équivalent auto-hébergé de la fonctionnalité "AI Segmentation" — moteur :
[SAM 2](https://github.com/facebookresearch/sam2) (Meta, Apache 2.0), servi
via une API [FastAPI](https://fastapi.tiangolo.com/).

## Fonctionnement

- `POST /segment/point` — vous donnez un ou plusieurs points cliqués sur
  l'image, le modèle segmente l'objet sous ces points.
- `POST /segment/auto` — segmentation automatique de toute l'image
  ("segment everything"), un polygone par objet détecté.
- Les fichiers géoréférencés (GeoTIFF avec CRS) sont automatiquement
  reprojetés en EPSG:4326 dans la réponse. Une image sans géoréférencement
  (PNG/JPG classique) renvoie des polygones en coordonnées pixel — le champ
  `coordinate_system` de la réponse indique lequel des deux cas s'applique.

## Démarrage avec Docker (recommandé)

Nécessite un GPU NVIDIA + [nvidia-container-toolkit](https://github.com/NVIDIA/nvidia-container-toolkit) installé sur le serveur.

```bash
docker compose up --build
```

Le premier démarrage télécharge les poids SAM 2 depuis Hugging Face
(plusieurs Go) ; ils sont ensuite mis en cache dans le volume `hf-cache`
pour les redémarrages suivants.

## Démarrage local (sans Docker)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision  # adapter cu121 à votre version CUDA
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Exemples d'appel

```bash
# Santé du service
curl http://localhost:8000/health

# Segmentation par point (x, y en pixels dans l'image)
curl -X POST http://localhost:8000/segment/point \
  -F "file=@parcelle.tif" \
  -F 'points=[[512, 380]]' \
  -F 'labels=[1]'

# Segmentation automatique de toute l'image
curl -X POST http://localhost:8000/segment/auto -F "file=@parcelle.tif"
```

## Configuration

Variables d'environnement (voir `.env.example`) :

| Variable | Défaut | Description |
|---|---|---|
| `SAM2_MODEL_ID` | `facebook/sam2-hiera-large` | Checkpoint SAM 2 chargé depuis Hugging Face Hub |
| `DEVICE` | `cuda` si disponible, sinon `cpu` | Device d'inférence |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | Écoute du serveur (usage local hors Docker) |

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Les tests couvrent la logique de vectorisation raster → GeoJSON
(`tests/test_raster.py`) sans nécessiter de GPU ni de téléchargement de
poids. Le chemin d'inférence SAM 2 lui-même se valide en interrogeant
`/health` puis `/segment/point` une fois le service démarré.

## Feuille de route

Ce dépôt commence par la segmentation (la brique la plus simple à livrer et
la base des suivantes). Prochaines briques prévues, chacune comme un
"outil" séparé qu'un orchestrateur (VLM) pourra appeler selon la requête :

- **Édition/analyse par prompt** — classification d'occupation du sol,
  détection de changement, super-résolution — équivalent auto-hébergé de
  "AI Edit".
- **Modèles spécialisés forestiers** — détection de houppiers (DeepForest),
  segmentation fine-tunée sur des classes spécifiques (ornières, andains)
  une fois des données annotées disponibles.
- **Orchestrateur** — un VLM (ex. Qwen2.5-VL) qui reçoit la requête en
  langage naturel et route vers le bon service.
