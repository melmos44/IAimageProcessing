# IA Image Processing — agent de télédétection auto-hébergé

Alternative **entièrement locale, open source et améliorable en continu** aux
plugins « AI Segmentation » et « AI Edit » de TerraLab. Vous fournissez une
image (satellite, drone, orthophoto) et une consigne en langage naturel
(« détecte les ornières », « classifie l'occupation du sol », « améliore la
résolution ») ; un agent choisit le bon modèle, l'exécute chez vous, et
renvoie des polygones géoréférencés ou une image traitée.

Rien ne part vers un cloud tiers : les modèles tournent sur votre serveur GPU,
vous gardez le contrôle des poids, et vous pouvez fine-tuner sur vos propres
données via une boucle de feedback intégrée.

## En quoi c'est mieux que TerraLab

| | AI Segmentation / AI Edit (TerraLab) | Ce projet |
|---|---|---|
| Exécution | Cloud propriétaire | 100% local, sur votre serveur |
| Modèles | Fermés, non fine-tunables | Ouverts, fine-tunables sur vos données |
| Segmentation par texte | ✗ | ✓ (Grounding DINO + SAM2) |
| Agent langage naturel | ✗ | ✓ (orchestrateur `/agent`) |
| Amélioration continue | ✗ | ✓ (feedback + scripts de fine-tuning) |
| Confidentialité des données | Données envoyées au cloud | Données jamais exposées |
| Extensibilité | Fermée | Registre d'outils : un fichier = un nouvel outil |

## Capacités (outils)

| Outil | Tâche | Modèle |
|---|---|---|
| `segment` | Segmentation par clic ou automatique | SAM 2 |
| `segment_by_text` | Segmentation open-vocabulary par prompt texte | Grounding DINO + SAM 2 |
| `classify_landcover` | Classification d'occupation du sol (classes définissables) | CLIP zero-shot tuilé |
| `super_resolution` | Rehaussement de résolution (×2) géoréférencé | Swin2SR |
| `detect_trees` | Détection d'arbres individuels (optionnel) | DeepForest |

Chaque outil est un `Tool` autonome dans `app/tools/`. Ajouter une capacité =
créer un fichier + l'enregistrer dans `app/registry.py`. L'API et l'agent la
découvrent automatiquement.

## Architecture

```
Image + consigne en langage naturel
        │
        ▼  POST /agent
  Orchestrateur (app/orchestrator.py)  ── route selon la consigne
        │                                  (règles aujourd'hui, VLM demain)
        ▼
  Registre d'outils (app/registry.py)  ── chargement paresseux, résilient
        │
        ├─ segment / segment_by_text ──► GeoJSON (polygones)
        ├─ classify_landcover ─────────► GeoJSON étiqueté par classe
        ├─ super_resolution ───────────► image PNG + géoréférencement
        └─ detect_trees ───────────────► GeoJSON (une boîte par arbre)
        │
        ▼  POST /feedback  ── corrections capturées → fine-tuning (training/)
```

## Démarrage avec Docker (recommandé)

Nécessite un GPU NVIDIA + [nvidia-container-toolkit](https://github.com/NVIDIA/nvidia-container-toolkit).

```bash
docker compose up --build
```

Puis ouvrez **http://localhost:8000** (interface web) ou **/docs** (API).
Le premier appel à chaque outil télécharge ses poids depuis Hugging Face
(mis en cache dans le volume `hf-cache`).

## Démarrage local (sans Docker)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision
pip install -r requirements.txt          # + requirements-optional.txt pour DeepForest
cp .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## API

| Endpoint | Rôle |
|---|---|
| `GET /health` | État du service + outils disponibles |
| `GET /tools` | Manifeste des outils (nom, description, paramètres) |
| `POST /agent` | Consigne en langage naturel → outil choisi + exécution |
| `POST /agent/plan` | Routage seul (sans exécution), pour debug/UI |
| `POST /run/{tool}` | Exécuter un outil nommé avec des paramètres JSON |
| `POST /feedback` | Enregistrer une correction pour l'amélioration continue |
| `GET /` | Interface web |

### Exemples

```bash
# Agent : laisser l'orchestrateur choisir
curl -X POST http://localhost:8000/agent \
  -F "file=@parcelle.tif" \
  -F "instruction=détecte les ornières"

# Outil explicite : segmentation par texte
curl -X POST http://localhost:8000/run/segment_by_text \
  -F "file=@parcelle.tif" \
  -F 'params={"prompt": "andain, ornière"}'

# Classification d'occupation du sol avec classes personnalisées
curl -X POST http://localhost:8000/run/classify_landcover \
  -F "file=@parcelle.tif" \
  -F 'params={"classes": ["forêt dense", "coupe rase", "chemin"]}'
```

Sortie géoréférencée : les polygones sont reprojetés en EPSG:4326 quand
l'image d'entrée porte un CRS ; sinon ils restent en coordonnées pixel (le
champ `coordinate_system` de la réponse l'indique).

## Amélioration continue

C'est le cœur de « améliorable en continu » :

1. L'utilisateur corrige un résultat (dans QGIS ou l'UI) et l'envoie à
   `POST /feedback` — la correction est stockée dans `FEEDBACK_DIR`.
2. Les scripts de `training/` transforment ces corrections en jeu
   d'entraînement et fine-tunent le modèle concerné sur **votre** imagerie.

```bash
python -m training.finetune_landcover --epochs 20 --out models/landcover_head.pt
```

Pour des classes vraiment spécifiques (ornières, andains), la voie la plus
précise reste un modèle de segmentation fine-tuné : annotez quelques dizaines
d'exemples, accumulez-les via `/feedback`, puis entraînez. Le service, lui,
reste utilisable immédiatement en zero-shot en attendant.

## Banc d'essai — comparer les modèles sur vos images

Plutôt que choisir un modèle a priori, `benchmark/` exécute plusieurs modèles
adaptés à la télédétection sur les **mêmes** images et les classe par
métrique. Voir `docs/model-review.md` pour le catalogue complet (modèles
testables en zero-shot vs nécessitant un fine-tuning).

Backends intégrés, interchangeables :
- **Détection open-vocabulary** : Grounding DINO, OWLv2
- **Classification de scène** : CLIP, SigLIP, **RemoteCLIP** (spécialisé télédétection)

```bash
# Lister les backends et leur disponibilité
python -m benchmark.run --list

# Comparer les détecteurs sur vos ornières/andains
python -m benchmark.run --task detection --data data/bench_ruts \
  --prompt "ornière, andain" --out reports/detection.md

# Comparer les classifieurs d'occupation du sol
python -m benchmark.run --task classification --data data/bench_landcover \
  --classes "forêt dense,coupe rase,chemin,eau" --out reports/landcover.md
```

Le dossier `--data` contient les images et, idéalement, un `annotations.json`
(format dans `benchmark/datasets.py`) pour obtenir précision/rappel/F1/IoU ou
l'exactitude. Sans annotations, le banc tourne en mode *smoke* (latence +
comptage). Ajouter un modèle = déposer un backend dans `benchmark/backends/`
et l'enregistrer dans `benchmark/registry.py`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Les tests couvrent la logique sans GPU ni téléchargement de poids : registre
d'outils, routage de l'orchestrateur, vectorisation raster → GeoJSON,
géoréférencement, et boucle de feedback. Le chemin d'inférence des modèles se
valide en interrogeant le service une fois démarré (`/health`, `/tools`).

## Feuille de route

- Remplacer le routeur à règles par un VLM (Qwen2.5-VL local) via l'unique
  point d'extension `app/orchestrator.route()`.
- Modèle de segmentation fine-tuné pour ornières/andains une fois les données
  annotées disponibles.
- Détection de changement bi-temporel (avant/après coupe).
- Plugin QGIS appelant cette API (le code client de TerraLab est GPL-2.0 et
  peut servir de référence).
