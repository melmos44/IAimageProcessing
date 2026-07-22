# Revue des modèles pour la télédétection

Catalogue des modèles open source pertinents, organisé par tâche. La colonne
**Test** indique s'ils sont comparables **immédiatement en zero-shot** dans le
banc d'essai (`benchmark/`) ou s'ils **nécessitent un fine-tuning** (donc des
données annotées) avant de produire des résultats exploitables.

Légende : ✅ zero-shot testable maintenant · 🎯 nécessite un fine-tuning ·
🧩 intégré comme backend du benchmark.

## 1. Détection open-vocabulary (texte → boîtes)

Même interface pour tous : un prompt texte, des boîtes englobantes en sortie →
directement comparables (précision / rappel / F1 / IoU).

| Modèle | Org | Test | Notes |
|---|---|---|---|
| Grounding DINO 🧩 | IDEA Research | ✅ | Référence, bon rappel sur classes rares |
| OWLv2 🧩 | Google | ✅ | Rapide, robuste, ensemble de prompts |
| YOLO-World | Tencent | ✅ | Le plus rapide ; licence à vérifier (Ultralytics) |
| APE | Shanghai AI Lab | ✅ | Fort en scènes denses |

## 2. Classification / scène (image + classes texte → étiquette)

Interface commune : similarité image/texte → argmax. Comparables sur
l'exactitude par tuile.

| Modèle | Org | Test | Notes |
|---|---|---|---|
| CLIP 🧩 | OpenAI | ✅ | Généraliste, voit le satellite comme une photo |
| SigLIP 🧩 | Google | ✅ | Meilleur zero-shot que CLIP en général |
| RemoteCLIP 🧩 | (académique) | ✅ | **Spécialisé télédétection** — via open_clip |
| GeoRSCLIP | (académique) | ✅ | CLIP entraîné sur RS5M (imagerie RS) |
| SatCLIP | Microsoft | 🎯 | Encode aussi la géolocalisation |

## 3. Segmentation

| Modèle | Org | Test | Notes |
|---|---|---|---|
| SAM 2 | Meta | ✅ | Segmente tout ; pas de classes propres |
| samgeo (segment-geospatial) | (académique) | ✅ | SAM adapté aux rasters géoréférencés + tuilage |
| SegFormer | NVIDIA | 🎯 | Segmentation sémantique supervisée |
| Mask2Former | Meta | 🎯 | Sémantique / instance / panoptique |

## 4. Foundation models géospatiaux (fine-tuning requis)

Entraînés sur du satellite (pas des photos naturelles) → meilleur point de
départ pour vos classes, mais nécessitent une tête fine-tunée sur des données
annotées. Non zero-shot, donc hors comparaison directe tant qu'aucune tête
n'est fournie.

| Modèle | Org | Test | Notes |
|---|---|---|---|
| Prithvi-EO-2.0 | IBM / NASA | 🎯 | Harmonized Landsat-Sentinel ; déforestation, feux |
| Clay v1 | Clay Foundation | 🎯 | Multi-capteurs |
| TerraTorch | IBM | 🎯 | Cadre d'entraînement/fine-tuning pour Prithvi |
| SatMAE / Scale-MAE | (académique) | 🎯 | Auto-supervisé, robuste au changement d'échelle |
| DOFA | (académique) | 🎯 | Multi-modalités capteurs |

## 5. Détection de changement (bi-temporel)

| Modèle | Test | Notes |
|---|---|---|
| BIT | 🎯 | Transformer bi-temporel |
| ChangeFormer | 🎯 | Siamois, imagerie satellite |
| TerraTorch (tête change) | 🎯 | Sur base Prithvi |

## 6. Foresterie spécifique

| Modèle | Test | Notes |
|---|---|---|
| DeepForest | ✅ | Détection de houppiers, pré-entraîné |
| Random Forest / XGBoost | 🎯 | Biomasse / hauteur depuis features LiDAR |

## Ce que le banc d'essai compare aujourd'hui

Les modèles marqués 🧩 sont intégrés comme backends interchangeables dans
`benchmark/` et exécutables sur vos images via `python -m benchmark.run`. Les
modèles 🎯 sont documentés ici mais demandent un fine-tuning préalable : ils
rejoindront le banc d'essai une fois une tête entraînée sur vos données
(pipeline `training/` + `/feedback`).

Le principe : commencer par comparer ce qui marche sans données (zero-shot),
identifier le meilleur point de départ, **puis** investir l'annotation sur le
gagnant pour le fine-tuning.
