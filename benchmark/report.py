import json

# Metric to rank on per task, and whether higher is better.
RANK_KEY = {"detection": "f1", "classification": "accuracy"}


def rank_results(task: str, results: list[dict]) -> list[dict]:
    """Sort successful results best-first on the task's ranking metric.

    Falls back to fewest predictions? No — without ground truth there is no
    quality signal, so smoke-only runs keep input order and are simply
    reported with their latencies.
    """
    key = RANK_KEY.get(task)
    scored = [r for r in results if key in r]
    unscored = [r for r in results if key not in r]
    scored.sort(key=lambda r: r[key], reverse=True)
    return scored + unscored


def to_markdown(task: str, results: list[dict]) -> str:
    ranked = rank_results(task, results)
    lines = [f"# Benchmark — {task}", ""]

    errors = [r for r in ranked if "error" in r]
    ok = [r for r in ranked if "error" not in r]

    if not ok:
        lines.append("_Aucun backend n'a produit de résultat._")
    elif task == "detection":
        has_gt = any(r.get("has_ground_truth") for r in ok)
        if has_gt:
            lines += [
                "| Rang | Backend | F1 | Précision | Rappel | IoU moyen | Latence (s) |",
                "|---|---|---|---|---|---|---|",
            ]
            for i, r in enumerate(ok, 1):
                lines.append(
                    f"| {i} | {r['backend']} | {r.get('f1', 0):.3f} | "
                    f"{r.get('precision', 0):.3f} | {r.get('recall', 0):.3f} | "
                    f"{r.get('mean_iou', 0):.3f} | {r['mean_latency_s']:.3f} |"
                )
        else:
            lines += [
                "_Pas de vérité terrain : mode smoke (comptage + latence)._",
                "",
                "| Backend | Prédictions | Latence (s) |",
                "|---|---|---|",
            ]
            for r in ok:
                lines.append(
                    f"| {r['backend']} | {r['total_predictions']} | {r['mean_latency_s']:.3f} |"
                )
    elif task == "classification":
        has_gt = any(r.get("has_ground_truth") for r in ok)
        if has_gt:
            lines += [
                "| Rang | Backend | Exactitude | N | Latence (s) |",
                "|---|---|---|---|---|",
            ]
            for i, r in enumerate(ok, 1):
                lines.append(
                    f"| {i} | {r['backend']} | {r.get('accuracy', 0):.3f} | "
                    f"{r.get('n', 0)} | {r['mean_latency_s']:.3f} |"
                )
        else:
            lines += [
                "_Pas de vérité terrain : mode smoke (latence seule)._",
                "",
                "| Backend | Échantillons | Latence (s) |",
                "|---|---|---|",
            ]
            for r in ok:
                lines.append(
                    f"| {r['backend']} | {r['n_samples']} | {r['mean_latency_s']:.3f} |"
                )

    if errors:
        lines += ["", "## Backends en erreur", ""]
        for r in errors:
            lines.append(f"- **{r['backend']}** : {r['error']}")

    return "\n".join(lines) + "\n"


def to_json(results: list[dict]) -> str:
    return json.dumps(results, ensure_ascii=False, indent=2)
