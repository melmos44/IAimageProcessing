import time

from benchmark.metrics import aggregate, classification_accuracy, evaluate_detections


def _load_image(path: str):
    from app.services.raster import load_image

    image, _, _ = load_image(path)
    return image


def run_detection(backend, samples, prompt: str, iou_thr: float = 0.5) -> dict:
    per_sample = []
    latencies = []
    has_gt = any(s.boxes for s in samples)
    total_preds = 0
    for s in samples:
        image = _load_image(s.image_path)
        t0 = time.perf_counter()
        out = backend.predict(image, prompt=prompt)
        latencies.append(time.perf_counter() - t0)
        total_preds += len(out["boxes"])
        if s.boxes:
            per_sample.append(
                evaluate_detections(out["boxes"], out["scores"], s.boxes, iou_thr)
            )

    result = {
        "backend": backend.name,
        "n_samples": len(samples),
        "total_predictions": total_preds,
        "mean_latency_s": sum(latencies) / len(latencies) if latencies else 0.0,
        "has_ground_truth": has_gt,
    }
    if has_gt:
        result.update(aggregate(per_sample, ["precision", "recall", "f1", "mean_iou"]))
    return result


def run_classification(backend, samples, classes=None) -> dict:
    latencies = []
    preds, truths = [], []
    for s in samples:
        image = _load_image(s.image_path)
        t0 = time.perf_counter()
        out = backend.predict(image, classes=classes)
        latencies.append(time.perf_counter() - t0)
        preds.append(out["label"])
        if s.label is not None:
            truths.append(s.label)

    result = {
        "backend": backend.name,
        "n_samples": len(samples),
        "mean_latency_s": sum(latencies) / len(latencies) if latencies else 0.0,
        "has_ground_truth": bool(truths),
    }
    if truths:
        # Align preds to only the samples that carry a ground-truth label.
        labelled = [(p, s.label) for p, s in zip(preds, samples) if s.label is not None]
        result.update(
            classification_accuracy([p for p, _ in labelled], [t for _, t in labelled])
        )
    return result


def run_task(task, backends, samples, prompt="", classes=None, iou_thr=0.5) -> list[dict]:
    """Run every backend for a task over the samples; collect results.

    A backend that errors at load or inference is recorded with its error
    rather than aborting the comparison — a broken model shouldn't hide the
    others' scores.
    """
    results = []
    for backend in backends:
        try:
            backend.ensure_loaded()
            if task == "detection":
                results.append(run_detection(backend, samples, prompt, iou_thr))
            elif task == "classification":
                results.append(run_classification(backend, samples, classes))
            else:
                raise ValueError(f"Unsupported task: {task}")
        except Exception as exc:  # noqa: BLE001 - report, don't abort the run
            results.append({"backend": backend.name, "error": str(exc)})
    return results
