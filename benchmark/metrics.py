import numpy as np


def box_iou(box_a, box_b) -> float:
    """IoU of two [x0, y0, x1, y1] boxes."""
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    inter_x0, inter_y0 = max(ax0, bx0), max(ay0, by0)
    inter_x1, inter_y1 = min(ax1, bx1), min(ay1, by1)
    inter_w = max(0.0, inter_x1 - inter_x0)
    inter_h = max(0.0, inter_y1 - inter_y0)
    inter = inter_w * inter_h
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def evaluate_detections(pred_boxes, pred_scores, gt_boxes, iou_thr: float = 0.5) -> dict:
    """Greedy matching of predictions to ground-truth boxes.

    Predictions are consumed highest-score first; each matches at most one
    unused GT box above `iou_thr`. Returns precision/recall/F1, the mean IoU
    of matched pairs, and raw TP/FP/FN counts.
    """
    order = np.argsort(-np.asarray(pred_scores)) if len(pred_scores) else np.array([], dtype=int)
    matched_gt = set()
    tp = 0
    matched_ious = []
    for idx in order:
        best_iou, best_gt = 0.0, -1
        for gi, gt in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            iou = box_iou(pred_boxes[idx], gt)
            if iou > best_iou:
                best_iou, best_gt = iou, gi
        if best_gt >= 0 and best_iou >= iou_thr:
            tp += 1
            matched_gt.add(best_gt)
            matched_ious.append(best_iou)

    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def classification_accuracy(preds: list[str], truths: list[str]) -> dict:
    """Exact-match accuracy over paired predicted/true labels."""
    if not truths:
        return {"accuracy": 0.0, "n": 0}
    correct = sum(1 for p, t in zip(preds, truths) if p == t)
    return {"accuracy": correct / len(truths), "n": len(truths)}


def aggregate(per_sample: list[dict], keys: list[str]) -> dict:
    """Mean of the given metric keys across samples."""
    if not per_sample:
        return {k: 0.0 for k in keys}
    return {k: float(np.mean([s[k] for s in per_sample])) for k in keys}
