from benchmark.metrics import (
    box_iou,
    classification_accuracy,
    evaluate_detections,
)


def test_box_iou_identical_is_one():
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0


def test_box_iou_disjoint_is_zero():
    assert box_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_box_iou_half_overlap():
    # Two 10x10 boxes overlapping in a 10x5 strip: inter=50, union=150.
    assert box_iou([0, 0, 10, 10], [0, 5, 10, 15]) == 50 / 150


def test_evaluate_detections_perfect_match():
    gt = [[0, 0, 10, 10], [20, 20, 30, 30]]
    pred = [[0, 0, 10, 10], [20, 20, 30, 30]]
    scores = [0.9, 0.8]
    m = evaluate_detections(pred, scores, gt, iou_thr=0.5)
    assert m["tp"] == 2 and m["fp"] == 0 and m["fn"] == 0
    assert m["precision"] == 1.0 and m["recall"] == 1.0 and m["f1"] == 1.0


def test_evaluate_detections_counts_false_positive_and_negative():
    gt = [[0, 0, 10, 10], [20, 20, 30, 30]]
    pred = [[0, 0, 10, 10], [100, 100, 110, 110]]  # one hit, one spurious
    scores = [0.9, 0.7]
    m = evaluate_detections(pred, scores, gt, iou_thr=0.5)
    assert m["tp"] == 1 and m["fp"] == 1 and m["fn"] == 1
    assert m["precision"] == 0.5 and m["recall"] == 0.5


def test_evaluate_detections_one_pred_matches_one_gt_only():
    gt = [[0, 0, 10, 10]]
    pred = [[0, 0, 10, 10], [0, 0, 10, 10]]  # two preds, one GT
    scores = [0.9, 0.8]
    m = evaluate_detections(pred, scores, gt, iou_thr=0.5)
    assert m["tp"] == 1 and m["fp"] == 1


def test_classification_accuracy():
    m = classification_accuracy(["a", "b", "a"], ["a", "b", "b"])
    assert m["accuracy"] == 2 / 3 and m["n"] == 3


def test_classification_accuracy_empty():
    assert classification_accuracy([], [])["accuracy"] == 0.0
