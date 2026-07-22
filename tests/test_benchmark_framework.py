import json

import pytest

from benchmark import report
from benchmark.datasets import load_dataset
from benchmark.registry import ALL_BACKENDS, available_backends, catalog
from benchmark.runner import run_task


def test_catalog_lists_all_backends_with_availability():
    cat = catalog()
    assert set(cat) == {"detection", "classification"}
    names = {b["name"] for b in cat["detection"]}
    assert {"grounding_dino", "owlv2"} <= names
    for entries in cat.values():
        for entry in entries:
            assert isinstance(entry["available"], bool)


def test_available_backends_skips_missing_deps():
    # torch/transformers aren't installed in the test env, so every backend
    # reports unavailable and the list is empty — without raising.
    assert available_backends("detection") == []


def test_available_backends_unknown_task_raises():
    with pytest.raises(KeyError):
        available_backends("nope")


def test_run_task_records_backend_errors_without_aborting():
    class BoomBackend:
        name = "boom"

        def ensure_loaded(self):
            raise RuntimeError("no weights")

    results = run_task("detection", [BoomBackend()], samples=[], prompt="x")
    assert results == [{"backend": "boom", "error": "no weights"}]


def test_load_dataset_reads_annotations(tmp_path):
    (tmp_path / "a.png").write_bytes(b"")
    (tmp_path / "annotations.json").write_text(
        json.dumps([{"image": "a.png", "boxes": [[0, 0, 5, 5]], "labels": ["rut"]}])
    )
    samples = load_dataset(str(tmp_path))
    assert len(samples) == 1
    assert samples[0].boxes == [[0, 0, 5, 5]]
    assert samples[0].labels == ["rut"]


def test_load_dataset_without_annotations_smoke_mode(tmp_path):
    (tmp_path / "a.tif").write_bytes(b"")
    (tmp_path / "b.jpg").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("ignore me")
    samples = load_dataset(str(tmp_path))
    assert {s.image_path.split("/")[-1] for s in samples} == {"a.tif", "b.jpg"}
    assert all(s.boxes == [] and s.label is None for s in samples)


def test_report_ranks_detection_by_f1():
    results = [
        {"backend": "low", "f1": 0.4, "precision": 0.4, "recall": 0.4,
         "mean_iou": 0.5, "mean_latency_s": 0.1, "has_ground_truth": True},
        {"backend": "high", "f1": 0.9, "precision": 0.9, "recall": 0.9,
         "mean_iou": 0.8, "mean_latency_s": 0.2, "has_ground_truth": True},
    ]
    md = report.to_markdown("detection", results)
    # The higher-F1 backend must be ranked first (appear earlier in the table).
    assert md.index("high") < md.index("low")


def test_report_surfaces_errored_backends():
    results = [
        {"backend": "ok", "accuracy": 0.7, "n": 3, "mean_latency_s": 0.1,
         "has_ground_truth": True},
        {"backend": "broken", "error": "CUDA out of memory"},
    ]
    md = report.to_markdown("classification", results)
    assert "Backends en erreur" in md
    assert "CUDA out of memory" in md


def test_all_backends_have_required_attrs():
    for task, classes in ALL_BACKENDS.items():
        for cls in classes:
            assert cls.task == task
            assert cls.name
            assert isinstance(cls.requires, list)
