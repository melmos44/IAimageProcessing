import json

from app import config
from app.services import feedback


def test_save_feedback_writes_record_and_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(config.settings, "feedback_dir", str(tmp_path))

    path = feedback.save_feedback(
        tool="classify_landcover",
        correction={"class": "forest", "tile_path": "x.png"},
        image_name="parcelle.tif",
    )

    record = json.loads(open(path).read())
    assert record["tool"] == "classify_landcover"
    assert record["correction"]["class"] == "forest"
    assert record["image_name"] == "parcelle.tif"

    stats = feedback.feedback_stats()
    assert stats == {"classify_landcover": 1}


def test_feedback_stats_empty_when_no_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config.settings, "feedback_dir", str(tmp_path / "missing"))
    assert feedback.feedback_stats() == {}
