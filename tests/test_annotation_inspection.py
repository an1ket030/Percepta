import json

from percepta.data.inspect import inspect_annotations


def test_inspector_counts_only_taxonomy_fields(tmp_path):
    path = tmp_path / "labels.json"
    path.write_text(json.dumps({
        "images": [{"name": "cone_001.jpg"}],
        "categories": [{"id": 1, "name": "cone"}, {"id": 2, "name": "barrier"}],
        "annotations": [{"category_id": 1}],
        "labels": [{"category": "cone"}, {"class_name": "stop_sign"}],
    }), encoding="utf-8")
    report = inspect_annotations(path)
    assert report.class_counts == {"cone": 2, "barrier": 0, "stop_sign": 1}
