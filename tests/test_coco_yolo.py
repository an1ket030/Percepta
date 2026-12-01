import json
import zipfile

import pytest

from percepta.data.coco_yolo import DatasetAuditError, convert_coco_zip_split


def _archives(tmp_path, bbox=(2, 1, 4, 6)):
    annotation_zip = tmp_path / "annotations.zip"
    image_zip = tmp_path / "images.zip"
    data = {
        "images": [{"id": 1, "file_name": "scene/a.jpg", "width": 10, "height": 10}],
        "categories": [
            {"id": 3, "name": "Cone"},
            {"id": 7, "name": "Barrier"},
            {"id": 17, "name": "Temporary Traffic Control Sign"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 3, "bbox": list(bbox)},
            {"id": 2, "image_id": 1, "category_id": 7, "bbox": [0, 0, 2, 2]},
            {"id": 3, "image_id": 1, "category_id": 17, "bbox": [1, 1, 3, 3]},
        ],
    }
    with zipfile.ZipFile(annotation_zip, "w") as archive:
        archive.writestr("annotations/train.json", json.dumps(data))
    with zipfile.ZipFile(image_zip, "w") as archive:
        archive.writestr("images/a.jpg", b"image-bytes")
    return annotation_zip, image_zip


def test_conversion_maps_exact_classes_and_ignores_unmapped(tmp_path):
    annotation_zip, image_zip = _archives(tmp_path)
    report = convert_coco_zip_split(
        annotation_zip=annotation_zip,
        image_zip=image_zip,
        annotation_member="annotations/train.json",
        output_root=tmp_path / "processed",
        split="train",
        class_map={"Cone": "cone", "Barrier": "barrier"},
        target_classes=["cone", "barrier", "stop_sign"],
    )
    assert report.instances_written == {"cone": 1, "barrier": 1}
    assert report.images_by_class == {"cone": 1, "barrier": 1, "stop_sign": 0}
    assert report.ignored_instances == 1
    labels = (tmp_path / "processed/labels/train/a.txt").read_text(encoding="utf-8").splitlines()
    assert labels == ["0 0.40000000 0.40000000 0.40000000 0.60000000", "1 0.10000000 0.10000000 0.20000000 0.20000000"]


def test_conversion_rejects_out_of_bounds_boxes(tmp_path):
    annotation_zip, image_zip = _archives(tmp_path, bbox=(8, 1, 4, 6))
    with pytest.raises(DatasetAuditError, match="Invalid/out-of-image bbox"):
        convert_coco_zip_split(
            annotation_zip=annotation_zip,
            image_zip=image_zip,
            annotation_member="annotations/train.json",
            output_root=tmp_path / "processed",
            split="train",
            class_map={"Cone": "cone"},
            target_classes=["cone", "barrier", "stop_sign"],
        )
