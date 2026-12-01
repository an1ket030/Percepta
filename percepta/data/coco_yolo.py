"""Strict conversion from COCO-like JSON plus image ZIPs to YOLO detection data."""

from __future__ import annotations

import json
import math
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class DatasetAuditError(ValueError):
    """Raised when annotations cannot be safely converted without silent loss."""


@dataclass(frozen=True)
class SplitReport:
    split: str
    images_in_annotations: int
    images_written: int
    instances_written: dict[str, int]
    images_by_class: dict[str, int]
    ignored_instances: int


def _load_json_from_zip(archive: zipfile.ZipFile, member: str) -> dict[str, Any]:
    try:
        with archive.open(member) as handle:
            value = json.load(handle)
    except KeyError as exc:
        raise DatasetAuditError(f"Annotation member not found in ZIP: {member}") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise DatasetAuditError(f"Invalid JSON annotation file: {member}: {exc}") from exc
    if not isinstance(value, dict):
        raise DatasetAuditError(f"Expected a COCO-like JSON object in {member}")
    for key in ("images", "annotations", "categories"):
        if not isinstance(value.get(key), list):
            raise DatasetAuditError(f"Expected '{key}' to be a list in {member}")
    return value


def _safe_name(file_name: str) -> str:
    # Keep only the image basename in the YOLO output; reject ambiguous or empty names.
    name = Path(file_name.replace("\\", "/")).name
    if not name or name in {".", ".."}:
        raise DatasetAuditError(f"Invalid image file_name: {file_name!r}")
    return name


def _xywh_to_yolo(bbox: Any, width: int, height: int, source: str) -> tuple[float, float, float, float]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise DatasetAuditError(f"Expected [x, y, width, height] bbox in {source}: {bbox!r}")
    try:
        x, y, box_w, box_h = (float(v) for v in bbox)
    except (TypeError, ValueError) as exc:
        raise DatasetAuditError(f"Non-numeric bbox in {source}: {bbox!r}") from exc
    if not all(math.isfinite(v) for v in (x, y, box_w, box_h)):
        raise DatasetAuditError(f"Non-finite bbox in {source}: {bbox!r}")
    if box_w <= 0 or box_h <= 0 or x < 0 or y < 0 or x + box_w > width or y + box_h > height:
        raise DatasetAuditError(f"Invalid/out-of-image bbox in {source}: {bbox!r} for {width}x{height}")
    cx = (x + box_w / 2) / width
    cy = (y + box_h / 2) / height
    return cx, cy, box_w / width, box_h / height


def convert_coco_zip_split(
    *,
    annotation_zip: Path,
    image_zip: Path,
    annotation_member: str,
    output_root: Path,
    split: str,
    class_map: dict[str, str],
    target_classes: list[str],
) -> SplitReport:
    """Convert one source split; copy only images containing mapped objects.

    The function uses exact category names and COCO [x, y, width, height] boxes.
    It refuses missing images, duplicate image names, invalid boxes, or class IDs
    absent from the source taxonomy rather than silently changing labels.
    """
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be train, val, or test")
    if len(target_classes) != len(set(target_classes)):
        raise ValueError("target_classes must be unique and ordered")
    unknown_targets = set(class_map.values()) - set(target_classes)
    if unknown_targets:
        raise ValueError(f"class_map contains targets absent from target_classes: {sorted(unknown_targets)}")

    annotation_zip = Path(annotation_zip)
    image_zip = Path(image_zip)
    output_root = Path(output_root)
    with zipfile.ZipFile(annotation_zip) as az, zipfile.ZipFile(image_zip) as iz:
        data = _load_json_from_zip(az, annotation_member)
        categories: dict[int, str] = {}
        for category in data["categories"]:
            if not isinstance(category, dict) or not isinstance(category.get("id"), int) or not isinstance(category.get("name"), str):
                raise DatasetAuditError(f"Malformed category entry in {annotation_member}: {category!r}")
            categories[category["id"]] = category["name"]

        images: dict[Any, dict[str, Any]] = {}
        image_name_to_id: dict[str, Any] = {}
        for image in data["images"]:
            if not isinstance(image, dict) or "id" not in image or not isinstance(image.get("file_name"), str):
                raise DatasetAuditError(f"Malformed image entry in {annotation_member}: {image!r}")
            if image["id"] in images:
                raise DatasetAuditError(f"Duplicate image id {image['id']} in {annotation_member}")
            name = _safe_name(image["file_name"])
            if name in image_name_to_id:
                raise DatasetAuditError(f"Duplicate image basename {name!r} in {annotation_member}")
            if not isinstance(image.get("width"), int) or not isinstance(image.get("height"), int):
                raise DatasetAuditError(f"Image dimensions missing/invalid for {image['file_name']!r}")
            images[image["id"]] = image
            image_name_to_id[name] = image["id"]

        # Index source archive members by basename, while detecting collisions.
        members_by_name: dict[str, list[str]] = defaultdict(list)
        for member in iz.namelist():
            if member.endswith("/"):
                continue
            members_by_name[_safe_name(member)].append(member)

        mapped_category_ids: dict[int, str] = {}
        for category_id, source_name in categories.items():
            target_name = class_map.get(source_name)
            if target_name is not None:
                mapped_category_ids[category_id] = target_name

        by_image: dict[Any, list[tuple[str, tuple[float, float, float, float]]]] = defaultdict(list)
        counts: Counter[str] = Counter()
        image_counts: dict[str, set[Any]] = defaultdict(set)
        ignored = 0
        for ann in data["annotations"]:
            if not isinstance(ann, dict) or "image_id" not in ann or "category_id" not in ann:
                raise DatasetAuditError(f"Malformed annotation entry in {annotation_member}: {ann!r}")
            image_id = ann["image_id"]
            if image_id not in images:
                raise DatasetAuditError(f"Annotation references unknown image id {image_id!r}")
            category_id = ann["category_id"]
            if category_id not in categories:
                raise DatasetAuditError(f"Annotation references unknown category id {category_id!r}")
            target_name = mapped_category_ids.get(category_id)
            if target_name is None:
                ignored += 1
                continue
            image = images[image_id]
            normalized = _xywh_to_yolo(
                ann.get("bbox"), image["width"], image["height"],
                f"{annotation_member}, annotation id={ann.get('id')!r}",
            )
            by_image[image_id].append((target_name, normalized))
            counts[target_name] += 1
            image_counts[target_name].add(image_id)

        image_out = output_root / "images" / split
        label_out = output_root / "labels" / split
        image_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)
        written_images = 0
        for image_id, labels in by_image.items():
            image = images[image_id]
            basename = _safe_name(image["file_name"])
            matches = members_by_name.get(basename, [])
            if len(matches) != 1:
                raise DatasetAuditError(
                    f"Expected exactly one ZIP image for {image['file_name']!r}; found {matches[:5]}"
                )
            destination = image_out / basename
            destination.write_bytes(iz.read(matches[0]))
            lines = [
                f"{target_classes.index(target)} {cx:.8f} {cy:.8f} {w:.8f} {h:.8f}"
                for target, (cx, cy, w, h) in labels
            ]
            (label_out / f"{Path(basename).stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            written_images += 1

    return SplitReport(
        split=split,
        images_in_annotations=len(images),
        images_written=written_images,
        instances_written=dict(counts),
        images_by_class={name: len(image_counts.get(name, set())) for name in target_classes},
        ignored_instances=ignored,
    )


def write_yolo_data_yaml(output_root: Path, target_classes: list[str]) -> Path:
    """Write a minimal Ultralytics-style data config without a PyYAML dependency."""
    lines = [f"path: {Path(output_root).resolve().as_posix()}", "train: images/train", "val: images/val", "test: images/test", "names:"]
    lines.extend(f"  {idx}: {name}" for idx, name in enumerate(target_classes))
    config_path = Path(output_root) / "data.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return config_path
