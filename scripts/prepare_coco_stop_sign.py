"""Download COCO stop-sign-positive images and write a one-class YOLO dataset.

Only images with an exact COCO ``stop sign`` annotation are downloaded. The
official train/validation assignment is preserved. No full COCO image archive
is required.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any


def _load_split(archive: zipfile.ZipFile, split: str) -> dict[str, Any]:
    member = f"annotations/instances_{split}2017.json"
    try:
        with archive.open(member) as handle:
            data = json.load(handle)
    except KeyError as exc:
        raise ValueError(f"Missing {member} in annotation archive") from exc
    for key in ("images", "annotations", "categories"):
        if not isinstance(data.get(key), list):
            raise ValueError(f"{member}: expected '{key}' to be a list")

    matches = [row for row in data["categories"] if row.get("name") == "stop sign"]
    if len(matches) != 1:
        raise ValueError(f"{member}: expected one exact 'stop sign' class, got {matches}")
    data["stop_sign_category_id"] = matches[0]["id"]
    return data


def _yolo_box(bbox: Any, width: int, height: int, context: str) -> tuple[float, float, float, float]:
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise ValueError(f"Invalid COCO bbox in {context}: {bbox!r}")
    x, y, box_w, box_h = (float(v) for v in bbox)
    if not all(math.isfinite(v) for v in (x, y, box_w, box_h)):
        raise ValueError(f"Non-finite COCO bbox in {context}: {bbox!r}")
    if x < 0 or y < 0 or box_w <= 0 or box_h <= 0 or x + box_w > width or y + box_h > height:
        raise ValueError(f"Out-of-image/invalid COCO bbox in {context}: {bbox!r} ({width}x{height})")
    return ((x + box_w / 2) / width, (y + box_h / 2) / height, box_w / width, box_h / height)


def _download(url: str, destination: Path, retries: int = 4) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "ERIC-Robotics-dataset-prep/1.0"})
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                destination.write_bytes(response.read())
            if destination.stat().st_size == 0:
                destination.unlink()
                raise OSError("downloaded an empty image")
            return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            destination.unlink(missing_ok=True)
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Could not download {url}: {last_error}")


def prepare_split(data: dict[str, Any], split: str, output_root: Path) -> dict[str, int]:
    category_id = data["stop_sign_category_id"]
    images = {row["id"]: row for row in data["images"]}
    annotations: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in data["annotations"]:
        if ann.get("category_id") == category_id:
            image_id = ann.get("image_id")
            if image_id not in images:
                raise ValueError(f"{split}: stop-sign annotation references missing image {image_id!r}")
            annotations[image_id].append(ann)

    image_dir = output_root / "images" / split
    label_dir = output_root / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    total_instances = 0
    total_images = len(annotations)
    print(f"{split}: preparing {total_images} stop-sign-positive images", flush=True)
    for index, (image_id, anns) in enumerate(annotations.items(), start=1):
        info = images[image_id]
        filename = info.get("file_name")
        if not isinstance(filename, str) or PurePosixPath(filename).name != filename:
            raise ValueError(f"Unsafe or missing COCO filename for image {image_id}: {filename!r}")
        url = info.get("coco_url")
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise ValueError(f"Missing/invalid COCO image URL for {filename}: {url!r}")
        image_path = image_dir / filename
        if not image_path.exists() or image_path.stat().st_size == 0:
            _download(url, image_path)

        width, height = info.get("width"), info.get("height")
        if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
            raise ValueError(f"Invalid dimensions for {filename}: {width}x{height}")
        lines = []
        for ann in anns:
            cx, cy, box_w, box_h = _yolo_box(ann.get("bbox"), width, height, f"{split}/{filename}")
            lines.append(f"0 {cx:.8f} {cy:.8f} {box_w:.8f} {box_h:.8f}")
        (label_dir / f"{Path(filename).stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        total_instances += len(lines)
        if index == 1 or index % 25 == 0 or index == total_images:
            print(f"{split}: prepared {index}/{total_images} images", flush=True)

    return {"images_with_stop_sign": len(annotations), "stop_sign_instances": total_instances}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True,
                        help="Path to annotations_trainval2017.zip")
    parser.add_argument("--output", type=Path, default=Path("/content/data/processed/coco_stop_sign"))
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Reading COCO annotations from {args.annotations}", flush=True)
    with zipfile.ZipFile(args.annotations) as archive:
        train_data = _load_split(archive, "train")
        val_data = _load_split(archive, "val")
    print("Annotation JSON loaded; starting filtered image preparation.", flush=True)

    train_ids = {ann["image_id"] for ann in train_data["annotations"]
                 if ann.get("category_id") == train_data["stop_sign_category_id"]}
    val_ids = {ann["image_id"] for ann in val_data["annotations"]
               if ann.get("category_id") == val_data["stop_sign_category_id"]}
    overlap = train_ids & val_ids
    if overlap:
        raise ValueError(f"Train/validation stop-sign image overlap detected: {sorted(overlap)[:10]}")

    train_report = prepare_split(train_data, "train", args.output)
    val_report = prepare_split(val_data, "val", args.output)
    yaml_text = (
        f"path: {args.output.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: stop_sign\n"
    )
    (args.output / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"COCO category ID: {train_data['stop_sign_category_id']}")
    print(f"train2017: {train_report}")
    print(f"val2017: {val_report}")
    print(f"YOLO data config: {args.output / 'data.yaml'}")


if __name__ == "__main__":
    main()
