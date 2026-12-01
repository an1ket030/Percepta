"""Audit COCO 2017 stop-sign taxonomy and counts without extracting the JSON ZIP."""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path


def read_instances(archive_path: Path, member: str) -> dict:
    with zipfile.ZipFile(archive_path) as archive:
        try:
            with archive.open(member) as handle:
                data = json.load(handle)
        except KeyError as exc:
            raise SystemExit(f"Missing {member!r} in {archive_path}") from exc
    for key in ("images", "annotations", "categories"):
        if not isinstance(data.get(key), list):
            raise SystemExit(f"{member}: expected '{key}' list in COCO JSON")
    return data


def audit(path: Path, member: str, split: str) -> tuple[set[int], dict[str, int]]:
    data = read_instances(path, member)
    categories = {row["id"]: row["name"] for row in data["categories"]}
    print(f"{split}: categories={categories}")
    stop_ids = {category_id for category_id, name in categories.items() if name == "stop sign"}
    if len(stop_ids) != 1:
        raise SystemExit(f"{split}: expected one exact 'stop sign' category; found {stop_ids}")
    image_ids = {row["id"] for row in data["images"]}
    counts: Counter[int] = Counter()
    stop_image_ids: set[int] = set()
    for ann in data["annotations"]:
        if ann.get("image_id") not in image_ids:
            raise SystemExit(f"{split}: annotation references missing image {ann.get('image_id')}")
        if ann.get("category_id") in stop_ids:
            counts[ann["category_id"]] += 1
            stop_image_ids.add(ann["image_id"])
    result = {
        "images_in_split": len(image_ids),
        "stop_sign_instances": counts[next(iter(stop_ids))],
        "images_with_stop_sign": len(stop_image_ids),
    }
    print(f"{split}: {result}")
    return stop_image_ids, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True,
                        help="Path to annotations_trainval2017.zip")
    parser.add_argument("--train-member", default="annotations/instances_train2017.json")
    parser.add_argument("--val-member", default="annotations/instances_val2017.json")
    args = parser.parse_args()
    train_ids, _ = audit(args.annotations, args.train_member, "train2017")
    val_ids, _ = audit(args.annotations, args.val_member, "val2017")
    overlap = train_ids & val_ids
    print(f"Stop-sign image ID overlap between official splits: {len(overlap)}")
    if overlap:
        raise SystemExit(f"Unexpected train/val image overlap: {sorted(overlap)[:10]}")


if __name__ == "__main__":
    main()
