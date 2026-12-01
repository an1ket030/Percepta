"""Prepare verified ROADWork categories from source ZIPs into YOLO format."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from percepta.data.coco_yolo import convert_coco_zip_split, write_yolo_data_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/roadwork.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    unreviewed = [
        source for source, accepted in config.get("reviewed_mappings", {}).items()
        if source in config["class_map"] and not accepted
    ]
    if unreviewed:
        raise SystemExit(
            "Visual-review these ROADWork categories before conversion, then set "
            f"reviewed_mappings to true in {args.config}: {', '.join(unreviewed)}"
        )
    reports = []
    for split, annotation_member in config["splits"].items():
        reports.append(convert_coco_zip_split(
            annotation_zip=Path(config["annotation_archive"]),
            image_zip=Path(config["image_archive"]),
            annotation_member=annotation_member,
            output_root=Path(config["output"]),
            split=split,
            class_map=config["class_map"],
            target_classes=config["target_classes"],
        ))
    yaml_path = write_yolo_data_yaml(Path(config["output"]), config["target_classes"])
    for report in reports:
        print(f"{report.split}: images={report.images_written}/{report.images_in_annotations}, "
              f"instances={report.instances_written}, images_per_class={report.images_by_class}, "
              f"ignored_unmapped={report.ignored_instances}")
    print(f"YOLO config: {yaml_path}")


if __name__ == "__main__":
    main()
