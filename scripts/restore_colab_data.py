"""Restore both prepared datasets in a fresh Colab runtime and run converters."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    roadwork_raw = Path("/content/data/raw/roadwork")
    coco_raw = Path("/content/data/raw/coco")
    roadwork_raw.mkdir(parents=True, exist_ok=True)
    coco_raw.mkdir(parents=True, exist_ok=True)

    free_gb = shutil.disk_usage("/content").free / (1024 ** 3)
    print(f"Colab free disk: {free_gb:.1f} GiB", flush=True)
    if free_gb < 25:
        raise SystemExit("Need at least 25 GiB free under /content for image archive, conversion, and caches.")

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit("Install the downloader first: %pip install -q huggingface_hub") from exc

    roadwork_images = roadwork_raw / "images.zip"
    if not roadwork_images.exists():
        print("Downloading ROADWork images.zip from Hugging Face", flush=True)
        hf_hub_download(
            repo_id="anuragxel/roadwork-dataset",
            repo_type="dataset",
            filename="images.zip",
            local_dir=str(roadwork_raw),
        )

    roadwork_annotations = roadwork_raw / "annotations.zip"
    if not roadwork_annotations.exists():
        drive_copy = Path("/content/drive_mount/MyDrive/EricRobots/data/archives/roadwork_annotations.zip")
        if drive_copy.is_file():
            print("Restoring ROADWork annotations from mounted Drive", flush=True)
            shutil.copy2(drive_copy, roadwork_annotations)
        else:
            print("Downloading ROADWork annotations.zip from Hugging Face", flush=True)
            hf_hub_download(
                repo_id="anuragxel/roadwork-dataset",
                repo_type="dataset",
                filename="annotations.zip",
                local_dir=str(roadwork_raw),
            )

    coco_annotations = coco_raw / "annotations_trainval2017.zip"
    if not coco_annotations.exists():
        print("Downloading COCO train/val annotations", flush=True)
        urllib.request.urlretrieve(
            "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
            coco_annotations,
        )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    print("Converting ROADWork cone/barrier data", flush=True)
    subprocess.run(
        [sys.executable, str(root / "scripts" / "prepare_roadwork.py"),
         "--config", str(root / "configs" / "roadwork.yaml")],
        cwd=root, env=env, check=True,
    )
    print("Preparing filtered COCO stop-sign data", flush=True)
    subprocess.run(
        [sys.executable, str(root / "scripts" / "prepare_coco_stop_sign.py"),
         "--annotations", str(coco_annotations),
         "--output", "/content/data/processed/coco_stop_sign"],
        cwd=root, env=env, check=True,
    )
    print("Both datasets are prepared. Check their data.yaml files before training.", flush=True)


if __name__ == "__main__":
    main()
