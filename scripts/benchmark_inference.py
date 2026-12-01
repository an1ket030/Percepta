"""Benchmark end-to-end specialist-model inference on a folder of images."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from percepta.inference import DualDetector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roadwork-model", type=Path, required=True)
    parser.add_argument("--stop-sign-model", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--device", default="cpu", help="Use cpu or GPU index 0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-images", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--half", action="store_true", help="Use FP16 inference; GPU only")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.max_images <= 0 or args.warmup < 0:
        raise SystemExit("--max-images must be positive and --warmup non-negative")
    if args.half and args.device == "cpu":
        raise SystemExit("FP16 benchmark requires a GPU device")

    try:
        import cv2
        import torch
    except ImportError as exc:
        raise SystemExit("Install benchmark dependencies: pip install opencv-python torch") from exc

    image_paths = sorted(
        p for p in args.images.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )[:args.max_images]
    if not image_paths:
        raise SystemExit(f"No images found under {args.images}")
    if args.device != "cpu" and not torch.cuda.is_available():
        raise SystemExit("A CUDA device was requested but CUDA is not available")

    detector = DualDetector(args.roadwork_model, args.stop_sign_model)
    frames = []
    for path in image_paths:
        frame = cv2.imread(str(path))
        if frame is not None:
            frames.append((path.name, frame))
    if not frames:
        raise SystemExit("Image files were found, but none could be decoded")

    for index in range(args.warmup):
        detector.predict(frames[index % len(frames)][1], image_size=args.imgsz,
                         device=args.device, half=args.half)
    if args.device != "cpu":
        torch.cuda.synchronize()

    latencies_ms = []
    detection_count = 0
    for _, frame in frames:
        start = time.perf_counter()
        detections = detector.predict(frame, image_size=args.imgsz,
                                      device=args.device, half=args.half)
        if args.device != "cpu":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - start) * 1000)
        detection_count += len(detections)

    elapsed = sum(latencies_ms) / 1000
    report = {
        "device": args.device,
        "precision": "fp16" if args.half else "fp32/default",
        "image_size": args.imgsz,
        "images": len(frames),
        "warmup_images": args.warmup,
        "mean_latency_ms": statistics.mean(latencies_ms),
        "median_latency_ms": statistics.median(latencies_ms),
        "p95_latency_ms": sorted(latencies_ms)[min(len(latencies_ms) - 1, int(0.95 * len(latencies_ms)))],
        "end_to_end_fps": len(frames) / elapsed if elapsed else 0.0,
        "detections_emitted": detection_count,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
