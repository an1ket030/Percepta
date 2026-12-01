"""Run both specialist detectors and annotate an image, video, or webcam stream."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from percepta.inference import DualDetector
from percepta.inference.visualize import annotate_frame


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roadwork-model", type=Path, required=True)
    parser.add_argument("--stop-sign-model", type=Path, required=True)
    parser.add_argument("--source", required=True, help="Image/video path, or webcam index such as 0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera-config", type=Path, default=Path("configs/camera.example.yaml"))
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None, help="Ultralytics device, e.g. 0 or cpu")
    args = parser.parse_args()

    if not args.roadwork_model.is_file() or not args.stop_sign_model.is_file():
        raise SystemExit("Both trained model weight files must exist before inference.")
    camera_config = yaml.safe_load(args.camera_config.read_text(encoding="utf-8"))
    detector = DualDetector(args.roadwork_model, args.stop_sign_model)

    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("OpenCV is required: pip install opencv-python") from exc

    source_path = Path(args.source)
    is_webcam = args.source.isdigit() and not source_path.exists()
    is_image = source_path.is_file() and source_path.suffix.lower() in IMAGE_SUFFIXES
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if is_image:
        frame = cv2.imread(str(source_path))
        if frame is None:
            raise SystemExit(f"Could not read image: {source_path}")
        detections = detector.predict(frame, confidence=args.confidence, image_size=args.imgsz, device=args.device)
        annotated = annotate_frame(frame, detections, camera_config)
        if not cv2.imwrite(str(args.output), annotated):
            raise SystemExit(f"Could not write output image: {args.output}")
        print(f"Saved {args.output}; detections={len(detections)}")
        return

    source: int | str = int(args.source) if is_webcam else args.source
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Could not open video/webcam source: {args.source}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise SystemExit(f"Could not create output video: {args.output}")

    frame_count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            detections = detector.predict(frame, confidence=args.confidence, image_size=args.imgsz, device=args.device)
            writer.write(annotate_frame(frame, detections, camera_config))
            frame_count += 1
            if frame_count % 100 == 0:
                print(f"Processed {frame_count} frames", flush=True)
    finally:
        capture.release()
        writer.release()
    print(f"Saved {args.output}; frames={frame_count}")


if __name__ == "__main__":
    main()
