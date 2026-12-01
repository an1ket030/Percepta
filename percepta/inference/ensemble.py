"""Run specialist Ultralytics detectors and normalize results to project types."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from percepta.detection.types import Detection


class DualDetector:
    """Fuse a ROADWork cone/barrier detector and a COCO stop-sign detector."""

    def __init__(self, roadwork_weights: str | Path, stop_sign_weights: str | Path) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Install the optional training/inference dependency: pip install ultralytics") from exc
        self.roadwork = YOLO(str(roadwork_weights))
        self.stop_sign = YOLO(str(stop_sign_weights))

    @staticmethod
    def _names(names: Any) -> dict[int, str]:
        if isinstance(names, dict):
            return {int(key): str(value) for key, value in names.items()}
        return {index: str(value) for index, value in enumerate(names)}

    @classmethod
    def _convert_result(cls, result: Any, allowed: set[str]) -> list[Detection]:
        if result.boxes is None:
            return []
        names = cls._names(result.names)
        boxes = result.boxes
        xyxy = boxes.xyxy.detach().cpu().tolist()
        confidences = boxes.conf.detach().cpu().tolist()
        class_ids = boxes.cls.detach().cpu().tolist()
        detections: list[Detection] = []
        for coords, confidence, class_id in zip(xyxy, confidences, class_ids):
            class_name = names[int(class_id)]
            if class_name not in allowed:
                continue
            detections.append(Detection(
                class_name=class_name,
                confidence=float(confidence),
                bbox_xyxy=tuple(float(value) for value in coords),
            ))
        return detections

    def predict(
        self,
        image: Any,
        *,
        confidence: float = 0.25,
        image_size: int = 640,
        device: str | int | None = None,
        half: bool = False,
    ) -> list[Detection]:
        """Predict on one OpenCV BGR frame or image path and fuse class outputs."""
        detections: list[Detection] = []
        for model, allowed in (
            (self.roadwork, {"cone", "barrier"}),
            (self.stop_sign, {"stop_sign"}),
        ):
            prediction = model.predict(
                source=image,
                conf=confidence,
                imgsz=image_size,
                device=device,
                half=half,
                verbose=False,
            )
            if prediction:
                detections.extend(self._convert_result(prediction[0], allowed))
        return sorted(detections, key=lambda item: item.confidence, reverse=True)
