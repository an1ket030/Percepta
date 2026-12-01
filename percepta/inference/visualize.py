"""Draw class-labelled detections and optional monocular distance estimates."""

from __future__ import annotations

from typing import Any

from percepta.detection.types import Detection
from percepta.geometry.distance import estimate_distance


def annotate_frame(frame: Any, detections: list[Detection], camera_config: dict[str, Any]) -> Any:
    """Return a copied OpenCV BGR image with boxes and labeled approximate ranges."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Install OpenCV: pip install opencv-python") from exc

    output = frame.copy()
    focal = float(camera_config["camera"]["focal_length_px"])
    dimensions = camera_config["objects"]
    minimum_height = float(camera_config["estimator"].get("min_box_height_px", 4))
    min_confidence = float(camera_config["estimator"].get("min_detection_confidence", 0.25))
    assumed = camera_config.get("calibration_status") != "measured"

    for detection in detections:
        if detection.confidence < min_confidence:
            continue
        x1, y1, x2, y2 = (int(round(value)) for value in detection.bbox_xyxy)
        x1 = max(0, min(x1, output.shape[1] - 1))
        x2 = max(0, min(x2, output.shape[1] - 1))
        y1 = max(0, min(y1, output.shape[0] - 1))
        y2 = max(0, min(y2, output.shape[0] - 1))
        color = (60, 210, 60)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        label = f"{detection.class_name} {detection.confidence:.2f}"
        object_config = dimensions.get(detection.class_name)
        if object_config:
            estimate = estimate_distance(
                focal,
                float(object_config["reference_height_m"]),
                float(y2 - y1),
                min_box_height_px=minimum_height,
            )
            if estimate.distance_m is not None:
                marker = "~" if assumed or object_config.get("dimension_status") != "measured" else ""
                label += f", {marker}{estimate.distance_m:.1f} m"
        baseline = max(18, y1 - 8)
        cv2.putText(output, label, (x1, baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    if assumed:
        note = "Approx. distances use example calibration/object sizes"
        cv2.putText(output, note, (12, output.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (0, 220, 255), 1, cv2.LINE_AA)
    return output
