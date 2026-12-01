from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]

    @property
    def height_px(self) -> float:
        return max(0.0, self.bbox_xyxy[3] - self.bbox_xyxy[1])
