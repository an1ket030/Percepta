# Assignment compliance

Status reflects the project after dataset preparation, inference/benchmark scaffolding, and a partially completed RoadWork transfer-learning run in Colab. The run stopped during epoch 15 of 50; no COCO training or final combined-system evaluation has been completed.

| Requirement | Status | Implementation | Evidence |
|---|---|---|---|
| Detect cone | Partial | ROADWork specialist detector | Pretrained YOLO11n fine-tuning reached 14 complete epochs; interim validation only; checkpoint is in user's Drive, not this repository |
| Detect barrier | Partial | ROADWork `Barrier` + reviewed `Barricade` specialist detector | Same interrupted run; `Drum` excluded |
| Detect stop sign | Pending training | COCO specialist detector | Exact COCO `stop sign` category audited and converted |
| Use BDD100K | Deferred | Qualitative/domain-shift only under revised dataset strategy | Not downloaded; do not use as empty-label training data |
| Transfer learning | Partial | Fine-tune pretrained YOLO11n weights on each specialist dataset | RoadWork run used pretrained `yolo11n.pt`, 14/50 completed epochs; COCO run not started |
| Geometry-based distance | Partial | Pinhole estimator `Z=fH/h` | `percepta/geometry/distance.py`; camera/object values are illustrative |
| Distance annotation | Implemented, unverified | Combined image/video inference overlay | `scripts/predict.py`; needs trained weights and measured camera inputs |
| Edge optimization | Planned | Compare default GPU precision with FP16 inference; nano model is lightweight baseline | `scripts/benchmark_inference.py`; no measurements yet |
| CPU FPS | Pending | Combined-model inference benchmark | `scripts/benchmark_inference.py`; requires both trained weights |
| GPU FPS | Pending | Combined-model inference benchmark | `scripts/benchmark_inference.py`; requires both trained weights |
| Before/after comparison | Pending | Same images/image size, FP32 versus FP16 GPU | No experiment run |
| Clean modular implementation | Implemented | Separate data, geometry, detection, inference, and scripts modules | Source tree |
| Optional geometry experiments | Not started | Only after core pipeline | Not required by assignment |
