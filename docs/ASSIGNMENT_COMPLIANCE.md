# Assignment compliance

Status is based on the saved Kaggle run artifacts and the user's reported visual review.

| Requirement | Status | Evidence / remaining work |
|---|---|---|
| Detect cone | Implemented and trained | ROADWork YOLO11n, 25 total epochs; validation mAP50 0.611 and mAP50–95 0.347 |
| Detect barrier | Implemented and trained | ROADWork Barrier + visually approved Barricade → barrier; Drum excluded; validation mAP50 0.391 and mAP50–95 0.207 |
| Detect stop sign | Implemented and trained | COCO exact stop sign category, 25 epochs; 69-image validation mAP50 0.885 and mAP50–95 0.771 on a separate best-checkpoint evaluation |
| Transfer learning | Complete for both specialists | Both initialized from pretrained YOLO11n; ROADWork resumed from its 15-epoch checkpoint to 25 total epochs |
| Dataset taxonomy and conversion | Complete for selected training sources | ROADWork and COCO exact class mappings and split counts recorded in README; converted labels were visually checked |
| BDD100K context use | Pending | Not downloaded or reviewed; no BDD labels used or remapped |
| Qualitative predictions | Complete, small sample | Four predictions per specialist were generated and visually reviewed; this is not exhaustive evaluation |
| Combined three-class CLI | Verified | User ran scripts/predict.py on a ROADWork validation image and visually confirmed the annotated output |
| Geometry-based distance | Code implemented, accuracy unvalidated | percepta/geometry/distance.py uses Z=fH/h; camera calibration and physical object heights are assumptions, with no measured distance-error evaluation |
| CPU/GPU/FP16 performance | Complete for a 50-image sample | CPU 129.33 ms/image; T4 FP32 26.21 ms/image; T4 FP16 29.16 ms/image. FP16 was slower in this run; raw reports are in artifacts/evaluation/ |
| FP16 validation comparison | Complete | FP32/FP16 validation metrics were close for both models; COCO validation has only 69 images |
| Failure analysis | Limited sample review only | User reported the eight specialist examples looked good; no categorized failures or broader analysis were recorded |
| Automated tests | Passed | 6 tests passed in 0.04 seconds |

## Selected-checkpoint validation metrics

| Source / class | Images | Instances | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|---:|
| ROADWork / cone | 1,301 | 5,396 | 0.712 | 0.599 | 0.611 | 0.347 |
| ROADWork / barrier | 925 | 2,427 | 0.571 | 0.383 | 0.391 | 0.207 |
| ROADWork / all | 1,718 | 7,823 | 0.642 | 0.491 | 0.501 | 0.277 |
| COCO val2017 / stop_sign | 69 | 75 | 0.915 | 0.800 | 0.885 | 0.771 |

COCO's training-run final evaluation reported mAP50–95 0.764; the later separate evaluation of best.pt reported 0.771. Both values are retained in project documentation. The 69-image validation set is small.
