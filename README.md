# Percepta: ERIC Robotics Object Detection

**Candidate:** Aniket Kumar Singh  
**Contact:** 9234447353 · contactwaniket@gmail.com

Percepta is a modular perception baseline for detecting work-zone objects and stop signs, estimating approximate monocular distance, and benchmarking inference. Its detectors are separate YOLO11n specialists whose outputs share the project vocabulary: `cone`, `barrier`, and `stop_sign`.

## Dataset strategy

> BDD100K was retained for its diverse driving-scene imagery and road-context information. However, its standard object-detection annotations do not provide dedicated classes for all assignment-required navigation objects. Therefore, supplementary annotated datasets are used to provide the required cone, barrier, and stop-sign classes.

This is the project’s dataset-selection rationale. **BDD100K was not downloaded or used in the reported training/evaluation runs.** Its qualitative context review remains pending. BDD100K generic `traffic sign` labels were not relabeled as `stop_sign`; no partially labeled BDD images were used as empty-label training data.

| Dataset | Role in this run | Classes used | Annotation format/status |
|---|---|---|---|
| ROADWork | Primary work-zone/navigation detector | `Cone` → `cone`; `Barrier` + visually approved `Barricade` → `barrier`; `Drum` excluded | Supplied COCO-like JSON annotations and ZIP image archive; converted to YOLO |
| COCO 2017 | Stop-sign specialist | Exact `stop sign` category (ID 13) | COCO instances JSON and JPEG images; converted to one-class YOLO |
| BDD100K | Intended driving-context review | No classes used in training | Not downloaded or inspected for this run |
| TT100K | Considered as optional stop-sign supplement | None used | Annotation audit found 16 candidate `ps` train instances; excluded because COCO supplied the selected stop-sign labels |

The two training datasets were kept separate because each source has incomplete labels for the other detector’s target classes. ROADWork images were never assigned fabricated stop-sign labels, and generic signs were not remapped.

## Dataset counts

Counts below are from the verified conversion outputs. ROADWork's 5,318 train and 2,098 validation source images contain other objects as well; only images with the selected `cone`/`barrier` labels were emitted to this detector's YOLO folders.

| Dataset/split | Images used | Instances by final class |
|---|---:|---|
| ROADWork train | 4,322 | cone 14,818; barrier 6,786 |
| ROADWork validation | 1,718 | cone 5,436; barrier 2,518 |
| COCO train2017 | 1,734 | stop_sign 1,983 |
| COCO val2017 | 69 | stop_sign 75 |

ROADWork conversion ignored 39,153 train and 13,307 validation instances outside the approved target mapping. Its validation counts after Ultralytics removed duplicate labels while scanning were 5,396 cones and 2,427 barriers; those are the counts used in the final validation table. COCO validation is small and its scores should be treated as an initial estimate.

## Training

Both specialists were transfer-learned from pretrained `yolo11n.pt` using Ultralytics 8.4.224 on Kaggle with a Tesla T4 GPU. The ROADWork run resumed from the saved Colab `last.pt` checkpoint at 15 completed epochs and stopped after 25 total epochs. The COCO stop-sign model was initialized from pretrained `yolo11n.pt` and trained for 25 epochs.

| Model | Classes | Total epochs | Image size | Batch | Saved best checkpoint |
|---|---|---:|---:|---:|---|
| ROADWork YOLO11n | cone, barrier | 25 (15 resumed + 10) | 640 | 4 | [roadwork_best.pt](artifacts/models/roadwork_best.pt) |
| COCO YOLO11n | stop_sign | 25 | 640 | 8 | [coco_stop_sign_best.pt](artifacts/models/coco_stop_sign_best.pt) |

Training arguments, epoch-by-epoch CSV logs, plots, and confusion matrices are included under [artifacts/training](artifacts/training/).

## Validation results

These are observed validation metrics from the selected checkpoints, not projections.

| Model/split | Class | Images | Instances | Precision | Recall | mAP50 | mAP50–95 |
|---|---|---:|---:|---:|---:|---:|---:|
| ROADWork val | cone | 1,301 | 5,396 | 0.712 | 0.599 | 0.611 | 0.347 |
| ROADWork val | barrier | 925 | 2,427 | 0.571 | 0.383 | 0.391 | 0.207 |
| ROADWork val | all | 1,718 | 7,823 | 0.642 | 0.491 | 0.501 | 0.277 |
| COCO val2017 | stop_sign | 69 | 75 | 0.915 | 0.800 | 0.885 | 0.771 |

The COCO training-run final validation reported mAP50–95 of 0.764; a separate validation run of the selected `best.pt` reported 0.771. The latter is shown in the table. The validation set contains only 69 positive images, so this result has limited statistical coverage.

### Training curves

![ROADWork YOLO11n training and validation curves](artifacts/training/roadwork_to_25/results.png)

![COCO stop-sign YOLO11n training and validation curves](artifacts/training/coco_stop_sign_25/results.png)

### Validation examples from the training runs

![ROADWork validation predictions](artifacts/training/roadwork_to_25/val_batch0_pred.jpg)

![COCO stop-sign validation predictions](artifacts/training/coco_stop_sign_25/val_batch0_pred.jpg)

## Sample predictions

Four validation images per specialist were run through its trained model. The user visually reviewed these eight annotated images and confirmed that the detections looked good. These are qualitative examples, not an exhaustive error analysis.

![ROADWork sample prediction](artifacts/predictions/roadwork/los_angeles_cc06242ad34a4b7189788da71540ffeb_000001_12600.jpg)

![COCO stop-sign sample prediction](artifacts/predictions/coco_stop_sign/000000192716.jpg)

All eight images are in [artifacts/predictions](artifacts/predictions/).

The prediction cell reported approximately 5.1 ms/image for ROADWork at 384×640 and 7.8 ms/image for COCO at 640×640 on the T4. These are single-run specialist timings at different input sizes, **not** directly comparable with each other.

### Combined inference and automated tests

The user ran the combined `scripts/predict.py` command on a ROADWork validation image, visually checked the annotated output, and confirmed that it worked. The project test suite also passed: **6 passed**.

### Controlled inference benchmark

The combined two-model pipeline was benchmarked on the same 50 sorted ROADWork validation images at 640px, with 10 warm-up predictions per mode, on a Kaggle Tesla T4:

| Device/mode | Mean latency | Median latency | P95 latency | Throughput | Detections emitted |
|---|---:|---:|---:|---:|---:|
| CPU, FP32/default | 129.33 ms/image | 127.92 ms | 138.10 ms | 7.73 images/s | 229 |
| Tesla T4, FP32/default | 26.21 ms/image | 25.97 ms | 28.56 ms | 38.15 images/s | 229 |
| Tesla T4, FP16 | 29.16 ms/image | 28.40 ms | 32.83 ms | 34.30 images/s | 230 |

FP16 was about 11% slower than GPU FP32 by mean latency in this run and emitted one additional detection. Ultralytics emitted a deprecation warning for the benchmark's `half` option. Raw benchmark reports and the validation comparison are in [artifacts/evaluation](artifacts/evaluation/).

### FP32 versus FP16 validation

Each specialist was evaluated on its own validation split with AMP disabled. FP16 produced very small metric differences on these validation sets:

| Model | Precision | mAP50 | mAP50–95 |
|---|---|---:|---:|
| ROADWork | FP32 | 0.642 | 0.2774 |
| ROADWork | FP16 | 0.641 | 0.2761 |
| COCO stop sign | FP32 | 0.908 | 0.7666 |
| COCO stop sign | FP16 | 0.909 | 0.7654 |

These observed metric changes are small; the COCO validation set has only 69 images. For this run, FP16 did not improve pipeline speed.

## Assignment deliverables checklist

| Deliverable | Status | Evidence or remaining work |
|---|---|---|
| Detect cones and barriers | Complete | Trained ROADWork YOLO11n checkpoint, validation metrics, and sample predictions included |
| Detect stop signs | Complete | Trained COCO YOLO11n checkpoint, validation metrics, and sample predictions included |
| Transfer learning and training evidence | Complete | 25-epoch runs; checkpoints, arguments, CSV logs, plots, and confusion matrices included |
| Dataset rationale and annotation handling | Complete for selected training datasets | ROADWork and COCO mappings/counts documented; BDD100K was not used to train these detectors |
| Combined inference | Complete | CLI run and annotated output visually checked by the user |
| Distance estimation | Implemented; empirical validation remains | Example camera calibration and object dimensions are assumptions; measured-distance error has not been evaluated |
| Validation examples and qualitative review | Complete for a small sample | Four images per specialist were visually reviewed; this is not a comprehensive error study |
| CPU, GPU FP32, and GPU FP16 benchmark | Complete for a 50-image sample | Reports included; FP16 was slower than GPU FP32 in this run |
| Automated tests | Complete | 6 passed |
| BDD100K driving-context review | Not completed | No BDD100K images were downloaded or reviewed |
| Systematic failure analysis | Not completed | No categorized misses/false positives were recorded; the reviewed sample was small |
| Submission email | Drafted, not sent | Draft provided in this conversation; email has not been sent |

## Running inference

Install the training and vision dependencies:

```bash
python -m pip install -e ".[train]"
```

Run the combined two-specialist inference CLI on an image:

```bash
PYTHONPATH=. python scripts/predict.py \
  --roadwork-model artifacts/models/roadwork_best.pt \
  --stop-sign-model artifacts/models/coco_stop_sign_best.pt \
  --source /path/to/input.jpg \
  --output outputs/annotated.jpg \
  --camera-config configs/camera.example.yaml \
  --device 0
```

The project also supports video and webcam sources. The combined `scripts/predict.py` command was run successfully on a ROADWork validation image and its annotated output was visually confirmed.

## Distance estimation and limitations

The geometry module uses the pinhole approximation `Z = fH/h`, where `f` is focal length in pixels, `H` is assumed object height, and `h` is the detected box height. The example camera configuration contains illustrative assumptions. No measured camera calibration, object dimensions, or distance-error validation was supplied. Treat any distance output as approximate and uncalibrated; do not present it as a measured range.

Remaining evaluation work: BDD100K qualitative context review, measured distance-error validation with real calibration, and systematic failure analysis on a broader sample.

## Repository contents

- `percepta/`: modular detection, geometry, dataset inspection, and inference code
- `scripts/`: dataset preparation, prediction, restore, audit, and benchmark commands
- `configs/`: dataset and example camera configuration
- `artifacts/models/`: selected best checkpoints
- `artifacts/training/`: actual training arguments, CSV logs, curves, confusion matrices, and validation examples
- `artifacts/predictions/`: eight visually reviewed annotated sample images
- `artifacts/evaluation/`: benchmark JSON reports, FP32/FP16 validation metrics, and test output
- `tests/`: unit tests (6 passed)

Dataset archives, extracted datasets, caches, and credentials are excluded from Git. ROADWork source data is attributed to its provider; use of each dataset remains subject to its license and terms.
