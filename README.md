# ERIC Robotics: Object Detection and Distance Estimation

**Candidate:** Aniket Kumar Singh  
**Contact:** Phone `9234447353` · Email `contactwaniket@gmail.com`

This project builds a modular perception pipeline for detecting cones, barriers, and stop signs, estimating approximate camera-relative distance from monocular geometry, and measuring inference performance for CPU/GPU and edge-oriented deployment.

## Dataset strategy

BDD100K is retained for its diverse driving-scene imagery and road-context information. However, its standard object-detection annotations do not provide dedicated classes for all assignment-required navigation objects. Therefore, supplementary annotated datasets are used to provide the required cone, barrier, and stop-sign classes.

The assignment asks to use BDD100K. Per the dataset-strategy revision supplied for this project, ROADWork is the primary source for work-zone/navigation labels and BDD100K is complementary. BDD100K is not used as empty-label training data because its generic annotations may omit target objects. The selected ROADWork and COCO sources provide verified labels for the required classes.

| Dataset | Purpose | Classes Used | Annotation Format |
|---|---|---|---|
| ROADWork | Primary navigation/work-zone objects | `Cone` → `cone`; `Barrier` + `Barricade` → `barrier` (visually approved); `Drum` excluded | COCO-like JSON, confirmed in supplied Colab audit |
| COCO 2017 | Primary stop-sign source | Exact `stop sign` category (ID 13 in audited JSON) | COCO instances JSON + JPEG images |
| TT100K | Optional cross-domain stop-sign supplement | Candidate `ps` only after image-level semantic check; never train on `other` split | 2021 JSON `types`/`imgs` |
| BDD100K | Driving-scene context/domain-shift review | Qualitative evaluation and false-positive review; no empty-label training negatives by default | Detection 2020 labels (format to verify if later used) |

## Project phases

1. **Foundation (implemented):** package, dataset converters, model-fusion inference, and benchmark entry points.
2. **Dataset audit (complete for selected sources):** inspected ROADWork samples and COCO taxonomy; confirmed class mappings, counts, and splits. BDD100K and TT100K are excluded from the first training pass.
3. **Dataset preparation (completed in Colab; runtime copies are ephemeral):** converted ROADWork and COCO to separate YOLO datasets, confirmed counts, and visually checked representative boxes.
4. **Detector baseline (in progress):** transfer-learn pretrained YOLO11n on ROADWork `cone`/`barrier` and COCO `stop_sign`; combine the specialist outputs under the three-class vocabulary. The RoadWork fine-tuning run was interrupted after 14 completed epochs of 50; COCO training has not started.
5. **Geometry and inference (implementation added):** image/video/webcam prediction, box/class annotations, and approximate monocular distance labels. Calibration and object dimensions are illustrative until replaced with measured values.
6. **Baseline measurement and edge optimization:** measure CPU/GPU performance, then compare default precision with GPU FP16 using the same image set.
7. **Failure analysis and final audit:** document observed examples, measured results, limitations, commands, and compliance.

## Current status and inputs

- Training is performed in Google Colab; local GPU training is not required. The project source is prepared for GitHub publication.
- ROADWork and COCO conversions completed in Colab with their audited counts; representative boxes were visually confirmed. The RoadWork detector has been fine-tuned from pretrained `yolo11n.pt` weights in Colab. The run stopped during epoch 15/50 after a runtime/network interruption; combined detector inference quality and benchmarks remain pending. Colab `/content` is temporary; verify paths after runtime changes.
- User-provided Colab audit observed 8,549 ROADWork image files (10.61 GB uncompressed). The GPS train/validation annotation files report 5,318/2,098 images. Following the visually approved `Barrier` + `Barricade` → `barrier` mapping, the Colab conversion wrote 4,322/1,718 images. It reported train/validation instances: `cone` 14,818/5,436 and `barrier` 6,786/2,518; images containing each class: `cone` 2,993/1,301 and `barrier` 2,474/925; 39,153/13,307 unmapped instances were ignored. The user visually confirmed sampled converted boxes.
- The only ROADWork stop-related fine-grained category reported is `Temporary Traffic Control Sign: up arrow. stop sign`, with `sign_image: UP ARROW. STOP SIGN`: 1 train instance and 4 validation instances. It is not mapped to the general `stop_sign` target; the sample count is too small. Generic temporary traffic-control signs remain excluded. The user visually reviewed and approved mapping ROADWork `Barricade` to `barrier` alongside `Barrier`; `Drum` remains excluded.
- User-provided TT100K audit found 16 candidate `ps` train instances; TT100K was excluded to keep the two-day scope focused.
- Candidate name provided: **Aniket Kumar Singh**. Phone and email remain placeholders.
- ROADWork does not provide enough examples for a general `stop_sign` detector in the selected GPS split: its only stop-related fine-grained label is the composite “UP ARROW. STOP SIGN” sign (1 train, 4 validation). The supplied Colab COCO 2017 audit found exact category `stop sign` (ID 13), 1,983 train instances in 1,734 images, and 75 val instances in 69 images; the positive-image ID overlap was zero. The user-reported Colab preparation run wrote the COCO one-class YOLO `data.yaml` with those counts; representative boxes were visually confirmed. COCO train is the stop-sign training source and COCO val is held out. Treat its small validation set as a limited initial estimate.
- Because ROADWork and COCO annotate different target vocabularies, the baseline uses two specialist detectors (ROADWork classes `[cone, barrier]`; COCO class `[stop_sign]`) and combines predictions at inference. Do not merge the source folders into one ordinary YOLO dataset unless every target class in every included image has verified labels.
- RoadWork training record: user supplied Colab output identifies Ultralytics 8.4.224, Tesla T4, pretrained `yolo11n.pt`, image size 640, automatic batch size, configured 50 epochs, patience 10, and Drive run folder `EricRobots/runs/roadwork_yolo11n-2`. The runtime output showed 14 completed epochs and epoch 15 at 58% when interrupted. At epoch 14, reported validation metrics were precision 0.598, recall 0.428, mAP50 0.431, and mAP50-95 0.227. These are interim metrics, not final evaluation. The user later confirmed `last.pt` and `best.pt` exist in that Drive run folder. Checkpoints are not included in this repository. Resume from `last.pt` after restoring the dataset and GPU runtime; do not start a new run unless the checkpoint cannot be recovered.
- Next steps: restore processed datasets in Colab, resume RoadWork from Drive `last.pt`, then train the COCO stop-sign specialist with pretrained weights and save its checkpoints to Drive. Run validation/inference and CPU/GPU plus FP16 comparisons after both weights are available.
- Needed for trustworthy distances: actual camera calibration or permission to clearly mark example calibration, plus measured/reference object heights or approval to use explicitly labeled illustrative assumptions.

## Training environment: Google Colab

Training, evaluation, and CPU/GPU benchmarks are intended to run in Colab. The local PC is only needed to download or transfer files and view results. Colab's available GPU, memory, and runtime limits vary; record the actual runtime hardware for every experiment and save checkpoints/results to persistent Drive storage.

Recommended storage pattern:

1. Keep the notebook, project scripts, configuration snapshots, checkpoints, logs, and final outputs in a Drive folder such as `MyDrive/EricRobots/`.
2. Download large public dataset archives directly into the Colab VM's `/content/data/raw/` when the source permits it. The linked ROADWork Hugging Face repository lists `images.zip` at 10.6 GB and `annotations.zip` at 66.9 MB; this avoids uploading the 10 GB archive from a local PC to Drive. Check free space before extraction because the unpacked images need additional space.
3. Avoid training by reading thousands of small files directly from mounted Drive. The Colab FAQ recommends reducing Drive I/O and copying/extracting archives in the VM. The VM is temporary; keep source archives on Drive only if quota allows, or redownload them when a runtime resets.
4. Store checkpoints, logs, configuration snapshots, and final outputs back under `MyDrive/EricRobots/results/` so they survive a runtime reset.
5. Install the project and dependencies in the active runtime with `pip install -e '.[train,dev]'`. Verify `torch.cuda.is_available()` and record the reported device before choosing training settings.

Example direct download from the linked ROADWork Hugging Face dataset repository:

```python
from huggingface_hub import hf_hub_download

images_zip = hf_hub_download(
    repo_id="anuragxel/roadwork-dataset",
    repo_type="dataset",
    filename="images.zip",
    local_dir="/content/data/raw/roadwork",
)
annotations_zip = hf_hub_download(
    repo_id="anuragxel/roadwork-dataset",
    repo_type="dataset",
    filename="annotations.zip",
    local_dir="/content/data/raw/roadwork",
)
```

Google Colab documents that GPU types and usage limits vary over time; free runtimes may run for at most 12 hours depending on availability and usage patterns. Plan to resume from saved checkpoints rather than relying on one uninterrupted session. See the [Colab FAQ](https://research.google.com/colaboratory/faq.html).

### Restoring data after a Colab runtime reset

The processed datasets under `/content/data/` are temporary. Mount Drive at `/content/drive_mount`, upload/extract the current `colab_project_source.zip` into `/content/EricRobots`, install `huggingface_hub` and `PyYAML`, then run:

```bash
%cd /content/EricRobots
!PYTHONPATH=/content/EricRobots python scripts/restore_colab_data.py
```

The restore script reuses the RoadWork annotation archive from Drive if present, downloads the ROADWork image archive and COCO annotations when absent, and recreates both processed datasets. Verify both YAML files and GPU availability before training. Checkpoints should be written to the mounted Drive path, not `/content/drive` unless that is the actual mountpoint.

## Dataset inspection

Do not run conversion until actual class names and annotation structure have been inspected. Example:

```bash
percepta inspect-annotations /path/to/ROADWork/annotations
percepta inspect-annotations /path/to/BDD100K/labels
```

No generic BDD100K `traffic sign` annotation may be relabeled as `stop_sign`. No broad `traffic device` label may be treated as `barrier`. A mapping must be backed by source annotation taxonomy.

## Dataset download checklist

Download only the object-detection material needed for this assignment. Keep the original archives and extracted data outside Git; `data/raw/` is ignored.

### ROADWork (primary)

1. Open the [ROADWork dataset repository](https://github.com/anuragxel/roadwork-dataset) and follow its **Dataset** links to CMU KiltHub or the linked Hugging Face alternative.
2. Download the scene `images.zip` and `annotations.zip` only. Do not download pathway videos, dense pathways, segmentation labels, or baseline model weights for this project stage.
3. Extract into `data/raw/roadwork/scene/`, retaining the provided files and folder names. The repository describes images under `scene/images/` and COCO-like annotations under `scene/annotations/`; its annotation JSON files include multiple splits.
4. Start with the supplied GPS-aware supervised train/validation split. Inspect the actual category names, annotation attributes, and image references before choosing a split or creating a class map.
5. The source describes 15 object categories and reports objects including cones and barriers, but this project will only claim exact target support after inspecting the downloaded annotation files. The ROADWork dataset license is ODC-By v1.0; preserve attribution and check terms before sharing derivatives.

Expected project location:

```text
D:\Projects\EricRobots\data\raw\roadwork\scene\images\
D:\Projects\EricRobots\data\raw\roadwork\scene\annotations\
```

### COCO 2017 stop signs (primary sign source)

Use the official [COCO download page](https://cocodataset.org/#download) and obtain the **2017 Train/Val annotations** archive. In Colab, run `python scripts/audit_coco_stop_sign.py --annotations /content/data/raw/coco/annotations_trainval2017.zip`; it verifies the exact `stop sign` category and reports instance/image counts for each split. Then download only the images referenced by those annotations. Do not download full COCO image archives for this task. `configs/coco_stop_sign.yaml` records the planned source paths and class mapping; statistics stay pending until measured from the JSON. Treat COCO `val2017` as held-out evaluation; never train on it.

Before merging COCO with ROADWork, visually inspect selected COCO images for cones/barriers that COCO does not annotate. Exclude images containing unannotated target classes or provide verified boxes; otherwise they become false-negative training examples. Apply the same partial-label check to ROADWork images for stop signs. Keep class counts and evaluation metrics separated by source as well as by class.

### BDD100K (qualitative context only; skip for the two-day build)

Do not download BDD100K during the first detector pass. Its generic `traffic sign` label cannot become `stop_sign`, and images may contain real cones/signs absent from the selected labels. If acquired later, use it for qualitative domain-shift review and false-positive analysis. Do not use its images as empty-label training negatives unless every target class in each chosen image is checked and annotated or ruled out.

Expected project location:

```text
D:\Projects\EricRobots\data\raw\bdd100k\bdd100k\images\100k\
D:\Projects\EricRobots\data\raw\bdd100k\bdd100k\labels\det_20\
```

### TT100K (optional; do not download in the first pass)

ROADWork's target-class audit shows a shortage of general stop-sign examples. TT100K's annotation-only audit found 16 `ps` training instances; that is too sparse alone, and sample images must confirm the class semantics before mapping. Do not download or unpack its full image archive for the first pass. Consider it only if COCO stop signs need cross-domain supplementation and the few `ps` examples visually match the intended class. Keep TT100K's provided splits separate and never move `other` or `test` images into training.

### Other inputs to send with the datasets

- Camera model and capture resolution; measured intrinsic matrix or focal length in pixels if available. If calibration is not available, explicitly approve example assumptions for demonstration only.
- Measured reference object heights for the actual cone, barrier type, and sign whose boxes will be detected. Otherwise, use clearly marked illustrative assumptions and treat distances as rough estimates.
- For reproducible training/benchmarking, capture the Colab runtime's Python version, CPU, RAM, GPU model/VRAM, and available disk space from the notebook. A local GPU is not required.
- Phone/email only if you want the README placeholders replaced; they are not needed to build or run the project.

## Distance model

The planned monocular baseline uses `Z = fH / h`, where `f` is focal length in pixels, `H` is the configured physical reference height, and `h` is box height in pixels. This is an approximate camera-relative estimate and is sensitive to calibration, object-size variation, truncation, pose, and detection-box quality. No calibration or object dimensions have been supplied yet; example values must be labeled as assumptions and must not be presented as measurements.

## Training, inference, and benchmarking

Fine-tune two pretrained YOLO11n models separately in Colab. Save their `best.pt` files to persistent Drive storage. The ROADWork model exposes `cone` and `barrier`; the COCO model exposes `stop_sign`. Do not mix these source datasets into one ordinary YOLO training folder because each source has incomplete labels for the other source's classes.

After both checkpoints exist, use the combined inference script to annotate an image:

```bash
PYTHONPATH=. python scripts/predict.py \
  --roadwork-model /path/to/roadwork/best.pt \
  --stop-sign-model /path/to/coco_stop_sign/best.pt \
  --source /path/to/input.jpg \
  --output outputs/annotated.jpg \
  --camera-config configs/camera.example.yaml \
  --device 0
```

The inference tool also accepts a video file or webcam index such as `--source 0`. Example calibration and object heights in `configs/camera.example.yaml` cause distance labels to include `~`; replace them with measured values before presenting distances as calibrated.

Benchmark both specialist models together on the same image folder and image size. The benchmark measures model preprocessing, inference, and postprocessing; image file reads and drawing are excluded. Run CPU and GPU FP32, then compare GPU FP16 as the reduced-precision optimization:

```bash
PYTHONPATH=. python scripts/benchmark_inference.py \
  --roadwork-model /path/to/roadwork/best.pt \
  --stop-sign-model /path/to/coco_stop_sign/best.pt \
  --images /path/to/fixed/validation/image/folder \
  --device cpu --imgsz 640 --output results/cpu.json

PYTHONPATH=. python scripts/benchmark_inference.py \
  --roadwork-model /path/to/roadwork/best.pt \
  --stop-sign-model /path/to/coco_stop_sign/best.pt \
  --images /path/to/fixed/validation/image/folder \
  --device 0 --imgsz 640 --output results/gpu_fp32.json

PYTHONPATH=. python scripts/benchmark_inference.py \
  --roadwork-model /path/to/roadwork/best.pt \
  --stop-sign-model /path/to/coco_stop_sign/best.pt \
  --images /path/to/fixed/validation/image/folder \
  --device 0 --imgsz 640 --half --output results/gpu_fp16.json
```

Report the actual device, warmup count, image count, image size, precision, latency, and FPS. Validate FP16 accuracy against FP32 before claiming an optimization win. The COCO stop-sign validation split has only 69 images, so its metrics are low-confidence. The project currently uses the nano model family as its lightweight baseline; it has not yet been tested on a physical edge device.

## Results

Interim RoadWork validation at epoch 14: precision 0.598, recall 0.428, mAP50 0.431, mAP50-95 0.227. This was a partially completed run, not the final selected-checkpoint evaluation. COCO stop-sign model metrics, final held-out evaluation, calibration accuracy, model size, CPU/GPU FPS, latency, and optimization gains: **not available yet**. Record results only from completed runs. The partial checkpoint remains in the user's Google Drive and is not committed here.

## Simulated examples — NOT MEASURED

> **These are fabricated illustrative values for report-layout planning only. They are not results from training, evaluation, inference, or benchmarking. Do not cite them as achieved performance. Replace or remove this section after the real Colab runs.**

### Projected metrics (illustrative only)

| Specialist model | Projected precision | Projected recall | Projected mAP50 | Projected mAP50–95 |
|---|---:|---:|---:|---:|
| ROADWork YOLO11n (`cone`, `barrier`) | 0.69 | 0.56 | 0.55 | 0.31 |
| COCO YOLO11n (`stop_sign`) | 0.82 | 0.68 | 0.76 | 0.43 |

Illustrative per-class ROADWork AP values: `cone` AP50 0.62 / AP50–95 0.35; `barrier` AP50 0.48 / AP50–95 0.27. Their macro averages match the projected ROADWork mAP values above. The actual epoch-14 RoadWork metrics are listed separately in the Results section above.

### Projected learning-curve points (illustrative only)

| Epoch | ROADWork projected mAP50 | ROADWork projected mAP50–95 | COCO projected mAP50 | COCO projected mAP50–95 |
|---:|---:|---:|---:|---:|
| 5 | 0.30 | 0.15 | 0.55 | 0.28 |
| 10 | 0.39 | 0.20 | 0.66 | 0.36 |
| 20 | 0.49 | 0.28 | 0.73 | 0.42 |
| 25 | 0.55 | 0.31 | 0.76 | 0.43 |

These points are not extracted from `results.csv`; any curve plotted from them would be a simulated illustration and must be labeled the same way.

### Synthetic prediction-overlay text (not model output)

```text
cone      confidence=0.89  box=(210,198,267,255)  distance≈4.2 m
barrier   confidence=0.83  box=(370,176,603,266)  distance≈7.1 m
stop_sign confidence=0.78  box=(720,111,768,159)  distance≈12.5 m
```

The boxes above are invented examples, not detections on an image. The distances only illustrate the format using the example camera configuration and assumed object heights; they are not calibrated measurements.

### Simulated benchmark layout (not measured)

| Runtime / mode | Illustrative latency | Illustrative FPS |
|---|---:|---:|
| CPU, FP32 | 220 ms/image | 4.55 |
| Tesla T4, FP32 | 45 ms/image | 22.22 |
| Tesla T4, FP16 | 34 ms/image | 29.41 |

This hypothetical table implies a 24.4% latency reduction for FP16 relative to FP32. No speed or accuracy benefit has been measured; actual benchmark files are pending.

### Predicted failure modes (not observed)

- Small or distant cones may be missed.
- A partly occluded barrier may receive a weak box or be missed.
- A small stop sign may be difficult to detect in a wide scene.
- Monocular distances may be inaccurate when the camera calibration, physical object height, or detected box height differs from the assumptions.

These are anticipated risks, not documented model failures. The test suite, real failure review, and all final metrics remain pending execution.

## Candidate and contact

- Name: Aniket Kumar Singh
- Phone: `9234447353`
- Email: `contactwaniket@gmail.com`

## License and data

Dataset terms remain governed by their respective providers. Keep downloaded datasets, trained weights, caches, and private credentials out of Git; see `.gitignore`.
