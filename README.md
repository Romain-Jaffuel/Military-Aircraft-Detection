# Military Aircraft Detection — YOLOv8
This project explores how to improve recognition across dozens of aircraft classes by enriching training data beyond Kaggle, isolating the effect of adding auto-labeled video frames to highlight the role of dataset diversity.

![Detection example](predict/detection_exemple.jpg)

![Detection on a test image](predict/predict_Su57.png)

## Context & Pipeline

1) **V1 — Model trained on images (Kaggle)**  
   - Source: `a2015003713/militaryaircraftdetectiondataset` (Kaggle). Imported via `kagglehub` in the notebook `Military_Aircraft_Detection.ipynb`.  
   - Conversion to YOLO: the CSVs containing `xmin,ymin,xmax,ymax,class` are transformed into `.txt` (YOLO format) and paired with the corresponding `.jpg`. The notebook script (section “dataset → yolo_dataset”) creates `yolo_dataset/images/train` and `yolo_dataset/labels/train`.  
   - Frozen split: before any training, the Kaggle images are split 70 / 15 / 15 into train / val / test (`SPLIT_SEED=42`, stratified so every class appears in the three splits). The lists are versioned in `splits/` and the test split is used **only** for the final evaluation, never for training, weight selection or auto-labeling.  
   - Training (Ultralytics): `yolov8s.pt`, `epochs=30`, `imgsz=640`, `batch=16`, `close_mosaic=10`, `mixup=0.0`, `copy_paste=0.0`, `seed=0`, `deterministic=True`, on `yolo_dataset/data_v1.yaml` (train = `splits/train.txt`).  
     Directory: `YOLOv8s_trained_on_images/` (weights: `weights/best.pt`, logs: `args.yaml`, `results.csv`).

2) **Auto-labeling of videos (Haci Productions) with V1**  
   - Videos per aircraft type downloaded from the YouTube channel `@HaciProductions` (`yt_dlp`).  
   - For each aircraft folder (e.g. `aircraft_video/J-20/*.mp4`): extract one frame every half second, run inference with V1 (`conf=0.25`, `imgsz=640`, `agnostic_nms=True`), then save YOLO labels in folders `*_frames_labeled/` (e.g. `J-20_frames_labeled/`). The boxes come from the detector, the **class comes from the folder name**, mapped to a `data.yaml` class id through the explicit table `video_class_map.csv`; a folder missing from that table raises an error rather than being guessed, and a folder with no Kaggle counterpart is skipped (currently `CH-53`).  
   - `agnostic_nms=True` matters here: the predicted class is discarded in favour of the folder's, so class-aware NMS would turn two class hypotheses on a single aircraft into two identical labels.  
   - Frames are written unmodified; boxes are drawn only on preview copies under `aircraft_video/previews/`, which never enter the dataset.  
   - Aggregation: a routine copies/renames only image+txt pairs into `yolo_dataset/images/train` and `yolo_dataset/labels/train`, boosting both volume and diversity per class. The video frames are listed in `splits/train_video.txt` and go to the **training split only**.

3) **V2 — Model trained on images + auto-labeled videos**
   - Same training setup (Ultralytics), same hyperparameters and same seed as V1 (`epochs=30`, `imgsz=640`, `batch=16`, `close_mosaic=10`, `mixup=0.0`, `seed=0`), started from `yolov8s.pt` as well, on `yolo_dataset/data_v2.yaml` (train = `splits/train.txt` + `splits/train_video.txt`, 25 441 images against 14 456 for V1).  
   - Directory: `YOLOv8S_trained_on_images+videos/` (weights: `weights/best.pt`, logs: `args.yaml`, `results.csv`).

> Classes: **85 categories** (sorted Kaggle class names, order frozen in `splits/classes.txt`).

## Evaluation on the held-out test split
Both models are evaluated on the **same held-out Kaggle test split** (`splits/test.txt`, 3101 images, 5617 instances), which neither of them has seen: no training, no weight selection, no auto-labeling. The script outputs `reports/comparison_test.csv` with the overall metrics and `reports/per_class_map.csv` with the per-class AP50-95 of both models, flagged by whether the class received video frames.

- Ultralytics eval settings: `imgsz=640`, `conf=0.001`, `iou=0.6`.  
- Both models expose `nc=85` (consistent with `data.yaml`).

### Results
| Model | F1 | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Inference (ms/img) |
|---|---:|---:|---:|---:|---:|---:|
| **V2 — Images+Videos** (`YOLOv8S_trained_on_images+videos/weights/best.pt`) | **0.6247** | 0.7101 | 0.5576 | 0.6438 | 0.5662 | 4.94 |
| **V1 — Images (Kaggle)** (`YOLOv8s_trained_on_images/weights/best.pt`) | 0.6124 | 0.7025 | 0.5427 | 0.6247 | 0.5477 | 4.96 |

**Delta (V2 − V1)**:  
F1 **+0.0123**, Precision **+0.0075**, Recall **+0.0149**, mAP50 **+0.0191**, mAP50-95 **+0.0185**, speed −0.02 ms/img.

Per class, the gain sits where the frames were actually added (mean AP50-95):

| Classes | V1 | V2 | Delta | Improved |
|---|---:|---:|---:|---:|
| enriched with video (37) | 0.5651 | 0.6180 | **+0.0529** | 30 / 37 |
| not enriched (48) | 0.5342 | 0.5263 | −0.0080 | 21 / 48 |

**Interpretation (personal opinion)**: Adding video frames increases variability (angles, backgrounds, weather, resolution), which **improves recall in particular** and thus also boosts F1 and mAP. The overall gain is small, about two points, but it is concentrated on the classes that received frames, while the others drift down slightly — the expected shape when a third of the training set is added to 37 of the 85 classes. Keeping only the 63 classes with at least 30 test instances, so single-instance classes do not dominate, the enriched ones gain +0.037 on average with 25 of 32 improving (sign test p = 0.002) against −0.007 and 13 of 31 for the others (p = 0.47, i.e. noise). The runtime overhead is negligible.
The comparison CSVs are versioned: `reports/comparison_test.csv` and `reports/per_class_map.csv`.

### Limitations
- **The video labels are not ground truth.** The boxes come from V1, so V2 is partly trained on its predecessor's output and a systematic error made by V1 is reinforced rather than corrected. The class is trusted from the folder, so any other aircraft in a frame — and the occasional false positive, such as a missile on a pylon — carries the folder's class.
- **Frames from one video are near-duplicates.** At two frames per second consecutive frames are highly correlated, so 10 985 video frames inflate the volume far more than the diversity.
- **Close-ups and cockpit shots are labeled as the aircraft.** About 10% of the boxes cover more than 85% of the frame, including cockpit interiors and ground-crew shots where the box is little more than the whole image.
- **Only 37 of the 85 classes get video frames**, and unevenly: F22, F16 and F35 account for about a quarter of them. Frames where V1 detects nothing keep no label file and are dropped, which biases the video set towards the views V1 already handles well.
- **One run per model, one seed.** The two-point overall gap is a single measurement; it is the per-class breakdown that makes the effect hard to attribute to run-to-run variance.
- **V2 sees more training images than V1.** The experiment measures "add these video frames", not "video frames beat the same number of Kaggle images".

### Dataset checks
`pytest tests` verifies, without a GPU, that the three splits do not intersect, that every video frame carries the class id of its folder, and that no video frame reaches val or test.

## Quick test on a single image

You can run inference either from **Python** or from the **CLI**. Below are copy-pasteable examples for both **V2 (images+videos)** and **V1 (images only)** on Windows paths with spaces.

### Python (recommended)

```python
from ultralytics import YOLO

# --- Pick your model ---
# V2 (images + auto-labeled video frames)
model_path = r"YOLOv8S_trained_on_images+videos/weights/best.pt"
# V1 (images/Kaggle only)
# model_path = r"YOLOv8s_trained_on_images/weights/best.pt"

# --- Single image to test ---
image_path = r"test_data/detection_example.jpg"

# Load model
model = YOLO(model_path)

# Inference
results = model.predict(
    source=image_path,
    imgsz=640,           # keep 640 unless objects are tiny
    save=True, 
    project=r"predict",
    name="v2_single_image",
    exist_ok=True
)

# Print detections (class name, conf, box)
names = model.names
for r in results:
    for b in (r.boxes or []):
        cls = int(b.cls.item())
        conf = float(b.conf.item())
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
        print(f"{names.get(cls, cls)}  conf={conf:.3f}  xyxy=({x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f})")

print("Annotated image saved under the 'predict/v2_single_image' folder.")
```

## Video inference
V2 run over `test_data/fighter_video3.mp4` (`conf=0.25`, `agnostic_nms=True`), 328 frames. The class often flickers between lookalikes from one frame to the next — the detector has no temporal memory, and voting the class over a few frames would smooth it out.

![Video inference with V2](predict/fighter_video3.gif)

Case study on one class, A10, where the gain and its limits are both visible: [`reports/case_study_A10.md`](reports/case_study_A10.md).

## Closing Notes

This project provides a practical example of how combining open datasets with video mining can improve real-world object detection. Contributions are welcome
