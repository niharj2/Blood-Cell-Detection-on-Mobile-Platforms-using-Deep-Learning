# Blood Cell Detection using Deep Learning on Mobile Platforms

Detecting and counting red blood cells, white blood cells, and platelets in blood smear
images — in real time, on a phone.

**Published at CSCI'23** (10th Annual Conference on Computational Science & Computational
Intelligence), Las Vegas, December 2023.
📄 [IEEE Xplore](https://ieeexplore.ieee.org/document/10590097)

Nihar Jain, Fahim Hasan Khan (UC Santa Cruz)

---

## What this is

A Complete Blood Count is usually done by hand with a hemocytometer. It's slow, tedious, and
the result depends on how good the operator is. This project trains two object detection
models to do the counting from a blood smear image instead, then ships them to iOS and
Android so the detection runs on-device in real time.

Two models were trained and compared:

- **YOLOv8** — one-stage detector, treats detection as a regression problem
- **EfficientDet** — EfficientNet backbone + BiFPN for multi-scale feature fusion

Both detect all three cell types simultaneously. No image segmentation or preprocessing
pipeline required, which is what most earlier work on this problem depends on.

---

## Results

mAP on the held-out test set:

| Model | mAP |
|---|---|
| YOLOv8 | **91.50%** |
| EfficientDet | 86.04% |

YOLOv8 is more accurate, but EfficientDet's variants are smaller, which matters on phones
with limited memory. Detection speed is roughly the same on comparable hardware:

| Variant | Size on device (MB) | Detection speed (ms) |
|---|---|---|
| EfficientDet D0 | 4.6 | 39 |
| EfficientDet D1 | 6.1 | 54 |
| EfficientDet D2 | 7.6 | 67 |
| YOLOv8n | 6.0 | 37 |
| YOLOv8s | 21.5 | 43 |
| YOLOv8m | 49.6 | 63 |

The models also detected all three cell types correctly on random blood smear images pulled
from outside the training datasets, which suggests they generalize rather than memorize.

---

## Dataset

Three public datasets were combined, because none of them alone is big enough:

| Source | Images |
|---|---|
| BCCD (Blood Cell Count and Detection) | 364 |
| CBCC (Complete Blood Cell Count) | 360 |
| Kaggle blood cell detection dataset | 765 |

A lot of the original annotations were wrong and had to be redone. Re-annotation was done
with [AnyLabeling](https://anylabeling.nrl.ai/) using **MobileSAM** (a lightweight Segment
Anything) for AI-assisted labeling, exported as XML. Splitting and resizing went through
Roboflow.

Final dataset after dropping low-quality images:

- **1244** train / **124** validation / **124** test, all resized to 640×480
- **20,192** annotations total — 15,025 RBC, 2,682 WBC, 2,485 Platelet

The class imbalance is inherent to the problem: RBCs are 40–45% of blood cells, WBCs are
about 1%.

---

## Repo structure

```
train.py                      EfficientDet-Lite training (tflite_model_maker)
eval.py                       Evaluation
efficient-delite/             Exported EfficientDet SavedModel + labelmap
Yolo8_200_epochs_Model/       YOLOv8 weights: .pt, .onnx, float16/float32 .tflite
ultralytics_model.pt          Trained YOLOv8 checkpoint
iOS/                          Xcode project (ObjectDetection) — real-time detection
android/                      Android/Gradle app
```

---

## Training

**EfficientDet** — transfer learning from `efficientdet-lite2` (TF Hub feature vector) using
`tflite_model_maker`, loading Pascal VOC annotations with classes `Platelets`, `RBC`, `WBC`.
Trained whole-model rather than just the head.

```bash
python train.py
```

**YOLOv8** — transfer learning via Ultralytics Hub. 25,858,041 trainable parameters, run for
500 epochs with a patience of 50, which triggered early stopping at epoch 433.

Both were trained on a cloud machine with 8 vCPUs, 61 GB RAM, and an **NVIDIA Tesla V100
(16 GB)**.

---

## Mobile deployment

The EfficientDet model was converted to **TensorFlow Lite** and embedded in an iOS app built
on the authoring platform from Khan et al. [10], which does real-time detection and counting
from the camera. The confidence threshold is user-adjustable; 70% was used as the default,
though lower thresholds performed better in practice.

A second Android app was deployed through Ultralytics Hub running the YOLOv8 model. It works
as a demo, but because it isn't open source you can't extend it — which is why the iOS app
uses the open platform instead.

---

## Citation

```bibtex
@inproceedings{jain2023bloodcell,
  title     = {Blood Cell Detection using Deep Learning on Mobile Platforms},
  author    = {Jain, Nihar and Khan, Fahim Hasan},
  booktitle = {2023 International Conference on Computational Science and
               Computational Intelligence (CSCI)},
  year      = {2023},
  publisher = {IEEE},
  url       = {https://ieeexplore.ieee.org/document/10590097}
}
```
