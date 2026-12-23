# DefectLab
### Intelligent Industrial Visual Inspection & Anomaly Detection

**An end-to-end computer vision platform for automated quality inspection, combining unsupervised anomaly detection, defect segmentation, object detection, and quantitative model evaluation.**

DefectLab addresses a central challenge in industrial quality control: identifying defective products reliably, localizing imperfections, and evaluating different AI approaches under a unified inspection workflow.

Built with PyTorch and FastAPI, the platform brings together complementary computer vision techniques to investigate how industrial defects can be detected, localized, and classified. It combines unsupervised methods that learn from normal samples with supervised models trained to recognize known defect patterns.

The result is not just a collection of trained models, but an experimental inspection platform that makes model performance measurable and different approaches comparable.

---

## Why DefectLab?

Traditional visual inspection can be time-consuming, repetitive, and difficult to scale consistently. Deep learning offers opportunities to automate parts of this process, but industrial inspection presents specific challenges:

- **Limited defect examples:** Defective samples are often less available than normal production samples.
- **Unknown anomalies:** A model should ideally identify unusual patterns without requiring examples of every possible defect.
- **Precise localization:** Detecting a defective image is not enough; identifying the affected region is also important.
- **Model selection:** Different approaches have different strengths, and their performance must be evaluated quantitatively.

DefectLab explores these challenges through multiple complementary approaches.

## Core Capabilities

| Capability | Implementation | Value |
|---|---|---|
| Unsupervised anomaly detection | PatchCore | Identifies deviations from normal visual patterns without defect labels during training |
| Reconstruction-based detection | U-Net Autoencoder | Detects anomalies through reconstruction errors |
| Anomaly fusion | Combined anomaly maps | Explores complementary detection signals |
| Defect segmentation | Supervised U-Net | Produces pixel-level defect masks |
| Defect detection and classification | YOLO11 | Detects defects and predicts defect categories |
| Model evaluation | Custom evaluation pipeline | Measures detection, localization, and segmentation performance |
| Inspection application | FastAPI + React | Provides an interface for running and reviewing inspections |
| Inspection history | SQLite | Persists inspection records |

## System Architecture

```text
                  INPUT IMAGE
                       |
                       v
                PREPROCESSING
                       |
          +------------+------------+
          |            |            |
          v            v            v
       PatchCore     U-Net AE      YOLO11
          |            |            |
          v            v            v
     Anomaly Map   Reconstruction  Detection
          |          Error Map      Results
          |            |            |
          +------------+------------+
                       |
                       v
                ANOMALY FUSION
                       |
                       v
              INSPECTION OUTPUTS
                       |
                       v
                 FASTAPI BACKEND
                       |
                       v
                REACT DASHBOARD
                       |
                       v
                SQLITE HISTORY
```

The architecture separates model inference, evaluation, and application functionality, allowing individual approaches to be tested and compared without treating them as interchangeable solutions.

## Experimental Results

The project evaluates its approaches on a subset of the MVTec Anomaly Detection dataset.

### 1. Unsupervised anomaly detection

<text>Macro-average evaluation results</text>

| Metric | PatchCore | U-Net Autoencoder | Fusion |
|---|---:|---:|---:|
| Image AUROC | **0.987** | 0.788 | 0.982 |
| Image F1 | **0.941** | 0.520 | 0.910 |
| Pixel AUROC | 0.983 | 0.890 | **0.986** |
| AUPRO | 0.950 | 0.754 | **0.950** |

**Key findings**

- PatchCore achieves an image-level AUROC of 0.987, demonstrating strong separation between normal and defective samples in this evaluation.
- Fusion reaches a pixel-level AUROC of 0.986, indicating strong anomaly localization performance.
- The reconstruction-based U-Net Autoencoder provides a complementary baseline, with lower performance on this experimental subset.

### 2. Supervised defect segmentation

| Metric | U-Net |
|---|---:|
| Mean Image Dice | 0.532 |
| Micro-Dice | 0.564 |
| IoU | 0.436 |
| Pixel Precision | 0.731 |
| Pixel Recall | 0.504 |
| Pixel AUROC | 0.948 |

The supervised segmentation pipeline investigates pixel-level defect delineation rather than image-level classification alone.

### 3. Defect detection and classification

| Metric | YOLO11 |
|---|---:|
| Precision | 0.613 |
| Recall | 0.649 |
| F1-score | 0.630 |
| mAP@0.5 | 0.646 |
| Defect detection rate | 89% |
| Defect-type accuracy | 81% |
| False-positive rate on good images | 0% |

These experiments extend the platform beyond anomaly scoring to bounding-box-based defect detection and defect-type prediction.

### Evaluation methodology

The project distinguishes between two evaluation settings:

- **Unsupervised evaluation:** PatchCore and the unsupervised approaches follow the official anomaly-detection protocol.
- **Supervised evaluation:** U-Net segmentation and YOLO11 use labelled defect samples from a 60/20/20 split of the official test defects.

Consequently, supervised results are experimental results under a separate protocol and should not be directly compared with official unsupervised MVTec AD benchmark results.

## Dataset

**MVTec Anomaly Detection (MVTec AD)**

The current experimental subset contains:

| Dataset characteristic | Quantity |
|---|---:|
| Industrial categories | 6 |
| Normal training images | 1,604 |
| Normal test images | 178 |
| Defective test images | 546 |
| Defect types | 26 |

The dataset supports the investigation of different industrial surface and object defect patterns.

## Engineering & Technology

| Component | Technology |
|---|---|
| Programming | Python |
| Deep learning | PyTorch |
| Computer vision | OpenCV, torchvision |
| Anomaly detection | PatchCore |
| Segmentation | U-Net |
| Object detection | YOLO11 |
| Backend | FastAPI |
| Frontend | React |
| Database | SQLite |
| Testing | pytest |
| Configuration | YAML |

## Application

DefectLab includes a web-based inspection interface backed by a FastAPI service.

The application brings model inference and inspection results into one workflow, making the implemented approaches accessible through a graphical interface rather than requiring every experiment to be launched manually.

- Image inspection
- Model inference
- Inspection result visualization
- Inspection history
- API documentation


## Project Structure

```text
DefectLab/
├── configs/          # Experiment configurations
├── src/              # Core Python package
│   └── defectlab/
├── frontend/         # React inspection interface
├── scripts/          # Training and evaluation scripts
├── tests/            # Automated tests
├── results/          # Metrics and evaluation outputs
├── data/             # Dataset (not committed)
├── artifacts/        # Model artifacts (not committed)
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Technical Value

DefectLab demonstrates several important capabilities in applied AI engineering:

- **Comparative model development:** Implementing and evaluating multiple computer vision architectures for the same industrial inspection problem.
- **Unsupervised learning:** Exploring anomaly detection in settings where defective training samples are not required.
- **Fine-grained visual analysis:** Moving beyond image-level decisions toward pixel-level localization and segmentation.
- **Quantitative evaluation:** Using AUROC, F1, IoU, Dice, AUPRO, precision, recall, and mAP to assess different aspects of performance.
- **End-to-end integration:** Connecting trained computer vision models to a backend, frontend, and persistent inspection history.
- **Software quality:** Organizing the project into reusable modules, configurations, scripts, and automated tests.


## Dataset License

MVTec AD is distributed under the **CC BY-NC-SA 4.0** license.

The dataset is subject to non-commercial use restrictions. Dataset files and derived materials must be handled in accordance with the applicable license terms.

