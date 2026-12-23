### Unsupervised anomaly detection — macro average over categories (official protocol)

| Model | Image AUROC | Image F1* | Precision* | Recall* | Specificity* | Pixel AUROC | AUPRO | Pixel F1** | Pixel IoU** |
|---|---|---|---|---|---|---|---|---|---|
| PatchCore | 0.987 | 0.941 | 0.990 | 0.911 | 0.962 | 0.983 | 0.950 | 0.897 | 0.813 |
| U-Net autoencoder | 0.788 | 0.520 | 0.970 | 0.406 | 0.980 | 0.890 | 0.754 | 0.730 | 0.585 |
| Fusion | 0.982 | 0.910 | 0.996 | 0.862 | 0.990 | 0.986 | 0.950 | 0.899 | 0.818 |

\* at the calibrated threshold (99th percentile of held-out normal training scores); \** best threshold on the test set (optimistic, for reference).


### Image-level AUROC per category

| Category | PatchCore | U-Net AE | Fusion |
|---|---|---|---|
| bottle | 1.000 | 0.896 | 1.000 |
| capsule | 0.982 | 0.531 | 0.961 |
| hazelnut | 1.000 | 0.927 | 1.000 |
| leather | 1.000 | 0.867 | 1.000 |
| metal_nut | 1.000 | 0.810 | 1.000 |
| screw | 0.939 | 0.695 | 0.931 |
| **Macro** | **0.987** | **0.788** | **0.982** |

### Pixel-level AUROC per category (sampled pixels)

| Category | PatchCore | U-Net AE | Fusion |
|---|---|---|---|
| bottle | 0.982 | 0.887 | 0.982 |
| capsule | 0.981 | 0.848 | 0.983 |
| hazelnut | 0.985 | 0.981 | 0.992 |
| leather | 0.992 | 0.779 | 0.993 |
| metal_nut | 0.976 | 0.892 | 0.980 |
| screw | 0.984 | 0.955 | 0.984 |
| **Macro** | **0.983** | **0.890** | **0.986** |

### AUPRO per category (FPR ≤ 0.3)

| Category | PatchCore | U-Net AE | Fusion |
|---|---|---|---|
| bottle | 0.960 | 0.651 | 0.944 |
| capsule | 0.948 | 0.749 | 0.942 |
| hazelnut | 0.941 | 0.934 | 0.963 |
| leather | 0.982 | 0.592 | 0.983 |
| metal_nut | 0.925 | 0.726 | 0.929 |
| screw | 0.947 | 0.871 | 0.939 |
| **Macro** | **0.950** | **0.754** | **0.950** |

### Image F1 at calibrated threshold per category

| Category | PatchCore | U-Net AE | Fusion |
|---|---|---|---|
| bottle | 1.000 | 0.833 | 1.000 |
| capsule | 0.928 | 0.103 | 0.840 |
| hazelnut | 1.000 | 0.667 | 0.993 |
| leather | 0.984 | 0.726 | 0.989 |
| metal_nut | 0.995 | 0.694 | 0.995 |
| screw | 0.741 | 0.096 | 0.640 |
| **Macro** | **0.941** | **0.520** | **0.910** |

### Supervised U-Net segmentation — held-out supervised split

| Category | Micro Dice | Micro IoU | Pixel precision | Pixel recall | Mean image Dice | Defect detection rate | Good FP rate | Pixel AUROC |
|---|---|---|---|---|---|---|---|---|
| bottle | 0.576 | 0.404 | 0.833 | 0.440 | 0.446 | 85% | 35.0% | 0.889 |
| capsule | 0.214 | 0.120 | 0.805 | 0.123 | 0.387 | 90% | 60.9% | 0.963 |
| hazelnut | 0.744 | 0.592 | 0.814 | 0.685 | 0.744 | 100% | 10.0% | 0.983 |
| leather | 0.700 | 0.538 | 0.775 | 0.638 | 0.676 | 95% | 3.1% | 0.995 |
| metal_nut | 0.903 | 0.823 | 0.900 | 0.906 | 0.706 | 100% | 0.0% | 0.931 |
| screw | 0.248 | 0.141 | 0.262 | 0.235 | 0.235 | 96% | 95.1% | 0.926 |
| **Overall (macro)** | 0.564 | 0.436 | 0.731 | 0.504 | 0.532 | 94% | 34.0% | 0.948 |

### Supervised YOLO11 detection & defect-type classification — held-out supervised split

| Category | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | Defect detection rate | Defect-type accuracy | Good FP rate |
|---|---|---|---|---|---|---|---|---|
| bottle | 0.625 | 0.769 | 0.690 | 0.733 | 0.560 | 85% | 77% | 0.0% |
| capsule | 0.650 | 0.619 | 0.634 | 0.600 | 0.396 | 76% | 71% | 0.0% |
| hazelnut | 0.516 | 0.696 | 0.593 | 0.646 | 0.494 | 100% | 100% | 0.0% |
| leather | 0.737 | 0.700 | 0.718 | 0.660 | 0.424 | 89% | 79% | 0.0% |
| metal_nut | 0.640 | 0.500 | 0.561 | 0.544 | 0.393 | 100% | 83% | 0.0% |
| screw | 0.581 | 0.720 | 0.643 | 0.707 | 0.385 | 87% | 83% | 0.0% |
| **Overall** | 0.613 | 0.649 | 0.630 | 0.646 | 0.433 | 89% | 81% | 0.0% |

*Good FP rate = share of defect-free test images flagged as defective by the supervised model. Supervised numbers use a 60/20/20 split of the labelled defect images and are not directly comparable to the official unsupervised protocol.*
