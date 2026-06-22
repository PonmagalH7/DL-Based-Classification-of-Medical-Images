# DL-Based-Classification-of-Medical-Images

### Deep Learning-Based Classification of Medical Images .

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)

---

## Overview
This repository contains a series of Deep Learning projects focused on
automated disease classification from medical images using Convolutional
Neural Networks and Transfer Learning techniques.

Each project follows a rigorous pipeline including data preprocessing,
class imbalance handling, transfer learning, fine-tuning, and
Grad-CAM explainability visualizations.

---

## Projects

### Project 1 — Deep Learning-Based Classification of Normal and Pneumonia X-Rays
**Status: Complete**

| Detail | Value |
|---|---|
| Dataset | Chest X-Ray Images (Kaggle) — 5,216 images |
| Model | ResNet50 + Custom Classification Head |
| Training | Two-phase: Feature Extraction + Fine Tuning |
| Test Accuracy | 87.5% |
| AUC Score | 0.99 |
| Classes | Normal, Pneumonia |

**Key Techniques:**
- Class imbalance handled via computed class weights
- Data augmentation (rotation, zoom, flip, shift)
- Two-phase transfer learning (frozen base then fine-tuned)
- Grad-CAM heatmaps for model explainability
- Callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

**Results:**
precision    recall  f1-score

  NORMAL       0.88      0.78      0.82
  PNEUMONIA       0.88      0.93      0.90
  accuracy                           0.88

---

### Project 2 — Deep Learning-Based Classification of Brain MRI Tumor Types
**Status: Complete**

| Detail | Value |
|---|---|
| Dataset | Brain Tumor MRI Dataset (Kaggle) — 7,023 images |
| Model | ResNet50 + Custom Classification Head |
| Training | Direct fine-tuning (last 40 layers unfrozen) |
| Test Accuracy | 82.38% |
| AUC Score | 0.9878 |
| Classes | Malignant Tumor (Glioma + Meningioma), No Tumor, Pituitary Tumor |

**Key Techniques:**
- Perfectly balanced dataset (1,400 images per class)
- Glioma and Meningioma merged into Malignant class due to high visual similarity
- Data augmentation (rotation, zoom, flip, brightness variation)
- Direct fine-tuning with last 40 ResNet50 layers unfrozen
- Class weights to handle merged class imbalance
- Grad-CAM heatmaps showing tumor region attention
- Callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

**Results:**
precision    recall  f1-score

Malignant       0.99      0.66      0.79
 No Tumor       0.74      0.99      0.85
Pituitary       0.74      0.99      0.85

 accuracy                           0.82
**Per Class Results:**
Malignant  : 525/800  correct (65.6%)

No Tumor   : 396/400  correct (99.0%)

Pituitary  : 397/400  correct (99.2%)
**Note:** Malignant tumor recall is lower due to the inherent visual
similarity between Glioma and Meningioma subtypes — a known challenge
in neuro-radiology even for clinical experts.

---

### Project 3 — Deep Learning-Based Classification of Diabetic Retinopathy from Retinal Images
**Status: Upcoming**

| Detail | Value |
|---|---|
| Dataset | APTOS Diabetic Retinopathy (Kaggle) |
| Model | EfficientNetB3 + Custom Classification Head |
| Classes | No DR, Mild, Moderate, Severe, Proliferative DR |

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.10 | Core language |
| TensorFlow / Keras | Model building and training |
| ResNet50 / EfficientNet | Pretrained backbone (Transfer Learning) |
| OpenCV | Image processing and Grad-CAM overlay |
| Scikit-learn | Metrics and class weight computation |
| Matplotlib / Seaborn | Visualization |
| Google Colab | Training environment (T4 GPU) |

---

## Methodology
Raw Images

|

Preprocessing and Augmentation

|

Class Imbalance Handling (Class Weights)

|

Transfer Learning (Frozen or Partially Unfrozen Base)

|

Fine Tuning (Unfrozen Last Layers)

|

Evaluation (Accuracy, AUC, Precision, Recall, F1)

|

Grad-CAM Explainability

---

## Results Summary

| Project | Model | Accuracy | AUC |
|---|---|---|---|
| Chest X-Ray Pneumonia | ResNet50 | 87.5% | 0.99 |
| Brain MRI Tumor | ResNet50 | 82.38% | 0.9878 |
| Diabetic Retinopathy | EfficientNetB3 | Upcoming | — |

---

## Repository Structure

DL-Based-Classification-of-Medical-Images/

|

|-- chest_xray/

|   |-- chest_xray_pneumonia_classification.ipynb

|   |-- gradcam_results.png

|

|-- brain_mri/

|   |-- brain_mri_tumor_classification.ipynb

|   |-- brain_mri_confusion_matrix.png

|   |-- brain_mri_gradcam.png

|

|-- eye_retina/

|   |-- (coming soon)

|

|-- README.md

---

## How to Run

1. Clone the repository
```bash
git clone https://github.com/PonmagalH7/DL-Based-Classification-of-Medical-Images.git
```

2. Open the relevant notebook in Google Colab

3. Run all cells sequentially

---

## References
- He et al., Deep Residual Learning for Image Recognition, CVPR 2016
- Selvaraju et al., Grad-CAM: Visual Explanations from Deep Networks, ICCV 2017
- Kaggle Chest X-Ray Dataset by Paul Mooney
- Kaggle Brain Tumor MRI Dataset by Masoud Nickparvar

---

## Author
Ponmagal H
- GitHub: https://github.com/PonmagalH7
- LinkedIn: https://linkedin.com/in/ponmagal-h-91925b371
