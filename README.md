# DL-Based-Classification-of-Medical-Images
Deep Learning-Based Classification of Medical Images .

![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat-square&logo=python) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=flat-square&logo=tensorflow) ![License](https://img.shields.io/badge/License-MIT-green?style=flat-square) ![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=flat-square)

---

## Overview
This repository contains a series of Deep Learning projects focused on automated disease classification from medical images using Convolutional Neural Networks and Transfer Learning techniques.

Each project follows a rigorous pipeline including data preprocessing, class imbalance handling, transfer learning, fine-tuning, and Grad-CAM explainability visualizations.

---

## Projects

### Project 1 — Deep Learning-Based Classification of Normal and Pneumonia X-Rays
**Status: Complete**

| Detail | Value |
|---|---|
| **Dataset** | Chest X-Ray Images (Kaggle) — 5,216 images |
| **Model** | ResNet50 + Custom Classification Head |
| **Training** | Two-phase: Feature Extraction + Fine Tuning |
| **Test Accuracy** | 87.5% |
| **AUC Score** | 0.99 |
| **Classes** | Normal, Pneumonia |

**Key Techniques:**
- Class imbalance handled via computed class weights
- Data augmentation (rotation, zoom, flip, shift)
- Two-phase transfer learning (frozen base then fine-tuned)
- Grad-CAM heatmaps for model explainability
- Callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

**Results:**

| | precision | recall | f1-score |
|---|---|---|---|
| NORMAL | 0.88 | 0.78 | 0.82 |
| PNEUMONIA | 0.88 | 0.93 | 0.90 |
| **accuracy** | | | **0.88** |

---

### Project 2 — Deep Learning-Based Classification of Brain MRI Tumor Types
**Status: Complete**

| Detail | Value |
|---|---|
| **Dataset** | Brain Tumor MRI Dataset (Kaggle) — 7,023 images |
| **Model** | ResNet50 + Custom Classification Head |
| **Training** | Direct fine-tuning (last 40 layers unfrozen) |
| **Test Accuracy** | 82.38% |
| **AUC Score** | 0.9878 |
| **Classes** | Malignant Tumor (Glioma + Meningioma), No Tumor, Pituitary Tumor |

**Key Techniques:**
- Perfectly balanced dataset (1,400 images per class)
- Glioma and Meningioma merged into Malignant class due to high visual similarity
- Data augmentation (rotation, zoom, flip, brightness variation)
- Direct fine-tuning with last 40 ResNet50 layers unfrozen
- Class weights to handle merged class imbalance
- Grad-CAM heatmaps showing tumor region attention
- Callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

**Results:**

| | precision | recall | f1-score |
|---|---|---|---|
| Malignant | 0.99 | 0.66 | 0.79 |
| No Tumor | 0.74 | 0.99 | 0.85 |
| Pituitary | 0.74 | 0.99 | 0.85 |
| **accuracy** | | | **0.82** |

**Per Class Results:**
- Malignant : 525/800 correct (65.6%)
- No Tumor : 396/400 correct (99.0%)
- Pituitary : 397/400 correct (99.2%)

> **Note:** Malignant tumor recall is lower due to the inherent visual similarity between Glioma and Meningioma subtypes — a known challenge in neuro-radiology even for clinical experts.

---

### Project 3 — Deep Learning-Based Classification of Diabetic Retinopathy from Retinal Images
**Status: Complete**

| Detail | Value |
|---|---|
| **Dataset** | Diabetic Retinopathy 224×224 2019 Data (Kaggle) — 3,662 images |
| **Model** | EfficientNetB3 + Custom Classification Head |
| **Training** | Two-phase: Frozen head warm-up → Fine-tune top 50 layers |
| **Classes** | No DR · Mild · Moderate · Severe · Proliferative DR |
| **Explainability** | Grad-CAM heatmaps per severity class |

**Key Techniques:**
- Proper 70/15/15 train/val/test split — held-out test set never seen during training
- EfficientNetB3-specific `preprocess_input` (critical fix over naive `rescale=1/255`)
- Two-phase transfer learning: Phase 1 frozen backbone → Phase 2 top 50 layers unfrozen
- Class weights to handle severe class imbalance (No DR: 1805 vs Severe: 193)
- Label smoothing (0.1) + L2 regularisation to reduce overfitting
- Grad-CAM visualisations showing which retinal regions drive each prediction
- Callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

**Class Distribution:**

| Class | Images | Clinical Meaning |
|---|---|---|
| No DR | 1,805 | No signs of retinopathy |
| Mild | 370 | Microaneurysms only |
| Moderate | 999 | More than mild, less than severe |
| Severe | 193 | Extensive abnormalities |
| Proliferative DR | 295 | Advanced neovascularization |

[View full notebook and results](./eye_retina/)

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.10 | Core language |
| TensorFlow / Keras | Model building and training |
| ResNet50 / EfficientNetB3 | Pretrained backbone (Transfer Learning) |
| OpenCV | Image processing and Grad-CAM overlay |
| Scikit-learn | Metrics and class weight computation |
| Matplotlib / Seaborn | Visualization |
| Google Colab | Training environment (T4 GPU) |

---

## Methodology

```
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
```

---

## Results Summary

| Project | Model | Accuracy | AUC |
|---|---|---|---|
| Chest X-Ray Pneumonia | ResNet50 | 87.5% | 0.99 |
| Brain MRI Tumor | ResNet50 | 82.38% | 0.9878 |
| Diabetic Retinopathy | EfficientNetB3 | Run notebook | — |

---

## Repository Structure

```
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
    |   |-- improved_retinopathy.ipynb
    |   |-- training_history.png
    |   |-- evaluation_plots.png
    |   |-- gradcam.png
    |   |-- README.md
    |
    |-- README.md
```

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
- Tan & Le, EfficientNet: Rethinking Model Scaling for CNNs, ICML 2019
- Kaggle Chest X-Ray Dataset by Paul Mooney
- Kaggle Brain Tumor MRI Dataset by Masoud Nickparvar
- Kaggle Diabetic Retinopathy 224×224 Dataset by Sovit Rath

---

## Author
**Ponmagal H**

GitHub: https://github.com/PonmagalH7  
LinkedIn: https://linkedin.com/in/ponmagal-h-91925b371
