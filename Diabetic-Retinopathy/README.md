## Deep Learning-Based Classification of Diabetic Retinopathy Severity

<p align="center">
  <img src="https://img.shields.io/badge/Model-EfficientNetB3-blue?style=for-the-badge&logo=tensorflow"/>
  <img src="https://img.shields.io/badge/Framework-TensorFlow%202.x-orange?style=for-the-badge&logo=tensorflow"/>
  <img src="https://img.shields.io/badge/Classes-5%20Severity%20Levels-green?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Technique-Transfer%20Learning-purple?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/XAI-Grad--CAM-red?style=for-the-badge"/>
</p>

---

### About the Project

Diabetic Retinopathy (DR) is one of the leading causes of preventable blindness worldwide, affecting over **93 million people**. This project applies deep learning to automatically classify the **severity of diabetic retinopathy** from retinal fundus images into 5 clinically meaningful stages — enabling faster and more scalable screening support.

---

### Dataset

| Property | Details |
|---|---|
| **Source** | [Kaggle — Diabetic Retinopathy 224×224 (2019)](https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-2019-data) |
| **Total Images** | 3,662 retinal fundus images |
| **Image Size** | 224 × 224 px (colour) |
| **Split** | 70% Train / 15% Val / 15% Test (stratified) |

#### Class Distribution

| Class | Label | Images | Clinical Meaning |
|---|---|---|---|
| 0 | No DR | 1,805 | No signs of retinopathy |
| 1 | Mild | 370 | Microaneurysms only |
| 2 | Moderate | 999 | More than mild but less than severe |
| 3 | Severe | 193 | Extensive abnormalities |
| 4 | Proliferate DR | 295 | Advanced neovascularization |

> **Imbalanced dataset** — handled via computed class weights applied during training.

---

### Model Architecture

```
Input (224×224×3)
    ↓
EfficientNetB3 Backbone (ImageNet pretrained)
    ↓
GlobalAveragePooling2D
    ↓
BatchNormalization
    ↓
Dense(512, ReLU) + L2 regularisation
    ↓
Dropout(0.5)
    ↓
Dense(256, ReLU) + L2 regularisation
    ↓
Dropout(0.3)
    ↓
Dense(5, Softmax)  ← 5-class output
```

**Total Parameters:** ~11.7M | **Trainable:** ~5.3M (Phase 2)

---

### ⚙️ Training Strategy — Two-Phase Fine-Tuning

A two-phase approach was used to avoid corrupting pretrained weights:

#### Phase 1 — Head Warm-Up (Frozen Backbone)
| Setting | Value |
|---|---|
| Backbone | Frozen (all EfficientNetB3 layers) |
| Learning Rate | 1e-3 (Adam) |
| Loss | Categorical Crossentropy + Label Smoothing (0.1) |
| Epochs | Up to 15 (early stopping on val_auc) |

#### Phase 2 — Fine-Tuning (Top 50 Layers Unfrozen)
| Setting | Value |
|---|---|
| Backbone | Top 50 layers trainable |
| Learning Rate | 5e-5 (Adam) |
| Epochs | Up to 30 (early stopping on val_auc, patience=7) |
| LR Scheduler | ReduceLROnPlateau (factor=0.3, patience=3) |

#### Data Augmentation
```python
rotation_range=30, zoom_range=0.2,
horizontal_flip=True, vertical_flip=True,
brightness_range=[0.7, 1.3], shear_range=0.1
```

---

### Key Improvements Over Baseline

| Issue in Original | Fix Applied |
|---|---|
| `rescale=1./255` with EfficientNet → ~20% accuracy stuck at random | Replaced with EfficientNet's own `preprocess_input` |
| No test set — val used for both monitoring & eval | Proper 70/15/15 train/val/test split |
| `test_gen` undefined → Cell 4 crashed | `test_gen` defined in Cell 3, reset before prediction |
| Single-phase training at wrong LR | Two-phase: warm-up head → fine-tune backbone |
| Grad-CAM pointing to non-existent path | Fixed to use correct `colored_images` dataset path |
| No ROC curves | Per-class ROC curves with AUC scores added |

---

### Evaluation Metrics

Evaluated on the **held-out test set (15%)** — never seen during training or validation.

- Classification Report (Precision, Recall, F1 per class)
- Normalised Confusion Matrix
- Per-class ROC Curves with AUC scores
- Per-class accuracy breakdown

---

### Explainability — Grad-CAM Visualisation

Gradient-weighted Class Activation Mapping (Grad-CAM) is used to visualise **which regions of the retinal image the model attends to** when making a prediction. This is critical in medical AI for clinician trust and interpretability.

For each class, the model generates:
- **Original** retinal fundus image
- **Heatmap** showing attended regions (jet colormap)
- **Overlay** blending both for clinical interpretation

---

### File Structure

```
Diabetic-Retinopathy/
├── improved_retinopathy.ipynb   ← Main notebook (10 cells)
└── (outputs saved to Google Drive)
    ├── retina_phase1.keras
    ├── retina_final.keras
    ├── training_history.png
    ├── evaluation_plots.png
    └── gradcam.png
```

---

### How to Run

1. Open `improved_retinopathy.ipynb` in **Google Colab**
2. Set Runtime → **GPU** (T4 recommended)
3. Run Cell 1 — mounts Drive, configures Kaggle, downloads dataset
4. Run Cells 2–10 in order

> Kaggle API key (`kaggle.json`) required for dataset download.

---

### 🛠️ Tech Stack

`Python` · `TensorFlow 2.x` · `Keras` · `EfficientNetB3` · `OpenCV` · `scikit-learn` · `seaborn` · `Google Colab`

---
