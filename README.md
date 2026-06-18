# DL-Medical-Imaging
### Deep Learning-Based Classification of Medical Images

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)

---

## 📌 Overview
This repository contains a series of Deep Learning projects focused on 
automated disease classification from medical images using Convolutional 
Neural Networks (CNNs) and Transfer Learning techniques.

Each project follows a rigorous pipeline including data preprocessing, 
class imbalance handling, transfer learning, fine-tuning, and 
Grad-CAM explainability visualizations.

---

## 🗂️ Projects

### ✅ Project 1 — Deep Learning-Based Classification of Normal and Pneumonia X-Rays
> **Status: Complete**

| Detail | Value |
|---|---|
| **Dataset** | Chest X-Ray Images (Kaggle) — 5,216 images |
| **Model** | ResNet50 + Custom Classification Head |
| **Training** | Two-phase: Feature Extraction + Fine Tuning |
| **Test Accuracy** | 87.5% |
| **AUC Score** | 0.99 |
| **Classes** | Normal, Pneumonia |

**Key Features:**
- Class imbalance handled via computed class weights
- Data augmentation (rotation, zoom, flip, shift)
- Two-phase transfer learning (frozen → fine-tuned)
- Grad-CAM heatmaps for model explainability
- Callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

**Results:**
precision    recall  f1-score
NORMAL       0.88      0.78      0.82


