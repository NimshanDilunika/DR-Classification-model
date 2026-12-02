# Efficient and Robust Diabetic Retinopathy Classification Using Lightweight Attention-Based Models with Hybrid Loss Function

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10.0%20(CUDA%2012.8)-ee4c2c.svg)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-APTOS%202019-20beff.svg)](https://www.kaggle.com/competitions/aptos2019-blindness-detection)
[![Award](https://img.shields.io/badge/KIU%20MRC%202026-Best%20Oral%20Presenter-gold.svg)](#recognition)

> **Undergraduate Research Project** — Department of Computer Science, Faculty of Science, University of Jaffna (December 2026)  
> **Investigator:** T. P. D. Nimshan Tharamasinghe | **Supervisor:** Dr. (Ms.) R. Nirthika

---

## 📋 Overview

Diabetic Retinopathy (DR) is a leading cause of preventable global blindness. Automated grading from retinal fundus photography faces three primary clinical and technical bottlenecks:
1. **Computational Overhead:** Heavy deep neural networks (e.g., DenseNet, ResNet, Swin hybrids) are impractical for edge devices and point-of-care screening.
2. **Subtle Lesion Suppression:** Standard downscaling ($224 \times 224$) and pooling operations wash out microvascular biomarkers such as microaneurysms and hard exudates.
3. **Severe Class Imbalance & Ordinal Misclassification:** Benchmark datasets like APTOS 2019 heavily skew toward healthy/moderate grades, while standard Cross-Entropy penalizes distant ordinal errors (e.g., Grade 4 predicted as Grade 0) identically to adjacent-grade errors.

This repository provides a **non-generative, end-to-end data–model co-design** coupling a lightweight **EfficientNet-B0** backbone with dual attention (**GAB + CAB**) and a dynamically warmed-up **Hybrid Loss Function** ($\mathcal{L}_{WCE} + \lambda(e)\mathcal{L}_{QWK}$), achieving **85.95% ± 0.47% accuracy (peak: 86.49%)** and **0.9052 ± 0.0109 QWK (peak: 0.9177)** with only **5.71M parameters**.

---

## 🏆 Recognition

* **Best Oral Presenter Award** — *5th KIU Multidisciplinary Research Conference (MRC) 2026* (awarded on initial baseline milestone results: `0.89 QWK`, `84.94%` accuracy prior to integrating the hybrid Soft QWK loss).

---

## 🏗️ Methodology & Architecture

### 1. Deterministic Retinal Preprocessing ($512 \times 512 \times 3$)
Raw color fundus images undergo domain-specific enhancement without generative hallucination risks:
* **High-Resolution Resizing:** Standardized to $512 \times 512 \times 3$ via bilinear interpolation to preserve fine microvascular lesions.
* **Green Channel Enhancement:** Isolates the green channel (~540 nm, where hemoglobin absorbs maximally) and applies Ben Graham-style Gaussian blur subtraction ($\sigma = \lfloor 512/30 \rfloor = 17$, $\alpha = 4, \beta = -4, \gamma = 128$) to remove non-uniform illumination.
* **CLAHE:** Converts to CIE LAB space and applies Contrast-Limited Adaptive Histogram Equalization (`clipLimit=2.0`, `tileGridSize=(8, 8)`) exclusively to the Luminance (`L`) channel.
* **Normalization:** Scaled to $[0, 1]$ followed by ImageNet mean/std normalization.

### 2. Minority-Aware Data Augmentation (Albumentations)
Instead of offline oversampling or GAN synthesis, on-the-fly transformations are scaled by class prevalence on the 80% stratified training partition:
* **Light Policy (Majority Grades 0 & 2):** Horizontal flip ($p=0.5$), Random rotation ($\pm 90^\circ, p=0.5$).
* **Heavy Policy (Minority Grades 1, 3, 4 — each $<15\%$ of dataset):** Horizontal flip ($p=0.5$), Vertical flip ($p=0.5$), Rotation ($\pm 90^\circ, p=0.7$), ColorJitter ($p=0.5$), GridDistortion ($p=0.3$), and GaussianBlur ($p=0.2$).

### 3. Attention-Enhanced EfficientNet-B0 (`5,706,092` Parameters)
* **Backbone:** Pretrained ImageNet-1K `EfficientNet-B0` feature extractor ($1280$ output channels).
* **Global Attention Block (GAB):** Sequential Channel Attention ($1 \times 1$ bottleneck with reduction ratio $r=8$) and Spatial Attention ($7 \times 7$ convolution over channel-wise average and max pooling) to suppress peripheral retinal artifacts.
* **Category Attention Block (CAB):** $1 \times 1$ convolutional projection mapping refined latent features into $L=5$ class-specific spatial activation maps with `Dropout(0.5)` and Global Average Pooling.

### 4. Dynamic Hybrid Loss Function
To simultaneously calibrate class frequency skewness and penalize quadratic ordinal distance errors:

$$\mathcal{L}_{total} = \mathcal{L}_{WCE} + \lambda(e) \cdot \mathcal{L}_{QWK}$$

* **Smoothed Weighted Cross-Entropy ($\mathcal{L}_{WCE}$):** Uses square-root inverse-frequency class weights ($w = [0.496, 1.095, 0.666, 1.518, 1.226]$) to prevent majority gradient dominance without destabilizing backpropagation.
* **Differentiable Soft QWK Loss ($\mathcal{L}_{QWK}$):** Directly optimizes the Quadratic Weighted Kappa matrix over softmax probabilities.
* **15-Epoch Linear Warm-Up ($\lambda(e)$):** Ramps $\lambda(e) = 1.5 \cdot \min(1.0, e / 15)$ across the first 15 epochs so $\mathcal{L}_{WCE}$ establishes stable class separability before $\mathcal{L}_{QWK}$ sharpens ordinal decision boundaries.

---

## 📊 Experimental Results (APTOS 2019)

Evaluated across **three independent runs** on a held-out 20% stratified test split (`733` images, `random_state=42`) using final-epoch weights (no test-set checkpoint cherry-picking or TTA):

### Overall & Per-Run Performance
| Run | Test Accuracy (%) | Test QWK | Train Accuracy (%) | Runtime (min) |
| :--- | :---: | :---: | :---: | :---: |
| **Run 1 (Best)** | **86.49** | **0.9177** | 98.29 | 124.19 |
| **Run 2** | 85.68 | 0.9003 | 98.02 | 128.46 |
| **Run 3** | 85.68 | 0.8977 | 98.94 | 124.17 |
| **Mean ± SD** | **85.95 ± 0.47** | **0.9052 ± 0.0109** | **98.42 ± 0.47** | **125.61 ± 2.47** |

### Per-Class Classification Breakdown (Mean ± SD, 3 Runs)
| DR Severity Grade | Support (Test) | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Grade 0 (No DR)** | 361 | 0.99 ± 0.01 | 0.98 ± 0.01 | 0.98 ± 0.00 |
| **Grade 1 (Mild)** | 74 | 0.72 ± 0.05 | 0.58 ± 0.06 | 0.64 ± 0.02 |
| **Grade 2 (Moderate)** | 200 | 0.74 ± 0.02 | 0.92 ± 0.03 | 0.83 ± 0.01 |
| **Grade 3 (Severe)** | 39 | 0.59 ± 0.07 | 0.46 ± 0.03 | 0.51 ± 0.04 |
| **Grade 4 (Proliferative)** | 59 | 0.84 ± 0.07 | 0.53 ± 0.01 | 0.65 ± 0.03 |
| **Macro Average** | **733** | **0.78 ± 0.03** | **0.69 ± 0.01** | **0.72 ± 0.01** |

### Component-Wise & Loss Ablation Studies
| Configuration | Accuracy (%) | QWK | Parameters (M) |
| :--- | :---: | :---: | :---: |
| **Full Proposed Framework ($\mathcal{L}_{Hybrid}$)** | **85.95 ± 0.47** | **0.9052 ± 0.0109** | **5.71** |
| Without CLAHE | 85.53 ± 0.74 | 0.9030 ± 0.0036 | 5.71 |
| Without Green Channel Enhancement | 84.57 ± 0.47 | 0.8880 ± 0.0032 | 5.71 |
| Without Category Attention Block (CAB) | 84.49 ± 0.52 | 0.8958 ± 0.0107 | 5.69 |
| Without Global Attention Block (GAB) | 84.44 ± 0.28 | 0.9011 ± 0.0072 | 5.29 |
| Without Minority-Aware Augmentation | 82.99 ± 0.70 | 0.8763 ± 0.0107 | 5.71 |
| Loss: Weighted Cross-Entropy Only ($\mathcal{L}_{WCE}$) | 84.94 ± 0.42 | 0.8921 ± 0.0032 | 5.71 |
| Loss: Standard Cross-Entropy Only ($\mathcal{L}_{CE}$) | 83.94 ± 0.78 | 0.8870 ± 0.0050 | 5.71 |
| Loss: Soft QWK Only ($\mathcal{L}_{QWK}$) | 78.57 ± 0.63 | 0.8652 ± 0.0040 | 5.71 |

### Comparison with Attention-Based Methods on APTOS 2019
| Method | Attention Mechanism | Accuracy (%) | QWK | Parameters (M) |
| :--- | :--- | :---: | :---: | :---: |
| Hannan et al. (2025) — EfficientNet-B0 | CAB & GAB | 80.00 | 0.8700 | 5.30 |
| Hannan et al. (2025) — DenseNet-169 | CAB & GAB | 83.60 | 0.8800 | 17.00 |
| Ma et al. (2026) — MSCB + HFF | STA & SEA | 82.71 | 0.8937 | 4.54 |
| Al-Antary & Arafa (2021) — ResNet | MSA | 84.60 | 0.8960 | — |
| Ataş (2026) — Reti-TransNet (Gated Hybrid) | SEA & SW-MSA | 84.31 | 0.9050 | 33.30 |
| **Proposed (Attention-Enhanced EfficientNet-B0)** | **CAB & GAB** | **85.95** | **0.9052** | **5.71** |

---

## ⚙️ Environment & Hyperparameters

### Software Stack
* **Python:** `3.12`
* **PyTorch / Torchvision:** `2.10.0+cu128` / `0.25.0+cu128`
* **Albumentations:** `2.0.8`
* **OpenCV / Scikit-learn:** `4.13.0` / `1.6.1`

### Training Configuration
* **Input Resolution:** $512 \times 512 \times 3$
* **Optimizer:** Adam ($\text{LR} = 5 \times 10^{-4}$)
* **LR Scheduler:** Cosine Annealing ($T_{\max} = 70$, $\eta_{\min} = 1 \times 10^{-6}$)
* **Batch Size / Epochs:** `16` / `70`
* **Dataset:** [APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection) (`3,662` images: `2,929` train / `733` test)

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/NimshanDilunika/DR-Classification-model.git](https://github.com/NimshanDilunika/DR-Classification-model.git)
cd DR-Classification-model
