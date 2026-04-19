<p align="center">
  <h1 align="center">🏋️ Gym Exercise Classification with TFC-GCN</h1>
  <p align="center">
    Skeleton-based action recognition using MediaPipe landmarks and a lightweight Graph Convolutional Network
  </p>
  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" />
    <img src="https://img.shields.io/badge/PyTorch-2.1%2B-orange?logo=pytorch&logoColor=white" />
    <img src="https://img.shields.io/badge/MediaPipe-0.10%2B-green?logo=google&logoColor=white" />
    <img src="https://img.shields.io/badge/Accuracy-87.87%25-brightgreen" />
    <img src="https://img.shields.io/badge/Parameters-193K-lightgrey" />
    <img src="https://img.shields.io/badge/Classes-18-blueviolet" />
  </p>
</p>

---

## Overview

This project classifies **18 gym exercises** from short video clips (~1.5s) using only skeleton keypoints — no raw pixels, no background, no clothing. The approach mirrors how a physical therapist assesses movement: by observing *how the body moves*, not what it looks like.

The pipeline extracts 33 body landmarks per frame using **MediaPipe PoseLandmarker**, computes three complementary skeleton features (J, B, C), and classifies them with **TFC-GCN** — a lightweight graph convolutional network with only **193K parameters**.

> **Result: 87.87% test accuracy — matching the 87.9% reported in the original paper on NTU RGB+D60**, a dataset 27× larger captured with depth cameras.

---

## Pipeline

```mermaid
flowchart LR
    A("📹 Raw Videos\n3,088 MP4\n18 classes") --> B

    subgraph B["⚙️ Stage 1 — Curation"]
        direction TB
        B1["Discover & count"] --> B2["Undersample to 123/class"]
        B2 --> B3["Stratified split 70/15/15"]
    end

    B --> C

    subgraph C["🦴 Stage 2 — Pose Extraction"]
        direction TB
        C1["MediaPipe\n33 landmarks / frame"] --> C2["Sample 32 frames uniform"]
        C2 --> C3["Compute J, B, C features"]
        C3 --> C4["Tensor (9, 32, 33)"]
    end

    C --> D

    subgraph D["🧠 Stage 3 — TFC-GCN"]
        direction TB
        D1["3-stream input\nJ | B | C"] --> D2["GCNTFCLayer × 4"]
        D2 --> D3["Global Avg Pool\n+ Dropout"]
        D3 --> D4["FC → 18 classes"]
    end

    D --> E("✅ 87.87%\nTest Accuracy")

    style A fill:#2d3748,color:#fff,stroke:#4a5568
    style E fill:#276749,color:#fff,stroke:#2f855a
```

---

## Skeleton Features — J, B, C

The three input streams capture **complementary views** of the same movement:

```
Frame t-1          Frame t            Frame t+1
   ●                  ●                  ●        ← Joint i
   │                  │                  │
   ▼                  ▼                  ▼

── J ──────────────────────────────────────────────────────────
  Position relative to hip midpoint.
  J[i] = x[t,i] − (x[t,23] + x[t,24]) / 2
  → Invariant to absolute position and body size.

── B ──────────────────────────────────────────────────────────
  Bone vector: joint minus its parent in the skeleton tree.
  B[i] = x[t,i] − x[t, parent(i)]
  → Captures pose geometry (joint angles, bone lengths).

── C ──────────────────────────────────────────────────────────
  Relative displacement across time.
  C[t,i] = x[t−1,i] − center[t+1]
  → Captures movement dynamics (speed, direction).
```

Together, J + B + C form a `(9, 32, 33)` float32 tensor per video — **~37 KB each, ~77 MB for the full dataset**.

---

## Architecture — TFC-GCN

```mermaid
flowchart TB
    J("x_J\n3 × 32 × 33") --> IC1["Conv 1×1\n3 → 64"]
    B("x_B\n3 × 32 × 33") --> IC2["Conv 1×1\n3 → 64"]
    C("x_C\n3 × 32 × 33") --> IC3["Conv 1×1\n3 → 64"]

    IC1 & IC2 & IC3 --> FU["Concat + Fuse\n192 → 64"]

    FU --> L1["GCNTFCLayer  64→64"]
    L1 --> L2["GCNTFCLayer  64→64"]
    L2 --> L3["GCNTFCLayer  64→48  stride 2"]
    L3 --> L4["GCNTFCLayer  48→48  stride 2"]

    L4 --> GAP["Global Avg Pool\n(T × V → 1)"]
    GAP --> DO["Dropout  p=0.5"]
    DO --> OUT(["FC 48 → 18\n🎯 class logits"])

    style J fill:#1a365d,color:#fff,stroke:#2b6cb0
    style B fill:#1a365d,color:#fff,stroke:#2b6cb0
    style C fill:#1a365d,color:#fff,stroke:#2b6cb0
    style OUT fill:#276749,color:#fff,stroke:#2f855a
```

Each **GCNTFCLayer** stacks two operations:

| Component | Role |
|---|---|
| **GCN** — `D⁻¹/²(A+I)D⁻¹/²⊙M` | Propagates information between anatomically connected joints; M is a learnable mask |
| **TFC Block** | 4 parallel streams: PointConv · PointConvWithPooling · CrossExtractionConv · GatedCNN (GLU) |
| **SST-Att** | Spatial-temporal attention that learns *which joints* and *which frames* matter per class |

**Total: 193,664 parameters — fits in under 1 MB.**

---

## Dataset

### Class Distribution — Before & After Balancing

<p align="center">
  <img src="processed_data/analysis/07_before_after_balance.png" width="700" alt="Before and after balancing"/>
</p>

The original dataset had a 2.14× imbalance (plank: 263 videos vs. deadlift: 123). After **undersampling to 123 videos/class**:

| | Before | After |
|---|---:|---:|
| Total videos | 3,088 | **2,214** |
| Min videos/class | 123 | **123** |
| Max videos/class | 263 | **123** |
| Imbalance ratio | 2.14× | **1.0×** |

### Video Properties

<p align="center">
  <img src="processed_data/analysis/04_duration_histogram.png" width="420" alt="Duration histogram"/>
  &nbsp;&nbsp;
  <img src="processed_data/analysis/08_splits_pie.png" width="300" alt="Train/val/test split"/>
</p>

- All videos: **25 fps · 1280×720 · ~1.48s (~37 frames)**
- Splits: **Train 1,548 · Val 324 · Test 342**

---

## Pose Extraction Results

### Detection Rate per Class

<p align="center">
  <img src="processed_data/analysis/09_detection_rate.png" width="700" alt="MediaPipe detection rate by class"/>
</p>

**96% overall success rate** (2,126 / 2,214 videos). Classes with the most failures (`incline bench press` 13%, `bench press` 12%) involve lying on a bench — a posture where full-body landmark detection is harder.

### Feature Distributions (J, B, C)

<p align="center">
  <img src="processed_data/analysis/10_feature_distributions.png" width="700" alt="Feature distributions"/>
</p>

### Mean Skeleton & Temporal Variance

<p align="center">
  <img src="processed_data/analysis/11_mean_skeleton.png" width="340" alt="Mean skeleton"/>
  &nbsp;&nbsp;
  <img src="processed_data/analysis/12_temporal_variance.png" width="340" alt="Temporal variance heatmap"/>
</p>

The temporal variance heatmap shows that **feature C (relative displacement) captures the most movement** in hand and foot joints — exactly where gym exercises differ the most.

---

## Training

### Hyperparameters

| Parameter | Value | Source |
|---|---|---|
| Optimizer | SGD + Nesterov momentum=0.9 | Paper §4.2 |
| Learning rate | **0.1** (warmup 10 ep → cosine decay) | Paper §4.2 |
| Weight decay | 1×10⁻⁴ | Paper §4.2 |
| Batch size | 32 | — |
| Epochs | 100 | — |
| Normalization | Z-score per channel over train set | — |
| Augmentation | Temporal flip (50%) + Gaussian noise σ=0.01 | — |

> **Key insight:** Training with LR=0.01 (without the paper's LR schedule) reached only **20% val accuracy in 50 epochs**. With LR=0.1 + warmup + z-score normalization: **90.9% val accuracy in 90 epochs**.

### Training Curves

<p align="center">
  <img src="results/training_curves.png" width="700" alt="Training curves"/>
</p>

Three distinct phases are visible:
1. **Warmup (ep 1–10):** LR ramps from 0.01 → 0.1; loss drops rapidly once full LR is reached
2. **Active learning (ep 10–70):** loss falls from 2.54 → ~0.5, accuracy climbs to ~85%
3. **Refinement (ep 70–100):** mild overfitting controlled by dropout and weight decay; val_acc stabilizes at 88–91%

---

## Results

### Global Metrics on Test Set

<div align="center">

| Metric | Value |
|---|---|
| **Accuracy** | **87.87%** |
| Precision (weighted) | 88.44% |
| Recall (weighted) | 87.87% |
| F1-Score (weighted) | 87.86% |
| Best checkpoint | Epoch 90 — val_acc 90.9% |

</div>

### Confusion Matrix

<p align="center">
  <img src="results/confusion_matrix.png" width="720" alt="Normalized confusion matrix"/>
</p>

The dominant diagonal confirms strong class separation. Off-diagonal errors are **biomechanically interpretable**: confused classes share movement patterns (deadlift ↔ romanian deadlift, incline bench ↔ bench press, tricep dips ↔ push-up).

### Per-class F1

| 🥇 Best | F1 | 🔴 Hardest | F1 |
|---|---|---|---|
| t bar row | 1.00 | incline bench press | 0.71 |
| lateral raise | 0.97 | tricep dips | 0.73 |
| leg extension | 0.97 | deadlift | 0.76 |

### Comparison with the Original Paper

| | TFC-GCN — Wang & Deng (2023) | This work |
|---|---|---|
| Dataset | NTU RGB+D60 · 56,880 videos · 60 classes | Gym Exercises · 2,126 videos · 18 classes |
| Capture | Kinect depth sensor · 25 joints | Webcam/phone · MediaPipe 33 joints |
| Parameters | ~0.18M | **0.19M** |
| **Accuracy** | **87.9%** | **87.87%** |

---

## Repository Structure

```
.
├── 01_prepare_dataset.py       # Dataset curation, balancing, stratified splits
├── 02_extract_pose.py          # MediaPipe pose extraction + J/B/C features
├── 03_tfc_gcn_model.py         # TFC-GCN architecture (193K params)
├── 04_train.py                 # Training loop — SGD, warmup, cosine decay
├── 05_evaluate.py              # Test set evaluation — metrics, confusion matrix
├── main.py                     # End-to-end pipeline orchestrator
│
├── analyze_dataset.py          # Dataset statistics & plots (01–08)
├── analyze_features.py         # Feature analysis & plots (09–14)
│
├── landmark_viz/
│   └── visualize_landmarks.py  # Side-by-side skeleton overlay videos
│
├── processed_data/
│   ├── metadata.json           # All video paths with labels and splits
│   └── analysis/               # Generated plots (PNG)
│
├── results/
│   ├── metrics.json            # Test set metrics
│   ├── confusion_matrix.png
│   ├── training_curves.png
│   └── history.json            # Per-epoch loss/accuracy
│
├── articles/                   # Reference papers (PDF)
│
├── INFORME_FINAL.md            # Full academic report
├── PRESENTACION.md             # Slide-by-slide presentation guide
├── requirements.txt
└── .gitignore
```

> **Not tracked by git** (see `.gitignore`): `raw_datasets/` (21 GB) · `processed_data/features/` (84 MB) · `venv/` · `best_model.pth` · `pose_landmarker_lite.task` · visualization videos

---

## Quick Start

```bash
# 1. Clone & install
git clone <repo-url> && cd <repo>
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Add your dataset at raw_datasets/ then run the full pipeline
python main.py

# — or step by step —
python 01_prepare_dataset.py
python 02_extract_pose.py
python 04_train.py --lr 0.1 --epochs 100 --warmup 10
python 05_evaluate.py
```

### Visualize landmarks on any video

```bash
# One example per class (side-by-side: overlay + pure skeleton)
python landmark_viz/visualize_landmarks.py --all-classes \
       --metadata processed_data/metadata.json --out-dir landmark_viz/videos

# Single video
python landmark_viz/visualize_landmarks.py \
       --video path/to/video.mp4 --label "squat" --output out.mp4
```

---

## References

1. **Wang K, Deng H.** TFC-GCN: Lightweight Temporal Feature Cross-Extraction Graph Convolutional Network for Skeleton-Based Action Recognition. *Sensors* **2023**, 23, 5593. https://doi.org/10.3390/s23125593
2. **Dauphin YN et al.** Language Modeling with Gated Convolutional Networks. *ICML* 2017.
3. **MediaPipe Pose Landmark Model.** Google LLC, 2023. https://developers.google.com/mediapipe/solutions/vision/pose_landmarker

---

<p align="center">
  MIA304 Visión y Percepción Computarizada · Universidad de San Andrés · Abril 2026
</p>
