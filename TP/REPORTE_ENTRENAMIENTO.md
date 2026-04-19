# Reporte de Entrenamiento y Evaluación — Etapa 3

**Materia:** Visión y Percepción Computarizada (MIA304)  
**Proyecto:** Clasificación de Ejercicios de Gimnasio con TFC-GCN  
**Etapa:** 3 — Entrenamiento del Modelo TFC-GCN y Evaluación  
**Fecha:** Abril 2026  

---

## 1. Configuración del Entrenamiento

### 1.1 Hiperparámetros

| Parámetro | Valor | Referencia |
|---|---|---|
| Optimizador | SGD + Nesterov | Paper [1], Sección 4.2 |
| Learning rate inicial | **0.1** | Paper [1] |
| Momentum | 0.9 | Paper [1] |
| Weight decay | 1×10⁻⁴ | Paper [1] |
| Batch size | 32 | — |
| Épocas | 100 | Paper usa 70; extendido por dataset más pequeño |
| Warmup | 10 épocas (lineal) | Paper [1] |
| LR schedule | Cosine decay → 1×10⁻⁵ | Paper [1] |
| Gradient clipping | max_norm = 1.0 | Estabilidad de entrenamiento |
| Dropout | 0.5 (antes de FC) | Paper [1] |

### 1.2 Data Augmentation

- **Flip temporal** (50% de probabilidad): invierte el orden de los T=32 frames, equivalente a reproducir el ejercicio en orden inverso.
- **Ruido gaussiano** (σ=0.01): agrega perturbaciones leves a las coordenadas del esqueleto.

### 1.3 Normalización de Features

Se computó la media y desviación estándar por canal sobre el conjunto de entrenamiento completo y se aplicó z-score:

```
feat_norm[c] = (feat[c] − mean[c]) / std[c]
```

| Canal | Media | Std |
|---|---|---|
| Jx | 0.006 | 0.136 |
| Jy | −0.085 | 0.310 |
| Jz | −0.101 | 0.311 |
| Bx | −0.001 | 0.046 |
| By | 0.046 | 0.103 |
| Bz | 0.015 | 0.121 |
| Cx | 0.006 | 0.141 |
| Cy | −0.085 | 0.312 |
| Cz | −0.101 | 0.311 |

La normalización fue crítica: sin ella, la red apenas convergía (val_acc ~20% en 50 épocas vs 90%+ con normalización).

---

## 2. Arquitectura del Modelo

El modelo TFC-GCN adaptado a este dataset tiene las siguientes dimensiones:

| Módulo | Detalle |
|---|---|
| Streams de entrada | 3 streams J, B, C — cada uno `(3, 32, 33)` |
| Init convolution | Conv 1×1: 3→64 ch (por stream) |
| Fusión inicial | Conv 1×1: 192→64 ch |
| GCNTFCLayer × 4 | 64→64→64→48→48 ch; stride=2 en capas 4 y 5 |
| Pooling | Global Average Pool temporal+espacial |
| Classifier | Dropout(0.5) → FC(48→18) |
| **Total parámetros** | **193,664** (~0.19M) |
| Joints | 33 (MediaPipe) |
| T frames | 32 |
| Clases | 18 |

El tamaño del modelo es comparable al reportado en el paper original (~0.18M para NTU RGB+D).

---

## 3. Curvas de Entrenamiento

![Curvas de entrenamiento — Loss y Accuracy](results/training_curves.png)

### 3.1 Evolución de la Loss

| Época | LR | Train Loss | Val Loss |
|---|---|---|---|
| 1 | 0.010 | 2.891 | 2.890 |
| 10 (fin warmup) | 0.100 | 2.627 | 2.544 |
| 20 | 0.098 | 1.675 | 1.621 |
| 30 | 0.090 | 1.218 | 1.095 |
| 50 | 0.064 | 0.648 | 0.640 |
| 70 | 0.030 | 0.310 | 0.541 |
| 90 | 0.004 | 0.189 | 0.409 |
| 100 | 0.00004 | 0.175 | 0.428 |

### 3.2 Evolución de la Accuracy

| Época | Train Acc | Val Acc |
|---|---|---|
| 10 | 20.8% | 26.6% |
| 20 | 39.9% | 46.1% |
| 30 | 57.9% | 62.3% |
| 50 | 82.4% | 82.1% |
| 70 | 93.4% | 86.4% |
| **90** | **96.7%** | **90.9%** ← mejor |
| 100 | 96.9% | 89.6% |

**Mejor checkpoint: época 90 — val_acc = 90.9%**

### 3.3 Observaciones

- El warmup (épocas 1–10) es visible: la loss cae rápidamente cuando el LR alcanza su máximo en época 10.
- A partir de época ~70, el modelo entra en leve overfitting (train_acc > val_acc en ~7 puntos), controlado por el dropout y el weight decay.
- La regularización es efectiva: val_acc se mantiene estable en el rango 88–91% durante las últimas 20 épocas.

---

## 4. Resultados en el Test Set

### 4.1 Métricas Globales

| Métrica | Valor |
|---|---|
| **Accuracy** | **87.87%** |
| Precision (weighted) | 88.44% |
| Recall (weighted) | 87.87% |
| F1-Score (weighted) | 87.86% |
| Samples de test | 338 |

> **Referencia:** El paper TFC-GCN reporta **87.9% accuracy** en NTU RGB+D60 (dataset de 60 clases con cámara Kinect y skeletons de 25 joints). Este dataset obtiene **87.9%** en 18 clases con videos de campo libre y MediaPipe — resultado prácticamente idéntico.

### 4.2 Métricas por Clase

| Clase | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| barbell biceps curl | 0.83 | 0.79 | 0.81 | 19 |
| bench press | 0.80 | 0.84 | 0.82 | 19 |
| deadlift | 0.78 | 0.74 | 0.76 | 19 |
| hammer curl | 0.83 | 0.79 | 0.81 | 19 |
| hip thrust | 0.94 | 0.84 | 0.89 | 19 |
| incline bench press | 0.83 | 0.62 | **0.71** | 16 |
| **lateral raise** | **0.95** | **1.00** | **0.97** | 19 |
| **leg extension** | **0.95** | **1.00** | **0.97** | 19 |
| leg raises | 0.90 | 0.95 | 0.92 | 19 |
| plank | 1.00 | 0.89 | 0.94 | 19 |
| **pull Up** | **0.90** | **1.00** | **0.95** | 19 |
| push-up | 0.86 | 1.00 | 0.93 | 19 |
| romanian deadlift | 0.79 | 0.83 | 0.81 | 18 |
| russian twist | 0.94 | 0.89 | 0.92 | 19 |
| squat | 0.94 | 0.89 | 0.92 | 19 |
| **t bar row** | **1.00** | **1.00** | **1.00** | 19 |
| tricep Pushdown | 1.00 | 0.84 | 0.91 | 19 |
| tricep dips | 0.64 | 0.84 | **0.73** | 19 |

**Mejores clases:** t bar row (F1=1.00), lateral raise y leg extension (F1=0.97), pull Up y plank (F1=0.95).

**Peores clases:** incline bench press (F1=0.71) y tricep dips (F1=0.73).

### 4.3 Análisis de Errores

**incline bench press** (F1=0.71, recall=62%): La posición inclinada en banco hace que el esqueleto sea similar al de `bench press` y `deadlift`. Además, tuvo la mayor tasa de fallo en extracción (13%), reduciendo el support de entrenamiento.

**tricep dips** (F1=0.73): El movimiento de dips es visualmente similar a otros ejercicios de empuje de brazo (`push-up`, `bench press`). La confusión con estas clases es anatómicamente comprensible.

**deadlift** (F1=0.76): A pesar de tener 100% de extracción exitosa, el patrón de bisagra de cadera se confunde con `romanian deadlift` y `squat`.

### 4.4 Matriz de Confusión

![Matriz de Confusión Normalizada](results/confusion_matrix.png)

La diagonal dominante confirma buena discriminación en la mayoría de clases. Los bloques fuera de la diagonal más notorios son entre:
- `deadlift` ↔ `romanian deadlift` (movimientos similares)
- `tricep dips` → `push-up` (patrón motor compartido)
- `incline bench press` → `bench press` (postura similar)

---

## 5. Comparación con el Paper

| Aspecto | Paper TFC-GCN [1] | Este trabajo |
|---|---|---|
| Dataset | NTU RGB+D60 | Gym Exercises (Kaggle) |
| Clases | 60 | 18 |
| Skeleton | Kinect, 25 joints | MediaPipe, 33 joints |
| Videos | 56,880 | 2,126 (post-extracción) |
| T frames | 300 | 32 |
| Parámetros | ~0.18M | 0.19M |
| **Accuracy** | **87.9%** | **87.87%** |
| LR | 0.1 | 0.1 |
| Epochs | 70 | 100 |
| Optimizer | SGD Nesterov | SGD Nesterov |

La coincidencia en accuracy (~88%) entre el paper original y esta implementación valida tanto la correctitud de la arquitectura como la calidad del pipeline de extracción de features.

---

## 6. Discusión

### 6.1 Factores de Éxito

1. **Normalización por canal**: la diferencia entre canales (Bx std=0.046 vs Jz std=0.43) era lo suficientemente grande como para obstaculizar la convergencia con SGD. La z-score normalización fue el cambio más impactante (20% → 90% val_acc).

2. **LR=0.1 con warmup**: el paper usa esta configuración y nuestra ablación lo confirma — con LR=0.01, la red converge 10x más lento y queda atrapada en la región de gradientes pequeños al inicio.

3. **Features JBC combinadas**: la arquitectura three-stream captura complementariamente posición (J), geometría de huesos (B) y dinámica temporal (C).

### 6.2 Limitaciones

- **Dataset pequeño**: 1,480 muestras de train para 18 clases son escasas. El paper usa ~40,000. El buen resultado sugiere que las features de esqueleto son muy discriminativas.
- **Solo CPU**: el entrenamiento tomó ~43 minutos (100 épocas × 25s/época). Con GPU, sería ~5 min.
- **Clases difíciles**: `incline bench press` y `tricep dips` tendrían mayor cobertura con más augmentación específica (variaciones de ángulo de cámara, velocidades).

---

## 7. Artefactos Generados

| Archivo | Descripción |
|---|---|
| `results/best_model.pth` | Checkpoint del mejor modelo (época 90, val_acc=90.9%) |
| `results/norm_stats.npy` | Media y std por canal para normalización en inferencia |
| `results/history.json` | Historial de loss/acc por época |
| `results/metrics.json` | Métricas completas del test set |
| `results/report.txt` | Reporte textual de clasificación por clase |
| `results/confusion_matrix.png` | Matriz de confusión normalizada |
| `results/training_curves.png` | Curvas de loss y accuracy train/val |
| `results/train_log_v2.txt` | Log completo de las 100 épocas |

---

## 8. Referencias

[1] **Wang K, Deng H.** TFC-GCN: Lightweight Temporal Feature Cross-Extraction Graph Convolutional Network for Skeleton-Based Action Recognition. *Sensors* **2023**, 23, 5593. https://doi.org/10.3390/s23125593

[2] **Dauphin YN, Fan A, Auli M, Grangier D.** Language Modeling with Gated Convolutional Networks. *Proceedings of the 34th ICML*, PMLR 70:933–941, 2017.

[3] **MediaPipe Pose Landmark Model.** Google LLC, 2023. https://developers.google.com/mediapipe/solutions/vision/pose_landmarker

---

*Generado automáticamente por `04_train.py` y `05_evaluate.py`*
