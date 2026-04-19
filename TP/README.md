# Gym Exercise Classification with TFC-GCN

> Trabajo Final — Visión y Percepción Computarizada (MIA304)  
> Maestría en Inteligencia Artificial — Universidad de San Andrés  
> Autor: Matías Caccia · mcaccia@udesa.edu.ar · Abril 2026

Clasificación automática de **18 ejercicios de gimnasio** a partir de video, usando esqueletos extraídos con MediaPipe y la arquitectura **TFC-GCN** (Temporal Feature Cross-Extraction Graph Convolutional Network).

**Resultado:** 87.87% accuracy en test set — igual al 87.9% reportado en el paper original sobre NTU RGB+D60.

---

## Tabla de Contenidos

- [Descripción](#descripción)
- [Estructura del Proyecto](#estructura-del-proyecto)
- [Instalación](#instalación)
- [Uso](#uso)
- [Pipeline](#pipeline)
- [Resultados](#resultados)
- [Visualización de Landmarks](#visualización-de-landmarks)
- [Documentación](#documentación)
- [Referencias](#referencias)

---

## Descripción

El pipeline convierte videos crudos en predicciones de clase en cuatro etapas:

```
Videos MP4  →  Curado/Splits  →  Esqueletos MediaPipe  →  TFC-GCN  →  Clase predicha
  3.088 vids      2.214 vids         2.126 tensores        0.19M params    87.87% acc
```

Para cada video se extraen **33 landmarks** con MediaPipe PoseLandmarker y se computan tres features basadas en el paper TFC-GCN:

| Feature | Ecuación | Descripción |
|---|---|---|
| **J** (Joint position) | `x[i] − center_hips` | Posición relativa al midpoint de caderas |
| **B** (Bone vector) | `x[i] − x[parent(i)]` | Vector 3D de cada hueso |
| **C** (Relative displacement) | `x[t−1,i] − center[t+1]` | Velocidad relativa entre frames |

El tensor final por video tiene shape `(9, 32, 33)` — 9 canales (J+B+C), 32 frames, 33 joints.

---

## Estructura del Proyecto

```
TP/
├── 01_prepare_dataset.py     # Curado, balanceo (undersample) y splits 70/15/15
├── 02_extract_pose.py        # Extracción de poses MediaPipe + features J, B, C
├── 03_tfc_gcn_model.py       # Arquitectura TFC-GCN (193.664 parámetros)
├── 04_train.py               # Entrenamiento SGD+Nesterov + warmup + cosine decay
├── 05_evaluate.py            # Evaluación: accuracy, F1, confusion matrix
├── main.py                   # Orquestador del pipeline completo
│
├── analyze_dataset.py        # Análisis estadístico del dataset (genera plots 01–08)
├── analyze_features.py       # Análisis de features extraídas (genera plots 09–14)
│
├── landmark_viz/
│   └── visualize_landmarks.py  # Genera videos con landmarks superpuestos
│
├── processed_data/
│   ├── metadata.json           # Rutas, labels y splits de todos los videos
│   └── analysis/               # Plots generados por analyze_dataset.py y analyze_features.py
│
├── results/
│   ├── metrics.json            # Métricas del test set
│   ├── report.txt              # Reporte por clase
│   ├── confusion_matrix.png    # Matriz de confusión normalizada
│   ├── training_curves.png     # Curvas loss/accuracy train-val
│   └── history.json            # Historial por época
│
├── articles/                   # Papers de referencia (PDF)
│
├── INFORME_FINAL.md            # Informe académico integrador
├── PRESENTACION.md             # Guía narrativa para la presentación
├── REPORTE_DATASET.md          # Reporte detallado de la Etapa 1
├── REPORTE_EXTRACCION.md       # Reporte detallado de la Etapa 2
├── REPORTE_ENTRENAMIENTO.md    # Reporte detallado de la Etapa 3
│
├── requirements.txt
└── setup_env.sh
```

> **No incluidos en el repo** (ver `.gitignore`): `raw_datasets/` (21 GB), `processed_data/features/` (84 MB de .npy), `venv/`, pesos del modelo (`best_model.pth`), modelo MediaPipe (`.task`), videos de visualización.

---

## Instalación

```bash
# 1. Clonar el repo
git clone <url-del-repo>
cd TP

# 2. Crear entorno virtual e instalar dependencias
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. El modelo de MediaPipe se descarga automáticamente al primer uso
#    (pose_landmarker_lite.task, ~15 MB desde el CDN de Google)
```

**Requisitos de sistema:** Python 3.10–3.14 · CPU moderna (GPU opcional) · ~500 MB de espacio libre (más el dataset)

---

## Uso

### Pipeline completo (recomendado)

```bash
source venv/bin/activate
python main.py
```

Ejecuta las cinco etapas en orden: preparación → extracción → entrenamiento → evaluación.

### Paso a paso

```bash
# Etapa 1: Curado y splits del dataset
python 01_prepare_dataset.py

# Etapa 2: Extracción de poses y features (tarda ~40 min en CPU)
python 02_extract_pose.py --metadata processed_data/metadata.json --output processed_data/features

# Etapa 3: Entrenamiento (tarda ~43 min en CPU, 100 épocas)
python 04_train.py --metadata processed_data/metadata.json --output results \
                   --epochs 100 --batch-size 32 --lr 0.1 --warmup 10

# Etapa 4: Evaluación sobre el test set
python 05_evaluate.py --metadata processed_data/metadata.json \
                      --checkpoint results/best_model.pth --output results
```

### Análisis exploratorio

```bash
# Análisis del dataset (genera plots 01–08 en processed_data/analysis/)
python analyze_dataset.py

# Análisis de features extraídas (genera plots 09–14)
python analyze_features.py
```

### Visualización de landmarks

```bash
# Un video por cada una de las 18 clases (side-by-side: overlay + esqueleto puro)
python landmark_viz/visualize_landmarks.py \
    --all-classes \
    --metadata processed_data/metadata.json \
    --out-dir landmark_viz/videos

# Un video específico
python landmark_viz/visualize_landmarks.py \
    --video "ruta/al/video.mp4" \
    --label "squat" \
    --output landmark_viz/videos/mi_video.mp4
```

---

## Pipeline

### Etapa 1 — Curado del Dataset

| Aspecto | Antes | Después |
|---|---|---|
| Total de videos | 3.088 | **2.214** |
| Videos por clase | 123–263 (desbalanceado) | **123 (uniforme)** |
| Ratio de desbalance | 2.14x | **1.0x** |
| Split train / val / test | — | **1.548 / 324 / 342** |

Estrategia de balanceo: **undersample** al mínimo de la clase (123 videos), semilla SEED=42.

### Etapa 2 — Extracción de Poses

- **Detección:** MediaPipe PoseLandmarker Tasks API (v0.10+), modelo `lite`, 33 landmarks
- **Muestreo:** 32 frames equidistantes por video con `np.linspace`
- **Fill:** forward-fill para frames sin detección; descarte si <50% detectados
- **Tasa de éxito:** 2.126/2.214 tensores (96%)
- **Output:** `(9, 32, 33)` float32 por video → 37 KB/tensor → ~77 MB total

### Etapa 3 — Entrenamiento

| Hiperparámetro | Valor |
|---|---|
| Optimizador | SGD + Nesterov (momentum=0.9) |
| Learning rate | 0.1 con warmup lineal (10 épocas) + cosine decay |
| Weight decay | 1×10⁻⁴ |
| Batch size | 32 |
| Épocas | 100 |
| Normalización | Z-score por canal sobre el train set |
| Augmentation | Flip temporal (50%) + ruido gaussiano σ=0.01 |

---

## Resultados

| Métrica | Valor |
|---|---|
| **Test Accuracy** | **87.87%** |
| Precision (weighted) | 88.44% |
| Recall (weighted) | 87.87% |
| F1-Score (weighted) | 87.86% |
| Mejor época (val) | 90 de 100 (val_acc = 90.9%) |
| Parámetros totales | 193.664 (~0.19M) |
| Tiempo de entrenamiento | ~43 min (CPU) |

**Comparación con el paper original:**

| | TFC-GCN [Wang & Deng, 2023] | Este trabajo |
|---|---|---|
| Dataset | NTU RGB+D60 (56.880 vids, 60 clases) | Gym Exercises (2.126 vids, 18 clases) |
| Sensor | Kinect (25 joints) | MediaPipe (33 joints) |
| **Accuracy** | **87.9%** | **87.87%** |

**Rendimiento por clase:**

| Mejor (F1) | Peor (F1) |
|---|---|
| t bar row — 1.00 | incline bench press — 0.71 |
| lateral raise — 0.97 | tricep dips — 0.73 |
| leg extension — 0.97 | deadlift — 0.76 |

Los errores son biomecánicamente interpretables: las clases confundidas comparten patrones motores (deadlift ↔ romanian deadlift, incline bench ↔ bench press).

---

## Visualización de Landmarks

Los videos generados en `landmark_viz/videos/` muestran lado a lado:
- **Izquierda:** video original con esqueleto superpuesto (coloreado por grupo anatómico)
- **Derecha:** esqueleto puro sobre fondo oscuro

Grupos de color: cara (gris) · torso (amarillo) · brazo izq. (azul) · brazo der. (naranja) · pierna izq. (verde) · pierna der. (violeta)

---

## Documentación

| Documento | Descripción |
|---|---|
| [`INFORME_FINAL.md`](INFORME_FINAL.md) | Informe académico integrador — etapas, resultados, comparación con el paper, pasos siguientes |
| [`PRESENTACION.md`](PRESENTACION.md) | Guía slide-por-slide con narrativa y analogías para la presentación |
| [`REPORTE_DATASET.md`](REPORTE_DATASET.md) | Análisis detallado del dataset: distribución, desbalance, decisiones de curado |
| [`REPORTE_EXTRACCION.md`](REPORTE_EXTRACCION.md) | Resultados de la extracción de poses: tasas de detección, análisis de features |
| [`REPORTE_ENTRENAMIENTO.md`](REPORTE_ENTRENAMIENTO.md) | Curvas de entrenamiento, ablaciones, comparación con el paper |

---

## Referencias

1. **Wang K, Deng H.** TFC-GCN: Lightweight Temporal Feature Cross-Extraction Graph Convolutional Network for Skeleton-Based Action Recognition. *Sensors* **2023**, 23, 5593. https://doi.org/10.3390/s23125593
2. **Dauphin YN, Fan A, Auli M, Grangier D.** Language Modeling with Gated Convolutional Networks. *ICML* 2017.
3. **MediaPipe Pose Landmark Model.** Google LLC, 2023. https://developers.google.com/mediapipe/solutions/vision/pose_landmarker

---

*MIA304 Visión y Percepción Computarizada — UdeSA, Abril 2026*
