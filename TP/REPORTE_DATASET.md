# Reporte de Análisis y Preparación del Dataset

**Materia:** Visión y Percepción Computarizada (MIA304)  
**Proyecto:** Clasificación de Ejercicios de Gimnasio con TFC-GCN  
**Etapa:** 1 — Análisis, Curado y Preparación del Dataset  
**Fecha:** Abril 2026  

---

## 1. Descripción del Dataset

### 1.1 Fuente

El dataset utilizado es una colección de videos cortos de ejercicios de gimnasio, disponible públicamente en Kaggle bajo el nombre **"Gym Exercises Video Dataset"**. El dataset está organizado en subdirectorios, uno por clase de ejercicio, y contiene clips de video en formato `.mp4`.

**Ruta local:** `raw_datasets/archive(1)/`

### 1.2 Clases disponibles

El dataset contiene **18 clases** de ejercicios de fuerza y funcional:

| # | Clase | # | Clase |
|---|-------|---|-------|
| 0 | barbell biceps curl | 9 | plank |
| 1 | bench press | 10 | pull Up |
| 2 | deadlift | 11 | push-up |
| 3 | hammer curl | 12 | romanian deadlift |
| 4 | hip thrust | 13 | russian twist |
| 5 | incline bench press | 14 | squat |
| 6 | lateral raise | 15 | t bar row |
| 7 | leg extension | 16 | tricep Pushdown |
| 8 | leg raises | 17 | tricep dips |

---

## 2. Estado Original del Dataset

### 2.1 Distribución por clase (antes del curado)

| Clase | Videos | % del total | Ratio vs. mínimo |
|---|---:|---:|---:|
| plank | 263 | 8.5% | **2.14x** |
| push-up | 255 | 8.3% | 2.07x |
| squat | 214 | 6.9% | 1.74x |
| lateral raise | 207 | 6.7% | 1.68x |
| tricep dips | 190 | 6.2% | 1.54x |
| t bar row | 185 | 6.0% | 1.50x |
| incline bench press | 174 | 5.6% | 1.41x |
| romanian deadlift | 171 | 5.5% | 1.39x |
| pull Up | 167 | 5.4% | 1.36x |
| barbell biceps curl | 158 | 5.1% | 1.28x |
| hip thrust | 155 | 5.0% | 1.26x |
| leg extension | 144 | 4.7% | 1.17x |
| russian twist | 141 | 4.6% | 1.15x |
| hammer curl | 140 | 4.5% | 1.14x |
| leg raises | 135 | 4.4% | 1.10x |
| bench press | 133 | 4.3% | 1.08x |
| tricep Pushdown | 133 | 4.3% | 1.08x |
| **deadlift** | **123** | **4.0%** | **1.00x (mínimo)** |
| **TOTAL** | **3088** | **100%** | |

![Distribución original por clase](processed_data/analysis/01_distribution_original.png)

**Observaciones:**
- Total de videos: **3,088**
- Clase más representada: *plank* (263 videos)
- Clase menos representada: *deadlift* (123 videos)
- **Ratio de desbalance: 2.14x** (plank tiene el doble de muestras que deadlift)

### 2.2 Análisis de desbalance

![Ratio de desbalance por clase](processed_data/analysis/02_imbalance_ratio.png)

El desbalance observado es **moderado**: un ratio máximo de 2.14x es considerablemente menor al de datasets como UCF-101 (hasta 25x) o ImageNet (hasta 20x). Sin embargo, para un modelo GCN entrenado con datasets pequeños, incluso diferencias menores pueden afectar el aprendizaje de las clases subrepresentadas.

Las clases con ratio > 1.5x (zona roja) fueron: plank, push-up, squat y lateral raise.

---

## 3. Propiedades de los Videos

Para analizar las propiedades técnicas del dataset se muestrearon **25 videos por clase** (450 en total, ~15% del dataset), extrayendo FPS, duración, frames totales y resolución mediante OpenCV.

### 3.1 Duración

| Métrica | Valor |
|---|---|
| Media | **1.48 s** |
| Mediana | **1.48 s** |
| Desviación estándar | 0.04 s |
| Mínimo | 0.68 s |
| Máximo | 1.48 s |

![Histograma de duración](processed_data/analysis/04_duration_histogram.png)

![Distribución de duración por clase (boxplot)](processed_data/analysis/03_duration_boxplot.png)

**Observaciones críticas:**
- Los videos son extremadamente cortos: la mediana es **1.48 segundos**.
- La distribución está muy concentrada (std = 0.04s), lo que indica que los clips fueron estandarizados a 1.5s durante la preparación del dataset original.
- Esto implica que cada clip contiene aproximadamente **37 frames** a 25 fps.
- **Implicación para el modelo:** `T_FRAMES` se ajustó a **32** (en lugar de 64) para evitar repetición excesiva de frames en el sampling uniforme.

### 3.2 FPS

| Métrica | Valor |
|---|---|
| FPS único detectado | **25** |
| Consistencia | 100% de los videos muestreados |

![Distribución de FPS](processed_data/analysis/05_fps_distribution.png)

Todos los videos del dataset tienen exactamente **25 fps**, lo que simplifica enormemente el preprocessing al no necesitar normalización de tasa de frames.

### 3.3 Resolución

| Métrica | Valor |
|---|---|
| Resolución modal | **1280 × 720** (HD 720p) |

![Resoluciones de video](processed_data/analysis/06_resolution_scatter.png)

La gran mayoría de videos son HD 720p. La consistencia de resolución es excelente para MediaPipe, que requiere imágenes de entrada con resolución suficiente para detectar keypoints con precisión.

### 3.4 Resumen técnico

| Propiedad | Valor |
|---|---|
| Cantidad total de videos | 3,088 |
| Clases | 18 |
| Duración media por clip | 1.48 s |
| FPS | 25 (uniforme) |
| Frames por clip (aprox.) | 37 |
| Resolución dominante | 1280×720 (HD 720p) |
| Formato | `.mp4` |

---

## 4. Estrategias de Balanceo Evaluadas

Se evaluaron tres estrategias para corregir el desbalance detectado:

### Estrategia 1: Undersample (submuestreo al mínimo) ✓ **SELECCIONADA**

Reduce todas las clases a 123 videos (el mínimo del dataset).

| Aspecto | Detalle |
|---|---|
| Total resultante | 2,214 videos (−28% respecto al original) |
| Videos por clase | 123 (uniforme) |
| **Pros** | No introduce duplicados; datos 100% originales; implementación simple |
| **Contras** | Se descartan 874 videos de clases grandes |
| **Justificación** | Los experimentos de ablación del paper TFC-GCN [1] usan datasets balanceados. Con 123 videos/clase × 18 clases, el volumen es suficiente para entrenar la red (menor que NTU RGB+D60 pero comparable en proporción al conjunto de test). |

### Estrategia 2: Oversample (sobremuestreo con repetición)

Replica videos de clases pequeñas hasta igualar a la clase más grande (263).

| Aspecto | Detalle |
|---|---|
| Total resultante | 4,734 videos (+53% respecto al original) |
| **Pros** | Maximiza la cantidad de datos disponibles |
| **Contras** | Los videos repetidos pueden causar *overfitting* en clases pequeñas; el modelo ve exactamente los mismos clips de *deadlift* múltiples veces en cada época |

### Estrategia 3: Sin balanceo + Class Weights

Mantiene el dataset original y ajusta la función de pérdida con pesos inversamente proporcionales a la frecuencia de cada clase.

| Aspecto | Detalle |
|---|---|
| Total resultante | 3,088 videos (sin cambios) |
| **Pros** | Usa todos los datos disponibles; el modelo aprende la distribución real del mundo |
| **Contras** | Las clases mayoritarias dominan el gradiente; requiere tuning adicional de `class_weight` |

---

## 5. Dataset Curado y Splits

Se aplicó la **Estrategia 1 (undersample)** con semilla `SEED=42` para reproducibilidad.

### 5.1 Distribución balanceada

![Antes vs. después del balanceo](processed_data/analysis/07_before_after_balance.png)

Resultado: **2,214 videos, 123 por clase, ratio de desbalance = 1.0x**.

### 5.2 Splits train / val / test

La división se realizó de forma **estratificada por clase** (cada clase aporta en la misma proporción a los tres splits) con proporción **70 / 15 / 15**:

| Split | Videos | % |
|---|---:|---:|
| Train | 1,548 | 70% |
| Val | 324 | 14.6% |
| Test | 342 | 15.5% |
| **Total** | **2,214** | **100%** |

> Nota: las diferencias decimales en val/test (14.6% vs 15.5%) se deben al redondeo por clase.

![Distribución de splits](processed_data/analysis/08_splits_pie.png)

### 5.3 Videos por split y clase (post-balanceo)

Con 123 videos por clase y splits 70/15/15:
- **Train:** ~86 videos × 18 clases = 1,548
- **Val:** ~18 videos × 18 clases = 324
- **Test:** ~19 videos × 18 clases = 342

---

## 6. Decisiones de Diseño para el Preprocessing

### 6.1 Ajuste de T_FRAMES

El paper TFC-GCN original [1] usa `T=300` frames para el dataset NTU RGB+D (clips de ~10s a 30fps con cámara Kinect). Los clips de este dataset tienen ~37 frames (1.48s a 25fps).

**Decisión:** `T_FRAMES = 32`

Con `T=32`:
- Se extraen 32 frames equidistantes por video usando `np.linspace(0, n_total-1, 32)`
- Para clips de 37 frames, esto selecciona frames sin repetición excesiva (~1 de cada 1.2)
- Es suficiente para capturar el movimiento completo de un ejercicio de 1.5s
- Las dos capas con `stride=2` en el main stream reducen la dim temporal: 32 → 16 → 8

### 6.2 Extracción de features (J, B, C)

Basado en el experimento de ablación del paper [1] (Tabla 4), la combinación **JBC** da el mejor resultado (87.9% accuracy en NTU RGB+D60):

| Input | Accuracy |
|---|---:|
| J solamente | 85.1% |
| B solamente | 85.0% |
| C solamente | 86.3% |
| JBC (seleccionado) | **87.9%** |

**J — Joint position (relativa):**
> *"p_i = x[:,i] − x[:,center]"* — Eq. (3) de [1]  
> Coordenadas (x, y, z) de cada joint relativas al midpoint de caderas (joints 23 y 24 de MediaPipe).

**B — Bone geometric features:**
> *"l_i = x[:,i] − x[:,i_adjacent]"* — Eq. (5) de [1]  
> Vector 3D del hueso que conecta cada joint con su parent en el árbol del esqueleto.

**C — Relative displacement:**
> *"d_t = x[t−1, i] − x[t+1, center]"* — Eq. (4) de [1]  
> Captura el movimiento relativo entre frames anterior y posterior, con velocidad implícita.

### 6.3 Skeleton adaptado a MediaPipe

El paper original usa skeletons de **25 joints** de Kinect (NTU RGB+D). MediaPipe Pose retorna **33 landmarks** en 2D + profundidad estimada. Las conexiones del grafo del esqueleto se redefinieron siguiendo la topología anatómica de MediaPipe [2]:

```
Cara:         0-1-2-3-7, 0-4-5-6-8, 9-10
Hombros:      11-12
Brazo izq.:   11-13-15-17/19/21
Brazo der.:   12-14-16-18/20/22
Torso:        11-23, 12-24, 23-24
Pierna izq.:  23-25-27-29/31
Pierna der.:  24-26-28-30/32
```

---

## 7. Resumen de Cambios: Antes vs. Después

| Aspecto | Antes | Después |
|---|---|---|
| Total de videos | 3,088 | **2,214** |
| Clases | 18 | 18 (sin cambio) |
| Videos por clase (min) | 123 | **123** (uniforme) |
| Videos por clase (max) | 263 | **123** (uniforme) |
| Ratio de desbalance | 2.14x | **1.0x** |
| Split train | — | **1,548** |
| Split val | — | **324** |
| Split test | — | **342** |
| Videos descartados | — | **874** (28%) |
| Reproducibilidad | — | seed=42 |

---

## 8. Artefactos Generados

| Archivo | Descripción |
|---|---|
| `processed_data/metadata.json` | Rutas de todos los videos con label y split asignados |
| `processed_data/analysis/stats.json` | Estadísticas numéricas completas del dataset |
| `processed_data/analysis/01_distribution_original.png` | Distribución de videos por clase (original) |
| `processed_data/analysis/02_imbalance_ratio.png` | Ratio de desbalance por clase |
| `processed_data/analysis/03_duration_boxplot.png` | Boxplot de duración por clase |
| `processed_data/analysis/04_duration_histogram.png` | Histograma global de duración |
| `processed_data/analysis/05_fps_distribution.png` | Distribución de FPS |
| `processed_data/analysis/06_resolution_scatter.png` | Scatter de resoluciones |
| `processed_data/analysis/07_before_after_balance.png` | Comparación antes/después del balanceo |
| `processed_data/analysis/08_splits_pie.png` | Distribución train/val/test |

---

## 9. Referencias

[1] **Wang K, Deng H.** TFC-GCN: Lightweight Temporal Feature Cross-Extraction Graph Convolutional Network for Skeleton-Based Action Recognition. *Sensors* **2023**, 23, 5593. https://doi.org/10.3390/s23125593

[2] **MediaPipe Pose Landmark Model.** Google LLC, 2023. https://developers.google.com/mediapipe/solutions/vision/pose_landmarker

[3] **Chan W, Tian Z, Wu Y.** GAS-GCN: Gated Action-Specific Graph Convolutional Networks for Skeleton-Based Action Recognition. *Sensors* **2020**, 20, 3499. https://doi.org/10.3390/s20123499

[4] **Dauphin YN, Fan A, Auli M, Grangier D.** Language Modeling with Gated Convolutional Networks. *Proceedings of the 34th ICML*, PMLR 70, 2017.

---

*Generado automáticamente por `analyze_dataset.py` y `01_prepare_dataset.py`*
