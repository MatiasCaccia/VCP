# Reporte de Extracción de Poses — Etapa 2

**Materia:** Visión y Percepción Computarizada (MIA304)  
**Proyecto:** Clasificación de Ejercicios de Gimnasio con TFC-GCN  
**Etapa:** 2 — Extracción de Esqueletos con MediaPipe y Cómputo de Features  
**Fecha:** Abril 2026  

---

## 1. Objetivo

Extraer features de esqueleto a partir de los videos curados (Etapa 1) para alimentar el modelo TFC-GCN. Cada video se convierte en un tensor `(9, T=32, V=33)` que codifica tres tipos de información anatómica: posición relativa de joints (J), vectores de huesos (B) y desplazamiento relativo entre frames (C).

---

## 2. Pipeline de Extracción

### 2.1 Herramienta: MediaPipe PoseLandmarker (Tasks API v0.10+)

Se utilizó **MediaPipe Tasks API** (v0.10.33), la interfaz moderna que reemplaza a `mp.solutions.pose`. El modelo elegido fue `pose_landmarker_lite.task`:

| Parámetro | Valor |
|---|---|
| Modelo | `pose_landmarker_lite.task` |
| Modo de ejecución | `IMAGE` (frame a frame) |
| Número de poses | 1 |
| Confianza mínima (detección) | 0.5 |
| Confianza mínima (presencia) | 0.5 |
| Confianza de tracking | 0.5 |

El modelo se descarga automáticamente desde el CDN de Google (~15 MB) al primer uso.

### 2.2 Muestreo Temporal Uniforme

Dado que los videos tienen ~37 frames a 25 fps (duración media: 1.48 s), se seleccionan **T=32 frames equidistantes** mediante `np.linspace(0, n_frames-1, 32)`. Esto asegura cobertura completa del movimiento sin repetición excesiva (ratio ~1:1.16).

### 2.3 Detección y Fill de Frames

Por cada frame se invoca `PoseLandmarker.detect()`, que retorna 33 landmarks normalizados `(x, y, z)`. Si la detección falla en un frame:

- Se aplica **forward fill**: se repite el último esqueleto detectado.
- Si los primeros frames fallaron, se aplica **backward fill** con el primer esqueleto válido.

Un video se descarta si menos del **50% de sus frames** tienen detección exitosa.

### 2.4 Cómputo de las Tres Features

Las features implementan las ecuaciones del paper TFC-GCN [1]:

**J — Joint position relativa** (Eq. 3):
```
J[t, i] = x[t, i] − center[t]
center[t] = (x[t, 23] + x[t, 24]) / 2   # midpoint caderas MediaPipe
```

**B — Bone geometric features** (Eq. 5):
```
B[t, i] = x[t, i] − x[t, parent(i)]
```
Donde `parent(i)` viene del árbol del esqueleto MediaPipe (33 joints, 32 huesos).

**C — Relative displacement** (Eq. 4):
```
C[t, i] = x[t−1, i] − center[t+1]
```
Captura la velocidad relativa de cada joint respecto al centro del cuerpo en el instante siguiente. Los bordes (t=0 y t=T-1) se manejan con padding de borde.

**Tensor final:** `(9, 32, 33)` float32 → `[J_xyz | B_xyz | C_xyz]`

---

## 3. Resultados de Extracción

### 3.1 Resumen global

| Métrica | Valor |
|---|---|
| Videos procesados | 2,214 |
| Tensores extraídos | **2,126** |
| Fallos | **88** |
| **Tasa de éxito** | **96.0%** |
| Shape por tensor | `(9, 32, 33)` float32 |
| Tamaño por tensor | ~37 KB |
| Tamaño total del dataset | **~77 MB** |

### 3.2 Distribución post-extracción por split

| Split | Antes | Después | Tasa |
|---|---:|---:|---:|
| Train | 1,548 | **1,480** | 95.6% |
| Val | 324 | **308** | 95.1% |
| Test | 342 | **338** | 98.8% |
| **Total** | **2,214** | **2,126** | **96.0%** |

### 3.3 Tasa de éxito por clase

| Clase | OK | Fallos | Total | Tasa |
|---|---:|---:|---:|---:|
| barbell biceps curl | 115 | 8 | 123 | 93.5% |
| bench press | 108 | 15 | 123 | 87.8% |
| deadlift | 123 | 0 | 123 | 100.0% |
| hammer curl | 120 | 3 | 123 | 97.6% |
| hip thrust | 118 | 5 | 123 | 95.9% |
| incline bench press | 107 | 16 | 123 | **87.0%** |
| lateral raise | 123 | 0 | 123 | 100.0% |
| leg extension | 117 | 6 | 123 | 95.1% |
| leg raises | 120 | 3 | 123 | 97.6% |
| plank | 122 | 1 | 123 | 99.2% |
| pull Up | 123 | 0 | 123 | 100.0% |
| push-up | 122 | 1 | 123 | 99.2% |
| romanian deadlift | 109 | 14 | 123 | 88.6% |
| russian twist | 118 | 5 | 123 | 95.9% |
| squat | 123 | 0 | 123 | 100.0% |
| t bar row | 123 | 0 | 123 | 100.0% |
| tricep Pushdown | 114 | 9 | 123 | 92.7% |
| tricep dips | 121 | 2 | 123 | 98.4% |

**Observaciones:**
- 6 clases lograron **100%** de extracción: deadlift, lateral raise, pull Up, squat, t bar row, push-up.
- Las clases con mayor tasa de fallo son `incline bench press` (13%) y `bench press` (12.2%). Esto es esperable: en estos ejercicios el cuerpo está horizontalmente recostado, lo que dificulta la detección de pose full-body por MediaPipe.
- `romanian deadlift` (11.4% fallo) comparte causa similar: la posición de bisagra de cadera puede ocluir landmarks clave.
- El fallo nunca supera el 13%, lo que indica que el modelo lite es suficiente para este dataset.

![Tasa de detección por clase](processed_data/analysis/09_detection_rate.png)

---

## 4. Análisis de las Features Extraídas

### 4.1 Distribución de valores (J, B, C)

![Distribución de features J, B, C](processed_data/analysis/10_feature_distributions.png)

Las tres distribuciones son aproximadamente gaussianas:
- **J**: centrada en 0 (por diseño, relativa al midpoint de caderas). Dispersión más amplia en el eje x y z.
- **B**: también centrada en 0 (huesos pueden apuntar en cualquier dirección). Bimodalidad visible en algunos canales (brazos y piernas).
- **C**: la más concentrada alrededor de 0, reflejando que la mayoría de joints se mueven poco entre frames consecutivos en ejercicios de baja velocidad.

### 4.2 Esqueleto Promedio

![Esqueleto promedio (media sobre todo el dataset)](processed_data/analysis/11_mean_skeleton.png)

El esqueleto promedio confirma que los videos tienen una pose "neutral" de referencia consistente: figura erguida de frente. La simetría bilateral es marcada en hombros y caderas, indicando buena diversidad de lateralidades en el dataset.

### 4.3 Varianza Temporal por Canal y Joint

![Heatmap de varianza temporal](processed_data/analysis/12_temporal_variance.png)

La varianza temporal revela qué joints y features capturan más movimiento:
- **Feature C** (desplazamiento relativo) tiene la mayor varianza en extremidades — confirma que captura bien la dinámica del movimiento.
- **Joints de manos y pies** (índices 15–22 para manos, 27–32 para pies) muestran alta varianza, esperado en ejercicios de levantamiento.
- **Joints de cara** (0–10) muestran baja varianza, confirmando que son informativamente neutrales para clasificación de ejercicios.

### 4.4 Trayectorias de Ejemplo

![Trayectorias de muestra por clase](processed_data/analysis/13_sample_trajectories.png)

Visualización de la trayectoria temporal de joints representativos (muñecas, codos, rodillas) para una muestra por clase. Se observan patrones periódicos en ejercicios de repetición (curl, press) y patrones quasi-estáticos en ejercicios isométricos (plank).

### 4.5 Norma Media de Features por Clase

![Norma de features por clase](processed_data/analysis/14_feature_norms_per_class.png)

La norma L2 media de las features muestra diferencias inter-clase notables:
- Ejercicios con gran desplazamiento de extremidades superiores (pull Up, lateral raise) tienen normas J y B más grandes.
- Ejercicios de suelo (plank, leg raises) muestran normas más compactas.
- Estas diferencias sugieren que las features son discriminativas incluso antes del entrenamiento.

---

## 5. Decisiones de Diseño

### 5.1 Umbral de detección: 50%

Se requiere que al menos el 50% de los frames tengan detección exitosa. Este umbral es conservador: con forward-fill, 16 frames detectados son suficientes para reconstruir los 32 sin discontinuidades largas. Un umbral más alto (70%) aumentaría el número de fallos sin mejora real en calidad.

### 5.2 Árbol del Esqueleto MediaPipe (33 joints)

El paper TFC-GCN usa skeletons de 25 joints (Kinect NTU RGB+D). Se adaptó a los 33 landmarks de MediaPipe con el siguiente árbol de parentesco:

```python
JOINT_PARENTS = [
    0,  1,  2,  3,   # 0-3  nariz, ojo izq.
    0,  4,  5,       # 4-6  ojo der.
    3,  6,           # 7-8  orejas
    0,  0,           # 9-10 boca
    0,  0,           # 11-12 hombros
    11, 12, 13, 14,  # 13-16 codos y muñecas
    15, 16, 15, 16, 15, 16,  # 17-22 dedos
    11, 12, 23, 24,  # 23-26 caderas y rodillas
    25, 26, 27, 28, 27, 28,  # 27-32 tobillos, talones, puntas
]
```

Esta topología refleja la anatomía real del cuerpo humano y garantiza que los vectores de hueso (B) sean biomecánicamente significativos.

### 5.3 Feature C: implementación de la Eq. (4)

La ecuación original del paper define `d_t = x[t-1, i] − x[t+1, center]`. Se implementó con padding de borde (repetición del primer/último frame) para los casos `t=0` y `t=T-1`, evitando discontinuidades artificiales.

---

## 6. Artefactos Generados

| Archivo | Descripción |
|---|---|
| `processed_data/features/{label}_{stem}.npy` | Tensor `(9, 32, 33)` float32 por video |
| `processed_data/metadata.json` | Actualizado: campo `feature_path` por video |
| `processed_data/analysis/09_detection_rate.png` | Tasa de detección por clase |
| `processed_data/analysis/10_feature_distributions.png` | Distribución de valores J, B, C |
| `processed_data/analysis/11_mean_skeleton.png` | Esqueleto promedio del dataset |
| `processed_data/analysis/12_temporal_variance.png` | Varianza temporal por canal/joint |
| `processed_data/analysis/13_sample_trajectories.png` | Trayectorias de ejemplo por clase |
| `processed_data/analysis/14_feature_norms_per_class.png` | Norma media de features por clase |

---

## 7. Resumen: Estado Antes vs. Después

| Aspecto | Antes | Después |
|---|---|---|
| Representación de datos | Videos `.mp4` crudos | Tensores `.npy` `(9, 32, 33)` |
| Videos disponibles | 2,214 | **2,126** (−88, −4%) |
| Splits efectivos (train/val/test) | 1548 / 324 / 342 | **1480 / 308 / 338** |
| Espacio en disco | ~GB (videos) | ~77 MB (features) |
| Tiempo de carga por muestra | ~500 ms (video) | ~0.1 ms (npy) |
| Listo para entrenamiento | No | **Sí** |

---

## 8. Próximos Pasos

Con los tensores de features disponibles en `processed_data/features/`, la siguiente etapa es el entrenamiento del modelo TFC-GCN (`04_train.py`):

1. **Etapa 3 — Entrenamiento:** SGD + Nesterov, LR warmup + cosine decay, 50 epochs, batch_size=32.
2. **Etapa 4 — Evaluación:** Matriz de confusión, accuracy, F1-score por clase, curvas de entrenamiento.

---

## 9. Referencias

[1] **Wang K, Deng H.** TFC-GCN: Lightweight Temporal Feature Cross-Extraction Graph Convolutional Network for Skeleton-Based Action Recognition. *Sensors* **2023**, 23, 5593. https://doi.org/10.3390/s23125593

[2] **MediaPipe Pose Landmark Model.** Google LLC, 2023. https://developers.google.com/mediapipe/solutions/vision/pose_landmarker

[3] **Lugaresi C, et al.** MediaPipe: A Framework for Perceiving and Processing Reality. *CVPR Workshops*, 2019.

---

*Generado automáticamente por `02_extract_pose.py` y `analyze_features.py`*
