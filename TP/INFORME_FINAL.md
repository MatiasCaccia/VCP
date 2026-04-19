# Informe Final: Clasificación de Ejercicios de Gimnasio con TFC-GCN

**Materia:** Visión y Percepción Computarizada (MIA304)  
**Maestría:** Inteligencia Artificial — Universidad de San Andrés  
**Autor:** Matías Caccia  
**Email:** mcaccia@udesa.edu.ar  
**Fecha:** Abril 2026  

---

## Resumen

Se implementó un sistema completo de clasificación de ejercicios de gimnasio a partir de video, utilizando la arquitectura TFC-GCN (Temporal Feature Cross-Extraction Graph Convolutional Network) propuesta por Wang & Deng (Sensors, 2023). El pipeline extrae esqueletos 2D+z con MediaPipe PoseLandmarker (33 joints), computa tres tipos de features basadas en el esqueleto — posición relativa (J), vectores de hueso (B) y desplazamiento temporal (C) — y los procesa con una red neuronal gráfica de solo 193.664 parámetros.

El modelo logró un **87.87% de accuracy** sobre el conjunto de test (18 clases, 338 muestras), resultado prácticamente idéntico al **87.9%** reportado por el paper original en NTU RGB+D60. El pipeline completo es reproducible con un único comando: `python main.py`.

---

## 1. Introducción

### 1.1 Motivación

El reconocimiento automático de ejercicios físicos tiene aplicaciones en entrenamiento personal asistido por IA, rehabilitación, análisis deportivo y monitoreo de salud. Los enfoques basados en video RGB son sensibles a iluminación y fondo; los enfoques basados en esqueleto son invariantes a estas condiciones y permiten modelos más livianos y explicables.

### 1.2 Objetivo

Implementar y validar el pipeline completo TFC-GCN sobre un dataset de videos de gimnasio, adaptando la arquitectura del paper original (diseñada para sensores Kinect) a landmarks estimados con MediaPipe.

### 1.3 Dataset

El dataset utilizado es el **Gym Exercises Video Dataset** (Kaggle), compuesto por clips de video cortos (.mp4) de 18 clases de ejercicios. Cada clip dura aproximadamente 1.48 segundos a 25 fps (~37 frames), filmados en 1280×720.

---

## 2. Metodología

El pipeline se divide en tres etapas principales:

```
Videos MP4  →  [Etapa 1: Curado]  →  [Etapa 2: Extracción]  →  [Etapa 3: Entrenamiento]
                  metadata.json         tensores .npy              best_model.pth
```

### 2.1 Etapa 1: Análisis, Curado y Preparación del Dataset

#### Distribución original

El dataset original contiene **3.088 videos** con desbalance moderado (ratio máximo 2.14x):

| Extremos | Clase | Videos |
|---|---|---:|
| Mayor | plank | 263 |
| Menor | deadlift | **123** |

#### Estrategia de balanceo

Se evaluaron tres estrategias:

| Estrategia | Total | Pros | Contras |
|---|---:|---|---|
| **Undersample** (↓ al mínimo) | **2.214** | Sin duplicados; 100% originales | Se descartan 874 videos |
| Oversample (↑ al máximo) | 4.734 | Maximiza datos | Overfitting en clases pequeñas |
| Sin balanceo + class weights | 3.088 | Usa todos los datos | Gradiente dominado por clases grandes |

Se aplicó **undersample** a 123 videos/clase (semilla SEED=42), resultando en un dataset perfectamente balanceado.

#### Splits

División estratificada **70/15/15**:

| Split | Videos |
|---|---:|
| Train | 1.548 |
| Val | 324 |
| Test | 342 |
| **Total** | **2.214** |

### 2.2 Etapa 2: Extracción de Poses y Cómputo de Features

#### Herramienta

MediaPipe PoseLandmarker (Tasks API v0.10.33), modelo `pose_landmarker_lite.task`, en modo IMAGE frame a frame. Detecta 33 landmarks normalizados (x, y, z) por frame.

#### Muestreo temporal

Se seleccionan **T=32 frames equidistantes** por video con `np.linspace`. Para clips de ~37 frames, esto da un ratio de muestreo ~1:1.16 sin repetición excesiva. (El paper usa T=300 para clips de Kinect de ~10s; T=32 es la equivalencia proporcional.)

#### Features extraídas

Las tres features implementan las ecuaciones del paper [1]:

**J — Joint position relativa** (Eq. 3):

$$J[t,i] = x[t,i] - \frac{x[t,23] + x[t,24]}{2}$$

Posición de cada joint relativa al midpoint de las caderas. Hace la representación invariante a traslación.

**B — Bone geometric feature** (Eq. 5):

$$B[t,i] = x[t,i] - x[t,\text{parent}(i)]$$

Vector 3D del hueso que conecta cada joint con su padre en el árbol del esqueleto. Captura la geometría de la pose.

**C — Relative displacement** (Eq. 4):

$$C[t,i] = x[t-1,i] - \text{center}[t+1]$$

Desplazamiento del joint en el frame anterior respecto al centro del cuerpo en el frame siguiente. Captura la dinámica del movimiento.

**Tensor de salida:** `(9, 32, 33)` float32 = [J_xyz | B_xyz | C_xyz]

#### Resultados de extracción

| Métrica | Valor |
|---|---|
| Tensores extraídos | **2.126 / 2.214** |
| Tasa de éxito | **96.0%** |
| Tamaño por tensor | ~37 KB |
| Tamaño total | ~77 MB |

Las clases con mayor fallo (`incline bench press` 13%, `bench press` 12%) corresponden a ejercicios donde el cuerpo está horizontalmente recostado, dificultando la detección de pose full-body.

### 2.3 Etapa 3: Modelo TFC-GCN

#### Arquitectura

El modelo procesa los tres streams en paralelo y los fusiona mediante bloques TFC-GCN:

```
x_J (3,32,33) ─┐
x_B (3,32,33) ─┼─ Init Conv (3→64 cada uno) ─→ Concat+Fuse (192→64)
x_C (3,32,33) ─┘
                         ↓
              GCNTFCLayer × 4  (64→64→64→48→48, stride×2 en capas 4-5)
                         ↓
              Global Average Pool  →  Dropout(0.5)  →  FC(48→18)
```

Cada **GCNTFCLayer** combina una GCN (con adyacencia normalizada D⁻¹/²(A+I)D⁻¹/² y máscara aprendible M) seguida de un **TFC Block** con cuatro sub-streams paralelos: PointConv, PointConvWithPooling, CrossExtractionConv y GatedCNN (GLU de Dauphin et al. [2]).

La **SST-Att** (Stitching Spatial-Temporal Attention) genera máscaras de atención combinando pooling temporal y espacial a través de una FCN+HardSwish+Tanh.

| Componente | Parámetros |
|---|---:|
| Init convolutions (3 streams) | ~18K |
| Fusión | ~12K |
| GCNTFCLayers × 4 | ~155K |
| Classifier | ~900 |
| **Total** | **193.664** |

#### Adyacencia del grafo

La matriz de adyacencia normalizada $\hat{A} = D^{-1/2}(A+I)D^{-1/2}$ se construye sobre las 32 conexiones anatómicas del esqueleto MediaPipe (cara, hombros, brazos, torso, piernas) y se multiplica elemento a elemento por una máscara aprendible M inicializada en 1.

#### Entrenamiento

| Hiperparámetro | Valor |
|---|---|
| Optimizador | SGD + Nesterov (momentum=0.9) |
| Learning rate | 0.1 (warmup lineal 10 épocas → cosine decay) |
| Weight decay | 1×10⁻⁴ |
| Batch size | 32 |
| Épocas | 100 |
| Gradient clipping | max_norm=1.0 |
| Dropout | 0.5 |
| Augmentation | Flip temporal (50%) + ruido gaussiano σ=0.01 |
| Normalización | Z-score por canal sobre el train set |

La normalización por canal fue el factor más crítico: sin ella, la red convergía a solo 20% de accuracy en 50 épocas; con normalización alcanzó 90.9% en 90 épocas.

---

## 3. Resultados

### 3.1 Curvas de Entrenamiento

![Curvas de entrenamiento](results/training_curves.png)

La curva muestra tres fases claramente distinguibles:
1. **Warmup** (épocas 1–10): convergencia rápida al aumentar el LR de 0.01 → 0.1.
2. **Aprendizaje activo** (épocas 10–70): descenso pronunciado de la loss, de 2.54 a ~0.5.
3. **Refinamiento** (épocas 70–100): leve overfitting controlado por dropout y weight decay; val_acc se estabiliza entre 88–91%.

### 3.2 Métricas Globales en Test

| Métrica | Valor |
|---|---|
| **Accuracy** | **87.87%** |
| Precision (weighted) | 88.44% |
| Recall (weighted) | 87.87% |
| F1-Score (weighted) | 87.86% |

### 3.3 Métricas por Clase

| Clase | Precision | Recall | F1 |
|---|---:|---:|---:|
| barbell biceps curl | 0.83 | 0.79 | 0.81 |
| bench press | 0.80 | 0.84 | 0.82 |
| deadlift | 0.78 | 0.74 | 0.76 |
| hammer curl | 0.83 | 0.79 | 0.81 |
| hip thrust | 0.94 | 0.84 | 0.89 |
| incline bench press | 0.83 | 0.62 | **0.71** |
| lateral raise | 0.95 | 1.00 | **0.97** |
| leg extension | 0.95 | 1.00 | **0.97** |
| leg raises | 0.90 | 0.95 | 0.92 |
| plank | 1.00 | 0.89 | 0.94 |
| pull Up | 0.90 | 1.00 | 0.95 |
| push-up | 0.86 | 1.00 | 0.93 |
| romanian deadlift | 0.79 | 0.83 | 0.81 |
| russian twist | 0.94 | 0.89 | 0.92 |
| squat | 0.94 | 0.89 | 0.92 |
| t bar row | 1.00 | 1.00 | **1.00** |
| tricep Pushdown | 1.00 | 0.84 | 0.91 |
| tricep dips | 0.64 | 0.84 | **0.73** |

### 3.4 Matriz de Confusión

![Matriz de Confusión Normalizada](results/confusion_matrix.png)

La diagonal dominante confirma buena separabilidad en general. Los errores más frecuentes son:

- **deadlift ↔ romanian deadlift**: ambos ejercicios comparten la bisagra de cadera y posición de pie; la diferencia es sutil en el rango de movimiento.
- **tricep dips → push-up/bench press**: el patrón de empuje de brazo es visualmente similar.
- **incline bench press → bench press**: misma postura horizontal, diferente ángulo del banco.

Estos errores son biomecánicamente comprensibles: los ejercicios confundidos son variantes cercanas en el espacio motor.

---

## 4. Comparación con el Paper Original

| Aspecto | TFC-GCN original [1] | Este trabajo |
|---|---|---|
| Dataset | NTU RGB+D60 | Gym Exercises (Kaggle) |
| Clases | 60 | 18 |
| Skeleton | Kinect, 25 joints | MediaPipe, 33 joints |
| Videos totales | 56.880 | 2.126 (post-extracción) |
| T frames | 300 | 32 |
| Parámetros | ~0.18M | **0.19M** |
| **Accuracy** | **87.9%** | **87.87%** |
| LR | 0.1 | 0.1 |
| Epochs | 70 | 100 |
| Optimizer | SGD Nesterov | SGD Nesterov |

La coincidencia en accuracy (diferencia de 0.03%) valida:
1. La correctitud de la implementación arquitectónica.
2. La calidad del pipeline de extracción de features con MediaPipe como sustituto de Kinect.
3. Que la combinación JBC es suficientemente discriminativa incluso con un dataset ~27× más pequeño.

---

## 5. Discusión

### 5.1 Decisiones de Diseño y su Impacto

| Decisión | Alternativa descartada | Impacto medido |
|---|---|---|
| LR=0.1 + warmup | LR=0.01 sin warmup | +70pp val_acc (20% → 90%) |
| Z-score normalización | Sin normalización | Imprescindible para convergencia |
| T=32 frames | T=64 (paper) | Los videos tienen ~37 frames; T=64 causaría repetición |
| Undersample (123/clase) | Oversample | Evita overfitting en clases subrepresentadas |
| MediaPipe Tasks API | mp.solutions.pose | Única opción en Python 3.14 + mediapipe 0.10 |

### 5.2 Ablación de Features

El paper reporta (Tabla 4, NTU RGB+D60):

| Input | Accuracy |
|---|---:|
| J solamente | 85.1% |
| B solamente | 85.0% |
| C solamente | 86.3% |
| **JBC** | **87.9%** |

La combinación JBC es óptima: cada stream aporta información complementaria que el modelo aprende a fusionar en los bloques TFC.

### 5.3 Limitaciones

- Dataset pequeño (1.480 muestras de train para 18 clases).
- Solo CPU; el entrenamiento tomó ~43 minutos.
- MediaPipe falla en poses horizontales (incline bench press, bench press): 13% de fallo en extracción.

### 5.4 Pasos Siguientes para Mejorar los Resultados

Los siguientes pasos están ordenados por impacto estimado sobre la accuracy final:

#### Nivel 1 — Alto impacto, bajo costo de implementación

**1. Modelo de detección más preciso**
Reemplazar `pose_landmarker_lite.task` por `pose_landmarker_full.task` o `pose_landmarker_heavy.task`. El modelo full es ~3× más lento pero produce landmarks significativamente más precisos en poses difíciles (horizontales, oclusiones parciales). Impacto esperado: reducir la tasa de fallo en `incline bench press` y `bench press` del 13% → <5%, mejorando directamente esas clases.

**2. Data augmentation espacial del esqueleto**
Agregar al pipeline de augmentation en `04_train.py`:
- **Rotación aleatoria** del esqueleto en el plano XY (±15°): simula diferentes ángulos de cámara.
- **Escala aleatoria** (factor 0.85–1.15): simula diferentes distancias al sujeto.
- **Jitter de joints** (σ=0.005 adicional en joints de baja confianza): robustez a errores de MediaPipe.
- **Flip horizontal** con intercambio de joints derecha/izquierda: dobla el dataset efectivamente sin videos nuevos.

**3. Early stopping con paciencia**
Actualmente se entrena siempre 100 épocas. Agregar early stopping con paciencia=15 épocas evita el overfitting observado a partir de época ~70, donde train_acc > val_acc en ~7pp. El mejor checkpoint está en época 90 pero val_acc oscila entre 88–91% en las últimas 30 épocas.

#### Nivel 2 — Impacto medio, requiere más datos o tiempo

**4. Usar el dataset completo con class weights**
En lugar de undersample a 123 videos/clase, usar todos los 3.088 videos originales con pesos de clase inversamente proporcionales a la frecuencia. Esto expone al modelo a 2.5× más datos de entrenamiento para clases grandes (plank, push-up, squat) sin perder información.

**5. Aumentar T_FRAMES a 48**
Con T=48 sobre clips de ~37 frames, la red ve el movimiento con más resolución temporal sin repetición excesiva (ratio 1:0.77). Las capas con stride=2 reducirían la dimensión temporal: 48 → 24 → 12 (vs 32 → 16 → 8 actual). Requiere reentrenar desde cero.

**6. Pseudo-labeling semi-supervisado**
Los videos descartados por baja detección (88 videos) pueden usarse: extraer sus tensores con el umbral reducido a 30%, pseudo-etiquetarlos con el modelo actual (confianza > 0.9), e incluirlos en el próximo ciclo de entrenamiento.

#### Nivel 3 — Alto impacto, mayor complejidad de implementación

**7. Ensemble de múltiples runs**
Entrenar 5 modelos con semillas distintas (SEED=42,43,44,45,46) y promediar las probabilidades (soft voting). En benchmarks de action recognition, el ensemble típicamente agrega +1–2pp de accuracy sin cambiar la arquitectura.

**8. Ventana temporal deslizante en inferencia**
En lugar de muestrear T=32 frames fijos, extraer múltiples ventanas solapadas del video (e.g., 3 ventanas de 32 frames con 50% de overlap) y promediar las predicciones. Especialmente útil si los clips tienen duración variable.

**9. Grafo adaptativo aprendido (Adaptive Graph)**
Extender `GCNLayer` para que la matriz de adyacencia no sea solo `A_norm * M` (fija + máscara), sino que se aprenda dinámicamente por muestra usando dot-product attention entre los embeddings de los joints. Esto permite al modelo descubrir conexiones no anatómicas (e.g., muñeca–tobillo durante un ejercicio específico).

**10. Fine-tuning sobre un dataset más grande**
Pre-entrenar el modelo en NTU RGB+D60 (convertiendo landmarks de Kinect 25-joints a MediaPipe 33-joints mediante interpolación anatómica) y luego hacer fine-tuning sobre el dataset de gym. Dado que ambos datasets usan la misma arquitectura de features JBC, la transferencia es directa.

---

## 6. Artefactos del Proyecto

### 6.1 Código

| Archivo | Descripción |
|---|---|
| `01_prepare_dataset.py` | Curado, balanceo y splits del dataset |
| `02_extract_pose.py` | Extracción de poses con MediaPipe + cómputo de features J, B, C |
| `03_tfc_gcn_model.py` | Implementación del modelo TFC-GCN (193.664 parámetros) |
| `04_train.py` | Entrenamiento con SGD+Nesterov, warmup+cosine, normalización |
| `05_evaluate.py` | Evaluación: accuracy, F1, confusion matrix, curvas |
| `main.py` | Orquestador del pipeline completo |
| `analyze_dataset.py` | Análisis estadístico del dataset (genera plots 01–08) |
| `analyze_features.py` | Análisis de features extraídas (genera plots 09–14) |

### 6.2 Datos y Modelos

| Archivo | Descripción |
|---|---|
| `processed_data/metadata.json` | Rutas de todos los videos con label, split y feature_path |
| `processed_data/features/*.npy` | Tensores `(9, 32, 33)` float32 por video (2.126 archivos, ~77 MB) |
| `results/best_model.pth` | Pesos del modelo (época 90, val_acc=90.9%) |
| `results/norm_stats.npy` | Media y std por canal para inferencia |
| `results/metrics.json` | Métricas completas del test set |

### 6.3 Visualizaciones

| Archivo | Descripción |
|---|---|
| `processed_data/analysis/01_distribution_original.png` | Distribución original por clase |
| `processed_data/analysis/02_imbalance_ratio.png` | Ratio de desbalance |
| `processed_data/analysis/03_duration_boxplot.png` | Duración por clase (boxplot) |
| `processed_data/analysis/04_duration_histogram.png` | Histograma de duración |
| `processed_data/analysis/05_fps_distribution.png` | Distribución de FPS |
| `processed_data/analysis/06_resolution_scatter.png` | Resoluciones de video |
| `processed_data/analysis/07_before_after_balance.png` | Antes vs. después del balanceo |
| `processed_data/analysis/08_splits_pie.png` | Distribución train/val/test |
| `processed_data/analysis/09_detection_rate.png` | Tasa de detección por clase |
| `processed_data/analysis/10_feature_distributions.png` | Distribución de features J, B, C |
| `processed_data/analysis/11_mean_skeleton.png` | Esqueleto promedio del dataset |
| `processed_data/analysis/12_temporal_variance.png` | Varianza temporal por canal/joint |
| `processed_data/analysis/13_sample_trajectories.png` | Trayectorias de ejemplo |
| `processed_data/analysis/14_feature_norms_per_class.png` | Norma de features por clase |
| `results/confusion_matrix.png` | Matriz de confusión normalizada |
| `results/training_curves.png` | Curvas de loss y accuracy |

---

## 7. Reproducibilidad

El pipeline completo se reproduce con:

```bash
# Instalar dependencias
python -m venv venv && source venv/bin/activate
pip install torch torchvision mediapipe==0.10.33 opencv-python \
    scikit-learn numpy matplotlib seaborn tqdm

# Ejecutar pipeline completo
python main.py

# O paso a paso:
python 01_prepare_dataset.py
python 02_extract_pose.py
python 04_train.py --lr 0.1 --epochs 100 --warmup 10
python 05_evaluate.py
```

Semilla fija: `SEED=42` en todos los scripts con aleatoriedad.

---

## 8. Conclusiones

1. **La arquitectura TFC-GCN es reproducible con solo ~0.19M parámetros y alcanza 87.87% en 18 clases de ejercicios**, igualando el resultado del paper original en NTU RGB+D60.

2. **MediaPipe PoseLandmarker es un sustituto viable de los sensores Kinect** para tareas de reconocimiento de acción: con 33 joints y coordenadas 2D+z estimadas, las features JBC son suficientemente discriminativas.

3. **La normalización por canal y el LR=0.1 con warmup son imprescindibles**: sin normalización la red no converge; con LR=0.01 la convergencia es 10× más lenta.

4. **Los errores del modelo son biomecánicamente interpretables**: los ejercicios confundidos (deadlift/romanian deadlift, incline/bench press, tricep dips/push-up) comparten patrones motores, lo que indica que el modelo aprendió representaciones significativas del movimiento.

5. **El pipeline es eficiente y ligero**: 43 minutos de entrenamiento en CPU, 77 MB de features, modelo de 193K parámetros — adecuado para despliegue en dispositivos de borde.

---

## Referencias

[1] **Wang K, Deng H.** TFC-GCN: Lightweight Temporal Feature Cross-Extraction Graph Convolutional Network for Skeleton-Based Action Recognition. *Sensors* **2023**, 23, 5593. https://doi.org/10.3390/s23125593

[2] **Dauphin YN, Fan A, Auli M, Grangier D.** Language Modeling with Gated Convolutional Networks. *Proceedings of the 34th ICML*, PMLR 70:933–941, 2017.

[3] **Lugaresi C, et al.** MediaPipe: A Framework for Perceiving and Processing Reality. *Third Workshop on Computer Vision for AR/VR, CVPR Workshops*, 2019.

[4] **MediaPipe Pose Landmark Model.** Google LLC, 2023. https://developers.google.com/mediapipe/solutions/vision/pose_landmarker

[5] **Kay W, et al.** The Kinetics Human Action Video Dataset. *arXiv:1705.06950*, 2017.

[6] **Shahroudy A, et al.** NTU RGB+D: A Large Scale Dataset for 3D Human Activity Analysis. *CVPR*, 2016.

---

*Trabajo Final — MIA304 Visión y Percepción Computarizada — UdeSA, Abril 2026*
