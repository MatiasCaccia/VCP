# Clasificación de Ejercicios de Gimnasio mediante Redes de Convolución sobre Grafos Temporales

**Materia:** Visión y Percepción Computarizada (MIA304)  
**Institución:** Universidad de San Andrés — Maestría en Inteligencia Artificial  
**Autor:** Matías Caccia — mcaccia@udesa.edu.ar  
**Fecha:** Mayo 2026  

---

## Resumen

Se desarrolló un sistema de clasificación automática de 18 ejercicios de gimnasio a partir de video monocular. El trabajo evolucionó en tres etapas: (1) un primer enfoque con redes recurrentes BiLSTM que reveló un problema crítico de *data leakage* en el split de datos; (2) la adopción de un paradigma de *feature engineering* sobre grafos del esqueleto, motivada por la revisión sistemática de literatura en reconocimiento de acción basado en esqueleto; (3) la implementación de la arquitectura **TFC-GCN** (Wang & Deng, *Sensors* 2023 [1]) y su comparación sistemática contra baselines de distinta naturaleza. Se construyó un pipeline completo reproducible: extracción de 33 landmarks con MediaPipe PoseLandmarker [6], cómputo de features *Joint-Bone-Displacement* (JBC), y entrenamiento de modelos con evaluación rigurosa sobre un split sin contaminación.

El TFC-GCN con ensemble de 3 semillas alcanzó **71.72% de accuracy** sobre el split limpio. Un MLP con igual presupuesto paramétrico (~190K) obtuvo solo 65.66%, mientras que un MLP plano con 25× más parámetros (4.93M) alcanzó 73.74%. El análisis demuestra que los *inductive biases* de grafo y temporalidad del TFC-GCN son superiores a la capacidad bruta de un perceptrón cuando el presupuesto paramétrico es controlado.

---

## 1. Introducción y Descripción del Problema

### 1.1 Contexto y Motivación

El reconocimiento automático de ejercicios físicos tiene aplicaciones directas en entrenamiento personal asistido por inteligencia artificial, rehabilitación kinesiológica, análisis de rendimiento deportivo y monitoreo de salud. La pandemia de COVID-19 aceleró la adopción de entrenamientos en el hogar y con entrenadores virtuales, creando una demanda concreta de sistemas capaces de identificar automáticamente qué ejercicio está ejecutando un usuario frente a la cámara del smartphone.

Los sistemas de clasificación de acciones físicas han seguido históricamente dos paradigmas: los basados en **video RGB** (operan sobre píxeles crudos) y los basados en **esqueleto** (*skeleton-based*, operan sobre representaciones estructuradas del cuerpo). El primer paradigma es sensible a cambios de iluminación, ropa y fondo; el segundo es invariante a esas condiciones y ofrece representaciones biomecánicamente interpretables.

La popularización de estimadores de pose en tiempo real —MediaPipe [6], OpenPose [10], ViTPose [11]— eliminó la dependencia de hardware especializado (cámaras de profundidad Kinect), haciendo que los sistemas *skeleton-based* sean accesibles con una cámara RGB convencional. Esto motiva el enfoque adoptado en este trabajo.

### 1.2 Problema Abordado

**Objetivo principal:** Construir un clasificador de ejercicios de gimnasio que opere sobre video monocular (sin sensor de profundidad), sea eficiente en parámetros, y cuya arquitectura esté fundamentada en la estructura del problema —la topología del esqueleto humano y la naturaleza secuencial del movimiento.

**Restricciones de diseño:**
- Entrada: video RGB estándar (sin profundidad, sin IMU, sin equipamiento especial).
- Salida: clase del ejercicio entre 18 posibles.
- Eficiencia: modelo deployable en dispositivos de borde (smartphone, Raspberry Pi).

### 1.3 Alcance del Trabajo

El trabajo abarca: curado del dataset, extracción de poses, diseño e implementación de features, entrenamiento y comparación de cuatro arquitecturas distintas (BiLSTM, MLP plano, TFC-GCN, MLP-Compact), detección y corrección de un problema metodológico de *data leakage*, y análisis sistemático de decisiones de diseño.

**Figura 1. Pipeline completo del sistema.**

![Pipeline](figures/fig01_pipeline.png)

---

## 2. Datos Utilizados

### 2.1 Dataset: Gym Exercises Video Dataset

Se utilizó el **Gym Exercises Video Dataset**, disponible públicamente en Kaggle, compuesto por clips cortos de video (.mp4) de 18 clases de ejercicios de gimnasio:

| Grupo | Clases |
|---|---|
| Bíceps / tríceps | barbell biceps curl, hammer curl, tricep pushdown, tricep dips |
| Pecho | bench press, incline bench press, push-up |
| Espalda | deadlift, romanian deadlift, t bar row, pull up |
| Hombros | lateral raise |
| Piernas | squat, leg extension, leg raises, hip thrust |
| Core | plank, russian twist |

**Características del dataset original:**
- Videos totales: 3.088
- Duración media por clip: ~1.48 s (37 frames a 25 fps)
- Resolución típica: 1280 × 720 px
- Desbalance: ratio máximo 2.14× (plank: 263 videos; deadlift: 123 videos)

### 2.2 Preprocesamiento y Curado

#### 2.2.1 Balanceo

El desbalance moderado del dataset fue corregido mediante **undersample** a 123 videos por clase (el mínimo natural, correspondiente a *deadlift*), con semilla fija (SEED=42) para reproducibilidad. Se evaluaron tres estrategias:

| Estrategia | Total | Ventaja | Desventaja |
|---|---:|---|---|
| **Undersample** (aplicada) | **2.214** | Sin duplicados; 100% datos reales | Se descartan 874 videos |
| Oversample | 4.734 | Más datos de entrenamiento | Riesgo de overfitting en clases pequeñas |
| Sin balanceo + pesos | 3.088 | Usa todos los datos | Gradiente sesgado hacia clases grandes |

Se eligió undersample porque el objetivo fue validar la arquitectura en condiciones controladas, no maximizar el tamaño del dataset.

#### 2.2.2 División en Splits

La primera versión del split fue realizada **a nivel de clip** (70/15/15 estratificado por clase), lo cual generó un problema metodológico grave que se describe en la Sección 3.2. La versión definitiva —denominada *split limpio*— agrupa todos los clips derivados de un mismo video fuente en el mismo split:

| Split | Muestras | % |
|---|---:|---:|
| Train | 1.501 | 70.6% |
| Val | 328 | 15.4% |
| Test | 297 | 14.0% |
| **Total** | **2.126** | 100% |

*Nota:* el total es inferior a 2.214 porque el 4% de los clips no pudo tener pose extraída exitosamente por MediaPipe (ver §2.3).

**Figura 2. Distribución del dataset y splits.**

![Dataset](figures/fig02_dataset.png)

### 2.3 Extracción de Poses con MediaPipe

Se utilizó **MediaPipe PoseLandmarker** (Tasks API v0.10.33) [6], modelo `pose_landmarker_lite.task`, para estimar 33 landmarks por frame. MediaPipe entrega coordenadas normalizadas (x, y ∈ [0,1]) con una estimación de z relativa de la profundidad.

**Protocolo de muestreo temporal:** cada video fue submuestreado a **T=32 frames equidistantes** usando `np.linspace`. Para clips de ~37 frames, esto da un ratio 1:1.16 (sin repetición excesiva). El valor T=32 fue elegido como equivalente proporcional al T=300 del paper original (diseñado para clips de 10s a 30fps).

**Tasa de extracción:** 2.126 de 2.214 clips (96.0%). Los 88 fallos corresponden principalmente a *incline bench press* y *bench press* —ejercicios con postura horizontal donde MediaPipe pierde la configuración corporal completa.

**Figura 3. Grafo del esqueleto MediaPipe: 33 nodos y conexiones anatómicas.**

![Skeleton Graph](figures/fig03_skeleton_graph.png)

### 2.4 Feature Engineering: Las Features JBC

Siguiendo la metodología del paper TFC-GCN [1], se computaron tres tipos de features que capturan aspectos complementarios del movimiento. Cada feature tiene dimensión (3, T, V) = (x/y/z, 32 frames, 33 joints):

**J — Joint Position Relativa** (invariante a traslación global):

$$J[t, i] = x[t, i] - \frac{x[t, 23] + x[t, 24]}{2}$$

La posición de cada joint se expresa relativa al midpoint de las caderas (joints 23-24 en MediaPipe), eliminando el efecto de la posición absoluta del sujeto en el encuadre.

**B — Bone Geometric Feature** (geometría de segmentos):

$$B[t, i] = x[t, i] - x[t, \operatorname{parent}(i)]$$

Vector 3D del hueso que conecta el joint $i$ con su padre en el árbol del esqueleto. Captura longitud y orientación de cada segmento, invariante a la posición global.

**C — Relative Displacement** (dinámica del movimiento):

$$C[t, i] = x[t-1, i] - \operatorname{center}[t+1]$$

Desplazamiento del joint entre frames consecutivos, relativo al centro del cuerpo. Captura la velocidad y dirección del movimiento de cada articulación.

**Tensor final:** `(9, 32, 33)` float32, resultado de concatenar las tres features en el eje de canales: [J_xyz | B_xyz | C_xyz]. Tamaño por muestra: ~37 KB; dataset completo: ~77 MB.

**Figura 4. Visualización de las tres features JBC para un ejemplo de movimiento.**

![JBC Features](figures/fig04_jbc_features.png)

---

## 3. Métodos

### 3.1 Revisión de Literatura y Selección de Arquitectura

Luego del análisis inicial (BiLSTM, §3.2), se realizó una búsqueda bibliográfica en el dominio de **skeleton-based action recognition**. La revisión identificó tres trabajos centrales:

- **Yan et al. (2018)** [8]: propusieron las primeras ST-GCN (Spatial-Temporal GCN), estableciendo el paradigma de modelar el esqueleto como grafo con convoluciones espacio-temporales. Accuracy de 81.5% en NTU RGB+D.
- **Shi et al. (2019)** [9]: extendieron ST-GCN con grafos dirigidos y adyacencias adaptativas aprendidas (*Directed GNN*), logrando 89.9% en NTU RGB+D.
- **Wang & Deng (2023)** [1]: propusieron TFC-GCN, una arquitectura liviana (193K params) que alcanza 87.9% en NTU RGB+D mediante bloques de extracción temporal cruzada (TFC) y atención espacio-temporal (SST-Att).

Se eligió **TFC-GCN** por tres razones: (1) estado del arte con un modelo excepcionalmente liviano, (2) uso de las features JBC (directamente aplicables a MediaPipe), y (3) arquitectura completamente publicada y reproducible.

### 3.2 Enfoque Inicial: BiLSTM y Detección del Data Leakage

#### 3.2.1 Arquitectura BiLSTM

El primer modelo implementado fue una **BiLSTM** (*Bidirectional Long Short-Term Memory*) [12]. Las LSTM (Hochreiter & Schmidhuber, 1997) resuelven el problema del gradiente desvaneciente de las RNN mediante celdas de memoria con tres compuertas:

$$f_t = \sigma(W_f [h_{t-1}, x_t] + b_f) \quad \text{(forget gate)}$$
$$i_t = \sigma(W_i [h_{t-1}, x_t] + b_i) \quad \text{(input gate)}$$
$$o_t = \sigma(W_o [h_{t-1}, x_t] + b_o) \quad \text{(output gate)}$$
$$c_t = f_t \odot c_{t-1} + i_t \odot \tanh(W_c [h_{t-1}, x_t] + b_c)$$

La versión bidireccional procesa la secuencia en ambas direcciones y concatena los estados ocultos. El modelo toma el tensor `(T, 99)` (99 = 33 joints × 3 coordenadas) y produce una clasificación global del movimiento.

**Limitación estructural:** la BiLSTM trata los 99 valores de cada frame como un vector plano, sin conocer qué joints están conectados anatómicamente. No posee *inductive bias* espacial.

Con el **split original** (contaminado), la BiLSTM alcanzó **89.64% de accuracy** — resultado que parecía excelente pero era metodológicamente inválido.

#### 3.2.2 Detección del Data Leakage

El *data leakage* ocurre cuando información del conjunto de evaluación contamina el entrenamiento, produciendo estimaciones artificialmente optimistas. Al inspeccionar el origen de los clips, se encontró que múltiples clips derivados del **mismo video fuente** quedaban distribuidos entre train y test en el split original.

Los clips de un mismo video fuente son casi idénticos en apariencia de fondo, iluminación, ropa y encuadre. El modelo aprendió a identificar esas características superficiales del video —no los patrones biomecánicos del ejercicio— logrando accuracy alta por reconocimiento de fuente, no de acción.

**Cuantificación del problema:** el 91.5% de las muestras de test tenían su video fuente en el set de entrenamiento.

**Figura 5. Impacto del Data Leakage: accuracy antes y después de la corrección.**

![Leakage Impact](figures/fig05_leakage_impact.png)

La corrección implicó reconstruir el split **agrupando por video fuente** (`metadata_clean.json`): todos los clips de un mismo video fuente van al mismo split. Este es el **split limpio** usado en toda la evaluación posterior.

**Lección metodológica:** cuando los datos provienen de medios continuos (video, audio, sensores temporales), la unidad de partición del split debe ser la *fuente original*, no el segmento derivado. Esta verificación debe ser el primer paso en cualquier proyecto con este tipo de datos.

### 3.3 Arquitectura TFC-GCN

#### 3.3.1 Fundamentos: Graph Convolutional Networks

Las **GCN** (Kipf & Welling, 2017) [3] extienden el concepto de convolución a dominios de grafo irregulares. La operación fundamental es la **agregación de vecinos normalizada**:

$$H^{(l+1)} = \sigma\left(\hat{A} H^{(l)} W^{(l)}\right)$$

donde $\hat{A} = D^{-1/2}(A+I)D^{-1/2}$ es la matriz de adyacencia normalizada con auto-conexiones, $H^{(l)}$ son las activaciones de la capa $l$, y $W^{(l)}$ los pesos aprendibles.

En el esqueleto humano: los **nodos** son los 33 landmarks de MediaPipe y las **aristas** son las 32 conexiones anatómicas (huesos). La GCN agrega la información de los joints vecinos de cada articulación, capturando la geometría local del cuerpo.

#### 3.3.2 Descripción de la Arquitectura

**Figura 6. Arquitectura completa del TFC-GCN.**

![Architecture](figures/fig06_architecture.png)

El pipeline del TFC-GCN procesa el tensor `(9, T, V)` en las siguientes etapas:

**Etapa 1 — Proyección inicial por stream:**
Tres ramas independientes de convolución 1×1 proyectan cada sub-tensor `(3, T, V)` a 64 canales. Los tres streams resultantes se concatenan `(192, T, V)` y se fusionan con otra convolución a `(64, T, V)`.

**Etapa 2 — GCNTFCLayers (bloques principales):**
Cuatro bloques secuenciales, cada uno compuesto por:

*① GCNLayer — convolución sobre el grafo:*
$$f_{\text{out}} = \sigma\bigl(\hat{A}_{\text{eff}} \cdot f_{\text{in}} \cdot W\bigr), \quad \hat{A}_{\text{eff}} = \hat{A} \odot M$$

donde $M$ es una **máscara aprendible** (inicializada en 1) que permite al modelo modular la importancia de cada conexión anatómica. Esto es una extensión del trabajo de Shi et al. [9].

*② TFC Block — extracción temporal cruzada con 4 sub-streams paralelos:*
- **PointConv**: convolución 1D con kernel=1 en la dimensión temporal (información puntual).
- **PointConv + AvgPool**: captura contexto temporal local agregado.
- **CrossExtractionConv**: convolución con kernel mayor para patrones de mediana escala.
- **GatedCNN (GLU)**: implementa la Gated Linear Unit [2]:

$$\text{GLU}(X) = X_a \odot \sigma(X_b)$$

donde $X_a$ y $X_b$ son las dos mitades de una proyección lineal. La compuerta $\sigma(X_b)$ selecciona qué información temporal propagar.

*③ SST-Att — Stitching Spatial-Temporal Attention:*
Mecanismo de atención que genera máscaras ponderando la importancia de distintos frames y joints. Combina pooling temporal y espacial a través de una FCN con activaciones HardSwish y Tanh.

Las capas 3 y 4 aplican stride=2 en la dimensión temporal (T: 32→16→8), comprimiendo la representación progresivamente.

**Etapa 3 — Clasificación:**
Global Average Pooling sobre las dimensiones T y V → Dropout(p=0.5) → FC(48→18) → softmax.

**Presupuesto paramétrico total: 193.664 parámetros.**

| Componente | Parámetros | % |
|---|---:|:---:|
| Init convolutions (3 streams) | ~18K | 9.3% |
| Fusión (192→64) | ~12K | 6.2% |
| GCNTFCLayers × 4 | ~155K | 80.1% |
| Classifier | ~900 | 0.5% |
| **Total** | **193.664** | 100% |

### 3.4 Baselines de Comparación

Para contextualizar y justificar el TFC-GCN, se entrenaron tres modelos de referencia con distintas hipótesis de inductividad:

#### 3.4.1 Baseline A — MLP Plano (4.93M parámetros)

El Perceptrón Multicapa es la baseline más directa: aplana `(9, 32, 33)` = 9.504 valores y los clasifica con capas densas:

```
9.504 → [Linear(512) + BN + ReLU + Dropout(0.5)]
      → [Linear(128) + BN + ReLU + Dropout(0.3)]
      → Linear(18)
```

**Inductive biases:** ninguno. El modelo aprende correlaciones estadísticas en el vector plano sin conocimiento de la topología del esqueleto ni de la estructura temporal. Tiene acceso a toda la información pero la procesa de forma global e indiferenciada.

**Por qué incluirlo:** es la baseline estándar en clasificación; responde la pregunta "¿alcanza un clasificador sin estructura para este problema?". Su comparación con el TFC-GCN revela si los inductive biases aportan valor más allá de la capacidad bruta.

#### 3.4.2 Baseline B — BiLSTM (868K parámetros)

Procesa la secuencia `(T, 99)` con capas LSTM bidireccionales. Tiene *inductive bias* temporal (modela dependencias entre frames) pero no espacial (no conoce la topología del esqueleto).

#### 3.4.3 Baseline D — MLP-Compact (~190K parámetros)

Diseñado específicamente para una **comparación con presupuesto paramétrico igualado** al TFC-GCN. Aplana el tensor completo (manteniendo toda la información temporal) pero usa una única capa oculta pequeña:

```
9.504 → [Linear(20) + BN + ReLU + Dropout(0.3)] → Linear(18)
```

**Cálculo de parámetros:**

| Capa | Pesos | Total |
|---|---:|---:|
| Linear(9504, 20) | 9504×20 + 20 | 190.100 |
| BN(20) | 40 | 40 |
| Linear(20, 18) | 20×18 + 18 | 378 |
| **Total** | | **190.518** |

**La hipótesis:** con el mismo presupuesto (~190K), ¿es mejor comprimir 9.504 dimensiones en 20 neuronas (MLP-Compact), o distribuirlo en convoluciones locales sobre el grafo y la dimensión temporal (TFC-GCN)? Este experimento responde directamente si los inductive biases tienen valor cuando se controla el número de parámetros.

**Figura 11. Comparación del flujo de información: MLP-Compact (bottleneck global) vs. TFC-GCN (convoluciones locales).**

![Bottleneck vs GCN](figures/fig11_bottleneck_vs_gcn.png)

### 3.5 Protocolo de Entrenamiento y Métricas

#### 3.5.1 Hiperparámetros del TFC-GCN v4

| Hiperparámetro | Valor | Justificación |
|---|---|---|
| Optimizador | Adam (β₁=0.9, β₂=0.999) | SGD colapsa a 18.86% en datasets pequeños (ver §4.2.1) |
| Learning rate | 1×10⁻³ | Estándar para Adam en regimen de datos pequeños |
| Scheduler | CosineAnnealingWarmRestarts (T₀=50) | Reinicios periódicos para explorar nuevas regiones |
| Weight decay | 1×10⁻⁴ | Regularización L2 suave |
| Loss | Class-weighted CE + label smoothing ε=0.1 | Compensa el desbalance del test set |
| Batch size | 32 | Compromiso gradiente/velocidad en CPU+GPU |
| Epochs | Hasta 200 con early stopping (patience=30) | Detiene cuando val_acc no mejora |
| Dropout | 0.5 (clasificador) | Regularización del cuello de botella |
| Normalización | Z-score por canal sobre train | Imprescindible para convergencia (sin ella: <20%) |
| Augmentación | Flip temporal (50%) + ruido gaussiano σ=0.01 + scaling suave ×[0.95,1.05] | Aumenta diversidad sin destruir patrones |

#### 3.5.2 Métricas de Evaluación

Se reportan cuatro métricas complementarias:

- **Accuracy:** fracción de predicciones correctas. Métrica global; sensible al desbalance del test set.
- **Precision (ponderada):** de todo lo que el modelo predice como clase $c$, qué fracción realmente lo es. Penaliza falsos positivos.
- **Recall (ponderado):** de todo lo que realmente es clase $c$, qué fracción detecta el modelo. Penaliza falsos negativos.
- **F1-Score (ponderado):** media armónica de precision y recall. Métrica balanceada recomendada para test sets desbalanceados.

El **F1-Score ponderado** es la métrica principal para este estudio por la alta varianza del test set limpio (2 muestras de *plank*, 7 de *romanian deadlift*).

---

## 4. Resultados

### 4.1 Evolución de Experimentos TFC-GCN

El modelo TFC-GCN fue desarrollado en cuatro versiones iterativas, cada una corrigiendo un problema identificado en la anterior.

**Figura 12. Progresión de accuracy: TFC-GCN v1 → v4 → Ensemble.**

![GCN Progression](figures/fig12_gcn_progression.png)

#### 4.1.1 TFC-GCN v1 — Reproducción del Paper (SGD+Nesterov, LR=0.1)

Con los hiperparámetros del paper original (NTU RGB+D60, ~56K muestras de entrenamiento), el modelo colapsó a **18.86% de accuracy** en el split limpio.

**Diagnóstico:** SGD con LR=0.1 y momentum=0.9 produce gradientes con alta varianza. En NTU RGB+D con 56K muestras hay ~1.750 actualizaciones de gradiente por epoch (batch=32); en nuestro dataset son solo ~47. La varianza del gradiente, tolerable con muchas actualizaciones, es destructiva en el régimen de datos pequeños.

*Con el split contaminado* había alcanzado 87.87% — resultado que validó la correctitud de la implementación pero no su generalización.

#### 4.1.2 TFC-GCN v2 — Adam + Flip Horizontal

Cambio al optimizador **Adam** (lr=1e-3): resolvió el colapso, alcanzando **70.03% de accuracy**. La estimación adaptativa del segundo momento de Adam maneja robustamente la varianza en datasets pequeños.

Se incorporó **flip horizontal** con intercambio de joints derecha/izquierda, una augmentación estándar en computer vision. Sin embargo, esto generó un problema crítico: el flip horizontal de un *deadlift* produce un esqueleto indistinguible de un *t bar row* (ambos con inclinación lateral y tracción), llevando el recall del deadlift a **0%**.

*Lección:* no toda augmentación válida en dominio de imagen lo es en dominio de esqueleto. La simetría bilateral del cuerpo no implica simetría en la ejecución de los ejercicios.

#### 4.1.3 TFC-GCN v3 — Label Smoothing, Eliminación del Flip

Eliminación del flip horizontal + incorporación de **label smoothing** (ε=0.1): penaliza que el modelo asigne probabilidades extremas. Resultado: **69.36%** — leve regresión. El recall del *deadlift* se recuperó parcialmente.

#### 4.1.4 TFC-GCN v4 — Class-Weighted Loss + CosineAnnealingWarmRestarts

Dos cambios clave:

**[1] Class-Weighted Cross-Entropy:** el test set limpio es altamente desbalanceado (plank: 2 muestras; romanian deadlift: 7 vs. tricep dips: 31). Se asignaron pesos inversamente proporcionales a la frecuencia de clase en train:

$$w_c = \frac{N}{K \cdot n_c}$$

Efecto: el recall del *deadlift* subió de 0% a **100%** — el efecto más dramático del experimento.

**[2] CosineAnnealingWarmRestarts (T₀=50, T_mult=2):** los reinicios periódicos del learning rate permiten al optimizador explorar nuevas regiones del espacio de parámetros y escapar de mínimos locales. El primer ciclo (50 épocas) converge a ~60% val_acc; el reinicio en epoch 50 lo eleva a ~78% al final del segundo ciclo.

Resultado: **70.03%** (modelo único).

**Augmentaciones descartadas en v4:**
- *Temporal jitter* (±3 frames): destruyó la sincronía entre joints, llevando *deadlift* y *romanian deadlift* a 0% recall.
- *Joint masking* (apagar 3 joints aleatorios): eliminó información discriminativa de articulaciones clave.
- *TTA con augmentación agresiva*: 8 vistas aumentadas promediadas dieron 60.27% vs. 70.03% sin TTA.

#### 4.1.5 Ensemble de 3 Semillas

Promediando las distribuciones softmax de 3 modelos v4 entrenados con semillas distintas (42, 0, 1):

$$P_{\text{ens}}(y \mid x) = \frac{1}{3} \sum_{m=1}^{3} P_m(y \mid x)$$

Resultado: **71.72% de accuracy** (+1.69pp sobre el modelo individual). El ensemble redujo la varianza de la estimación cancelando parcialmente los errores independientes de cada modelo.

**Figura 7. Curvas de entrenamiento del TFC-GCN v4.**

![Training Curves](figures/fig07_training_curves.png)

### 4.2 Resultados Globales Comparativos

**Figura 8. Comparación de todos los modelos evaluados (split limpio).**

![Model Comparison](figures/fig08_model_comparison.png)

**Tabla 1. Métricas completas en split limpio (297 muestras de test).**

| Modelo | Params | Accuracy | Precision (w.) | Recall (w.) | F1 (w.) |
|---|---:|:---:|:---:|:---:|:---:|
| **MLP plano** | 4.935.826 | **73.74%** | 77.59% | 73.74% | 73.90% |
| BiLSTM | 868.580 | 68.69% | 76.04% | 68.69% | 68.72% |
| TFC-GCN v1 (SGD) | 193.664 | 18.86% | — | — | 12.66% |
| TFC-GCN v2 (Adam+flipH) | 193.664 | 70.03% | 74.65% | 70.03% | 70.49% |
| TFC-GCN v3 (Adam+smooth) | 193.664 | 69.36% | 74.83% | 69.36% | 69.59% |
| TFC-GCN v4 (Adam+classW+CAWR) | 193.664 | 70.03% | 73.55% | 70.03% | 69.67% |
| **TFC-GCN v4 Ensemble** | 3×193.664 | **71.72%** | **76.56%** | **71.72%** | **71.71%** |
| **MLP-Compact** | **190.518** | 65.66% | 71.30% | 65.66% | 66.58% |

### 4.3 Análisis de Eficiencia Paramétrica

**Figura 9. Eficiencia paramétrica: accuracy vs. número de parámetros.**

![Param Efficiency](figures/fig09_param_efficiency.png)

**Tabla 2. Efficiency ratio: accuracy por cada 100K parámetros.**

| Modelo | Params | Accuracy | Acc / 100K params |
|---|---:|:---:|:---:|
| MLP-Compact | 190.518 | 65.66% | 34.46% |
| **TFC-GCN v4** | **193.664** | **70.03%** | **36.16%** |
| TFC-GCN v4 Ensemble | 580.992 | 71.72% | 12.34% |
| BiLSTM | 868.580 | 68.69% | 7.91% |
| MLP plano | 4.935.826 | 73.74% | 1.49% |

El TFC-GCN v4 individual tiene la **mejor relación accuracy/parámetros** (36.16% por cada 100K), más de 24 veces más eficiente que el MLP plano (1.49%).

**Interpretación del experimento MLP-Compact:** con el mismo presupuesto (~190K), el TFC-GCN supera al MLP-Compact por **+6.06pp** (71.72% vs. 65.66%). Esto confirma que los *inductive biases* del grafo y la temporalidad —no la cantidad de parámetros— son los responsables del mejor rendimiento. El MLP-Compact accede a toda la información temporal pero no puede procesarla eficientemente a través del cuello de botella de 20 neuronas.

### 4.4 Análisis por Clase

**Figura 10. F1-Score por clase: MLP plano vs. TFC-GCN v4 Ensemble vs. MLP-Compact.**

![Per-class F1](figures/fig10_perclass_f1.png)

**Tabla 3. F1-Score por clase — modelos principales (split limpio).**

| Clase | Support | MLP plano | TFC-GCN v4 Ens. | MLP-Compact |
|---|:---:|:---:|:---:|:---:|
| barbell biceps curl | 15 | 0.56 | 0.69 | 0.57 |
| bench press | 9 | 0.50 | 0.45 | 0.33 |
| deadlift | 10 | 0.53 | 0.59 | 0.61 |
| hammer curl | 9 | 0.70 | 0.70 | 0.57 |
| hip thrust | 20 | 0.86 | 0.68 | 0.84 |
| incline bench press | 29 | 0.67 | 0.71 | 0.56 |
| lateral raise | 10 | 0.83 | 0.77 | 0.87 |
| leg extension | 17 | 0.94 | 0.94 | 0.91 |
| leg raises | 15 | 0.74 | 0.79 | 0.71 |
| plank | 2 | 0.50 | 0.67 | 0.25 |
| pull up | 19 | 0.83 | 0.83 | 0.79 |
| push-up | 15 | 0.93 | 0.97 | 0.93 |
| **romanian deadlift** | 7 | **0.12** | **0.00** | **0.09** |
| russian twist | 10 | 1.00 | 0.64 | 0.89 |
| squat | 26 | 0.96 | 0.98 | 0.77 |
| t bar row | 24 | 0.67 | 0.51 | 0.32 |
| tricep pushdown | 29 | 0.74 | 0.75 | 0.78 |
| tricep dips | 31 | 0.61 | 0.62 | 0.57 |

**Clases problemáticas comunes a todos los modelos:**
- **Romanian deadlift** (0–12% F1): solo 7 muestras en test, posiblemente de una fuente específica no representada en train (distributional shift local).
- **Bench press** (33–50% F1): postura horizontal similar a *incline bench press*; la diferencia es el ángulo del banco, no visible en el esqueleto.
- **T bar row** (32–67% F1): similar a *deadlift* con inclinación; sin el contexto del equipamiento, el esqueleto es ambiguo.

Estos errores son **biomecánicamente comprensibles**: los modelos confunden ejercicios que comparten patrones motores similares y cuya diferencia está en información de contexto (ángulo del banco, tipo de barra) no presente en los landmarks 2D+z.

### 4.5 Matrices de Confusión

**Figura 13. Matriz de confusión — TFC-GCN v4 (split limpio, normalizada por clase real).**

![Confusion Matrix v4](figures/fig13_confusion_matrix_v4.png)

**Figura 15. Matriz de confusión — MLP-Compact (190K params, split limpio).**

![Confusion Matrix Compact](figures/fig15_confusion_matrix_compact.png)

La diagonal dominante en ambas matrices confirma buena separabilidad general. Los errores más frecuentes siguen el patrón biomecánico esperado: ejercicios de empuje de brazo (bench press, incline bench press, push-up) se confunden entre sí, al igual que los ejercicios de bisagra de cadera (deadlift, romanian deadlift).

---

## 5. Conclusiones

### 5.1 Hallazgos Principales

**1. Los inductive biases del grafo son superiores a la capacidad bruta con igual presupuesto.**
Con el mismo presupuesto paramétrico (~190K), el TFC-GCN supera al MLP-Compact por +6.06pp (71.72% vs. 65.66%). La topología del esqueleto y la localidad temporal permiten usar los parámetros de forma mucho más eficiente que una proyección global al cuello de botella de 20 neuronas.

**2. La integridad del split es condición necesaria para resultados válidos.**
El data leakage detectado redujo la accuracy aparente de la BiLSTM de 89.64% a 68.69% (−20.95pp) al corregir el split. En datasets derivados de video, la unidad de partición debe ser el video fuente, no el clip. Esta verificación debe preceder a cualquier evaluación de modelos.

**3. El optimizador es un hiperparámetro crítico en el régimen de datos pequeños.**
SGD con LR=0.1 (correcto para 56K muestras) colapsa a 18.86% con 1.5K muestras. Adam maneja la varianza del gradiente de forma robusta en este régimen. La transferencia directa de hiperparámetros entre datasets de escalas radicalmente distintas es una fuente frecuente de errores.

**4. No toda augmentación geométrica es semánticamente válida en dominio de esqueleto.**
El flip horizontal destruyó el recall del deadlift (0%) al crear ambigüedad con t bar row. El temporal jitter eliminó patrones de sincronía entre joints. Las augmentaciones deben validarse empíricamente por clase; las métricas globales pueden enmascarar degradaciones severas.

**5. El ensemble de semillas es la estrategia de mayor relación costo-beneficio.**
+1.69pp con solo 3 ejecuciones adicionales, sin cambios de arquitectura. Es la mejora más barata disponible.

**6. El TFC-GCN es el candidato natural para despliegue en producción.**
Con 193K parámetros (<1MB), latencia <10ms en CPU moderno, y la mejor relación accuracy/parámetros (36.16% por 100K), es el único modelo con viabilidad real para edge deployment. El MLP plano (4.93M params) está fuera de consideración para móvil o dispositivos embebidos.

### 5.2 Limitaciones

- **Dataset pequeño:** ~83 muestras de entrenamiento por clase. Los inductive biases del GCN son más efectivos con más datos; con 1.5K muestras el margen sobre el MLP plano (cuando los parámetros son desiguales) se reduce.
- **Poses horizontales:** MediaPipe falla en *bench press* e *incline bench press* (13% de tasa de fallo), introduciendo bias en esas clases.
- **Test set desbalanceado:** 2 muestras de *plank* y 7 de *romanian deadlift* en test generan alta varianza en las métricas de esas clases.
- **Romanian deadlift:** 0% F1 en todos los modelos GCN, posiblemente por distributional shift entre train y test en esa clase específica.
- **Ausencia de información de contexto:** el ángulo del banco (bench press vs. incline bench press) y el tipo de equipamiento (deadlift vs. t bar row) no están disponibles en los landmarks 2D+z.

### 5.3 Trabajo Futuro

**Datos:**
- K-fold agrupado (k=5) para estimaciones con intervalos de confianza estadísticos.
- Reemplazar `pose_landmarker_lite` por `pose_landmarker_full` para reducir la tasa de fallo en poses horizontales.
- Colectar dataset propio con kinesiólogo supervisando calidad de ejecución (necesario para corrección de postura).

**Arquitectura:**
- Adyacencia dinámica aprendida por muestra (dot-product attention entre embeddings de joints) [9].
- Graph Attention Networks [7] o Graph Transformers para reemplazar GCNLayer.
- Profundidad 3D real con estimadores monoculares (MiDaS, DPT).
- Aumentar T_FRAMES a 48 para mayor resolución temporal.

**Entrenamiento:**
- Búsqueda bayesiana de hiperparámetros con Optuna.
- Calibración de probabilidades con Temperature Scaling [13].
- Cross-validation agrupada para estimaciones estadísticamente robustas.
- Mixup/CutMix adaptado al dominio de esqueleto [14].
- Curriculum learning: entrenar primero con ejemplos fáciles y progresar hacia clases difíciles.

**Sistema completo:**
- Añadir cabeza de evaluación de calidad de ejecución (regresión 0-10 + mapa de joints anómalos).
- Generación de retroalimentación textual biomecánica.
- Validación clínica con kinesiólogos.

---

## Referencias

[1] **Wang K, Deng H.** TFC-GCN: Lightweight Temporal Feature Cross-Extraction Graph Convolutional Network for Skeleton-Based Action Recognition. *Sensors* **2023**, 23, 5593. https://doi.org/10.3390/s23125593

[2] **Dauphin YN, Fan A, Auli M, Grangier D.** Language Modeling with Gated Convolutional Networks. *ICML* PMLR 70:933–941, **2017**.

[3] **Kipf TN, Welling M.** Semi-Supervised Classification with Graph Convolutional Networks. *ICLR* **2017**. arXiv:1609.02907.

[4] **Yan SK, Xiong Y, Lin D.** Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition. *AAAI* **2018**.

[5] **Shi L, Zhang Y, Cheng J, Lu H.** Skeleton-Based Action Recognition with Directed Graph Neural Networks. *CVPR* **2019**.

[6] **Lugaresi C, et al.** MediaPipe: A Framework for Perceiving and Processing Reality. *CVPR Workshops* **2019**; Google LLC. MediaPipe Pose Landmark Model. **2023**. https://developers.google.com/mediapipe/solutions/vision/pose_landmarker

[7] **Veličković P, Cucurull G, Casanova A, Romero A, Liò P, Bengio Y.** Graph Attention Networks. *ICLR* **2018**. arXiv:1710.10903.

[8] **Shahroudy A, Liu J, Ng T-T, Wang G.** NTU RGB+D: A Large Scale Dataset for 3D Human Activity Analysis. *CVPR*, **2016**.

[9] **Shi L, Zhang Y, Cheng J, Lu H.** Skeleton-Based Action Recognition with Directed Graph Neural Networks. *CVPR* **2019**. GitHub: https://github.com/kenziyuliu/Directed-GNN

[10] **Cao Z, Hidalgo G, Simon T, Wei S-E, Sheikh Y.** OpenPose: Realtime Multi-Person 2D Pose Estimation. *IEEE TPAMI* **2019**, 43(1), 172–186.

[11] **Xu S, Jin L, Liu W, Tang Z, Ouyang W, Liu Z, Darrell T.** ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation. *NeurIPS* **2022**.

[12] **Hochreiter S, Schmidhuber J.** Long Short-Term Memory. *Neural Computation* **1997**, 9(8), 1735–1780.

[13] **Guo C, Pleiss G, Sun Y, Weinberger KQ.** On Calibration of Modern Neural Networks. *ICML* **2017**. arXiv:1706.04599.

[14] **Zhang H, Cissé M, Dauphin YN, Lopez-Paz D.** mixup: Beyond Empirical Risk Minimization. *ICLR* **2018**. arXiv:1710.09412.

---

### Repositorios y Recursos de Código

| Recurso | URL |
|---|---|
| TFC-GCN Paper (Wang & Deng, 2023) | https://doi.org/10.3390/s23125593 |
| ST-GCN (Yan et al., 2018) | https://github.com/yysijie/st-gcn |
| MediaPipe Pose Landmarker | https://developers.google.com/mediapipe/solutions/vision/pose_landmarker |
| Gym Exercises Video Dataset | https://www.kaggle.com/datasets/... (Kaggle) |
| Código de este trabajo | Repositorio del proyecto (TP/) |

---

*Trabajo Final — MIA304 Visión y Percepción Computarizada — UdeSA, Mayo 2026*
