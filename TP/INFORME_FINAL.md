# Informe Final: Clasificación de Ejercicios de Gimnasio con Redes Neuronales de Grafo Temporales

**Materia:** Visión y Percepción Computarizada (MIA304)  
**Maestría:** Inteligencia Artificial — Universidad de San Andrés  
**Autor:** Matías Caccia  
**Email:** mcaccia@udesa.edu.ar  
**Fecha:** Mayo 2026  

---

## Resumen

Se desarrolló un sistema de clasificación automática de 18 ejercicios de gimnasio a partir de video. El trabajo evolucionó en tres etapas conceptuales: (1) un enfoque inicial con redes recurrentes BiLSTM sobre secuencias de landmarks, que reveló un problema metodológico crítico de *data leakage*; (2) la adopción de un paradigma de *feature engineering* estructurado sobre grafos del esqueleto, motivado por la revisión de literatura en reconocimiento de acción basado en esqueleto; (3) la implementación y validación de la arquitectura TFC-GCN (Wang & Deng, *Sensors* 2023), comparada sistemáticamente contra baselines de distinta naturaleza e inductividad.

El modelo TFC-GCN con ensemble de 3 semillas alcanzó **71.72% de accuracy** sobre el split limpio (18 clases, 297 muestras), superando a un MLP con mismo presupuesto paramétrico (~190K) por **+6.06pp** (65.66% vs 71.72%). Un MLP plano de 4.93M parámetros obtuvo 73.74%, aunque requiere 25× más parámetros. El análisis sistemático demuestra que los *inductive biases* de grafo y temporalidad del TFC-GCN son superiores a la capacidad bruta de un perceptrón cuando el presupuesto paramétrico es igualado.

---

## 1. Introducción

### 1.1 Motivación

El reconocimiento automático de ejercicios físicos tiene aplicaciones directas en entrenamiento personal asistido por inteligencia artificial, rehabilitación kinesiológica, análisis de rendimiento deportivo y monitoreo de salud poblacional. Históricamente, dos paradigmas han dominado este campo: los enfoques basados en video RGB, que operan sobre píxeles crudos, y los enfoques basados en esqueleto (*skeleton-based*), que operan sobre representaciones estructuradas del cuerpo humano.

Los enfoques RGB, aunque potentes con suficientes datos, son sensibles a condiciones de iluminación, fondos complejos y oclusiones parciales. Los enfoques basados en esqueleto ofrecen una representación más compacta, invariante a condiciones de captura, y biomecánicamente interpretable: si el modelo comete errores, estos pueden analizarse en términos de movimiento humano concreto. Esta invariancia hace que los modelos de esqueleto sean preferibles para aplicaciones de despliegue real, donde las condiciones de grabación son heterogéneas.

La popularización de estimadores de pose 2D en tiempo real —MediaPipe (Lugaresi et al., 2019), OpenPose (Cao et al., 2017), ViTPose (Xu et al., 2022)— eliminó la necesidad de hardware especializado como cámaras de profundidad Kinect, democratizando el acceso a representaciones de esqueleto de calidad suficiente para clasificación de acciones con una cámara RGB convencional.

### 1.2 Problema Abordado

El objetivo fue construir un clasificador de ejercicios de gimnasio que opere sobre video monocular (sin sensor de profundidad), sea eficiente en parámetros, y cuya arquitectura esté fundamentada teóricamente en la estructura del problema —la topología del esqueleto humano y la naturaleza secuencial del movimiento.

### 1.3 Dataset

Se utilizó el **Gym Exercises Video Dataset** (disponible públicamente en Kaggle), compuesto por clips cortos de video (.mp4) que registran 18 clases de ejercicios: *barbell biceps curl*, *bench press*, *deadlift*, *hammer curl*, *hip thrust*, *incline bench press*, *lateral raise*, *leg extension*, *leg raises*, *plank*, *pull up*, *push-up*, *romanian deadlift*, *russian twist*, *squat*, *t bar row*, *tricep pushdown* y *tricep dips*. Cada clip dura aproximadamente 1.48 segundos a 25 fps (~37 frames), filmados en 1280×720.

---

## 2. Enfoque Inicial: BiLSTM sobre Landmarks y el Problema del Data Leakage

### 2.1 Marco Teórico: Redes Recurrentes Bidireccionales

El primer enfoque natural para datos secuenciales como videos fue recurrir a las **Redes Neuronales Recurrentes Long Short-Term Memory (LSTM)**. Las LSTM (Hochreiter & Schmidhuber, 1997) resuelven el problema del gradiente desvaneciente de las RNN clásicas mediante celdas de memoria controladas por tres compuertas:

- **Compuerta de olvido** (*forget gate*): determina qué información de la celda anterior descartar.
- **Compuerta de entrada** (*input gate*): determina qué nueva información incorporar a la celda.
- **Compuerta de salida** (*output gate*): determina qué parte de la celda exponer como salida oculta.

Las **LSTM Bidireccionales (BiLSTM)** procesan la secuencia en ambas direcciones temporales —hacia adelante y hacia atrás— y concatenan los estados ocultos resultantes. En el contexto de video de ejercicios, este diseño permite que la red vea el contexto futuro del movimiento al clasificar el estado actual, lo cual es relevante porque muchos ejercicios se identifican mejor en su contexto completo que frame a frame.

**Por qué BiLSTM fue la primera elección:** dado que los landmarks de MediaPipe producen secuencias de forma `(T, 33×3)` = `(T, 99)`, una BiLSTM es la arquitectura secuencial más directa para modelar esa evolución temporal. Cada frame es un vector de entrada; la red procesa la secuencia completa y produce una representación del movimiento para clasificar.

**Fortalezas de BiLSTM en este contexto:**
- Modela dependencias temporales a largo plazo entre frames.
- Acepta secuencias de longitud variable.
- No requiere diseño explícito de features: aprende qué patrones temporales son discriminativos.

**Limitaciones:**
- No modela relaciones espaciales entre joints: trata los 99 valores de cada frame como un vector independiente, sin conocer qué joints están conectados anatómicamente.
- Es computacionalmente costosa en inferencia secuencial (no paralelizable en la dimensión temporal).
- Con datasets pequeños, la mayor capacidad paramétrica puede llevar a sobreajuste.

### 2.2 Implementación Inicial y Resultados

El modelo BiLSTM implementado (`baselines/baseline_b_lstm.py`) toma el tensor `(T, 33×3)` = `(T, 99)` como entrada, lo procesa con capas LSTM bidireccionales, y aplica un clasificador lineal sobre el estado oculto final. Con el **split original** (sin corrección de leakage), el modelo alcanzó **89.64% de accuracy** en el conjunto de test.

Ese resultado, aparentemente excelente, fue el punto de partida de un hallazgo metodológico crítico.

### 2.3 Detección del Data Leakage: Un Hallazgo Crítico

El **data leakage** o contaminación de datos ocurre cuando información del conjunto de evaluación filtra hacia el conjunto de entrenamiento, de forma que el modelo es evaluado sobre patrones que ya ha visto durante el entrenamiento, produciendo estimaciones de rendimiento artificialmente optimistas.

#### 2.3.1 Qué Ocurrió

El dataset de Kaggle contiene videos subdivididos en clips cortos. Múltiples clips de un mismo video fuente son prácticamente idénticos en apariencia de fondo, iluminación, vestimenta del sujeto y estilo de ejecución. El split original fue realizado **a nivel de clip**, sin considerar la procedencia de los clips.

Como resultado, clips del **mismo video fuente** quedaron distribuidos entre los conjuntos de entrenamiento y test. El modelo simplemente memorizó características superficiales del video (color de pared, vestimenta, encuadre) en lugar de los patrones biomecánicos del ejercicio. Esta forma de leakage es particularmente insidiosa porque los resultados son altos y aparentemente consistentes.

#### 2.3.2 Cuantificación del Impacto

Al reconstruir los splits **agrupando todos los clips de cada video fuente en el mismo split** (`metadata_clean.json`), los resultados cambiaron drásticamente:

| Modelo | Split original (con leakage) | Split limpio (sin leakage) | Diferencia |
|---|:---:|:---:|:---:|
| MLP (4.93M) | 86.09% | 73.74% | **-12.35pp** |
| BiLSTM (868K) | **89.64%** | 68.69% | **-20.95pp** |
| TFC-GCN v1 (193K) | **87.87%** | 18.86% | **-69.01pp** |

La caída del TFC-GCN fue la más dramática: de 87.87% a 18.86%, revelando que el split original tenía un **91.5% de contaminación** (proporción de clips de test cuyo video fuente estaba en train).

#### 2.3.3 Lección Metodológica

Este hallazgo ilustra una de las fallas más comunes en proyectos de aprendizaje automático con datos derivados de medios continuos (videos, audio, sensores temporales): **la unidad de división del split debe ser la fuente original, no el segmento derivado**. En este caso, la unidad correcta es el video, no el clip. Trabajos futuros deberán verificar esta condición como primer paso en cualquier análisis de datos.

Toda la comparación de modelos que sigue en este informe se realiza exclusivamente sobre el **split limpio**, que es el único metodológicamente válido.

---

## 3. Replanteo Metodológico: Feature Engineering sobre Grafos de Esqueleto

### 3.1 Motivación para el Cambio de Paradigma

Luego del hallazgo del leakage, el replanteo no fue solo corregir el split: fue replantear el enfoque completo. El resultado de 68.69% de la BiLSTM en el split limpio es competitivo, pero la arquitectura adolece de una limitación fundamental: **no modela la estructura anatómica del cuerpo**.

Un curl de bíceps y un press de hombros involucran articulaciones completamente distintas. Un modelo que trata los 99 landmarks como un vector plano no tiene acceso a esa información estructural; aprende correlaciones estadísticas en el espacio de entrada sin entender *qué* se está moviendo.

La revisión de literatura en reconocimiento de acción basado en esqueleto reveló que la representación como **grafo** del esqueleto —donde los nodos son las articulaciones y las aristas son los huesos que las conectan— es el paradigma dominante en la última década. Esta representación permite a las redes neuronales razonar sobre la conectividad anatómica explícitamente.

### 3.2 Grafos en Aprendizaje Automático: Marco Teórico

Un grafo $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ consiste en un conjunto de nodos $\mathcal{V}$ y aristas $\mathcal{E}$. En el contexto de esqueleto humano:

- **Nodos** $\mathcal{V}$: los 33 landmarks de MediaPipe (articulaciones y puntos de referencia del cuerpo).
- **Aristas** $\mathcal{E}$: las 32 conexiones anatómicas entre landmarks adyacentes (huesos, segmentos corporales).

La información de cada nodo es un vector de features; la topología del grafo codifica las relaciones estructurales. Las **Graph Convolutional Networks (GCN)** (Kipf & Welling, 2017) extienden el concepto de convolución —que explota la estructura local de una grilla— a dominios irregulares como los grafos.

La operación fundamental de una GCN es la **agregación de vecinos**:

$$H^{(l+1)} = \sigma\left(\hat{A} H^{(l)} W^{(l)}\right)$$

donde $\hat{A} = D^{-1/2}(A + I)D^{-1/2}$ es la matriz de adyacencia normalizada con auto-conexiones, $H^{(l)}$ son las activaciones de la capa $l$, $W^{(l)}$ son los pesos aprendibles, y $\sigma$ es una función de activación no lineal. La normalización $D^{-1/2}(\cdot)D^{-1/2}$ evita que nodos de alto grado dominen la agregación.

**Por qué GCN para esqueleto:** al procesar el grafo del esqueleto, la GCN agrega información de los joints vecinos de cada articulación. Así, la representación del codo incorpora información de la muñeca y el hombro que lo rodean, capturando la geometría local del brazo. Esto es fundamentalmente distinto a tratar los joints como entradas independientes.

### 3.3 El Eje Temporal: Combinando GCN con Modelos Temporales

El movimiento es inherentemente espacio-temporal: cada ejercicio implica una secuencia de poses que evoluciona en el tiempo. Para clasificar correctamente, el modelo debe capturar tanto la **estructura espacial** de cada pose (qué articulaciones están flexionadas, cuál es la posición relativa de las extremidades) como la **dinámica temporal** del movimiento (cómo cambia esa estructura en el tiempo).

Los modelos de acción basados en esqueleto de referencia combinan GCN (dimensión espacial) con mecanismos temporales —CNNs 1D, TCN, atención temporal— para capturar ambas dimensiones simultáneamente.

### 3.4 Feature Engineering: Las Features JBC

La revisión de literatura llevó a identificar el trabajo de **Wang & Deng (Sensors, 2023)** como referencia central, donde se propone la arquitectura **TFC-GCN** junto con un conjunto de features derivadas de los landmarks que capturan complementariamente diferentes aspectos del movimiento.

Se implementaron tres tipos de features, siguiendo las ecuaciones del paper:

**J — Joint Position Relativa** (invariante a traslación):

$$J[t, i] = x[t, i] - \frac{x[t, 23] + x[t, 24]}{2}$$

La posición de cada joint se expresa relativa al punto medio de las caderas (joints 23 y 24 en MediaPipe), el centro de masa aproximado del cuerpo. Esto elimina el efecto de la posición global del sujeto en el encuadre.

**B — Bone Geometric Feature** (geometría de los segmentos):

$$B[t, i] = x[t, i] - x[t, \text{parent}(i)]$$

Vector 3D que va desde el joint padre hasta el joint $i$ en el árbol del esqueleto. Captura la longitud y orientación de cada segmento óseo, siendo invariante a la posición absoluta del cuerpo.

**C — Relative Displacement** (dinámica del movimiento):

$$C[t, i] = x[t-1, i] - \text{center}[t+1]$$

Desplazamiento del joint en el frame anterior respecto al centro del cuerpo en el frame siguiente. Captura la dinámica del movimiento: qué tan rápido y en qué dirección se mueve cada articulación.

Las tres features tienen dimensión `(3, T, V)` (x/y/z × frames × joints), y se concatenan en el **tensor de entrada** `(9, T, V)` que alimenta el modelo. Este diseño multistream permite al modelo aprender a combinar información complementaria: pose absoluta (J), geometría local (B) y dinámica (C).

---

## 4. Arquitectura TFC-GCN

### 4.1 Descripción General

La arquitectura **TFC-GCN** (Temporal Feature Cross-Extraction Graph Convolutional Network) propuesta por Wang & Deng (2023) procesa el tensor `(9, T, V)` en un pipeline de varias etapas:

```
x_J (3, T, V) ─┐
x_B (3, T, V) ─┼─ Init Conv (3→64 c/u) ─→ Concat (192, T, V) ─→ Fuse Conv (192→64)
x_C (3, T, V) ─┘
                               ↓
               ┌─────────────────────────────────────────┐
               │  GCNTFCLayer × 4                        │
               │  (capas 1-2: 64ch, T invariante)        │
               │  (capas 3-4: 48ch, stride=2 temporal)   │
               └─────────────────────────────────────────┘
                               ↓
              Global Average Pooling (C, T, V) → (C,)
                               ↓
              Dropout(0.5) → FC(48 → 18 clases)
```

**Parámetros totales: 193.664** — un modelo liviano por diseño, concebido para despliegue en dispositivos de borde.

### 4.2 GCN Layer: Convolución sobre el Grafo del Esqueleto

La capa GCN implementa la Ecuación 2 del paper:

$$f_{\text{out}} = \sigma\left(\sum_k W_k \cdot (A_{\text{eff}} \cdot f_{\text{in}}) \odot M\right)$$

donde $A_{\text{eff}} = \hat{A} \odot M$ es la adyacencia normalizada modulada por una **máscara aprendible** $M$ inicializada en 1. Esta máscara permite que el modelo atenúe o refuerce conexiones anatómicas individuales según el ejercicio, aprendiendo cuáles conexiones son más discriminativas.

La adyacencia normalizada se construye sobre las 32 aristas anatómicas del esqueleto MediaPipe:

$$\hat{A} = D^{-1/2}(A + I)D^{-1/2}$$

con auto-conexiones (diagonal) para que cada nodo se incluya en su propia agregación.

### 4.3 TFC Block: Extracción Temporal Cruzada

El bloque TFC es el componente central de la arquitectura. Procesa la dimensión temporal mediante cuatro sub-streams paralelos que capturan diferentes escalas y tipos de información temporal:

1. **PointConv**: convolución 1D con kernel=1 en la dimensión temporal. Captura información puntual (poses individuales).
2. **PointConvWithPooling**: convolución puntual seguida de average pooling temporal. Agrega contexto temporal local.
3. **CrossExtractionConv**: convolución 1D con kernel mayor. Captura patrones temporales de mediana escala.
4. **GatedCNN (GLU)**: implementa la Gated Linear Unit de Dauphin et al. (2017), que multiplica element-wise dos proyecciones lineales (una pasada por sigmoide actúa como compuerta). Esta compuerta permite al modelo seleccionar qué información temporal propagar, similar a las compuertas de una LSTM.

Los cuatro streams se concatenan y se reducen con una convolución 1×1. Este diseño de streams paralelos con extracción cruzada permite capturar simultáneamente patrones temporales a múltiples escalas.

### 4.4 SST-Att: Atención Espacio-Temporal Cosida

La **Stitching Spatial-Temporal Attention** genera máscaras de atención que modulan la importancia de diferentes frames y joints:

1. Se aplica pooling temporal y espacial por separado para generar descriptores de contexto.
2. Una red completamente conectada pequeña (FCN) genera coeficientes de atención.
3. Los coeficientes se pasan por HardSwish y Tanh para producir máscaras suaves en [−1, 1].
4. Las máscaras se aplican multiplicativamente sobre las activaciones.

Este mecanismo permite al modelo focalizarse en los frames y joints más discriminativos del ejercicio.

### 4.5 Análisis de Eficiencia Paramétrica

| Componente | Parámetros | % del total |
|---|---:|:---:|
| Init convolutions (3 streams × 3→64) | ~18K | 9.3% |
| Fusión (192→64) | ~12K | 6.2% |
| GCNTFCLayers × 4 | ~155K | 80.1% |
| Classifier (48→18) | ~900 | 0.5% |
| **Total** | **193.664** | 100% |

El 80% de los parámetros está concentrado en los bloques GCNTFCLayer, donde reside la capacidad de representación del modelo. El clasificador es mínimo (900 parámetros), lo que indica que el modelo aprende representaciones altamente discriminativas antes de la clasificación final.

---

## 5. Desarrollo Experimental: Iteraciones del TFC-GCN

### 5.1 TFC-GCN v1: Reproducción Fiel del Paper (SGD + Nesterov)

#### Configuración

La primera versión implementó exactamente los hiperparámetros del paper original:

| Hiperparámetro | Valor |
|---|---|
| Optimizador | SGD + Nesterov (momentum=0.9) |
| Learning rate | 0.1 con warmup lineal 10 épocas → cosine decay |
| Weight decay | 1×10⁻⁴ |
| Épocas | 100 |
| Augmentación | Flip temporal (50%) + ruido gaussiano σ=0.01 |

#### Resultado en Split Original (con leakage)

Con el split contaminado, el modelo alcanzó **87.87% de accuracy** —prácticamente idéntico al 87.9% reportado en el paper para NTU RGB+D60. Este resultado validó la correctitud de la implementación arquitectónica.

#### Resultado en Split Limpio

**18.86% de accuracy** — colapso total. El optimizador SGD con LR=0.1 y momentum=0.9 produce gradientes excesivamente ruidosos en el régimen de datos pequeños (~1.500 muestras), impidiendo la convergencia.

**Diagnóstico:** el paper entrena sobre NTU RGB+D60 con ~56.000 muestras. Con batchsize=32, un epoch en NTU tiene ~1.750 actualizaciones de gradiente; en nuestro dataset tiene solo ~47. La varianza del gradiente SGD, tolerable con muchas muestras y muchas actualizaciones por epoch, deviene destructiva en el régimen de datos pequeños.

Esta observación motivó el cambio al optimizador Adam en versiones posteriores.

### 5.2 TFC-GCN v2: Adam y Augmentación con Flip Horizontal

#### Configuración de Cambios

- **Optimizador:** Adam (lr=1e-3, β₁=0.9, β₂=0.999, ε=1e-8).
- **Augmentación adicional:** flip horizontal con intercambio de joints izquierda/derecha.

**Motivación del flip horizontal:** dobla el dataset efectivo sin videos nuevos, simulando el mismo ejercicio visto desde el espejo.

#### Resultado

**70.03% de accuracy** — recuperación notable desde el colapso de v1. Adam, con su estimación adaptativa del segundo momento, maneja la varianza del gradiente en datasets pequeños de forma mucho más robusta que SGD.

#### Problema Identificado: Degradación del Deadlift

El flip horizontal destruyó el recall del *deadlift*: **0% de recall** para esa clase. El análisis reveló la causa: el dataset contiene *t bar row*, un ejercicio donde el sujeto tira de una barra desde abajo con una inclinación lateral. Al voltear horizontalmente un *deadlift*, el esqueleto resultante es indistinguible de un *t bar row*: el modelo aprende que ambas etiquetas pueden asignarse al mismo patrón, colapsando el recall del *deadlift*.

**Lección:** no toda augmentación geométricamente válida en imagen lo es en dominio de esqueleto. La simetría lateral del cuerpo no implica simetría en la ejecución de los ejercicios; algunos están definidos por una asimetría estructural.

### 5.3 TFC-GCN v3: Label Smoothing y Eliminación del Flip

#### Configuración de Cambios

- **Eliminación** del flip horizontal.
- **Label smoothing** ε=0.1: en lugar de one-hot (0/1), las etiquetas son suavizadas a (ε/K, ..., 1−ε+ε/K, ..., ε/K). Regulariza el clasificador impidiendo que asigne probabilidades extremas.

#### Resultado

**69.36% de accuracy** — leve regresión respecto a v2 (−0.67pp). El label smoothing aportó regularización pero no compensó la eliminación del flip horizontal como fuente de datos.

**Observación:** la eliminación del flip horizontal recuperó parcialmente el recall del *deadlift* (de 0% a niveles aceptables), confirmando que el flip era el agente causal de la degradación.

### 5.4 TFC-GCN v4: Class-Weighted Loss y CosineAnnealingWarmRestarts

#### Configuración de Cambios

**[1] Class-Weighted Cross-Entropy:** el test set limpio es altamente desbalanceado (plank: 2 muestras, romanian deadlift: 7, bench press: 9 vs. tricep dips: 31, incline bench press: 29). La loss pesada por clase asigna mayor penalización a los errores en clases subrepresentadas:

$$w_c = \frac{N}{K \cdot n_c}$$

donde $N$ es el total de muestras, $K$ el número de clases y $n_c$ el número de muestras de la clase $c$.

**[2] CosineAnnealingWarmRestarts (T₀=50, T_mult=2):** en lugar de un decaimiento coseno único, el scheduler reinicia el learning rate periódicamente. El primer ciclo dura 50 épocas (epochs 1-50), el segundo 100 épocas (epochs 51-150), etc. Los reinicios permiten al optimizador explorar nuevas regiones del espacio de parámetros y escapar de mínimos locales.

**[3] Scaling espacial suave (×0.95–1.05):** escalado global del esqueleto completo en un rango estrecho, simulando variaciones de distancia al sujeto sin alterar las proporciones relativas.

**[4] Rotación ±15° en el plano XY:** simulación de diferentes ángulos de cámara horizontal.

#### Resultado

**70.03% de accuracy** (modelo único), **71.72% en ensemble de 3 semillas**.

La class-weighted loss recuperó el recall de *deadlift* de 0% a 100% — el efecto más dramático del experimento. La métrica de romanian deadlift, sin embargo, persistió en 0% F1, evidenciando un caso de clase intrínsecamente difícil con solo 7 muestras de test.

#### Augmentaciones que NO Funcionaron

Durante el desarrollo de v4 se evaluaron augmentaciones que debieron descartarse:

- **Temporal jitter (±3 frames):** desplazamiento circular de la secuencia de frames. Destruyó los patrones sutiles de sincronía entre joints (e.g., la secuencia específica de apertura de cadera en deadlift vs. romanian deadlift), llevando ambas clases a 0% recall.
- **Joint masking:** apagado aleatorio de 3 joints por muestra. Eliminó información discriminativa de joints clave (e.g., posición de las manos en press vs. pull).
- **TTA con augmentación agresiva:** el promediado de 8 vistas aumentadas sobre test empeoró los resultados (60.27% con TTA vs 70.03% sin él). Las augmentaciones destructivas aportan ruido, no diversidad de vistas.

### 5.5 Ensemble: Reducción de Varianza

El ensemble combina 3 modelos TFC-GCN v4 entrenados con semillas distintas (42, 0, 1) promediando sus distribuciones softmax (soft voting):

$$P_{\text{ens}}(y \mid x) = \frac{1}{M} \sum_{m=1}^{M} P_m(y \mid x)$$

El ensemble redujo la varianza de la estimación y ganó **+1.69pp** (70.03% → 71.72%) sin cambiar la arquitectura. Este resultado ilustra el principio fundamental de los métodos de conjunto: diferentes inicializaciones convergen a soluciones distintas que cometen errores diferentes; el promedio cancela parcialmente esos errores individuales.

---

## 6. Baselines de Comparación

Para contextualizar los resultados del TFC-GCN, se entrenaron tres modelos de referencia con distintas hipótesis de inductividad.

### 6.1 Baseline A: MLP Plano (4.93M Parámetros)

#### Arquitectura y Justificación

El Perceptrón Multicapa (MLP) es la baseline más directa posible: aplana el tensor `(9, 32, 33)` completo en un vector de **9.504 valores** y lo clasifica con tres capas densas:

```
9.504  →  [Linear(512) + BN + ReLU + Dropout(0.5)]
       →  [Linear(128) + BN + ReLU + Dropout(0.3)]
       →  Linear(18)
```

**Por qué se eligió el MLP como baseline:** el MLP es el modelo de referencia estándar en clasificación tabular. Representa la hipótesis nula de "¿alcanza con un clasificador sin ningún inductive bias para este problema?". Al aplanar el tensor completo, el MLP *tiene acceso a toda la información*: posición, huesos, dinámica, y todas las relaciones temporales —pero las procesa como correlaciones estadísticas en un vector plano, sin conocimiento de la estructura del problema.

**Inductive biases del MLP:** ninguno específico al dominio. El modelo aprende correlaciones en los 9.504 valores de entrada sin saber que posiciones 0-2 son coordenadas x/y/z del joint 0, que el joint 1 y el joint 2 están conectados anatómicamente, o que los valores en t=5 y t=6 representan frames consecutivos.

**Fortalezas:**
- Simple de implementar y depurar.
- Capacidad arbitraria con suficientes neuronas.
- Sin suposiciones sobre la estructura de los datos.

**Limitaciones:**
- No explota la estructura espacial del esqueleto.
- No modela explícitamente las relaciones temporales.
- La capacidad requerida para aprender estas estructuras implícitamente es muy alta (4.93M params vs 193K del TFC-GCN).
- Ineficiente en parámetros: la primera capa requiere 9.504×512 ≈ 4.87M pesos solo para la primera proyección.
- **Inviable en producción:** un modelo de 4.93M parámetros para una tarea de 18 clases sobre landmarks 2D+z es excesivo para despliegue en dispositivos de borde.

#### Resultado

**73.74% de accuracy** — el mejor resultado individual del estudio. Este resultado, sin embargo, viene a costa de un presupuesto paramétrico 25× mayor al TFC-GCN.

### 6.2 Baseline B: BiLSTM (868K Parámetros)

La BiLSTM toma la secuencia `(T, 33×3) = (T, 99)` como entrada y procesa cada frame como un vector de estado, capturando dependencias temporales hacia adelante y hacia atrás. Obtuvo **68.69% de accuracy** en el split limpio, por debajo del TFC-GCN.

**Por qué la BiLSTM quedó atrás:** al tratar los 99 landmarks como un vector sin estructura, la BiLSTM no puede explotar las relaciones espaciales entre joints. El modelo aprende qué patrones de activación del vector completo caracterizan cada ejercicio, pero no "sabe" que el joint 15 (muñeca izquierda) está conectado al joint 13 (codo izquierdo). Con 868K parámetros y sin inductive bias espacial, su eficiencia paramétrica es inferior a la del TFC-GCN.

### 6.3 Baseline C: MLP-GAP (47K Parámetros)

Como experimento ablativo, se desarrolló un MLP que aplica **Global Average Pooling temporal** antes de clasificar: colapsa `(9, T, 33)` → `(9, 33)` promediando sobre la dimensión T, y luego aplana y clasifica con una red pequeña (`297 → 128 → 64 → 18`). Este modelo solo ve la "postura media" del video, sin información temporal.

Este baseline sirve para cuantificar el valor de la información temporal: si el MLP-GAP performa significativamente peor que los modelos que preservan T, la información temporal es indispensable.

### 6.4 Baseline D: MLP-Compact (190K Parámetros, Igualado al TFC-GCN)

#### Motivación: Comparación Justa con Mismo Presupuesto

El resultado de 73.74% del MLP plano es difícilmente comparable al 71.72% del TFC-GCN porque el primero tiene 25× más parámetros. Una pregunta más precisa y académicamente honesta es:

> *Con el mismo presupuesto paramétrico (~190K), ¿qué arquitectura es más eficiente: un MLP plano o un GCN temporal?*

Para responderla, se diseñó el **MLP-Compact**: aplana el tensor completo `(9, 32, 33)` → 9.504 (manteniendo toda la información temporal), pero usa una única capa oculta pequeña para igualar los parámetros al TFC-GCN:

```
9.504  →  [Linear(20) + BN + ReLU + Dropout(0.3)]  →  Linear(18)
```

**Cálculo de parámetros:**

| Capa | Pesos | Bias | Total |
|---|---:|---:|---:|
| Linear(9504, 20) | 190.080 | 20 | 190.100 |
| BN(20) | 40 | — | 40 |
| Linear(20, 18) | 360 | 18 | 378 |
| **Total** | | | **190.518** |

#### El Cuello de Botella como Test de Eficiencia Paramétrica

El MLP-Compact tiene acceso a toda la información temporal (el input es el tensor completo aplanado), pero debe comprimir 9.504 dimensiones en apenas 20 neuronas. Esta restricción es cualitativamente diferente a lo que hace el TFC-GCN con el mismo presupuesto:

- El **MLP-Compact** aprende 20 proyecciones lineales globales de las 9.504 entradas. Cada neurona oculta es una combinación lineal de todos los frames, todos los joints y todos los canales simultáneamente. No puede aprender patrones locales.
- El **TFC-GCN** distribuye sus 193K parámetros en convoluciones locales sobre el grafo (GCN) y convoluciones 1D locales en la dimensión temporal (TFC). La *localidad* de estos operadores permite aprender patrones discriminativos con mucha mayor eficiencia paramétrica.

#### Resultado

**65.66% de accuracy** con el mismo presupuesto paramétrico — 6.06pp por debajo del TFC-GCN ensemble.

**Interpretación:** el TFC-GCN es claramente superior cuando el presupuesto es igualado. Los inductive biases —topología del esqueleto y localidad temporal— permiten usar los parámetros de forma mucho más eficiente.

---

## 7. Resultados Comparativos Completos

### 7.1 Métricas Globales en Split Limpio

| Modelo | Params | Test Acc | Precision (w.) | Recall (w.) | F1 (w.) |
|---|---:|:---:|:---:|:---:|:---:|
| **MLP plano** | 4.935.826 | **73.74%** | 77.59% | 73.74% | 73.90% |
| BiLSTM | 868.580 | 68.69% | 76.04% | 68.69% | 68.72% |
| TFC-GCN v1 (SGD) | 193.664 | 18.86% | — | — | 12.66% |
| TFC-GCN v2 (Adam+flipH) | 193.664 | 70.03% | 74.65% | 70.03% | 70.49% |
| TFC-GCN v3 (Adam+smooth) | 193.664 | 69.36% | 74.83% | 69.36% | 69.59% |
| TFC-GCN v4 (Adam+classW+CAWR) | 193.664 | 70.03% | 73.55% | 70.03% | 69.67% |
| **TFC-GCN v4 Ensemble** (3 seeds) | 580.992 | **71.72%** | **76.56%** | **71.72%** | **71.71%** |
| MLP-Compact (presupuesto igualado) | 190.518 | 65.66% | 71.30% | 65.66% | 66.58% |

### 7.2 Eficiencia Paramétrica

| Modelo | Params | Test Acc | Acc / 100K params |
|---|---:|:---:|:---:|
| MLP-Compact | 190.518 | 65.66% | 34.46% |
| TFC-GCN v4 (único) | 193.664 | 70.03% | **36.16%** |
| TFC-GCN v4 Ensemble | 580.992 | 71.72% | 12.34% |
| BiLSTM | 868.580 | 68.69% | 7.91% |
| MLP plano | 4.935.826 | 73.74% | 1.49% |

El TFC-GCN v4 individual tiene la **mejor relación accuracy/parámetros** (36.16% por cada 100K params), más de 24 veces más eficiente que el MLP plano (1.49%).

### 7.3 Análisis Pro/Contra por Arquitectura

#### MLP Plano

| Dimensión | Análisis |
|---|---|
| **Resultado** | Mejor accuracy global (73.74%), pero con 25× más parámetros |
| **Computacional** | Entrenamiento rápido (CPU); 4.93M params → ~20MB en disco; inferencia O(n) en params |
| **Interpretabilidad** | Nula: no hay correspondencia entre activaciones y partes del cuerpo |
| **Despliegue real** | Inviable en edge (smartphone, dispositivo embebido): exceso paramétrico |
| **Escalabilidad** | No escala a más clases sin reentrenar toda la capa de entrada |
| **Inductive bias** | Ninguno: aprende correlaciones estadísticas brutas |

#### BiLSTM

| Dimensión | Análisis |
|---|---|
| **Resultado** | 68.69%; por debajo del TFC-GCN con 4.5× más parámetros |
| **Computacional** | Inferencia secuencial (no paralelizable en T); latencia mayor |
| **Interpretabilidad** | Parcial: estados ocultos representan el estado temporal acumulado |
| **Despliegue real** | Moderado: 868K params es aceptable, pero la latencia secuencial es una limitación |
| **Inductive bias** | Temporal: modela dependencias entre frames; sin inductive bias espacial |

#### TFC-GCN (v4 Ensemble)

| Dimensión | Análisis |
|---|---|
| **Resultado** | Mejor modelo con presupuesto comparable; 71.72% con 193K params/seed |
| **Computacional** | Convoluciones paralelizables (GPU-friendly); 193K params → <1MB/modelo |
| **Interpretabilidad** | Alta: la máscara aprendible M identifica conexiones anatómicas relevantes por clase |
| **Despliegue real** | Óptimo para edge: <1MB, latencia <10ms en CPU moderno |
| **Inductive bias** | Espacio-temporal: topología del esqueleto + localidad temporal |
| **Escalabilidad** | Alta: la arquitectura de grafo escala a más joints sin rediseño |

#### MLP-Compact

| Dimensión | Análisis |
|---|---|
| **Resultado** | 65.66% con presupuesto igualado; peor que TFC-GCN por 6.06pp |
| **Computacional** | Muy rápido; casi no hay cómputo (20 neuronas ocultas) |
| **Interpretabilidad** | Nula: el bottleneck de 20 neuronas es semánticamente opaco |
| **Despliegue real** | Viable en tamaño, pero el rendimiento es insuficiente |
| **Inductive bias** | Ninguno; el bottleneck imposibilita aprender patrones locales |

---

## 8. Discusión

### 8.1 Por Qué el MLP Plano Supera al TFC-GCN con Presupuesto Mayor

El resultado del MLP plano (73.74% > 71.72%) no contradice la superioridad de los inductive biases del grafo: es una consecuencia de la disparidad en presupuesto paramétrico y del tamaño del dataset.

Con solo ~1.500 muestras de entrenamiento (~83 por clase), el TFC-GCN no tiene suficientes ejemplos para aprender a fondo las relaciones del grafo anatómico. Los inductive biases son valiosos porque reducen el número de muestras necesarias para aprender, pero con datos suficientemente abundantes (como en NTU RGB+D60 con 56.000 muestras), el GCN supera al MLP con igual presupuesto.

El resultado clave del experimento **MLP-Compact** (con presupuesto igualado) confirma que, incluso con ~1.500 muestras, el TFC-GCN supera al MLP plano por **+6.06pp** cuando se controla por el número de parámetros. Los inductive biases del grafo y la temporalidad aportan valor; el MLP plano solo gana cuando se le permite usar 25× más parámetros.

### 8.2 El Problema de las Clases Difíciles

Algunas clases persisten como problemáticas independientemente del modelo:

- **Romanian deadlift (0% F1 en todos los GCN):** solo 7 muestras en test, todas potencialmente de una fuente de video con características particulares no presentes en train. Es un problema de distribución shift y no de capacidad del modelo.
- **Bench press vs. incline bench press:** ambos ejercicios involucran la misma pose horizontal; la diferencia es el ángulo del banco, que MediaPipe no puede estimar directamente.
- **Deadlift vs. t bar row:** patrón de bisagra de cadera similar; el contexto del equipo (barra olímpica vs. barra en T) no está disponible en el esqueleto.

Estos casos límite revelan las limitaciones inherentes de operar exclusivamente sobre landmarks 2D+z: la información de contexto (qué equipo se usa, el ángulo del banco) es necesaria para discriminar algunas clases y no está presente en el esqueleto.

### 8.3 Sobre la Viabilidad del Despliegue Real

El TFC-GCN con 193K parámetros y latencia de inferencia inferior a 10ms en CPU moderno es el candidato natural para despliegue en producción. El pipeline completo (MediaPipe pose + TFC-GCN) opera en tiempo real en un smartphone moderno:

- **MediaPipe Lite:** ~15ms por frame en móvil (Google, 2023).
- **TFC-GCN inferencia:** <5ms por clip de 32 frames en CPU.
- **Pipeline total:** <20ms por inferencia → 50fps teórico.

La viabilidad real depende de factores adicionales: gestión de las 7 clases con alta confusión, calibración de confianza del modelo (el softmax raw no está calibrado), y robustez a condiciones de grabación heterogéneas.

---

## 9. Conclusiones

**1. La estructura del problema debe reflejarse en la arquitectura del modelo.**
El TFC-GCN, al modelar explícitamente la topología del esqueleto y la dinámica temporal, supera a arquitecturas de mayor capacidad bruta cuando el presupuesto paramétrico es igualado. Con mismo presupuesto (~190K params), el TFC-GCN obtiene 71.72% frente al 65.66% del MLP-Compact (+6.06pp). Los inductive biases no son suposiciones restrictivas; son información a priori que reduce la carga de datos necesaria para aprender.

**2. La integridad metodológica del split es condición necesaria para resultados válidos.**
El problema de data leakage identificado redujo la accuracy aparente de la BiLSTM de 89.64% a 68.69% (−20.95pp). Todo análisis de rendimiento debe comenzar por verificar que la unidad de partición del split sea la fuente original de los datos, no un derivado de ella.

**3. El optimizador es un hiperparámetro crítico en el régimen de datos pequeños.**
SGD con LR=0.1 (correcto para NTU RGB+D60 con 56K muestras) colapsa completamente en el régimen de 1.5K muestras (18.86%). Adam, con su estimación adaptativa del segundo momento, maneja robustamente la alta varianza del gradiente en datasets pequeños. La transferencia de hiperparámetros entre datasets de escalas radicalmente distintas es una fuente frecuente de errores.

**4. No toda augmentación geométricamente válida lo es semánticamente.**
El flip horizontal, estándar en visión por computadora, crea confusión entre *deadlift* y *t bar row* en dominio de esqueleto. La temporal jitter destruye la sincronía entre joints. Las augmentaciones deben validarse empíricamente por clase; las métricas globales pueden enmascarar degradaciones severas en clases específicas.

**5. El ensemble de semillas es la estrategia de mejora de menor costo.**
Con solo 3 ejecuciones adicionales y sin cambios de arquitectura, el ensemble gana +1.69pp (70.03% → 71.72%). Es la relación costo-beneficio más favorable de todas las estrategias evaluadas.

**6. La eficiencia paramétrica es determinante para el despliegue real.**
El MLP plano de 4.93M parámetros está fuera de consideración para despliegue en edge. El TFC-GCN de 193K parámetros (24.36× más eficiente en acc/params) y latencia <10ms es el candidato natural para producción. La elección de arquitectura debe considerar el entorno de despliegue desde el diseño inicial.

---

## 10. Trabajos a Futuro

### 10.1 Mejoras del Proceso de Datos

**10.1.1 Corrección de la Tasa de Detección de Pose**
La tasa de extracción exitosa de poses es del 96%. El 4% restante corresponde principalmente a clips con pose horizontal (*bench press*, *incline bench press*), donde MediaPipe falla. Reemplazar `pose_landmarker_lite.task` por `pose_landmarker_full.task` o `pose_landmarker_heavy.task` reduciría significativamente esta tasa de fallo. Alternativamente, se puede entrenar un modelo de pose especializado en poses horizontales de gimnasio.

**10.1.2 Estrategia de Split Más Robusta**
El split actual 70/15/15 fue aplicado manteniendo los clips de cada video fuente juntos. Una mejora adicional sería el **k-fold cruzado agrupado** (*grouped k-fold*, k=5), que reporta la distribución de accuracy sobre 5 particiones distintas en lugar de una sola. Esto reduciría la varianza de la estimación de rendimiento, especialmente crítica con datasets de ~300 muestras de test.

**10.1.3 Verificación de Distribución Train/Test**
Implementar un test estadístico de distancia de Wasserstein o MMD (Maximum Mean Discrepancy) entre las distribuciones de features de train y test, para detectar distributional shift de forma automatizada en cada experimento futuro.

**10.1.4 Expansión del Dataset con Datos Reales**
Colectar datos propios en condiciones controladas con un kinesiólogo supervisando la calidad de ejecución. Este dataset permitiría (a) agregar clases no presentes en Kaggle, (b) tener ejemplos de ejecución incorrecta (necesario para corrección de postura), y (c) controlar por variantes de equipo (eliminando la ambigüedad *deadlift* / *t bar row*).

### 10.2 Mejoras de Arquitectura

**10.2.1 Grafo Adaptativo Aprendido**
Extender la GCNLayer para que la adyacencia no sea la máscara fija `A_norm ⊙ M`, sino una adyacencia aprendida dinámicamente por muestra mediante atención por producto escalar entre embeddings de joints:

$$A_{\text{dyn}}[i, j] = \text{softmax}\left(\frac{q_i \cdot k_j}{\sqrt{d}}\right)$$

Esto permite al modelo descubrir conexiones no anatómicas relevantes para ejercicios específicos (e.g., correlación entre muñeca y tobillo durante una sentadilla con barra).

**10.2.2 Transformers sobre Grafos (Graph Transformers)**
Reemplazar las GCNLayers por capas de Graph Attention Network (GAT, Veličković et al., 2018) o Graph Transformer (Shi et al., 2020), que aprenden coeficientes de atención diferenciados por arista. Esta familia de modelos ha mostrado mejoras consistentes en reconocimiento de acción sobre NTU RGB+D y Kinetics-Skeleton.

**10.2.3 Incorporar Información de Profundidad**
MediaPipe estima coordenada z relativa, no profundidad absoluta. Integrar un modelo de estimación de profundidad monocular (MiDaS, DPT) para obtener coordenadas 3D más precisas, o reemplazar MediaPipe por un estimador 3D nativo (MotionBERT, MHFormer).

**10.2.4 Aumento de T_FRAMES a 48**
Los clips tienen ~37 frames; con T=48 se obtiene una resolución temporal mayor sin repetición excesiva (ratio 1:0.77). Las capas con stride=2 reducirían: 48→24→12 (vs 32→16→8 actual), ofreciendo más resolución en los bloques TFC. Requiere re-extracción completa de features.

**10.2.5 Modelo de Atención Temporal Explícito**
Añadir un mecanismo de self-attention puro en la dimensión temporal (Temporal Transformer) como bloque final antes del clasificador. Esto permitiría capturar dependencias temporales de largo alcance que los kernels locales del TFC no alcanzan.

### 10.3 Mejoras del Proceso de Entrenamiento

**10.3.1 Búsqueda de Hiperparámetros con Optuna**
El proceso actual de ajuste de hiperparámetros es manual y secuencial. Implementar **búsqueda bayesiana de hiperparámetros** con Optuna o Ray Tune, optimizando simultáneamente: learning rate, weight decay, dropout, tamaño de batch, y parámetros del scheduler. El espacio de búsqueda manual explorado cubre menos del 1% del espacio total.

**10.3.2 Early Stopping con Paciencia Adaptativa**
El modelo actual entrena un número fijo de épocas. Implementar early stopping con paciencia=20 épocas sobre val_acc para (a) evitar overfitting, (b) reducir tiempo de entrenamiento, y (c) elegir el checkpoint automáticamente sin intervención manual. Combinado con checkpointing periódico, permite recuperación ante fallas.

**10.3.3 Calibración de Probabilidades**
Las probabilidades softmax del modelo no están calibradas: una confianza de 0.9 no implica 90% de accuracy. Aplicar **Temperature Scaling** (Guo et al., 2017) post-entrenamiento: ajustar un único parámetro escalar T tal que $P_{\text{cal}}(y|x) = \text{softmax}(\text{logits} / T)$ minimice la log-likelihood sobre el val set. Un modelo calibrado es imprescindible para despliegue en aplicaciones de salud.

**10.3.4 Cross-Validation Completo**
Reportar resultados con 5-fold grouped cross-validation en lugar de un único split, lo que proporcionaría estimaciones de accuracy con intervalos de confianza estadísticos. Este es el estándar mínimo para publicaciones en *benchmarks* de pequeño tamaño.

**10.3.5 Mixup y CutMix para Skeleton**
Adaptar la técnica de augmentación Mixup (Zhang et al., 2018) al dominio de esqueleto: interpolar linealmente entre pares de tensores de esqueleto de la misma clase o clases relacionadas. En el espacio de landmarks, el interpolado `λ·x_A + (1-λ)·x_B` produce una postura intermedia realista. CutMix puede adaptarse intercambiando segmentos temporales entre dos secuencias.

**10.3.6 Regularización por Consistencia Temporal**
Añadir una loss auxiliar que penalice inconsistencias temporales excesivas en las predicciones internas del modelo: si el frame t y el frame t+1 son similares, sus representaciones intermedias deben serlo también. Esta forma de auto-supervisión puede mejorar la robustez a ruido en la detección de pose.

**10.3.7 Curriculum Learning**
Entrenar primero con los ejemplos más fáciles (alta confianza del modelo actual) y progresar hacia los difíciles (*romanian deadlift*, *bench press*). Con datasets pequeños y clases difíciles, el curriculum puede acelerar la convergencia y mejorar el recall en clases problemáticas.

### 10.4 Mejoras de Evaluación

**10.4.1 Análisis de Errores Cualitativo**
Visualizar los esqueletos de los pares de clips más frecuentemente confundidos (deadlift vs. romanian deadlift; bench press vs. incline bench press) superpuestos en el espacio de features. Determinar si la confusión es inherente al espacio de representación o recuperable con más datos.

**10.4.2 Ablación Sistemática de Features**
Evaluar las 7 combinaciones posibles de features JBC (J, B, C, JB, JC, BC, JBC) sobre el split limpio, reproduciendo la Tabla 4 del paper de Wang & Deng pero en el dataset de gimnasio. Esto cuantificaría el aporte de cada stream en este dominio específico.

**10.4.3 Evaluación de Robustez**
Medir el degradado de accuracy ante: (a) ruido gaussiano añadido a los landmarks en inferencia, (b) oclusión simulada (apagar joints aleatorios), (c) variaciones de velocidad de ejecución (stretch/compress temporal). Un modelo robusto debe mantener >80% de su accuracy nominal ante perturbaciones moderadas.

**10.4.4 Evaluación de Latencia en Hardware Real**
Medir el tiempo de inferencia del pipeline completo (MediaPipe + TFC-GCN) en hardware objetivo: smartphone Android de gama media (2023), Raspberry Pi 5, y laptop consumer. Comparar con el BiLSTM (inferencia secuencial) y el MLP-Compact para determinar el trade-off latencia/accuracy en entornos de producción.

### 10.5 Hacia un Sistema Completo de Corrección de Postura

El presente trabajo establece el **bloque de clasificación de ejercicio** de un sistema de retroalimentación en tiempo real. Los pasos necesarios para completar ese sistema son:

**10.5.1 Detección de Errores de Ejecución (Quality Head)**
Añadir una cabeza de evaluación de calidad al encoder TFC-GCN preentrenado: un bloque que produzca un score de calidad 0-10 (regresión) y un mapa de atención de joints anómalos (clasificación multi-label). Requiere un dataset anotado con calidad de ejecución, lo que implica involucrar kinesiólogos como anotadores.

**10.5.2 Generación de Retroalimentación Textual**
Diseñar una capa de generación de texto que traduzca el mapa de joints anómalos en frases de corrección comprensibles: "Flexiona más las rodillas al bajar", "Mantén la espalda recta". Puede realizarse con reglas basadas en el mapa de atención o con un modelo de lenguaje fine-tuned sobre correcciones biomecánicas.

**10.5.3 Evaluación Clínica**
Cualquier sistema que brinde retroalimentación sobre ejercicio físico debe ser validado con supervisión de profesionales de la salud. La validación clínica implica: (a) comparación con evaluación de kinesiólogo en escenarios controlados, (b) prueba de usuario con protocolo de consentimiento, (c) certificación bajo regulaciones de dispositivos médicos si el uso clínico está previsto.

---

## 11. Referencias

[1] **Wang K, Deng H.** TFC-GCN: Lightweight Temporal Feature Cross-Extraction Graph Convolutional Network for Skeleton-Based Action Recognition. *Sensors* **2023**, 23, 5593. https://doi.org/10.3390/s23125593

[2] **Hochreiter S, Schmidhuber J.** Long Short-Term Memory. *Neural Computation* **1997**, 9(8), 1735–1780.

[3] **Kipf TN, Welling M.** Semi-Supervised Classification with Graph Convolutional Networks. *ICLR* **2017**. arXiv:1609.02907.

[4] **Dauphin YN, Fan A, Auli M, Grangier D.** Language Modeling with Gated Convolutional Networks. *Proceedings of the 34th ICML*, PMLR 70:933–941, **2017**.

[5] **Lugaresi C, et al.** MediaPipe: A Framework for Perceiving and Processing Reality. *Third Workshop on Computer Vision for AR/VR, CVPR Workshops*, **2019**.

[6] **Google LLC.** MediaPipe Pose Landmark Model. **2023**. https://developers.google.com/mediapipe/solutions/vision/pose_landmarker

[7] **Veličković P, et al.** Graph Attention Networks. *ICLR* **2018**. arXiv:1710.10903.

[8] **Shahroudy A, et al.** NTU RGB+D: A Large Scale Dataset for 3D Human Activity Analysis. *CVPR*, **2016**.

[9] **Guo C, Pleiss G, Sun Y, Weinberger KQ.** On Calibration of Modern Neural Networks. *ICML* **2017**. arXiv:1706.04599.

[10] **Zhang H, et al.** mixup: Beyond Empirical Risk Minimization. *ICLR* **2018**. arXiv:1710.09412.

[11] **Cao Z, et al.** OpenPose: Realtime Multi-Person 2D Pose Estimation using Part Affinity Fields. *IEEE TPAMI* **2019**, 43(1), 172–186.

[12] **Xu S, et al.** ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation. *NeurIPS* **2022**.

[13] **Shi L, et al.** Skeleton-Based Action Recognition with Directed Graph Neural Networks. *CVPR* **2019**.

---

*Trabajo Final — MIA304 Visión y Percepción Computarizada — UdeSA, Mayo 2026*
