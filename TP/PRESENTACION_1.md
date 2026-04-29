# Primera Presentación: Clasificación de Ejercicios de Gimnasio

**Materia:** Visión y Percepción Computarizada (MIA304) — Maestría en IA, UdeSA  
**Autor:** Matías Caccia  
**Email:** mcaccia@udesa.edu.ar  
**Fecha:** Abril 2026

> Este documento describe los puntos a abordar en la primera presentación del trabajo final, las ideas para armar cada diapositiva, y el flujo narrativo recomendado. El estado del trabajo al momento de esta presentación llega hasta la extracción de poses y los primeros resultados con una arquitectura CNN+LSTM. La comparación de múltiples arquitecturas queda planteada como trabajo a futuro.

---

## Narrativa General

El hilo conductor de la presentación es el siguiente:

> "Queremos que una computadora pueda ver un video corto de alguien haciendo ejercicio y decir automáticamente qué ejercicio es. Para lograrlo, decidimos no trabajar con los píxeles crudos del video, sino con el movimiento del cuerpo. Vamos a contarles cómo construimos el dataset, cómo detectamos las personas y extrajimos sus posturas, qué primera arquitectura implementamos y qué resultados obtuvimos. Al final, les mostramos el pipeline de extracción de posturas que dejamos listo para seguir explorando distintas redes."

El cierre de la presentación NO debe ser "listo, 87% de accuracy". Debe ser: **"implementamos la extracción de posturas y una primera arquitectura que nos da una línea base sólida; el próximo paso es usar esas posturas con distintas redes para ver cuál performa mejor"**.

---

## DIAPOSITIVA 1 — Portada

**Título:** Clasificación de Ejercicios de Gimnasio desde Video  
**Subtítulo:** Detección de personas, extracción de posturas y primera arquitectura CNN+LSTM  
**Curso:** MIA304 Visión y Percepción Computarizada — Maestría en Inteligencia Artificial, UdeSA  
**Autor / Fecha**

### Ideas visuales:
- Composición con tres elementos yuxtapuestos: frame de video crudo → esqueleto superpuesto → predicción "squat"
- O bien: collage de varios ejercicios con su esqueleto encima (squat, deadlift, push-up)
- Estilo limpio, oscuro, que sugiera tecnología aplicada

---

## DIAPOSITIVA 2 — Motivación y El Problema

### Qué contar:

> "El problema que queremos resolver es: dado un clip de video de alguien haciendo ejercicio en un gimnasio, que el sistema diga automáticamente qué ejercicio es."

**¿Por qué es difícil?**

> "Para una computadora, un video es solo una secuencia de grillas de píxeles. No 've' un squat: ve millones de números que cambian con el tiempo. La pregunta es qué representación del movimiento le conviene usar."

**¿Por qué no usar CNN directamente sobre los frames?**

> "Podríamos hacer una red convolucional sobre el video crudo. El problema: el modelo aprende el fondo, la ropa, la iluminación. Si cambia el gimnasio, se confunde. Si una persona usa remera blanca en lugar de negra, falla. Necesita órdenes de magnitud más datos y cómputo."

> "Nuestra propuesta es más elegante: **no miramos los píxeles, miramos el movimiento del cuerpo**."

### Ideas visuales:
- Dos columnas: izquierda = frame de video crudo con toda la 'basura' visual (fondo, ropa, sombras). Derecha = solo el esqueleto de puntos.
- Pregunta retórica en el slide: "¿Cuál es más informativo para reconocer el ejercicio?"

---

## DIAPOSITIVA 3 — La Idea del Proyecto: Enfoque Basado en Esqueleto

### Qué contar:

> "La idea fundamental es la misma que usa un kinesiólogo cuando evalúa a un paciente: no necesita ver la ropa ni el gimnasio. Solo necesita ver cómo se mueve el cuerpo."

**El muñeco articulado:**

> "Imaginen un muñeco de palos con 33 puntos de articulación: nariz, hombros, codos, muñecas, caderas, rodillas, tobillos. Si grabo cómo se mueve ese muñeco durante 1.5 segundos, tengo toda la información para reconocer un squat o un deadlift. La ropa, el fondo, la iluminación: nada de eso importa."

**El pipeline que construimos:**

```
Video MP4  →  Detectar persona  →  Extraer 33 puntos  →  Red neuronal  →  Clase
```

> "Esta presentación cubre las primeras tres etapas: detectar a la persona, extraer sus puntos articulares a lo largo del tiempo, y entrenar una primera red que clasifique esas secuencias."

### Ideas visuales:
- Flecha o pipeline horizontal con íconos: cámara → figura humana con puntos → grafo/red → etiqueta
- Animación de 4 frames: frame original → bounding box de persona → landmarks superpuestos → solo el esqueleto

---

## DIAPOSITIVA 4 — El Dataset

### Qué contar:

**El dataset:**

> "Usamos el Gym Exercises Video Dataset de Kaggle. Contiene **3.088 videos** cortos de 18 tipos de ejercicios: squat, deadlift, bench press, pull-up, plank, y 13 más. Cada video dura ~1.5 segundos a 25 fps — exactamente una repetición del ejercicio."

**El desbalance:**

> "Al explorar el dataset encontramos un problema: no todas las clases tienen la misma cantidad de videos. El plank tiene 263 videos, el deadlift solo 123 — más del doble."

> "Si entrenamos con este desbalance, el modelo aprende que 'apostar por las clases con más ejemplos' funciona bien. No aprende a distinguir — aprende a adivinar las clases frecuentes."

**La solución:**

> "Aplicamos **undersample**: recortamos todas las clases al mínimo de 123 videos. Perdemos 874 videos, pero ganamos un modelo que aprende equitativamente las 18 clases."

**Los splits:**

> "Dividimos el dataset estratificado en 70% train (1.548 videos), 15% validación (324) y 15% test (342). Los splits se fijan con semilla para reproducibilidad."

### Datos clave del dataset:

| | Valor |
|---|---|
| Videos totales | 3.088 |
| Clases | 18 ejercicios |
| Duración promedio | ~1.48 s · 25 fps · 1280×720 |
| Estrategia de balanceo | Undersample a 123/clase |
| Videos usados | 2.214 |
| Train / Val / Test | 1.548 / 324 / 342 |

### Ideas visuales:
- Gráfico de barras horizontal: distribución original de los 18 ejercicios (plank arriba, deadlift abajo). Usar imagen `processed_data/analysis/01_distribution_original.png`.
- Luego mostrar `07_before_after_balance.png`: antes vs. después del undersample.
- Pie chart del split `08_splits_pie.png`.

---

## DIAPOSITIVA 5 — Detección de Personas y Extracción de Poses

### Qué contar:

**Herramienta:**

> "Para detectar a la persona y extraer sus puntos articulares usamos **MediaPipe PoseLandmarker** de Google, en su versión Tasks API (0.10.33). MediaPipe combina detección de persona y estimación de pose en un único modelo ligero."

**Qué detecta:**

> "MediaPipe detecta **33 landmarks** por frame: nariz, ojos, orejas, hombros, codos, muñecas, caderas, rodillas, tobillos, y puntos de mano y pie. Cada landmark tiene coordenadas (x, y, z) normalizadas respecto al frame."

**Muestreo temporal:**

> "Cada video tiene ~37 frames. Muestreamos **32 frames equidistantes** con linspace para tener una representación uniforme del movimiento, independientemente de pequeñas variaciones de duración."

**Tasa de éxito:**

> "De 2.214 videos, MediaPipe detectó correctamente la pose en **2.126 (96%)**. Los videos que fallan son principalmente aquellos donde la persona está recostada (bench press, incline bench press) — posturas donde la detección full-body es más difícil."

### Ideas visuales:
- Imagen side-by-side: frame original + esqueleto superpuesto con los 33 puntos y sus conexiones (usar screenshots de `landmark_viz/`).
- Gráfico de tasa de detección por clase `09_detection_rate.png` — mostrar que bench press e incline bench press tienen mayor tasa de fallo.
- Diagrama de los 33 landmarks de MediaPipe con sus nombres.

---

## DIAPOSITIVA 6 — Las Features: Del Esqueleto al Tensor

### Qué contar:

> "Tener los 33 puntos en coordenadas absolutas no es suficiente. Dos personas haciendo el mismo ejercicio pero de distinta estatura, o filmadas a distintas distancias, tendrán coordenadas completamente diferentes. Necesitamos representaciones **invariantes** a posición y escala."

> "Calculamos tres tipos de features a partir del esqueleto, que juntas describen completamente la pose y el movimiento:"

---

**Feature J — Posición relativa al centro del cuerpo**

> "Restamos el punto medio entre las caderas a cada joint. Así, independientemente de dónde esté la persona en el frame, el esqueleto queda centrado en sí mismo."

> "Matemáticamente: J[i] = posición_joint[i] − punto_medio_caderas"

---

**Feature B — Vector de hueso (geometría de la pose)**

> "Para cada joint, calculamos el vector que lo conecta con su articulación padre en el árbol del esqueleto. Captura la geometría de la pose: qué ángulo tiene el codo, si la rodilla está flexionada."

> "Si el brazo está estirado, el vector del codo apunta hacia abajo. Si está levantado, apunta hacia arriba."

---

**Feature C — Desplazamiento temporal (dinámica del movimiento)**

> "J y B describen la postura, pero no el movimiento. Un squat a mitad de recorrido se ve igual bajando que subiendo."

> "C captura la velocidad relativa: posición del joint en el frame anterior respecto al centro del cuerpo en el siguiente. Codifica *hacia dónde y qué tan rápido* se mueve cada punto."

---

**El tensor resultante:**

> "Por cada video obtenemos un tensor de shape **(9, 32, 33)**: 9 canales (3 para J, 3 para B, 3 para C), 32 frames temporales, 33 joints. Es como una 'fotografía 3D del movimiento' en formato numérico."

> "J + B + C son como tres idiomas distintos que describen el mismo gesto: posición, forma, velocidad. La red aprende a leerlos simultáneamente."

### Ideas visuales:
- Diagrama de tres columnas, una por feature, con fórmula y analogía corta.
- Visualización del tensor (9,32,33) como un cubo con etiquetas en cada dimensión.
- Mostrar `10_feature_distributions.png`: distribución de cada canal para ver las escalas distintas — motivar la normalización z-score más adelante.

---

## DIAPOSITIVA 7 — Primera Arquitectura: CNN + LSTM

### Qué contar:

> "Con el tensor de poses extraído, necesitamos una red que aprenda a clasificar esas secuencias. Para esta primera arquitectura elegimos un enfoque clásico para secuencias: **LSTM**."

**¿Por qué LSTM?**

> "Los ejercicios son secuencias temporales. Un squat tiene fases: bajada, punto más bajo, subida. El LSTM está diseñado para capturar dependencias a lo largo del tiempo: puede 'recordar' cómo empezó el movimiento mientras procesa el final."

**Arquitectura:**

> "Primero proyectamos los features de cada frame con una capa lineal (que actúa como un CNN 1D en el tiempo). Luego el LSTM bidireccional procesa la secuencia completa en ambas direcciones — pasado hacia adelante y futuro hacia atrás — para tener contexto completo."

```
Entrada (9, 32, 33)
      ↓
Flatten por frame → (32, 297)     ← 9 canales × 33 joints
      ↓
Embedding lineal → (32, 256)
      ↓
BiLSTM bidireccional (2 capas)
      ↓
Estado final → (512)
      ↓
Dropout(0.5) → FC → 18 clases
```

**Parámetros:** ~868.000 (~0.87M)

### Ideas visuales:
- Diagrama de la arquitectura con las capas en secuencia vertical.
- Analogía del LSTM: "como un lector que lee el ejercicio de izquierda a derecha Y de derecha a izquierda para entenderlo mejor".
- Comparar tamaño del modelo (868K params) con alternativas más grandes.

---

## DIAPOSITIVA 8 — Entrenamiento

### Qué contar:

> "El entrenamiento usa Adam como optimizador, con learning rate 1e-3, durante 100 épocas. Aplicamos augmentation básico: flip temporal (invertir el orden de los frames con probabilidad 50%) y ruido gaussiano (σ=0.01) para regularizar."

> "Un detalle crítico: las 9 features tienen escalas muy distintas. Sin normalización, los gradientes de las features de mayor magnitud dominan el entrenamiento. Normalizamos cada canal con z-score calculado sobre el conjunto de train."

**Configuración:**

| Hiperparámetro | Valor |
|---|---|
| Optimizador | Adam (lr=1e-3) |
| Épocas | 100 |
| Batch size | 32 |
| Normalización | Z-score por canal (calculada sobre train) |
| Augmentation | Flip temporal (50%) + ruido σ=0.01 |
| Dropout | 0.5 |

### Ideas visuales:
- Curvas de entrenamiento (loss y accuracy por época) del BiLSTM.
- Highlight de la época de mejor val accuracy.

---

## DIAPOSITIVA 9 — Resultados de la Primera Arquitectura

### Qué contar:

> "Los resultados del BiLSTM sobre el test set son:"

| Métrica | Valor |
|---|---|
| **Accuracy** | **89.64%** |
| Precision (weighted) | 90.03% |
| Recall (weighted) | 89.64% |
| F1-Score (weighted) | 89.61% |
| Mejor val accuracy | 92.21% (época 90) |

> "El modelo clasifica correctamente casi **9 de cada 10 videos** con solo una arquitectura LSTM estándar sobre las features de esqueleto."

**Clases fáciles y difíciles:**

> "Las clases más fáciles son leg extension, leg raises, lateral raise — movimientos muy distintos entre sí. Las más difíciles son incline bench press y deadlift vs. romanian deadlift — ejercicios con patrones de esqueleto muy similares."

> "Importante: **los errores son biomecánicamente interpretables**. El modelo no confunde un squat con un curl — confunde ejercicios que genuinamente se parecen en el espacio del esqueleto."

### Ideas visuales:
- Mostrar la confusion matrix del BiLSTM.
- Destacar la diagonal fuerte (buena separabilidad general).
- Resaltar los bloques de confusión entre clases parecidas: deadlift ↔ romanian deadlift, bench press ↔ incline bench press.

---

## DIAPOSITIVA 10 — Lo que Aprendimos hasta Acá

### Qué contar:

> "Antes de hablar del plan a futuro, queremos resaltar tres aprendizajes concretos de esta primera etapa:"

**1. La representación importa más que el modelo**

> "El mayor impacto en los resultados no vino de la arquitectura sino de las features. J + B + C codifican el movimiento de forma complementaria: quien solo usó posición absoluta (sin B ni C) tuvo peores resultados. La ingeniería de features sigue siendo fundamental."

**2. La normalización es imprescindible**

> "Sin normalización z-score por canal, el entrenamiento no converge correctamente. Las 9 features tienen escalas muy distintas — sin normalizar, los gradientes se dominan entre sí. Este tipo de detalle de implementación marca la diferencia entre 50% y 90% de accuracy."

**3. Las limitaciones del sensor afectan las clases**

> "MediaPipe falla en detectar poses cuando la persona está recostada. Bench press e incline bench press tienen 12% y 13% de fallo respectivamente. Esto impacta directamente en el rendimiento del modelo en esas clases. La calidad del dato de entrada es el cuello de botella real."

---

## DIAPOSITIVA 11 — El Pipeline de Extracción de Poses: Listo para Escalar

### Qué contar:

> "Un resultado importante de esta primera etapa es que dejamos construido un **pipeline completo y reproducible de extracción de poses**. Esto es el insumo que va a alimentar cualquier red que queramos probar de acá en adelante."

**El pipeline:**

```
Videos MP4  →  MediaPipe (33 landmarks)  →  Features J/B/C  →  Tensor (9,32,33)
  2.214           96% éxito                  3 tipos de info      ~37 KB/video
  videos          detección                                        ~77 MB total
```

> "El pipeline está implementado en `02_extract_pose.py` y es completamente reproducible. Una vez que tenemos el tensor (9,32,33) por video, podemos conectar cualquier arquitectura neuronal en la salida."

> "Esto es exactamente lo que vamos a hacer a continuación."

### Ideas visuales:
- Diagrama de cajas del pipeline de extracción.
- Mostrar que el tensor (9,32,33) es el "conector" entre la extracción y cualquier red.
- Imagen del esqueleto promedio del dataset `11_mean_skeleton.png` y el heatmap de varianza temporal `12_temporal_variance.png` — para mostrar qué captura el pipeline.

---

## DIAPOSITIVA 12 — Plan a Futuro: Explorando Distintas Arquitecturas

### Qué contar:

> "Con el pipeline de extracción listo y una primera línea base establecida (~90% con BiLSTM), el siguiente paso natural es preguntarnos: **¿qué arquitectura saca mejor partido de las features de esqueleto?**"

> "Tenemos tres candidatas con enfoques muy distintos al problema:"

---

**Alternativa 1 — MLP (sin estructura)**

> "Una red fully connected que no asume ninguna estructura en los datos. Trata cada feature como independiente. Es la cota inferior teórica: si el MLP clasifica bien, quiere decir que la información está en los features mismos, no en cómo los conectamos."

---

**Alternativa 2 — LSTM / BiLSTM (estructura temporal)**

> "Nuestra primera arquitectura. Modela las dependencias temporales entre frames pero no las relaciones espaciales entre joints. Sabe que el codo viene 'después' de cierta posición de hombro, pero no sabe que el codo está *conectado* al hombro."

---

**Alternativa 3 — TFC-GCN (estructura de grafo espacio-temporal)**

> "La arquitectura del paper de Wang & Deng (Sensors, 2023). Modela los joints como nodos de un grafo con conexiones anatómicas (el codo está conectado al hombro, no al tobillo). Agrega además un módulo de atención espacio-temporal para enfocarse en los joints más informativos por clase."

---

**La pregunta:**

> "¿El grafo anatómico aporta algo real frente a la simple secuencia temporal? ¿O con T=32 frames y ~1.5K muestras de train, el LSTM ya captura todo lo necesario? Eso es exactamente lo que vamos a medir."

### Ideas visuales:
- Tabla comparativa de las tres arquitecturas: qué estructura asume, parámetros esperados.
- Diagrama conceptual de cada enfoque: MLP (puntos independientes), LSTM (flecha temporal), GCN (grafo con conexiones entre joints).
- Pregunta destacada en el slide: "¿Importa modelar el grafo del esqueleto?"

---

## DIAPOSITIVA 13 — Conclusión

### Qué contar:

> "Resumiendo lo que logramos en esta primera etapa:"

**1. Construimos el dataset**
> "2.214 videos balanceados, 18 clases, splits reproducibles."

**2. Implementamos la extracción de poses**
> "Pipeline MediaPipe que procesa cada video y genera el tensor (9,32,33) con features J, B y C. 96% de tasa de éxito."

**3. Establecimos una primera línea base**
> "BiLSTM sobre features de esqueleto: **89.64% de accuracy** en test con ~870K parámetros."

**4. Dejamos el pipeline listo para escalar**
> "El tensor de poses es el insumo para cualquier arquitectura. El próximo paso es comparar MLP, LSTM y TFC-GCN en las mismas condiciones para entender qué aporta cada tipo de estructura."

### Ideas visuales:
- Lista de checkmarks con los cuatro logros.
- Imagen final: el pipeline completo con la incógnita del "próximo paso" resaltada.

---

## Notas para Armar la Presentación

### Estructura de slides sugerida

| # | Slide | Tiempo estimado |
|---|---|---|
| 1 | Portada | 30 seg |
| 2 | Motivación y el problema | 2 min |
| 3 | La idea del proyecto (enfoque de esqueleto) | 2 min |
| 4 | El dataset | 3 min |
| 5 | Detección de personas y extracción de poses | 3 min |
| 6 | Las features J, B, C | 3 min |
| 7 | Primera arquitectura: CNN + LSTM | 2 min |
| 8 | Entrenamiento | 1.5 min |
| 9 | Resultados | 2 min |
| 10 | Lo que aprendimos | 1.5 min |
| 11 | El pipeline listo para escalar | 1.5 min |
| 12 | Plan a futuro | 2 min |
| 13 | Conclusión | 1 min |
| — | Preguntas | 5 min |
| **Total** | | **~25 min** |

---

### Tono y audiencia

- Asumir que la audiencia tiene base técnica en ML pero no necesariamente en acción recognition o GCNs.
- Las analogías del kinesiólogo y el muñeco articulado son accesibles para cualquier audiencia técnica.
- No usar jerga sin definirla: si aparece "landmark" o "tensor", decir de qué se trata.
- El tono es de reporte honesto: mostrar tanto lo que funcionó como lo que se aprendió por las malas (normalización, fallo de MediaPipe en poses horizontales).

---

### Qué NO mencionar en esta presentación

- TFC-GCN con resultados concretos (eso es trabajo futuro desde el punto de vista de esta presentación).
- Comparación de múltiples modelos con tabla final.
- Versiones v2, v3 del TFC-GCN.
- El archivo `COMPARACION.md`.

---

### Visualizaciones disponibles para usar

| Visualización | Archivo | Dónde usarla |
|---|---|---|
| Distribución original del dataset | `processed_data/analysis/01_distribution_original.png` | Diapositiva 4 |
| Desbalance por clase | `processed_data/analysis/02_imbalance_ratio.png` | Diapositiva 4 |
| Antes vs. después del balanceo | `processed_data/analysis/07_before_after_balance.png` | Diapositiva 4 |
| Split train/val/test | `processed_data/analysis/08_splits_pie.png` | Diapositiva 4 |
| Tasa de detección por clase | `processed_data/analysis/09_detection_rate.png` | Diapositiva 5 |
| Distribución de features J, B, C | `processed_data/analysis/10_feature_distributions.png` | Diapositiva 6 |
| Esqueleto promedio | `processed_data/analysis/11_mean_skeleton.png` | Diapositiva 11 |
| Varianza temporal por canal/joint | `processed_data/analysis/12_temporal_variance.png` | Diapositiva 11 |
| Confusion matrix (BiLSTM) | `baselines/results_b/` | Diapositiva 9 |
| Curvas de entrenamiento (BiLSTM) | `baselines/results_b/` | Diapositiva 8 |

---

### Preguntas frecuentes anticipadas

**¿Por qué no usar una red convolucional 3D directamente sobre el video?**
> Las redes 3D son más potentes pero necesitan órdenes de magnitud más datos y cómputo. Son sensibles a ropa, fondo, iluminación. El enfoque de esqueleto es más liviano, interpretable y generalizable.

**¿Por qué MediaPipe y no otra herramienta de detección de poses?**
> MediaPipe es gratuito, open-source, corre en CPU sin GPU, y tiene una API moderna en Python. Alternativas como OpenPose son más precisas pero mucho más lentas y requieren GPU. Para la escala de este proyecto, MediaPipe es la elección correcta.

**¿Qué pasa si el sujeto no está completamente visible?**
> MediaPipe retorna una confianza por landmark. Cuando la tasa de detección cae por debajo del 50% de los frames, el video se descarta. En los demás casos, se aplica forward-fill en los landmarks faltantes.

**¿Por qué 32 frames y no más?**
> Los clips tienen ~37 frames. Con T=32 el ratio de muestreo es ~1:1.16, casi sin repetición. Con T=64 tendríamos que repetir frames (~1.7×), introduciendo información falsa.

**¿El 89.64% del BiLSTM es un techo o hay margen para mejorar?**
> Hay margen. El modelo no ve relaciones espaciales entre joints (que el codo está conectado al hombro). Arquitecturas que modelan el grafo anatómico pueden capturar ese inductive bias. Eso es exactamente lo que queremos evaluar en la próxima etapa.

---

*Primera Presentación — MIA304 VCP — UdeSA, Abril 2026*
