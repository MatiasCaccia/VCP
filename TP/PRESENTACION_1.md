# Primera Presentación: Clasificación de Ejercicios de Gimnasio

**Materia:** Visión y Percepción Computarizada (MIA304) — Maestría en IA, UdeSA  
**Autor:** Matías Caccia  
**Email:** mcaccia@udesa.edu.ar  
**Fecha:** Abril 2026

> **Nota:** Este documento corresponde a la primera presentación ya completada. Narra la etapa
> exploratoria del proyecto, incluyendo un problema metodológico en los splits que fue detectado
> y corregido. El informe actualizado y los resultados definitivos están en `INFORME_FINAL.md`
> y `COMPARACION_CLEAN.md`.

> Este documento describe los puntos a abordar en la primera presentación del trabajo final,
> incluyendo el guion narrativo, ideas visuales para cada diapositiva y los números reales
> obtenidos. La presentación tiene un arco dramático intencionado: un resultado inicial que
> parece demasiado bueno, la audacia de cuestionarlo, el descubrimiento de un problema real
> en los datos, y la corrección que abre la puerta a la siguiente etapa del trabajo.

---

## Narrativa General

El hilo conductor no es lineal — no es "hicimos X y funcionó". Es una historia de investigación honesta:

> "Queríamos que una computadora reconozca ejercicios de gimnasio desde video. Empezamos con
> lo más directo: tomar frames del video y entrenar una red sobre esos píxeles. El resultado
> inicial fue sorprendente — demasiado bueno. Eso nos hizo sospechar. Investigamos, encontramos
> un problema real en cómo estaban armados los datos, lo corregimos, y el resultado verdadero
> nos dio la motivación exacta para el siguiente paso: dejar de mirar píxeles y empezar a
> mirar movimiento."

Este arco — **sorpresa → sospecha → descubrimiento → corrección → motivación** — es lo que
hace a la presentación memorable y honesta.

---

## DIAPOSITIVA 1 — Portada

**Título:** Clasificación de Ejercicios de Gimnasio desde Video  
**Subtítulo:** De los píxeles crudos a la extracción de poses — una historia de datos  
**Curso:** MIA304 Visión y Percepción Computarizada — Maestría en IA, UdeSA

### Ideas visuales:
- Tres momentos yuxtapuestos: frame de video crudo → esqueleto de puntos → etiqueta "squat"
- O bien: un número grande "93%" tachado y reemplazado por "55%" con una lupa encima

---

## DIAPOSITIVA 2 — Motivación y El Problema

### Qué contar:

> "El problema es simple de enunciar: dado un clip de video de alguien haciendo ejercicio,
> que el sistema diga automáticamente qué ejercicio es. 18 clases: squat, deadlift, bench
> press, pull-up, plank, y trece más."

> "Para una computadora, un video es solo una secuencia de grillas de píxeles. No 've' un
> squat — ve millones de números que cambian con el tiempo. La pregunta es qué representación
> del movimiento le conviene usar. Nosotros empezamos con la más obvia: los píxeles."

**¿Por qué es difícil?**

> "Parecería que con suficientes datos y una red convolucional, el problema está resuelto.
> Vamos a ver que no es tan simple — y que los primeros resultados engañan."

### Ideas visuales:
- Grilla de ejercicios con sus nombres: collage de frames de video (squat, deadlift, push-up, plank)
- Pregunta retórica en el slide: "¿Le alcanza ver los píxeles para entender el movimiento?"

---

## DIAPOSITIVA 3 — El Dataset

### Qué contar:

> "Usamos el Gym Exercises Video Dataset de Kaggle: **3.088 videos** cortos de 18 ejercicios.
> Cada clip dura ~1.5 segundos a 25 fps — exactamente una repetición del ejercicio."

**El desbalance:**

> "Al explorar el dataset, el plank tiene 263 videos y el deadlift solo 123 — más del doble.
> Si entrenamos así, el modelo aprende que apostar por las clases frecuentes funciona, no que
> distingue ejercicios."

> "Aplicamos undersample: recortamos todas las clases a 123 videos. Perdemos datos, pero
> ganamos un modelo que aprende equitativamente las 18 clases."

**Los splits — y el problema que vamos a descubrir después:**

> "Dividimos en train (70%), validación (15%) y test (15%). O eso creíamos."

*(Nota: no revelar el problema todavía — dejar la tensión para más adelante)*

### Datos clave:

| | Valor |
|---|---|
| Videos originales | 3.088 |
| Clases | 18 ejercicios |
| Duración | ~1.48 s · 25 fps · 1280×720 |
| Estrategia de balanceo | Undersample a 123/clase |
| Videos usados | 2.214 |

### Ideas visuales:
- `processed_data/analysis/07_before_after_balance.png` — antes vs después del undersample
- `processed_data/analysis/08_splits_pie.png` — distribución train/val/test

---

## DIAPOSITIVA 4 — Primera Arquitectura: CNN + BiLSTM sobre Frames

### Qué contar:

> "La primera arquitectura es la más directa: tomar frames del video y clasificarlos con
> una red convolucional seguida de un LSTM para capturar la secuencia temporal."

**El pipeline:**

> "Muestreamos 8 frames equidistantes de cada video. Aplicamos una sustracción de fondo
> básica: calculamos el frame promedio del clip (que representa el fondo estático — suelo,
> banco, paredes) y lo restamos a cada frame. Lo que queda es la silueta de la persona
> en movimiento."

> "Esos frames procesados (64×64 píxeles) pasan por una CNN de 4 bloques convolucionales
> entrenada desde cero — sin pesos preentrenados. Por cada frame obtenemos un vector de 256
> features. La secuencia de 8 vectores entra a un BiLSTM bidireccional que captura la
> dinámica temporal del movimiento."

```
Video (~37 frames)
      ↓
Muestrear 8 frames equidistantes
      ↓
Restar frame promedio → silueta del movimiento
      ↓
Resize 64×64 · normalizar
      ↓
CNN (4 bloques, desde cero) → 256 features / frame
      ↓
Secuencia (8, 256) → BiLSTM bidireccional
      ↓
FC → 18 clases
```

**Parámetros:** 885.426 — todos entrenados desde cero con ~1.566 videos de train.

### Ideas visuales:
- Diagrama del pipeline en vertical con flechas
- Ejemplo visual: frame original → frame con sustracción de fondo → esqueleto 64×64 borroso
- Comparación de tamaño del modelo: 885K params

---

## DIAPOSITIVA 5 — El Resultado Inicial: 93%

### Qué contar:

> "Entrenamos 60 épocas con Adam y cosine annealing. El resultado en test fue..."

**[Pausa dramática. Mostrar el número en grande.]*

> "**93.57% de accuracy**."

> "Francamente, nos sorprendió. Es mejor que muchos modelos de la literatura en datasets
> similares. Mejor que lo que íbamos a comparar después."

> "En ciencia de datos, cuando un resultado es demasiado bueno, hay dos posibilidades:
> o tenés algo brillante, o algo está mal. Decidimos investigar."

### Ideas visuales:
- Slide minimalista: solo el número **93.57%** en grande, centrado
- Debajo, en letra pequeña: "¿Demasiado bueno?"
- O bien: el número con un signo de pregunta grande al lado

---

## DIAPOSITIVA 6 — La Sospecha: Algo No Cierra

### Qué contar:

> "¿Qué podría explicar un 93% con una CNN tan simple, entrenada desde cero, con solo
> 1.566 videos?"

> "Miramos los nombres de los archivos en el dataset:"

```
barbell biceps curl_52.mp4_1.mp4   → train
barbell biceps curl_52.mp4_2.mp4   → val
barbell biceps curl_52.mp4_3.mp4   → test
```

> "Los clips `_1`, `_2`, `_3` vienen todos del mismo video fuente. Mismo gimnasio, misma
> persona, misma cámara, mismo ángulo. Solo difieren en qué segundo del ejercicio muestran."

> "El split original fue por clip, no por video fuente. Así que la red veía en train la
> misma persona haciendo el mismo ejercicio en el mismo fondo que luego aparecía en test."

### La cuantificación:

> "Analizamos cuántos videos del test set tenían su video fuente en el train set:"

**91.5% del test set estaba contaminado por el train set.**

> "No era un split train/test. Era un split de clips del mismo video."

### Ideas visuales:
- Diagrama mostrando el video fuente con sus clips derivados, algunos en train y otros en test
- Número grande: **91.5%** de contaminación
- Analogía: "como estudiar para un examen con el mismo libro del examen, pero páginas distintas"

---

## DIAPOSITIVA 7 — El Problema: Data Leakage

### Qué contar:

> "Este fenómeno se llama **data leakage**: información del futuro (test) se filtra al
> pasado (entrenamiento). El modelo aprende el contexto visual de cada video fuente y
> lo 'recuerda' cuando ve otro clip del mismo video."

**¿Por qué le afecta especialmente a la CNN?**

> "La CNN trabaja con píxeles. Puede aprender: *'este piso de madera + esa iluminación
> + ese banco = deadlift'*. No entiende el movimiento — memoriza el escenario."

> "Un modelo basado en poses solo ve coordenadas del esqueleto. El fondo, la ropa, la
> cámara ya no están — MediaPipe los abstrae. El leakage le sirve mucho menos."

**¿Por qué no se vio antes?**

> "El accuracy del 93% fue la primera señal. Sin ese número llamativo, quizás nunca
> hubiéramos revisado la estructura del dataset."

### Ideas visuales:
- Diagrama: a la izquierda la CNN viendo píxeles con el fondo "memorizado" en rojo. A la derecha un esqueleto donde el fondo desapareció.
- Tabla mostrando qué "aprende" cada modelo del leakage

---

## DIAPOSITIVA 8 — La Corrección: Splits por Video Fuente

### Qué contar:

> "La solución es conceptualmente simple: en lugar de splitear clips al azar, primero
> agrupamos todos los clips de un mismo video fuente, y luego asignamos todo el grupo
> al mismo split."

> "Todos los clips de `barbell biceps curl_52.mp4` van juntos a train, o juntos a test.
> Nunca mezclados."

**El nuevo split:**

| Split | Clips | Fuentes únicas | Contaminación |
|---|---:|---:|:---:|
| Train | 1.566 | 356 | — |
| Val | 336 | 76 | 0% |
| Test | 312 | 76 | **0%** |

> "Cero solapamiento. Ahora el modelo en test ve gimnasios, personas y cámaras que nunca
> aparecieron en entrenamiento."

### Ideas visuales:
- Diagrama del nuevo agrupamiento: video fuente → todos sus clips → mismo split
- Comparación antes/después: tabla con 91.5% → 0% de contaminación

---

## DIAPOSITIVA 9 — El Resultado Honesto: 55%

### Qué contar:

> "Con los splits limpios, reentrenamos exactamente el mismo modelo con los mismos
> hiperparámetros. El resultado:"

**[Mostrar el nuevo número.]*

> "**55.45% de accuracy**."

> "38 puntos menos. Esos 38 puntos eran pura memorización de apariencia visual."

**¿Qué significa el 55%?**

> "Con 18 clases, el azar da 5.5%. El 55% muestra que la red aprende algo real sobre
> el movimiento — los ejercicios tienen aspectos visuales genuinamente distintos. Pero
> también muestra que sin ver el mismo gimnasio antes, la CNN pierde casi la mitad de
> su performance."

> "El modelo es bueno en el gimnasio que conoce. Frente a un gimnasio nuevo: regular."

### Ideas visuales:
- Slide minimalista: **93.57%** tachado, **55.45%** en verde debajo
- Subtítulo: "38 puntos de apariencia memorizada"
- Curvas de entrenamiento: val_acc inestable en las primeras épocas, convergencia lenta

---

## DIAPOSITIVA 10 — Lo Que Aprendimos

### Qué contar:

> "Esta experiencia dejó tres lecciones concretas que guían el resto del trabajo:"

**1. Un resultado demasiado bueno es una señal de alarma, no de victoria**

> "93% con una CNN simple y pocos datos no era brillantez — era una falla en la
> evaluación. Cuestionar los propios resultados es parte del método."

**2. El leakage penaliza más a los modelos que trabajan con apariencia**

> "Una red que ve píxeles puede memorizar escenarios. Una red que ve esqueletos no puede —
> el esqueleto es invariante al fondo, la ropa y la cámara. Eso es exactamente lo que
> queremos explotar."

**3. El 55% limpio motiva el siguiente paso mejor que el 93% falso**

> "Con 55% de punto de partida, tenemos una pregunta concreta: ¿puede una representación
> más abstracta del movimiento — el esqueleto — superar ese piso sin ver los mismos
> gimnasios antes? La respuesta es lo que viene a continuación."

### Ideas visuales:
- Tres iconos con las tres lecciones
- Un gráfico comparando CNN (55%, frágil) vs modelo de poses (hipotético, robusto)

---

## DIAPOSITIVA 11 — La Limitación Central: Apariencia vs. Movimiento

### Qué contar:

> "El problema de fondo de la CNN sobre frames crudos es estructural, no un error
> de implementación:"

> "**Los píxeles codifican apariencia. El ejercicio es movimiento.**"

> "Dos personas haciendo el mismo squat en distintos gimnasios con distinta ropa
> producen píxeles completamente diferentes. Pero su esqueleto — la forma en que
> se doblan sus rodillas, la posición de sus caderas — es prácticamente idéntico."

> "Para reconocer un ejercicio, lo que importa es cómo se mueve el cuerpo, no cómo
> se ve el escenario. Necesitamos una representación que capture eso."

### Ideas visuales:
- Dos columnas: misma persona en distintos gimnasios → píxeles muy distintos, esqueleto idéntico
- O bien: dos personas distintas haciendo el mismo squat → esqueletos muy parecidos, píxeles distintos

---

## DIAPOSITIVA 12 — La Solución: Extracción de Poses con MediaPipe

### Qué contar:

> "La respuesta al problema de la CNN es cambiar la representación del movimiento."

> "Usamos **MediaPipe PoseLandmarker** de Google: detecta 33 puntos clave del cuerpo
> en cada frame — nariz, hombros, codos, muñecas, caderas, rodillas, tobillos. El
> resultado es un esqueleto en coordenadas (x, y, z) normalizadas, completamente
> independiente del fondo y la apariencia."

**Lo que gana el modelo:**

- Invarianza a fondo, ropa, iluminación y cámara
- Representación estructurada del cuerpo (sabe qué es un codo y qué es un tobillo)
- Datos 27× más compactos: 33 puntos × 3 coords vs 64×64×3 píxeles por frame

**La tasa de éxito:**

> "De 2.214 videos, MediaPipe detectó correctamente la pose en **2.126 (96%)**. Las
> fallas ocurren en ejercicios donde el cuerpo está recostado (bench press, incline
> bench press) — posturas donde la detección full-body es más difícil."

### Ideas visuales:
- Imagen side-by-side: frame original + esqueleto superpuesto de 33 puntos
- `processed_data/analysis/09_detection_rate.png` — tasa de detección por clase
- Diagrama de los 33 landmarks de MediaPipe con sus nombres

---

## DIAPOSITIVA 13 — Las Features del Esqueleto: J, B, C

### Qué contar:

> "Tener los 33 puntos en coordenadas no es suficiente. Dos personas de distinta
> estatura filmadas a distinta distancia tendrán coordenadas absolutas distintas
> aunque hagan el mismo ejercicio. Necesitamos representaciones invariantes."

> "Calculamos tres tipos de features a partir del esqueleto:"

---

**J — Posición relativa al centro del cuerpo**
> "Restamos el punto medio entre las caderas a cada joint. Independientemente de
> dónde esté la persona en el frame, el esqueleto queda centrado en sí mismo."

**B — Vector de hueso (geometría de la pose)**
> "Para cada joint, el vector que lo conecta con su articulación padre. Captura
> la geometría: si el codo está flexionado o extendido, si la rodilla dobla."

**C — Desplazamiento temporal (dinámica del movimiento)**
> "Captura la velocidad relativa: cómo se desplaza cada punto entre frames.
> Codifica hacia dónde y qué tan rápido se mueve cada articulación."

---

> "Por cada video: tensor **(9, 32, 33)** — 9 canales (3 para J, 3 para B, 3 para C),
> 32 frames, 33 joints. J + B + C son tres idiomas distintos para el mismo movimiento:
> posición, forma, velocidad."

### Ideas visuales:
- Diagrama de tres columnas, una por feature, con fórmula y analogía corta
- Visualización del tensor como cubo etiquetado en cada dimensión

---

## DIAPOSITIVA 14 — Pipeline Completo de Extracción de Poses

### Qué contar:

> "Un resultado clave de esta primera etapa es que dejamos construido un pipeline
> completo y reproducible de extracción de poses. Esto es el insumo que alimentará
> cualquier red que queramos probar a continuación."

```
Videos MP4  →  MediaPipe (33 landmarks)  →  Features J/B/C  →  Tensor (9,32,33)
  2.214           96% éxito                  3 tipos de info      ~37 KB/video
  videos          detección                                        ~77 MB total
```

> "Una vez que tenemos el tensor (9,32,33) por video, podemos conectar cualquier
> arquitectura neuronal en la salida. El pipeline está implementado en
> `02_extract_pose.py` y es completamente reproducible."

### Ideas visuales:
- `processed_data/analysis/11_mean_skeleton.png` — esqueleto promedio del dataset
- `processed_data/analysis/12_temporal_variance.png` — heatmap de varianza temporal
- Diagrama de cajas del pipeline de extracción con el tensor como "conector" de salida

---

## DIAPOSITIVA 15 — Plan a Futuro: Redes sobre el Esqueleto

### Qué contar:

> "Con el pipeline de extracción listo y el punto de partida honesto establecido
> (55% con apariencia cruda), la pregunta que guía el resto del trabajo es:"

> "**¿Qué arquitectura saca mejor partido del esqueleto?**"

> "Tenemos tres candidatas con enfoques muy distintos:"

---

**MLP — sin estructura asumida**
> "Un perceptrón multicapa que no asume nada sobre la estructura de los datos.
> Trata cada feature de forma independiente. Es la cota inferior teórica del
> enfoque de poses."

**BiLSTM — estructura temporal**
> "Modela las dependencias temporales entre frames. Sabe que el codo viene
> 'después' de cierta posición de hombro, pero no sabe que el codo está
> *conectado* al hombro."

**TFC-GCN — estructura de grafo espacio-temporal**
> "Modela los joints como nodos de un grafo con conexiones anatómicas reales.
> Sabe que el codo está conectado al hombro, que las rodillas están conectadas
> a las caderas. Agrega además atención espacio-temporal por clase."

---

> "¿El grafo anatómico aporta algo real frente a la secuencia temporal? ¿O con
> pocos datos el BiLSTM es suficiente? Eso es exactamente lo que medimos a continuación."

### Ideas visuales:
- Tabla comparativa de las tres arquitecturas: estructura asumida, parámetros esperados
- Diagrama conceptual: MLP (puntos independientes), LSTM (flecha temporal), GCN (grafo conectado)
- Pregunta destacada: "¿Importa modelar el grafo del esqueleto?"

---

## DIAPOSITIVA 16 — Conclusión

### Qué contar:

> "Resumiendo lo que logramos — y aprendimos — en esta primera etapa:"

**✓ Construimos el dataset limpio**
> "2.214 videos balanceados, 18 clases, splits sin leakage por video fuente."

**✓ Implementamos y evaluamos la primera arquitectura**
> "CNN+BiLSTM sobre frames crudos: 93% con leakage, **55% real**. El resultado
> honesto expone el límite de trabajar con apariencia."

**✓ Identificamos y corregimos un problema real en los datos**
> "91.5% de contaminación en el split original. La corrección costó 38 puntos
> de accuracy — y ganamos en rigor."

**✓ Construimos el pipeline de extracción de poses**
> "MediaPipe PoseLandmarker, 96% de éxito, tensor (9,32,33) por video. Listo
> para alimentar cualquier arquitectura."

**→ El próximo paso**
> "Comparar MLP, BiLSTM y TFC-GCN sobre el mismo pipeline de poses, con los
> mismos splits limpios, para entender qué tipo de estructura le sirve mejor
> al problema."

### Ideas visuales:
- Lista de checkmarks con los cuatro logros
- Imagen final del pipeline completo con la incógnita del "próximo paso" resaltada
- Timeline: CNN cruda (55%) → ? (poses + distintas redes)

---

## Notas para Armar la Presentación

### Estructura de slides y tiempos

| # | Slide | Tiempo estimado |
|---|---|:---:|
| 1 | Portada | 30 seg |
| 2 | Motivación | 2 min |
| 3 | Dataset | 2.5 min |
| 4 | Primera arquitectura (CNN+BiLSTM) | 3 min |
| 5 | Resultado inicial: 93% | 1 min |
| 6 | La sospecha | 2 min |
| 7 | Data leakage | 2 min |
| 8 | La corrección | 1.5 min |
| 9 | Resultado honesto: 55% | 1.5 min |
| 10 | Lo que aprendimos | 2 min |
| 11 | Apariencia vs. movimiento | 1.5 min |
| 12 | MediaPipe y extracción de poses | 2.5 min |
| 13 | Features J, B, C | 3 min |
| 14 | Pipeline completo | 1.5 min |
| 15 | Plan a futuro | 2 min |
| 16 | Conclusión | 1 min |
| — | Preguntas | 5 min |
| **Total** | | **~34 min** |

---

### El arco dramático — cómo narrar las slides 5 a 9

Este es el corazón de la presentación. Algunas ideas de cómo contarlo:

- **Slide 5 (93%)**: mostrar el número y hacer pausa. Dejar que la audiencia lo procese. Luego decir: *"Demasiado bueno, ¿no?"*
- **Slide 6 (sospecha)**: construir el misterio gradualmente. Mostrar los nombres de archivo como pistas. No revelar el problema de golpe.
- **Slide 7 (data leakage)**: nombrar el problema con su nombre técnico. Explicar qué es, por qué pasó, por qué la CNN lo aprovechó más que los modelos de poses.
- **Slide 8 (corrección)**: mostrar la solución como algo elegante. El fix es simple conceptualmente aunque impactante en los resultados.
- **Slide 9 (55%)**: volver al número grande. El contraste con el 93% es el clímax del arco.

El tono en este bloque debe ser el de alguien que encontró algo interesante, no de alguien que cometió un error. El leakage no fue una equivocación grave — fue una oportunidad de aprendizaje que enriqueció el análisis.

---

### Tono general

- Honesto: no esconder el leakage ni minimizarlo. Es la parte más memorable de la presentación.
- Técnico pero accesible: definir data leakage con una analogía antes de usar el término.
- Ágil: las slides del arco dramático (5–9) deben ser visuales y minimalistas. El número grande en el centro habla solo.

---

### Qué NO mencionar en esta presentación

- Resultados del TFC-GCN con métricas concretas (es trabajo futuro)
- Tabla de comparación de los cinco modelos (MLP, BiLSTM, TFC-GCN v1/v2/v3)
- El archivo `COMPARACION.md` y sus análisis
- Versiones v2 y v3 del TFC-GCN

---

### Visualizaciones disponibles

| Visualización | Archivo | Slide |
|---|---|:---:|
| Antes vs. después del balanceo | `processed_data/analysis/07_before_after_balance.png` | 3 |
| Split train/val/test | `processed_data/analysis/08_splits_pie.png` | 3 |
| Curvas de entrenamiento CNN+BiLSTM | `baselines/results_0/training_curves.png` | 9 |
| Confusion matrix CNN+BiLSTM (limpia) | `baselines/results_0/confusion_matrix.png` | 9 |
| Tasa de detección MediaPipe | `processed_data/analysis/09_detection_rate.png` | 12 |
| Distribución de features J, B, C | `processed_data/analysis/10_feature_distributions.png` | 13 |
| Esqueleto promedio | `processed_data/analysis/11_mean_skeleton.png` | 14 |
| Varianza temporal por canal | `processed_data/analysis/12_temporal_variance.png` | 14 |

---

### Preguntas frecuentes anticipadas

**¿Por qué no detectaron el leakage antes?**
> El 93% fue exactamente la señal. Un resultado inesperadamente bueno con datos
> limitados y un modelo simple es siempre sospechoso. Sin ese número llamativo,
> quizás nunca hubiéramos revisado la estructura del dataset.

**¿El leakage afecta también a los modelos de poses?**
> Sí, los splits originales tenían el mismo problema. Para los modelos de poses
> usamos los splits limpios en el análisis comparativo. El impacto en esos modelos
> es menor porque el esqueleto abstrae la apariencia visual que el leakage explota.

**¿Por qué 55% y no más, si la red aprende algo?**
> La CNN necesita ver el mismo escenario visual para clasificar bien. Con videos
> fuente completamente nuevos en test, pierde el contexto que memorizó. El 55%
> refleja lo que genuinamente aprendió sobre formas y movimientos sin el atajo
> de la apariencia conocida.

**¿MediaPipe es suficientemente preciso para este problema?**
> Con 96% de tasa de éxito global sí. Los fallos ocurren en poses horizontales
> (bench press, incline bench press) donde la detección full-body es más difícil.
> Esto se refleja en peor F1 para esas clases en los modelos de poses.

**¿El 55% de la CNN es el piso o hay margen?**
> Hay margen. Con data augmentation específica para apariencia (cambios de color,
> blur, random crop) y más datos podría mejorar. Pero el enfoque de poses tiene
> una ventaja estructural: no necesita aprender a ignorar el fondo porque nunca
> lo ve.

---

### Números clave de la presentación

| Qué | Número |
|---|---|
| Videos en el dataset original | 3.088 |
| Videos usados (post-undersample) | 2.214 |
| Clases | 18 |
| Accuracy CNN+BiLSTM con leakage | **93.57%** |
| Contaminación del test original | **91.5%** |
| Accuracy CNN+BiLSTM sin leakage | **55.45%** |
| Tasa de éxito MediaPipe | **96%** |
| Joints detectados por frame | 33 |
| Shape del tensor de poses | (9, 32, 33) |

---

*Primera Presentación — MIA304 VCP — UdeSA, Abril 2026*
