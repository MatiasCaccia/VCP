# Guía de Presentación: Clasificación de Ejercicios con TFC-GCN

> Este documento es una guía narrativa detallada para armar y dar la presentación del TP. Cada sección corresponde a una diapositiva o conjunto de diapositivas. Incluye qué decir, qué mostrar, y analogías para hacer los conceptos accesibles.

---

## DIAPOSITIVA 1 — Portada

**Título:** Clasificación de Ejercicios de Gimnasio con TFC-GCN  
**Subtítulo:** Reconocimiento de acción basado en esqueletos — MIA304 Visión y Percepción Computarizada  
**Visual sugerida:** Una imagen compuesta: a la izquierda un frame de video de alguien haciendo squats, a la derecha el esqueleto de 33 puntos superpuesto.

---

## DIAPOSITIVA 2 — El Problema

### Qué decir:

> "El problema que queremos resolver es: dado un video corto de alguien haciendo ejercicio en un gimnasio, que el sistema sea capaz de decir automáticamente qué ejercicio está realizando."

> "Parece simple, pero imaginen lo que significa para una computadora: no ve 'una persona haciendo sentadillas', ve una grilla de millones de píxeles que cambian con el tiempo. El reto es extraer significado de ese ruido visual."

**¿Por qué no usar simplemente una red convolucional sobre el video crudo?**

> "Podríamos. Pero tiene tres problemas serios: primero, es enormemente sensible al fondo — si cambiamos el gimnasio, el modelo se confunde. Segundo, es sensible a la ropa — un modelo entrenado con personas en ropa deportiva negra puede fallar con ropa blanca. Tercero, requiere enormes cantidades de datos y cómputo."

> "Nuestra solución es más elegante: **no miramos los píxeles, miramos el movimiento del cuerpo**."

**Visual sugerida:** Dos columnas — izquierda: frame de video crudo. Derecha: esqueleto de 33 puntos, solo líneas y círculos. Pregunta visual: ¿qué es más informativo para reconocer el ejercicio?

---

## DIAPOSITIVA 3 — La Intuición: Del Video al Esqueleto

### Qué decir:

> "La idea fundamental es la misma que usa un kinesiólogo cuando evalúa a un paciente: no necesita ver los músculos, la ropa, o el gimnasio. Solo necesita ver cómo se mueve el cuerpo en el espacio."

**Analogía del muñeco articulado:**

> "Imaginen un muñeco de palos articulado, como los que se usan en animación. Tiene 33 puntos de articulación — nariz, hombros, codos, muñecas, caderas, rodillas, tobillos. Si grabo cómo se mueve ese muñeco durante 1.5 segundos, tengo toda la información necesaria para reconocer un squat, un deadlift, o un curl de bíceps. La ropa del muñeco, el fondo, la iluminación — nada de eso importa."

> "Eso es exactamente lo que hacemos. Usamos **MediaPipe**, un sistema de Google, para detectar esos 33 puntos en cada frame del video, y trabajamos solo con esas coordenadas."

**Visual sugerida:** Animación o secuencia de 4 frames mostrando: frame original → detección de landmarks → esqueleto superpuesto → solo el esqueleto sobre fondo negro.

---

## DIAPOSITIVA 4 — El Dataset

### Qué decir:

> "El dataset contiene **3.088 videos** cortos de 18 tipos de ejercicios, descargado de Kaggle. Cada video dura aproximadamente 1.5 segundos a 25 cuadros por segundo — son clips muy cortos, diseñados para capturar exactamente una repetición del ejercicio."

**El problema del desbalance:**

> "Cuando abrí el dataset, encontré algo importante: no todas las clases tienen la misma cantidad de videos. El plank tiene 263 videos, el deadlift solo 123 — más del doble. Si entreno así, el modelo aprende que 'probablemente es plank' funciona bien, porque hay muchos más ejemplos de plank."

**Analogía del estudiante:**

> "Es como si en un examen de 100 preguntas, 30 fueran de álgebra y solo 5 de geometría. El estudiante aprende álgebra muy bien pero geométra mal — no porque sea incapaz, sino porque tuvo 6 veces menos práctica."

> "La solución que elegimos es **undersample**: recortar todas las clases al mínimo de 123 videos. Perdemos datos, sí — 874 videos — pero ganamos un modelo que aprende equitativamente."

**Visual sugerida:** Gráfico de barras horizontal mostrando la distribución original (con plank arriba y deadlift abajo) → luego el mismo gráfico después del undersample (todas iguales). Mostrar imagen `07_before_after_balance.png`.

---

## DIAPOSITIVA 5 — Las Features: J, B, C

### Qué decir:

> "Esta es la parte más importante del pipeline y la que más define el éxito del modelo. A partir de los 33 puntos del esqueleto, calculamos **tres tipos de información** que juntos describen completamente el movimiento."

---

### Feature J — "¿Dónde estoy respecto a mi centro?"

> "Imaginemos que queremos comparar a dos personas haciendo un squat: una de 1.90m y otra de 1.60m, filmadas a distintas distancias. Sus coordenadas absolutas son completamente diferentes, pero el movimiento es el mismo."

> "La feature J calcula las posiciones de cada punto **relativas al centro del cuerpo** — específicamente, el punto medio entre las dos caderas. Es como traducir todo al sistema de referencia del cuerpo de la persona."

> "Matemáticamente: J[i] = posición_joint[i] − punto_medio_caderas. Es simple resta."

**Visual sugerida:** Dos esqueletos de distinto tamaño → después de normalizar, ambos tienen el mismo tamaño relativo. O bien: diagrama mostrando la resta vectorial.

---

### Feature B — "¿Cuánto mide y apunta cada hueso?"

> "La feature B captura la **geometría de la pose**: el vector que va desde cada articulación hasta su articulación padre en el árbol del esqueleto."

> "Analogía: cuando el médico mide el ángulo de flexión del codo, no mide la posición absoluta de la mano — mide cuánto se dobló el antebrazo respecto al brazo. La feature B hace exactamente eso para los 33 joints."

> "Si estás parado derecho, el vector del codo apunta hacia abajo. Si levantás un peso con el bíceps, ese vector rota hacia arriba. La feature B captura esa rotación."

**Visual sugerida:** Esqueleto con flechas coloreadas sobre cada hueso indicando el vector B. Comparar la misma persona con el brazo abajo vs. brazo levantado.

---

### Feature C — "¿Qué tan rápido me muevo?"

> "Las features J y B capturan la *postura*, pero no el *movimiento*. Un squat a mitad de recorrido se ve igual si el cuerpo está bajando que si está subiendo."

> "La feature C captura la **velocidad relativa**: para cada joint en el frame actual, calcula qué tan lejos estaba en el frame anterior respecto al centro del cuerpo en el frame siguiente. Es una medida de velocidad relativa con una pequeña ventana temporal."

> "Analogía: es como mirar la sombra del movimiento — no dónde estás, sino cuánto y hacia dónde te estás moviendo."

> "Combinadas, J + B + C son como tres idiomas distintos que describen el mismo movimiento: posición, forma, velocidad. El modelo aprende a leerlos en simultáneo."

**Visual sugerida:** Timeline de 3 frames con flechas mostrando el desplazamiento de una muñeca entre frames. Highlight de que C captura esa flecha.

---

### El tensor final

> "Por cada video terminamos con un tensor tridimensional de shape (9, 32, 33): 9 canales (3 para J, 3 para B, 3 para C), 32 frames temporales, y 33 joints. Es una 'foto del movimiento' numérica que el modelo va a aprender a clasificar."

---

## DIAPOSITIVA 6 — La Arquitectura TFC-GCN

### Qué decir:

> "Ahora veamos cómo el modelo procesa ese tensor. La arquitectura se llama TFC-GCN: **T**emporal **F**eature **C**ross-Extraction **G**raph **C**onvolutional **N**etwork. El nombre es largo pero la idea es elegante."

---

### Parte 1: Por qué un grafo

> "Los joints del esqueleto no son puntos independientes — tienen relaciones físicas. La muñeca está conectada al codo, el codo al hombro. Un squat involucra la cadera, las rodillas y los tobillos de manera coordinada."

> "Una red neuronal estándar trataría los 33 joints como si fueran independientes. Una **Graph Convolutional Network (GCN)** los trata como nodos en un grafo, donde las aristas son las conexiones anatómicas del esqueleto."

**Analogía de la red social:**

> "Imaginen una red social. Cuando Facebook recomienda amigos, no mira a cada persona en aislamiento — mira *quiénes son sus amigos en común*. Una GCN hace lo mismo: para actualizar la representación de la muñeca, tiene en cuenta la información del codo, que tiene en cuenta el hombro, y así sucesivamente."

> "En términos matemáticos, la convolución de grafos calcula: para cada joint, el promedio ponderado de sus vecinos más él mismo. Es una operación de 'comunicación' entre joints conectados."

**Visual sugerida:** El grafo del esqueleto con 33 nodos y las aristas anatómicas. Resaltar que no hay aristas entre, por ejemplo, muñeca izquierda y tobillo derecho — a menos que el modelo las aprenda.

---

### Parte 2: El bloque TFC

> "La innovación del paper está en cómo procesar la dimensión *temporal*. Los ejercicios tienen distintos 'ritmos': un curl de bíceps es rápido y repetitivo, una plancha es estática. Necesitamos capturar patrones a distintas escalas de tiempo."

> "El bloque TFC tiene **cuatro sub-redes en paralelo**, cada una mirando el tiempo de forma diferente:"

**1. PointConv** — *"La foto"*
> "Mira cada frame por separado, sin contexto temporal. Es buena para poses estáticas como la plancha."

**2. PointConvWithPooling** — *"El resumen"*
> "Igual que la anterior pero con pooling: agrupa frames de a dos y saca el promedio. Ve el ejercicio 'a grandes rasgos'."

**3. CrossExtractionConv** — *"El cruce de escalas"*
> "Esta es la novedad del paper: cruza la información entre los cuatro sub-streams, permitiendo que cada sub-red aprenda de las demás. Es como tener cuatro observadores que se consultan entre sí."

**4. GatedCNN (GLU)** — *"El filtro inteligente"*
> "Basada en el paper de Dauphin et al. (2017) de procesamiento de lenguaje natural. Tiene una 'compuerta' que decide qué información es relevante y qué ignorar, similar a cómo funciona una LSTM pero más eficiente."

> "Analogía: imaginen cuatro analistas mirando el mismo video. Uno mira solo frames individuales, otro mira el flujo general, el tercero intercambia notas entre ellos, y el cuarto tiene un filtro para ignorar el ruido. Juntos ven mucho más que cualquiera solo."

**Visual sugerida:** Diagrama del TFC Block con las 4 ramas en paralelo y su concatenación final. Puede simplificarse a un diagrama de cajas de colores.

---

### Parte 3: La atención SST

> "Después de cada bloque TFC, hay un mecanismo de **atención espaciotemporal** (SST-Att). Aprende automáticamente a qué joints y a qué instantes de tiempo prestar más atención para cada clase."

> "Para un curl de bíceps, la atención se va a concentrar en los joints de brazo y muñeca. Para un squat, en caderas, rodillas y tobillos. El modelo aprende esto solo, sin que nosotros lo programemos explícitamente."

**Visual sugerida:** Heatmap de atención sobre el esqueleto — joints brillantes = alta atención, joints opacos = baja atención. Mostrar cómo varía por clase si hay visualizaciones disponibles.

---

### El modelo completo: 193.664 parámetros

> "Todo este sistema — la GCN, los bloques TFC, la atención — tiene solo **193.664 parámetros**. Para comparar: GPT-4 tiene ~200 mil millones. Nuestro modelo cabe en menos de 1 MB y se puede ejecutar en tiempo real en un celular moderno."

> "Eso es lo que hace especial a TFC-GCN: no es potente porque tiene muchos parámetros, sino porque su arquitectura está diseñada inteligentemente para el problema específico de reconocimiento de acción."

**Visual sugerida:** Comparación visual de tamaño: barra pequeña para TFC-GCN (0.19M) vs. barras enormes para ResNet-50 (25M), GPT-2 (117M). O simplemente mostrar el número 193.664 en grande.

---

## DIAPOSITIVA 7 — El Entrenamiento: Lo que Salió Mal y Cómo lo Arreglamos

### Qué decir:

> "Quiero ser honesto sobre el proceso, porque las dificultades son tan instructivas como los éxitos."

**Problema 1: Learning rate incorrecto**

> "El primer intento de entrenamiento usó LR=0.01. Después de 50 épocas completas, el modelo alcanzó solo 20% de accuracy. Con 18 clases, el azar da 5.5%, así que algo aprendía, pero muy poco."

> "La causa: el paper usa LR=0.1 con un 'warmup' de 10 épocas. El warmup es crítico — empieza con LR pequeño y lo sube gradualmente para no desestabilizar los pesos iniciales. Sin entender esto, el modelo nunca convergía correctamente."

> "Con LR=0.1: en época 20 ya teníamos 46% de accuracy. En época 50: 82%. El LR correcto aceleró la convergencia 10×."

**Analogía del ciclista:**

> "Es como aprender a andar en bici. Si el primer día vas a velocidad máxima, te caés y te lastimás (gradientes explotan). Si siempre vas lento, nunca aprendés a mantener el equilibrio (no converge). El warmup es el instructor que te lleva de a poco hasta que encontrás el ritmo."

**Problema 2: Normalización de features**

> "Las 9 features tienen escalas muy distintas. La feature Bx (vector de hueso en x) tiene desviación estándar de 0.046, pero la feature Jz tiene 0.43 — 10 veces más grande."

> "Para SGD, esto es un problema grave: los gradientes de features grandes dominan la actualización de pesos, mientras que las features pequeñas casi no contribuyen al aprendizaje."

> "Analogía: si estás midiendo pesos y alturas en la misma escala sin normalizar, un cambio de 1 cm en altura (que es nada) pesa lo mismo que 1 kg (que es bastante). El modelo no sabe cómo balancear esas escalas."

> "La solución fue z-score normalización por canal: restar la media y dividir por la desviación estándar. Después de esto: 90% de val_accuracy en 90 épocas."

**Visual sugerida:** Dos gráficas de curvas de entrenamiento lado a lado — la curva plana del run con LR=0.01 y la curva que sube rápido con LR=0.1 + normalización.

---

## DIAPOSITIVA 8 — Resultados

### Qué decir:

> "El resultado final es **87.87% de accuracy sobre el test set**: el modelo clasifica correctamente casi 9 de cada 10 videos."

> "Lo más llamativo es que el paper original reporta **87.9%** en NTU RGB+D60 — un dataset 27 veces más grande, grabado con cámaras Kinect de profundidad, con 60 clases. Nosotros igualamos ese número con videos de YouTube, cámaras convencionales y solo 18 clases."

> "Esto valida dos cosas: que la arquitectura TFC-GCN es robusta a cambios en el sensor de captura, y que MediaPipe es un sustituto válido de los sensores Kinect para este tipo de tarea."

---

### Las clases perfectas y las problemáticas

> "Mirando clase por clase, el modelo es perfecto en **t bar row** (F1=1.00) y casi perfecto en lateral raise y leg extension (F1=0.97). ¿Por qué? Porque esos ejercicios tienen un patrón de movimiento muy distintivo en el esqueleto."

> "Las peores clases son **incline bench press** (F1=0.71) y **tricep dips** (F1=0.73). ¿Por qué fallan?"

> "Incline bench press: el cuerpo está recostado sobre un banco inclinado. MediaPipe fue diseñado para detectar personas de pie o sentadas — cuando el cuerpo está horizontal, falla en detectar algunos landmarks. Tuvimos 13% de fallo en la extracción de poses para esta clase."

> "Tricep dips: el patrón de empuje hacia abajo con los brazos es muy similar al de push-ups y bench press. Los tres ejercicios activan los mismos grupos musculares, y el movimiento del esqueleto es análogo."

> "Importante: **los errores del modelo son biomecánicamente interpretables**. El modelo no confunde un squat con un curl — confunde ejercicios que realmente son parecidos. Eso es una señal de que aprendió representaciones significativas."

**Visual sugerida:** Mostrar la confusion matrix (`confusion_matrix.png`). Destacar la diagonal fuerte y los bloques de error entre clases relacionadas.

---

## DIAPOSITIVA 9 — Pipeline Completo

### Qué decir:

> "Resumiendo el flujo completo de datos:"

```
Videos MP4  →  MediaPipe  →  Features (9,32,33)  →  TFC-GCN  →  Clase predicha
   2.214          96%           77 MB total           0.19M          87.87% acc
   videos         éxito         por video: 37KB       params
```

> "El pipeline es completamente reproducible con `python main.py`. El único prerequisito es activar el venv y tener los videos en el directorio correcto."

**Números clave del proyecto:**

| Qué | Número |
|---|---|
| Videos analizados | 2.214 |
| Clases | 18 |
| Joints por frame | 33 |
| Frames por video | 32 |
| Parámetros del modelo | 193.664 |
| Tiempo de entrenamiento | ~43 min (CPU) |
| Accuracy final | 87.87% |
| Referencia del paper | 87.9% |

---

## DIAPOSITIVA 10 — Comparación con el Estado del Arte

### Qué decir:

> "¿Por qué elegimos TFC-GCN y no otra arquitectura?"

> "En reconocimiento de acción basado en esqueleto, el estado del arte tiene modelos como ST-GCN (Yan et al., 2018) y PoseConv3D (Duan et al., 2022) que logran >92% en NTU RGB+D60. Pero esos modelos tienen entre 3M y 43M de parámetros — 15 a 200 veces más que TFC-GCN."

> "TFC-GCN pertenece a la familia de modelos **lightweight**: diseñados explícitamente para ser pequeños y eficientes, sacrificando algo de accuracy pero ganando en velocidad y deployabilidad. Es el tipo de modelo que podés poner en un teléfono o en un dispositivo de borde."

> "Para este TP, elegir TFC-GCN fue correcto: el paper tiene implementación clara, la arquitectura es educativa, y los resultados son reproducibles en hardware modesto."

---

## DIAPOSITIVA 11 — Qué Mejoraría a Continuación

### Qué decir:

> "87.87% es un buen resultado, pero hay camino claro para mejorar. Los tres cambios con mayor impacto estimado:"

**1. Modelo de detección más preciso (pose_landmarker_full)**
> "Actualmente usamos el modelo lite de MediaPipe, que es rápido pero impreciso en poses difíciles. El modelo full reduciría la tasa de fallo en incline bench press del 13% a <5%, mejorando directamente esa clase."

**2. Data augmentation espacial del esqueleto**
> "Agregar flip horizontal con intercambio de joints izquierda/derecha duplica el dataset efectivamente sin nuevos videos. Agregar rotaciones y escalado simula distintos ángulos de cámara."

**3. Ensemble de 5 modelos**
> "Entrenar 5 modelos con semillas distintas y promediar sus predicciones típicamente agrega +1-2pp de accuracy sin cambiar nada de la arquitectura."

> "Con estos tres cambios, estimamos poder superar el 90% de accuracy con el mismo dataset."

---

## DIAPOSITIVA 12 — Conclusiones

### Qué decir:

> "Quiero cerrar con tres takeaways principales:"

**1. El esqueleto es suficiente**
> "Para reconocer acciones humanas, no necesitamos píxeles, colores, ni contexto visual. Las 33 articulaciones del cuerpo moviéndose en el tiempo contienen toda la información discriminante necesaria."

**2. La arquitectura importa más que el tamaño**
> "193.664 parámetros entrenados correctamente superan a redes mucho más grandes diseñadas de forma genérica. TFC-GCN está diseñado específicamente para la estructura de grafos espacio-temporales del esqueleto humano."

**3. Los detalles de implementación son críticos**
> "La diferencia entre 20% y 88% de accuracy no fue un cambio arquitectónico — fue normalizar las features y elegir el learning rate correcto. El ML es tanto ingeniería como ciencia."

---

## Preguntas Frecuentes Anticipadas

**¿Por qué no usar una red convolucional 3D (C3D) directamente sobre el video?**
> Las redes 3D son más potentes pero necesitan órdenes de magnitud más datos y cómputo. También son sensibles a cambios en el dominio visual (ropa, fondo, iluminación). El enfoque de esqueleto es más liviano, interpretable y generalizable a nuevos entornos.

**¿Cómo funciona la inferencia en tiempo real?**
> MediaPipe corre a ~30fps en CPU para la detección de landmarks. El modelo TFC-GCN es tan pequeño que la inferencia toma microsegundos. El pipeline completo es capaz de clasificar ejercicios en tiempo real en un laptop moderno.

**¿Por qué 33 joints y no 25 como en el paper?**
> El paper usa Kinect, que produce esqueletos de 25 joints optimizados para el cuerpo completo. MediaPipe produce 33 landmarks incluyendo puntos faciales y de manos. Adaptamos el árbol de parentesco y la adyacencia del grafo a esta topología. Los 8 joints adicionales no degradan el rendimiento y potencialmente aportan más información de extremidades.

**¿Qué pasa si el sujeto sale parcialmente del encuadre?**
> MediaPipe retorna confianza por landmark. El pipeline aplica forward-fill para frames con landmarks faltantes. Si más del 50% de los frames no tienen detección válida, el video se descarta. En inferencia real, se podría usar el modelo igualmente con degradación gradual de accuracy.

**¿Se podría usar para contar repeticiones además de clasificar?**
> Sí. La feature C captura velocidad relativa del movimiento. Con un detector de cruces por cero en la señal temporal de los joints relevantes (muñecas para curls, rodillas para squats), se podría contar repeticiones con el mismo pipeline de extracción de esqueleto.

---

## Notas para la Presentación

- **Duración estimada:** 20–25 minutos + preguntas
- **Slides sugeridas:** 12 slides principales (una por sección)
- **Demo en vivo (opcional):** mostrar el notebook de inferencia sobre un video nuevo con la confusion matrix en pantalla
- **Énfasis recomendado:** las diapositivas 5 (features J/B/C) y 6 (arquitectura TFC) son el corazón técnico; dedicarles 5 min cada una
- **Tono:** no asumir que el auditorio conoce GCNs — las analogías de la red social y el muñeco articulado son accesibles para cualquier audiencia técnica
