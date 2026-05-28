# Presentación Final: Clasificación de Ejercicios con TFC-GCN

**Materia:** Visión y Percepción Computarizada (MIA304) — Maestría en IA, UdeSA  
**Autor:** Matías Caccia — mcaccia@udesa.edu.ar  
**Fecha:** Mayo 2026

> Esta presentación cierra el arco narrativo abierto en la primera entrega.
> Allí quedó planteada la pregunta: *"¿Qué arquitectura saca mejor partido del esqueleto?"*
> Aquí se responde — con tres giros dramáticos en el camino.

---

## Narrativa General

La primera presentación terminó con un pipeline de extracción de poses listo y una pregunta abierta.
Esta presentación tiene la misma estructura dramática: resultados que sorprenden, diagnósticos que enseñan, y una conclusión que no es la que se esperaba.

> "Teníamos el esqueleto. Sabíamos cómo representar el movimiento. La pregunta era: ¿qué red
> lo entiende mejor? Empezamos copiando lo que funcionó en el paper de referencia. Colapsó.
> Corregimos. Encontramos que nuestro mejor modelo es superado por un MLP. Investigamos por qué.
> Y resulta que la respuesta no es 'el MLP es mejor' — es que jugaba con trampa.
> Cuando igualamos las condiciones, el grafo gana."

El arco: **confianza → colapso → corrección → trampa descubierta → conclusión limpia.**

---

## DIAPOSITIVA 1 — Portada

**Título:** ¿Le sirve a la red conocer la anatomía del cuerpo?  
**Subtítulo:** TFC-GCN vs. MLP vs. BiLSTM — Experimentos sobre el esqueleto  
**Curso:** MIA304 Visión y Percepción Computarizada — Maestría en IA, UdeSA

### Ideas visuales:
- A la izquierda: el grafo del esqueleto con las conexiones anatómicas (fig03_skeleton_graph.png)
- A la derecha: las tres barras de accuracy de los modelos clave como spoiler visual
- O bien: una imagen de alguien haciendo squat → esqueleto → grafo → etiqueta "squat"

---

## DIAPOSITIVA 2 — Recap: ¿Dónde quedamos?

### Qué contar:

> "En la primera presentación construimos el pipeline de extracción de poses y detectamos
> un problema de data leakage que inflaba los resultados de nuestra CNN+BiLSTM."

**Lo que dejamos resuelto:**

> "Armamos el split limpio: todos los clips de un mismo video van juntos — ni train ve
> test ni al revés. El resultado honesto de nuestra CNN+BiLSTM fue **55% de accuracy**."

> "Y terminamos con una promesa: vamos a comparar tres tipos de arquitectura sobre ese
> mismo pipeline de poses —MLP, BiLSTM, y una red de grafo llamada TFC-GCN— para entender
> qué tipo de estructura le sirve mejor al problema de reconocer ejercicios."

**La pregunta que guía todo:**

> "El esqueleto tiene una topología. Los joints están conectados anatómicamente: el codo
> está unido al hombro y la muñeca, no al tobillo. ¿Le sirve a la red conocer esas
> conexiones? ¿O con suficientes datos y una red sin estructura alcanza?"

### Ideas visuales:
- Slide dividido en dos mitades: izquierda = "lo que quedó resuelto", derecha = "la pregunta abierta"
- La pregunta resaltada en grande: **"¿Importa modelar el grafo del esqueleto?"**
- Timeline visual: Primera presentación → [hoy]

---

## DIAPOSITIVA 3 — El Grafo del Esqueleto

### Qué contar:

> "Antes de hablar de la red, hay que entender por qué el grafo importa."

> "Una BiLSTM toma los 99 valores de cada frame — 33 joints × 3 coordenadas — como
> un vector plano. No sabe que el valor en la posición 39 es el codo izquierdo y que
> está físicamente conectado al valor en la posición 33 que es el hombro. Lo trata
> todo como correlaciones estadísticas en un vector."

> "Una red de grafo sí sabe eso. Modelamos el esqueleto como un grafo: **33 nodos**
> (los joints) conectados por **32 aristas** (los huesos). Cuando la red procesa el codo,
> agrega explícitamente la información de sus vecinos anatómicos: el hombro y la muñeca."

> "Esto es lo que se llama un *inductive bias*: una suposición sobre la estructura del
> problema que incorporamos al diseño de la arquitectura. Si la suposición es correcta,
> el modelo aprende con menos datos y es más eficiente."

### Datos clave:
- Nodos: 33 joints de MediaPipe
- Aristas: 32 conexiones anatómicas (huesos)
- Grupos: cara, hombros, brazos (izq/der), torso, piernas (izq/der)

### Ideas visuales:
- **fig03_skeleton_graph.png** — el grafo completo con grupos anatómicos coloreados
- Texto en overlay: "nodo = joint" / "arista = hueso" / "agregación = suma pesada de vecinos"
- Comparación: MLP ve un vector de 99 números vs. GCN ve un grafo de 33 nodos

---

## DIAPOSITIVA 4 — Las Features JBC (Recap Express)

### Qué contar:

> "Del pipeline anterior: para cada video generamos un tensor **(9, 32, 33)**."

> "Nueve canales porque calculamos tres tipos de feature, cada una con x/y/z:"

- **J (Joint position):** dónde está cada joint, relativo al centro del cuerpo. *Pose.*
- **B (Bone vector):** el vector del hueso que une cada joint con su padre. *Geometría.*
- **C (Displacement):** cómo se desplaza cada joint entre frames. *Velocidad.*

> "Son tres idiomas distintos del mismo movimiento. La red aprende a combinarlos."

### Ideas visuales:
- **fig04_jbc_features.png** — los tres streams con sus señales características
- Cubo 3D etiquetado: 9 canales × 32 frames × 33 joints
- Muy breve — ya se explicó en la primera presentación, esto es un gancho visual

---

## DIAPOSITIVA 5 — La Arquitectura TFC-GCN

### Qué contar:

> "Para procesar ese tensor, implementamos el **TFC-GCN**: Temporal Feature
> Cross-Extraction Graph Convolutional Network, propuesto por Wang & Deng en
> la revista Sensors en 2023."

> "Lo elegimos por tres razones: es el estado del arte en reconocimiento de
> acción basado en esqueleto con un modelo extraordinariamente liviano —193K
> parámetros—, usa exactamente las features JBC que nosotros ya extrajimos, y
> el paper está completamente reproducible."

**Pipeline de la red:**

> "Los tres streams (J, B, C) entran en paralelo, se proyectan y fusionan.
> Luego pasan por cuatro bloques que combinan convolución sobre el grafo del
> esqueleto y convolución temporal. Al final, un clasificador global con 18 salidas."

> "Cada bloque tiene tres componentes: una GCN que agrega información de joints vecinos,
> un bloque temporal con cuatro sub-streams paralelos para capturar patrones a distintas
> escalas, y un mecanismo de atención que aprende qué frames y joints son más relevantes
> para cada ejercicio."

**El número clave: 193.664 parámetros.** Menos de 1 MB.

### Ideas visuales:
- **fig06_architecture.png** — diagrama completo del TFC-GCN
- Destacar con un recuadro: "193K params — cabe en un smartphone"
- Cita del paper en el margen inferior: [Wang & Deng, Sensors 2023]

---

## DIAPOSITIVA 6 — Primera Versión: TFC-GCN v1 — El Colapso

### Qué contar:

**[Antes de mostrar el número, construir expectativa:]**

> "Teníamos la arquitectura del paper. Teníamos los datos. Copiamos exactamente los
> hiperparámetros del paper: SGD con momentum de Nesterov, learning rate 0.1, con
> calentamiento lineal y decaimiento cosenoidal. Es lo que el paper reporta que
> funcionó para obtener 87.9% en NTU RGB+D."

> "Entrenamos sobre nuestro split limpio. El resultado en test fue..."

**[Pausa. Mostrar el número.]*

> "**18.86% de accuracy.**"

> "Con 18 clases, el azar da 5.5%. O sea: la red prácticamente no aprendió nada."

**El diagnóstico:**

> "¿Por qué? El paper entrenó con **56.000 muestras**. Nosotros tenemos **1.500**.
> Con 56K muestras y batch size de 32, hay 1.750 actualizaciones de gradiente por
> época. Con 1.500 muestras, hay 47. SGD con learning rate alto necesita muchas
> actualizaciones para promediar su ruido inherente. Con 47, el ruido domina.
> La red diverge."

> "Es el mismo fenómeno que vimos en la primera presentación: un resultado extremo
> que fuerza a investigar. Solo que esta vez en la dirección contraria."

### Ideas visuales:
- Slide minimalista: número **18.86%** en grande al centro
- Debajo: "azar = 5.5% (18 clases)" en gris
- Flecha apuntando: "→ casi nada aprendido"
- Comparación: NTU RGB+D 56K muestras vs. nuestro dataset 1.5K

---

## DIAPOSITIVA 7 — La Corrección: Adam y el Regimen de Datos Pequeños

### Qué contar:

> "El problema no es la arquitectura — es el optimizador. SGD es la elección correcta
> para datasets grandes donde el promedio de muchos mini-batches estabiliza el gradiente.
> En datasets pequeños, la varianza del gradiente es alta y SGD la amplifica."

> "**Adam** estima adaptativamente el segundo momento del gradiente —básicamente, su varianza—
> y ajusta el paso de aprendizaje para cada parámetro individualmente. Maneja la varianza
> de forma robusta. Es la elección natural para datasets pequeños."

> "Con Adam (lr=1e-3), el mismo modelo:"

**[Mostrar número:]**

> "**70.03% de accuracy.** 51 puntos de mejora cambiando el optimizador."

> "Pero aparecieron nuevos problemas que tuvimos que resolver uno por uno."

### La secuencia de versiones:

> "v2 (Adam + flip horizontal): **70.03%**, pero el flip destruye el recall del deadlift.
> El mismo ejercicio, visto en espejo, se parece demasiado al t-bar row. El modelo
> aprende que puede predecir deadlift o t-bar row indistintamente."

> "v3 (Adam + label smoothing, sin flip): **69.36%**. Eliminamos el flip horizontal,
> recuperamos el deadlift, pero perdemos una décima de punto."

> "v4 (Adam + pesos por clase + scheduler con reinicios): **70.03%**. Dos cambios clave:
> asignamos mayor penalización a errores en clases con pocas muestras, y usamos un
> scheduler que reinicia el learning rate periódicamente para explorar nuevas regiones."

### Ideas visuales:
- **fig12_gcn_progression.png** — la barra que salta de 18.86% a 70.03%
- Timeline de versiones: v1 → v2 → v3 → v4 con los cambios anotados
- Anotación: "+51.2pp cambiando el optimizador"

---

## DIAPOSITIVA 8 — El Ensemble: Reducir la Varianza

### Qué contar:

> "Con v4 en 70.03%, aplicamos una técnica simple pero efectiva: entrenar el mismo
> modelo tres veces con distintas semillas aleatorias y promediar sus probabilidades."

> "Cada semilla converge a una solución distinta del espacio de parámetros. Los
> tres modelos cometen errores distintos. Al promediar, los errores se cancelan
> parcialmente."

**[Mostrar número:]**

> "**71.72% de accuracy.** +1.69 puntos sobre el mejor modelo individual."

> "Parece poco. Pero lo conseguimos sin cambiar la arquitectura, sin más datos,
> sin más tiempo de desarrollo. Solo tres corridas más."

> "Es la técnica con mejor relación costo-beneficio de todo el proyecto."

### Ideas visuales:
- Diagrama: tres modelos → sus distribuciones softmax → promedio → predicción
- Barra horizontal: 70.03% (individual) → 71.72% (ensemble), con el delta marcado
- Dato: "3 corridas × ~40 min = 2 horas de entrenamiento extra por +1.69pp"

---

## DIAPOSITIVA 9 — El Resultado del TFC-GCN (y la comparación pendiente)

### Qué contar:

> "Tenemos nuestro mejor resultado: **71.72%** con el ensemble de tres semillas del
> TFC-GCN v4. Recordemos el punto de partida: la CNN+BiLSTM sobre píxeles daba 55%.
> Ganamos 16 puntos trabajando sobre el esqueleto en lugar de los píxeles."

**[Momento de giro:]**

> "Pero antes de festejar, hay que hacer algo que hacemos desde la primera presentación:
> comparar. ¿Es 71.72% bueno o malo? Para saberlo, necesitamos baselines."

> "Entrenamos tres modelos de referencia con la misma representación —el tensor
> (9,32,33)— pero con distintas hipótesis sobre la estructura del problema."

### Ideas visuales:
- La barra del TFC-GCN ensemble en 71.72% — sola, sin contexto
- Pregunta en el slide: "¿Es bueno? Depende con qué lo comparamos."
- Tabla vacía que se va a completar en las próximas slides (efecto de reveal)

---

## DIAPOSITIVA 10 — Los Baselines: MLP y BiLSTM

### Qué contar:

> "El **MLP plano** aplana el tensor completo —todos los 9.504 valores— y los
> clasifica con capas densas. No asume nada sobre la estructura. Es la cota inferior
> teórica: si un modelo sin estructura es suficiente, los inductive biases del grafo
> no aportan valor."

**[Mostrar resultado:]**

> "El MLP: **73.74% de accuracy**."

> "Dos puntos por encima del TFC-GCN. El modelo sin estructura supera al modelo
> con estructura de grafo."

**[Pausa dramática. Dejar que la audiencia procese.]*

> "¿Significa esto que los grafos no sirven? Antes de concluir eso, miremos
> una cosa: el MLP tiene **4.93 millones de parámetros**. El TFC-GCN tiene
> **193 mil**. El MLP usa 25 veces más parámetros."

> "¿Estamos comparando arquitecturas o estamos comparando presupuestos?"

**La BiLSTM:**

> "La BiLSTM tiene 868K parámetros y modela dependencias temporales, pero
> no la topología del esqueleto. Resultado: **68.69%**. Por debajo del TFC-GCN."

### Ideas visuales:
- **fig08_model_comparison.png** — pero con el énfasis en la disparidad de parámetros
- Tabla parcial: MLP (4.93M / 73.74%) vs BiLSTM (868K / 68.69%) vs TFC-GCN (193K / 71.72%)
- Resaltar en rojo: "×25 más parámetros"
- Pregunta destacada: **"¿Comparación justa?"**

---

## DIAPOSITIVA 11 — El Experimento: Igualando el Presupuesto

### Qué contar:

> "La pregunta justa es: **¿con el mismo número de parámetros, qué arquitectura gana?**"

> "Diseñamos un nuevo baseline: el **MLP-Compact**. Aplana el tensor completo igual
> que el MLP plano —manteniendo toda la información temporal— pero usa una única
> capa oculta pequeña para igualar el presupuesto al TFC-GCN."

**La arquitectura:**

```
9.504 entradas  →  [20 neuronas]  →  18 clases
```

> "9.504 valores comprimidos en 20 neuronas. El modelo tiene acceso a toda la
> secuencia temporal, pero debe comprimir 9.504 dimensiones en apenas 20 números
> antes de clasificar."

> "Parámetros: **190.518** — prácticamente idéntico a los 193.664 del TFC-GCN."

**[Mostrar resultado:]**

> "MLP-Compact: **65.66% de accuracy**."

> "El TFC-GCN ensemble: **71.72%**."

> "Con igual presupuesto, el grafo gana por **+6.06 puntos**."

### Ideas visuales:
- **fig11_bottleneck_vs_gcn.png** — el diagrama del cuello de botella vs. operaciones locales
- Ecuación visual: 9504 entradas ÷ 20 neuronas = bottleneck severo
- Tabla final con los tres modelos en ~190K params: MLP-Compact (65.66%) vs TFC-GCN (71.72%)
- Efecto de reveal: primero MLP-Compact, luego TFC-GCN

---

## DIAPOSITIVA 12 — La Tabla Final

### Qué contar:

> "Con todo sobre la mesa, la imagen es esta:"

**[Mostrar tabla completa]*

> "Cuando el presupuesto de parámetros es libre, el MLP plano gana — pero requiere
> 25 veces más parámetros. Cuando igualamos el presupuesto, el TFC-GCN gana por
> 6 puntos."

> "El TFC-GCN tiene la mejor eficiencia paramétrica del estudio: **36.16% de
> accuracy por cada 100K parámetros**. El MLP plano: **1.49% por cada 100K**.
> El TFC-GCN es 24 veces más eficiente."

> "En el contexto de despliegue real — un smartphone, un dispositivo embebido —
> el TFC-GCN es la única opción viable. Ocupa menos de 1 MB. El MLP plano
> ocupa 20 MB para una tarea de 18 clases."

### Ideas visuales:
- **fig09_param_efficiency.png** — el scatter de eficiencia paramétrica (escala log)
- Tabla completa con todos los modelos, params, accuracy y eficiencia (acc/100K)
- Highlight en verde: TFC-GCN en la región óptima del scatter

---

## DIAPOSITIVA 13 — El Análisis por Clase

### Qué contar:

> "Los números globales ocultan algo importante: no todas las clases se comportan igual."

> "Hay clases que todos los modelos clasifican bien: **leg extension (94%)**, **push-up
> (97%)**, **squat (98%)**. Son ejercicios con patrones de movimiento muy distintos entre sí."

> "Y hay clases que todos los modelos fallan:"

**Romanian deadlift: 0% F1 en todos los modelos de grafo.**

> "Solo 7 muestras en test. El movimiento es biomecánicamente muy parecido al deadlift
> — misma bisagra de cadera. La diferencia es sutil en el rango articular. Con tan pocas
> muestras de test, la métrica tiene alta varianza."

**Bench press y incline bench press:**

> "Ambos ejercicios implican la misma postura horizontal. La diferencia es el ángulo
> del banco — información que el esqueleto 2D+z no puede capturar directamente."

> "Estos errores no son fallas de la arquitectura: son límites informativos de la
> representación. El esqueleto no puede decirte el ángulo del banco."

### Ideas visuales:
- **fig10_perclass_f1.png** — barplot F1 por clase, tres modelos
- Highlighting: clases fáciles en verde, clases difíciles en rojo
- Anotación sobre romanian deadlift: "solo 7 muestras en test"

---

## DIAPOSITIVA 14 — ¿Por Qué el MLP Plano Gana con Más Parámetros?

### Qué contar:

> "Hay una pregunta válida: si el grafo tiene los inductive biases correctos, ¿por qué
> el MLP plano lo supera con más parámetros en vez de con menos?"

> "La respuesta está en la escala del dataset. El TFC-GCN fue diseñado para NTU RGB+D:
> **56.000 muestras**, ~3.000 por clase. Nosotros tenemos **1.500 muestras**, ~83 por clase."

> "Los inductive biases son valiosos porque reducen la cantidad de datos necesarios para
> aprender. Pero 'reducen' no significa 'eliminan'. Con solo 83 muestras por clase,
> el TFC-GCN no tiene suficientes ejemplos para aprender de forma robusta las relaciones
> del grafo anatómico."

> "Con 56K muestras, el TFC-GCN supera con creces a cualquier MLP. Con 1.5K muestras,
> la brecha se cierra — pero cuando igualamos el presupuesto, los inductive biases
> todavía ganan (+6pp)."

> "El resultado del MLP-Compact confirma que el grafo aporta valor. Solo que ese valor
> se multiplica con más datos."

### Ideas visuales:
- Gráfico conceptual: curva de aprendizaje MLP vs GCN en función de datos de entrenamiento
  - Con muchos datos: GCN > MLP
  - Con pocos datos: GCN > MLP (a presupuesto igual), GCN ≈ MLP grande (a presupuesto libre)
- Texto destacado: "Los inductive biases no reemplazan los datos — los hacen más eficientes"

---

## DIAPOSITIVA 15 — Comparativa de Arquitecturas: Pros y Contras

### Qué contar:

> "Más allá de la accuracy, cada arquitectura tiene implicaciones distintas para
> llevarlo a un producto real."

### Tabla de comparación:

| | MLP plano | BiLSTM | TFC-GCN | MLP-Compact |
|---|:---:|:---:|:---:|:---:|
| **Accuracy** | 73.74% | 68.69% | **71.72%** | 65.66% |
| **Parámetros** | 4.93M | 868K | **193K** | 190K |
| **Tamaño del modelo** | 20 MB | 3.5 MB | **< 1 MB** | < 1 MB |
| **Latencia inferencia** | ~5ms | ~15ms | **~5ms** | ~1ms |
| **Inductive bias** | Ninguno | Temporal | Espacio-temporal | Ninguno |
| **Interpretabilidad** | Baja | Media | **Alta** | Nula |
| **Viable en edge** | ✗ | ✗ (latencia) | ✓ | ✓ (pero underperforms) |

> "Para un sistema real en un smartphone, el TFC-GCN es el único candidato que combina
> rendimiento, tamaño y la posibilidad de interpretar qué conexiones anatómicas activa
> para cada ejercicio — la máscara aprendible M del grafo nos dice qué huesos son
> discriminativos para cada clase."

### Ideas visuales:
- La tabla de arriba, animada: una columna se resalta a la vez mientras se explica
- Ícono de smartphone al lado de TFC-GCN con el checkmark

---

## DIAPOSITIVA 16 — Las Tres Lecciones del Trabajo

### Qué contar:

> "Además de los números, este trabajo dejó tres lecciones metodológicas que trascienden
> el problema específico:"

---

**Lección 1: Los resultados extremos exigen investigar, en cualquier dirección**

> "93% con la CNN (primera presentación): demasiado bueno → leakage.
> 18% con el TFC-GCN: demasiado malo → optimizador incorrecto.
> En ambos casos, el número llamativo fue la señal de que algo más estaba pasando."

---

**Lección 2: Los inductive biases son hipótesis, no verdades**

> "El grafo anatómico es la hipótesis correcta sobre la estructura del problema.
> Pero esa hipótesis necesita datos para verificarse. Con 83 muestras por clase,
> la ganancia existe pero es moderada. Con 3.000 por clase, sería sustancial."

---

**Lección 3: La comparación justa requiere controlar el presupuesto**

> "El MLP plano supera al TFC-GCN con 25 veces más parámetros. Eso no es una
> comparación de arquitecturas — es una comparación de presupuestos. El experimento
> del MLP-Compact, diseñado específicamente para igualar los parámetros, es el
> que responde la pregunta correcta."

### Ideas visuales:
- Tres tarjetas visuales, una por lección, con un ícono simple cada una
- Tono: analítico, no defensivo. Estas lecciones son el aporte del trabajo, no excusas.

---

## DIAPOSITIVA 17 — Hacia un Sistema Real: Trabajo Futuro

### Qué contar:

> "Con el clasificador funcionando, el siguiente paso natural es extenderlo hacia
> un sistema de corrección de postura en tiempo real."

**Lo inmediato (sin nuevos datos):**
- Búsqueda sistemática de hiperparámetros con Optuna
- K-fold cruzado para estimaciones con intervalos de confianza
- Grafo adaptativo: que la adyacencia se aprenda por muestra, no sea fija
- Calibración de probabilidades para que la confianza del modelo sea informativa

**Lo que requiere más datos:**
- Colectar un dataset propio con kinesiólogo supervisando ejecuciones
- Anotar calidad de ejecución: ¿la rodilla dobló suficiente? ¿la espalda estaba recta?
- Añadir una cabeza de calidad al encoder TFC-GCN preentrenado
- Retroalimentación textual automática: "Flexioná más las rodillas al bajar"

> "El trabajo que hicimos —pipeline de extracción, arquitectura liviana, comparación
> sistemática— es la base para ese sistema. El encoder TFC-GCN ya aprendió a leer
> el movimiento del cuerpo. Lo que falta es enseñarle a evaluar si está bien hecho."

### Ideas visuales:
- Diagrama en dos etapas: [TFC-GCN clasificador] → [TFC-GCN + Quality Head]
- Lista de checkmarks: qué está hecho vs. qué viene
- Íconos: modelo → smartphone → feedback al usuario

---

## DIAPOSITIVA 18 — Conclusión Final

### Qué contar:

> "Resumiendo el trabajo completo:"

**✓ Pipeline de extracción de poses construido y validado**
> "MediaPipe → features JBC → tensor (9,32,33). 2.126 muestras, 96% de tasa de éxito.
> Reproducible con un solo comando."

**✓ Data leakage detectado y corregido**
> "91.5% de contaminación en el split original. Corrección: agrupamiento por video fuente.
> Impacto: −20pp en BiLSTM, −69pp en TFC-GCN v1."

**✓ TFC-GCN implementado y optimizado**
> "Cuatro versiones iterativas. Diagnóstico del colapso SGD. Adam + CAWR + class weights.
> Ensemble de 3 semillas: 71.72% de accuracy en split limpio."

**✓ Comparación sistemática con presupuesto igualado**
> "MLP-Compact: el experimento que responde la pregunta correcta. Con 190K params,
> el TFC-GCN supera al MLP plano por +6.06pp. Los inductive biases aportan valor."

**✓ Arquitectura lista para despliegue**
> "193K parámetros, < 1 MB, < 10ms de latencia. La mejor relación accuracy/parámetros
> del estudio: 36.16% por cada 100K."

### Ideas visuales:
- Lista de checkmarks, tipografía limpia, sin decoraciones excesivas
- La última línea resaltada: "**71.72% — 18 clases — 193K parámetros**"
- Imagen de cierre: el grafo del esqueleto + la curva de entrenamiento juntos

---

## Notas para la Presentación

### Estructura de slides y tiempos estimados

| # | Slide | Tiempo |
|---|---|:---:|
| 1 | Portada | 30 seg |
| 2 | Recap: ¿Dónde quedamos? | 2 min |
| 3 | El grafo del esqueleto | 2.5 min |
| 4 | Features JBC (recap express) | 1.5 min |
| 5 | Arquitectura TFC-GCN | 3 min |
| 6 | TFC-GCN v1: el colapso | 2 min |
| 7 | La corrección: Adam y las versiones | 3 min |
| 8 | El ensemble | 1.5 min |
| 9 | El resultado y la comparación pendiente | 1.5 min |
| 10 | Los baselines: MLP y BiLSTM | 2.5 min |
| 11 | El experimento del MLP-Compact | 3 min |
| 12 | La tabla final | 2 min |
| 13 | Análisis por clase | 2 min |
| 14 | Por qué el MLP plano gana con más params | 2 min |
| 15 | Comparativa de arquitecturas | 2 min |
| 16 | Las tres lecciones | 2.5 min |
| 17 | Trabajo futuro | 1.5 min |
| 18 | Conclusión | 1 min |
| — | Preguntas | 5 min |
| **Total** | | **~41 min** |

---

### Los tres momentos dramáticos — cómo narrarlos

**Momento 1 — Diapositiva 6 (18.86%):**
Construir expectativa antes de mostrar el número. Describir que se copió exactamente el paper, que el paper dice 87.9%... y entonces mostrar 18.86%. La pregunta inmediata del público va a ser "¿qué salió mal?". Dejar esa tensión unos segundos antes de explicar.

**Momento 2 — Diapositiva 10 (el MLP gana):**
Mostrar el 73.74% del MLP *antes* de mostrar que tiene 25× más parámetros. Dejar que la audiencia procese "el MLP ganó al TFC-GCN". Luego revelar los parámetros como el twist. La pregunta que sigue naturalmente es "¿qué pasa si igualamos?".

**Momento 3 — Diapositiva 11 (MLP-Compact):**
El reveal del MLP-Compact es el clímax del trabajo. Primero mostrar la arquitectura (9504→20→18) y lo absurdo del cuello de botella. Luego el 65.66%. Luego el 71.72% del TFC-GCN. El "+6.06pp" es la respuesta a la pregunta de toda la presentación.

---

### Qué anticipar en preguntas

**"¿Por qué no más epochs para el TFC-GCN?"**
> Se usó early stopping con paciencia de 30 épocas. El mejor checkpoint se elige sobre val_acc,
> no sobre el número de época. Entrenar más no ayuda si val_acc no mejora.

**"¿Por qué el romanian deadlift da 0% siempre?"**
> Solo 7 muestras en test, todas posiblemente de una fuente de video específica no representada
> en train. Es un problema de distribución, no de capacidad del modelo. Con más datos y split
> cruzado sería detectable.

**"¿El ensemble no es un truco? ¿No deberíamos reportar el modelo individual?"**
> Los ensembles son una técnica estándar en machine learning. Se reportan ambos: 70.03%
> (individual) y 71.72% (ensemble). La diferencia es explícita y el costo es claro (3 modelos).

**"¿Qué pasaría con más datos?"**
> El TFC-GCN debería ganar más claramente con más datos — los inductive biases del grafo
> se vuelven más valiosos cuando hay suficientes ejemplos para aprenderlos. El MLP-Compact
> no puede mejorar mucho más allá del bottleneck de 20 neuronas.

**"¿MediaPipe z es confiable?"**
> La coordenada z de MediaPipe es estimada, no medida. Es relativa y proporcional, no métrica.
> Sirve como señal de profundidad aproximada. Para coordenadas 3D reales habría que usar
> cámaras de profundidad o modelos de profundidad monocular (MiDaS, DPT).

**"¿Esto se puede correr en tiempo real en un celular?"**
> MediaPipe Lite: ~15ms por frame. TFC-GCN inferencia: <5ms por clip de 32 frames.
> Pipeline total: ~20ms. Sí, es viable en tiempo real en hardware moderno.

---

### Figuras disponibles para las slides

| Figura | Archivo | Slide sugerida |
|---|---|:---:|
| Pipeline completo | `INFORME/figures/fig01_pipeline.png` | 2, 18 |
| Distribución dataset | `INFORME/figures/fig02_dataset.png` | 2 |
| Grafo del esqueleto | `INFORME/figures/fig03_skeleton_graph.png` | 3 |
| Features JBC | `INFORME/figures/fig04_jbc_features.png` | 4 |
| Impacto data leakage | `INFORME/figures/fig05_leakage_impact.png` | 2 (recap) |
| Arquitectura TFC-GCN | `INFORME/figures/fig06_architecture.png` | 5 |
| Curvas entrenamiento v4 | `INFORME/figures/fig07_training_curves.png` | 7 |
| Comparación modelos | `INFORME/figures/fig08_model_comparison.png` | 12 |
| Eficiencia paramétrica | `INFORME/figures/fig09_param_efficiency.png` | 12 |
| F1 por clase | `INFORME/figures/fig10_perclass_f1.png` | 13 |
| Bottleneck vs GCN | `INFORME/figures/fig11_bottleneck_vs_gcn.png` | 11 |
| Progresión GCN v1→Ens | `INFORME/figures/fig12_gcn_progression.png` | 7, 9 |
| Confusion matrix v4 | `INFORME/figures/fig13_confusion_matrix_v4.png` | 13 |
| Esqueleto promedio | `INFORME/figures/fig16_mean_skeleton.png` | 3 |

---

### Números clave de esta presentación

| Qué | Número |
|---|---|
| TFC-GCN v1 (SGD) — split limpio | **18.86%** |
| TFC-GCN v2 (Adam) | **70.03%** |
| TFC-GCN v4 Ensemble | **71.72%** |
| MLP plano (4.93M params) | **73.74%** |
| BiLSTM (868K params) | **68.69%** |
| **MLP-Compact (~190K params)** | **65.66%** |
| Ventaja TFC-GCN sobre MLP-Compact | **+6.06pp** |
| Eficiencia TFC-GCN vs. MLP | **24× más eficiente** |
| Params TFC-GCN | **193.664 (~1 MB)** |
| Params MLP plano | **4.935.826 (~20 MB)** |

---

*Presentación Final — MIA304 VCP — UdeSA, Mayo 2026*
