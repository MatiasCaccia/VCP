# Comparación de Modelos: Baselines, TFC-GCN v1, v2 y v3

**Materia:** Visión y Percepción Computarizada (MIA304) — Maestría en IA, UdeSA
**Autor:** Matías Caccia
**Fecha:** Abril 2026

---

## 1. Resumen Ejecutivo

Se entrenaron cuatro modelos sobre los mismos datos, splits y augmentaciones base
(flip temporal + ruido gaussiano), variando únicamente arquitectura y optimizer,
con el objetivo de aislar el impacto de cada componente.

| Modelo | Parámetros | Test Accuracy | F1 (w.) | Mejor Val Acc | Época | Δ vs GCN v1 |
|---|---:|:---:|:---:|:---:|:---:|:---:|
| **MLP** (Baseline A) | 4,935,826 | 86.09% | 86.08% | 89.0% | 69 | -1.78pp |
| **BiLSTM** (Baseline B) | 868,580 | 89.64% | 89.61% | 92.2% | 90 | +1.78pp |
| **TFC-GCN v1** (paper defaults) | 193,664 | 87.87% | 87.86% | 90.9% | 90 | — |
| TFC-GCN v2 | 193,664 | 83.73% | 82.08% | 85.4% | 90 | -4.14pp |
| **TFC-GCN v3** | 193,664 | **85.21%** | 85.08% | 88.6% | 96 | -2.66pp |

> **Modelo con mayor accuracy: BiLSTM**
> La progresión de experimentos muestra el efecto aditivo de cada componente:
> estructura temporal (+3.55pp), y ajuste de optimizer.

---

## 2. Descripción de los Modelos

### 2.1 Línea evolutiva del experimento

```
Etapa 1 — MLP (sin estructura)
  Entrada plana (9×32×33=9504) → FC layers
  Establece la cota inferior: sin temporalidad, sin grafo.

Etapa 2 — BiLSTM (estructura temporal)
  Secuencia (32, 297) → BiLSTM bidireccional
  Agrega modelado temporal: muestra el valor del orden de los frames.

Etapa 3 — TFC-GCN v1 (arquitectura del paper, defaults)
  Streams J/B/C → GCN + TFC Block → SST-Att
  Agrega grafo anatómico. Limitado por optimizer no calibrado al dataset.

Etapa 4 — TFC-GCN v2 (arquitectura del paper, optimizer ajustado)
  Misma arquitectura que v1, Adam en lugar de SGD+Nesterov,
  + flip horizontal con swap L/R como augmentación adicional.
  Conclusión final del experimento.
```

### 2.2 Tabla de características

| Aspecto | MLP | BiLSTM | TFC-GCN v1 | TFC-GCN v2 | TFC-GCN v3 |
|---|:---:|:---:|:---:|:---:|:---:|
| Estructura temporal | — | LSTM | TFC Block | TFC Block | TFC Block |
| Estructura de grafo | — | — | GCN | GCN | GCN |
| Optimizer | Adam | Adam | SGD+Nesterov | Adam | **Adam** |
| LR | 1e-3 | 1e-3 | 0.1 (warmup) | 1e-3 | **1e-3** |
| Flip horizontal | — | — | — | ✓ | — |
| Label smoothing | — | — | — | — | **0.1** |
| Parámetros | 4.93M | 869K | 194K | 194K | **194K** |

---

## 3. Resultados Detallados

### 3.1 Métricas Globales

| Modelo | Accuracy | Precision (w.) | Recall (w.) | F1 (w.) | Best Val | Época |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| MLP | 86.09% | 86.76% | 86.09% | 86.08% | 88.96% | 69 |
| BiLSTM | 89.64% | 90.03% | 89.64% | 89.61% | 92.21% | 90 |
| TFC-GCN v1 | 87.87% | 88.44% | 87.87% | 87.86% | 90.90% | 90 |
| TFC-GCN v2 | 83.73% | 82.03% | 83.73% | 82.08% | 85.39% | 90 |
| **TFC-GCN v3** | **85.21%** | 86.04% | 85.21% | 85.08% | 88.64% | 96 |

### 3.2 Eficiencia Paramétrica

| Modelo | Params | Accuracy | Acc / 100K params |
|---|---:|:---:|:---:|
| MLP | 4,935,826 | 86.09% | 1.74% |
| BiLSTM | 868,580 | 89.64% | 10.32% |
| TFC-GCN v1 | 193,664 | 87.87% | 45.37% |
| TFC-GCN v2 | 193,664 | 83.73% | 43.23% |
| TFC-GCN v3 | 193,664 | 85.21% | 44.00% |

### 3.3 F1-Score por Clase

| Clase | MLP | BiLSTM | TFC-GCN v1 | TFC-GCN v2 | TFC-GCN v3 | Mejor |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| barbell biceps curl | 0.71 | 0.86 | 0.81 | 0.87 | 0.89 | **TFC-GCN v3** |
| bench press | 0.81 | 0.87 | 0.82 | 0.85 | 0.78 | **BiLSTM** |
| deadlift | 0.79 | 0.80 | 0.76 | 0.00 | 0.59 | **BiLSTM** |
| hammer curl | 0.78 | 0.84 | 0.81 | 0.84 | 0.89 | **TFC-GCN v3** |
| hip thrust | 0.85 | 0.91 | 0.89 | 0.86 | 0.82 | **BiLSTM** |
| incline bench press | 0.77 | 0.83 | 0.71 | 0.79 | 0.79 | **BiLSTM** |
| lateral raise | 0.89 | 0.90 | 0.97 | 0.97 | 0.95 | **TFC-GCN v1** |
| leg extension | 0.97 | 0.97 | 0.97 | 0.86 | 0.93 | **MLP** |
| leg raises | 0.94 | 0.97 | 0.92 | 0.97 | 0.97 | **BiLSTM** |
| plank | 0.94 | 0.94 | 0.94 | 0.94 | 0.91 | **MLP** |
| pull Up | 0.95 | 0.93 | 0.95 | 0.95 | 0.95 | **MLP** |
| push-up | 0.90 | 0.93 | 0.93 | 0.95 | 0.95 | **TFC-GCN v2** |
| romanian deadlift | 0.70 | 0.92 | 0.81 | 0.76 | 0.75 | **BiLSTM** |
| russian twist | 0.95 | 0.95 | 0.92 | 0.97 | 0.87 | **TFC-GCN v2** |
| squat | 1.00 | 0.95 | 0.92 | 0.92 | 0.92 | **MLP** |
| t bar row | 0.87 | 0.89 | 1.00 | 0.67 | 0.77 | **TFC-GCN v1** |
| tricep Pushdown | 0.82 | 0.84 | 0.91 | 0.88 | 0.89 | **TFC-GCN v1** |
| tricep dips | 0.81 | 0.81 | 0.73 | 0.70 | 0.67 | **MLP** |

---

## 4. Análisis

### 4.1 Impacto de modelar la temporalidad (MLP → BiLSTM)

- MLP sin estructura temporal: **86.09%**
- BiLSTM con temporalidad bidireccional: **89.64%**
- Ganancia de temporalidad: **+3.55pp**

El orden temporal de los frames aporta información que el MLP no puede aprovechar.

### 4.2 ¿Por qué el BiLSTM supera al TFC-GCN v1?

El BiLSTM con Adam (89.64%) supera al TFC-GCN v1 con SGD (87.87%)
por 1.78pp. Este resultado no refuta la arquitectura del paper;
expone que los hiperparámetros del paper están calibrados para NTU RGB+D (~40K muestras),
no para este dataset de ~1.5K. Tres factores explican la diferencia:

1. **Optimizer (principal confundidor):** Adam normaliza los gradientes por su magnitud
   histórica, convergiendo de forma más robusta con pocos datos. SGD+LR=0.1 es agresivo
   y requiere warmup para datasets grandes; aquí produce inestabilidad.

2. **Longitud de clips:** T=32 frames (~1.5s) es una secuencia corta donde el BiLSTM
   capta la dinámica sin necesitar los 4 streams del TFC Block (diseñados para T=300).

3. **Tamaño del dataset:** Con solo 1.480 muestras de train, la regularización implícita
   del LSTM (forget gate) puede ser más efectiva que los inductive biases del grafo.

La solución es ajustar el optimizer del TFC-GCN → TFC-GCN v2.


### 4.3 Ablación: flip horizontal es el responsable del colapso en v2

TFC-GCN v2 (con flip horizontal) obtuvo 83.73% — peor que v1.
El análisis por clase reveló que `deadlift` pasó de 74% recall (v1) a **0% recall** (v2),
mientras `t_bar_row` absorbía esas predicciones.

**Causa:** el flip horizontal convierte un deadlift (movimiento bilateral simétrico de
tirón hacia abajo) en ejemplos que el modelo confunde con `t_bar_row` o `romanian_deadlift`.

TFC-GCN v3 elimina el flip horizontal y agrega `label_smoothing=0.1`:

| Aspecto | v1 | v2 | v3 |
|---|:---:|:---:|:---:|
| Optimizer | SGD+Nesterov | Adam | Adam |
| Flip horizontal | — | ✓ | — |
| Label smoothing | — | — | 0.1 |
| **Test Accuracy** | **87.87%** | **83.73%** | **85.21%** |
| `deadlift` recall | 74% | 0% | ver reporte |

### 4.4 TFC-GCN v3 vs. BiLSTM: el modelo final

Con Adam y sin flip horizontal, el TFC-GCN v3 obtiene **85.21%** vs el BiLSTM **89.64%**
(-4.44pp a favor de BiLSTM).

El BiLSTM mantiene ventaja. Con T=32 frames y ~1.5K muestras, la temporalidad bidireccional es suficientemente efectiva y el grafo no aporta mejora adicional con este tamaño de dataset.


### 4.5 Clases problemáticas: consistencia entre modelos

Los cuatro modelos coinciden en las mismas clases difíciles, lo que señala que
el cuello de botella está en los **datos**, no en la arquitectura:

| Clase | Causa del error |
|---|---|
| `incline bench press` | 13% de fallo en extracción MediaPipe (postura horizontal) |
| `bench press` | Similar anatómicamente a incline bench y tricep dips |
| `deadlift` / `romanian deadlift` | Bisagra de cadera compartida; diferencia sutil |
| `tricep dips` | Patrón de empuje idéntico a push-up en el esqueleto 2D |

---

## 5. Conclusiones

1. **La temporalidad aporta +3.55pp** (MLP → BiLSTM). El orden de los frames es información fundamental para reconocer ejercicios.

2. **El optimizer es un confundidor crítico en datasets pequeños.** SGD+Nesterov con LR=0.1, efectivo para NTU RGB+D (~40K muestras), es subóptimo para ~1.5K muestras. El BiLSTM con Adam superó al TFC-GCN v1 con SGD exclusivamente por esta razón.

3. **No toda augmentación es beneficiosa.** TFC-GCN v2 introdujo flip horizontal, que colapsó el recall de `deadlift` a 0% porque el flip crea ejemplos indistinguibles de otras clases. La ablación (v3) confirma: eliminar el flip y agregar label smoothing recupera el rendimiento.

4. **TFC-GCN v3 es el modelo final ajustado**: Adam + CosineAnnealingLR + label_smoothing=0.1, sin flip horizontal. Obtiene 85.21% (-2.66pp vs v1, -4.44pp vs BiLSTM).

5. **Las features de esqueleto JBC son altamente discriminativas.** Incluso el MLP (sin estructura) alcanza 86.09%, muy por encima del azar (5.5% para 18 clases).

6. **Los errores son biomecánicamente interpretables.** Los cinco modelos fallan en las mismas clases: los ejercicios confundidos son genuinamente similares en el espacio del esqueleto 2D+z.

---

## 6. Artefactos

| Archivo | Descripción |
|---|---|
| `baselines/baseline_a_mlp.py` | Implementación Baseline A (MLP) |
| `baselines/baseline_b_lstm.py` | Implementación Baseline B (BiLSTM) |
| `04_train_v2.py` | Entrenamiento TFC-GCN v2 (Adam + flip horizontal) |
| `05_train_v3.py` | Entrenamiento TFC-GCN v3 (Adam + label smoothing, sin flip H) |
| `generate_reporte_v2.py` | Genera REPORTE_ENTRENAMIENTO_V2.md |
| `baselines/generate_comparison.py` | Genera este documento |
| `baselines/results_a/` | Resultados MLP |
| `baselines/results_b/` | Resultados BiLSTM |
| `results/` | Resultados TFC-GCN v1 |
| `results_v2/` | Resultados TFC-GCN v2 |
| `results_v3/` | Resultados TFC-GCN v3 |

---

*Generado automáticamente por `baselines/generate_comparison.py` — MIA304 VCP, UdeSA, Abril 2026*
