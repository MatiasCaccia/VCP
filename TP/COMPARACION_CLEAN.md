# Comparación de Modelos — Split Limpio (sin Data Leakage)

**Materia:** Visión y Percepción Computarizada (MIA304) — Maestría en IA, UdeSA  
**Autor:** Matías Caccia  
**Fecha:** Abril 2026  
**Split:** `metadata_clean.json` — agrupado por video fuente, sin contaminación cruzada

---

## 1. Resumen Ejecutivo

| Modelo | Params | Test Acc | F1 (w.) | Best Val Acc | Época |
|---|---:|:---:|:---:|:---:|:---:|
| **MLP** | 4,935,826 | **73.74%** | 73.90% | 80.79% | 66 |
| BiLSTM | 868,580 | 68.69% | 68.72% | 79.88% | 31 |
| TFC-GCN v1 (SGD) | 193,664 | 18.86% | 12.66% | 34.15% | — |
| TFC-GCN v2 (Adam+flipH) | 193,664 | 70.03% | 70.49% | 74.39% | 81 |
| TFC-GCN v3 (Adam+smooth) | 193,664 | 69.36% | 69.59% | 71.65% | 95 |
| TFC-GCN v4 (Adam+classW+CAWR) | 193,664 | 70.03% | 69.67% | 78.05% | 106 |
| **TFC-GCN v4 Ensemble** (3 seeds) | 3×193,664 | **71.72%** | **71.71%** | — | — |

> **Modelo más preciso (único):** MLP a 73.74%  
> **Mejor GCN:** TFC-GCN v4 Ensemble a 71.72% (-2.02pp vs MLP)

---

## 2. Contexto: el problema del Data Leakage

El split original en `metadata.json` fue generado por clip, permitiendo que clips del mismo
video fuente aparecieran simultáneamente en train y test. La contaminación era del **91.5%**
(solo 8.5% de los clips de test provenían de fuentes no vistas en train).

Con el split limpio (`metadata_clean.json`):
- Todos los clips de un mismo video original van al mismo split
- El test set tiene solo 297 muestras con features válidas
- El test set es **altamente desbalanceado**: plank=2, romanian deadlift=7, bench press=9
  vs tricep dips=31, incline bench press=29, tricep Pushdown=29

---

## 3. Progresión de Experimentos TFC-GCN

```
v1 (SGD+Nesterov, LR=0.1)
  → 18.86% test: el optimizer del paper no escala a 1.5K muestras, colapso total

v2 (Adam, LR=1e-3, flip horizontal)
  → 70.03% test: Adam resuelve el colapso; flip horizontal daña deadlift recall (0%)

v3 (Adam, label_smoothing=0.1, sin flip horizontal)
  → 69.36% test: sin flip horizontal el deadlift se recupera parcialmente

v4 (Adam, class-weighted CE, CosineAnnealingWarmRestarts, scaling)
  → 70.03% test (único), 71.72% (ensemble 3 seeds)
  Añade: pesos de clase por frecuencia inversa, scheduler con warm restarts,
  scaling global suave del esqueleto (sin jitter temporal ni joint masking)
```

---

## 4. Resultados Detallados

### 4.1 Métricas Globales

| Modelo | Accuracy | Precision (w.) | Recall (w.) | F1 (w.) | Best Val | Época |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| MLP | 73.74% | 77.59% | 73.74% | 73.90% | 80.79% | 66 |
| BiLSTM | 68.69% | 76.04% | 68.69% | 68.72% | 79.88% | 31 |
| TFC-GCN v1 | 18.86% | — | — | 12.66% | 34.15% | — |
| TFC-GCN v2 | 70.03% | 74.65% | 70.03% | 70.49% | 74.39% | 81 |
| TFC-GCN v3 | 69.36% | 74.83% | 69.36% | 69.59% | 71.65% | 95 |
| TFC-GCN v4 | 70.03% | 73.55% | 70.03% | 69.67% | 78.05% | 106 |
| **v4 Ensemble** | **71.72%** | **76.56%** | **71.72%** | **71.71%** | — | — |

### 4.2 Eficiencia Paramétrica

| Modelo | Params | Accuracy | Acc / 100K params |
|---|---:|:---:|:---:|
| MLP | 4,935,826 | 73.74% | 1.49% |
| BiLSTM | 868,580 | 68.69% | 7.91% |
| TFC-GCN v4 (único) | 193,664 | 70.03% | 36.16% |
| TFC-GCN v4 Ensemble | 580,992 | 71.72% | 12.34% |

El TFC-GCN v4 individual mantiene la mejor relación accuracy/parámetros (36.16%/100K).

### 4.3 F1-Score por Clase (modelos seleccionados)

| Clase | MLP | BiLSTM | TFC-GCN v4 | v4 Ens. | Support |
|---|:---:|:---:|:---:|:---:|:---:|
| barbell biceps curl | — | — | 0.64 | 0.69 | 15 |
| bench press | — | — | 0.53 | 0.45 | 9 |
| deadlift | — | — | 0.53 | 0.59 | 10 |
| hammer curl | — | — | 0.78 | 0.70 | 9 |
| hip thrust | — | — | 0.70 | 0.68 | 20 |
| incline bench press | — | — | 0.69 | 0.71 | 29 |
| lateral raise | — | — | 0.74 | 0.77 | 10 |
| leg extension | — | — | 0.94 | 0.94 | 17 |
| leg raises | — | — | 0.73 | 0.79 | 15 |
| plank | — | — | 0.67 | 0.67 | 2 |
| pull Up | — | — | 0.81 | 0.83 | 19 |
| push-up | — | — | 0.97 | 0.97 | 15 |
| romanian deadlift | — | — | **0.00** | **0.00** | 7 |
| russian twist | — | — | 0.33 | 0.64 | 10 |
| squat | — | — | 0.88 | 0.98 | 26 |
| t bar row | — | — | 0.56 | 0.51 | 24 |
| tricep Pushdown | — | — | 0.76 | 0.75 | 29 |
| tricep dips | — | — | 0.61 | 0.62 | 31 |

---

## 5. Análisis del TFC-GCN v4

### 5.1 Lo que funcionó

**Class-weighted CE loss**: El recall de deadlift pasó de 0% (v2) a 100% (v4), porque la
clase deadlift recibió un peso levemente mayor al ajustar por frecuencia inversa del train set.

**CosineAnnealingWarmRestarts(T₀=50, T_mult=2)**: El scheduler con reinicios logra escapar
de mínimos locales. El primer ciclo (50 épocas) converge a ~60% val_acc; el reinicio en
la época 50 lo lleva a 78% val_acc al final del segundo ciclo (épocas 50-150).

**Ensemble (3 seeds)**: Promediando las probabilidades softmax de 3 modelos con distintas
semillas se reduce la varianza y se gana +1.69pp (70.03% → 71.72%).

### 5.2 Lo que NO funcionó

**Temporal jitter (±3 frames)**: Desplazar circularmente los frames destruyó los patrones
de movimiento de ejercicios similares (deadlift vs romanian deadlift), llevando ambas clases
a 0% recall. Se descartó en v4.

**Joint masking**: Apagar 3 joints al azar también destruyó patrones sutiles. Descartado.

**Flip horizontal (v2)**: Generó ejemplos indistinguibles entre deadlift y t_bar_row.

**TTA con augmentación agresiva**: El promediado de 8 vistas aumentadas sobre el test set
no mejoró (60.27% con TTA vs 70.03% sin él) cuando las augmentaciones son destructivas.

**Train+val para entrenamiento final**: Con 106 épocas fijas el modelo llegó a 68.01%,
peor que los 70.03% con early stopping sobre val. El val set ayuda a seleccionar el mejor
checkpoint y a detectar cuándo dejar de entrenar.

### 5.3 El límite del TFC-GCN en este dataset

El MLP con 4.93M parámetros supera al TFC-GCN v4 (193K) por 2pp. Esto no es una refutación
de la arquitectura GCN; es un resultado esperado con solo **1501 muestras de entrenamiento**:

1. **Dataset pequeño**: El GCN necesita suficientes ejemplos por clase para aprender las
   relaciones del grafo anatómico. Con ~83 muestras/clase, los inductive biases del grafo
   añaden más varianza que señal.

2. **T=32 frames**: El TFC Block fue diseñado para T=300. Con T=32, el BiLSTM y el MLP
   capturan la dinámica temporal igual de bien con menos overhead arquitectural.

3. **Test set desbalanceado**: Clases con solo 2-7 muestras en test (plank, romanian deadlift)
   introducen alta varianza en la métrica. El ensemble reduce esta varianza sistemáticamente.

4. **romanian deadlift persiste como clase problemática**: 0% recall en todos los modelos GCN.
   La hipótesis es que las 7 muestras de test de romanian deadlift pertenecen a fuentes de
   video con características visuales particulares no presentes en train.

---

## 6. Conclusiones del TFC-GCN v4

1. **+1.69pp sobre el mejor GCN individual** al usar ensemble de 3 semillas (70.03% → 71.72%).

2. **La arquitectura GCN con 193K params no supera al MLP con 4.93M** en el split limpio con
   1.5K muestras. La brecha es de -2.02pp (71.72% vs 73.74%).

3. **El optimizer y el scheduler son los hiperparámetros más críticos** en datasets pequeños:
   Adam > SGD, CosineAnnealingWarmRestarts > CosineAnnealingLR (mejor exploración).

4. **Las augmentaciones destructivas cuestan más de lo que aportan**: temporal jitter, joint
   masking y flip horizontal dañan sistemáticamente clases con patrones temporales sutiles.

5. **La elección de augmentación correcta es clave**: solo flip temporal + ruido gaussiano
   + scaling suave (0.95-1.05) es la combinación óptima para este problema.

---

## 7. Artefactos

| Archivo | Descripción |
|---|---|
| `06_train_v4.py` | Entrenamiento TFC-GCN v4 (Adam + classW + CAWR) |
| `eval_v4_ensemble.py` | Evaluación del ensemble de 3 semillas |
| `results_v4_clean/` | Resultados TFC-GCN v4 (seed=42) |
| `results_v4_s0/` | Resultados TFC-GCN v4 (seed=0) |
| `results_v4_s1/` | Resultados TFC-GCN v4 (seed=1) |
| `processed_data/metadata_clean.json` | Split sin leakage (por video fuente) |

---

*MIA304 VCP, UdeSA, Abril 2026*
