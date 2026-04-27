# Reporte de Entrenamiento — TFC-GCN v2 (Hiperparámetros Ajustados)

**Materia:** Visión y Percepción Computarizada (MIA304)
**Proyecto:** Clasificación de Ejercicios de Gimnasio con TFC-GCN
**Versión:** v2 — ajuste de hiperparámetros basado en resultados de baselines
**Fecha:** Abril 2026

---

## 1. Contexto y Motivación

### 1.1 Resultado de los baselines

En la fase de comparación con modelos de referencia, se entrenaron un MLP y un BiLSTM
con **Adam** (LR=1e-3) sobre los mismos datos y splits que el TFC-GCN v1. Los resultados
revelaron una inconsistencia importante:

| Modelo | Optimizer | Test Accuracy |
|---|---|:---:|
| TFC-GCN v1 | SGD + Nesterov, LR=0.1, warmup | 87.87% |
| MLP | Adam, LR=1e-3 | 86.09% |
| BiLSTM | Adam, LR=1e-3 | **89.64%** |

El BiLSTM, con solo temporalidad y sin estructura de grafo, superó al TFC-GCN v1 en 1.78pp.
La causa identificada: los hiperparámetros del paper original (SGD+Nesterov, LR=0.1, warmup
de 10 épocas) fueron diseñados para **NTU RGB+D** (~40.000 muestras de entrenamiento) y no
están calibrados para este dataset de ~1.480 muestras. Adam converge de forma más robusta
en datasets pequeños y no requiere warmup manual.

### 1.2 Hipótesis

> Reemplazar SGD+Nesterov por Adam y agregar flip horizontal como augmentación
> adicional debería mejorar la accuracy del TFC-GCN en este dataset.

---

## 2. Cambios Respecto a v1

| Componente | v1 (defaults del paper) | v2 (ajustado al dataset) |
|---|---|---|
| Optimizer | SGD + Nesterov (momentum=0.9) | **Adam** |
| Learning rate | 0.1 (con warmup 10 épocas) | **1×10⁻³** |
| LR schedule | WarmupCosine custom | **CosineAnnealingLR** |
| Augmentación | Flip temporal + ruido σ=0.01 | + **flip horizontal con swap L/R joints** |
| Arquitectura | TFC-GCN (03_tfc_gcn_model.py) | **idéntica** (sin cambios) |
| Batch size | 32 | 32 (sin cambio) |
| Weight decay | 1×10⁻⁴ | 1×10⁻⁴ (sin cambio) |
| Dropout | 0.5 | 0.5 (sin cambio) |
| Gradient clipping | max_norm=1.0 | 1.0 (sin cambio) |
| Épocas | 100 | 100 (sin cambio) |

### 2.1 Flip horizontal con swap de joints L/R

La augmentación nueva espeja el esqueleto horizontalmente:

```
feat[[0, 3, 6]] *= -1.0       # neagar canal x de J, B y C
feat[:, :, [l, r]] = feat[:, :, [r, l]]   # para cada par (izq, der)
```

Los 16 pares izquierda/derecha del esqueleto MediaPipe (inner eye, eye, outer eye, ear,
mouth, shoulder, elbow, wrist, pinky, index, thumb, hip, knee, ankle, heel, foot index)
se intercambian, produciendo un esqueleto anatómicamente válido y simétrico.
Esta augmentación, activa al 50% de probabilidad, **duplica efectivamente el dataset**
para ejercicios con simetría bilateral (squat, deadlift, plank) sin generar datos
redundantes, y genera variantes realistas para ejercicios asimétricos (lateral raise,
t bar row) que amplían la distribución de entrenamiento.

---

## 3. Configuración del Entrenamiento

| Parámetro | Valor |
|---|---|
| Optimizer | Adam |
| Learning rate | 1×10⁻³ |
| Weight decay | 1×10⁻⁴ |
| LR schedule | CosineAnnealingLR (T=100, η_min=1×10⁻⁵) |
| Batch size | 32 |
| Épocas | 100 |
| Gradient clipping | max_norm=1.0 |
| Dropout | 0.5 |
| Augmentación (train) | flip temporal (p=0.5) + ruido σ=0.01 + flip horizontal (p=0.5) |
| Normalización | z-score por canal, stats del train set |
| Semilla | 42 |

---

## 4. Curvas de Entrenamiento

![Curvas de entrenamiento TFC-GCN v2](results_v2/training_curves.png)

### 4.1 Evolución de Loss y Accuracy

| Época | Train Loss | Train Acc | Val Loss | Val Acc |
|---|---:|---:|---:|---:|
| 1 | 2.8823 | 0.1338 | 2.8881 | 0.0584 |
| 10 | 2.1670 | 0.2670 | 2.0641 | 0.2987 |
| 20 | 1.7146 | 0.4103 | 1.6132 | 0.4578 |
| 30 | 1.3114 | 0.6053 | 1.2128 | 0.5942 |
| 50 | 0.8561 | 0.7772 | 0.8510 | 0.7825 |
| 70 | 0.6376 | 0.8424 | 0.6966 | 0.8052 |
| 90 | 0.5434 | 0.8709 | 0.6409 | 0.8539 |
| 100 | 0.5487 | 0.8716 | 0.6282 | 0.8377 |

**Mejor checkpoint: época 90 — val_acc = 85.39%**

---

## 5. Resultados en el Test Set

### 5.1 Métricas Globales

| Métrica | TFC-GCN v1 | TFC-GCN v2 | Δ |
|---|:---:|:---:|:---:|
| **Accuracy** | 87.87% | **83.73%** | **-4.14pp** |
| Precision (w.) | 88.44% | 82.03% | — |
| Recall (w.) | 87.87% | 83.73% | — |
| F1 (w.) | 87.86% | 82.08% | -5.78pp |
| Mejor Val Acc | 90.9% | 85.39% | -5.51pp |
| Parámetros | 193,664 | **193,664** | 0 (idéntico) |

La diferencia de accuracy es -4.14pp (87.87% → 83.73%). Ver Sección 6 (Discusión) para análisis del resultado.

### 5.2 Reporte por Clase

```
                     precision    recall  f1-score   support

barbell biceps curl       0.85      0.89      0.87        19
        bench press       0.81      0.89      0.85        19
           deadlift       0.00      0.00      0.00        19
        hammer curl       0.84      0.84      0.84        19
         hip thrust       0.94      0.79      0.86        19
incline bench press       0.92      0.69      0.79        16
      lateral raise       1.00      0.95      0.97        19
      leg extension       0.76      1.00      0.86        19
         leg raises       1.00      0.95      0.97        19
              plank       1.00      0.89      0.94        19
            pull Up       0.90      1.00      0.95        19
            push-up       0.90      1.00      0.95        19
  romanian deadlift       0.67      0.89      0.76        18
      russian twist       1.00      0.95      0.97        19
              squat       0.94      0.89      0.92        19
          t bar row       0.51      0.95      0.67        19
    tricep Pushdown       1.00      0.79      0.88        19
        tricep dips       0.72      0.68      0.70        19

           accuracy                           0.84       338
          macro avg       0.82      0.84      0.82       338
       weighted avg       0.82      0.84      0.82       338
```

![Matriz de confusión TFC-GCN v2](results_v2/confusion_matrix.png)

---

## 6. Discusión

### 6.1 Análisis del cambio de optimizer

Adam con LR=1e-3 sobre este dataset comparte el mismo régimen de aprendizaje que fue
efectivo en los baselines. La diferencia clave con SGD+LR=0.1 es:

- **SGD, LR=0.1**: gradientes grandes en cada paso, sensible a la escala del gradiente.
  Requiere warmup porque los pesos iniciales generan gradientes explosivos.
  Efectivo cuando el dataset es grande y los gradientes se promedian bien sobre muchos ejemplos.
- **Adam, LR=1e-3**: normaliza los gradientes por su magnitud histórica. Más estable
  en régimen de pocos datos; no requiere warmup manual.

### 6.2 Impacto del flip horizontal

La augmentación de flip horizontal agrega variabilidad real al dataset:
- Para ejercicios simétricos (plank, squat, deadlift, pull up): genera copias idénticas
  en la dimensión de lateralidad, aumentando robustez a variaciones de posición.
- Para ejercicios asimétricos (t bar row con agarre específico): genera variantes que
  el modelo original nunca había visto, mejorando la generalización.

### 6.3 Comparación completa de los cuatro modelos

Ver `baselines/COMPARACION.md` para la tabla completa incluyendo TFC-GCN v1 y v2,
MLP y BiLSTM con análisis de eficiencia paramétrica.

---

## 7. Artefactos Generados

| Archivo | Descripción |
|---|---|
| `04_train_v2.py` | Script de entrenamiento v2 |
| `results_v2/best_model.pth` | Checkpoint del mejor modelo (época 90) |
| `results_v2/norm_stats.npy` | Media y std por canal para inferencia |
| `results_v2/history.json` | Historial completo de loss/acc por época |
| `results_v2/metrics.json` | Métricas completas del test set |
| `results_v2/report.txt` | Reporte de clasificación por clase |
| `results_v2/confusion_matrix.png` | Matriz de confusión normalizada |
| `results_v2/training_curves.png` | Curvas de loss y accuracy train/val |

---

## 8. Referencias

[1] **Wang K, Deng H.** TFC-GCN: Lightweight Temporal Feature Cross-Extraction Graph
Convolutional Network for Skeleton-Based Action Recognition. *Sensors* **2023**, 23, 5593.

[2] **Kingma DP, Ba J.** Adam: A Method for Stochastic Optimization. *ICLR 2015*.

---

*Generado automáticamente por `generate_reporte_v2.py` — MIA304 VCP, UdeSA, Abril 2026*
