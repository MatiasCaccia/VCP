# Evaluación para Inferencia y Despliegue en Vivo
## Clasificador de Ejercicios de Gimnasio — TFC-GCN vs Baselines

**Materia:** Visión y Percepción Computarizada (MIA304) — Maestría en IA, UdeSA  
**Autor:** Matías Caccia  
**Fecha:** Abril 2026

---

## 1. Resumen Ejecutivo

Este documento evalúa la viabilidad de despliegue en producción de los modelos entrenados
para clasificación de ejercicios de gimnasio, con foco en inferencia en tiempo real
(*live classification*). Se comparan cuatro modelos en dimensiones de latencia, tamaño,
precisión y complejidad de integración, y se analizan cinco topologías de implementación
con tiempos de procesamiento realistas.

**Hallazgo principal:** el TFC-GCN es el modelo con mejor relación precisión/parámetros
(87.87% con 193K params, 756 KB de pesos), pero su latencia de inferencia en CPU
(~15 ms por muestra) es 7.6× mayor que el BiLSTM (~2 ms). En contextos de procesamiento
en tiempo real donde el cuello de botella es MediaPipe (~20 ms/frame), esta diferencia
es absorbida y no impacta el throughput final. En dispositivos embebidos sin acelerador
la diferencia sí es determinante.

---

## 2. Perfil de los Modelos

### 2.1 Métricas de Producción (medidas en CPU, i7-1265U)

| Modelo | Params | Pesos (KB) | Ckpt (MB) | Acc. Test | Lat. B=1 | Lat. B=8 | Throughput |
|---|---:|---:|---:|:---:|---:|---:|---:|
| MLP | 4,935,826 | 19,281 | 18.84 | 86.09% | 1.22 ms | 1.60 ms | 821 muestras/s |
| BiLSTM | 868,580 | 3,393 | 3.32 | **89.64%** | 1.98 ms | 6.22 ms | 505 muestras/s |
| TFC-GCN v1 | **193,664** | **756** | 1.71 | 87.87% | 15.10 ms | 61.12 ms | 66 muestras/s |
| TFC-GCN v3 | **193,664** | **756** | 0.90 | 85.21% | 15.93 ms | 57.06 ms | 63 muestras/s |

> **Nota:** los tiempos no incluyen la etapa de extracción de poses con MediaPipe.
> El checkpoint de TFC-GCN v1 es mayor porque el script de entrenamiento original
> guarda metadatos adicionales; los pesos en ambas versiones ocupan idénticos 756 KB.

### 2.2 Eficiencia Paramétrica

| Modelo | Accuracy | Params | Acc / 100K params |
|---|:---:|---:|:---:|
| MLP | 86.09% | 4,935,826 | 1.74% |
| BiLSTM | 89.64% | 868,580 | 10.32% |
| TFC-GCN v1 | 87.87% | 193,664 | **45.38%** |
| TFC-GCN v3 | 85.21% | 193,664 | **44.00%** |

El TFC-GCN es 4.4× más eficiente por parámetro que el BiLSTM y 26× más que el MLP.

---

## 3. Análisis del TFC-GCN para Inferencia

### 3.1 Ventajas

**Tamaño de modelo extremadamente reducido**  
756 KB de pesos en float32. Con cuantización INT8 (reducción 4×) quedaría en ~189 KB,
cargable incluso en microcontroladores con SRAM de 256 KB. El BiLSTM cuantizado sería
~848 KB y el MLP ~4.8 MB.

**Mejor relación precisión / parámetros**  
Con 193K parámetros alcanza 87.87%, comparable a modelos de referencia que necesitan
4.5× más parámetros (BiLSTM) o 25× más (MLP). Esto es crítico en escenarios donde el
tamaño del modelo tiene costo (almacenamiento, descarga OTA, memoria en dispositivo).

**Interpretabilidad anatómica**  
La arquitectura de tres streams (J/B/C — posición de joints, vectores óseos,
desplazamiento temporal) permite inspeccionar qué partes del cuerpo y qué tipo de
movimiento son más discriminativos para cada ejercicio. Las activaciones del graph
attention pueden visualizarse como un overlay sobre el esqueleto.

**Invarianza geométrica incorporada**  
El grafo del esqueleto encoda relaciones anatómicas explícitas. Si la cámara cambia
de posición relativa (ángulo, distancia), la estructura de grafo amortigua la variación
mejor que el BiLSTM, que procesa la secuencia como un vector plano.

**Escalabilidad de clases sin reentrenar el backbone**  
Al agregar nuevos ejercicios, solo se necesita reentrenar la cabeza de clasificación
(FC de 64→N_clases). El backbone GCN aprende features de esqueleto reutilizables.
Con 193K parámetros el fine-tuning es rápido incluso sin GPU.

**Input compacto y tipado**  
El tensor de entrada (3 streams × T × V) es un formato natural de esqueleto.
No requiere decodificación de imagen ni normalización de píxeles. El preprocesamiento
es determinístico y liviano (~1 ms).

### 3.2 Desventajas

**Latencia de inferencia en CPU es el mayor limitante**  
15 ms por muestra en batch=1 vs 2 ms del BiLSTM. La causa es la convolución sobre grafo
(*GCN layer*): requiere operaciones scatter/gather sobre la matriz de adyacencia que no
están optimizadas por BLAS como sí lo están las operaciones matriciales del LSTM.

| Operación | TFC-GCN | BiLSTM | Ratio |
|---|---:|---:|:---:|
| Convolución de grafo (× 4 bloques) | ~10 ms | — | — |
| LSTM bidireccional | — | ~1.5 ms | 6.7× |
| Capa FC final | ~1 ms | ~0.3 ms | — |
| Overhead total | ~4 ms | ~0.2 ms | — |

**GCN no es un ciudadano de primera clase en frameworks de despliegue**  
TensorFlow Lite, CoreML y ONNX Runtime Mobile soportan LSTM y FC de forma nativa con
kernels optimizados en NEON/ARM. Los grafos dispersos del GCN requieren operaciones
personalizadas (*custom ops*) o conversiones no triviales. El BiLSTM se exporta a
TFLite en ~5 líneas; el TFC-GCN requiere trabajo adicional de ingeniería de despliegue.

**API de tres entradas complica la integración**  
El modelo recibe `(J, B, C)` como tensores separados. Los frameworks de serving
(TorchServe, Triton, BentoML) y los formatos de exportación (ONNX, SavedModel) manejan
multi-input, pero añade complejidad al cliente que consume la API.

**Requiere preprocesamiento especializado (JBC)**  
El cliente debe computar:
- **J** = posición relativa al punto medio de caderas
- **B** = vector hueso (joint_hijo − joint_padre)
- **C** = desplazamiento frame-a-frame

El BiLSTM solo necesita aplanar los landmarks de MediaPipe. El MLP, lo mismo.
Este preprocesamiento es correcto, liviano y determinístico, pero debe replicarse
en cada plataforma de despliegue (Python, Kotlin, Swift, C++).

**Cuello de botella en batch grande**  
Con batch=32, el TFC-GCN demora 275 ms vs 14 ms del BiLSTM (20× más lento).
Para procesamiento offline de videos (no tiempo real), el BiLSTM o MLP son preferibles.

---

## 4. Pipeline Completo de Inferencia en Vivo

### 4.1 Diagrama del flujo

```
┌─────────────┐     frames     ┌──────────────────┐   landmarks   ┌──────────────┐
│   Cámara    │ ─────────────► │  MediaPipe Pose  │ ────────────► │  Cómputo JBC │
│  (30 fps)   │                │  Landmarker Lite │               │  (por frame) │
└─────────────┘                └──────────────────┘               └──────┬───────┘
                                                                          │ tensor (9, 1, 33)
                                                                          ▼
                                                               ┌──────────────────┐
                                                               │  Sliding Window  │
                                                               │  Buffer T=32     │
                                                               │  (FIFO circular) │
                                                               └──────┬───────────┘
                                                                      │ tensor (9, 32, 33)
                                                                      ▼
                                                               ┌──────────────────┐
                                                               │   TFC-GCN /      │
                                                               │   BiLSTM / MLP   │
                                                               └──────┬───────────┘
                                                                      │ logits (18,)
                                                                      ▼
                                                               ┌──────────────────┐
                                                               │  Post-procesado  │
                                                               │  (suavizado,     │
                                                               │   umbral conf.)  │
                                                               └──────┬───────────┘
                                                                      │
                                                                      ▼
                                                               Etiqueta + Confianza
```

### 4.2 Etapas y tiempos (laptop, CPU)

| Etapa | Descripción | Tiempo típico |
|---|---|:---:|
| 1. Captura de frame | V4L2 / OpenCV `cap.read()` | < 1 ms |
| 2. MediaPipe Pose | Detección + 33 landmarks (x,y,z,vis) | 15–25 ms |
| 3. Cómputo JBC | Normalización + B=joint−parent, C=Δframe | < 1 ms |
| 4. Buffer FIFO | Insertar frame, descartar el más antiguo | < 0.1 ms |
| 5. Inferencia TFC-GCN | Forward pass del modelo | 15 ms |
| 5. Inferencia BiLSTM | Forward pass del modelo | 2 ms |
| 6. Suavizado | Media móvil sobre últimas K predicciones | < 0.1 ms |
| **Total (TFC-GCN)** | | **~42 ms** |
| **Total (BiLSTM)** | | **~29 ms** |

**Nota crítica sobre latencia percibida:** la primera predicción útil ocurre después
de acumular T=32 frames. A 30 fps esto representa **1.07 segundos** desde el inicio
de la sesión — independiente del modelo elegido. Para ejercicios de gimnasio (repeticiones
de 2–5 segundos), este delay inicial es perfectamente aceptable.

### 4.3 Estrategia de sliding window

```
Frame:  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 ... 32 33 34 35 ...
        ├─────────────── Buffer vacío ──────────────────────────────┤
                                                                    ├── Predicción 1
                                                                    stride=1  ─► Predicción 2
                                                                    stride=16 ─► Predicción 2 (frame 48)
                                                                    stride=32 ─► Predicción 2 (frame 64)
```

| Stride | Nueva pred. cada | Latencia visible | Carga CPU/GPU | Recomendado para |
|:---:|:---:|:---:|:---:|---|
| 1 | 33 ms | Mínima (~42 ms) | Alta (30 infer./s) | Demo en tiempo real, feedback inmediato |
| 8 | 267 ms | Baja | Moderada | Clasificación continua, UI fluida |
| 16 | 533 ms | Aceptable | Baja | Aplicación de tracking, wearable |
| 32 | 1.07 s | Perceptible | Mínima | Logging offline, análisis post-sesión |

Para el TFC-GCN con stride=1 en CPU (15 ms por inferencia), el pipeline puede correr
a tiempo real siempre que MediaPipe no supere los 18 ms/frame. Con stride=8 el modelo
se invoca 3.75 veces/segundo, liberando la CPU entre invocaciones.

### 4.4 Suavizado de predicciones

Las predicciones crudas frame a frame tienen alta varianza (ruido de pose, transiciones).
Se recomienda una **ventana de votación mayoritaria** sobre las últimas K predicciones:

```python
from collections import deque, Counter

pred_buffer = deque(maxlen=5)   # K=5 predicciones

def smooth_prediction(logits):
    pred = logits.argmax().item()
    pred_buffer.append(pred)
    return Counter(pred_buffer).most_common(1)[0][0]
```

Un umbral de confianza adicional evita predicciones espurias:

```python
import torch.nn.functional as F

def predict_with_confidence(logits, threshold=0.6):
    probs = F.softmax(logits, dim=-1)
    confidence, pred = probs.max(dim=-1)
    if confidence.item() < threshold:
        return None, confidence.item()   # "incierto"
    return pred.item(), confidence.item()
```

---

## 5. Topologías de Implementación

### Topología 1 — Procesamiento Local (Laptop / PC de escritorio)

```
┌──────────────────────────────────────────────────────────────┐
│                        PC / Laptop                           │
│                                                              │
│  Webcam USB/integrada ──► MediaPipe CPU ──► TFC-GCN CPU      │
│                                         ──► Pantalla / UI   │
└──────────────────────────────────────────────────────────────┘
```

**Hardware de referencia:** Intel i7 (8+ cores), 16 GB RAM, sin GPU dedicada.

| Parámetro | TFC-GCN | BiLSTM | MLP |
|---|:---:|:---:|:---:|
| Factibilidad tiempo real | ✓ | ✓ | ✓ |
| Latencia pipeline completo | ~42 ms | ~29 ms | ~27 ms |
| Carga CPU (stride=1) | ~45% | ~15% | ~5% |
| RAM total proceso | ~150 MB | ~180 MB | ~250 MB |
| Dependencias | PyTorch, MediaPipe | ídem | ídem |

**Resultado esperado:** clasificación en tiempo real sin drops de frames a 30 fps
con TFC-GCN en stride=8 o mayor. Con stride=1, puede haber variación de latencia
si otros procesos compiten por CPU.

**Caso de uso:** kiosco de gym, aplicación de escritorio, sistema de evaluación
de forma (*form check*) en tiempo real con overlay visual del esqueleto y etiqueta.

---

### Topología 2 — Dispositivo Móvil (Android / iOS)

```
┌─────────────────────────────────────────────────────────────┐
│                     Smartphone                              │
│                                                             │
│  Cámara ──► MediaPipe Tasks (SDK nativo) ──► Modelo ONNX   │
│                                          ──► UI overlay     │
└─────────────────────────────────────────────────────────────┘
```

**Hardware de referencia:** Snapdragon 888 (2021) / Apple A15 Bionic.

**Exportación:**

| Modelo | Exportación ONNX | TFLite | CoreML | Dificultad |
|---|:---:|:---:|:---:|:---:|
| MLP | ✓ directo | ✓ | ✓ | Baja |
| BiLSTM | ✓ directo | ✓ | ✓ | Baja |
| TFC-GCN | ✓ con tracing | Parcial* | ✓ con CoreMLTools | **Alta** |

(*) TFLite no soporta operaciones de indexación dinámica sobre tensores de grafo.
Requiere reescribir las capas GCN como convoluciones densas equivalentes o usar
ONNX Runtime Mobile.

**Tiempos estimados en móvil (Snapdragon 888, CPU ARM Cortex-X1):**

| Modelo | Inferencia CPU | Inferencia GPU (NNAPI/Metal) |
|---|:---:|:---:|
| MLP | ~3 ms | ~1 ms |
| BiLSTM | ~6 ms | ~2 ms |
| TFC-GCN | ~40–60 ms | ~15–20 ms |

**Con GPU del SoC activado (NNAPI en Android / Metal en iOS):**
- BiLSTM y MLP: tiempo real sin problema con delegados GPU estándar.
- TFC-GCN: requiere delegado ONNX Runtime con soporte de custom ops, ~15–20 ms.

**Tamaño de descarga (modelo cuantizado INT8):**

| Modelo | FP32 | INT8 | Ahorro |
|---|:---:|:---:|:---:|
| MLP | 18.8 MB | ~4.8 MB | 74% |
| BiLSTM | 3.3 MB | ~0.85 MB | 74% |
| TFC-GCN | 0.9 MB | ~**230 KB** | 74% |

El TFC-GCN cuantizado en INT8 (~230 KB) es el único modelo entre los tres que podría
empaquetarse dentro del límite de 1 MB de algunas restricciones de aplicaciones de
App Store para modelos bundleados, sin descargas adicionales.

**Caso de uso:** app de entrenamiento personal con feedback en tiempo real sobre el
ejercicio ejecutado, usando la cámara frontal o trasera del teléfono.

---

### Topología 3 — Edge Device (Raspberry Pi / Jetson)

#### 3a — Raspberry Pi 4 (4 GB RAM, ARM Cortex-A72, sin GPU dedicada)

```
┌──────────────────────────────────────────────────────────────┐
│               Raspberry Pi 4                                 │
│  Cámara RPi ──► MediaPipe (limitado) ──► Modelo (CPU ARM)   │
└──────────────────────────────────────────────────────────────┘
```

**Restricción crítica:** MediaPipe PoseLandmarker en ARM Cortex-A72 procesa
~5–8 fps (150–200 ms/frame), lo que impone un límite superior al sistema completo.

| Modelo | Inf. en RPi4 (est.) | Pipeline completo | Fps efectivos |
|---|:---:|:---:|:---:|
| MLP | ~10 ms | ~160–210 ms | ~5 fps |
| BiLSTM | ~15 ms | ~165–215 ms | ~5 fps |
| TFC-GCN | ~80–120 ms | ~230–320 ms | ~3 fps |

**Estrategia viable en RPi4:** procesar a 5 fps con stride=8 (nueva predicción cada
1.6 s). El TFC-GCN es marginal; BiLSTM o MLP son preferibles. Para esta plataforma,
usar MediaPipe con modelo *lite* y reducir resolución de entrada a 480p.

**Buffer mínimo:** a 5 fps, T=32 implica acumular **6.4 segundos** de video antes
de la primera predicción — demasiado para uso interactivo. Se recomienda reducir T a
16 frames (3.2 s) reentrenando el modelo, o usar stride de video (1 de cada 2 frames).

#### 3b — NVIDIA Jetson Nano (4 GB, Maxwell GPU 128 CUDA cores)

```
┌──────────────────────────────────────────────────────────────┐
│                 Jetson Nano                                  │
│  Cámara CSI ──► MediaPipe GPU ──► TFC-GCN (CUDA TensorRT)   │
└──────────────────────────────────────────────────────────────┘
```

| Modelo | Inferencia CUDA | Con TensorRT FP16 | FPS potencial |
|---|:---:|:---:|:---:|
| MLP | ~0.5 ms | ~0.2 ms | 30+ fps |
| BiLSTM | ~1 ms | ~0.4 ms | 30+ fps |
| TFC-GCN | ~3–5 ms | ~1–2 ms | 30 fps |

Con TensorRT, los tres modelos son viables en tiempo real a 30 fps. El cuello de botella
pasa a ser MediaPipe (~10 ms en GPU del Nano).

**Caso de uso:** cámara de seguridad inteligente en un gym, módulo de análisis en
equipamiento de ejercicio (*smart bench press*, *smart squat rack*).

---

### Topología 4 — Servidor REST / Microservicio (CPU Server)

```
┌─────────────────────┐    HTTP/gRPC    ┌──────────────────────────────┐
│  Cliente (app, web) │ ──────────────► │  Servidor (FastAPI/TorchServe│
│                     │ ◄────────────── │  CPU: 32 cores)              │
└─────────────────────┘   predicción    └──────────────────────────────┘
```

En este esquema el cliente solo envía los **landmarks de MediaPipe** (ya extraídos
en el dispositivo), no frames de video. Payload por muestra:

```
33 landmarks × 4 features (x,y,z,visibility) × 32 frames × 4 bytes = 16,896 bytes ≈ 16.5 KB
```

Con compresión gzip: ~3–5 KB por request.

**Throughput del servidor (batch=32, 32 cores):**

| Modelo | Latencia B=32 | Throughput (muestras/s) | Costo AWS c5.xlarge/hr |
|---|:---:|:---:|:---:|
| MLP | 1.90 ms | 16,842 | ~$0.17 |
| BiLSTM | 13.71 ms | 2,333 | ~$0.17 |
| TFC-GCN | 274.73 ms | 116 | ~$0.17 |

Para alta concurrencia (muchos usuarios simultáneos), el MLP y BiLSTM escalan
mejor en CPU. El TFC-GCN requiere más instancias o un servidor con GPU para
mantener el throughput.

**Latencia end-to-end (red incluida):**
- MediaPipe en cliente: ~20 ms
- Serialización + red LAN: ~2 ms
- Inferencia servidor (TFC-GCN B=1): ~15 ms
- Deserialización + respuesta: ~1 ms
- **Total: ~38 ms** — viable para feedback en tiempo real si el servidor es local.

**Con red WAN (internet):** latencia de red ~20–80 ms adicionales. En ese caso
el feedback en tiempo real requiere procesamiento en el cliente o en un servidor
de borde (*edge server*).

---

### Topología 5 — Cloud GPU con Procesamiento por Lotes

```
┌────────────────┐   video MP4   ┌────────────────────────────────────┐
│  App / Gym     │ ─────────────► │  Cloud (Lambda / Cloud Run / Azure │
│  (post-sesión) │ ◄───────────── │  Functions + GPU T4/A10G)          │
└────────────────┘   reporte     └────────────────────────────────────┘
```

Esta topología no es tiempo real: el usuario sube el video de su sesión y recibe
un análisis completo (repeticiones por ejercicio, duración, forma, etc.).

| Parámetro | Valor |
|---|---|
| Input | Video MP4 de la sesión (~10–30 min, 720p) |
| Extracción de poses | MediaPipe en CPU cloud, ~5 fps suficiente |
| Batch de inferencia | TFC-GCN con B=128 en GPU T4: ~2 ms/muestra |
| Costo por sesión | < $0.001 (tiempo de cómputo: 2–5 segundos por sesión) |
| Latencia | 30–120 segundos (extracción de poses es el cuello de botella) |

**Caso de uso:** plataforma de análisis de rendimiento deportivo, personal trainer
que revisa la técnica de sus clientes, análisis de progreso a lo largo del tiempo.

---

## 6. Comparativa de Topologías

| Topología | Modelo recomendado | Latencia visible | Complejidad impl. | Costo infra |
|---|---|:---:|:---:|:---:|
| Laptop / PC | TFC-GCN o BiLSTM | ~40–45 ms | Baja | $0 |
| Mobile (app) | BiLSTM (TFLite) | ~30 ms | Media | $0 |
| Mobile (alto rendimiento) | TFC-GCN (ONNX Runtime) | ~25 ms | Alta | $0 |
| RPi 4 (no tiempo real) | BiLSTM o MLP | ~200 ms | Media | ~$50 hw |
| Jetson Nano (tiempo real) | TFC-GCN (TensorRT) | ~15 ms | Alta | ~$100 hw |
| REST API (LAN) | TFC-GCN o BiLSTM | ~40 ms | Baja | $20–50/mes |
| REST API (WAN) | BiLSTM | ~100–200 ms | Baja | $20–50/mes |
| Cloud batch | TFC-GCN (mejor acc/param) | 30–120 s | Media | < $0.001/sesión |

---

## 7. Recomendaciones por Escenario

### 7.1 Aplicación de fitness personal (prioridad: UX fluida)
**→ BiLSTM**, desplegado como TFLite en el smartphone.  
Razón: 89.64% de accuracy, 2 ms de inferencia, exportación trivial a TFLite/CoreML,
sin dependencias de custom ops. El TFC-GCN no justifica la complejidad de despliegue
para una mejora de accuracy negativa o marginal.

### 7.2 Equipamiento de gym con cámara dedicada (PC embebido)
**→ TFC-GCN v1**, corriendo en PyTorch CPU con stride=8.  
Razón: el hardware es estable y controlado, no hay restricciones de SDK móvil,
el modelo más pequeño (756 KB) facilita actualizaciones OTA, y la interpretabilidad
del grafo permite generar reportes visuales sobre qué articulaciones detectó el modelo.

### 7.3 Análisis post-sesión en la nube
**→ TFC-GCN v1**, procesamiento en batch con GPU.  
Razón: con GPU la latencia del GCN desaparece como problema, y se obtiene la mejor
relación calidad/tamaño de modelo. El costo de inferencia es despreciable.

### 7.4 Dispositivo embebido con restricciones severas (RPi, microcontrolador)
**→ MLP cuantizado INT8** (si T no importa) o **BiLSTM cuantizado**.  
Razón: MLP es 10× más rápido que GCN en CPU, sin GCN ops. Con cuantización INT8,
el MLP pesa ~4.8 MB y el BiLSTM ~848 KB. El TFC-GCN INT8 sería ~189 KB pero
su latencia GCN sigue siendo alta sin aceleración de grafo.

### 7.5 Investigación y explainabilidad
**→ TFC-GCN v1**, con visualización de atención sobre el grafo del esqueleto.  
Razón: los pesos del graph attention por bloque pueden mapearse a joints anatómicos,
generando visualizaciones del tipo "el modelo se fijó en las caderas y las rodillas
para clasificar squat". Esto no es posible con BiLSTM ni MLP sin técnicas adicionales
(Grad-CAM, SHAP).

---

## 8. Limitaciones del Sistema Completo

### 8.1 MediaPipe es el cuello de botella real

En todas las topologías de tiempo real, **MediaPipe domina la latencia**, no el modelo:

```
Pipeline TFC-GCN:   [MediaPipe: 20ms] + [JBC: 1ms] + [GCN: 15ms] = 36ms
Pipeline BiLSTM:    [MediaPipe: 20ms] + [flat: 0ms] + [LSTM: 2ms] = 22ms
                                         ↑
                            Optimizar MediaPipe tiene más
                            impacto que cambiar el modelo
```

Alternativas para reducir latencia de MediaPipe:
- Reducir resolución de entrada (640×480 en lugar de 1280×720): −30–50% de latencia
- Usar solo los frames donde hay movimiento (detección por diferencia de frames)
- Saltar frames: procesar 1 de cada 2 → 15 fps de poses, 30 fps de display interpolado

### 8.2 La ventana de T=32 frames impone latencia mínima de 1.07 s

Esta latencia inicial es inherente a la arquitectura de todos los modelos, no solo
del TFC-GCN. Soluciones:
- Mostrar al usuario "preparando…" durante la acumulación
- Reducir T a 16 frames (~0.53 s) reentrenando — a costo de menor contexto temporal
- Usar predicciones preliminares (modelos en cascada: MLP rápido hasta T=32, luego GCN)

### 8.3 Variabilidad por condiciones del ambiente

Los modelos fueron entrenados con videos de Kaggle en condiciones controladas. En
producción, las siguientes condiciones degradan la calidad de poses de MediaPipe
y, por ende, la accuracy del clasificador:

| Condición | Impacto en MediaPipe | Mitigación |
|---|:---:|---|
| Ropa holgada | Medio | Augmentación con variación de silueta |
| Oclusión parcial (mancuernas) | Alto | Interpolación de joints ocultos |
| Iluminación deficiente | Alto | Normalización de imagen, retrain |
| Cámara en ángulo oblicuo | Medio | Normalización por rotación del esqueleto |
| Múltiples personas en frame | Alto | Tracking de persona objetivo |

### 8.4 Clases problemáticas persisten en producción

Independientemente del modelo y la topología, los ejercicios con alta similitud anatómica
generan errores consistentes:

| Par confuso | Similarity score* | Diferencia clave |
|---|:---:|---|
| deadlift / romanian deadlift | Alta | Posición de rodillas en la fase de descenso |
| bench press / incline bench press | Media-alta | Ángulo del torso (difícil de recuperar de vista lateral) |
| tricep pushdown / tricep dips | Media | Dirección del vector de fuerza |
| push-up / bench press | Media | Presencia/ausencia de banco (no visible en esqueleto) |

(*) Basado en el overlap de errores entre modelos.

---

## 9. Hoja de Ruta Técnica para Producción

```
Fase 1 — MVP (1–2 semanas)
  ├── Inferencia local en Python (laptop + webcam)
  ├── TFC-GCN v1 en PyTorch con stride=8
  ├── UI mínima: OpenCV overlay con etiqueta + confianza
  └── Evaluación con usuarios reales en gym

Fase 2 — Optimización (2–4 semanas)
  ├── Exportar a ONNX (torch.onnx.export con tracing)
  ├── Cuantización INT8 post-entrenamiento (torch.quantization)
  ├── Medir latencia en hardware objetivo (mobile/edge)
  └── Benchmark de accuracy post-cuantización (degradación esperada: <1pp)

Fase 3 — Despliegue móvil / edge (1–2 meses)
  ├── Mobile: ONNX Runtime Android/iOS
  ├── Edge: TensorRT en Jetson si hay GPU; ONNX Runtime en RPi
  ├── Pipeline de datos: cliente envía landmarks, servidor clasifica
  └── Sistema de logging y análisis de sesiones

Fase 4 — Mejora continua
  ├── Recolectar datos de usuarios reales para fine-tuning
  ├── Agregar clases nuevas (reentrenar solo la cabeza FC)
  ├── Considerar reducción de T=32 a T=16 para menores latencias
  └── Explorar distilación del TFC-GCN hacia un modelo aún más pequeño
```

---

*Generado como parte del trabajo final de MIA304 — VCP, UdeSA, Abril 2026*
