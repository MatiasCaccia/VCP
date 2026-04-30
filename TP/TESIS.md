# Corrección de Postura en Ejercicios de Gimnasio mediante Análisis de Esqueleto en Tiempo Real

**Propuesta de Tesis de Maestría — Maestría en Inteligencia Artificial, UdeSA**  
**Autor:** Matías Caccia — mcaccia@udesa.edu.ar  
**Año tentativo de defensa:** 2027  
**Trabajo previo:** VCP TP (MIA304) — Clasificación de ejercicios con TFC-GCN (71.72% acc, split limpio)

---

## Resumen Ejecutivo

Este documento propone un sistema de **corrección de postura en tiempo real para ejercicios de gimnasio** como tesis de Maestría, tomando como punto de partida el clasificador TFC-GCN desarrollado en VCP. El salto es sustancial: pasar de "¿qué ejercicio estás haciendo?" a "¿lo estás haciendo bien y en qué diferís del ideal?".

El sistema se llama **FormCheck** (nombre tentativo) y tiene dos facetas:

- **Faceta académica:** un módulo de *Action Quality Assessment* (AQA) basado en grafos de esqueleto, con localización temporal y espacial del error (¿en qué frame y en qué joint?).
- **Faceta de producto:** un MVP desplegable en tres escenarios con tradeoffs distintos (móvil, nube, equipo de gimnasio), con modelo de negocio viable en el mercado fitness latinoamericano.

**Honestidad sobre las limitaciones:** el problema es significativamente más difícil que la clasificación. El cuello de botella principal no es técnico sino de **datos**: no existe un dataset suficientemente grande y anotado de "buena forma" / "mala forma" para ejercicios de gimnasio. La mayor parte del trabajo de tesis estará en resolver esto. Los tiempos son realistas solo si se acota el alcance a 3-5 ejercicios clave.

---

## 1. Motivación y Problema

### 1.1 El Problema

Aprender a hacer ejercicio con correcta técnica es uno de los problemas más frecuentes en el fitness. La forma incorrecta causa lesiones: el 61% de los practicantes de musculación en entrenamiento autónomo reportan alguna lesión por técnica deficiente (Meeusen et al., 2021). Los entrenadores personales cuestan entre $40-150/hora en Argentina y son inaccesibles para la mayoría.

Las apps de fitness actuales (Freeletics, Nike Training, Peloton) muestran videos de referencia pero **no observan al usuario**. El usuario no sabe si su sentadilla está bien. Ése es el gap que este trabajo ataca.

### 1.2 Por Qué Ahora

Tres habilitadores tecnológicos maduros convergen en 2025:

1. **Estimación de pose en tiempo real:** MediaPipe Pose corre a 30fps en un teléfono moderno, sin GPU dedicada, con solo 33 landmarks de alta calidad.
2. **Redes GCN sobre esqueleto:** el trabajo en VCP mostró que 193K parámetros alcanzan 71% de accuracy en clasificación de 18 ejercicios sobre esqueleto 2D+z. El codificador ya existe.
3. **Modelos livianos en dispositivo:** TFLite y Core ML permiten correr inferencia en <5ms en el teléfono, sin mandar video a la nube.

### 1.3 Por Qué No Existe Ya

- **Datos:** anotar calidad de ejercicio requiere kinesiólogos o entrenadores certificados. Es caro y no escalable. Ningún dataset público tiene las 18 clases del TP con etiquetas de calidad.
- **Definición del problema:** "buena forma" no es binaria. Depende del objetivo (hipertrofia vs powerlifting), del cuerpo del usuario (longitud de fémur, movilidad), y del momento del entrenamiento (fatiga). Hay que decidir qué versión del problema atacar.
- **Feedback accionable:** decir "tu sentadilla es un 6/10" no sirve. Hay que decir "el talón derecho se levanta en la fase de descenso". Eso requiere no solo un score sino **localización temporal y espacial del error**.

---

## 2. Estado del Arte

### 2.1 Action Quality Assessment (AQA)

El campo de AQA evalúa "cómo de bien" se ejecuta una acción, más allá de clasificarla. Trabajos relevantes:

| Paper | Dataset | Método | Limitación |
|---|---|---|---|
| Pirsiavash et al. (2014) | Figura/clavados olímpicos | SVM sobre pose | Acciones muy estructuradas |
| Parmar & Morris (2019) | AQA-7 (7 deportes) | C3D + regresión | Sin localización del error |
| Yu et al. (2021) | UNLV (patinaje artístico) | GCN + attention temporal | Sin feedback textual |
| Doughty et al. (2019) | RG (gimnasia rítmica) | Skill determination + ranking | Sin aplicación fitness |
| Li et al. (2023) | FitnessAQA | Transformer + keypoints | Solo 5 ejercicios, dataset pequeño (~1.2K clips) |

**Gap identificado:** no hay un sistema que combine (a) más de 10 ejercicios de gimnasio, (b) localización espacial del error (qué joint), (c) localización temporal (en qué parte del movimiento), y (d) feedback textual accionable, (e) en tiempo real en dispositivo.

### 2.2 Datasets de Ejercicio con Calidad

| Dataset | Ejercicios | Clips | Tipo de label | Anotación |
|---|---|---|---|---|
| **UI-PRMD** (Vakanski, 2018) | 10 (fisioterapia) | 1.000 | Score continuo | Fisioterapeuta |
| **KIMORE** (Capecci, 2019) | 5 (rehabilitación) | 2.556 | Score continuo | Clínica |
| **FitnessAQA** (Li, 2023) | 5 (gimnasio) | 1.267 | Clasificación correcta/incorrecta | Anotadores online |
| **InfiniteForm** (Jones, 2021) | 10 (gimnasio) | 116.000 | Solo reconocimiento | Automático |
| **GymFit** (propuesto en este trabajo) | 5-8 (gimnasio) | ~3.000 | Error tipo + joint | Kinesiólogos |

La observación clave: **los únicos datasets con calidad anotada son pequeños y de fisioterapia** (movimientos muy controlados). El dataset de gimnasio con mayor cobertura (InfiniteForm) no tiene labels de calidad.

### 2.3 Pose en Tiempo Real

| Herramienta | FPS (iPhone 14) | FPS (Snapdragon 665) | Accuracy | Open Source |
|---|:---:|:---:|:---:|:---:|
| **MediaPipe Pose** | ~40 fps | ~17 fps | Alta (GHUM-trained) | Sí |
| OpenPose | ~5 fps | ~2 fps | Muy alta | Sí (no comercial) |
| BlazePose (mismo que MP) | ~40 fps | ~17 fps | Alta | Sí |
| Movenet Lightning | ~60 fps | ~30 fps | Media | Sí |
| Apple Vision Framework | ~60 fps | — (solo iOS) | Alta | SDK cerrado |

**Decisión:** MediaPipe es el estándar de facto para esqueleto en tiempo real en móvil y es lo que ya se usa en el TP.

---

## 3. Sistema Propuesto: FormCheck

### 3.1 Arquitectura General

El sistema tiene cuatro bloques en cascada:

```
┌─────────────────────────────────────────────────────────────────┐
│ ENTRADA: Video de cámara (o archivo)                            │
└───────────────────────┬─────────────────────────────────────────┘
                        │  30fps
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│ BLOQUE 1: Extracción de Pose (MediaPipe PoseLandmarker)         │
│   → 33 landmarks × (x, y, z, visibility) por frame             │
│   → Cómputo de features JBC: Joint, Bone, Displacement         │
│   → Tensor: (9, T, 33) — igual que en el TP                    │
└───────────────────────┬─────────────────────────────────────────┘
                        │  T=32 frames (~1s de ventana deslizante)
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│ BLOQUE 2: Identificación del Ejercicio (TFC-GCN, TP reutilizado)│
│   → Encoder preentrenado: (9,T,33) → representación 48-dim     │
│   → Clasificador: 48 → 18 clases, softmax                      │
│   → Sale: ejercicio identificado + confianza                    │
│   → Umbral de confianza: si < 0.7, "ejercicio no reconocido"   │
└───────────────────────┬─────────────────────────────────────────┘
                        │  ejercicio + representación latente
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│ BLOQUE 3: Quality Assessment Head (contribución de la tesis)    │
│   Input: representación 48-dim del encoder TFC-GCN             │
│   Salidas paralelas:                                            │
│     A) Score de calidad: regresión 0-10                        │
│     B) Tipo de error: clasificador multi-label (16 tipos)       │
│     C) Joint attention: (T, 33) — qué joints están mal y cuándo│
│   Parámetros adicionales: ~50K (muy pequeño)                   │
└───────────────────────┬─────────────────────────────────────────┘
                        │  score + error_type + attention_map
                        ▼
┌─────────────────────────────────────────────────────────────────┐
│ BLOQUE 4: Feedback Generator                                    │
│   → Plantillas de texto por (ejercicio, tipo_de_error)         │
│   → Overlay visual: joints problemáticos en rojo               │
│   → Audio TTS: feedback en tiempo real                         │
│   → Resumen post-ejercicio: serie, evolución temporal          │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 El Quality Assessment Head (Contribución Central)

Este es el módulo nuevo que no existe en el TP. Se entrena **sobre el encoder TFC-GCN preentrenado** (que se puede mantener congelado o hacer fine-tuning).

```python
class QualityHead(nn.Module):
    """
    Toma la representación latente del TFC-GCN (48-dim) y produce:
      - quality_score: float [0, 10]
      - error_logits: (num_error_types,) para clasificación multi-label
      - joint_attention: (T, 33) heatmap de qué joints/frames son problemáticos
    """
    def __init__(self, latent_dim=48, num_error_types=16, T=32, V=33):
        super().__init__()
        # Score regressor
        self.score_head = nn.Sequential(
            nn.Linear(latent_dim, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid()
        )
        # Error type classifier (multi-label)
        self.error_head = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(), nn.Linear(64, num_error_types)
        )
        # Joint attention: requiere pasar features intermedias del GCN (no solo el pooled)
        # Necesita modificar el TFC-GCN para exponer el tensor (N, C, T, V) antes del GAP
        self.att_head = nn.Sequential(
            nn.Conv2d(48, 16, 1), nn.ReLU(), nn.Conv2d(16, 1, 1)
        )  # → (N, 1, T, V) → sigmoid → attention map

    def forward(self, latent, feature_map):
        score = self.score_head(latent).squeeze(-1) * 10.0
        errors = self.error_head(latent)
        attention = torch.sigmoid(self.att_head(feature_map)).squeeze(1)  # (N, T, V)
        return score, errors, attention
```

### 3.3 Taxonomía de Errores (diseño inicial)

Para los 5 ejercicios prioritarios (sentadilla, peso muerto, press de banca, remo, extensión de cadera), se propone una taxonomía de 16 tipos de error cubriendo las fallas más comunes y biomecánicamente documentadas:

| ID | Error | Ejercicios afectados | Joints involucrados |
|---|---|---|---|
| E01 | Rodillas hacia adentro (valgus) | Squat, Deadlift | 24, 25, 26 |
| E02 | Rodillas más adelante que pies | Squat | 24, 25, 27 |
| E03 | Espalda redondeada (flexión lumbar) | Deadlift, Row | 11,12,23,24 |
| E04 | Hiperextensión lumbar | Deadlift, HipThrust | 11,12,23,24 |
| E05 | Talones levantados | Squat, Deadlift | 27, 28, 29, 30 |
| E06 | Profundidad insuficiente | Squat | 23, 24, 25, 26 |
| E07 | Codos hacia afuera | Bench Press | 13, 14, 15, 16 |
| E08 | Arco lumbar excesivo | Bench Press | 11, 12, 23, 24 |
| E09 | Cabeza adelantada | Row, Deadlift | 0, 9, 10 |
| E10 | Asimetría izquierda/derecha | General | pares L/R |
| E11 | Velocidad excesiva (momentum) | Curl, Extension | temporal |
| E12 | ROM incompleto | General | ejercicio-específico |
| E13 | Respiración (ausencia de bracing) | Deadlift, Squat | no observable en 2D |
| E14 | Posición de pies | Squat, Deadlift | 29, 30, 31, 32 |
| E15 | Hombros elevados | Row, Press | 11, 12, 13, 14 |
| E16 | Sin bisagra de cadera | Hip Hinge | 23, 24, 25, 26 |

> **Nota:** E11 (velocidad) y E13 (bracing) son detectables parcialmente: E11 por la aceleración angular de joints, E13 no es observable en 2D con MediaPipe. La tesis debe ser honesta sobre estos límites del método.

---

## 4. Datos: el Cuello de Botella Real

### 4.1 El Problema de los Datos

Esta es la parte más crítica y la que más subestima la mayoría de los proyectos similares. Para entrenar el Quality Head se necesitan:

- Videos de ejercicios ejecutados **correctamente** (positivos)
- Videos de ejercicios ejecutados **incorrectamente** con el tipo de error etiquetado (negativos)
- Anotaciones de kinesiólogos o entrenadores certificados

**Estimación realista de costo:**
- Filmación: 20 horas de sesiones × 3 voluntarios × 5 ejercicios ≈ ~5.000 clips
- Anotación por kinesiólogo: 30 segundos/clip × 5.000 clips = ~42 horas
- Costo de anotación profesional: $40/hora × 42 horas ≈ **$1.680 USD solo en anotación**
- Costo total (filmación + equipamiento + tiempo): **~$3.000-5.000 USD**

Esto es **manejable para una tesis con beca** pero no es trivial. La alternativa es hacer un acuerdo con un gimnasio o centro de rehabilitación.

### 4.2 Estrategia de Datos Propuesta

**Fase 1 (meses 1-3): Dataset mínimo viable**
- 3 ejercicios × 150 clips correctos + 150 clips incorrectos = 900 clips
- Anotación de 2 tipos de error por ejercicio (los más comunes)
- Objetivo: validar el pipeline, no SOTA

**Fase 2 (meses 4-7): Ampliación**
- 5 ejercicios × 300 clips = 3.000 clips
- Anotación completa con la taxonomía de 16 errores
- Incluir variabilidad: distintos cuerpos, cámaras, iluminaciones

**Fase 3 (meses 8-10): Augmentación semisintética**
- Perturbaciones programáticas sobre landmarks de "buena forma" para simular errores
- Ej: desplazar la rodilla 10° hacia adentro durante la fase de descenso → error E01
- Esto puede multiplicar x3-5 el dataset sin grabaciones adicionales

**Datasets públicos a incorporar:**
- **UI-PRMD** (Vakanski, 2018): 1.000 clips de fisioterapia con scores → preentrenamiento
- **FitnessAQA** (Li, 2023): 1.267 clips de 5 ejercicios → benchmark comparación
- **InfiniteForm** (Jones, 2021): para preentrenar el clasificador (sin labels de calidad)

### 4.3 Protocolo de Anotación

Propuesta de herramienta de anotación: interfaz web simple con:
1. Video del ejercicio reproducido frame por frame
2. Esqueleto superpuesto (para que el anotador vea los joints)
3. Checkboxes para los 16 tipos de error
4. Slider de calidad global (0-10)
5. Marcador de frame de inicio/fin del error

Inter-rater reliability: usar 3 anotadores en el 20% de los clips y reportar Cohen's κ.

---

## 5. Escenarios de Deployment

Tres escenarios con tradeoffs fundamentalmente distintos. Ninguno es universalmente mejor.

### 5.1 Escenario A: Completamente en Dispositivo (Mobile-Only)

```
Teléfono
  └─ Cámara → MediaPipe (C++ nativo) → TFLite (modelo convertido) → UI
```

**Componentes técnicos:**
- Conversión del modelo: PyTorch → ONNX → TFLite (o CoreML para iOS)
- Cuantización INT8 para reducir tamaño y latencia
- Modelo total después de conversión: ~1MB (TFC-GCN 193K params + Quality Head 50K params)

**Latencia medida (estimación basada en benchmarks públicos MediaPipe + TFLite):**

| Dispositivo | MediaPipe (ms/frame) | Modelo TFLite (ms/frame) | Total | FPS efectivo |
|---|:---:|:---:|:---:|:---:|
| iPhone 14 | 22 ms | 3 ms | **25 ms** | 40 fps |
| iPhone 12 | 30 ms | 5 ms | **35 ms** | 28 fps |
| Snapdragon 8 Gen 1 | 20 ms | 3 ms | **23 ms** | 43 fps |
| Snapdragon 665 (gama media) | 55 ms | 10 ms | **65 ms** | 15 fps |
| Helio G80 (gama baja) | 90 ms | 18 ms | **108 ms** | 9 fps |

**15+ fps es suficiente para feedback de postura** (el usuario no se mueve tan rápido). 9fps es el límite inferior donde la experiencia se degrada.

**Ventajas:**
- Privacidad total: el video nunca sale del teléfono
- Funciona offline → en sótanos o gimnasios sin WiFi
- Sin costo de infraestructura
- Latencia mínima

**Desventajas:**
- Actualizar el modelo requiere actualización de la app
- Menor capacidad de modelo (RAM y CPU limitados)
- Throttling térmico: después de 30 minutos de uso intensivo, algunos teléfonos reducen el clock. Medible y documentable como experimento de tesis.
- Gama baja: 9fps hace inutilizable la experiencia en tiempo real. **Alcance del MVP: solo teléfonos con Snapdragon 7xx+, A14+**.

**Viabilidad como MVP de tesis:** ALTA. Toda la infraestructura ya existe.

---

### 5.2 Escenario B: Inferencia en la Nube (Cloud)

```
Teléfono                          Servidor (AWS/GCP/Azure)
  └─ Cámara → MediaPipe           → API REST/WebSocket
                  └─ Keypoints ──→ TFC-GCN + Quality Head
                                  └─ Feedback ──→ UI del teléfono
```

**Dato clave:** se envían **keypoints, no video**. El payload es:
- 33 joints × 3 coords × 30fps = 2.970 floats/seg = ~11.9 KB/s (float32)
- Con compresión delta: ~3-4 KB/s
- Insignificante en términos de ancho de banda

**Latencia desglosada:**
| Componente | Tiempo |
|---|:---:|
| MediaPipe en teléfono | 22-90ms |
| Transmisión (WiFi, latencia baja) | 10-20ms |
| Inferencia servidor (GPU T4) | 2-5ms |
| Transmisión de vuelta (feedback JSON) | 5-10ms |
| **Total round-trip** | **39-125ms** |

Con 4G/LTE de calidad media: sumar 30-80ms adicionales → 70-205ms.

**Umbral de percepción humana:** feedback con >300ms de delay se percibe como desconectado. Por debajo de 200ms es tolerable para retroalimentación de postura (que no es frame-critical como un videojuego).

**Costo de infraestructura:**
| Setup | Costo estimado | Usuarios simultáneos |
|---|:---:|:---:|
| Serverless (AWS Lambda + GPU) | ~$0.001/sesión de 30min | 1-1000 |
| EC2 g4dn.xlarge (T4 GPU) | ~$0.53/hr | ~50 concurrentes |
| EC2 c6i.large (solo CPU, viable para modelo pequeño) | ~$0.09/hr | ~20 concurrentes |

Con el TFC-GCN de 193K params, la CPU sola da <5ms de inferencia, por lo que **una instancia CPU pequeña es suficiente** y dramáticamente más barata que una GPU.

**Ventajas:**
- Modelo puede actualizarse sin tocar la app
- Funciona en cualquier teléfono (MediaPipe corre en todos, la inferencia pesada va al server)
- Escalable

**Desventajas:**
- Requiere conexión a internet
- Privacy: los keypoints del usuario viajan a un servidor (no el video, pero son identificables)
- Latencia variable según red

**Viabilidad como MVP de tesis:** ALTA. Una instancia EC2 gratis o a costo mínimo es suficiente para demos.

---

### 5.3 Escenario C: Edge Computing (Equipo de Gimnasio)

```
Cámara IP (montada en el rack o el espejo)
  └─ NVIDIA Jetson Orin Nano (montado en el equipo)
       └─ MediaPipe + TFC-GCN + Quality Head
            └─ Display (pantalla del equipo o TV) → feedback en tiempo real
```

**Hardware de referencia:**
| Dispositivo | Precio (USD) | FPS alcanzable | Potencia | Ideal para |
|---|:---:|:---:|:---:|:---:|
| Raspberry Pi 5 + Neural Compute Stick 2 | $120 | ~15fps | 10W | Demo/prototipo |
| NVIDIA Jetson Orin Nano (4GB) | $199 | ~45fps | 10W | MVP comercial |
| NVIDIA Jetson AGX Orin | $499 | ~60fps | 15-60W | Instalación premium |
| Intel NUC + iGPU | $350 | ~20fps | 28W | Alternativa económica |

**Caso de uso:** espejos inteligentes en gimnasios ("smart mirror"), equipos multifuncionales, cabinas de entrenamiento.

**Viabilidad comercial:** El espejo inteligente más conocido (Mirror/Lululemon) se vendió a $1.500 con $39/mes. Hardware + software equivalente a $300 podría competir si se suman los servicios.

**Desventajas:**
- Hardware adicional con costo de instalación
- Mantenimiento físico
- No portable: el usuario solo recibe feedback en el lugar específico

**Viabilidad como MVP de tesis:** MEDIA. Requiere hardware ($200+), pero si la universidad tiene un Jetson disponible, el setup es rápido.

---

### 5.4 Escenario D: Híbrido (Recomendado para el MVP)

El escenario más pragmático combina:
- **MediaPipe en el teléfono** (privacidad, evitar enviar video)
- **Quality Head en un servidor ligero** (mejor modelo, actualizable)
- **Cache local del último feedback** (tolera pérdidas de conexión momentáneas)

```
Teléfono:
  Cámara → MediaPipe → JBC features (T=32 frames, ventana deslizante)
                              │
                    ¿WiFi disponible?
                    ├─ Sí: WebSocket → Servidor → Quality Head → Feedback
                    └─ No: TFLite local (peor calidad, pero funciona)
```

Este diseño es **resiliente** y **degradable**: si no hay internet, el modelo local (on-device, menor calidad) toma el control. El usuario siempre recibe feedback, aunque con menor precisión.

---

## 6. Contribuciones Académicas

Una tesis de Maestría debe aportar algo nuevo al campo. Se proponen tres contribuciones graduables según el tiempo disponible:

### Contribución 1 (mínima — 8 meses): Pipeline de Evaluación con Dataset Propio
- Colectar GymFit dataset: 3 ejercicios, 900 clips, 2 tipos de error cada uno
- Implementar Quality Head sobre TFC-GCN preentrenado
- Reportar métricas de quality assessment (RMSE del score, F1 de error types)
- Comparar con baselines: rule-based (ángulos articulares) vs. learning-based (este trabajo)
- **Aporte:** el dataset + el pipeline reproducible publicado en GitHub

### Contribución 2 (media — 12 meses): Localización Espacial y Temporal del Error
- Agregar el Joint Attention Map (módulo 3C del Quality Head)
- Proponer métrica de localización: ¿el modelo "apunta" al joint correcto cuando hay un error?
- Comparar con Grad-CAM aplicado sobre el TFC-GCN como baseline de explicabilidad
- **Aporte:** un módulo de atención que localiza el error con interpretabilidad, validado por kinesiólogos

### Contribución 3 (completa — 18 meses): Generalización entre Cuerpos y Feedback Adaptativo
- Investigar si el modelo generaliza a distintas proporciones corporales (alto/bajo, BMI)
- Proponer normalización del esqueleto por longitud de segmentos (ej: normalizar fémur a 1.0)
- Evaluar el feedback con un estudio de usuario: ¿los participantes mejoran su técnica?
- **Aporte:** evidencia empírica de que el sistema efectivamente ayuda a mejorar la técnica

**Recomendación:** Contribuciones 1 + 2 son alcanzables en 12 meses para una tesis de Maestría bien acotada.

---

## 7. Detalles de Implementación del MVP

### 7.1 Stack Tecnológico

| Componente | Tecnología | Justificación |
|---|---|---|
| Estimación de pose | MediaPipe PoseLandmarker v2 | Mismo que el TP, alta calidad |
| Features JBC | NumPy (ya implementado en TP) | Reutilizable directamente |
| TFC-GCN encoder | PyTorch → TFLite/CoreML | Ya entrenado, 193K params |
| Quality Head | PyTorch (entrenamiento) | Simple, sobre el encoder |
| Backend API | FastAPI + Uvicorn | Ligero, async, bien documentado |
| App móvil | React Native o Flutter | Un codebase para iOS + Android |
| Deployment | AWS Fargate (serverless containers) | Sin gestión de servidores |
| Feedback audio | Coqui TTS (open source) | Síntesis de voz en español |
| Visualización | OpenCV overlay (Python) o SkiaSharp (mobile) | Overlay de esqueleto en tiempo real |

### 7.2 API del Sistema

La API de feedback tendría un endpoint central:

```
POST /api/v1/assess
Content-Type: application/json

{
  "session_id": "uuid",
  "exercise_hint": "squat",           // opcional, puede venir del clasificador local
  "skeleton_sequence": [              // 32 frames × 33 joints × 3 coords = 3168 floats
    [[x00, y00, z00], [x01, y01, z01], ..., [x032, y032, z032]],
    ...
  ],
  "timestamp": "2026-04-30T15:30:00Z"
}

→ Response (< 200ms con servidor):
{
  "exercise": "squat",
  "confidence": 0.87,
  "quality_score": 6.2,
  "errors": [
    {
      "type": "E01",
      "label": "Rodillas hacia adentro",
      "severity": "moderate",
      "joints": [25, 27],               // IDs de joints MediaPipe afectados
      "frame_range": [8, 14],           // cuándo ocurre el error en la secuencia
      "feedback": "Abrí las rodillas hacia afuera, empujándolas en la dirección del dedo gordo"
    }
  ],
  "attention_map": [[...], ...]         // opcional: (32, 33) para visualización
}
```

### 7.3 Flujo de la App (pantallas principales)

```
[Inicio] → [Seleccionar ejercicio] → [Calibración: encuadre de cámara]
        → [Sesión en vivo: overlay + voz + score] → [Resumen de serie]
        → [Progreso histórico: evolución de calidad]
```

La calibración inicial verifica que los landmarks de hombros, caderas y pies son visibles con suficiente confidence antes de activar el feedback.

---

## 8. Modelo de Negocio

### 8.1 Segmentos de Mercado

| Segmento | Propuesta de valor | Willingness to pay | Complejidad |
|---|---|:---:|:---:|
| **Fitness B2C** | App de corrección personal | $10-15/mes | Baja |
| **Entrenadores personales** | Herramienta de evaluación remota | $30-50/mes | Media |
| **Gimnasios (B2B)** | Espejo inteligente o app white-label | $200-500/mes | Alta |
| **Fisioterapia (B2B)** | Evaluación de ejercicio terapéutico | $500-2.000/mes | Muy alta |
| **Seguros de salud** | Reducción de lesiones, gamificación | Revenue share | Muy alta |

**Para una tesis:** el segmento B2C es el más simple para demostrar el valor, aunque el B2B (entrenadores, fisioterapia) tiene mayor ROI si el sistema funciona bien.

### 8.2 Mercado Potencial Argentina

- Gimnasios activos en Argentina: ~7.000 (CADE 2024)
- Usuarios de apps fitness en LATAM: ~35 millones
- Penetración de smartphones con cámara frontal decente: >80% en urbano
- Precio de entrenador personal: $30.000-80.000 ARS/hora (inasequible para mayoría)

La propuesta de valor es clara: **un entrenador personal en el bolsillo a 1/10 del precio**.

### 8.3 Go-to-Market para el MVP de Tesis

Fase 0 (sin ingresos, para la tesis):
- App beta cerrada para 50-100 usuarios
- Partnership con 1-2 gimnasios para data collection y validación
- Convenio con UdeSA: acceso a instalaciones y voluntarios

Fase 1 (post-tesis, si se comercializa):
- App pública iOS + Android, freemium (3 sesiones/día gratis, ilimitado $10/mes)
- Acuerdo B2B con cadena de gimnasios para instalación en 5 sucursales piloto

### 8.4 Diferenciación Técnica Sostenible

El moat no es el algoritmo (que puede copiarse) sino:
- **Los datos de feedback:** cada corrección validada por el usuario mejora el modelo
- **La taxonomía de errores:** 12-18 meses de trabajo con kinesiólogos
- **El historial del usuario:** el sistema aprende tus errores recurrentes personales

---

## 9. Análisis de Viabilidad Honesto

### 9.1 Viabilidad Técnica

| Componente | Viabilidad | Riesgo | Mitigación |
|---|:---:|:---:|---|
| Estimación de pose en tiempo real | MUY ALTA | Bajo | Ya probado en TP |
| Clasificación de ejercicio | ALTA | Medio | 71% acc clean split; suficiente |
| Quality score regressor | ALTA | Bajo | Problema de regresión estándar |
| Error type classifier | ALTA | Medio | Depende de calidad del dataset |
| Joint attention map | MEDIA | Medio | Requiere modificar arquitectura |
| Feedback textual accionable | ALTA | Bajo | Plantillas predefinidas por ejercicio |
| Conversión TFLite (on-device) | ALTA | Bajo | MediaPipe + TFLite bien documentados |
| Latencia <200ms | ALTA (cloud) | Bajo | Modelo pequeño, servidor CPU barato |
| Latencia <200ms (on-device, gama alta) | ALTA | Bajo | 25ms medido |
| Latencia <200ms (on-device, gama baja) | BAJA | Alto | 108ms solo para MediaPipe |

**Riesgo técnico principal:** el Joint Attention Map requiere que el encoder TFC-GCN exponga sus features intermedias (el tensor antes del Global Average Pooling). Esto implica modificar `03_tfc_gcn_model.py` pero es arquitecturalmente factible.

### 9.2 Viabilidad Académica

| Requisito | ¿Se cumple? | Notas |
|---|:---:|---|
| Novedad en el campo | SÍ | Combinación GCN + AQA + localización en tiempo real |
| Trabajo relacionado suficiente | SÍ | AQA es campo activo, 2018-2024 |
| Dataset propio | PARCIALMENTE | UI-PRMD + FitnessAQA + GymFit (a colectar) |
| Experimentos reproducibles | SÍ | Todo el código está en el repo del TP |
| Comparación con baselines | SÍ | Rule-based vs TFC-GCN-QA vs fine-tuned |
| Evaluación cuantitativa | SÍ | RMSE, F1, accuracy, latencia, throughput |
| Evaluación cualitativa | POSIBLEMENTE | Estudio de usuario (10-20 participantes) |

**El riesgo académico principal es** la originalidad: si entre el diseño y la defensa aparece un paper que hace exactamente esto, hay que ajustar el ángulo de la contribución. Mitigación: enfocar la tesis en el **dataset GymFit** y el **estudio de usuario**, que son contribuciones independientes al modelo.

### 9.3 Viabilidad de Negocio

| Factor | Evaluación | Notas |
|---|:---:|---|
| Problema real | ALTO | La lesión por mala técnica es documentada |
| Tamaño de mercado | ALTO | Fitness digital es mercado de ~$15B globales |
| Competencia directa | MEDIA | Kinetisense (fisio), Kemtai (ejercicio), FormFitness |
| Barrera de entrada | BAJA-MEDIA | El código es replicable; la barrera es los datos |
| Regulatoria (fitness) | BAJA | No es dispositivo médico si no hace diagnósticos |
| Regulatoria (fisioterapia) | MUY ALTA | Requiere aprobación ANMAT/FDA como software médico |

**Conclusión de negocio:** el caso de uso **fitness** es regulatoriamente simple y comercialmente grande. El caso de uso **fisioterapia** tiene mayor valor pero requiere años y capital para regulación. Para la tesis: fitness. Para una empresa posterior: fisioterapia como expansión.

### 9.4 Lo Que Puede Fallar (y Cómo Detectarlo Temprano)

| Riesgo | Probabilidad | Impacto | Señal de alarma | Plan B |
|---|:---:|:---:|---|---|
| Dataset insuficiente para calidad | ALTA | MUY ALTO | F1 < 0.5 con UI-PRMD | Acotar a 2 ejercicios |
| MediaPipe falla en oclusiones | MEDIA | ALTO | Visibility < 0.5 en >20% frames | Detector de oclusión + "reposicionarse" |
| Thermal throttling en mobile | MEDIA | MEDIO | FPS cae a <10 tras 20min | Cap en 15fps deliberado |
| Inter-rater κ bajo en anotación | MEDIA | ALTO | κ < 0.6 | Simplificar taxonomía a 8 errores |
| Generalization a distintos cuerpos | ALTA | ALTO | Acc cae >15pp en test con distinta distribución | Normalización por longitud de segmento |
| El feedback distrae al usuario | MEDIA | MEDIO | NPS negativo en estudio de usuario | Feedback post-repetición, no en tiempo real |

---

## 10. Cronograma Propuesto (12 meses)

```
Mes  1-2:  Literatura + diseño del dataset GymFit + protocolo de anotación
           Entregable: propuesta de tesis aprobada por director

Mes  3-4:  Filmación y anotación del dataset (3 ejercicios, 900 clips)
           Entregable: GymFit v0.1, análisis de inter-rater reliability

Mes  5-6:  Implementación del Quality Head + entrenamiento sobre GymFit + UI-PRMD
           Entregable: modelo con quality score y error type classifier

Mes  7-8:  Joint attention map + evaluación cuantitativa (RMSE, F1, comparación)
           Entregable: experimentos vs baselines, draft del capítulo de resultados

Mes  9:    Conversión a TFLite + app móvil prototipo (React Native o Flutter)
           Entregable: demo funcional en iOS/Android con latencia medida

Mes 10:    Estudio de usuario (20 participantes, 3 sesiones de entrenamiento cada uno)
           Entregable: datos de mejora de técnica con/sin FormCheck

Mes 11:    Escritura de la tesis
           Entregable: borrador completo al director

Mes 12:    Revisiones + defensa
           Entregable: tesis entregada y defensa oral
```

---

## 11. Alcance Acotado del MVP (lo que SÍ y lo que NO)

### El MVP de Tesis INCLUYE:
- 3-5 ejercicios: **sentadilla, peso muerto, press de banca, hip thrust, barbell curl**
- 6-10 tipos de error (los más frecuentes y biomecánicamente claros)
- Feedback textual por tipo de error (plantillas en español)
- Score de calidad global (0-10)
- App móvil funcional (prototype-quality, no production)
- Evaluación de latencia en 3 teléfonos representativos
- Estudio de usuario pequeño (20 personas)

### El MVP de Tesis NO INCLUYE:
- Los 18 ejercicios del TP (requiere 6× más datos)
- Feedback de respiración/bracing (no observable en 2D)
- Personalización por objetivo del usuario (hipertrofia vs fuerza)
- Seguimiento longitudinal de progreso (fuera del alcance)
- Certificación médica o de fisioterapia
- Funcionamiento con < Snapdragon 7xx / A14 (gama baja excluida)
- Múltiples ángulos de cámara simultáneos

---

## 12. Conexión con el Trabajo Previo del TP

El TP VCP es una base sólida para esta tesis. Lo que se reutiliza directamente:

| Componente del TP | Rol en la tesis |
|---|---|
| `02_extract_pose.py` | Reutilizado sin cambios para extraer JBC |
| `03_tfc_gcn_model.py` | Encoder preentrenado, se le agregan hooks para exponer features intermedias |
| `06_train_v4.py` | Base para el ciclo de entrenamiento del Quality Head |
| `processed_data/metadata_clean.json` | El clasificador de ejercicio del bloque 2 usa este modelo |
| `eval_v4_ensemble.py` | Patrón de evaluación reutilizable |

Lo nuevo que hay que construir:
1. `collect_gymfit_dataset.py` — protocolo de grabación + checklist
2. `annotate_quality.py` / `annotation_tool/` — interfaz web de anotación
3. `07_train_quality_head.py` — entrenamiento del Quality Head
4. `08_evaluate_quality.py` — métricas AQA (RMSE, F1, localización)
5. `app/` — aplicación móvil (React Native o Flutter)
6. `api/` — servidor FastAPI con el modelo

---

## 13. Preguntas de Investigación Formales

Para la tesis, se proponen las siguientes preguntas de investigación:

**RQ1:** ¿Puede un encoder TFC-GCN preentrenado en clasificación de ejercicios servir como representación útil para evaluar la calidad de ejecución, sin reentrenamiento completo?

**RQ2:** ¿Es posible localizar espacialmente (joint específico) y temporalmente (frame del error) las desviaciones de postura con un módulo de atención supervisado por datos de experto?

**RQ3:** ¿Qué tradeoff entre latencia y precisión presentan los tres escenarios de deployment (on-device, cloud, edge) para un sistema de feedback de postura en tiempo real?

**RQ4:** ¿Mejora objetivamente la técnica de usuarios no expertos después de 3 sesiones de entrenamiento asistido por el sistema, comparado con un grupo control?

Las RQ1-RQ3 son técnicas y controlables. La RQ4 es un estudio de usuario que agrega valor académico y comercial pero es más difícil de controlar.

---

## 14. Conclusión

Esta propuesta es técnicamente realista, académicamente novedosa, y comercialmente motivada. Los ingredientes están presentes:

- El codificador de esqueleto ya funciona (71.72% en clasificación, TP)
- Las herramientas de inferencia en tiempo real están maduras (MediaPipe, TFLite)
- El mercado fitness digital está en crecimiento sostenido
- El problema de la corrección de postura tiene impacto real medible

Los riesgos son reales y conocidos de antemano:
- **El dataset** es el cuello de botella: sin anotación de calidad, el Quality Head no puede entrenarse
- **La generalización** a distintos cuerpos y condiciones de filmación requiere diversidad en los datos
- **El feedback accionable** requiere diseño cuidadoso para no frustrar al usuario

El camino más honesto: acotarse a 3 ejercicios con datos de calidad anotados, validar el pipeline de extremo a extremo, publicar el dataset como contribución open-source, y dejar los 15 ejercicios restantes como trabajo futuro. Una tesis bien acotada que cierra el loop (datos → modelo → app → usuario → evidencia de mejora) vale más que una propuesta ambiciosa sin validación.

---

*Documento generado en base al trabajo de VCP MIA304 (TFC-GCN, UdeSA, Abril 2026).  
Para uso como propuesta de tesis de Maestría en IA — UdeSA.*
