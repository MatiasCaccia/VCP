# TRABAJO FINAL: CLASIFICACIÓN DE EJERCICIOS USANDO TFC-GCN

**Materia:** Visión y Percepción Computarizada (MIA304) - Maestría en IA  
**Objetivo:** Clasificar ejercicios a partir de videos usando posiciones relativas de keypoints y redes neuronales gráficas  
**Arquitectura Principal:** TFC-GCN (Temporal Feature Cross-Extraction Graph Convolutional Network)

---

## 📋 INSTRUCCIONES PARA CLAUDE

Este documento es una guía para que **Claude realice el trabajo final completo**. 

### Cómo usar esta guía:
1. **Copia TODO este contenido** a un chat nuevo con Claude
2. **Sube tus archivos** (videos y papers) a Claude
3. **Claude seguirá automáticamente las etapas** definidas abajo
4. **Entregarás archivos generados** por Claude al profesor

---

## 🎯 ETAPAS DEL TRABAJO

### **ETAPA 1: ANÁLISIS DEL DATASET (Actual)**
*Claude debe hacer esto primero*

**Tarea:** Analizar carpeta `/mnt/user-data/uploads/videos/` para:
- Contar cantidad total de videos
- Identificar clases/ejercicios disponibles
- Listar distribución de videos por clase
- Detectar desbalances
- Proponer 3 alternativas de balanceo

**Salida esperada:**
```
📊 REPORTE DE ANÁLISIS DE DATASET

Total de videos: XXX
Clases identificadas: 
  - squat: XX videos (YY%)
  - bench_press: XX videos (YY%)
  - deadlift: XX videos (YY%)
  ...

Desbalance observado: [SI/NO]

ALTERNATIVAS DE BALANCEO:
1. Estrategia A: [descripción]
   - Pros: ...
   - Contras: ...
   
2. Estrategia B: [descripción]
   - Pros: ...
   - Contras: ...
   
3. Estrategia C: [descripción]
   - Pros: ...
   - Contras: ...

Recomendación: [estrategia elegida]
```

---

### **ETAPA 2: ANÁLISIS DE PAPERS (Después de Etapa 1)**
*Una vez completada Etapa 1, Claude procede aquí*

**Tarea:** Revisar artículos en `/mnt/user-data/uploads/articles/` para:
- Buscar papers sobre TFC-GCN, ST-GCN, ejercicios
- Extraer arquitectura de TFC-GCN
- Identificar funciones de pérdida recomendadas
- Encontrar configuraciones de entrenamiento (learning rate, batch size, epochs)
- Buscar estrategias de evaluación
- Documentar fuentes

**Salida esperada:**
```
📚 ANÁLISIS DE PAPERS DESCARGADOS

ARQUITECTURA TFC-GCN:
[Estructura detallada extraída de papers]

FUNCIONES DE PÉRDIDA RECOMENDADAS:
- Loss 1: [fórmula y explicación]
- Loss 2: [fórmula y explicación]

CONFIGURACIÓN DE ENTRENAMIENTO (SOTA):
- Learning Rate: XX
- Batch Size: XX
- Epochs: XX
- Optimizer: XXX
- [otras configuraciones]

ESTRATEGIAS DE EVALUACIÓN:
- Métrica 1: [definición]
- Métrica 2: [definición]
- ...

FUENTES:
[Lista de papers consultados con citas]
```

---

### **ETAPA 3: DESARROLLO DE CÓDIGO (Después de Etapa 2)**
*Una vez completo análisis de papers, Claude genera código*

#### **3.1 Script de Preparación de Dataset**
**Archivo:** `01_prepare_dataset.py`

Funcionalidades:
- Leer videos de directorio
- Aplicar balanceo elegido en Etapa 1
- Extraer frames de cada video
- Crear splits train/val/test (70/15/15)
- Generar metadata JSON con estructura

```python
# PSEUDOCÓDIGO - Claude debe expandir con detalles
class DatasetPreprocessor:
    def load_videos(self, video_dir):
        # Listar videos, identificar clase
        pass
    
    def apply_balancing(self, strategy):
        # Aplicar estrategia elegida
        pass
    
    def extract_frames(self, video_path, num_frames=16):
        # Extraer N frames equidistantes
        pass
    
    def create_splits(self, train_ratio=0.7):
        # Crear train/val/test
        pass
    
    def save_metadata(self, output_dir):
        # Guardar JSON con estructura
        pass
```

#### **3.2 Script de Extracción de Pose**
**Archivo:** `02_extract_pose.py`

Funcionalidades:
- Usar MediaPipe Pose para extraer 33 keypoints
- Guardar coordenadas (x, y, z) para cada frame
- Calcular posiciones RELATIVAS (ángulos, distancias entre bones)
- Generar tensores de entrada para GCN

```python
class PoseExtractor:
    def __init__(self):
        # Inicializar MediaPipe Pose
        pass
    
    def extract_landmarks(self, frame):
        # Detectar 33 keypoints
        pass
    
    def compute_relative_positions(self, landmarks):
        # Calcular ángulos y distancias entre bones
        # Retorna tensor de características relativas
        pass
    
    def process_video(self, video_path):
        # Extraer poses de todos los frames
        # Retorna tensor (T, 33, 3) o features relativas
        pass
    
    def save_features(self, features, output_path):
        # Guardar como numpy arrays
        pass
```

#### **3.3 Implementación de TFC-GCN**
**Archivo:** `03_tfc_gcn_model.py`

Estructura basada en papers descargados:

```python
import torch
import torch.nn as nn
from torch_geometric.nn import GraphConv

class TemporalFeatureCrossGCN(nn.Module):
    """
    TFC-GCN: Temporal Feature Cross-Extraction Graph Convolutional Network
    
    Arquitectura extraída de papers:
    - Skeleton Graph: 33 nodos (keypoints), aristas predefinidas
    - Temporal Extraction: Convoluciones 1D para capturar movimiento
    - Feature Fusion: Combinar posiciones + ángulos + velocidades
    - Graph Convolution: Modelar relaciones entre joints
    - Classification: MLP para predicción de clase
    """
    
    def __init__(self, num_classes, in_channels=3):
        super().__init__()
        
        # Definir grafo del esqueleto (edges predefinidas)
        self.skeleton_edges = self._define_skeleton_edges()
        
        # Extracción temporal
        self.temporal_conv1d = nn.Conv1d(
            in_channels=in_channels,
            out_channels=64,
            kernel_size=3,
            padding=1
        )
        
        # GCN layers
        self.gcn_layers = nn.ModuleList([
            GraphConv(64, 128),
            GraphConv(128, 256),
            GraphConv(256, 512)
        ])
        
        # Feature fusion (si usa múltiples características)
        self.fusion = nn.Linear(512, 256)
        
        # Clasificación
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    
    def _define_skeleton_edges(self):
        # Definir conexiones naturales del esqueleto
        # Estructura MediaPipe: 33 keypoints
        edges = [
            # Cabeza
            (0, 1), (1, 2), (2, 3), (3, 7), ...
            # Brazos izquierdo
            (11, 13), (13, 15), ...
            # Brazos derecho
            (12, 14), (14, 16), ...
            # Cuerpo
            (11, 23), (12, 24), ...
            # Piernas
            (23, 25), (25, 27), (24, 26), (26, 28), ...
        ]
        return torch.tensor(edges).t().contiguous()
    
    def forward(self, x, edge_index):
        # x: (batch, T, 33, 3) - features por frame
        # edge_index: (2, num_edges) - grafo del esqueleto
        
        batch_size, T, num_nodes, in_channels = x.shape
        
        # Aplicar convolución temporal
        x = x.reshape(batch_size * num_nodes, T, in_channels)
        x = x.permute(0, 2, 1)  # (batch*nodes, channels, T)
        x = self.temporal_conv1d(x)  # (batch*nodes, 64, T)
        x = x.mean(dim=2)  # (batch*nodes, 64) - pooling temporal
        
        # Aplicar GCN layers
        x = x.reshape(batch_size, num_nodes, -1)  # (batch, 33, 64)
        
        for gcn_layer in self.gcn_layers:
            # Procesar cada muestra del batch
            x_gcn_list = []
            for i in range(batch_size):
                out = gcn_layer(x[i], self.skeleton_edges)
                x_gcn_list.append(out)
            x = torch.stack(x_gcn_list)  # (batch, 33, 256)
        
        # Pooling global
        x = x.mean(dim=1)  # (batch, 256)
        
        # Fusion
        x = self.fusion(x)  # (batch, 128)
        
        # Clasificación
        logits = self.classifier(x)  # (batch, num_classes)
        
        return logits
```

#### **3.4 Script de Entrenamiento**
**Archivo:** `04_train.py`

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

class ExerciseClassificationTrainer:
    def __init__(self, model, num_epochs, learning_rate, device='cuda'):
        self.model = model.to(device)
        self.device = device
        self.num_epochs = num_epochs
        
        # Loss y optimizer de papers
        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )
    
    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        
        for batch in tqdm(train_loader, desc="Training"):
            features, labels = batch
            features = features.to(self.device)
            labels = labels.to(self.device)
            
            # Forward
            logits = self.model(features, edge_index)
            loss = self.loss_fn(logits, labels)
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def validate(self, val_loader):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                features, labels = batch
                features = features.to(self.device)
                labels = labels.to(self.device)
                
                logits = self.model(features, edge_index)
                loss = self.loss_fn(logits, labels)
                
                total_loss += loss.item()
                
                _, predicted = torch.max(logits, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
        
        val_accuracy = correct / total
        val_loss = total_loss / len(val_loader)
        
        return val_loss, val_accuracy
    
    def train(self, train_loader, val_loader):
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.num_epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)
            
            print(f"Epoch {epoch+1}/{self.num_epochs}")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_loss:.4f} | Val Accuracy: {val_acc:.4f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), 'best_model.pth')
            else:
                patience_counter += 1
                if patience_counter >= 10:
                    print("Early stopping triggered")
                    break
            
            self.scheduler.step(val_loss)
```

#### **3.5 Script de Evaluación**
**Archivo:** `05_evaluate.py`

```python
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

class ExerciseClassificationEvaluator:
    def __init__(self, model, test_loader, class_names, device='cuda'):
        self.model = model.to(device)
        self.test_loader = test_loader
        self.class_names = class_names
        self.device = device
    
    def evaluate(self):
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in self.test_loader:
                features, labels = batch
                features = features.to(self.device)
                labels = labels.to(self.device)
                
                logits = self.model(features, edge_index)
                _, predicted = torch.max(logits, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Métricas
        accuracy = accuracy_score(all_labels, all_preds)
        precision = precision_score(all_labels, all_preds, average='weighted')
        recall = recall_score(all_labels, all_preds, average='weighted')
        f1 = f1_score(all_labels, all_preds, average='weighted')
        
        # Matriz de confusión
        cm = confusion_matrix(all_labels, all_preds)
        
        # Reporte por clase
        report = classification_report(all_labels, all_preds, target_names=self.class_names)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm,
            'report': report,
            'predictions': all_preds,
            'labels': all_labels
        }
    
    def plot_confusion_matrix(self, cm):
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.class_names,
                    yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300)
        print("Confusion matrix saved as 'confusion_matrix.png'")
    
    def print_results(self, results):
        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)
        print(f"Accuracy:  {results['accuracy']:.4f}")
        print(f"Precision: {results['precision']:.4f}")
        print(f"Recall:    {results['recall']:.4f}")
        print(f"F1-Score:  {results['f1']:.4f}")
        print("\n" + results['report'])
        print("="*60)
```

#### **3.6 Script Principal (Main)**
**Archivo:** `main.py`

Orquesta todo el flujo:

```python
"""
FLUJO PRINCIPAL: Clasificación de Ejercicios con TFC-GCN

Ejecución:
$ python main.py --videos /ruta/videos --papers /ruta/papers --output ./results

Pasos:
1. Preparar dataset (balanceo)
2. Extraer poses (MediaPipe)
3. Crear instancia de TFC-GCN
4. Entrenar modelo
5. Evaluar en test
6. Generar reportes
"""

import argparse
import torch
from pathlib import Path

def main(args):
    print("="*60)
    print("CLASIFICACIÓN DE EJERCICIOS CON TFC-GCN")
    print("="*60)
    
    # 1. PREPARAR DATASET
    print("\n[1/5] Preparando dataset...")
    preprocessor = DatasetPreprocessor()
    preprocessor.load_videos(args.videos)
    preprocessor.apply_balancing("estrategia_recomendada")
    preprocessor.extract_frames()
    preprocessor.create_splits()
    metadata = preprocessor.save_metadata(args.output)
    print(f"  ✓ Dataset preparado: {len(metadata['train'])} train, "
          f"{len(metadata['val'])} val, {len(metadata['test'])} test")
    
    # 2. EXTRAER POSES
    print("\n[2/5] Extrayendo poses con MediaPipe...")
    pose_extractor = PoseExtractor()
    pose_extractor.process_dataset(args.videos, args.output)
    print("  ✓ Poses extraídas para todos los videos")
    
    # 3. CREAR MODELO
    print("\n[3/5] Creando modelo TFC-GCN...")
    num_classes = len(metadata['classes'])
    model = TemporalFeatureCrossGCN(num_classes=num_classes)
    print(f"  ✓ Modelo creado para {num_classes} clases")
    
    # 4. ENTRENAR
    print("\n[4/5] Entrenando modelo...")
    trainer = ExerciseClassificationTrainer(
        model, 
        num_epochs=50,
        learning_rate=0.001
    )
    train_loader = create_dataloader(metadata['train'], batch_size=16)
    val_loader = create_dataloader(metadata['val'], batch_size=16)
    trainer.train(train_loader, val_loader)
    print("  ✓ Entrenamiento completado")
    
    # 5. EVALUAR
    print("\n[5/5] Evaluando en test...")
    evaluator = ExerciseClassificationEvaluator(
        model, 
        create_dataloader(metadata['test'], batch_size=16),
        metadata['classes']
    )
    results = evaluator.evaluate()
    evaluator.print_results(results)
    evaluator.plot_confusion_matrix(results['confusion_matrix'])
    print("  ✓ Evaluación completada")
    
    # Guardar resultados
    save_results(results, args.output)
    print("\n✓ TRABAJO COMPLETADO")
    print(f"  Resultados guardados en: {args.output}/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='TFC-GCN Exercise Classification')
    parser.add_argument('--videos', required=True, help='Ruta a carpeta de videos')
    parser.add_argument('--papers', required=True, help='Ruta a carpeta de papers')
    parser.add_argument('--output', default='./results', help='Ruta de salida')
    parser.add_argument('--epochs', type=int, default=50, help='Número de epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    
    args = parser.parse_args()
    main(args)
```

---

## 📦 REQUISITOS E INSTALACIÓN

### Dependencias Python:
```bash
pip install torch torchvision torchaudio
pip install torch-geometric
pip install mediapipe
pip install opencv-python
pip install scikit-learn
pip install pandas numpy
pip install matplotlib seaborn
pip install tqdm
```

### Estructura de Carpetas Esperada:
```
/mnt/user-data/uploads/
├── videos/
│   ├── squat/
│   │   ├── video_001.mp4
│   │   ├── video_002.mp4
│   │   └── ...
│   ├── bench_press/
│   ├── deadlift/
│   └── ...
├── articles/
│   ├── paper1.pdf
│   ├── paper2.pdf
│   └── ...
└── [otros archivos]
```

---

## 📊 ESPERADO EN LA SALIDA FINAL

Claude debe generar:

**1. Reporte de análisis de dataset (Etapa 1)**
- Cantidad de videos
- Distribución por clase
- Análisis de desbalance
- 3 estrategias de balanceo

**2. Resumen de papers (Etapa 2)**
- Arquitectura TFC-GCN detallada
- Funciones de pérdida recomendadas
- Configuración de entrenamiento
- Fuentes citadas

**3. Códigos Python (Etapa 3)**
- `01_prepare_dataset.py` - Preparación
- `02_extract_pose.py` - Extracción de poses
- `03_tfc_gcn_model.py` - Modelo TFC-GCN
- `04_train.py` - Entrenamiento
- `05_evaluate.py` - Evaluación
- `main.py` - Orquestación

**4. Archivos de resultados**
- `results/metrics.json` - Métricas finales
- `results/confusion_matrix.png` - Matriz de confusión
- `results/model.pth` - Pesos entrenados
- `results/report.txt` - Reporte completo

---

## 🎯 INSTRUCCIÓN FINAL PARA CLAUDE

**Claude, tu trabajo es:**

1. **PRIMERO:** Analizar `/mnt/user-data/uploads/videos/` → Generar Etapa 1
2. **SEGUNDO:** Revisar `/mnt/user-data/uploads/articles/` → Generar Etapa 2
3. **TERCERO:** Generar todos los códigos Python → Generar Etapa 3
4. **ENTREGAR:** Todos los archivos listos para ejecutar

**Requiere:** Que el usuario suba:
- Carpeta `videos/` con subdirectorios por ejercicio
- Carpeta `articles/` con papers PDF

**NO necesita:** Explicaciones largas, solo código funcional y documentado

**Objetivo final:** Usuario ejecuta `python main.py` y obtiene modelo entrenado con TFC-GCN

---

**Fin de instrucciones. ¡Claude puede comenzar!**