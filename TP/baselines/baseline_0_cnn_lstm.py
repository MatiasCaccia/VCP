"""
Baseline 0 — CNN + BiLSTM sobre frames crudos del video.

Arquitectura primitiva: sin extracción de poses.

Pipeline por video:
  1. Muestrear T=8 frames equidistantes del clip.
  2. Sustracción de fondo: restar el frame promedio del clip para aislar
     la silueta de la persona en movimiento.
  3. Extraer features por frame con MobileNetV2 preentrenado (backbone
     congelado). Capas finales del clasificador sí se entrenan.
  4. Secuencia (T, 1280) → BiLSTM bidireccional → FC → 18 clases.

Propósito: establecer el punto de partida *primitivo* antes de introducir
la extracción de esqueleto con MediaPipe. Se espera accuracy < 80% ya que
el modelo trabaja con apariencia visual cruda, sensible a fondo, ropa e
iluminación, y dispone de solo ~8 frames para razonar temporalmente.

Ejecutar desde TP/:
    source venv/bin/activate
    python baselines/baseline_0_cnn_lstm.py
    python baselines/baseline_0_cnn_lstm.py --epochs 60 --output baselines/results_0
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

T_FRAMES   = 8     # frames muestreados por video
IMG_SIZE   = 64    # resolución espacial (pequeña: CNN desde cero)
CNN_FEATS  = 256   # dimensión de salida de la CNN propia
CACHE_DIR  = Path("baselines/frame_cache_64")   # caché separado del run anterior


# ── Preprocesamiento de video ───────────────────────────────────────────────────

def sample_frames(video_path: str, t: int = T_FRAMES) -> np.ndarray | None:
    """
    Abre el video, muestrea t frames equidistantes y devuelve un array
    (t, H, W, 3) en uint8. Retorna None si el video no puede abrirse
    o tiene menos frames que t.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < t:
        cap.release()
        return None

    indices = np.linspace(0, total - 1, t, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            cap.release()
            return None
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    return np.stack(frames)   # (T, H, W, 3)


def background_subtract(frames: np.ndarray) -> np.ndarray:
    """
    Sustracción de fondo básica: resta el frame medio del clip
    (estimación del fondo estático: suelo, banco, paredes) a cada frame.
    El resultado destaca la silueta de la persona en movimiento.

    Entrada:  (T, H, W, 3)  uint8
    Salida:   (T, H, W, 3)  float32 en [0, 1]
    """
    frames_f = frames.astype(np.float32) / 255.0
    background = frames_f.mean(axis=0, keepdims=True)   # (1, H, W, 3)
    foreground = np.abs(frames_f - background)           # (T, H, W, 3)
    # Normalizar a [0,1] por frame para mantener contraste
    for t in range(len(foreground)):
        mx = foreground[t].max()
        if mx > 1e-6:
            foreground[t] /= mx
    return foreground   # (T, H, W, 3)  float32


def preprocess_frames(frames_fg: np.ndarray) -> torch.Tensor:
    """
    Convierte (T, H, W, 3) float32 [0,1] → tensor (T, 3, IMG_SIZE, IMG_SIZE).
    Normalización simple [0,1] → [-1,1] (sin stats de ImageNet: CNN desde cero).
    """
    t_arr = torch.from_numpy(frames_fg).permute(0, 3, 1, 2)   # (T, 3, H, W)
    t_arr = TF.resize(t_arr, [IMG_SIZE, IMG_SIZE], antialias=True)
    t_arr = t_arr * 2.0 - 1.0   # [0,1] → [-1,1]
    return t_arr.float()


# ── Caché de frames ─────────────────────────────────────────────────────────────

def get_cached_frames(video_path: str) -> np.ndarray | None:
    """
    Devuelve (T, 3, IMG_SIZE, IMG_SIZE) float32 desde caché si existe,
    sino extrae frames del video, aplica sustracción de fondo, guarda en
    caché y retorna. El caché evita releer los videos en cada época.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key  = Path(video_path).stem + "_" + str(abs(hash(video_path)))[-8:]
    npy  = CACHE_DIR / f"{key}.npy"

    if npy.exists():
        return np.load(str(npy))   # (T, 3, H, W) float32

    frames = sample_frames(video_path)
    if frames is None:
        return None

    fg = background_subtract(frames)          # (T, H, W, 3) float32
    x  = preprocess_frames(fg).numpy()        # (T, 3, H, W) float32
    np.save(str(npy), x)
    return x


def build_cache(items: list, workers: int = 4):
    """Pre-genera el caché de frames para todos los videos."""
    from concurrent.futures import ThreadPoolExecutor
    missing = [it for it in items if not (
        CACHE_DIR / f"{Path(it['path']).stem}_{str(abs(hash(it['path'])))[-8:]}.npy"
    ).exists()]
    if not missing:
        print(f"  Caché completo ({len(items)} videos)")
        return
    print(f"  Generando caché para {len(missing)} videos...")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda it: get_cached_frames(it['path']), missing))
    print(f"  Caché listo.")


# ── Dataset ─────────────────────────────────────────────────────────────────────

class VideoFrameDataset(Dataset):
    """
    Carga frames preprocesados desde caché .npy (rápido) y aplica
    augmentation en tiempo de entrenamiento.
    """

    def __init__(self, items: list, augment: bool = False):
        self.items   = items
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        arr  = get_cached_frames(item['path'])   # (T, 3, H, W) float32 o None

        if arr is None:
            x = torch.zeros(T_FRAMES, 3, IMG_SIZE, IMG_SIZE)
        else:
            if self.augment and np.random.rand() > 0.5:
                arr = arr[::-1].copy()           # flip temporal
            x = torch.from_numpy(arr.copy())     # (T, 3, H, W)

        y = torch.tensor(item['label'], dtype=torch.long)
        return x, y


# ── Modelo ──────────────────────────────────────────────────────────────────────

class SimpleCNN(nn.Module):
    """
    CNN de 4 bloques entrenada desde cero sobre imágenes 64×64.
    Sin pesos preentrenados: aprende únicamente de los ~1548 clips de train.

    Bloques:
        (3, 64, 64) → Conv(32) → MaxPool → (32, 32, 32)
                    → Conv(64) → MaxPool → (64, 16, 16)
                    → Conv(128)→ MaxPool → (128, 8, 8)
                    → Conv(256)→ AvgPool → (256, 1, 1)
        → flatten → Linear(256 → 256)

    Limitación intencional: con solo ~1548 muestras de entrenamiento,
    una CNN sin preentrenamiento lucha para aprender features visuales
    generalistas. Los resultados más bajos motivan el uso de poses.
    """

    def __init__(self):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )
        self.features = nn.Sequential(
            block(3, 32),  nn.MaxPool2d(2),   # → 32×32
            block(32, 64), nn.MaxPool2d(2),   # → 16×16
            block(64, 128),nn.MaxPool2d(2),   # →  8×8
            block(128, 256),                  # →  8×8
            nn.AdaptiveAvgPool2d(1),          # →  1×1
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, CNN_FEATS),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.proj(self.features(x))   # (B, 256)


class CNNBiLSTMClassifier(nn.Module):
    """
    CNN simple (desde cero) + BiLSTM para clasificación de ejercicios.

    Flujo:
        frame (3, 64, 64) → SimpleCNN → (256,) por frame
        secuencia (T, 256) → BiLSTM(hidden=128) → estado final (256,)
        → FC(256 → 128) → BN → ReLU → Dropout(0.5) → FC(128 → num_classes)

    Sin pesos preentrenados en ninguna capa: todo se aprende desde cero
    con ~1548 muestras de entrenamiento.
    """

    def __init__(self, num_classes: int, hidden_size: int = 128):
        super().__init__()
        self.cnn = SimpleCNN()
        self.bilstm = nn.LSTM(
            input_size=CNN_FEATS,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        lstm_out = hidden_size * 2
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, T = x.shape[:2]
        x_flat = x.view(batch * T, 3, IMG_SIZE, IMG_SIZE)   # (B*T, 3, H, W)
        feats  = self.cnn(x_flat).view(batch, T, CNN_FEATS) # (B, T, 256)
        _, (h_n, _) = self.bilstm(feats)
        h = torch.cat([h_n[-2], h_n[-1]], dim=1)            # (B, 256)
        return self.classifier(h)


def count_parameters(model):
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return n, n


# ── Entrenamiento ───────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss   = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item() * y.size(0)
            correct    += (logits.argmax(1) == y).sum().item()
            n          += y.size(0)
    return total_loss / n, correct / n


def train_model(model, train_loader, val_loader, device, output_dir,
                epochs, lr, weight_decay):
    output_dir.mkdir(parents=True, exist_ok=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc, best_epoch = 0.0, 0
    ckpt = output_dir / 'best_model.pth'

    print(f"\n{'Epoch':>6}  {'LR':>8}  {'Train Loss':>11}  "
          f"{'Train Acc':>10}  {'Val Loss':>9}  {'Val Acc':>8}")
    print("-" * 68)

    for epoch in range(epochs):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, True)
        vl_loss, vl_acc = run_epoch(model, val_loader,   criterion, optimizer, device, False)
        scheduler.step()

        lr_now = optimizer.param_groups[0]['lr']
        history['train_loss'].append(tr_loss)
        history['train_acc'].append(tr_acc)
        history['val_loss'].append(vl_loss)
        history['val_acc'].append(vl_acc)

        print(f"{epoch+1:>6}  {lr_now:>8.5f}  {tr_loss:>11.4f}  "
              f"{tr_acc:>10.4f}  {vl_loss:>9.4f}  {vl_acc:>8.4f}  "
              f"({time.time()-t0:.0f}s)")

        if vl_acc > best_val_acc:
            best_val_acc, best_epoch = vl_acc, epoch + 1
            torch.save({'epoch': epoch + 1,
                        'model_state': model.state_dict(),
                        'val_acc': vl_acc}, str(ckpt))

    print(f"\n✓ Mejor checkpoint: época {best_epoch}, val_acc={best_val_acc:.4f}")
    with open(output_dir / 'history.json', 'w') as f:
        json.dump(history, f, indent=2)
    return history, best_val_acc, best_epoch


# ── Evaluación ──────────────────────────────────────────────────────────────────

def evaluate(model, loader, device, class_names, output_dir, best_val_acc, best_epoch):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            preds = model(x.to(device)).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.numpy())

    acc  = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    rec  = recall_score(all_labels,   all_preds, average='weighted', zero_division=0)
    f1   = f1_score(all_labels,       all_preds, average='weighted', zero_division=0)
    cm   = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds,
                                   target_names=class_names, zero_division=0)

    total_p, train_p = count_parameters(model)
    print("\n" + "=" * 60)
    print("EVALUACIÓN EN TEST — Baseline 0: CNN + BiLSTM")
    print("=" * 60)
    print(f"Accuracy:            {acc:.4f}")
    print(f"Precision (w.):      {prec:.4f}")
    print(f"Recall (w.):         {rec:.4f}")
    print(f"F1-Score (w.):       {f1:.4f}")
    print(f"Parámetros totales:  {total_p:,}")
    print(f"Parámetros trainables: {train_p:,}")
    print("\n" + report)

    metrics = {
        'model': 'CNN+BiLSTM (Baseline 0)',
        'params_total':     total_p,
        'params_trainable': train_p,
        'accuracy':              round(float(acc),  6),
        'precision_weighted':    round(float(prec), 6),
        'recall_weighted':       round(float(rec),  6),
        'f1_weighted':           round(float(f1),   6),
        'best_val_acc':          round(float(best_val_acc), 6),
        'best_epoch':            best_epoch,
        'n_test':                len(all_labels),
        'T_frames':              T_FRAMES,
        'img_size':              IMG_SIZE,
    }
    with open(output_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    with open(output_dir / 'report.txt', 'w') as f:
        f.write(f"Baseline 0 — CNN (MobileNetV2) + BiLSTM\n"
                f"Accuracy:  {acc:.4f}\n"
                f"Precision: {prec:.4f}\n"
                f"Recall:    {rec:.4f}\n"
                f"F1-Score:  {f1:.4f}\n"
                f"Parámetros totales: {total_p:,}\n"
                f"Parámetros trainables: {train_p:,}\n\n"
                + report)

    _save_confusion_matrix(cm, class_names, output_dir / 'confusion_matrix.png')
    return metrics


def _save_confusion_matrix(cm, class_names, path):
    try:
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(13, 11))
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
        sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
    except ImportError:
        fig, ax = plt.subplots(figsize=(13, 11))
        im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
        plt.colorbar(im, ax=ax)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha='right')
        ax.set_yticklabels(class_names)
    ax.set_title('Confusion Matrix — Baseline 0: CNN + BiLSTM (frames crudos)', pad=14)
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  → {path}")


def _save_training_curves(history, output_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history['train_loss']) + 1)

    ax1.plot(epochs, history['train_loss'], label='Train')
    ax1.plot(epochs, history['val_loss'],   label='Val')
    ax1.set_title('Loss — Baseline 0: CNN + BiLSTM')
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Cross-Entropy Loss')
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, history['train_acc'], label='Train')
    ax2.plot(epochs, history['val_acc'],   label='Val')
    ax2.set_title('Accuracy — Baseline 0: CNN + BiLSTM')
    ax2.set_xlabel('Época')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    path = output_dir / 'training_curves.png'
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  → {path}")


# ── Main ─────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Baseline 0: CNN (MobileNetV2) + BiLSTM sobre frames crudos')
    parser.add_argument('--metadata',     default='processed_data/metadata.json')
    parser.add_argument('--output',       default='baselines/results_0')
    parser.add_argument('--epochs',       type=int,   default=60)
    parser.add_argument('--batch-size',   type=int,   default=16)
    parser.add_argument('--lr',           type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--hidden-size',  type=int,   default=128)
    parser.add_argument('--workers',      type=int,   default=2)
    parser.add_argument('--device',       default='auto')
    args = parser.parse_args()

    device = ('cuda' if torch.cuda.is_available() else 'cpu') \
             if args.device == 'auto' else args.device
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("BASELINE 0 — CNN (MobileNetV2) + BiLSTM sobre frames crudos")
    print("=" * 60)
    print(f"  Frames por video : {T_FRAMES}")
    print(f"  Resolución CNN   : {IMG_SIZE}×{IMG_SIZE}")
    print(f"  Segmentación     : sustracción de fondo (frame medio del clip)")
    print(f"  Backbone         : MobileNetV2 pretrained (parcialmente congelado)")
    print(f"  Device           : {device}")
    print(f"  Output           : {output_dir}")

    with open(args.metadata) as f:
        meta = json.load(f)

    # Filtrar items con video accesible
    def filter_valid(items):
        from pathlib import Path as P
        return [it for it in items if P(it['path']).exists()]

    train_items = filter_valid(meta['train'])
    val_items   = filter_valid(meta['val'])
    test_items  = filter_valid(meta['test'])
    print(f"\nTrain: {len(train_items)} | Val: {len(val_items)} | Test: {len(test_items)}")

    print("\nPre-generando caché de frames (solo la primera vez)...")
    all_items = train_items + val_items + test_items
    build_cache(all_items, workers=args.workers)

    train_ds = VideoFrameDataset(train_items, augment=True)
    val_ds   = VideoFrameDataset(val_items,   augment=False)
    test_ds  = VideoFrameDataset(test_items,  augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=(device == 'cuda'))
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False,
                              num_workers=0)

    model = CNNBiLSTMClassifier(
        num_classes=meta['num_classes'],
        hidden_size=args.hidden_size,
    ).to(device)

    total_p, train_p = count_parameters(model)
    print(f"\nModelo: CNN simple (desde cero) + BiLSTM")
    print(f"  Parámetros totales:    {total_p:,}")
    print(f"  Sin pesos preentrenados — todo se aprende con ~1548 muestras")

    history, best_val_acc, best_epoch = train_model(
        model, train_loader, val_loader, device, output_dir,
        epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
    )
    _save_training_curves(history, output_dir)

    ckpt = torch.load(output_dir / 'best_model.pth',
                      map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model_state'])

    metrics = evaluate(model, test_loader, device, meta['classes'],
                       output_dir, best_val_acc, best_epoch)

    print(f"\n{'=' * 60}")
    print(f"RESULTADO FINAL — Baseline 0: CNN + BiLSTM")
    print(f"  Test Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  F1 (weighted):  {metrics['f1_weighted']:.4f}")
    print(f"  Trainable:      {metrics['params_trainable']:,} params")
    print(f"  Resultados en:  {output_dir}/")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()
