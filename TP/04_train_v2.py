"""
TFC-GCN v2: reentrenamiento con hiperparámetros ajustados al dataset.

─── Motivación ────────────────────────────────────────────────────────────────
Los baselines (baseline_a_mlp.py, baseline_b_lstm.py) mostraron que el
optimizer SGD+Nesterov con LR=0.1 —importado directamente del paper para
NTU RGB+D (~40K muestras)— es subóptimo para este dataset de ~1.5K muestras.
El BiLSTM con Adam alcanzó 89.64%, superando al TFC-GCN v1 (87.87%).

─── Cambios respecto a 04_train.py (v1) ───────────────────────────────────────
  [1] Optimizer:   SGD+Nesterov(LR=0.1, warmup) → Adam(LR=1e-3)
  [2] LR schedule: WarmupCosine custom           → CosineAnnealingLR estándar
  [3] Augmentación: temporal flip + ruido gaussiano
                  → + flip horizontal con swap de joints izquierda/derecha

  La arquitectura (03_tfc_gcn_model.py) y el resto de hiperparámetros
  (batch_size, weight_decay, dropout, epochs, grad_clip) se mantienen iguales
  para aislar el efecto de los tres cambios.

─── Ejecución ──────────────────────────────────────────────────────────────────
  python 04_train_v2.py                          # defaults
  python 04_train_v2.py --epochs 100 --output results_v2
"""
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import sys
sys.path.insert(0, str(Path(__file__).parent))

# Importar el modelo sin modificarlo
_spec = importlib.util.spec_from_file_location(
    "_model", Path(__file__).parent / "03_tfc_gcn_model.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
TFCGCN          = _mod.TFCGCN
count_parameters = _mod.count_parameters

# ── Pares L/R del esqueleto MediaPipe (33 joints) ─────────────────────────────
# Usado para flip horizontal: al espejear se intercambian los joints L y R
LR_PAIRS = [
    (1,  4),   # inner eye
    (2,  5),   # eye
    (3,  6),   # outer eye
    (7,  8),   # ear
    (9,  10),  # mouth corner
    (11, 12),  # shoulder
    (13, 14),  # elbow
    (15, 16),  # wrist
    (17, 18),  # pinky
    (19, 20),  # index finger
    (21, 22),  # thumb
    (23, 24),  # hip
    (25, 26),  # knee
    (27, 28),  # ankle
    (29, 30),  # heel
    (31, 32),  # foot index
]


# ── Normalización ──────────────────────────────────────────────────────────────

def compute_norm_stats(items: list) -> tuple:
    all_feats = [np.load(it['feature_path']) for it in items if it.get('feature_path')]
    data = np.stack(all_feats)           # (N, 9, T, V)
    mean = data.mean(axis=(0, 2, 3))     # (9,)
    std  = data.std(axis=(0, 2, 3))      # (9,)
    return mean.astype(np.float32), np.where(std < 1e-6, 1.0, std).astype(np.float32)


# ── Dataset con augmentación extendida ────────────────────────────────────────

class ExerciseDatasetV2(Dataset):
    """
    Dataset idéntico a ExerciseDataset pero con una augmentación extra:
    flip horizontal con intercambio de joints izquierda/derecha.

    Augmentaciones activas en entrenamiento:
      [A] Flip temporal (p=0.5)          — mismo que v1
      [B] Ruido gaussiano σ=0.01         — mismo que v1
      [C] Flip horizontal + swap L/R (p=0.5)  — NUEVO en v2
    """

    def __init__(self, items: list, augment: bool = False,
                 mean: np.ndarray = None, std: np.ndarray = None):
        self.items   = [it for it in items if it.get('feature_path')]
        self.augment = augment
        self.mean    = mean[:, None, None] if mean is not None else None
        self.std     = std[:, None, None]  if std  is not None else None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        feat = np.load(self.items[idx]['feature_path']).astype(np.float32)  # (9,T,V)

        if self.augment:
            feat = self._augment(feat)

        if self.mean is not None:
            feat = (feat - self.mean) / self.std

        feat = torch.from_numpy(feat)
        return feat[0:3], feat[3:6], feat[6:9], \
               torch.tensor(self.items[idx]['label'], dtype=torch.long)

    def _augment(self, feat: np.ndarray) -> np.ndarray:
        # [A] Flip temporal
        if np.random.rand() > 0.5:
            feat = feat[:, ::-1, :].copy()

        # [B] Ruido gaussiano
        feat = feat + np.random.normal(0, 0.01, feat.shape).astype(np.float32)

        # [C] Flip horizontal con swap de joints L/R
        if np.random.rand() > 0.5:
            feat = feat.copy()
            # Negar el canal x de cada feature (Jx=0, Bx=3, Cx=6)
            feat[[0, 3, 6]] *= -1.0
            # Intercambiar joints izquierdo/derecho en la dimensión V
            for l, r in LR_PAIRS:
                feat[:, :, [l, r]] = feat[:, :, [r, l]]

        return feat


# ── Entrenamiento ──────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, train: bool) -> tuple:
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x_J, x_B, x_C, labels in loader:
            x_J, x_B, x_C, labels = (x_J.to(device), x_B.to(device),
                                      x_C.to(device), labels.to(device))
            logits = model(x_J, x_B, x_C)
            loss   = criterion(logits, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct    += (logits.argmax(1) == labels).sum().item()
            n          += labels.size(0)
    return total_loss / max(n, 1), correct / max(n, 1)


def train_model(model, train_loader, val_loader, device, output_dir,
                epochs, lr, weight_decay):
    output_dir.mkdir(parents=True, exist_ok=True)

    criterion = nn.CrossEntropyLoss()
    # [Cambio 1] Adam en lugar de SGD+Nesterov
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # [Cambio 2] CosineAnnealingLR en lugar de WarmupCosine custom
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


# ── Evaluación ─────────────────────────────────────────────────────────────────

def evaluate(model, loader, device, class_names, output_dir, best_val_acc, best_epoch, params):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                  f1_score, confusion_matrix, classification_report)

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x_J, x_B, x_C, y in loader:
            preds = model(x_J.to(device), x_B.to(device), x_C.to(device)).argmax(1).cpu()
            all_preds.extend(preds.numpy())
            all_labels.extend(y.numpy())

    acc  = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    rec  = recall_score(all_labels,  all_preds, average='weighted', zero_division=0)
    f1   = f1_score(all_labels,      all_preds, average='weighted', zero_division=0)
    cm   = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds,
                                   target_names=class_names, zero_division=0)

    print("\n" + "=" * 60)
    print("EVALUACIÓN EN TEST — TFC-GCN v2 (hiperparámetros ajustados)")
    print("=" * 60)
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"Parámetros: {params:,}")
    print("\n" + report)

    metrics = {
        'model': 'TFC-GCN v2',
        'params': params,
        'accuracy': round(float(acc), 6),
        'precision': round(float(prec), 6),
        'recall': round(float(rec), 6),
        'f1': round(float(f1), 6),
        'best_val_acc': round(float(best_val_acc), 6),
        'best_epoch': best_epoch,
        'n_test': len(all_labels),
        'changes_vs_v1': [
            'Optimizer: Adam(LR=1e-3) en lugar de SGD+Nesterov(LR=0.1)',
            'LR schedule: CosineAnnealingLR en lugar de WarmupCosine custom',
            'Augmentación: + flip horizontal con swap de joints L/R (p=0.5)',
        ],
    }
    with open(output_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    with open(output_dir / 'report.txt', 'w') as f:
        f.write(f"TFC-GCN v2 — hiperparámetros ajustados\n"
                f"Accuracy:  {acc:.4f}\nPrecision: {prec:.4f}\n"
                f"Recall:    {rec:.4f}\nF1-Score:  {f1:.4f}\n"
                f"Parámetros: {params:,}\n\n" + report)

    # Confusion matrix
    try:
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(13, 11))
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
        sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Oranges',
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
    except ImportError:
        fig, ax = plt.subplots(figsize=(13, 11))
        ax.imshow(cm, cmap='Oranges')
    ax.set_title('Confusion Matrix — TFC-GCN v2 (Adam + flip H)', pad=14)
    ax.set_ylabel('True Label'); ax.set_xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrix.png', dpi=150); plt.close()

    return metrics


def save_training_curves(history, output_dir):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history['train_loss']) + 1)

    ax1.plot(epochs, history['train_loss'], label='Train')
    ax1.plot(epochs, history['val_loss'],   label='Val')
    ax1.set_title('Loss — TFC-GCN v2')
    ax1.set_xlabel('Época'); ax1.set_ylabel('Cross-Entropy Loss')
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, history['train_acc'], label='Train')
    ax2.plot(epochs, history['val_acc'],   label='Val')
    ax2.set_title('Accuracy — TFC-GCN v2')
    ax2.set_xlabel('Época'); ax2.set_ylabel('Accuracy')
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    path = output_dir / 'training_curves.png'
    plt.savefig(path, dpi=150); plt.close()
    print(f"  → {path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description='TFC-GCN v2 con hiperparámetros ajustados')
    parser.add_argument('--metadata',     default='processed_data/metadata.json')
    parser.add_argument('--output',       default='results_v2')
    parser.add_argument('--epochs',       type=int,   default=100)
    parser.add_argument('--batch-size',   type=int,   default=32)
    parser.add_argument('--lr',           type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--device',       default='auto')
    args = parser.parse_args()

    device = ('cuda' if torch.cuda.is_available() else 'cpu') \
             if args.device == 'auto' else args.device
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("TFC-GCN v2 — Hiperparámetros ajustados al dataset")
    print("=" * 65)
    print(f"Cambios vs v1:")
    print(f"  [1] Optimizer:    Adam(LR={args.lr}) en lugar de SGD+Nesterov(LR=0.1)")
    print(f"  [2] LR schedule:  CosineAnnealingLR en lugar de WarmupCosine custom")
    print(f"  [3] Augmentación: + flip horizontal con swap de joints L/R")
    print(f"Device: {device} | Output: {output_dir}")

    with open(args.metadata) as f:
        meta = json.load(f)

    print("\nComputando normalización sobre train...")
    mean, std = compute_norm_stats(meta['train'])
    np.save(output_dir / 'norm_stats.npy', np.stack([mean, std]))

    train_ds = ExerciseDatasetV2(meta['train'], augment=True,  mean=mean, std=std)
    val_ds   = ExerciseDatasetV2(meta['val'],   augment=False, mean=mean, std=std)
    test_ds  = ExerciseDatasetV2(meta['test'],  augment=False, mean=mean, std=std)
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=2)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False,
                              num_workers=2)

    model  = TFCGCN(num_classes=meta['num_classes']).to(device)
    params = count_parameters(model)
    print(f"\nModelo: TFC-GCN | Parámetros: {params:,} (idéntico a v1)")

    history, best_val_acc, best_epoch = train_model(
        model, train_loader, val_loader, device, output_dir,
        epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
    )
    save_training_curves(history, output_dir)

    ckpt = torch.load(output_dir / 'best_model.pth', map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model_state'])

    metrics = evaluate(model, test_loader, device, meta['classes'],
                       output_dir, best_val_acc, best_epoch, params)

    print(f"\n{'=' * 65}")
    print(f"RESULTADO FINAL — TFC-GCN v2")
    print(f"  Test Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"  F1 (weighted): {metrics['f1']*100:.2f}%")
    print(f"  Best Val Acc:  {best_val_acc*100:.2f}% (época {best_epoch})")
    print(f"  Resultados en: {output_dir}/")
    print(f"{'=' * 65}")


if __name__ == '__main__':
    main()
