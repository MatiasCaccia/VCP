"""
Baseline D — MLP Compacto con presupuesto paramétrico igualado al TFC-GCN.

Motivación:
    El Baseline A (MLP plano, 4.93M params) supera al TFC-GCN (193K params, ~72%)
    en el split limpio (73.74%), pero eso compara de forma injusta: el MLP tiene
    25× más parámetros.  Una pregunta más justa es:

        "Con el mismo presupuesto de parámetros, ¿importa la estructura del grafo?"

    Este baseline responde esa pregunta: aplana (9,32,33)→9.504 (manteniendo
    TODA la información temporal) y usa un MLP con ~190K parámetros, el mismo
    orden de magnitud que el TFC-GCN.  El resultado es un cuello de botella
    extremo en la capa oculta:

        9.504 → 20 → 18 clases   (~190K params)

    El modelo ve la secuencia completa pero no puede procesar los 9.504 valores
    de entrada a través de apenas 20 neuronas ocultas.  En contraste, el TFC-GCN
    usa sus 193K parámetros en convoluciones de grafo y temporales que capturan
    estructura local, siendo mucho más eficiente con el mismo presupuesto.

Comparación de arquitecturas con presupuesto igualado:
    ┌──────────────────────┬──────────────┬──────────────┬──────────┬──────────────┐
    │ Modelo               │ Temporal     │ Grafo esq.   │ Params   │ Clean acc.   │
    ├──────────────────────┼──────────────┼──────────────┼──────────┼──────────────┤
    │ MLP-GAP (Baseline C) │ ✗ (descarta) │ ✗            │  ~47K    │  ?           │
    │ MLP-Compact (este)   │ ✓ (aplanado) │ ✗            │ ~190K    │  ?           │
    │ TFC-GCN v4 ensemble  │ ✓            │ ✓            │ 3×193K   │ 71.72%       │
    │ MLP plano            │ ~ (implícito)│ ✗            │  4.93M   │ 73.74%       │
    └──────────────────────┴──────────────┴──────────────┴──────────┴──────────────┘

    Hipótesis: MLP-Compact < TFC-GCN porque el bottleneck de 20 neuronas es
    insuficiente para comprimir 9.504 entradas en representaciones discriminativas.
    El TFC-GCN, al operar localmente sobre el grafo y la dimensión temporal,
    usa sus parámetros con mucha mayor eficiencia.

Cálculo de parámetros:
    Linear(9504, 20):  9504×20 + 20 = 190.100
    BN(20):            20×2          =      40
    Linear(20, 18):    20×18  + 18  =     378
    ─────────────────────────────────────────
    Total:                           ≈ 190.518  (~193K como TFC-GCN)

Ejecutar desde TP/:
    # Split limpio (el relevante):
    python baselines/baseline_d_mlp_compact.py \\
        --metadata processed_data/metadata_clean.json \\
        --output   baselines/results_d_clean

    # Split original (para la tabla completa):
    python baselines/baseline_d_mlp_compact.py
"""
import argparse
import json
import time
from pathlib import Path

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

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

IN_FEATURES = 9 * 32 * 33   # 9.504 — igual que Baseline A, info temporal intacta
HIDDEN_DIM  = 20             # cuello de botella que iguala el presupuesto a TFC-GCN


# ── Normalización ──────────────────────────────────────────────────────────────

def compute_norm_stats(items):
    """Media y std por canal (9,) sobre el split de train."""
    arrays = [np.load(it['feature_path']) for it in items if it.get('feature_path')]
    data = np.stack(arrays)                   # (N, 9, T, V)
    mean = data.mean(axis=(0, 2, 3))          # (9,)
    std  = data.std(axis=(0, 2, 3))           # (9,)
    std  = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


# ── Dataset ────────────────────────────────────────────────────────────────────

class FlatSkeletonDataset(Dataset):
    """
    Carga tensores (9, T, V), aplica normalización z-score y aplana a 9.504.
    Idéntico al Baseline A — la diferencia está solo en la arquitectura del modelo.
    """

    def __init__(self, items, augment=False, mean=None, std=None):
        self.items   = [it for it in items if it.get('feature_path')]
        self.augment = augment
        self.mean    = mean[:, None, None] if mean is not None else None  # (9,1,1)
        self.std     = std[:, None, None]  if std  is not None else None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        feat = np.load(self.items[idx]['feature_path']).astype(np.float32)  # (9, T, V)

        if self.augment:
            if np.random.rand() > 0.5:                         # flip temporal
                feat = feat[:, ::-1, :].copy()
            feat += np.random.normal(0, 0.01, feat.shape).astype(np.float32)

        if self.mean is not None:
            feat = (feat - self.mean) / self.std

        # El tensor completo se aplana: se preserva TODA la información temporal
        x = torch.from_numpy(feat.flatten())   # (9504,)
        y = torch.tensor(self.items[idx]['label'], dtype=torch.long)
        return x, y


# ── Modelo ─────────────────────────────────────────────────────────────────────

class MLPCompact(nn.Module):
    """
    MLP con presupuesto paramétrico igualado al TFC-GCN (~190K parámetros).

    La entrada 9.504-dimensional se comprime en apenas 20 neuronas ocultas,
    creando un cuello de botella severo.  El modelo tiene acceso a la secuencia
    temporal completa pero carece de la capacidad de procesarla localmente como
    lo hacen los TFC-Blocks y GCN-Layers del TFC-GCN.

    Arquitectura:
        9504 → [Linear → BN → ReLU → Dropout] → 20 → 18 clases
    """

    def __init__(self, in_features: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ── Loop de entrenamiento ──────────────────────────────────────────────────────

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
              f"({time.time()-t0:.1f}s)")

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
    rec  = recall_score(all_labels,  all_preds, average='weighted', zero_division=0)
    f1   = f1_score(all_labels,      all_preds, average='weighted', zero_division=0)
    cm   = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds,
                                   target_names=class_names, zero_division=0)

    print("\n" + "=" * 60)
    print("EVALUACIÓN EN TEST — Baseline D: MLP-Compact")
    print("=" * 60)
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"Parámetros: {count_parameters(model):,}")
    print("\n" + report)

    metrics = {
        'model': 'MLP-Compact',
        'params': count_parameters(model),
        'accuracy': round(float(acc), 6),
        'precision_weighted': round(float(prec), 6),
        'recall_weighted': round(float(rec), 6),
        'f1_weighted': round(float(f1), 6),
        'best_val_acc': round(float(best_val_acc), 6),
        'best_epoch': best_epoch,
        'n_test': len(all_labels),
    }
    with open(output_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    with open(output_dir / 'report.txt', 'w') as f:
        header = (f"Baseline D — MLP-Compact\n"
                  f"Accuracy:  {acc:.4f}\n"
                  f"Precision: {prec:.4f}\n"
                  f"Recall:    {rec:.4f}\n"
                  f"F1-Score:  {f1:.4f}\n"
                  f"Parámetros: {count_parameters(model):,}\n\n")
        f.write(header + report)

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

    ax.set_title('Confusion Matrix — Baseline D: MLP-Compact', pad=14)
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  → {path}")


def _save_training_curves(history, output_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs_range = range(1, len(history['train_loss']) + 1)

    ax1.plot(epochs_range, history['train_loss'], label='Train')
    ax1.plot(epochs_range, history['val_loss'],   label='Val')
    ax1.set_title('Loss — Baseline D: MLP-Compact')
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Cross-Entropy Loss')
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs_range, history['train_acc'], label='Train')
    ax2.plot(epochs_range, history['val_acc'],   label='Val')
    ax2.set_title('Accuracy — Baseline D: MLP-Compact')
    ax2.set_xlabel('Época')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    path = output_dir / 'training_curves.png'
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  → {path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Baseline D: MLP compacto con presupuesto igualado al TFC-GCN',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Split limpio (el relevante para la comparación):
  python baselines/baseline_d_mlp_compact.py \\
      --metadata processed_data/metadata_clean.json \\
      --output baselines/results_d_clean

  # Split original (con data leakage):
  python baselines/baseline_d_mlp_compact.py
""")
    parser.add_argument('--metadata',     default='processed_data/metadata.json')
    parser.add_argument('--output',       default='baselines/results_d')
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

    print("=" * 60)
    print("BASELINE D — MLP Compacto (~190K params = TFC-GCN)")
    print(f"Entrada: {IN_FEATURES} (9×32×33, info temporal intacta) → {HIDDEN_DIM} → 18")
    print("=" * 60)
    print(f"Device: {device} | Output: {output_dir}")

    with open(args.metadata) as f:
        meta = json.load(f)

    print("\nComputando normalización sobre train...")
    mean, std = compute_norm_stats(meta['train'])
    np.save(output_dir / 'norm_stats.npy', np.stack([mean, std]))

    train_ds = FlatSkeletonDataset(meta['train'], augment=True,  mean=mean, std=std)
    val_ds   = FlatSkeletonDataset(meta['val'],   augment=False, mean=mean, std=std)
    test_ds  = FlatSkeletonDataset(meta['test'],  augment=False, mean=mean, std=std)
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=False, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = MLPCompact(IN_FEATURES, HIDDEN_DIM, meta['num_classes']).to(device)
    n_params = count_parameters(model)
    print(f"\nModelo: MLPCompact | Parámetros: {n_params:,}")
    print(f"Arquitectura: {IN_FEATURES} → {HIDDEN_DIM} → {meta['num_classes']}")
    print(f"Cuello de botella: {HIDDEN_DIM} neuronas para comprimir {IN_FEATURES} entradas.")
    print(f"(TFC-GCN tiene {193_000:,} params pero los usa en conv. locales de grafo+tiempo)")

    history, best_val_acc, best_epoch = train_model(
        model, train_loader, val_loader, device, output_dir,
        epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
    )
    _save_training_curves(history, output_dir)

    ckpt = torch.load(output_dir / 'best_model.pth', map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model_state'])

    metrics = evaluate(model, test_loader, device, meta['classes'],
                       output_dir, best_val_acc, best_epoch)

    print(f"\n{'=' * 60}")
    print(f"RESULTADO FINAL — Baseline D: MLP-Compact")
    print(f"  Test Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  F1 (weighted):  {metrics['f1_weighted']:.4f}")
    print(f"  Parámetros:     {metrics['params']:,}")
    print(f"  Resultados en:  {output_dir}/")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()
