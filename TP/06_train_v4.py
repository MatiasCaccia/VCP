"""
TFC-GCN v4: entrenamiento mejorado con regularización avanzada y augmentación espacial.

Motivación:
  Los modelos v2/v3 con Adam alcanzan ~70% en el split limpio, mientras el MLP
  llega a 73.7%. El cuello de botella no es la arquitectura sino el régimen de
  entrenamiento con solo ~1.5K muestras y test altamente desbalanceado.

Cambios respecto a v3 (05_train_v3.py):
  [1] Loss: CE(ls=0.1) → ClassWeighted CE(ls=0.1)  — penaliza clases raras
  [2] LR: Adam(1e-3) + CosineAnnealingWarmRestarts(T0=50) — ciclos de exploración
  [3] Augmentación espacial: rotación ±15° en XY, escala 0.85-1.15, jitter joints
  [4] Early stopping: patience=30 sobre val_acc (hasta 200 epochs)
  [5] TTA: promedio sobre 8 vistas aumentadas en evaluación
  [6] weight_decay: 1e-4 (igual que v3)

Sin flip horizontal (confirmado que destruye recall de deadlift en v2).
Sin temporal jitter ni joint masking (destruyen patrones temporales sutiles).

Ejecución:
    cd TP/ && python 06_train_v4.py
    python 06_train_v4.py --epochs 200 --output results_v4_clean
    # Con features T=48 (requiere re-extracción previa con --t-frames 48):
    python 06_train_v4.py --metadata processed_data/metadata_clean_t48.json --output results_v4_t48
"""
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import sys
sys.path.insert(0, str(Path(__file__).parent))

_spec = importlib.util.spec_from_file_location(
    "_model", Path(__file__).parent / "03_tfc_gcn_model.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
TFCGCN           = _mod.TFCGCN
count_parameters = _mod.count_parameters


# Joints de cara y extremidades distales: menor confianza típica en MediaPipe.
# Cara (0-10): a menudo parcialmente visible u ocluida.
# Extremidades distales (17-22, 29-32): dedos de manos/pies, frecuentemente fuera de cuadro.
_LOW_CONF_JOINTS = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                              17, 18, 19, 20, 21, 22, 29, 30, 31, 32])


# ── Normalización ──────────────────────────────────────────────────────────────

def compute_norm_stats(items: list) -> tuple:
    all_feats = [np.load(it['feature_path']) for it in items if it.get('feature_path')]
    data = np.stack(all_feats)          # (N, 9, T, V)
    mean = data.mean(axis=(0, 2, 3))    # (9,)
    std  = data.std(axis=(0, 2, 3))     # (9,)
    return mean.astype(np.float32), np.where(std < 1e-6, 1.0, std).astype(np.float32)


# ── Dataset con augmentación mejorada ─────────────────────────────────────────

class ExerciseDatasetV4(Dataset):
    """
    Augmentaciones activas en entrenamiento:
      [A] Flip temporal                 p=0.5  — invierte el orden de frames
      [B] Ruido gaussiano σ=0.01        p=1.0  — igual que v1/v2/v3
      [C] Scaling aleatorio 0.85-1.15   p=0.5  — simula distancia al sujeto (ampliado de ±5%)
      [D] Rotación 2D en plano XY ±15°  p=0.5  — simula variación de ángulo de cámara
      [E] Jitter por joint σ=0.005              — ruido extra en joints de baja confianza
                                                  (cara 0-10, extremidades 17-22, 29-32)

    Descartadas (destruyen patrones temporales sutiles deadlift/romanian deadlift):
      - Temporal jitter (desplazamiento circular de frames)
      - Joint masking (apagado de joints aleatorios)
      - Flip horizontal (crea ejemplos indistinguibles deadlift↔t_bar_row)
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
        # [A] Flip temporal: invierte la secuencia de frames
        if np.random.rand() < 0.5:
            feat = feat[:, ::-1, :].copy()

        # [B] Ruido gaussiano base — garantiza que feat sea un array nuevo y escribible
        feat = feat + np.random.normal(0, 0.01, feat.shape).astype(np.float32)

        # [C] Scaling aleatorio global: simula distintas distancias sujeto-cámara
        if np.random.rand() < 0.5:
            scale = np.random.uniform(0.85, 1.15)
            feat = feat * scale

        # [D] Rotación 2D en el plano XY: simula variación de ángulo de cámara (±15°)
        # Se aplica a los canales x,y de J (0,1), B (3,4) y C (6,7).
        # B y C son diferencias de posición y se transforman bajo la misma rotación.
        if np.random.rand() < 0.5:
            theta = np.random.uniform(-15.0, 15.0) * (np.pi / 180.0)
            cos_t, sin_t = float(np.cos(theta)), float(np.sin(theta))
            for x_ch, y_ch in ((0, 1), (3, 4), (6, 7)):
                # Calcular x_new antes de actualizar feat[x_ch] para evitar aliasing
                x_new = cos_t * feat[x_ch] - sin_t * feat[y_ch]
                feat[y_ch] = sin_t * feat[x_ch] + cos_t * feat[y_ch]
                feat[x_ch] = x_new

        # [E] Jitter diferenciado: ruido σ=0.005 adicional en joints de baja confianza
        # (cara 0-10, dedos de manos 17-22, dedos de pies 29-32)
        jitter = np.random.normal(
            0, 0.005,
            (feat.shape[0], feat.shape[1], len(_LOW_CONF_JOINTS))
        ).astype(np.float32)
        feat[:, :, _LOW_CONF_JOINTS] = feat[:, :, _LOW_CONF_JOINTS] + jitter

        return feat


# ── Loss con pesos de clase ────────────────────────────────────────────────────

def compute_class_weights(items: list, num_classes: int) -> torch.Tensor:
    """
    Peso inverso a la frecuencia: w_c = N / (C * n_c).
    Clases poco representadas reciben mayor peso en la loss.
    """
    from collections import Counter
    cnt = Counter(it['label'] for it in items if it.get('feature_path'))
    n_total = sum(cnt.values())
    weights = torch.zeros(num_classes, dtype=torch.float32)
    for c in range(num_classes):
        n_c = cnt.get(c, 1)
        weights[c] = n_total / (num_classes * n_c)
    return weights


# ── Epoch loop ────────────────────────────────────────────────────────────────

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


# ── Entrenamiento ──────────────────────────────────────────────────────────────

def train_model(model, train_loader, val_loader, device, output_dir,
                epochs, lr, weight_decay, class_weights, patience):
    output_dir.mkdir(parents=True, exist_ok=True)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        label_smoothing=0.1,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # Cosine anneal largo + ReduceLROnPlateau tardío como refinamiento final.
    # CosineAnnealingWarmRestarts: T_0=50, T_mult=2 → ciclos de 50, 100 epochs.
    # Permite explorar y luego refinar en cada ciclo.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=50, T_mult=2, eta_min=1e-6
    )

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'lr': []}
    best_val_acc, best_epoch, no_improve = 0.0, 0, 0
    ckpt = output_dir / 'best_model.pth'

    print(f"\n{'Epoch':>6}  {'LR':>8}  {'Train Loss':>11}  "
          f"{'Train Acc':>10}  {'Val Loss':>9}  {'Val Acc':>8}")
    print("-" * 68)

    for epoch in range(epochs):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, True)
        vl_loss, vl_acc = run_epoch(model, val_loader,   criterion, optimizer, device, False)
        scheduler.step(epoch + 1)

        lr_now = optimizer.param_groups[0]['lr']
        history['train_loss'].append(tr_loss)
        history['train_acc'].append(tr_acc)
        history['val_loss'].append(vl_loss)
        history['val_acc'].append(vl_acc)
        history['lr'].append(lr_now)

        improved = vl_acc > best_val_acc
        marker = " *" if improved else ""
        print(f"{epoch+1:>6}  {lr_now:>8.5f}  {tr_loss:>11.4f}  "
              f"{tr_acc:>10.4f}  {vl_loss:>9.4f}  {vl_acc:>8.4f}  "
              f"({time.time()-t0:.0f}s){marker}")

        if improved:
            best_val_acc, best_epoch, no_improve = vl_acc, epoch + 1, 0
            torch.save({'epoch': epoch + 1,
                        'model_state': model.state_dict(),
                        'val_acc': vl_acc}, str(ckpt))
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"\nEarly stopping: {patience} épocas sin mejora en val_acc.")
                break

    print(f"\nMejor checkpoint: época {best_epoch}, val_acc={best_val_acc:.4f}")
    with open(output_dir / 'history.json', 'w') as f:
        json.dump(history, f, indent=2)
    return history, best_val_acc, best_epoch


# ── Evaluación con TTA ────────────────────────────────────────────────────────

def evaluate_with_tta(model, test_items, device, class_names, output_dir,
                      best_val_acc, best_epoch, params, mean, std, tta_n=8):
    """
    Test-time augmentation: promedia logits sobre tta_n vistas aumentadas.
    """
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                  f1_score, confusion_matrix, classification_report)

    aug_ds  = ExerciseDatasetV4(test_items, augment=True,  mean=mean, std=std)
    base_ds = ExerciseDatasetV4(test_items, augment=False, mean=mean, std=std)

    model.eval()
    all_labels = []
    all_probs  = None  # (N, C) acumulado sobre TTA rounds

    # Acumular probabilidades sobre tta_n rondas augmentadas + 1 base
    n_items = len(base_ds)

    for rnd in range(tta_n + 1):
        ds_rnd = aug_ds if rnd < tta_n else base_ds
        loader = DataLoader(ds_rnd, batch_size=64, shuffle=False, num_workers=2)
        probs_rnd = []
        labels_rnd = []
        with torch.no_grad():
            for x_J, x_B, x_C, y in loader:
                logits = model(x_J.to(device), x_B.to(device), x_C.to(device))
                probs_rnd.append(torch.softmax(logits, dim=1).cpu().numpy())
                labels_rnd.extend(y.numpy())
        probs_rnd = np.concatenate(probs_rnd, axis=0)
        if all_probs is None:
            all_probs  = probs_rnd
            all_labels = labels_rnd
        else:
            all_probs += probs_rnd

    all_probs  /= (tta_n + 1)
    all_preds   = all_probs.argmax(axis=1)

    acc  = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    rec  = recall_score(all_labels,   all_preds, average='weighted', zero_division=0)
    f1   = f1_score(all_labels,       all_preds, average='weighted', zero_division=0)
    cm   = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds,
                                   target_names=class_names, zero_division=0)

    print("\n" + "=" * 62)
    print("EVALUACIÓN EN TEST — TFC-GCN v4 (con TTA)")
    print("=" * 62)
    print(f"Accuracy:  {acc:.4f}  (TTA={tta_n+1} vistas)")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"Parámetros: {params:,}")
    print("\n" + report)

    metrics = {
        'model': 'TFC-GCN v4',
        'params': params,
        'accuracy': round(float(acc), 6),
        'precision': round(float(prec), 6),
        'recall': round(float(rec), 6),
        'f1': round(float(f1), 6),
        'best_val_acc': round(float(best_val_acc), 6),
        'best_epoch': best_epoch,
        'n_test': len(all_labels),
        'tta_rounds': tta_n + 1,
        'changes_vs_v3': [
            'Loss: class-weighted CE + label_smoothing=0.1',
            'LR: Adam(1e-3) + CosineAnnealingWarmRestarts(T0=50,T_mult=2)',
            'Aug: flip temporal + ruido + scaling(0.85-1.15) + rot2D(±15°) + jitter joints bajos',
            'Early stopping patience=30',
            'TTA: promedio sobre 9 vistas (8 aug + 1 base)',
        ],
    }
    with open(output_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    with open(output_dir / 'report.txt', 'w') as f:
        f.write(f"TFC-GCN v4\nAccuracy: {acc:.4f}\nPrecision: {prec:.4f}\n"
                f"Recall: {rec:.4f}\nF1-Score: {f1:.4f}\n"
                f"Params: {params:,}\nTTA rounds: {tta_n+1}\n\n" + report)

    try:
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(14, 12))
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
        sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
    except ImportError:
        fig, ax = plt.subplots(figsize=(14, 12))
        ax.imshow(cm, cmap='Blues')
    ax.set_title(f'TFC-GCN v4 — Confusion Matrix (TTA={tta_n+1})', pad=14)
    ax.set_ylabel('True Label'); ax.set_xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrix.png', dpi=150); plt.close()

    return metrics


def save_training_curves(history, output_dir):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    epochs = range(1, len(history['train_loss']) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(epochs, history['train_loss'], label='Train')
    axes[0].plot(epochs, history['val_loss'],   label='Val')
    axes[0].set_title('Loss — TFC-GCN v4')
    axes[0].set_xlabel('Época'); axes[0].set_ylabel('Cross-Entropy')
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history['train_acc'], label='Train')
    axes[1].plot(epochs, history['val_acc'],   label='Val')
    axes[1].set_title('Accuracy — TFC-GCN v4')
    axes[1].set_xlabel('Época'); axes[1].set_ylabel('Accuracy')
    axes[1].legend(); axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, history['lr'])
    axes[2].set_title('Learning Rate')
    axes[2].set_xlabel('Época'); axes[2].set_ylabel('LR')
    axes[2].set_yscale('log'); axes[2].grid(alpha=0.3)

    plt.tight_layout()
    path = output_dir / 'training_curves.png'
    plt.savefig(path, dpi=150); plt.close()
    print(f"  -> {path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description='TFC-GCN v4')
    parser.add_argument('--metadata',     default='processed_data/metadata_clean.json')
    parser.add_argument('--output',       default='results_v4_clean')
    parser.add_argument('--epochs',       type=int,   default=200)
    parser.add_argument('--batch-size',   type=int,   default=32)
    parser.add_argument('--lr',           type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--patience',     type=int,   default=30)
    parser.add_argument('--tta',          type=int,   default=0)
    parser.add_argument('--trainval',     action='store_true',
                        help='Usar train+val como conjunto de entrenamiento (sin val)')
    parser.add_argument('--fixed-epochs', type=int,   default=0,
                        help='Si >0, entrena exactamente este número de épocas (para trainval)')
    parser.add_argument('--seed',         type=int,   default=42)
    parser.add_argument('--device',       default='auto')
    args = parser.parse_args()

    device = ('cuda' if torch.cuda.is_available() else 'cpu') \
             if args.device == 'auto' else args.device
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("=" * 65)
    print("TFC-GCN v4 — Entrenamiento mejorado")
    print("=" * 65)
    print(f"  [1] Loss:    ClassWeighted CE + label_smoothing=0.1")
    print(f"  [2] LR:      Adam({args.lr}) + CosineAnnealingWarmRestarts(T0=50)")
    print(f"  [3] Aug:     flip temporal + ruido + scaling(0.85-1.15) + rot2D(±15°) + jitter joints")
    print(f"  [4] ES:      patience={args.patience}")
    print(f"  [5] TTA:     {args.tta}+1 vistas en evaluación")
    print(f"  [6] WD:      {args.weight_decay}")
    print(f"Device: {device} | Output: {output_dir}")

    with open(args.metadata) as f:
        meta = json.load(f)

    train_source = meta['train']
    if args.trainval:
        train_source = meta['train'] + meta['val']
        print("\nModo trainval: combinando train+val para entrenamiento final")

    print("\nComputando normalización sobre train...")
    mean, std = compute_norm_stats(train_source)
    np.save(output_dir / 'norm_stats.npy', np.stack([mean, std]))

    class_weights = compute_class_weights(train_source, meta['num_classes'])
    print(f"Pesos de clase (min={class_weights.min():.3f}, max={class_weights.max():.3f}):")
    for c, (name, w) in enumerate(zip(meta['classes'], class_weights)):
        print(f"  {c:2d} {name:30s} w={w:.3f}")

    train_ds = ExerciseDatasetV4(train_source, augment=True,  mean=mean, std=std)
    test_items = [it for it in meta['test'] if it.get('feature_path')]

    if args.trainval:
        # Modo trainval: sin validación, épocas fijas
        n_epochs = args.fixed_epochs if args.fixed_epochs > 0 else args.epochs
        print(f"\nTrain: {len(train_ds)} | Test: {len(test_items)} (sin val)")
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  num_workers=2, pin_memory=True, drop_last=True)
        # Dataset de val dummy = test (solo para logging, el modelo se guarda al final)
        val_ds_dummy = ExerciseDatasetV4(meta['test'], augment=False, mean=mean, std=std)
        val_loader   = DataLoader(val_ds_dummy, batch_size=args.batch_size, shuffle=False,
                                  num_workers=2)
        model  = TFCGCN(num_classes=meta['num_classes']).to(device)
        params = count_parameters(model)
        print(f"\nModelo: TFC-GCN | Parámetros: {params:,}")

        history, _, _ = train_model(
            model, train_loader, val_loader, device, output_dir,
            epochs=n_epochs, lr=args.lr, weight_decay=args.weight_decay,
            class_weights=class_weights, patience=n_epochs + 1,  # sin early stopping
        )
        best_val_acc, best_epoch = 0.0, n_epochs
        save_training_curves(history, output_dir)
        # En modo trainval el "mejor" modelo es el de la última época
        torch.save({'epoch': n_epochs, 'model_state': model.state_dict(),
                    'val_acc': 0.0}, str(output_dir / 'best_model.pth'))
    else:
        val_ds   = ExerciseDatasetV4(meta['val'],   augment=False, mean=mean, std=std)
        print(f"\nTrain: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_items)}")
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  num_workers=2, pin_memory=True, drop_last=True)
        val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                                  num_workers=2)
        model  = TFCGCN(num_classes=meta['num_classes']).to(device)
        params = count_parameters(model)
        print(f"\nModelo: TFC-GCN | Parámetros: {params:,}")

        history, best_val_acc, best_epoch = train_model(
            model, train_loader, val_loader, device, output_dir,
            epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
            class_weights=class_weights, patience=args.patience,
        )
        save_training_curves(history, output_dir)

    ckpt = torch.load(output_dir / 'best_model.pth', map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model_state'])

    metrics = evaluate_with_tta(
        model, test_items, device, meta['classes'], output_dir,
        best_val_acc, best_epoch, params, mean, std, tta_n=args.tta,
    )

    print(f"\n{'=' * 65}")
    print(f"RESULTADO FINAL — TFC-GCN v4")
    print(f"  Test Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"  F1 (weighted): {metrics['f1']*100:.2f}%")
    if not args.trainval:
        print(f"  Best Val Acc:  {best_val_acc*100:.2f}% (época {best_epoch})")
    print(f"  Resultados en: {output_dir}/")
    print(f"{'=' * 65}")


if __name__ == '__main__':
    main()
