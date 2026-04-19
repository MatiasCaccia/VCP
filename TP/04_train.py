"""
Etapa 4: Entrenamiento del TFC-GCN.
Configuración basada en el paper (Sección 4.2):
  - SGD + Nesterov momentum 0.9
  - LR inicial 0.1 con warmup 10 épocas y decay
  - Weight decay 0.0001
  - Epochs 70 (adaptado a 50 para datasets más pequeños)
"""
import json
import math
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).parent))

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("_model", _Path(__file__).parent / "03_tfc_gcn_model.py")
_model_mod = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_model_mod)
TFCGCN = _model_mod.TFCGCN
count_parameters = _model_mod.count_parameters

T_FRAMES = 32
NUM_JOINTS = 33
CHANNELS = 3


def compute_norm_stats(items: list) -> tuple:
    """Computa mean y std por canal (9) sobre todo el split de train."""
    all_feats = []
    for item in items:
        if item.get('feature_path'):
            all_feats.append(np.load(item['feature_path']))
    data = np.stack(all_feats)          # (N, 9, T, V)
    mean = data.mean(axis=(0, 2, 3))    # (9,)
    std  = data.std(axis=(0, 2, 3))     # (9,)
    std  = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


class ExerciseDataset(Dataset):
    """
    Dataset que carga los tensores (9, T, V) generados por 02_extract_pose.py
    y los divide en los tres streams J, B, C.
    """

    def __init__(self, items: list, augment: bool = False,
                 mean: np.ndarray = None, std: np.ndarray = None):
        self.items = [it for it in items if it.get('feature_path')]
        self.augment = augment
        self.mean = mean[:, None, None] if mean is not None else None  # (9,1,1)
        self.std  = std[:, None, None]  if std  is not None else None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        feat = np.load(item['feature_path'])  # (9, T, V)

        if self.augment:
            feat = self._augment(feat)

        if self.mean is not None:
            feat = (feat - self.mean) / self.std

        feat = torch.from_numpy(feat).float()
        x_J = feat[0:3]   # (3, T, V)
        x_B = feat[3:6]   # (3, T, V)
        x_C = feat[6:9]   # (3, T, V)
        label = torch.tensor(item['label'], dtype=torch.long)
        return x_J, x_B, x_C, label

    def _augment(self, feat: np.ndarray) -> np.ndarray:
        """Augmentaciones simples: flip temporal aleatorio + ruido gaussiano."""
        if np.random.rand() > 0.5:
            feat = feat[:, ::-1, :].copy()
        feat = feat + np.random.normal(0, 0.01, feat.shape).astype(np.float32)
        return feat


class WarmupCosineScheduler:
    """
    LR scheduler con warmup lineal + cosine decay.
    Inspirado en el warmup del paper TFC-GCN (10 épocas warm-up).
    """

    def __init__(self, optimizer, warmup_epochs: int, total_epochs: int,
                 base_lr: float, min_lr: float = 1e-5):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = base_lr
        self.min_lr = min_lr

    def step(self, epoch: int):
        if epoch < self.warmup_epochs:
            lr = self.base_lr * (epoch + 1) / self.warmup_epochs
        else:
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))

        for pg in self.optimizer.param_groups:
            pg['lr'] = lr
        return lr


class Trainer:
    def __init__(self, model: nn.Module, num_classes: int,
                 device: str, output_dir: Path,
                 base_lr: float = 0.1, weight_decay: float = 1e-4,
                 num_epochs: int = 50, warmup_epochs: int = 5,
                 batch_size: int = 16):
        self.model = model.to(device)
        self.device = device
        self.output_dir = output_dir
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        output_dir.mkdir(parents=True, exist_ok=True)

        self.criterion = nn.CrossEntropyLoss()

        # SGD + Nesterov (config exacta del paper)
        self.optimizer = torch.optim.SGD(
            model.parameters(),
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            weight_decay=weight_decay,
        )

        self.scheduler = WarmupCosineScheduler(
            self.optimizer, warmup_epochs, num_epochs, base_lr
        )

        self.history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    def run_epoch(self, loader: DataLoader, train: bool) -> tuple:
        self.model.train(train)
        total_loss = 0.0
        correct = 0
        total = 0

        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for x_J, x_B, x_C, labels in loader:
                x_J = x_J.to(self.device)
                x_B = x_B.to(self.device)
                x_C = x_C.to(self.device)
                labels = labels.to(self.device)

                logits = self.model(x_J, x_B, x_C)
                loss = self.criterion(logits, labels)

                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()

                total_loss += loss.item() * labels.size(0)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        return total_loss / max(total, 1), correct / max(total, 1)

    def train(self, train_loader: DataLoader, val_loader: DataLoader):
        best_val_acc = 0.0
        best_epoch = 0
        checkpoint_path = self.output_dir / 'best_model.pth'

        print(f"\n{'Epoch':>6}  {'LR':>8}  {'Train Loss':>11}  "
              f"{'Train Acc':>10}  {'Val Loss':>9}  {'Val Acc':>8}")
        print("-" * 65)

        for epoch in range(self.num_epochs):
            t0 = time.time()
            lr = self.scheduler.step(epoch)

            train_loss, train_acc = self.run_epoch(train_loader, train=True)
            val_loss, val_acc = self.run_epoch(val_loader, train=False)

            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            elapsed = time.time() - t0
            print(f"{epoch+1:>6}  {lr:>8.5f}  {train_loss:>11.4f}  "
                  f"{train_acc:>10.4f}  {val_loss:>9.4f}  {val_acc:>8.4f}  "
                  f"({elapsed:.0f}s)")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch + 1
                torch.save({
                    'epoch': epoch + 1,
                    'model_state': self.model.state_dict(),
                    'optimizer_state': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                }, str(checkpoint_path))

        print(f"\n✓ Mejor modelo: época {best_epoch}, val_acc={best_val_acc:.4f}")
        print(f"  Guardado en: {checkpoint_path}")

        # Guardar historial
        history_path = self.output_dir / 'history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

        return best_val_acc


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Entrena el TFC-GCN")
    parser.add_argument('--metadata',     default='processed_data/metadata.json')
    parser.add_argument('--output',       default='results')
    parser.add_argument('--epochs',       type=int,   default=50)
    parser.add_argument('--batch-size',   type=int,   default=16)
    parser.add_argument('--lr',           type=float, default=0.01)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--warmup',       type=int,   default=5)
    parser.add_argument('--device',       default='auto')
    args = parser.parse_args()

    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    print(f"Device: {device}")

    with open(args.metadata) as f:
        metadata = json.load(f)

    num_classes = metadata['num_classes']
    print(f"Clases: {num_classes} | Clases: {metadata['classes']}")

    print("Computando estadísticas de normalización sobre train...")
    mean, std = compute_norm_stats(metadata['train'])
    np.save(Path(args.output) / 'norm_stats.npy', np.stack([mean, std]))
    print(f"  mean={mean.round(4)}  std={std.round(4)}")

    train_ds = ExerciseDataset(metadata['train'], augment=True,  mean=mean, std=std)
    val_ds   = ExerciseDataset(metadata['val'],   augment=False, mean=mean, std=std)

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    if len(train_ds) == 0:
        print("ERROR: No hay datos de entrenamiento. Ejecutá 02_extract_pose.py primero.")
        return

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=2, pin_memory=True,
                              drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=2, pin_memory=True)

    model = TFCGCN(num_classes=num_classes)
    print(f"Parámetros: {count_parameters(model):,}")

    trainer = Trainer(
        model=model,
        num_classes=num_classes,
        device=device,
        output_dir=Path(args.output),
        base_lr=args.lr,
        weight_decay=args.weight_decay,
        num_epochs=args.epochs,
        warmup_epochs=args.warmup,
        batch_size=args.batch_size,
    )

    best_acc = trainer.train(train_loader, val_loader)
    print(f"\n✓ Entrenamiento completo. Mejor val_acc: {best_acc:.4f}")


if __name__ == '__main__':
    main()
