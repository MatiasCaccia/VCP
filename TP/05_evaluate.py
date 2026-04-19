"""
Etapa 5: Evaluación del modelo entrenado sobre el conjunto de test.
Genera métricas completas, matriz de confusión y reporte por clase.
"""
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

import sys as _sys, importlib.util as _ilu
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).parent))

def _load(name, filename):
    spec = _ilu.spec_from_file_location(name, _Path(__file__).parent / filename)
    mod = _ilu.module_from_spec(spec); spec.loader.exec_module(mod); return mod

_model_mod = _load("_model", "03_tfc_gcn_model.py")
TFCGCN = _model_mod.TFCGCN

_train_mod = _load("_train", "04_train.py")
ExerciseDataset = _train_mod.ExerciseDataset
compute_norm_stats = _train_mod.compute_norm_stats


def load_model(checkpoint_path: str, num_classes: int,
               device: str) -> TFCGCN:
    model = TFCGCN(num_classes=num_classes)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    model.to(device)
    model.eval()
    print(f"Modelo cargado: época {ckpt['epoch']} | val_acc entrenamiento: {ckpt['val_acc']:.4f}")
    return model


@torch.no_grad()
def get_predictions(model: TFCGCN, loader: DataLoader,
                    device: str) -> tuple:
    all_preds, all_labels, all_probs = [], [], []
    for x_J, x_B, x_C, labels in loader:
        x_J, x_B, x_C = x_J.to(device), x_B.to(device), x_C.to(device)
        logits = model(x_J, x_B, x_C)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())
    return np.array(all_preds), np.array(all_labels), np.array(all_probs)


def compute_metrics(preds, labels, class_names) -> dict:
    acc = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, average='weighted', zero_division=0)
    rec = recall_score(labels, preds, average='weighted', zero_division=0)
    f1 = f1_score(labels, preds, average='weighted', zero_division=0)
    cm = confusion_matrix(labels, preds)
    report = classification_report(labels, preds, target_names=class_names,
                                   zero_division=0)
    return {'accuracy': float(acc), 'precision': float(prec),
            'recall': float(rec), 'f1': float(f1),
            'confusion_matrix': cm.tolist(), 'report': report}


def plot_confusion_matrix(cm: np.ndarray, class_names: list, output_path: str):
    fig, ax = plt.subplots(figsize=(max(8, len(class_names)), max(6, len(class_names) - 2)))

    # Normalizar para mostrar porcentajes
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, vmin=0, vmax=1)

    ax.set_title('Confusion Matrix (normalizada)', pad=12)
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Confusion matrix guardada en: {output_path}")


def plot_training_history(history: dict, output_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(history['train_loss']) + 1)

    axes[0].plot(epochs, history['train_loss'], label='Train')
    axes[0].plot(epochs, history['val_loss'],   label='Val')
    axes[0].set_title('Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history['train_acc'], label='Train')
    axes[1].plot(epochs, history['val_acc'],   label='Val')
    axes[1].set_title('Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Curvas de entrenamiento guardadas en: {output_path}")


def print_results(metrics: dict):
    print("\n" + "=" * 60)
    print("RESULTADOS EN TEST SET")
    print("=" * 60)
    print(f"  Accuracy:  {metrics['accuracy']:.4f}  ({metrics['accuracy']*100:.2f}%)")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1-Score:  {metrics['f1']:.4f}")
    print()
    print(metrics['report'])
    print("=" * 60)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Evalúa el TFC-GCN en el test set")
    parser.add_argument('--metadata',    default='processed_data/metadata.json')
    parser.add_argument('--checkpoint',  default='results/best_model.pth')
    parser.add_argument('--output',      default='results')
    parser.add_argument('--batch-size',  type=int, default=32)
    parser.add_argument('--device',      default='auto')
    args = parser.parse_args()

    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    print(f"Device: {device}")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(args.metadata) as f:
        metadata = json.load(f)

    class_names = metadata['classes']
    num_classes = metadata['num_classes']

    # Cargar modelo
    model = load_model(args.checkpoint, num_classes, device)

    # Cargar o computar stats de normalización
    norm_path = output_dir / 'norm_stats.npy'
    if norm_path.exists():
        norm = np.load(str(norm_path))
        mean, std = norm[0], norm[1]
        print(f"Normalization stats cargadas desde {norm_path}")
    else:
        print("Computando estadísticas de normalización...")
        mean, std = compute_norm_stats(metadata['train'])

    # Dataset de test
    test_ds = ExerciseDataset(metadata['test'], augment=False, mean=mean, std=std)
    print(f"Test samples: {len(test_ds)}")

    if len(test_ds) == 0:
        print("ERROR: No hay datos de test.")
        return

    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, num_workers=0)

    # Predicciones
    preds, labels, probs = get_predictions(model, test_loader, device)

    # Métricas
    metrics = compute_metrics(preds, labels, class_names)
    print_results(metrics)

    # Guardar métricas
    metrics_save = {k: v for k, v in metrics.items() if k != 'report'}
    metrics_save['report'] = metrics['report']
    metrics_path = output_dir / 'metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics_save, f, indent=2)
    print(f"  Métricas guardadas en: {metrics_path}")

    # Guardar reporte de texto
    report_path = output_dir / 'report.txt'
    with open(report_path, 'w') as f:
        f.write("TFC-GCN — Clasificación de Ejercicios\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Accuracy:  {metrics['accuracy']:.4f}\n")
        f.write(f"Precision: {metrics['precision']:.4f}\n")
        f.write(f"Recall:    {metrics['recall']:.4f}\n")
        f.write(f"F1-Score:  {metrics['f1']:.4f}\n\n")
        f.write(metrics['report'])
    print(f"  Reporte guardado en: {report_path}")

    # Confusion matrix
    cm = np.array(metrics['confusion_matrix'])
    plot_confusion_matrix(cm, class_names, str(output_dir / 'confusion_matrix.png'))

    # Curvas de entrenamiento (si existen)
    history_path = output_dir / 'history.json'
    if history_path.exists():
        with open(history_path) as f:
            history = json.load(f)
        plot_training_history(history, str(output_dir / 'training_curves.png'))

    print(f"\n✓ Evaluación completa.")


if __name__ == '__main__':
    main()
