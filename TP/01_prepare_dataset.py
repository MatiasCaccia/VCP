"""
Etapa 1: Preparación del dataset.
Descubre videos en raw_datasets/archive(1), analiza distribución,
balancea clases y crea splits train/val/test.
"""
import json
import random
from pathlib import Path
from collections import defaultdict

DATASET_ROOT = Path(__file__).parent / "raw_datasets" / "archive(1)"
OUTPUT_DIR = Path(__file__).parent / "processed_data"
SEED = 42


def discover_videos(root: Path) -> dict:
    """Retorna {class_name: [Path]} para todos los .mp4 del dataset."""
    videos = defaultdict(list)
    for class_dir in sorted(root.iterdir()):
        if not class_dir.is_dir():
            continue
        for video in sorted(class_dir.iterdir()):
            if video.suffix.lower() in ('.mp4', '.avi', '.mov', '.mkv'):
                videos[class_dir.name].append(video)
    return dict(videos)


def print_distribution(videos: dict, title: str = ""):
    total = sum(len(v) for v in videos.values())
    if title:
        print(f"\n{title}")
    print(f"Total: {total} videos | Clases: {len(videos)}")
    print(f"{'Clase':<35} {'Videos':>7}  {'%':>6}")
    print("-" * 52)
    for cls, vids in sorted(videos.items(), key=lambda x: -len(x[1])):
        print(f"  {cls:<33} {len(vids):>7}  {100*len(vids)/total:>5.1f}%")
    counts = [len(v) for v in videos.values()]
    print(f"\n  Min: {min(counts)} | Max: {max(counts)} | "
          f"Desbalance ratio: {max(counts)/min(counts):.1f}x")


def balance_undersample(videos: dict) -> dict:
    """Submuestrea todas las clases al tamaño de la más pequeña."""
    min_count = min(len(v) for v in videos.values())
    return {cls: random.sample(vids, min_count) for cls, vids in videos.items()}


def balance_oversample(videos: dict) -> dict:
    """Sobremuestrea clases pequeñas al tamaño de la más grande (con repetición)."""
    max_count = max(len(v) for v in videos.values())
    result = {}
    for cls, vids in videos.items():
        if len(vids) < max_count:
            extras = random.choices(vids, k=max_count - len(vids))
            result[cls] = vids + extras
        else:
            result[cls] = list(vids)
    return result


def create_splits(videos: dict, train_ratio=0.7, val_ratio=0.15):
    """Crea splits estratificados por clase. Retorna (train, val, test, classes)."""
    train, val, test = [], [], []
    classes = sorted(videos.keys())

    for cls_idx, cls in enumerate(classes):
        vids = list(videos[cls])
        random.shuffle(vids)
        n = len(vids)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        for path in vids[:n_train]:
            train.append({'path': str(path), 'label': cls_idx, 'class': cls})
        for path in vids[n_train:n_train + n_val]:
            val.append({'path': str(path), 'label': cls_idx, 'class': cls})
        for path in vids[n_train + n_val:]:
            test.append({'path': str(path), 'label': cls_idx, 'class': cls})

    return train, val, test, classes


def main():
    random.seed(SEED)
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("=" * 60)
    print("ETAPA 1: PREPARACIÓN DEL DATASET")
    print("=" * 60)

    print(f"\nDescubriendo videos en: {DATASET_ROOT}")
    videos = discover_videos(DATASET_ROOT)

    if not videos:
        print(f"ERROR: No se encontraron videos en {DATASET_ROOT}")
        return

    print_distribution(videos, "Dataset original:")

    # Las 3 estrategias de balanceo
    print("\n" + "=" * 60)
    print("ANÁLISIS DE ESTRATEGIAS DE BALANCEO")
    print("=" * 60)

    print("\n1. UNDERSAMPLE (submuestreo al mínimo)")
    print("   Pros: No introduce duplicados, datos limpios")
    print("   Contras: Pierde datos de clases grandes")
    b_under = balance_undersample(videos)
    total_under = sum(len(v) for v in b_under.values())
    print(f"   → {total_under} videos totales ({total_under/sum(len(v) for v in videos.values()):.0%} del original)")

    print("\n2. OVERSAMPLE (sobremuestreo con repetición)")
    print("   Pros: Maximiza datos disponibles")
    print("   Contras: Riesgo de overfitting en clases pequeñas")
    b_over = balance_oversample(videos)
    total_over = sum(len(v) for v in b_over.values())
    print(f"   → {total_over} videos totales ({total_over/sum(len(v) for v in videos.values()):.0%} del original)")

    print("\n3. SIN BALANCEO + CLASS WEIGHTS en la función de pérdida")
    print("   Pros: Usa todos los datos, el modelo aprende la distribución real")
    print("   Contras: Las clases grandes dominan el gradiente")
    print(f"   → {sum(len(v) for v in videos.values())} videos totales")

    print("\nRECOMENDACIÓN: Undersample (estrategia 1)")
    print("  Con ~133 videos/clase × 18 clases el modelo tiene suficiente data")
    print("  y los experimentos de ablación del paper usan datasets balanceados.")

    # Aplicar undersample
    print("\n" + "=" * 60)
    balanced = balance_undersample(videos)
    print_distribution(balanced, "Dataset balanceado (undersample):")

    # Crear splits
    train, val, test, classes = create_splits(balanced)
    print(f"\nSplits (70/15/15):")
    print(f"  Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")

    metadata = {
        'classes': classes,
        'num_classes': len(classes),
        'train': train,
        'val': val,
        'test': test,
        'stats': {
            'train': len(train),
            'val': len(val),
            'test': len(test),
            'total': len(train) + len(val) + len(test),
        },
        'dataset_root': str(DATASET_ROOT),
        'balance_strategy': 'undersample',
        'seed': SEED,
    }

    out_path = OUTPUT_DIR / 'metadata.json'
    with open(out_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\n✓ Metadata guardada en: {out_path}")
    print(f"  Clases: {classes}")


if __name__ == '__main__':
    main()
