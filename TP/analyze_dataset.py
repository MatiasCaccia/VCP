"""
Análisis exhaustivo del dataset: propiedades de video, distribución, desbalance.
Genera gráficos y guarda todo en processed_data/analysis/
"""
import json, random
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from tqdm import tqdm

DATASET_ROOT = Path(__file__).parent / "raw_datasets" / "archive(1)"
OUT_DIR      = Path(__file__).parent / "processed_data" / "analysis"
SEED = 42
random.seed(SEED)

# ── helpers ───────────────────────────────────────────────────────────────────

def discover_videos(root):
    videos = defaultdict(list)
    for cd in sorted(root.iterdir()):
        if cd.is_dir():
            for v in sorted(cd.iterdir()):
                if v.suffix.lower() in ('.mp4', '.avi', '.mov', '.mkv'):
                    videos[cd.name].append(v)
    return dict(videos)

def get_video_props(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    fps    = cap.get(cv2.CAP_PROP_FPS) or 0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    dur = frames / fps if fps > 0 else 0
    return {'fps': fps, 'frames': int(frames), 'w': w, 'h': h, 'duration': dur}

# ── sampling & analysis ────────────────────────────────────────────────────────

def sample_props(videos, n_sample=20):
    """Muestrea n_sample videos por clase y extrae propiedades."""
    results = {}
    all_paths = []
    for cls, paths in videos.items():
        sampled = random.sample(paths, min(n_sample, len(paths)))
        all_paths.extend([(cls, p) for p in sampled])

    print(f"Analizando {len(all_paths)} videos (muestra)...")
    class_props = defaultdict(list)
    for cls, p in tqdm(all_paths):
        props = get_video_props(p)
        if props:
            class_props[cls].append(props)
    return dict(class_props)

# ── plots ──────────────────────────────────────────────────────────────────────

PALETTE = sns.color_palette("tab20", 20)

def plot_class_distribution(videos, title, filename, color='steelblue',
                             highlight_min=False):
    classes = sorted(videos.keys(), key=lambda c: -len(videos[c]))
    counts  = [len(videos[c]) for c in classes]
    total   = sum(counts)

    fig, ax = plt.subplots(figsize=(14, 5))
    bars = ax.bar(range(len(classes)), counts,
                  color=[PALETTE[i % 20] for i in range(len(classes))],
                  edgecolor='white', linewidth=0.5, zorder=3)

    if highlight_min:
        min_v = min(counts)
        ax.axhline(min_v, color='red', linewidth=1.5, linestyle='--',
                   label=f'Mínimo = {min_v}', zorder=4)
        ax.legend(fontsize=10)

    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                str(cnt), ha='center', va='bottom', fontsize=8)

    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([c.replace(' ', '\n') for c in classes],
                       fontsize=8, ha='center')
    ax.set_ylabel('Cantidad de videos', fontsize=11)
    ax.set_title(f'{title}  (total: {total})', fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(str(OUT_DIR / filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {filename}")


def plot_imbalance_ratio(videos, filename):
    classes = sorted(videos.keys(), key=lambda c: -len(videos[c]))
    counts  = [len(videos[c]) for c in classes]
    minc    = min(counts)
    ratios  = [c / minc for c in counts]

    fig, ax = plt.subplots(figsize=(14, 4))
    colors = ['#d62728' if r > 1.5 else '#2ca02c' for r in ratios]
    bars = ax.bar(range(len(classes)), ratios, color=colors,
                  edgecolor='white', linewidth=0.5, zorder=3)
    ax.axhline(1.0, color='black', linewidth=1, linestyle='--', zorder=4)
    ax.axhline(1.5, color='#d62728', linewidth=0.8, linestyle=':', alpha=0.6, zorder=4)

    for bar, r in zip(bars, ratios):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{r:.1f}x', ha='center', va='bottom', fontsize=8)

    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([c.replace(' ', '\n') for c in classes],
                       fontsize=8, ha='center')
    ax.set_ylabel('Ratio respecto al mínimo', fontsize=11)
    ax.set_title('Ratio de desbalance por clase', fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, zorder=0)
    ax.set_axisbelow(True)

    red_patch  = mpatches.Patch(color='#d62728', label='Ratio > 1.5x (desbalanceado)')
    green_patch = mpatches.Patch(color='#2ca02c', label='Ratio ≤ 1.5x (aceptable)')
    ax.legend(handles=[red_patch, green_patch], fontsize=9)
    plt.tight_layout()
    plt.savefig(str(OUT_DIR / filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {filename}")


def plot_duration_boxplot(class_props, filename):
    classes = sorted(class_props.keys())
    data    = [[p['duration'] for p in class_props[c]] for c in classes]

    fig, ax = plt.subplots(figsize=(14, 5))
    bp = ax.boxplot(data, patch_artist=True, notch=False,
                    medianprops=dict(color='black', linewidth=1.5))
    for patch, color in zip(bp['boxes'], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_xticks(range(1, len(classes)+1))
    ax.set_xticklabels([c.replace(' ', '\n') for c in classes],
                       fontsize=8, ha='center')
    ax.set_ylabel('Duración (segundos)', fontsize=11)
    ax.set_title('Distribución de duración por clase', fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(OUT_DIR / filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {filename}")


def plot_duration_histogram(class_props, filename):
    all_durs = [p['duration'] for props in class_props.values() for p in props]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(all_durs, bins=40, color='steelblue', edgecolor='white',
            linewidth=0.5, zorder=3)
    ax.axvline(np.median(all_durs), color='red', linewidth=1.5,
               linestyle='--', label=f'Mediana: {np.median(all_durs):.1f}s')
    ax.axvline(np.mean(all_durs), color='orange', linewidth=1.5,
               linestyle='--', label=f'Media: {np.mean(all_durs):.1f}s')
    ax.set_xlabel('Duración (segundos)', fontsize=11)
    ax.set_ylabel('Frecuencia', fontsize=11)
    ax.set_title('Histograma global de duración', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(str(OUT_DIR / filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {filename}")


def plot_fps_distribution(class_props, filename):
    all_fps = [p['fps'] for props in class_props.values()
               for p in props if p['fps'] > 0]
    unique, counts_ = np.unique(np.round(all_fps).astype(int), return_counts=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(unique.astype(str), counts_, color='teal',
           edgecolor='white', linewidth=0.5, zorder=3)
    ax.set_xlabel('FPS (redondeado)', fontsize=11)
    ax.set_ylabel('Frecuencia', fontsize=11)
    ax.set_title('Distribución de FPS', fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(str(OUT_DIR / filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {filename}")


def plot_resolution_scatter(class_props, filename):
    ws = [p['w'] for props in class_props.values() for p in props if p['w'] > 0]
    hs = [p['h'] for props in class_props.values() for p in props if p['h'] > 0]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(ws, hs, alpha=0.4, color='steelblue', s=15, zorder=3)
    ax.set_xlabel('Ancho (px)', fontsize=11)
    ax.set_ylabel('Alto (px)', fontsize=11)
    ax.set_title('Resoluciones de video', fontsize=13, fontweight='bold')
    ax.grid(alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(str(OUT_DIR / filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {filename}")


def plot_before_after(videos_before, videos_after, filename):
    classes = sorted(videos_before.keys(), key=lambda c: -len(videos_before[c]))
    before  = [len(videos_before[c]) for c in classes]
    after   = [len(videos_after[c])  for c in classes]

    x = np.arange(len(classes))
    w = 0.38

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(x - w/2, before, w, label='Antes (original)',
           color='#4C72B0', alpha=0.85, zorder=3, edgecolor='white')
    ax.bar(x + w/2, after, w, label='Después (undersample)',
           color='#DD8452', alpha=0.85, zorder=3, edgecolor='white')
    ax.axhline(min(after), color='red', linewidth=1.2, linestyle='--',
               label=f'Target = {min(after)} videos/clase', zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace(' ', '\n') for c in classes],
                       fontsize=8, ha='center')
    ax.set_ylabel('Cantidad de videos', fontsize=11)
    ax.set_title('Distribución antes vs. después del balanceo', fontsize=13,
                 fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(str(OUT_DIR / filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {filename}")


def plot_splits_pie(train, val, test, filename):
    sizes  = [len(train), len(val), len(test)]
    labels = [f'Train\n{len(train)}', f'Val\n{len(val)}', f'Test\n{len(test)}']
    colors = ['#4C72B0', '#55A868', '#C44E52']

    fig, ax = plt.subplots(figsize=(6, 5))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors, autopct='%1.1f%%',
        startangle=90, pctdistance=0.7,
        wedgeprops=dict(edgecolor='white', linewidth=2)
    )
    for at in autotexts:
        at.set_fontsize(11)
    ax.set_title('Distribución train / val / test', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(str(OUT_DIR / filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {filename}")


# ── balanceo & splits (mismo código que 01_prepare_dataset.py) ────────────────

def balance_undersample(videos):
    min_count = min(len(v) for v in videos.values())
    return {cls: random.sample(vids, min_count) for cls, vids in videos.items()}

def create_splits(videos, train_ratio=0.7, val_ratio=0.15):
    train, val, test = [], [], []
    classes = sorted(videos.keys())
    for cls_idx, cls in enumerate(classes):
        vids = list(videos[cls]); random.shuffle(vids)
        n = len(vids); nt = int(n*train_ratio); nv = int(n*val_ratio)
        train += [{'path': str(p), 'label': cls_idx, 'class': cls} for p in vids[:nt]]
        val   += [{'path': str(p), 'label': cls_idx, 'class': cls} for p in vids[nt:nt+nv]]
        test  += [{'path': str(p), 'label': cls_idx, 'class': cls} for p in vids[nt+nv:]]
    return train, val, test, classes

# ── main ───────────────────────────────────────────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("ANÁLISIS DEL DATASET")
    print("=" * 60)

    # 1. Descubrir
    videos = discover_videos(DATASET_ROOT)
    counts = {c: len(v) for c, v in videos.items()}

    # 2. Muestrear propiedades de video
    class_props = sample_props(videos, n_sample=25)

    # Estadísticas globales
    all_durs  = [p['duration'] for props in class_props.values() for p in props if p['duration'] > 0]
    all_fps   = [p['fps']      for props in class_props.values() for p in props if p['fps'] > 0]
    all_frames= [p['frames']   for props in class_props.values() for p in props if p['frames'] > 0]
    all_ws    = [p['w']        for props in class_props.values() for p in props if p['w'] > 0]
    all_hs    = [p['h']        for props in class_props.values() for p in props if p['h'] > 0]

    stats = {
        'total_videos'   : sum(counts.values()),
        'num_classes'    : len(counts),
        'min_count'      : min(counts.values()),
        'max_count'      : max(counts.values()),
        'imbalance_ratio': round(max(counts.values()) / min(counts.values()), 2),
        'counts'         : dict(sorted(counts.items(), key=lambda x: -x[1])),
        'duration_mean'  : round(float(np.mean(all_durs)), 2),
        'duration_median': round(float(np.median(all_durs)), 2),
        'duration_std'   : round(float(np.std(all_durs)), 2),
        'duration_min'   : round(float(np.min(all_durs)), 2),
        'duration_max'   : round(float(np.max(all_durs)), 2),
        'fps_mode'       : int(np.bincount(np.round(all_fps).astype(int)).argmax()),
        'fps_unique'     : sorted(list(set(round(f) for f in all_fps))),
        'frames_mean'    : round(float(np.mean(all_frames)), 1),
        'frames_median'  : round(float(np.median(all_frames)), 1),
        'resolution_mode': f"{int(np.median(all_ws))}x{int(np.median(all_hs))}",
    }

    # 3. Balanceo
    videos_balanced = balance_undersample(videos)
    videos_balanced_counts = {c: len(v) for c, v in videos_balanced.items()}

    # 4. Splits
    train, val, test, classes = create_splits(videos_balanced)

    stats['balanced_per_class'] = min(counts.values())
    stats['balanced_total']     = sum(videos_balanced_counts.values())
    stats['split_train']        = len(train)
    stats['split_val']          = len(val)
    stats['split_test']         = len(test)

    with open(OUT_DIR / 'stats.json', 'w') as f:
        json.dump(stats, f, indent=2)
    print("\nEstadísticas guardadas en stats.json")

    # 5. Gráficos
    print("\nGenerando gráficos...")
    plot_class_distribution(videos, "Distribución original por clase",
                            "01_distribution_original.png", highlight_min=True)
    plot_imbalance_ratio(videos, "02_imbalance_ratio.png")
    plot_duration_boxplot(class_props, "03_duration_boxplot.png")
    plot_duration_histogram(class_props, "04_duration_histogram.png")
    plot_fps_distribution(class_props, "05_fps_distribution.png")
    plot_resolution_scatter(class_props, "06_resolution_scatter.png")
    plot_before_after(videos, videos_balanced, "07_before_after_balance.png")
    plot_splits_pie(train, val, test, "08_splits_pie.png")

    # Imprimir tabla resumen
    print("\n" + "="*60)
    print("DATASET ORIGINAL")
    print("="*60)
    print(f"{'Clase':<35} {'Videos':>7}  {'Ratio':>6}")
    print("-"*52)
    min_c = stats['min_count']
    for cls, cnt in sorted(counts.items(), key=lambda x: -x[1]):
        marker = " ←MAX" if cnt == stats['max_count'] else (" ←MIN" if cnt == min_c else "")
        print(f"  {cls:<33} {cnt:>7}  {cnt/min_c:>5.1f}x{marker}")
    print(f"\nTotal: {stats['total_videos']} | Ratio desbalance: {stats['imbalance_ratio']}x")
    print(f"Duración: media={stats['duration_mean']}s, mediana={stats['duration_median']}s")
    print(f"FPS predominante: {stats['fps_mode']}")
    print(f"Resolución modal: {stats['resolution_mode']}")

    print("\n" + "="*60)
    print("DATASET BALANCEADO (undersample)")
    print("="*60)
    print(f"Videos por clase: {stats['balanced_per_class']}")
    print(f"Total: {stats['balanced_total']}")
    print(f"Split → train: {len(train)} | val: {len(val)} | test: {len(test)}")

    print("\n✓ Análisis completo. Outputs en:", OUT_DIR)
    return stats, counts, videos_balanced_counts, train, val, test, classes


if __name__ == '__main__':
    main()
