"""
Análisis de los tensores de features extraídos por 02_extract_pose.py.
Genera estadísticas y visualizaciones de los tensors (9, T, V).
"""
import json, random
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

FEAT_DIR  = Path(__file__).parent / "processed_data" / "features"
META_PATH = Path(__file__).parent / "processed_data" / "metadata.json"
OUT_DIR   = Path(__file__).parent / "processed_data" / "analysis"
SEED = 42
random.seed(SEED)

# Nombres de los 33 joints de MediaPipe
JOINT_NAMES = [
    "nose","l_eye_i","l_eye","l_eye_o","r_eye_i","r_eye","r_eye_o",
    "l_ear","r_ear","l_mouth","r_mouth",
    "l_shoulder","r_shoulder","l_elbow","r_elbow","l_wrist","r_wrist",
    "l_pinky","r_pinky","l_index","r_index","l_thumb","r_thumb",
    "l_hip","r_hip","l_knee","r_knee","l_ankle","r_ankle",
    "l_heel","r_heel","l_foot","r_foot",
]
BODY_JOINTS = list(range(11, 33))   # excluir cara para visualizaciones de torso

# Aristas para visualización del esqueleto
SKELETON_EDGES = [
    (11,12),(11,13),(13,15),(12,14),(14,16),
    (11,23),(12,24),(23,24),
    (23,25),(25,27),(24,26),(26,28),
]


def load_all_features(metadata):
    """Carga todos los .npy y retorna dict {split: [(feat, label, class_name)]}"""
    data = defaultdict(list)
    for split in ('train', 'val', 'test'):
        for item in metadata[split]:
            fp = item.get('feature_path')
            if fp and Path(fp).exists():
                feat = np.load(fp)   # (9, T, V)
                data[split].append((feat, item['label'], item['class']))
    return data


# ── plots ──────────────────────────────────────────────────────────────────────

def plot_detection_rate(metadata, filename):
    """Porcentaje de videos con features extraídas exitosamente por clase."""
    class_total  = defaultdict(int)
    class_ok     = defaultdict(int)
    for split in ('train', 'val', 'test'):
        for item in metadata[split]:
            cls = item['class']
            class_total[cls] += 1
            if item.get('feature_path') and Path(item['feature_path']).exists():
                class_ok[cls] += 1

    classes  = sorted(class_total.keys())
    rates    = [100 * class_ok[c] / class_total[c] for c in classes]
    total_ok = sum(class_ok.values())
    total    = sum(class_total.values())

    fig, ax = plt.subplots(figsize=(14, 4))
    colors = ['#d62728' if r < 90 else '#2ca02c' for r in rates]
    bars = ax.bar(range(len(classes)), rates, color=colors,
                  edgecolor='white', linewidth=0.5, zorder=3)
    ax.axhline(100, color='grey', linewidth=0.7, linestyle='--')
    ax.axhline(90,  color='orange', linewidth=1, linestyle=':', label='Umbral 90%')

    for bar, r in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{r:.0f}%', ha='center', va='bottom', fontsize=8)

    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([c.replace(' ', '\n') for c in classes], fontsize=8)
    ax.set_ylabel('Tasa de detección (%)', fontsize=11)
    ax.set_title(f'Tasa de detección de poses por clase  '
                 f'(global: {total_ok}/{total} = {100*total_ok/total:.1f}%)',
                 fontsize=12, fontweight='bold')
    ax.set_ylim(0, 110)
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(str(OUT_DIR / filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {filename}")
    return total_ok, total


def plot_feature_stats(all_data, filename):
    """Estadísticas de rango de valores para cada stream J, B, C."""
    all_feats = np.stack([f for feats in all_data.values()
                          for f, _, _ in feats])  # (N, 9, T, V)

    streams = [('J — Joint position', all_feats[:, 0:3]),
               ('B — Bone vector',    all_feats[:, 3:6]),
               ('C — Displacement',   all_feats[:, 6:9])]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (name, data) in zip(axes, streams):
        flat = data.reshape(-1)
        ax.hist(flat, bins=80, color='steelblue', edgecolor='none', density=True)
        ax.axvline(flat.mean(), color='red',    lw=1.5, linestyle='--',
                   label=f'μ={flat.mean():.3f}')
        ax.axvline(0,          color='black',  lw=0.8, linestyle=':')
        ax.set_title(name, fontsize=11, fontweight='bold')
        ax.set_xlabel('Valor normalizado (0-1 space)')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('Densidad')
    plt.suptitle('Distribución de valores por stream de features', fontsize=12)
    plt.tight_layout()
    plt.savefig(str(OUT_DIR / filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {filename}")


def plot_mean_skeleton(all_data, filename):
    """Posición media de cada joint (stream J) promediada sobre todos los videos."""
    all_J = np.stack([f[0:3] for feats in all_data.values()
                      for f, _, _ in feats])  # (N, 3, T, V)
    mean_J = all_J.mean(axis=(0, 2))  # (3, V) → media en tiempo y muestras

    x_mean = mean_J[0]   # coordenada X media por joint (normalizada 0-1)
    y_mean = mean_J[1]   # coordenada Y media

    fig, ax = plt.subplots(figsize=(5, 8))
    ax.scatter(x_mean[BODY_JOINTS], 1 - y_mean[BODY_JOINTS],
               c='steelblue', s=60, zorder=5)

    for i, j in SKELETON_EDGES:
        ax.plot([x_mean[i], x_mean[j]],
                [1 - y_mean[i], 1 - y_mean[j]],
                'k-', lw=1.5, alpha=0.6, zorder=4)

    for idx in BODY_JOINTS:
        ax.annotate(JOINT_NAMES[idx], (x_mean[idx], 1 - y_mean[idx]),
                    fontsize=6, ha='left', va='bottom',
                    xytext=(3, 3), textcoords='offset points')

    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.1, 1.1)
    ax.set_aspect('equal')
    ax.set_title('Posición media del esqueleto\n(promedio de todos los videos)',
                 fontsize=11, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(str(OUT_DIR / filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {filename}")


def plot_temporal_variance(all_data, filename):
    """Varianza temporal de cada joint para cada clase (stream J, eje x+y)."""
    class_vars = {}
    for split, feats in all_data.items():
        for feat, label, cls in feats:
            J = feat[0:3]          # (3, T, V)
            # varianza temporal sobre x e y para cada joint
            var_xy = J[:2].var(axis=1).mean(axis=0)  # (V,) media sobre x,y
            if cls not in class_vars:
                class_vars[cls] = []
            class_vars[cls].append(var_xy)

    # Media por clase sobre body joints
    classes = sorted(class_vars.keys())
    data_matrix = np.array([
        np.stack(class_vars[c]).mean(axis=0)[BODY_JOINTS]
        for c in classes
    ])  # (num_classes, num_body_joints)

    joint_labels = [JOINT_NAMES[i] for i in BODY_JOINTS]

    fig, ax = plt.subplots(figsize=(16, 7))
    im = ax.imshow(data_matrix, aspect='auto', cmap='YlOrRd')
    ax.set_xticks(range(len(joint_labels)))
    ax.set_xticklabels(joint_labels, rotation=45, ha='right', fontsize=7)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes, fontsize=9)
    plt.colorbar(im, ax=ax, label='Varianza temporal media (X+Y)')
    ax.set_title('Varianza temporal por joint y clase\n'
                 '(rojo = joint muy activo durante el ejercicio)',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(str(OUT_DIR / filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {filename}")


def plot_sample_sequences(all_data, classes_list, filename):
    """Muestra la trayectoria temporal de muñeca izquierda (joint 15) para 3 clases."""
    selected = ['squat', 'push-up', 'deadlift']
    selected = [c for c in selected if c in {c_ for _, _, c_ in
                [item for items in all_data.values() for item in items]}]
    if not selected:
        return

    fig, axes = plt.subplots(len(selected), 1, figsize=(12, 4 * len(selected)))
    if len(selected) == 1:
        axes = [axes]

    WRIST_L, WRIST_R = 15, 16
    HIP_L,   HIP_R   = 23, 24

    for ax, cls in zip(axes, selected):
        samples_cls = [(f, l, c) for items in all_data.values()
                       for f, l, c in items if c == cls][:3]

        for i, (feat, _, _) in enumerate(samples_cls):
            J = feat[0:3]                # (3, T, V)
            wl_y = J[1, :, WRIST_L]     # Y wrist left over time
            wr_y = J[1, :, WRIST_R]
            T = J.shape[1]
            t = np.arange(T) / 25.0 * (37 / T)  # tiempo en segundos
            ax.plot(t, wl_y, label=f'muestra {i+1} - muñeca izq.' if i == 0 else '_',
                    color=f'C{i}', lw=1.5)
            ax.plot(t, wr_y, linestyle='--', color=f'C{i}', lw=1, alpha=0.6,
                    label=f'muestra {i+1} - muñeca der.' if i == 0 else '_')

        ax.set_title(f'Coordenada Y de muñecas — {cls}', fontsize=11, fontweight='bold')
        ax.set_xlabel('Tiempo (s)')
        ax.set_ylabel('Y relativa (norm.)')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.suptitle('Trayectorias temporales de muñecas (J stream)\n'
                 'Posición relativa normalizada (0=cadera, >0=abajo, <0=arriba)',
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(str(OUT_DIR / filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {filename}")


def plot_class_feature_norms(all_data, filename):
    """Norma L2 media de cada stream por clase: indica cuánto se mueve cada parte."""
    class_norms = defaultdict(lambda: {'J': [], 'B': [], 'C': []})
    for feats in all_data.values():
        for feat, label, cls in feats:
            for i, key in enumerate(['J', 'B', 'C']):
                stream = feat[i*3:(i+1)*3]          # (3, T, V)
                norm = np.linalg.norm(stream, axis=0).mean()  # scalar
                class_norms[cls][key].append(norm)

    classes = sorted(class_norms.keys())
    J_means = [np.mean(class_norms[c]['J']) for c in classes]
    B_means = [np.mean(class_norms[c]['B']) for c in classes]
    C_means = [np.mean(class_norms[c]['C']) for c in classes]

    x = np.arange(len(classes))
    w = 0.25
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(x - w,   J_means, w, label='J (posición)',     color='#4C72B0', alpha=0.85)
    ax.bar(x,       B_means, w, label='B (hueso)',        color='#55A868', alpha=0.85)
    ax.bar(x + w,   C_means, w, label='C (desplaz.)',     color='#C44E52', alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace(' ', '\n') for c in classes], fontsize=8)
    ax.set_ylabel('Norma L2 media', fontsize=11)
    ax.set_title('Magnitud media de features por clase y stream',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(str(OUT_DIR / filename), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {filename}")


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("ANÁLISIS DE FEATURES EXTRAÍDAS")
    print("=" * 60)

    with open(META_PATH) as f:
        metadata = json.load(f)

    # Verificar estado de extracción
    total_items = sum(len(metadata[s]) for s in ('train', 'val', 'test'))
    extracted   = sum(1 for s in ('train', 'val', 'test')
                      for it in metadata[s]
                      if it.get('feature_path') and Path(it['feature_path']).exists())
    print(f"Features disponibles: {extracted}/{total_items} "
          f"({100*extracted/total_items:.1f}%)")

    if extracted == 0:
        print("Aún no hay features. Esperando a 02_extract_pose.py...")
        return

    print("\nCargando features...")
    all_data = load_all_features(metadata)
    n_loaded = sum(len(v) for v in all_data.values())
    print(f"Cargados: {n_loaded} tensores")

    if n_loaded < 50:
        print("Muy pocas features para análisis representativo. Esperando más.")
        return

    print("\nGenerando gráficos...")
    ok, total = plot_detection_rate(metadata, "09_detection_rate.png")
    plot_feature_stats(all_data,    "10_feature_distributions.png")
    plot_mean_skeleton(all_data,    "11_mean_skeleton.png")
    plot_temporal_variance(all_data,"12_temporal_variance.png")
    plot_sample_sequences(all_data, metadata['classes'], "13_sample_trajectories.png")
    plot_class_feature_norms(all_data, "14_feature_norms_per_class.png")

    # Stats de extracción
    feat_shapes = set()
    for feats in all_data.values():
        for f, _, _ in feats[:5]:
            feat_shapes.add(f.shape)

    print(f"\n{'='*60}")
    print("RESUMEN DE FEATURES")
    print(f"{'='*60}")
    print(f"  Tensores extraídos: {n_loaded}/{total_items}")
    print(f"  Tasa de éxito:      {100*n_loaded/total_items:.1f}%")
    print(f"  Shapes detectados:  {feat_shapes}")
    print(f"  Splits:")
    for s in ('train', 'val', 'test'):
        print(f"    {s}: {len(all_data[s])} tensores")

    feat_size_kb = 9 * 32 * 33 * 4 / 1024
    print(f"  Tamaño por tensor:  {feat_size_kb:.1f} KB  (9×32×33 float32)")
    print(f"  Tamaño total est.:  {feat_size_kb * n_loaded / 1024:.1f} MB")

    print(f"\n✓ Análisis completo. Outputs en: {OUT_DIR}")


if __name__ == '__main__':
    main()
