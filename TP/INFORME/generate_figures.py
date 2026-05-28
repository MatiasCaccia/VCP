"""
Generador de figuras para el informe final.
Genera todas las figuras necesarias en INFORME/figures/
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.gridspec import GridSpec
from pathlib import Path

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

# ── Paleta global ──────────────────────────────────────────────────────────────
COLORS = {
    'MLP': '#E74C3C',
    'BiLSTM': '#E67E22',
    'TFC-GCN v1': '#95A5A6',
    'TFC-GCN v2': '#3498DB',
    'TFC-GCN v3': '#2980B9',
    'TFC-GCN v4': '#1ABC9C',
    'TFC-GCN v4 Ensemble': '#27AE60',
    'MLP-Compact': '#9B59B6',
    'J': '#3498DB',
    'B': '#E74C3C',
    'C': '#2ECC71',
}

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'figure.dpi': 150,
})

# ══════════════════════════════════════════════════════════════════════════════
# FIG 1: Pipeline completo del sistema
# ══════════════════════════════════════════════════════════════════════════════
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.set_xlim(0, 14); ax.set_ylim(0, 4); ax.axis('off')

    stages = [
        ("🎥 Videos\nMP4\n(3.088 clips)", 1.0,   '#2C3E50', 'white'),
        ("📋 Curado\n& Split\n70/15/15",   3.2,   '#2980B9', 'white'),
        ("🦴 MediaPipe\nExtracción\n33 joints", 5.4, '#16A085', 'white'),
        ("📐 Features\nJ / B / C\n(9,32,33)", 7.6, '#8E44AD', 'white'),
        ("🧠 TFC-GCN\nEntrenamiento\n193K params", 9.8, '#C0392B', 'white'),
        ("📊 Evaluación\n18 clases\n71.72% acc", 12.0, '#27AE60', 'white'),
    ]

    for label, x, color, tc in stages:
        bbox = FancyBboxPatch((x-0.9, 1.0), 1.8, 2.0,
                               boxstyle="round,pad=0.1", linewidth=2,
                               edgecolor='white', facecolor=color, zorder=3)
        ax.add_patch(bbox)
        ax.text(x, 2.0, label, ha='center', va='center', color=tc,
                fontsize=9.5, fontweight='bold', zorder=4)

    # Flechas
    arrow_xs = [1.95, 4.15, 6.35, 8.55, 10.75]
    for xarr in arrow_xs:
        ax.annotate('', xy=(xarr+0.2, 2.0), xytext=(xarr-0.05, 2.0),
                    arrowprops=dict(arrowstyle='->', color='#2C3E50', lw=2.5))

    ax.set_title('Pipeline Completo: Clasificación de Ejercicios de Gimnasio',
                 fontsize=14, fontweight='bold', pad=12)
    fig.tight_layout()
    fig.savefig(OUT / 'fig01_pipeline.png', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ fig01_pipeline.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 2: Dataset — Distribución y splits
# ══════════════════════════════════════════════════════════════════════════════
def fig_dataset():
    classes = ['barbell biceps curl','bench press','deadlift','hammer curl',
               'hip thrust','incline bench press','lateral raise','leg extension',
               'leg raises','plank','pull Up','push-up','romanian deadlift',
               'russian twist','squat','t bar row','tricep Pushdown','tricep dips']
    counts_orig = [149,193,123,143,162,224,148,140,132,263,151,229,
                   128,170,236,168,183,142]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Panel 1: distribución original vs undersample
    x = np.arange(len(classes))
    axes[0].bar(x, counts_orig, color='#3498DB', alpha=0.7, label='Original')
    axes[0].axhline(123, color='#E74C3C', lw=2, ls='--', label='Límite undersample (123)')
    axes[0].axhline(np.mean(counts_orig), color='#27AE60', lw=1.5, ls=':', label=f'Media original ({np.mean(counts_orig):.0f})')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c.replace(' ', '\n') for c in classes], fontsize=7, rotation=45, ha='right')
    axes[0].set_ylabel('Número de videos')
    axes[0].set_title('Distribución Original del Dataset\n(3.088 videos, 18 clases)')
    axes[0].legend(fontsize=9)
    axes[0].grid(axis='y', alpha=0.3)

    # Panel 2: splits tras balanceo
    split_sizes = {'Train\n(70%)': 1501, 'Val\n(15%)': 328, 'Test\n(15%)': 297}
    bar_colors = ['#2980B9', '#F39C12', '#27AE60']
    bars = axes[1].bar(split_sizes.keys(), split_sizes.values(), color=bar_colors,
                        edgecolor='white', linewidth=1.5, width=0.5)
    for bar, val in zip(bars, split_sizes.values()):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 15,
                     f'{val:,}', ha='center', va='bottom', fontweight='bold', fontsize=12)
    axes[1].set_ylabel('Número de muestras')
    axes[1].set_title('Distribución de Splits — Split Limpio\n(2.126 muestras totales, agrupado por video fuente)')
    axes[1].set_ylim(0, 1700)
    axes[1].grid(axis='y', alpha=0.3)

    total_patch = mpatches.Patch(color='#2C3E50',
                                  label='Total: 2.126 muestras\n(123 videos/clase × 18 clases,\n96% tasa de extracción)')
    axes[1].legend(handles=[total_patch], fontsize=9, loc='upper right')

    fig.suptitle('Análisis del Dataset: Gym Exercises Video Dataset', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / 'fig02_dataset.png', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ fig02_dataset.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 3: Grafo del esqueleto MediaPipe
# ══════════════════════════════════════════════════════════════════════════════
def fig_skeleton_graph():
    # Posiciones aproximadas de los 33 joints MediaPipe en 2D
    # (x, y) normalizadas para visualización
    joint_pos = {
        0:  (0.50, 0.95),  # nose
        1:  (0.46, 0.97),  2: (0.44, 0.97),  3: (0.42, 0.97),  # left eye
        4:  (0.54, 0.97),  5: (0.56, 0.97),  6: (0.58, 0.97),  # right eye
        7:  (0.40, 0.96),  8: (0.60, 0.96),  # ears
        9:  (0.46, 0.90), 10: (0.54, 0.90),  # mouth
        11: (0.38, 0.82), 12: (0.62, 0.82),  # shoulders
        13: (0.28, 0.70), 14: (0.72, 0.70),  # elbows
        15: (0.20, 0.58), 16: (0.80, 0.58),  # wrists
        17: (0.17, 0.56), 18: (0.83, 0.56),  # pinky
        19: (0.15, 0.54), 20: (0.85, 0.54),  # index
        21: (0.18, 0.53), 22: (0.82, 0.53),  # thumb
        23: (0.42, 0.62), 24: (0.58, 0.62),  # hips
        25: (0.38, 0.47), 26: (0.62, 0.47),  # knees
        27: (0.36, 0.32), 28: (0.64, 0.32),  # ankles
        29: (0.34, 0.28), 30: (0.66, 0.28),  # heels
        31: (0.32, 0.25), 32: (0.68, 0.25),  # foot index
    }

    edges = [
        (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),(9,10),
        (11,12),(11,13),(13,15),(15,17),(15,19),(15,21),(17,19),
        (12,14),(14,16),(16,18),(16,20),(16,22),(18,20),
        (11,23),(12,24),(23,24),
        (23,25),(25,27),(27,29),(27,31),(29,31),
        (24,26),(26,28),(28,30),(28,32),(30,32),
    ]

    body_groups = {
        'Cara': list(range(0, 11)),
        'Brazo izq.': [11,13,15,17,19,21],
        'Brazo der.': [12,14,16,18,20,22],
        'Torso': [11,12,23,24],
        'Pierna izq.': [23,25,27,29,31],
        'Pierna der.': [24,26,28,30,32],
    }
    group_colors = {
        'Cara': '#95A5A6',
        'Brazo izq.': '#3498DB',
        'Brazo der.': '#E74C3C',
        'Torso': '#2ECC71',
        'Pierna izq.': '#9B59B6',
        'Pierna der.': '#F39C12',
    }
    node_color = {}
    for grp, joints in body_groups.items():
        for j in joints:
            node_color[j] = group_colors[grp]

    fig, ax = plt.subplots(figsize=(7, 9))
    ax.set_xlim(0.05, 0.95); ax.set_ylim(0.15, 1.08); ax.set_aspect('equal')
    ax.axis('off')

    # Aristas
    for i, j in edges:
        xi, yi = joint_pos[i]; xj, yj = joint_pos[j]
        ax.plot([xi, xj], [yi, yj], 'gray', lw=1.5, alpha=0.6, zorder=1)

    # Nodos
    for idx, (x, y) in joint_pos.items():
        col = node_color.get(idx, '#BDC3C7')
        ax.scatter(x, y, s=80, c=col, zorder=3, edgecolors='white', linewidths=0.8)
        ax.text(x+0.01, y+0.005, str(idx), fontsize=6, zorder=4, color='#2C3E50')

    # Leyenda
    patches = [mpatches.Patch(color=v, label=k) for k, v in group_colors.items()]
    ax.legend(handles=patches, loc='lower center', ncol=3, fontsize=9,
              title='Grupos anatómicos', title_fontsize=10, framealpha=0.9)

    ax.set_title('Grafo del Esqueleto MediaPipe\n33 nodos (joints) — 32 aristas (huesos)',
                 fontsize=13, fontweight='bold', pad=10)
    fig.tight_layout()
    fig.savefig(OUT / 'fig03_skeleton_graph.png', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ fig03_skeleton_graph.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 4: Features JBC — explicación visual
# ══════════════════════════════════════════════════════════════════════════════
def fig_jbc_features():
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    np.random.seed(42)

    T = 32
    t = np.arange(T)

    for ax, (name, color, title, desc, eq) in zip(axes, [
        ('J', '#3498DB', 'J — Posición Relativa\n(Joint Position)',
         'Posición de cada joint\nrelativa a la cadera.\nInvariante a traslación.',
         r'$J[t,i] = x[t,i] - \frac{x[t,23]+x[t,24]}{2}$'),
        ('B', '#E74C3C', 'B — Vector de Hueso\n(Bone Feature)',
         'Vector 3D del segmento óseo\nentre joint hijo y padre.\nCaptura geometría local.',
         r'$B[t,i] = x[t,i] - x[t,\mathrm{parent}(i)]$'),
        ('C', '#2ECC71', 'C — Desplazamiento\n(Relative Displacement)',
         'Velocidad del joint en\nel frame anterior.\nCaptura dinámica.',
         r'$C[t,i] = x[t-1,i] - \mathrm{center}[t+1]$'),
    ]):
        # Señal simulada
        signal = np.sin(t * 2 * np.pi / T * (1 if name == 'J' else (1.5 if name == 'B' else 3)))
        signal += np.random.randn(T) * 0.08
        if name == 'C':
            signal = np.diff(signal, prepend=signal[0])

        ax.fill_between(t, 0, signal, alpha=0.25, color=color)
        ax.plot(t, signal, color=color, lw=2.5, label='Joint wrist (x)')
        ax.axhline(0, color='#95A5A6', lw=0.8, ls='--')
        ax.set_title(title, fontweight='bold', fontsize=10.5)
        ax.set_xlabel('Frame (t)')
        ax.set_ylabel('Valor normalizado')
        ax.grid(alpha=0.25)
        ax.set_xlim(0, T-1)

        ax.text(0.5, -0.32, desc, transform=ax.transAxes,
                ha='center', va='top', fontsize=8.5, color='#555',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#F8F9FA', alpha=0.8))
        ax.text(0.5, -0.52, eq, transform=ax.transAxes,
                ha='center', va='top', fontsize=9, color=color, fontweight='bold')

    fig.suptitle('Features JBC: Tres Vistas Complementarias del Movimiento',
                 fontsize=14, fontweight='bold')
    fig.text(0.5, -0.01,
             'Cada feature captura un aspecto diferente: pose absoluta (J), geometría local (B) y dinámica (C).\n'
             'El tensor de entrada al TFC-GCN es la concatenación: (9, T, V) = [J_xyz | B_xyz | C_xyz]',
             ha='center', fontsize=9.5, color='#555')
    fig.tight_layout()
    fig.savefig(OUT / 'fig04_jbc_features.png', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ fig04_jbc_features.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 5: Data Leakage — impacto
# ══════════════════════════════════════════════════════════════════════════════
def fig_leakage_impact():
    models = ['MLP\n(4.93M)', 'BiLSTM\n(868K)', 'TFC-GCN v1\n(193K)']
    acc_leak = [86.09, 89.64, 87.87]
    acc_clean = [73.74, 68.69, 18.86]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(models))
    w = 0.35

    bars1 = ax.bar(x - w/2, acc_leak, w, label='Con Data Leakage (split original)',
                   color='#E74C3C', alpha=0.85, edgecolor='white', linewidth=1.2)
    bars2 = ax.bar(x + w/2, acc_clean, w, label='Sin Data Leakage (split limpio)',
                   color='#27AE60', alpha=0.85, edgecolor='white', linewidth=1.2)

    for bar, val in zip(bars1, acc_leak):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)
    for bar, val in zip(bars2, acc_clean):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

    # Flechas de caída
    for i, (a, b) in enumerate(zip(acc_leak, acc_clean)):
        ax.annotate('', xy=(x[i]+w/2, b+1), xytext=(x[i]-w/2, a-1),
                    arrowprops=dict(arrowstyle='->', color='#2C3E50', lw=1.5, ls='dashed'))
        mid_x = x[i]
        mid_y = (a + b) / 2
        ax.text(mid_x + 0.02, mid_y, f'−{a-b:.1f}pp', ha='left', va='center',
                fontsize=9, color='#C0392B', fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_ylim(0, 100)
    ax.set_title('Impacto del Data Leakage en la Accuracy Reportada\n'
                 '91.5% de contaminación: clips del mismo video en train y test',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)

    ax.axhspan(0, 30, alpha=0.05, color='red')
    ax.text(2.5, 15, '⚠ Resultados\ninvalidados', ha='center', color='#C0392B', fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT / 'fig05_leakage_impact.png', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ fig05_leakage_impact.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 6: TFC-GCN — Arquitectura completa (diagrama)
# ══════════════════════════════════════════════════════════════════════════════
def fig_architecture():
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.set_xlim(0, 15); ax.set_ylim(0, 8); ax.axis('off')

    def box(ax, x, y, w, h, label, color, tc='white', fs=9, ls='-'):
        bbox = FancyBboxPatch((x-w/2, y-h/2), w, h,
                               boxstyle="round,pad=0.1", linewidth=1.5,
                               edgecolor='white', facecolor=color,
                               linestyle=ls, zorder=3)
        ax.add_patch(bbox)
        ax.text(x, y, label, ha='center', va='center', color=tc,
                fontsize=fs, fontweight='bold', zorder=4)

    def arrow(ax, x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color='#555', lw=1.8), zorder=5)

    # INPUT STREAMS
    box(ax, 1.0, 6.5, 1.6, 0.8, 'x_J\n(3,32,33)', '#3498DB', fs=8.5)
    box(ax, 1.0, 5.0, 1.6, 0.8, 'x_B\n(3,32,33)', '#E74C3C', fs=8.5)
    box(ax, 1.0, 3.5, 1.6, 0.8, 'x_C\n(3,32,33)', '#2ECC71', fs=8.5)

    # INIT CONV
    box(ax, 3.2, 6.5, 1.5, 0.7, 'Conv\n3→64', '#2980B9', fs=8.5)
    box(ax, 3.2, 5.0, 1.5, 0.7, 'Conv\n3→64', '#C0392B', fs=8.5)
    box(ax, 3.2, 3.5, 1.5, 0.7, 'Conv\n3→64', '#1E8449', fs=8.5)
    for ya, yb in [(6.5, 6.5), (5.0, 5.0), (3.5, 3.5)]:
        arrow(ax, 1.8, ya, 2.45, yb)

    # CONCAT + FUSE
    box(ax, 5.1, 5.0, 1.5, 2.4, 'Concat\n(192,32,33)\n+\nFuse Conv\n192→64', '#8E44AD', fs=8)
    for ya in [6.5, 5.0, 3.5]:
        arrow(ax, 3.95, ya, 4.35, 5.0)

    # GCN-TFC LAYERS
    layer_colors = ['#1A5276','#1F618D','#2471A3','#2E86C1']
    layer_labels = ['GCNTFCLayer 1\n64ch, T=32','GCNTFCLayer 2\n64ch, T=32',
                    'GCNTFCLayer 3\n48ch, T=16\n(stride=2)','GCNTFCLayer 4\n48ch, T=8\n(stride=2)']
    for i, (col, lbl) in enumerate(zip(layer_colors, layer_labels)):
        x = 7.0 + i*1.7
        box(ax, x, 5.0, 1.5, 2.0, lbl, col, fs=7.5)
        if i == 0:
            arrow(ax, 5.85, 5.0, 6.25, 5.0)
        else:
            arrow(ax, 7.0+(i-1)*1.7+0.75, 5.0, 7.0+i*1.7-0.75, 5.0)

    # Dentro de cada GCNTFCLayer — anotación
    ax.text(10.55, 2.2, 'Cada GCNTFCLayer contiene:\n'
            '  ① GCNLayer  (A_norm × M aprendible)\n'
            '  ② TFC Block (4 sub-streams paralelos)\n'
            '     • PointConv\n'
            '     • PointConv + AvgPool\n'
            '     • CrossExtractionConv\n'
            '     • GatedCNN (GLU)\n'
            '  ③ SST-Att  (atención espacio-temporal)',
            ha='left', va='top', fontsize=8, color='#2C3E50',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#EBF5FB', edgecolor='#AED6F1'))

    # GAP + DROPOUT + FC
    arrow(ax, 13.55, 5.0, 13.9, 5.0)
    box(ax, 14.5, 6.3, 1.6, 0.7, 'Global Avg\nPooling', '#117A65', fs=8)
    box(ax, 14.5, 5.0, 1.6, 0.7, 'Dropout\n(p=0.5)', '#7D6608', fs=8)
    box(ax, 14.5, 3.7, 1.6, 0.7, 'FC\n48→18', '#6C3483', fs=8)
    for ya, yb in [(6.3, 5.35), (5.0, 4.05)]:
        arrow(ax, 14.5, ya-0.35, 14.5, yb)
    arrow(ax, 13.55, 5.0, 14.5-0.8, 6.3)

    # OUTPUT
    box(ax, 14.5, 2.4, 1.6, 0.7, '18 clases\n(softmax)', '#1E8449', fs=9)
    arrow(ax, 14.5, 3.35, 14.5, 2.75)

    # Params annotation
    ax.text(7.5, 7.5, 'Total: 193.664 parámetros\n(~0.19M — modelo liviano para edge)',
            ha='center', va='center', fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#FDFEFE', edgecolor='#27AE60', linewidth=2))

    ax.set_title('Arquitectura TFC-GCN: Temporal Feature Cross-Extraction Graph Convolutional Network\n'
                 'Wang & Deng, Sensors 2023 — Adaptado a MediaPipe 33 joints',
                 fontsize=13, fontweight='bold', pad=12)
    fig.tight_layout()
    fig.savefig(OUT / 'fig06_architecture.png', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ fig06_architecture.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 7: Curvas de entrenamiento TFC-GCN v4 (del JSON real)
# ══════════════════════════════════════════════════════════════════════════════
def fig_training_curves():
    hist_path = Path('/home/mcaccia/Documentos/MIA/T4/VCP/TP/results_v4_clean/history.json')
    with open(hist_path) as f:
        h = json.load(f)

    epochs = np.arange(1, len(h['train_loss'])+1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(epochs, h['train_loss'], color='#3498DB', lw=2, label='Train Loss')
    ax1.plot(epochs, h['val_loss'], color='#E74C3C', lw=2, label='Val Loss')
    ax1.set_xlabel('Época'); ax1.set_ylabel('Cross-Entropy Loss')
    ax1.set_title('Evolución de la Loss — TFC-GCN v4')
    ax1.legend(); ax1.grid(alpha=0.3)
    ax1.set_xlim(1, len(epochs))

    ax2.plot(epochs, [v*100 for v in h['train_acc']], color='#3498DB', lw=2, label='Train Acc')
    ax2.plot(epochs, [v*100 for v in h['val_acc']], color='#E74C3C', lw=2, label='Val Acc')
    best_ep = int(np.argmax(h['val_acc']))+1
    best_acc = max(h['val_acc'])*100
    ax2.axvline(best_ep, color='#27AE60', ls='--', lw=1.5, label=f'Mejor época ({best_ep})')
    ax2.scatter([best_ep], [best_acc], color='#27AE60', s=80, zorder=5)
    ax2.axhline(70.03, color='#F39C12', ls=':', lw=1.5, label='Test acc: 70.03%')
    ax2.set_xlabel('Época'); ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Evolución de la Accuracy — TFC-GCN v4')
    ax2.legend(fontsize=9); ax2.grid(alpha=0.3)
    ax2.set_xlim(1, len(epochs)); ax2.set_ylim(0, 100)

    fig.suptitle('Curvas de Entrenamiento: TFC-GCN v4 (Split Limpio)\n'
                 'Adam + CosineAnnealingWarmRestarts(T₀=50) + Class-Weighted CE',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT / 'fig07_training_curves.png', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ fig07_training_curves.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 8: Comparación de modelos (accuracy + F1)
# ══════════════════════════════════════════════════════════════════════════════
def fig_model_comparison():
    models = ['MLP\n(4.93M)', 'BiLSTM\n(868K)', 'TFC-GCN\nv1 (193K)',
              'TFC-GCN\nv2 (193K)', 'TFC-GCN\nv3 (193K)', 'TFC-GCN\nv4 (193K)',
              'TFC-GCN v4\nEnsemble', 'MLP-Compact\n(190K)']
    acc  = [73.74, 68.69, 18.86, 70.03, 69.36, 70.03, 71.72, 65.66]
    f1   = [73.90, 68.72, 12.66, 70.49, 69.59, 69.67, 71.71, 66.58]
    cols = ['#E74C3C','#E67E22','#95A5A6','#5DADE2','#2E86C1','#1ABC9C','#27AE60','#9B59B6']

    x = np.arange(len(models))
    w = 0.38
    fig, ax = plt.subplots(figsize=(14, 6))

    bars_acc = ax.bar(x - w/2, acc, w, label='Test Accuracy (%)',
                      color=cols, alpha=0.9, edgecolor='white', linewidth=1.2)
    bars_f1  = ax.bar(x + w/2, f1, w, label='F1-Score ponderado (%)',
                      color=cols, alpha=0.5, edgecolor='white', linewidth=1.2, hatch='///')

    for bar, val in zip(bars_acc, acc):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.4,
                f'{val:.1f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    # Highlight mejor
    ax.axhline(71.72, color='#27AE60', ls='--', lw=1.5, alpha=0.7,
               label='TFC-GCN v4 Ensemble: 71.72%')
    ax.axhline(73.74, color='#E74C3C', ls=':', lw=1.5, alpha=0.7,
               label='MLP plano: 73.74% (25× params)')

    ax.set_xticks(x); ax.set_xticklabels(models, fontsize=9.5)
    ax.set_ylabel('Score (%)'); ax.set_ylim(0, 90)
    ax.set_title('Comparación de Modelos — Split Limpio (297 muestras de test)\n'
                 'Todos los resultados sin data leakage',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(axis='y', alpha=0.3)

    # Anotación
    ax.annotate('⚠ Colapso SGD\nen datos pequeños',
                xy=(2, 18.86), xytext=(2.5, 35),
                arrowprops=dict(arrowstyle='->', color='gray'),
                fontsize=8.5, ha='center', color='gray')

    fig.tight_layout()
    fig.savefig(OUT / 'fig08_model_comparison.png', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ fig08_model_comparison.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 9: Eficiencia paramétrica (scatter params vs accuracy)
# ══════════════════════════════════════════════════════════════════════════════
def fig_param_efficiency():
    data = [
        ('MLP-Compact\n(190K)', 190518, 65.66, '#9B59B6'),
        ('TFC-GCN v4\n(193K)', 193664, 70.03, '#1ABC9C'),
        ('TFC-GCN v4\nEnsemble (581K)', 580992, 71.72, '#27AE60'),
        ('BiLSTM\n(868K)', 868580, 68.69, '#E67E22'),
        ('MLP plano\n(4.93M)', 4935826, 73.74, '#E74C3C'),
    ]

    fig, ax = plt.subplots(figsize=(10, 6))
    for name, params, acc, col in data:
        ax.scatter(params/1e6, acc, s=220, color=col, zorder=4,
                   edgecolors='white', linewidths=1.5)
        offset_x = 0.05
        offset_y = 0.3
        if 'MLP-Compact' in name: offset_x = -0.25; offset_y = -1.0
        if 'Ensemble' in name: offset_y = 0.8
        ax.annotate(name.replace('\n', '\n'), (params/1e6, acc),
                    xytext=(params/1e6+offset_x, acc+offset_y),
                    fontsize=8.5, ha='left', va='bottom',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.85, edgecolor=col))

    ax.set_xscale('log')
    ax.set_xlabel('Millones de parámetros (escala log)', fontsize=11)
    ax.set_ylabel('Test Accuracy (%)', fontsize=11)
    ax.set_title('Eficiencia Paramétrica: Accuracy vs. Número de Parámetros\n'
                 'El TFC-GCN v4 es óptimo en la región ~193K params',
                 fontsize=13, fontweight='bold')
    ax.grid(alpha=0.3, which='both')
    ax.set_xlim(0.1, 7)
    ax.set_ylim(60, 78)

    # Región óptima
    ax.axvspan(0.15, 0.25, alpha=0.08, color='#27AE60')
    ax.text(0.195, 62, 'Región\nóptima', ha='center', fontsize=8, color='#27AE60')

    fig.tight_layout()
    fig.savefig(OUT / 'fig09_param_efficiency.png', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ fig09_param_efficiency.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 10: F1 por clase — comparación MLP vs TFC-GCN v4 Ensemble vs MLP-Compact
# ══════════════════════════════════════════════════════════════════════════════
def fig_perclass_f1():
    classes_short = ['bic.curl','bench\npress','deadlift','hammer\ncurl',
                     'hip\nthrust','inc.bench','lat.raise','leg ext.','leg raise',
                     'plank','pull up','push-up','rom.dead.','rus.twist',
                     'squat','t bar row','tri.push','tri.dips']

    # Datos del report.txt del MLP
    f1_mlp = [0.56,0.50,0.53,0.70,0.86,0.67,0.83,0.94,0.74,0.50,0.83,0.93,0.12,1.00,0.96,0.67,0.74,0.61]
    # TFC-GCN v4 ensemble (from COMPARACION_CLEAN)
    f1_gcn = [0.69,0.45,0.59,0.70,0.68,0.71,0.77,0.94,0.79,0.67,0.83,0.97,0.00,0.64,0.98,0.51,0.75,0.62]
    # MLP-Compact (from report.txt)
    f1_cmp = [0.57,0.33,0.61,0.57,0.84,0.56,0.87,0.91,0.71,0.25,0.79,0.93,0.09,0.89,0.77,0.32,0.78,0.57]

    x = np.arange(len(classes_short))
    w = 0.27

    fig, ax = plt.subplots(figsize=(16, 6))
    ax.bar(x-w, f1_mlp, w, label='MLP plano (4.93M)', color='#E74C3C', alpha=0.85)
    ax.bar(x,   f1_gcn, w, label='TFC-GCN v4 Ensemble (3×193K)', color='#27AE60', alpha=0.85)
    ax.bar(x+w, f1_cmp, w, label='MLP-Compact (190K)', color='#9B59B6', alpha=0.85)

    ax.set_xticks(x); ax.set_xticklabels(classes_short, fontsize=8.5, rotation=30, ha='right')
    ax.set_ylabel('F1-Score')
    ax.set_ylim(0, 1.1)
    ax.set_title('F1-Score por Clase — Comparación de Modelos (Split Limpio)',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(0.5, color='gray', ls='--', lw=0.8, alpha=0.5)

    # Highlight clases problemáticas
    ax.axvspan(x[12]-0.5, x[12]+0.5, alpha=0.07, color='red')
    ax.text(x[12], 1.05, '⚠', ha='center', fontsize=12)

    fig.tight_layout()
    fig.savefig(OUT / 'fig10_perclass_f1.png', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ fig10_perclass_f1.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 11: MLP-Compact vs TFC-GCN — bottleneck visualization
# ══════════════════════════════════════════════════════════════════════════════
def fig_bottleneck():
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    # Panel izquierdo: MLP-Compact
    ax = axes[0]
    ax.set_xlim(0, 5); ax.set_ylim(-0.5, 8); ax.axis('off')
    ax.set_title('MLP-Compact (190K params)\nFlujo de información GLOBAL', fontweight='bold', fontsize=11)

    # Input nodes (simulated, many)
    n_in = 18
    y_in = np.linspace(7.5, 0.5, n_in)
    for y in y_in:
        circ = plt.Circle((0.7, y), 0.12, color='#E74C3C', zorder=3)
        ax.add_patch(circ)

    # Hidden (20 neurons)
    n_hid = 6
    y_hid = np.linspace(6.5, 1.5, n_hid)
    for y in y_hid:
        circ = plt.Circle((2.5, y), 0.15, color='#9B59B6', zorder=3)
        ax.add_patch(circ)

    # Output
    n_out = 5
    y_out = np.linspace(6, 2, n_out)
    for y in y_out:
        circ = plt.Circle((4.2, y), 0.12, color='#27AE60', zorder=3)
        ax.add_patch(circ)

    # Connections (dense, all-to-all, gray)
    for yi in y_in:
        for yh in y_hid:
            ax.plot([0.7+0.12, 2.5-0.15], [yi, yh], 'gray', lw=0.3, alpha=0.3)
    for yh in y_hid:
        for yo in y_out:
            ax.plot([2.5+0.15, 4.2-0.12], [yh, yo], 'gray', lw=0.3, alpha=0.3)

    ax.text(0.7, -0.3, '9.504\nentradas', ha='center', fontsize=9, color='#E74C3C', fontweight='bold')
    ax.text(2.5, -0.3, '20 neuronas\n← bottleneck', ha='center', fontsize=9, color='#9B59B6', fontweight='bold')
    ax.text(4.2, -0.3, '18\nclases', ha='center', fontsize=9, color='#27AE60', fontweight='bold')
    ax.text(2.5, 7.8, 'Conexiones totales:', ha='center', fontsize=9)
    ax.text(2.5, 7.4, '9504×20 = 190K\nEN UNA SOLA CAPA', ha='center', fontsize=9, color='#C0392B', fontweight='bold')

    # Panel derecho: TFC-GCN
    ax2 = axes[1]
    ax2.set_xlim(0, 5); ax2.set_ylim(-0.5, 8); ax2.axis('off')
    ax2.set_title('TFC-GCN (193K params)\nFlujo de información LOCAL', fontweight='bold', fontsize=11)

    # Graph nodes
    joint_pos_2d = [(1.0, 7.0), (1.0, 6.2), (1.0, 5.4), (1.0, 4.6),
                    (1.0, 3.8), (1.0, 3.0), (1.0, 2.2), (1.0, 1.4)]
    edges_demo = [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),(2,5)]
    for i, j in edges_demo:
        x1, y1 = joint_pos_2d[i]; x2, y2 = joint_pos_2d[j]
        ax2.plot([x1, x2], [y1, y2], '#3498DB', lw=2, alpha=0.7)
    for i, (x, y) in enumerate(joint_pos_2d):
        ax2.scatter(x, y, s=120, color='#3498DB', zorder=3, edgecolors='white')

    # GCN layer (local aggregation)
    gcn_pos = [(2.5, 7.0), (2.5, 6.2), (2.5, 5.4), (2.5, 4.6),
               (2.5, 3.8), (2.5, 3.0), (2.5, 2.2), (2.5, 1.4)]
    for i, j in edges_demo:
        x1, y1 = gcn_pos[i]; x2, y2 = gcn_pos[j]
        ax2.plot([x1, x2], [y1, y2], '#1ABC9C', lw=1.5, alpha=0.5)
    for x, y in gcn_pos:
        ax2.scatter(x, y, s=120, color='#1ABC9C', zorder=3, edgecolors='white')

    # Output
    for y in [6, 4.5, 3.0]:
        ax2.scatter(4.2, y, s=120, color='#27AE60', zorder=3, edgecolors='white')

    # Arrows with local connections only
    for i, (xi, yi) in enumerate(joint_pos_2d):
        neighbors = [j for (a,b) in edges_demo for j in ([b] if a==i else ([a] if b==i else []))] + [i]
        for nb in neighbors[:2]:
            xn, yn = gcn_pos[nb]
            ax2.annotate('', xy=(xn-0.1, yn), xytext=(xi+0.1, yi),
                         arrowprops=dict(arrowstyle='->', color='#16A085', lw=0.8))

    ax2.text(1.0, -0.3, 'Grafo\nesqueleto', ha='center', fontsize=9, color='#3498DB', fontweight='bold')
    ax2.text(2.5, -0.3, 'GCN\n(local)', ha='center', fontsize=9, color='#1ABC9C', fontweight='bold')
    ax2.text(4.2, -0.3, '18\nclases', ha='center', fontsize=9, color='#27AE60', fontweight='bold')
    ax2.text(2.5, 7.8, 'Convolución local:\ncada nodo agrega solo vecinos', ha='center', fontsize=9, color='#1A5276', fontweight='bold')

    fig.suptitle('¿Por qué el TFC-GCN supera al MLP con igual presupuesto?\n'
                 'La clave: operadores locales vs. proyección global al cuello de botella',
                 fontsize=12, fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT / 'fig11_bottleneck_vs_gcn.png', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ fig11_bottleneck_vs_gcn.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 12: Progresión de experimentos TFC-GCN
# ══════════════════════════════════════════════════════════════════════════════
def fig_gcn_progression():
    versions = ['v1\n(SGD)', 'v2\n(Adam\n+flipH)', 'v3\n(Adam\n+smooth)',
                'v4\n(Adam\n+classW)', 'v4\nEnsemble\n(3 seeds)']
    accs = [18.86, 70.03, 69.36, 70.03, 71.72]
    colors = ['#E74C3C', '#F39C12', '#F39C12', '#27AE60', '#1E8449']
    changes = [
        'Colapso SGD\nen datos pequeños',
        '+Adam\n⚠ flip daña deadlift',
        '+Label smooth\n-Flip horizontal',
        '+Class-weighted CE\n+CosineAnnWarmRestart',
        '+Ensemble\n3 semillas',
    ]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    bars = ax.bar(versions, accs, color=colors, edgecolor='white', linewidth=1.5, width=0.55)

    for bar, val, ch in zip(bars, accs, changes):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                f'{val:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)
        ax.text(bar.get_x()+bar.get_width()/2, 5,
                ch, ha='center', va='bottom', fontsize=7.5, color='#555',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='#BDC3C7'))

    ax.set_ylim(0, 85)
    ax.set_ylabel('Test Accuracy (%)'); ax.set_title('Progresión de Experimentos — TFC-GCN v1 → v4 → Ensemble\n'
                                                       '(Split Limpio, sin Data Leakage)', fontsize=13, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(73.74, color='#E74C3C', ls='--', lw=1.5, alpha=0.6, label='MLP plano (4.93M params): 73.74%')
    ax.legend(fontsize=9)

    # Anotación del salto
    ax.annotate('', xy=(1, 70.03), xytext=(0, 18.86),
                arrowprops=dict(arrowstyle='->', color='#2C3E50', lw=2, connectionstyle='arc3,rad=-0.3'))
    ax.text(0.5, 45, '+51.2pp\nAdam vs SGD', ha='center', fontsize=8.5, color='#2C3E50', fontweight='bold')

    fig.tight_layout()
    fig.savefig(OUT / 'fig12_gcn_progression.png', bbox_inches='tight', dpi=150)
    plt.close()
    print("✓ fig12_gcn_progression.png")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print(f"Generando figuras en {OUT}/\n")
    fig_pipeline()
    fig_dataset()
    fig_skeleton_graph()
    fig_jbc_features()
    fig_leakage_impact()
    fig_architecture()
    fig_training_curves()
    fig_model_comparison()
    fig_param_efficiency()
    fig_perclass_f1()
    fig_bottleneck()
    fig_gcn_progression()
    print(f"\n✓ Todas las figuras generadas en {OUT}/")
