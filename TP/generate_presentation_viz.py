"""
Genera visualizaciones para la Primera Presentación (Baseline 0 — CNN + BiLSTM).
Ejecutar desde TP/:
    source venv/bin/activate && python generate_presentation_viz.py
"""

import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# ─── Configuración global ──────────────────────────────────────────────────────
OUT = Path("presentation_viz")
OUT.mkdir(exist_ok=True)

BLUE    = "#1565C0"
LBLUE   = "#42A5F5"
GREEN   = "#2E7D32"
LGREEN  = "#66BB6A"
RED     = "#C62828"
LRED    = "#EF5350"
ORANGE  = "#E65100"
LORANGE = "#FFA726"
PURPLE  = "#6A1B9A"
GRAY    = "#546E7A"
LGRAY   = "#ECEFF1"
DARK    = "#1C2833"
WHITE   = "#FFFFFF"

sns.set_theme(style="white", font_scale=1.15)
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "savefig.bbox":      "tight",
    "savefig.dpi":       200,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

# ─── Datos reales del proyecto ─────────────────────────────────────────────────
CLASSES_ORIG = {
    "plank": 263, "push-up": 255, "squat": 214, "lateral raise": 207,
    "tricep dips": 190, "t bar row": 185, "incline bench press": 174,
    "romanian deadlift": 171, "pull Up": 167, "barbell biceps curl": 158,
    "hip thrust": 155, "leg extension": 144, "russian twist": 141,
    "hammer curl": 140, "leg raises": 135, "bench press": 133,
    "tricep Pushdown": 133, "deadlift": 123,
}

# Log completo de entrenamiento (60 épocas, split limpio)
TRAIN_LOSS = [
    2.7278, 2.3705, 2.2392, 2.0796, 1.8513, 1.6558, 1.5870, 1.4515, 1.2968, 1.1569,
    1.0336, 1.0141, 0.9386, 0.8271, 0.7474, 0.6533, 0.6072, 0.6096, 0.5244, 0.4785,
    0.4881, 0.4502, 0.3504, 0.3060, 0.3032, 0.2500, 0.2467, 0.2398, 0.2316, 0.1583,
    0.1309, 0.1533, 0.1330, 0.1208, 0.0950, 0.1069, 0.0878, 0.0628, 0.0694, 0.0406,
    0.0406, 0.0383, 0.0252, 0.0236, 0.0197, 0.0183, 0.0177, 0.0200, 0.0232, 0.0142,
    0.0117, 0.0084, 0.0142, 0.0091, 0.0116, 0.0097, 0.0055, 0.0070, 0.0085, 0.0082,
]
VAL_LOSS = [
    3.6347, 3.1392, 3.1120, 3.5211, 2.8184, 3.8661, 3.0014, 3.5140, 3.0328, 2.5100,
    3.0166, 2.6218, 4.1026, 3.5886, 5.3137, 4.0678, 4.6603, 3.8649, 6.0906, 4.3774,
    3.6143, 4.1851, 3.4658, 3.4911, 2.9987, 2.3755, 3.4420, 5.1058, 6.0261, 2.9143,
    4.4058, 5.0758, 2.3088, 2.7764, 6.0405, 2.4273, 2.5033, 3.7469, 4.5042, 2.3247,
    3.4116, 2.0714, 1.9755, 2.3103, 1.8128, 1.7859, 1.9637, 1.7637, 1.9473, 1.8394,
    1.8991, 1.6897, 1.7362, 1.7885, 1.6361, 1.7483, 1.9549, 1.9660, 1.8094, 1.7835,
]
TRAIN_ACC = [
    0.1398, 0.2261, 0.2771, 0.3282, 0.3991, 0.4974, 0.5000, 0.5511, 0.5996, 0.6462,
    0.6801, 0.6986, 0.7095, 0.7548, 0.7829, 0.8123, 0.8238, 0.8250, 0.8506, 0.8627,
    0.8557, 0.8653, 0.9087, 0.9125, 0.9183, 0.9336, 0.9227, 0.9336, 0.9330, 0.9566,
    0.9630, 0.9547, 0.9617, 0.9668, 0.9662, 0.9719, 0.9751, 0.9847, 0.9783, 0.9917,
    0.9904, 0.9911, 0.9904, 0.9968, 0.9968, 0.9968, 0.9974, 0.9962, 0.9943, 0.9981,
    0.9987, 1.0000, 0.9974, 0.9994, 0.9981, 0.9981, 1.0000, 1.0000, 0.9994, 0.9987,
]
VAL_ACC = [
    0.0863, 0.0952, 0.1399, 0.1190, 0.1756, 0.1339, 0.2054, 0.1101, 0.2024, 0.2083,
    0.2024, 0.2738, 0.1964, 0.1756, 0.1190, 0.1845, 0.2292, 0.2292, 0.1101, 0.3125,
    0.2113, 0.1548, 0.2946, 0.2917, 0.4435, 0.4256, 0.3333, 0.1548, 0.2232, 0.3244,
    0.3155, 0.1964, 0.4702, 0.4226, 0.2113, 0.4405, 0.5179, 0.3661, 0.2857, 0.5595,
    0.4077, 0.5923, 0.5655, 0.5536, 0.6101, 0.6399, 0.5744, 0.6250, 0.5744, 0.6071,
    0.6012, 0.6399, 0.6190, 0.6101, 0.6458, 0.6339, 0.5982, 0.5863, 0.6131, 0.6280,
]
CLASS_F1 = {
    "barbell biceps curl":  0.57,
    "bench press":          0.56,
    "deadlift":             0.80,
    "hammer curl":          0.50,
    "hip thrust":           0.79,
    "incline bench press":  0.54,
    "lateral raise":        0.48,
    "leg extension":        0.11,
    "leg raises":           0.41,
    "plank":                0.33,
    "pull Up":              0.72,
    "push-up":              0.75,
    "romanian deadlift":    0.00,
    "russian twist":        0.67,
    "squat":                0.65,
    "t bar row":            0.15,
    "tricep Pushdown":      0.72,
    "tricep dips":          0.59,
}


# ══════════════════════════════════════════════════════════════════════════════
# Fig 1 — Distribución del dataset: antes y después del balanceo
# ══════════════════════════════════════════════════════════════════════════════
def fig_dataset_distribution():
    classes = list(CLASSES_ORIG.keys())
    counts  = list(CLASSES_ORIG.values())
    idx     = np.argsort(counts)[::-1]
    classes = [classes[i] for i in idx]
    counts  = [counts[i]  for i in idx]

    pal_orig = [LRED if c > 150 else LBLUE for c in counts]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    fig.suptitle("Dataset: distribución por clase", fontsize=16, fontweight="bold", y=1.01)

    # — Antes —
    ax = axes[0]
    bars = ax.barh(classes, counts, color=pal_orig, edgecolor="white", linewidth=0.6)
    ax.axvline(123, color=RED, lw=2, ls="--", label="Mínimo (deadlift = 123)")
    ax.set_xlabel("Cantidad de videos", fontsize=12)
    ax.set_title("Antes del balanceo\n(3.088 videos, ratio 2.14×)", fontsize=13, color=DARK)
    ax.legend(fontsize=10)
    for bar, val in zip(bars, counts):
        ax.text(val + 2, bar.get_y() + bar.get_height() / 2,
                str(val), va="center", ha="left", fontsize=9, color=DARK)
    ax.set_xlim(0, 300)
    ax.invert_yaxis()

    # — Después —
    ax = axes[1]
    after = [123] * len(classes)
    ax.barh(classes, after, color=LGREEN, edgecolor="white", linewidth=0.6)
    ax.axvline(123, color=GREEN, lw=2, ls="--")
    ax.set_xlabel("Cantidad de videos", fontsize=12)
    ax.set_title("Después del undersample\n(2.214 videos, ratio 1.0×)", fontsize=13, color=DARK)
    for i, val in enumerate(after):
        ax.text(val + 2, i, str(val), va="center", ha="left", fontsize=9, color=DARK)
    ax.set_xlim(0, 300)
    ax.tick_params(labelleft=False)

    # Anotación de total descartado
    ax.text(260, 15.5, "−874 videos\ndescartados", ha="center", va="bottom",
            fontsize=10, color=RED, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFE0E0", edgecolor=RED, lw=1.5))

    plt.tight_layout()
    path = OUT / "fig_01_dataset_distribution.png"
    plt.savefig(path)
    plt.close()
    print(f"  ✓ {path}")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 2 — Split train / val / test
# ══════════════════════════════════════════════════════════════════════════════
def fig_splits():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("División del dataset (split estratificado)", fontsize=15, fontweight="bold")

    labels = ["Train\n1.566", "Val\n336", "Test\n312"]
    sizes  = [1566, 336, 312]
    colors = [LBLUE, LORANGE, LGREEN]
    explode = (0.04, 0.04, 0.04)

    # Torta
    ax = axes[0]
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors, explode=explode,
        autopct="%1.1f%%", startangle=90,
        textprops={"fontsize": 12},
        pctdistance=0.75,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    for at in autotexts:
        at.set_fontsize(12)
        at.set_fontweight("bold")
        at.set_color("white")
    ax.set_title("Proporción 70 / 15 / 15", fontsize=13)

    # Tabla de detalles
    ax = axes[1]
    ax.axis("off")
    data_table = [
        ["Split",  "Videos", "Clases", "Videos/clase", "% total"],
        ["Train",  "1.566",  "18",     "~87",           "70.7%"],
        ["Val",    "336",    "18",     "~18.7",          "15.2%"],
        ["Test",   "312",    "18",     "~17.3",          "14.1%"],
        ["Total",  "2.214",  "18",     "123 (exact.)",   "100%"],
    ]
    tbl = ax.table(
        cellText=data_table[1:],
        colLabels=data_table[0],
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1.2, 2.0)
    # Colorear celdas manualmente
    row_colors = ["#DDEEFF", "#FFE8CC", "#DDFFD8", "#F5F5F5"]
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor("#D0E4FF")
            cell.set_text_props(fontweight="bold")
        elif 1 <= row <= 4:
            cell.set_facecolor(row_colors[row - 1])
        cell.set_edgecolor("#CCCCCC")
    ax.set_title("Detalle por split (splits limpios)", fontsize=13, pad=10)

    plt.tight_layout()
    path = OUT / "fig_02_splits.png"
    plt.savefig(path)
    plt.close()
    print(f"  ✓ {path}")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 3 — Pipeline de preprocesamiento (frames reales)
# ══════════════════════════════════════════════════════════════════════════════
def fig_preprocessing():
    """Carga un video real y muestra cada paso del preprocesamiento."""

    # Buscar un video disponible
    with open("processed_data/metadata.json") as f:
        meta = json.load(f)

    video_path = None
    class_name = None
    for item in meta["train"]:
        p = Path(item["path"])
        if p.exists():
            video_path = str(p)
            class_name = item["class"]
            break

    if video_path is None:
        print("  ⚠ No se encontró video disponible, saltando fig_preprocessing")
        return

    # Extraer T=8 frames equidistantes
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs  = np.linspace(0, total - 1, 8, dtype=int)

    raw_frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            raw_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()

    if not raw_frames:
        print("  ⚠ No se pudieron leer frames, saltando fig_preprocessing")
        return

    raw   = np.stack(raw_frames).astype(np.float32) / 255.0
    bg    = raw.mean(axis=0)                        # (H, W, 3) — fondo estimado
    fg    = np.abs(raw - bg)                        # (T, H, W, 3) — diferencia

    # Normalizar fg frame a frame a [0,1]
    fg_norm = fg.copy()
    for t in range(len(fg_norm)):
        mx = fg_norm[t].max()
        if mx > 1e-6:
            fg_norm[t] /= mx

    # Resize a 64×64
    T = len(raw)
    def resize64(frame):
        return cv2.resize((frame * 255).astype(np.uint8), (64, 64),
                          interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    # Elegir 3 frames representativos: inicio, medio, fin
    picks = [0, T // 2, T - 1]

    fig = plt.figure(figsize=(18, 8))
    fig.suptitle(
        f"Pipeline de preprocesamiento — Clase: '{class_name}'\n"
        "Cada columna es un frame del video (inicio · medio · fin)",
        fontsize=14, fontweight="bold", y=1.01,
    )

    step_labels = [
        "① Frame original\n(1280×720, RGB)",
        "② Frame promedio del clip\n(estimación del fondo)",
        "③ |frame − fondo|\n(silueta del movimiento)",
        "④ Normalizado [0–1]\n(contraste amplificado)",
        "⑤ Resize 64×64\n(entrada a la CNN)",
    ]
    n_steps  = len(step_labels)
    n_frames = len(picks)

    gs = gridspec.GridSpec(
        n_steps, n_frames,
        figure=fig,
        hspace=0.05, wspace=0.05,
        left=0.12, right=0.98,
        top=0.92, bottom=0.02,
    )

    step_data = []
    for t in picks:
        step_data.append([
            raw[t],
            bg,
            fg[t],
            fg_norm[t],
            resize64(fg_norm[t]),
        ])

    for row in range(n_steps):
        for col, t in enumerate(picks):
            ax = fig.add_subplot(gs[row, col])
            img = step_data[col][row]
            ax.imshow(np.clip(img, 0, 1))
            ax.set_xticks([])
            ax.set_yticks([])

            if col == 0:
                ax.set_ylabel(
                    step_labels[row],
                    fontsize=9.5, rotation=0,
                    labelpad=5, ha="right", va="center",
                )
            if row == 0:
                names = ["Frame 1\n(inicio)", "Frame 4\n(medio)", "Frame 8\n(fin)"]
                ax.set_title(names[col], fontsize=10, color=GRAY)

            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.5)
                spine.set_edgecolor("#BDBDBD")

    plt.tight_layout()
    path = OUT / "fig_03_preprocessing_pipeline.png"
    plt.savefig(path)
    plt.close()
    print(f"  ✓ {path}")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 4 — Arquitectura CNN + BiLSTM
# ══════════════════════════════════════════════════════════════════════════════
def fig_architecture():
    """Diagrama de flujo horizontal CNN+BiLSTM."""
    from matplotlib.patches import Rectangle

    FW, FH = 22, 10
    fig = plt.figure(figsize=(FW, FH))
    ax  = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FW)
    ax.set_ylim(0, FH)
    ax.axis("off")
    fig.patch.set_facecolor("#F4F6F9")

    # ── Paleta ──────────────────────────────────────────────────────────
    C = {
        "input": ("#546E7A", "#ECEFF1"),
        "prep":  ("#6A1B9A", "#F3E5F5"),
        "cnn":   ("#1565C0", "#E3F2FD"),
        "lstm":  ("#00695C", "#E0F2F1"),
        "clf":   ("#E65100", "#FFF3E0"),
        "out":   ("#2E7D32", "#E8F5E9"),
    }

    BOX_Y = 1.3
    BOX_H = 6.8
    HDR_H = 0.88
    ARROW_Y = BOX_Y + BOX_H / 2   # 4.7

    # stage [x0, x1]
    S = {
        "input": (0.30,  2.30),
        "prep":  (3.10,  5.60),
        "cnn":   (6.40, 11.90),
        "lstm":  (12.70, 15.70),
        "clf":   (16.50, 19.10),
        "out":   (19.90, 21.70),
    }

    # ── Helpers ─────────────────────────────────────────────────────────
    def draw_stage(key):
        fg, bg = C[key]
        x0, x1 = S[key]
        w = x1 - x0
        # body
        ax.add_patch(FancyBboxPatch(
            (x0, BOX_Y), w, BOX_H,
            boxstyle="round,pad=0.04", fc=bg, ec=fg, lw=2.5, zorder=3))
        # header band (clipped by body rounded corners via higher zorder rect)
        ax.add_patch(Rectangle(
            (x0, BOX_Y + BOX_H - HDR_H), w, HDR_H,
            fc=fg, ec="none", zorder=4))
        # header corners fix — redraw box border on top
        ax.add_patch(FancyBboxPatch(
            (x0, BOX_Y), w, BOX_H,
            boxstyle="round,pad=0.04", fc="none", ec=fg, lw=2.5, zorder=5))

    def hdr(key, title):
        cx = sum(S[key]) / 2
        ax.text(cx, BOX_Y + BOX_H - HDR_H / 2, title,
                ha="center", va="center", fontsize=10,
                fontweight="bold", color="white", zorder=6)

    def badge(key, text):
        cx = sum(S[key]) / 2
        fg, _ = C[key]
        ax.text(cx, BOX_Y + 0.38, text,
                ha="center", va="center", fontsize=7.8,
                color=fg, fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=fg, lw=1.2))

    def harrow(x0, x1, label="", color="#607D8B"):
        ax.annotate("", xy=(x1, ARROW_Y), xytext=(x0, ARROW_Y),
                    arrowprops=dict(arrowstyle="-|>", color=color,
                                   lw=2.5, mutation_scale=22), zorder=7)
        if label:
            ax.text((x0 + x1) / 2, ARROW_Y + 0.3, label,
                    ha="center", va="bottom", fontsize=8, color=color,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.18", fc="white",
                              ec=color, lw=1.0, alpha=0.95))

    # ── Draw all stage backgrounds ───────────────────────────────────────
    for key in S:
        draw_stage(key)

    # ── Arrows ──────────────────────────────────────────────────────────
    harrow(S["input"][1], S["prep"][0],  "sample\nT = 8",  C["prep"][0])
    harrow(S["prep"][1],  S["cnn"][0],   "×8\nframes",     C["cnn"][0])
    harrow(S["cnn"][1],   S["lstm"][0],  "8 × 256D",       C["lstm"][0])
    harrow(S["lstm"][1],  S["clf"][0],   "256D",           C["clf"][0])
    harrow(S["clf"][1],   S["out"][0],   "logits",         C["out"][0])

    # ══════════════════════════════════════════════════════════════════════
    # Stage 1 — INPUT
    # ══════════════════════════════════════════════════════════════════════
    hdr("input", "ENTRADA")
    badge("input", "(T, H, W, 3)")
    cx = sum(S["input"]) / 2
    for i, (txt, col) in enumerate([
        ("Video original", "#263238"),
        ("~37 frames · 25 fps", "#37474F"),
        ("1.280 × 720 px", "#37474F"),
        ("RGB (3 canales)", "#546E7A"),
    ]):
        ax.text(cx, BOX_Y + BOX_H - HDR_H - 1.0 - i * 0.80,
                txt, ha="center", va="center", fontsize=8.5,
                color=col, zorder=6)

    # ══════════════════════════════════════════════════════════════════════
    # Stage 2 — PREPROCESSING
    # ══════════════════════════════════════════════════════════════════════
    hdr("prep", "PREPROCESAMIENTO")
    badge("prep", "(8 × 3 × 64 × 64)")
    cx = sum(S["prep"]) / 2
    x0p, x1p = S["prep"]

    prep_items = [
        ("Muestreo temporal",     "#6A1B9A", True),
        ("np.linspace(0, T-1, 8)","#4A148C", False),
        (None, None, None),   # separator
        ("Sustrac. de fondo",     "#6A1B9A", True),
        ("|frame − mean_frame|",  "#4A148C", False),
        (None, None, None),
        ("Resize  64 × 64 px",    "#6A1B9A", True),
        ("Normalización [0, 1]",  "#4A148C", False),
    ]
    y_p = BOX_Y + BOX_H - HDR_H - 0.90
    for item in prep_items:
        txt, col, bold = item
        if txt is None:
            ax.plot([x0p + 0.2, x1p - 0.2], [y_p + 0.15, y_p + 0.15],
                    color="#CE93D8", lw=0.8, ls="--", zorder=6)
            y_p -= 0.35
        else:
            ax.text(cx, y_p, txt, ha="center", va="center",
                    fontsize=8.0, color=col,
                    fontweight="bold" if bold else "normal", zorder=6)
            y_p -= 0.52

    # ══════════════════════════════════════════════════════════════════════
    # Stage 3 — SimpleCNN (internal blocks)
    # ══════════════════════════════════════════════════════════════════════
    hdr("cnn", "SimpleCNN   (pesos compartidos · aplicada a cada frame)")
    badge("cnn", "Output: (8 × 256D)")
    x0c, x1c = S["cnn"]
    cx_c = (x0c + x1c) / 2
    pad_x = 0.20

    cnn_specs = [
        ("Conv(3→32, 3×3)  +  BN  +  ReLU  +  MaxPool(2×2)",  "64×64  →  32×32×32",  "#1E88E5"),
        ("Conv(32→64, 3×3)  +  BN  +  ReLU  +  MaxPool(2×2)", "32×32  →  16×16×64",  "#1976D2"),
        ("Conv(64→128, 3×3) +  BN  +  ReLU  +  MaxPool(2×2)", "16×16  →  8×8×128",   "#1565C0"),
        ("Conv(128→256,3×3) +  BN  +  ReLU  +  MaxPool(2×2)", "8×8    →  1×1×256",   "#0D47A1"),
        ("FC(256→256)  +  ReLU  +  Dropout(0.3)",             "→  256D  / frame",     "#37474F"),
    ]
    n_blk   = len(cnn_specs)
    y_start = BOX_Y + 0.78
    y_end   = BOX_Y + BOX_H - HDR_H - 0.18
    avail   = y_end - y_start
    gap_blk = 0.08
    bh_each = (avail - gap_blk * (n_blk - 1)) / n_blk
    bw_blk  = (x1c - x0c) - 2 * pad_x

    for i, (txt, dim_txt, col) in enumerate(cnn_specs):
        by = y_end - (i + 1) * bh_each - i * gap_blk
        ax.add_patch(FancyBboxPatch(
            (x0c + pad_x, by), bw_blk, bh_each,
            boxstyle="round,pad=0.04", fc=col, ec="white", lw=1.0, zorder=6))
        ax.text(cx_c, by + bh_each * 0.65, txt,
                ha="center", va="center", fontsize=8.0,
                color="white", fontweight="bold", zorder=7)
        ax.text(cx_c, by + bh_each * 0.22, dim_txt,
                ha="center", va="center", fontsize=7.2,
                color="#BBDEFB", zorder=7)

    # ══════════════════════════════════════════════════════════════════════
    # Stage 4 — BiLSTM
    # ══════════════════════════════════════════════════════════════════════
    hdr("lstm", "BiLSTM")
    badge("lstm", "→ (256D)")
    x0L, x1L = S["lstm"]
    cx_L = (x0L + x1L) / 2

    n_cells  = 4
    pad_L    = 0.22
    avail_L  = (x1L - x0L) - 2 * pad_L
    cell_w   = avail_L / n_cells - 0.06
    cell_h   = 0.72
    row_fwd  = BOX_Y + BOX_H - HDR_H - 2.10
    row_bwd  = row_fwd - 1.60

    for i in range(n_cells):
        cx_i = x0L + pad_L + (i + 0.5) * (avail_L / n_cells)
        for ry, col in [(row_fwd, C["lstm"][0]), (row_bwd, "#004D40")]:
            ax.add_patch(FancyBboxPatch(
                (cx_i - cell_w / 2, ry - cell_h / 2), cell_w, cell_h,
                boxstyle="round,pad=0.05", fc=col, ec="white", lw=1.0, zorder=6))
            ax.text(cx_i, ry, f"t{i+1}",
                    ha="center", va="center", fontsize=8,
                    color="white", fontweight="bold", zorder=7)

    # direction arrows (drawn in gaps between cells)
    for i in range(n_cells - 1):
        cx_i  = x0L + pad_L + (i + 0.5) * (avail_L / n_cells)
        cx_i1 = x0L + pad_L + (i + 1.5) * (avail_L / n_cells)
        gap_s = cx_i1 - cx_i - cell_w
        x_as  = cx_i  + cell_w / 2 + gap_s * 0.1
        x_ae  = cx_i1 - cell_w / 2 - gap_s * 0.1
        ax.annotate("", xy=(x_ae, row_fwd), xytext=(x_as, row_fwd),
                    arrowprops=dict(arrowstyle="-|>", color="#80CBC4",
                                   lw=1.5, mutation_scale=12), zorder=6)
        ax.annotate("", xy=(x_as, row_bwd), xytext=(x_ae, row_bwd),
                    arrowprops=dict(arrowstyle="-|>", color="#80CBC4",
                                   lw=1.5, mutation_scale=12), zorder=6)

    ax.text(cx_L, row_fwd + 0.66, "→  forward pass",
            ha="center", va="center", fontsize=8, color=C["lstm"][0], fontweight="bold")
    ax.text(cx_L, row_bwd - 0.58, "←  backward pass",
            ha="center", va="center", fontsize=8, color="#004D40", fontweight="bold")
    ax.text(cx_L, BOX_Y + 1.0,
            "hidden = 128 (×2 dir.)\nInput: (8 × 256)\n→ cat(h_fwd, h_bwd)",
            ha="center", va="center", fontsize=8.0, color="#263238",
            linespacing=1.5, zorder=6)

    # ══════════════════════════════════════════════════════════════════════
    # Stage 5 — Classifier
    # ══════════════════════════════════════════════════════════════════════
    hdr("clf", "CLASIFICADOR")
    badge("clf", "18 logits")
    cx_clf = sum(S["clf"]) / 2
    x0f, x1f = S["clf"]

    clf_layers = [
        ("FC(256 → 128)", C["clf"][0], True),
        ("BatchNorm",     "#BF360C",   False),
        ("ReLU",          "#BF360C",   False),
        ("Dropout(0.5)",  "#BF360C",   False),
        ("FC(128 → 18)", C["clf"][0], True),
        ("Softmax",       "#2E7D32",   True),
    ]
    y_clf = BOX_Y + BOX_H - HDR_H - 0.90
    for j, (txt, col, bold) in enumerate(clf_layers):
        ax.text(cx_clf, y_clf - j * 0.68, txt,
                ha="center", va="center", fontsize=8.8,
                color=col, fontweight="bold" if bold else "normal", zorder=6)
        if j < len(clf_layers) - 1:
            ax.plot([x0f + 0.25, x1f - 0.25],
                    [y_clf - j * 0.68 - 0.28, y_clf - j * 0.68 - 0.28],
                    color="#FFCCBC", lw=0.8, zorder=5)

    # ══════════════════════════════════════════════════════════════════════
    # Stage 6 — Output
    # ══════════════════════════════════════════════════════════════════════
    hdr("out", "SALIDA")
    badge("out", "18 clases")
    cx_out = sum(S["out"]) / 2

    out_classes = [
        ("squat",       LBLUE),
        ("deadlift",    BLUE),
        ("push-up",     GREEN),
        ("hip thrust",  PURPLE),
        ("pull Up",     ORANGE),
        ("plank",       GRAY),
        ("… +12 más",   "#9E9E9E"),
    ]
    y_out = BOX_Y + BOX_H - HDR_H - 0.88
    for j, (cls, col) in enumerate(out_classes):
        ax.text(cx_out, y_out - j * 0.67, cls,
                ha="center", va="center", fontsize=7.5,
                color="white" if col not in (LGRAY, "#9E9E9E") else DARK,
                fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.22",
                          fc=col, ec="white", lw=0.8))

    # ══════════════════════════════════════════════════════════════════════
    # Title + params badge
    # ══════════════════════════════════════════════════════════════════════
    ax.text(FW / 2, FH - 0.42,
            "Arquitectura: CNN + BiLSTM   (Baseline 0)",
            ha="center", va="top", fontsize=16,
            fontweight="bold", color=DARK)
    ax.text(FW / 2, FH - 1.15,
            "885.426 parámetros  ·  T = 8 frames  ·  64 × 64 px RGB  ·  18 clases de ejercicios",
            ha="center", va="top", fontsize=10, color=GRAY)

    ax.text(11.15, 0.55, "Total: 885.426 parámetros entrenables",
            ha="center", va="center", fontsize=9,
            color=RED, fontweight="bold", zorder=8,
            bbox=dict(boxstyle="round,pad=0.3",
                      fc="#FFE0E0", ec=RED, lw=1.5))

    path = OUT / "fig_04_architecture.png"
    plt.savefig(path, facecolor="#F4F6F9", dpi=200)
    plt.close()
    print(f"  ✓ {path}")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 5 — Curvas de entrenamiento (60 épocas, split limpio)
# ══════════════════════════════════════════════════════════════════════════════
def fig_training_curves():
    epochs = np.arange(1, 61)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Curvas de entrenamiento — Baseline 0: CNN + BiLSTM (split limpio)",
                 fontsize=14, fontweight="bold")

    # — Loss —
    ax1.plot(epochs, TRAIN_LOSS, color=BLUE,   lw=2,   label="Train loss")
    ax1.plot(epochs, VAL_LOSS,   color=RED,    lw=2,   label="Val loss",   ls="--")
    ax1.fill_between(epochs, TRAIN_LOSS, VAL_LOSS,
                     where=[v > t for v, t in zip(VAL_LOSS, TRAIN_LOSS)],
                     alpha=0.12, color=RED, label="Brecha (overfitting)")
    ax1.axvline(55, color=GREEN, lw=1.5, ls=":", label="Mejor checkpoint (ép. 55)")
    ax1.set_xlabel("Época", fontsize=12)
    ax1.set_ylabel("Cross-Entropy Loss", fontsize=12)
    ax1.set_title("Loss train vs val", fontsize=13)
    ax1.legend(fontsize=9.5)
    ax1.set_ylim(0, 7)
    ax1.annotate("Val loss explota\n(overfitting severo)",
                 xy=(19, VAL_LOSS[18]), xytext=(28, 5.5),
                 arrowprops=dict(arrowstyle="->", color=RED),
                 fontsize=9, color=RED, fontweight="bold")

    # — Accuracy —
    ax2.plot(epochs, [a * 100 for a in TRAIN_ACC], color=BLUE, lw=2, label="Train acc")
    ax2.plot(epochs, [a * 100 for a in VAL_ACC],   color=RED,  lw=2, label="Val acc", ls="--")
    ax2.axhline(100 * 0.5545, color=ORANGE, lw=2, ls="-.",
                label=f"Test acc = 55.45%")
    ax2.axhline(5.5,          color=GRAY,   lw=1, ls=":",
                label="Azar (5.5%)")
    ax2.axvline(55, color=GREEN, lw=1.5, ls=":", label="Mejor checkpoint")
    ax2.set_xlabel("Época", fontsize=12)
    ax2.set_ylabel("Accuracy (%)", fontsize=12)
    ax2.set_title("Accuracy train vs val", fontsize=13)
    ax2.legend(fontsize=9.5)
    ax2.set_ylim(0, 105)
    ax2.annotate("Train ≈ 100%\nVal ≈ 64%",
                 xy=(55, 100), xytext=(38, 88),
                 arrowprops=dict(arrowstyle="->", color=BLUE),
                 fontsize=9, color=BLUE, fontweight="bold")

    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = OUT / "fig_05_training_curves.png"
    plt.savefig(path)
    plt.close()
    print(f"  ✓ {path}")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 6 — La revelación: 93.57% vs 55.45%
# ══════════════════════════════════════════════════════════════════════════════
def fig_accuracy_reveal():
    fig, axes = plt.subplots(1, 2, figsize=(12, 7))
    fig.patch.set_facecolor(DARK)

    labels   = ["Con leakage\n(split por clip)", "Sin leakage\n(split por fuente)"]
    accs     = [93.57, 55.45]
    colors   = [RED, LGREEN]
    subtexts = [
        "Memorización\ndel escenario visual",
        "Generalización\na nuevas fuentes",
    ]

    for ax, label, acc, color, sub in zip(axes, labels, accs, colors, subtexts):
        ax.set_facecolor(DARK)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        # Círculo de fondo (gauge)
        circle_bg = plt.Circle((0.5, 0.55), 0.35, color="#2C3E50", zorder=1)
        circle_fg = plt.Circle((0.5, 0.55), 0.32,
                                color=color + "22" if len(color) == 7 else color,
                                zorder=2)
        ax.add_patch(circle_bg)
        ax.add_patch(circle_fg)

        # Número grande
        ax.text(0.5, 0.58, f"{acc:.1f}%",
                ha="center", va="center", fontsize=52, fontweight="bold",
                color=color, zorder=5,
                path_effects=[pe.withStroke(linewidth=4, foreground=DARK)])

        ax.text(0.5, 0.30, "accuracy en test",
                ha="center", va="center", fontsize=13, color="#ECEFF1", zorder=5)

        # Label superior
        ax.text(0.5, 0.92, label,
                ha="center", va="center", fontsize=14, fontweight="bold",
                color="white", zorder=5,
                bbox=dict(boxstyle="round,pad=0.4", facecolor=color + "55",
                          edgecolor=color, lw=2))

        # Subtexto
        ax.text(0.5, 0.10, sub,
                ha="center", va="center", fontsize=11, color="#B0BEC5",
                style="italic", zorder=5)

    # Diferencia en el centro
    fig.text(0.5, 0.5, "−38pp",
             ha="center", va="center", fontsize=30, fontweight="bold",
             color=LORANGE, transform=fig.transFigure,
             path_effects=[pe.withStroke(linewidth=5, foreground=DARK)])
    fig.text(0.5, 0.43, "de memorización visual",
             ha="center", va="center", fontsize=12, color="#90A4AE",
             transform=fig.transFigure)

    fig.suptitle("El efecto del Data Leakage", fontsize=16,
                 fontweight="bold", color="white", y=0.97)

    path = OUT / "fig_06_accuracy_reveal.png"
    plt.savefig(path, facecolor=DARK)
    plt.close()
    print(f"  ✓ {path}")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 7 — Diagrama de data leakage
# ══════════════════════════════════════════════════════════════════════════════
def fig_leakage_diagram():
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle("Data Leakage: cómo ocurre y cómo se corrige",
                 fontsize=15, fontweight="bold", y=1.01)

    # ── Izquierda: split original (contaminado) ──────────────────────────────
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.5, 11)
    ax.axis("off")
    ax.set_title("Split original (por clip)\n91.5% de contaminación",
                 fontsize=13, color=RED, fontweight="bold")

    # Video fuente
    ax.text(5, 10.2, "Video fuente: barbell_curl_52.mp4", ha="center",
            fontsize=11, fontweight="bold", color=DARK,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#E3F2FD", edgecolor=BLUE, lw=2))

    # Clips derivados
    clips  = ["_1.mp4", "_2.mp4", "_3.mp4", "_4.mp4", "_5.mp4"]
    clip_x = np.linspace(1, 9, 5)
    for cx, cname in zip(clip_x, clips):
        ax.plot([5, cx], [9.8, 8.8], color=GRAY, lw=1.5, zorder=1)
        ax.text(cx, 8.5, cname, ha="center", fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECEFF1",
                          edgecolor=GRAY, lw=1.5))

    # Asignación aleatoria al split (incorrecta)
    assignments_wrong = ["TRAIN", "TRAIN", "TEST", "TRAIN", "TEST"]
    colors_wrong      = [LBLUE,   LBLUE,   RED,    LBLUE,   RED]
    for cx, split, col in zip(clip_x, assignments_wrong, colors_wrong):
        ax.annotate("", xy=(cx, 6.5), xytext=(cx, 8.0),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.5))
        ax.text(cx, 6.2, split, ha="center", fontsize=9.5, fontweight="bold",
                color="white", bbox=dict(boxstyle="round,pad=0.3",
                                         facecolor=col, edgecolor="white", lw=1))

    # Zona de train y test
    ax.fill_between([0.2, 6.8], [5.2, 5.2], [4.2, 4.2],
                    color=LBLUE + "30", zorder=0)
    ax.fill_between([7.2, 9.8], [5.2, 5.2], [4.2, 4.2],
                    color=RED + "30", zorder=0)

    ax.text(3.5, 4.7, "TRAIN SET\n(ve el mismo gimnasio/persona)", ha="center",
            fontsize=10, color=BLUE, fontweight="bold")
    ax.text(8.5, 4.7, "TEST SET\n(mismo origen!)", ha="center",
            fontsize=10, color=RED, fontweight="bold")

    # Advertencia
    ax.text(5, 2.5, "⚠  Misma persona, mismo fondo, misma cámara\n"
            "       La CNN memoriza el escenario, no el movimiento",
            ha="center", fontsize=10, color=RED,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFEBEE",
                      edgecolor=RED, lw=2))

    ax.text(5, 0.8, "91.5% del test set\nestá contaminado",
            ha="center", fontsize=14, fontweight="bold", color=RED)

    # ── Derecha: split limpio (correcto) ─────────────────────────────────────
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.5, 11)
    ax.axis("off")
    ax.set_title("Split limpio (por video fuente)\n0% de contaminación",
                 fontsize=13, color=GREEN, fontweight="bold")

    # Video fuente A (va a train)
    ax.text(2.5, 10.2, "barbell_curl_52.mp4", ha="center", fontsize=10.5,
            fontweight="bold", color=BLUE,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#E3F2FD",
                      edgecolor=BLUE, lw=2))
    for cx in [1, 2.5, 4]:
        ax.plot([2.5, cx], [9.8, 9.0], color=BLUE, lw=1.5, zorder=1)
        ax.text(cx, 8.7, "clip", ha="center", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#E3F2FD",
                          edgecolor=BLUE, lw=1))
        ax.annotate("", xy=(cx, 7.6), xytext=(cx, 8.4),
                    arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.5))
        ax.text(cx, 7.3, "TRAIN", ha="center", fontsize=9, fontweight="bold",
                color="white", bbox=dict(boxstyle="round,pad=0.25",
                                          facecolor=BLUE, edgecolor="white"))

    # Video fuente B (va a test)
    ax.text(7.5, 10.2, "barbell_curl_37.mp4", ha="center", fontsize=10.5,
            fontweight="bold", color=GREEN,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#E8F5E9",
                      edgecolor=GREEN, lw=2))
    for cx in [6.5, 7.5, 8.5]:
        ax.plot([7.5, cx], [9.8, 9.0], color=GREEN, lw=1.5, zorder=1)
        ax.text(cx, 8.7, "clip", ha="center", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#E8F5E9",
                          edgecolor=GREEN, lw=1))
        ax.annotate("", xy=(cx, 7.6), xytext=(cx, 8.4),
                    arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.5))
        ax.text(cx, 7.3, "TEST", ha="center", fontsize=9, fontweight="bold",
                color="white", bbox=dict(boxstyle="round,pad=0.25",
                                          facecolor=GREEN, edgecolor="white"))

    # Zonas separadas
    ax.fill_between([0.3, 5.2], [6.5, 6.5], [5.5, 5.5],
                    color=BLUE + "20", zorder=0)
    ax.fill_between([5.8, 9.7], [6.5, 6.5], [5.5, 5.5],
                    color=GREEN + "20", zorder=0)

    ax.text(2.7, 6.0, "TRAIN SET\n(fuentes exclusivas)", ha="center",
            fontsize=10, color=BLUE, fontweight="bold")
    ax.text(7.7, 6.0, "TEST SET\n(fuentes exclusivas)", ha="center",
            fontsize=10, color=GREEN, fontweight="bold")

    ax.text(5, 4.3, "✓  Distintas personas, distintos gimnasios\n"
            "    El modelo nunca vio estas fuentes",
            ha="center", fontsize=10, color=GREEN,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#E8F5E9",
                      edgecolor=GREEN, lw=2))

    ax.text(5, 2.5, "make_clean_split.py",
            ha="center", fontsize=11, color=GRAY,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#F5F5F5",
                      edgecolor=GRAY, lw=1.5))
    ax.text(5, 1.5, "→ metadata_clean.json", ha="center",
            fontsize=10, color=GRAY, family="monospace")

    ax.text(5, 0.3, "0% de contaminación",
            ha="center", fontsize=14, fontweight="bold", color=GREEN)

    plt.tight_layout()
    path = OUT / "fig_07_leakage_diagram.png"
    plt.savefig(path)
    plt.close()
    print(f"  ✓ {path}")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 8 — F1 por clase en split limpio
# ══════════════════════════════════════════════════════════════════════════════
def fig_class_f1():
    items  = sorted(CLASS_F1.items(), key=lambda x: x[1])
    names  = [k for k, _ in items]
    scores = [v for _, v in items]
    colors = []
    for s in scores:
        if s <= 0.20:   colors.append(LRED)
        elif s <= 0.50: colors.append(LORANGE)
        elif s <= 0.70: colors.append(LBLUE)
        else:           colors.append(LGREEN)

    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(names, scores, color=colors, edgecolor="white", linewidth=0.8, height=0.7)

    ax.axvline(0.55, color=GRAY,   lw=1.5, ls="--", alpha=0.6, label="Accuracy global (55.45%)")
    ax.axvline(1/18, color=RED,    lw=1,   ls=":",  alpha=0.7, label="Azar (5.5%)")

    for bar, score in zip(bars, scores):
        label = f"{score:.2f}" if score > 0 else "0.00\n(ninguna pred.)"
        ax.text(score + 0.01, bar.get_y() + bar.get_height() / 2,
                label, va="center", fontsize=9.5, color=DARK)

    ax.set_xlabel("F1-Score (weighted)", fontsize=12)
    ax.set_title("F1-Score por clase — CNN+BiLSTM sobre split limpio",
                 fontsize=13, fontweight="bold")
    ax.set_xlim(0, 1.05)
    ax.legend(fontsize=10, loc="lower right")

    legend_patches = [
        mpatches.Patch(color=LRED,    label="Muy bajo (≤0.20)"),
        mpatches.Patch(color=LORANGE, label="Bajo (0.20–0.50)"),
        mpatches.Patch(color=LBLUE,   label="Medio (0.50–0.70)"),
        mpatches.Patch(color=LGREEN,  label="Alto (>0.70)"),
    ]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    path = OUT / "fig_08_class_f1.png"
    plt.savefig(path)
    plt.close()
    print(f"  ✓ {path}")


# ══════════════════════════════════════════════════════════════════════════════
# Fig 9 — Comparación apariencia vs movimiento (motivación al siguiente paso)
# ══════════════════════════════════════════════════════════════════════════════
def fig_appearance_vs_movement():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("El problema estructural: apariencia vs. movimiento",
                 fontsize=15, fontweight="bold", y=1.02)

    # ── Izquierda: CNN (píxeles) ─────────────────────────────────────────────
    ax = axes[0]
    ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_facecolor("#FFF8F8")
    ax.set_title("CNN sobre píxeles", fontsize=13, color=RED, fontweight="bold")

    # Dos personas distintas haciendo el mismo ejercicio
    for i, (gx, gym, person) in enumerate([(2.5, "Gym A\n(azul)", "persona 1"),
                                             (7.5, "Gym B\n(madera)", "persona 2")]):
        bg_col = "#C5E3F7" if i == 0 else "#D7B59A"
        ax.add_patch(FancyBboxPatch((gx - 1.8, 2.5), 3.6, 5.5,
                                     boxstyle="round,pad=0.1",
                                     facecolor=bg_col, edgecolor=GRAY, lw=1.5))
        ax.text(gx, 7.7, gym, ha="center", fontsize=10, fontweight="bold", color=DARK)

        # Persona (silueta simple)
        body_col = "#E57373" if i == 0 else "#81C784"
        ax.add_patch(plt.Circle((gx, 5.8), 0.4, color="#FFCC80"))  # cabeza
        ax.add_patch(FancyBboxPatch((gx - 0.25, 4.5), 0.5, 1.1,
                                     boxstyle="square", facecolor=body_col))
        ax.plot([gx, gx - 0.4, gx - 0.4], [4.5, 3.8, 2.9], color=body_col, lw=6)
        ax.plot([gx, gx + 0.4, gx + 0.4], [4.5, 3.8, 2.9], color=body_col, lw=6)
        ax.text(gx, 2.5, person, ha="center", fontsize=9, color=DARK)

    # Flecha de diferencia
    ax.annotate("", xy=(6.5, 6), xytext=(3.5, 6),
                arrowprops=dict(arrowstyle="<->", color=RED, lw=2.5))
    ax.text(5, 6.4, "píxeles muy\ndiferentes", ha="center", fontsize=10,
            color=RED, fontweight="bold")
    ax.text(5, 1.0, "La CNN aprende:\n'este piso = este ejercicio'",
            ha="center", fontsize=10, color=RED,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFEBEE", edgecolor=RED, lw=1.5))

    # ── Derecha: Esqueleto (movimiento) ──────────────────────────────────────
    ax = axes[1]
    ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_facecolor("#F8FFF8")
    ax.set_title("GCN sobre esqueleto", fontsize=13, color=GREEN, fontweight="bold")

    # Dos esqueletos idénticos
    def draw_skeleton(ax, cx, cy, scale=1.0):
        joints = {
            "head":  (cx, cy + 2.2 * scale),
            "neck":  (cx, cy + 1.5 * scale),
            "lsho":  (cx - 0.7 * scale, cy + 1.2 * scale),
            "rsho":  (cx + 0.7 * scale, cy + 1.2 * scale),
            "lelb":  (cx - 1.1 * scale, cy + 0.4 * scale),
            "relb":  (cx + 1.1 * scale, cy + 0.4 * scale),
            "lwri":  (cx - 1.2 * scale, cy - 0.2 * scale),
            "rwri":  (cx + 1.2 * scale, cy - 0.2 * scale),
            "lhip":  (cx - 0.5 * scale, cy + 0.0 * scale),
            "rhip":  (cx + 0.5 * scale, cy + 0.0 * scale),
            "lkne":  (cx - 0.8 * scale, cy - 1.2 * scale),
            "rkne":  (cx + 0.8 * scale, cy - 1.2 * scale),
            "lank":  (cx - 0.7 * scale, cy - 2.2 * scale),
            "rank":  (cx + 0.7 * scale, cy - 2.2 * scale),
        }
        bones = [
            ("head", "neck"), ("neck", "lsho"), ("neck", "rsho"),
            ("lsho", "lelb"), ("lelb", "lwri"), ("rsho", "relb"), ("relb", "rwri"),
            ("neck", "lhip"), ("neck", "rhip"), ("lhip", "rhip"),
            ("lhip", "lkne"), ("lkne", "lank"), ("rhip", "rkne"), ("rkne", "rank"),
        ]
        for a, b in bones:
            ax.plot([joints[a][0], joints[b][0]], [joints[a][1], joints[b][1]],
                    color=BLUE, lw=2.5, zorder=2, solid_capstyle="round")
        for name, (jx, jy) in joints.items():
            ax.add_patch(plt.Circle((jx, jy), 0.12 * scale, color=LGREEN,
                                     zorder=3, ec=BLUE, lw=1.5))

    draw_skeleton(ax, 2.8, 5.5, scale=0.9)
    draw_skeleton(ax, 7.2, 5.5, scale=0.9)

    ax.annotate("", xy=(6.0, 5.5), xytext=(4.0, 5.5),
                arrowprops=dict(arrowstyle="<->", color=GREEN, lw=2.5))
    ax.text(5, 6.3, "esqueleto\nidéntico", ha="center", fontsize=10,
            color=GREEN, fontweight="bold")
    ax.text(5, 1.0, "El GCN aprende:\n'esta postura = este ejercicio'",
            ha="center", fontsize=10, color=GREEN,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#E8F5E9", edgecolor=GREEN, lw=1.5))

    ax.text(2.8, 2.2, "Gym A\npersona 1", ha="center", fontsize=9, color=GRAY)
    ax.text(7.2, 2.2, "Gym B\npersona 2", ha="center", fontsize=9, color=GRAY)

    plt.tight_layout()
    path = OUT / "fig_09_appearance_vs_movement.png"
    plt.savefig(path)
    plt.close()
    print(f"  ✓ {path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print(f"\nGenerando visualizaciones en {OUT}/\n")
    fig_dataset_distribution()
    fig_splits()
    fig_preprocessing()
    fig_architecture()
    fig_training_curves()
    fig_accuracy_reveal()
    fig_leakage_diagram()
    fig_class_f1()
    fig_appearance_vs_movement()
    print(f"\n✓ 9 figuras generadas en {OUT}/")
