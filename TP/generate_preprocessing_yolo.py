"""
Genera la figura de pipeline de preprocesamiento usando YOLOv8 segmentation
para aislar la persona del fondo antes de la pipeline de la CNN.

Clase elegida: 'deadlift' — mejor F1 en split limpio (0.80).

Ejecutar desde TP/:
    source venv/bin/activate && python generate_preprocessing_yolo.py
"""

import warnings
warnings.filterwarnings("ignore")

import json
import os
os.environ["YOLO_VERBOSE"] = "False"

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
from ultralytics import YOLO

# ── Config ────────────────────────────────────────────────────────────────────
OUT       = Path("presentation_viz")
OUT.mkdir(exist_ok=True)
TARGET    = "deadlift"
T_FRAMES  = 8
IMG_SIZE  = 64
VIDEO_PATH = "/home/mcaccia/Documentos/MIA/T4/VCP/TP/raw_datasets/archive(1)/deadlift/deadlift_7.mp4_4.mp4"

BLUE    = "#1565C0"
LBLUE   = "#42A5F5"
GREEN   = "#2E7D32"
LGREEN  = "#66BB6A"
RED     = "#C62828"
ORANGE  = "#E65100"
PURPLE  = "#6A1B9A"
TEAL    = "#00695C"
GRAY    = "#546E7A"
DARK    = "#1C2833"
LGRAY   = "#ECEFF1"

plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "savefig.bbox":     "tight",
    "savefig.dpi":      220,
})


# ── Utilidades de video ───────────────────────────────────────────────────────

def load_frames(path: str, n: int = T_FRAMES) -> list[np.ndarray]:
    """Extrae n frames equidistantes del video. Devuelve lista de (H,W,3) uint8 RGB."""
    cap   = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs  = np.linspace(0, total - 1, n, dtype=int)
    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def center_crop(frame: np.ndarray, ratio: float = 0.75) -> np.ndarray:
    """Recorta el centro de un frame manteniendo la relación de aspecto."""
    h, w = frame.shape[:2]
    new_w = int(w * ratio)
    new_h = int(h * ratio)
    x0 = (w - new_w) // 2
    y0 = (h - new_h) // 2
    return frame[y0:y0+new_h, x0:x0+new_w]


# ── Pipeline de preprocesamiento ──────────────────────────────────────────────

def yolo_detect_and_segment(
    model: YOLO,
    frame: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Aplica YOLOv8-seg al frame para detectar la persona.
    Devuelve:
      - frame_bbox:     frame original con bounding box dibujado
      - frame_mask_ov:  frame con máscara coloreada superpuesta
      - frame_isolated: persona aislada, fondo reemplazado por gris
      - confidence:     confianza de la detección
    """
    h, w = frame.shape[:2]
    results = model(frame, classes=[0], verbose=False)  # clase 0 = 'person'

    frame_bbox     = frame.copy()
    frame_mask_ov  = frame.copy()
    frame_isolated = np.full_like(frame, 200)  # fondo gris claro

    confidence = 0.0
    best_mask  = None

    if results and results[0].masks is not None and len(results[0].masks) > 0:
        # Elegir la detección con mayor área (persona principal)
        masks = results[0].masks
        boxes = results[0].boxes

        areas = []
        for i in range(len(masks)):
            m = masks[i].data[0].cpu().numpy()
            areas.append(m.sum())
        best_i = int(np.argmax(areas))

        # Máscara binaria redimensionada al tamaño del frame
        raw_mask = masks[best_i].data[0].cpu().numpy()  # (H', W')
        mask_bin = cv2.resize(
            raw_mask.astype(np.float32), (w, h),
            interpolation=cv2.INTER_LINEAR,
        ) > 0.5

        confidence = float(boxes[best_i].conf.cpu())
        bbox = boxes[best_i].xyxy[0].cpu().numpy().astype(int)
        best_mask = mask_bin

        # 1) Frame con bounding box
        x1, y1, x2, y2 = bbox
        thick = max(2, int(min(h, w) * 0.005))
        cv2.rectangle(frame_bbox, (x1, y1), (x2, y2), (50, 205, 50), thick)
        label = f"person  {confidence:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.rectangle(frame_bbox, (x1, y1 - th - 12), (x1 + tw + 8, y1), (50, 205, 50), -1)
        cv2.putText(frame_bbox, label, (x1 + 4, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

        # 2) Overlay de máscara semitransparente
        overlay_color = np.array([0, 200, 100], dtype=np.uint8)
        colored_mask  = np.zeros_like(frame)
        colored_mask[mask_bin] = overlay_color
        frame_mask_ov = cv2.addWeighted(frame, 0.55, colored_mask, 0.45, 0)
        # Contorno de la máscara
        contours, _ = cv2.findContours(
            mask_bin.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(frame_mask_ov, contours, -1, (50, 255, 150), thick)

        # 3) Persona aislada: solo los píxeles dentro de la máscara
        frame_isolated[mask_bin] = frame[mask_bin]

        # Suavizar bordes del fondo con un ligero blur
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask_dilated = cv2.dilate(mask_bin.astype(np.uint8), kernel).astype(bool)
        mask_border  = mask_dilated & ~mask_bin
        alpha = np.zeros(frame.shape[:2], dtype=np.float32)
        alpha[mask_bin]    = 1.0
        alpha[mask_border] = 0.5
        for c in range(3):
            frame_isolated[:, :, c] = (
                alpha * frame[:, :, c] +
                (1 - alpha) * frame_isolated[:, :, c]
            ).astype(np.uint8)

    return frame_bbox, frame_mask_ov, frame_isolated, confidence, best_mask


def background_subtract_fg(frames_rgb: list[np.ndarray]) -> list[np.ndarray]:
    """Aplica sustracción de fondo al stack de frames. Devuelve foreground en [0,1]."""
    stack  = np.stack([f.astype(np.float32) / 255.0 for f in frames_rgb])
    bg     = stack.mean(axis=0)
    fg_list = []
    for frame in stack:
        fg = np.abs(frame - bg)
        mx = fg.max()
        if mx > 1e-6:
            fg /= mx
        fg_list.append(fg)
    return fg_list


def resize_frame(frame_f: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Redimensiona un frame float [0,1] a size×size."""
    u8 = (np.clip(frame_f, 0, 1) * 255).astype(np.uint8)
    resized = cv2.resize(u8, (size, size), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


def resize_frame_u8(frame_u8: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    return cv2.resize(frame_u8, (size, size), interpolation=cv2.INTER_AREA)


# ── Figura principal ──────────────────────────────────────────────────────────

def main():
    print(f"Cargando modelo YOLOv8n-seg…")
    model = YOLO("yolov8n-seg.pt")

    print(f"Cargando video: {Path(VIDEO_PATH).name}")
    frames_rgb = load_frames(VIDEO_PATH, n=T_FRAMES)
    if not frames_rgb:
        raise RuntimeError("No se pudieron leer frames del video.")

    # Frames representativos: inicio (0), medio (T//2), fin (-1)
    picks = [0, T_FRAMES // 2 - 1, T_FRAMES - 1]

    print("Aplicando YOLOv8 segmentation a cada frame…")
    results_per_frame = []
    for idx in picks:
        f = frames_rgb[idx]
        bbox_f, mask_ov, isolated, conf, _ = yolo_detect_and_segment(model, f)
        results_per_frame.append((f, bbox_f, mask_ov, isolated, conf))
        print(f"  Frame {idx+1}/{T_FRAMES}: conf={conf:.2%}")

    print("Calculando foreground por sustracción de fondo…")
    fg_all = background_subtract_fg(frames_rgb)

    # ── Layout de la figura ─────────────────────────────────────────────────
    ROW_LABELS = [
        "① Frame original\n(1280×720 RGB)",
        "② Detección YOLO\n(bounding box + confianza)",
        "③ Máscara de segmentación\n(YOLOv8n-seg · clase: person)",
        "④ Persona aislada\n(fondo removido)",
        "⑤ Sustracción de fondo\n|frame − frame_promedio|",
        f"⑥ Resize {IMG_SIZE}×{IMG_SIZE}\n(entrada a la CNN)",
    ]
    N_ROWS  = len(ROW_LABELS)
    N_COLS  = len(picks)
    COL_NAMES = ["Frame 1  (inicio)", "Frame 4  (medio)", "Frame 8  (fin)"]

    fig = plt.figure(figsize=(18, 20))
    fig.patch.set_facecolor("white")

    # Suptitle
    fig.suptitle(
        f"Pipeline de preprocesamiento — Clase: '{TARGET}'  (F1 = 0.80, mejor clase en split limpio)\n"
        "Detección y segmentación de personas: YOLOv8n-seg  →  Sustracción de fondo  →  CNN input",
        fontsize=13, fontweight="bold", y=1.005,
    )

    # Colorbar de fondo por grupo de filas
    row_bg = [
        "#F8F9FA",   # original
        "#EAF4FB",   # YOLO bbox
        "#E8F8F0",   # máscara
        "#F3EAF8",   # aislada
        "#FFF8EA",   # fg subtract
        "#F0F0F0",   # resize
    ]
    row_title_colors = [
        GRAY, BLUE, GREEN, PURPLE, ORANGE, DARK,
    ]

    gs_main = gridspec.GridSpec(
        N_ROWS, N_COLS + 1,
        figure=fig,
        hspace=0.08,
        wspace=0.04,
        width_ratios=[0.22] + [1.0] * N_COLS,
        left=0.01, right=0.99,
        top=0.97, bottom=0.01,
    )

    for row in range(N_ROWS):
        # Etiqueta de fila (columna 0)
        ax_label = fig.add_subplot(gs_main[row, 0])
        ax_label.set_facecolor(row_bg[row])
        ax_label.axis("off")
        ax_label.text(
            0.95, 0.5, ROW_LABELS[row],
            ha="right", va="center",
            fontsize=9.2, color=row_title_colors[row],
            fontweight="bold",
            transform=ax_label.transAxes,
            linespacing=1.5,
        )
        # Borde izquierdo de color
        ax_label.add_patch(FancyBboxPatch(
            (0, 0), 0.06, 1,
            boxstyle="square,pad=0",
            facecolor=row_title_colors[row],
            transform=ax_label.transAxes,
            zorder=3, clip_on=False,
        ))

        for col, pick in enumerate(picks):
            ax = fig.add_subplot(gs_main[row, col + 1])
            ax.set_facecolor(row_bg[row])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.4)
                spine.set_edgecolor("#CCCCCC")

            orig, bbox_f, mask_ov, isolated, conf = results_per_frame[col]
            fg   = fg_all[pick]
            f64  = resize_frame(fg, IMG_SIZE)

            if row == 0:
                ax.imshow(orig)
                if col == 0:
                    ax.set_title(COL_NAMES[col], fontsize=10.5,
                                 color=DARK, pad=5, fontweight="bold")
                else:
                    ax.set_title(COL_NAMES[col], fontsize=10.5, color=GRAY, pad=5)

            elif row == 1:
                ax.imshow(bbox_f)
                if conf > 0:
                    ax.text(
                        0.98, 0.02, f"conf: {conf:.0%}",
                        ha="right", va="bottom",
                        fontsize=8.5, color="white", fontweight="bold",
                        transform=ax.transAxes,
                        bbox=dict(boxstyle="round,pad=0.25",
                                  facecolor=GREEN, alpha=0.85),
                    )

            elif row == 2:
                ax.imshow(mask_ov)

            elif row == 3:
                ax.imshow(np.clip(isolated, 0, 255).astype(np.uint8))

            elif row == 4:
                ax.imshow(np.clip(fg, 0, 1), cmap="inferno")

            elif row == 5:
                ax.imshow(f64, cmap="inferno")
                ax.set_xlabel(f"{IMG_SIZE}×{IMG_SIZE} px", fontsize=8,
                              color=DARK, labelpad=2)

    # ── Leyenda inferior ────────────────────────────────────────────────────
    legend_patches = [
        mpatches.Patch(color=GRAY,   label="Frame original del video"),
        mpatches.Patch(color=BLUE,   label="Detección YOLO (bounding box)"),
        mpatches.Patch(color=GREEN,  label="Segmentación de instancia"),
        mpatches.Patch(color=PURPLE, label="Persona aislada (fondo = gris)"),
        mpatches.Patch(color=ORANGE, label="Foreground por sustracción"),
        mpatches.Patch(color=DARK,   label=f"Input CNN ({IMG_SIZE}×{IMG_SIZE})"),
    ]
    fig.legend(
        handles=legend_patches,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.025),
        ncol=3,
        fontsize=9.5,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        title="Pasos del pipeline de preprocesamiento",
        title_fontsize=10,
    )

    path = OUT / "fig_03_preprocessing_pipeline.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"\n✓ Figura guardada: {path}")


if __name__ == "__main__":
    main()
