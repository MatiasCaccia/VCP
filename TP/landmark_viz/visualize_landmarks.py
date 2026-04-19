"""
Genera un video de visualización de landmarks para un video de entrada.
Produce un MP4 lado a lado: video original (con overlay) | esqueleto puro sobre negro.

Uso:
  python visualize_landmarks.py --video <ruta> --output <salida.mp4>
  python visualize_landmarks.py --all-classes   # genera uno por clase
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ── Conexiones del esqueleto MediaPipe (33 joints) ─────────────────────────
SKELETON_EDGES = [
    # Cara
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),(9,10),
    # Hombros y torso
    (11,12),(11,23),(12,24),(23,24),
    # Brazo izquierdo
    (11,13),(13,15),(15,17),(15,19),(15,21),(17,19),
    # Brazo derecho
    (12,14),(14,16),(16,18),(16,20),(16,22),(18,20),
    # Pierna izquierda
    (23,25),(25,27),(27,29),(27,31),(29,31),
    # Pierna derecha
    (24,26),(26,28),(28,30),(28,32),(30,32),
]

# Colores por grupo anatómico (BGR)
EDGE_COLORS = {
    'face':   (200, 200, 200),
    'torso':  (255, 200,  50),
    'arm_l':  ( 50, 200, 255),
    'arm_r':  (255, 100,  50),
    'leg_l':  ( 50, 255, 150),
    'leg_r':  (150,  50, 255),
}
JOINT_COLOR = (255, 255, 255)
JOINT_RADIUS = 4

# Mapeo de arista → grupo
def _edge_group(u, v):
    if u <= 10 or v <= 10: return 'face'
    if {u,v} <= {11,12,23,24}: return 'torso'
    if u in {11,13,15,17,19,21} or v in {11,13,15,17,19,21}: return 'arm_l'
    if u in {12,14,16,18,20,22} or v in {12,14,16,18,20,22}: return 'arm_r'
    if u in {23,25,27,29,31} or v in {23,25,27,29,31}: return 'leg_l'
    return 'leg_r'


# ── MediaPipe detector ──────────────────────────────────────────────────────

MODEL_PATH = Path(__file__).parent.parent / "pose_landmarker_lite.task"

def make_detector():
    base_opts = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH))
    opts = mp_vision.PoseLandmarkerOptions(
        base_options=base_opts,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    return mp_vision.PoseLandmarker.create_from_options(opts)


def detect_frame(detector, frame_bgr):
    """Retorna lista de (x_px, y_px, visibility) o None."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_img)
    if not result.pose_landmarks:
        return None
    h, w = frame_bgr.shape[:2]
    lms = result.pose_landmarks[0]
    return [(int(lm.x * w), int(lm.y * h), lm.visibility) for lm in lms]


# ── Dibujo ──────────────────────────────────────────────────────────────────

def draw_skeleton(canvas, landmarks, alpha=1.0, scale=1.0):
    """Dibuja el esqueleto sobre canvas (modifica in-place)."""
    if landmarks is None:
        return
    h, w = canvas.shape[:2]

    for u, v in SKELETON_EDGES:
        x1, y1, vis1 = landmarks[u]
        x2, y2, vis2 = landmarks[v]
        if vis1 < 0.2 and vis2 < 0.2:
            continue
        color = EDGE_COLORS[_edge_group(u, v)]
        thickness = max(1, int(2 * scale))
        cv2.line(canvas,
                 (int(x1 * scale), int(y1 * scale)),
                 (int(x2 * scale), int(y2 * scale)),
                 color, thickness, cv2.LINE_AA)

    for x, y, vis in landmarks:
        if vis < 0.15:
            continue
        r = max(2, int(JOINT_RADIUS * scale))
        cv2.circle(canvas,
                   (int(x * scale), int(y * scale)),
                   r, JOINT_COLOR, -1, cv2.LINE_AA)


def make_skeleton_frame(landmarks, orig_h, orig_w, bg_color=(20, 20, 20)):
    """Crea un frame negro con solo el esqueleto."""
    canvas = np.full((orig_h, orig_w, 3), bg_color, dtype=np.uint8)
    draw_skeleton(canvas, landmarks)
    return canvas


def overlay_skeleton(frame_bgr, landmarks, alpha=0.85):
    """Superpone el esqueleto sobre el frame original."""
    overlay = frame_bgr.copy()
    draw_skeleton(overlay, landmarks)
    return cv2.addWeighted(overlay, alpha, frame_bgr, 1 - alpha, 0)


# ── Procesamiento de video ───────────────────────────────────────────────────

def process_video(video_path: str, output_path: str, detector,
                  label: str = "", max_frames: int = 0):
    """
    Genera un MP4 lado a lado:
      izquierda: video original con esqueleto superpuesto
      derecha:   esqueleto puro sobre fondo oscuro
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ERROR: no se pudo abrir {video_path}")
        return False

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames > 0:
        total = min(total, max_frames)

    out_w = width * 2        # side by side
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (out_w, height))

    detected = 0
    last_lm  = None

    for i in range(total):
        ret, frame = cap.read()
        if not ret:
            break

        lm = detect_frame(detector, frame)
        if lm is not None:
            last_lm = lm
            detected += 1
        else:
            lm = last_lm  # forward fill

        left  = overlay_skeleton(frame, lm) if lm else frame
        right = make_skeleton_frame(lm, height, width) if lm else \
                np.full((height, width, 3), 20, dtype=np.uint8)

        # Etiqueta
        font = cv2.FONT_HERSHEY_SIMPLEX
        if label:
            cv2.putText(left,  label,    (10, 30), font, 0.8, (0,255,200), 2, cv2.LINE_AA)
            cv2.putText(right, "skeleton", (10, 30), font, 0.8, (200,200,200), 1, cv2.LINE_AA)
        cv2.putText(right, f"{detected}/{i+1} det", (10, height-10),
                    font, 0.5, (150,150,150), 1, cv2.LINE_AA)

        combined = np.hstack([left, right])
        out.write(combined)

    cap.release()
    out.release()
    return detected > 0


# ── Main ────────────────────────────────────────────────────────────────────

def pick_video_per_class(metadata_path: str, seed: int = 42) -> list:
    """Selecciona el mejor video disponible por clase (con feature_path exitoso)."""
    with open(metadata_path) as f:
        meta = json.load(f)

    classes = meta['classes']
    per_class = {i: [] for i in range(len(classes))}

    for split in ('test', 'val', 'train'):
        for item in meta[split]:
            if item.get('feature_path'):
                per_class[item['label']].append(item)

    rng = random.Random(seed)
    result = []
    for label, items in per_class.items():
        if items:
            result.append(rng.choice(items))
    return result, classes


def main():
    parser = argparse.ArgumentParser(description="Visualiza landmarks de MediaPipe sobre video")
    parser.add_argument('--video',        help='Ruta a un video específico')
    parser.add_argument('--label',        default='', help='Etiqueta para mostrar')
    parser.add_argument('--output',       default='output.mp4', help='Archivo de salida')
    parser.add_argument('--all-classes',  action='store_true',
                        help='Genera una visualización por cada clase')
    parser.add_argument('--metadata',     default='../processed_data/metadata.json')
    parser.add_argument('--out-dir',      default='.', help='Directorio de salida (--all-classes)')
    parser.add_argument('--seed',         type=int, default=42)
    parser.add_argument('--max-frames',   type=int, default=0,
                        help='Limitar frames procesados (0 = todos)')
    args = parser.parse_args()

    detector = make_detector()

    if args.all_classes:
        items, classes = pick_video_per_class(args.metadata, seed=args.seed)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Generando {len(items)} visualizaciones en {out_dir}/\n")
        for item in items:
            label = classes[item['label']]
            safe  = label.replace(' ', '_').replace('/', '-')
            out_path = out_dir / f"{item['label']:02d}_{safe}.mp4"
            if out_path.exists():
                print(f"  [skip] {out_path.name} ya existe")
                continue
            print(f"  [{item['label']:02d}] {label} ...")
            ok = process_video(item['path'], str(out_path), detector,
                               label=label, max_frames=args.max_frames)
            print(f"       → {out_path.name}  ({'ok' if ok else 'sin detección'})")
    else:
        if not args.video:
            parser.error("Especificá --video <ruta> o usá --all-classes")
        process_video(args.video, args.output, detector,
                      label=args.label, max_frames=args.max_frames)
        print(f"→ {args.output}")

    detector.close()
    print("\n✓ Listo.")


if __name__ == '__main__':
    main()
