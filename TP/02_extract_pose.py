"""
Etapa 2: Extracción de pose con MediaPipe PoseLandmarker (Tasks API, v0.10+).
Por cada video genera un tensor (9, T, V) con las tres features del paper TFC-GCN:
  - J (channels 0-2): posición relativa al centro (midpoint caderas)
  - B (channels 3-5): vector de hueso (joint − parent)
  - C (channels 6-8): desplazamiento relativo entre frames t-1 y t+1

Ref: Wang & Deng, Sensors 2023 — Eqs. (3), (4), (5)
"""
import json, urllib.request
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

NUM_JOINTS = 33
T_FRAMES = 32  # default; usar --t-frames 48 para mayor resolución temporal
# Nota: los videos del dataset tienen ~37 frames (1.48s @ 25fps).
# T=32: ratio ~1:1.16 — sin repetición excesiva de frames (muestreo casi 1:1).
# T=48: ratio ~1:0.77 — mayor resolución temporal para los TFC Blocks.
#        Con stride=2 en capas 3 y 4: 48→24→12 (vs 32→16→8 con T=32).

MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "pose_landmarker/pose_landmarker_lite/float16/latest/"
              "pose_landmarker_lite.task")
MODEL_PATH = Path(__file__).parent / "pose_landmarker_lite.task"

# Árbol del esqueleto MediaPipe (índice = joint, valor = parent)
JOINT_PARENTS = [
    0,  1,  2,  3,   # 0-3  nose, left eye inner/eye/outer
    0,  4,  5,       # 4-6  right eye inner/eye/outer
    3,  6,           # 7-8  left/right ear
    0,  0,           # 9-10 mouth corners
    0,  0,           # 11-12 left/right shoulder
    11, 12, 13, 14,  # 13-16 elbows & wrists
    15, 16, 15, 16, 15, 16,  # 17-22 finger tips
    11, 12, 23, 24,  # 23-26 hips & knees
    25, 26, 27, 28, 27, 28,  # 27-32 ankles, heels, foot indices
]
PARENTS = np.array(JOINT_PARENTS)


# ── modelo ────────────────────────────────────────────────────────────────────

def ensure_model():
    if not MODEL_PATH.exists():
        print(f"Descargando modelo MediaPipe ({MODEL_URL})...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"  ✓ Guardado en {MODEL_PATH}")


def make_detector():
    ensure_model()
    base_opts = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH))
    opts = mp_vision.PoseLandmarkerOptions(
        base_options=base_opts,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp_vision.PoseLandmarker.create_from_options(opts)


# ── video helpers ─────────────────────────────────────────────────────────────

def sample_frames_uniform(cap: cv2.VideoCapture, n: int) -> list:
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = 300
    indices = np.linspace(0, max(total - 1, 0), n, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
        else:
            frames.append(frames[-1] if frames
                          else np.zeros((360, 640, 3), np.uint8))
    return frames


def detect_landmarks(detector, frame: np.ndarray):
    """Retorna np.ndarray (33, 3) o None si no detecta."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_img)
    if not result.pose_landmarks:
        return None
    lms = result.pose_landmarks[0]
    return np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)


# ── feature computation ───────────────────────────────────────────────────────

def fill_missing(raw: list) -> np.ndarray:
    """Forward + backward fill para frames sin detección. Retorna (T, V, 3)."""
    T = len(raw)
    skeleton = np.zeros((T, NUM_JOINTS, 3), np.float32)
    last = next((r for r in raw if r is not None), None)
    if last is None:
        return skeleton
    for t in range(T):
        if raw[t] is not None:
            last = raw[t]
        skeleton[t] = last
    first = next(r for r in raw if r is not None)
    for t in range(T):
        if np.all(skeleton[t] == 0):
            skeleton[t] = first
    return skeleton


def compute_joint_features(skeleton: np.ndarray) -> np.ndarray:
    """J: posición relativa al midpoint cadera (Eq.3). (T,V,3)→(T,V,3)"""
    center = (skeleton[:, 23:24, :] + skeleton[:, 24:25, :]) / 2.0
    return skeleton - center


def compute_bone_features(skeleton: np.ndarray) -> np.ndarray:
    """B: vector de hueso joint−parent (Eq.5 l_i). (T,V,3)→(T,V,3)"""
    return skeleton - skeleton[:, PARENTS, :]


def compute_relative_displacement(skeleton: np.ndarray) -> np.ndarray:
    """C: d_t = x[t-1,i] − x[t+1,center] (Eq.4). (T,V,3)→(T,V,3)"""
    T = skeleton.shape[0]
    center = (skeleton[:, 23, :] + skeleton[:, 24, :]) / 2.0       # (T,3)
    sp = np.concatenate([skeleton[:1], skeleton, skeleton[-1:]])    # (T+2,V,3)
    cp = np.concatenate([center[:1],  center,  center[-1:]])        # (T+2,3)
    disp = np.zeros_like(skeleton)
    for t in range(T):
        disp[t] = sp[t] - cp[t + 2, np.newaxis, :]
    return disp


def process_video(video_path: str, detector,
                  t_frames: int = T_FRAMES) -> np.ndarray | None:
    """
    Extrae features (9, T, V) de un video.
    Channels: J(0-2) | B(3-5) | C(6-8)

    Args:
        t_frames: número de frames a muestrear por video (default: T_FRAMES=32).
                  Usar 48 para mayor resolución temporal.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    frames = sample_frames_uniform(cap, t_frames)
    cap.release()

    raw = [detect_landmarks(detector, f) for f in frames]
    detected = sum(1 for r in raw if r is not None)
    if detected < t_frames * 0.5:
        return None

    skeleton = fill_missing(raw)
    J = compute_joint_features(skeleton)
    B = compute_bone_features(skeleton)
    C = compute_relative_displacement(skeleton)

    feat = np.concatenate([J, B, C], axis=-1)       # (T, V, 9)
    return feat.transpose(2, 0, 1).astype(np.float32)  # (9, T, V)


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Extrae poses MediaPipe y calcula features J/B/C.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Extracción estándar T=32 (default, sobreescribe metadata.json):
  python 02_extract_pose.py --metadata processed_data/metadata_clean.json

  # Extracción T=48 en directorio separado, sin sobreescribir:
  python 02_extract_pose.py \\
      --metadata processed_data/metadata_clean.json \\
      --t-frames 48 \\
      --output processed_data/features_t48 \\
      --output-metadata processed_data/metadata_clean_t48.json

  # Luego entrenar con T=48:
  python 06_train_v4.py --metadata processed_data/metadata_clean_t48.json \\
                        --output results_v4_t48
""")
    parser.add_argument('--metadata', default='processed_data/metadata.json',
                        help='JSON de metadata de entrada (default: processed_data/metadata.json)')
    parser.add_argument('--output', default=None,
                        help='Directorio de salida para tensores .npy '
                             '(default: processed_data/features para T=32, '
                             'processed_data/features_t<N> para T≠32)')
    parser.add_argument('--output-metadata', default=None,
                        help='Ruta del JSON de metadata de salida con feature_path actualizados '
                             '(default: sobreescribe --metadata)')
    parser.add_argument('--t-frames', type=int, default=T_FRAMES,
                        help=f'Frames a muestrear por video (default: {T_FRAMES}). '
                             'Usar 48 para mayor resolución temporal sin re-extraer features T=32.')
    args = parser.parse_args()

    t_frames = args.t_frames

    # Directorio de salida: por defecto separado cuando T ≠ 32 para no sobreescribir
    if args.output:
        feat_dir = Path(args.output)
    elif t_frames == 32:
        feat_dir = Path('processed_data/features')
    else:
        feat_dir = Path(f'processed_data/features_t{t_frames}')

    # Metadata de salida: por defecto sobreescribe la entrada
    out_meta_path = Path(args.output_metadata) if args.output_metadata else Path(args.metadata)

    print(f"Extracción de poses — T={t_frames} frames")
    print(f"  Input metadata:  {args.metadata}")
    print(f"  Output features: {feat_dir}/")
    print(f"  Output metadata: {out_meta_path}")
    if t_frames != 32 and out_meta_path == Path(args.metadata):
        print("  ADVERTENCIA: T≠32 pero --output-metadata no especificado. "
              "Se sobreescribirá el metadata original. "
              "Usar --output-metadata para preservar el T=32 original.")

    with open(args.metadata) as f:
        metadata = json.load(f)

    feat_dir.mkdir(parents=True, exist_ok=True)

    detector = make_detector()
    failed = []

    for split_name in ('train', 'val', 'test'):
        items = metadata[split_name]
        print(f"\nProcesando '{split_name}' ({len(items)} videos)...")
        for item in tqdm(items, desc=split_name):
            vid_stem  = Path(item['path']).stem
            out_name  = f"{item['label']:02d}_{vid_stem}.npy"
            out_path  = feat_dir / out_name

            if out_path.exists():
                item['feature_path'] = str(out_path)
                continue

            features = process_video(item['path'], detector, t_frames)
            if features is None:
                failed.append(item['path'])
                item['feature_path'] = None
                continue

            np.save(str(out_path), features)
            item['feature_path'] = str(out_path)

    detector.close()

    with open(out_meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    total = sum(len(metadata[s]) for s in ('train', 'val', 'test'))
    print(f"\n✓ Extracción completa (T={t_frames}). OK: {total-len(failed)}/{total} | "
          f"Fallos: {len(failed)}")
    if failed:
        print(f"  Primeros fallos: {failed[:3]}")
    print(f"\nMetadata guardada en: {out_meta_path}")


if __name__ == '__main__':
    main()
