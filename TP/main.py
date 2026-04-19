"""
Pipeline completo: TFC-GCN para clasificación de ejercicios de gimnasio.

Uso:
  python main.py                              # pipeline completo con defaults
  python main.py --skip-prepare               # saltear si ya existe metadata.json
  python main.py --skip-extract               # saltear si ya existen .npy features
  python main.py --epochs 30 --batch-size 8   # parámetros de entrenamiento
  python main.py --device cpu                 # forzar CPU

Etapas:
  1. prepare  → raw_datasets/archive(1)/ → processed_data/metadata.json
  2. extract  → videos → processed_data/features/*.npy (pose features J,B,C)
  3. train    → model → results/best_model.pth
  4. evaluate → results/metrics.json + confusion_matrix.png + report.txt
"""
import argparse
import sys
import subprocess
from pathlib import Path


def run_step(script: str, extra_args: list = None, desc: str = ""):
    cmd = [sys.executable, script] + (extra_args or [])
    print(f"\n{'='*60}")
    print(f"  {desc}")
    print(f"  Ejecutando: {' '.join(cmd)}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    if result.returncode != 0:
        print(f"\n✗ Error en {script} (código {result.returncode})")
        sys.exit(result.returncode)
    print(f"  ✓ {desc} completado.")


def main():
    parser = argparse.ArgumentParser(description="Pipeline TFC-GCN Ejercicios")
    parser.add_argument('--skip-prepare', action='store_true',
                        help="Saltar etapa 1 (metadata ya existe)")
    parser.add_argument('--skip-extract', action='store_true',
                        help="Saltar etapa 2 (features .npy ya existen)")
    parser.add_argument('--skip-train',   action='store_true',
                        help="Saltar etapa 3 (modelo ya entrenado)")
    parser.add_argument('--metadata',     default='processed_data/metadata.json')
    parser.add_argument('--features',     default='processed_data/features')
    parser.add_argument('--output',       default='results')
    parser.add_argument('--epochs',       type=int,   default=50)
    parser.add_argument('--batch-size',   type=int,   default=16)
    parser.add_argument('--lr',           type=float, default=0.01)
    parser.add_argument('--device',       default='auto')
    args = parser.parse_args()

    base = Path(__file__).parent

    print("=" * 60)
    print("  CLASIFICACIÓN DE EJERCICIOS — TFC-GCN")
    print("  Wang & Deng, Sensors 2023 (adaptado con MediaPipe)")
    print("=" * 60)

    # ── Etapa 1: Preparar dataset ──────────────────────────────
    if not args.skip_prepare and not (base / args.metadata).exists():
        run_step('01_prepare_dataset.py', desc="Etapa 1: Preparación del dataset")
    elif (base / args.metadata).exists():
        print(f"\n[1/4] Saltando preparación — {args.metadata} ya existe.")
    else:
        print(f"\n[1/4] Saltando preparación (--skip-prepare).")

    # ── Etapa 2: Extraer poses ─────────────────────────────────
    features_dir = base / args.features
    if not args.skip_extract:
        run_step('02_extract_pose.py',
                 ['--metadata', args.metadata, '--output', args.features],
                 desc="Etapa 2: Extracción de poses (MediaPipe)")
    else:
        print(f"\n[2/4] Saltando extracción (--skip-extract).")

    # ── Etapa 3: Entrenar ──────────────────────────────────────
    checkpoint = base / args.output / 'best_model.pth'
    if not args.skip_train:
        run_step('04_train.py', [
            '--metadata',     args.metadata,
            '--output',       args.output,
            '--epochs',       str(args.epochs),
            '--batch-size',   str(args.batch_size),
            '--lr',           str(args.lr),
            '--device',       args.device,
        ], desc="Etapa 3: Entrenamiento TFC-GCN")
    else:
        print(f"\n[3/4] Saltando entrenamiento (--skip-train).")

    # ── Etapa 4: Evaluar ───────────────────────────────────────
    if not checkpoint.exists():
        print(f"\n✗ No se encontró el checkpoint en {checkpoint}")
        print("  Ejecutá el entrenamiento primero.")
        sys.exit(1)

    run_step('05_evaluate.py', [
        '--metadata',   args.metadata,
        '--checkpoint', str(checkpoint),
        '--output',     args.output,
        '--device',     args.device,
    ], desc="Etapa 4: Evaluación en test set")

    # ── Resumen final ──────────────────────────────────────────
    import json
    metrics_path = base / args.output / 'metrics.json'
    if metrics_path.exists():
        with open(metrics_path) as f:
            m = json.load(f)
        print("\n" + "=" * 60)
        print("  RESULTADOS FINALES")
        print("=" * 60)
        print(f"  Accuracy:  {m['accuracy']:.4f}  ({m['accuracy']*100:.2f}%)")
        print(f"  Precision: {m['precision']:.4f}")
        print(f"  Recall:    {m['recall']:.4f}")
        print(f"  F1-Score:  {m['f1']:.4f}")
        print(f"\n  Archivos generados en '{args.output}/':")
        for fname in ['best_model.pth', 'metrics.json', 'confusion_matrix.png',
                      'training_curves.png', 'report.txt', 'history.json']:
            p = base / args.output / fname
            if p.exists():
                print(f"    ✓ {fname}")
        print("=" * 60)
        print("\n✓ PIPELINE COMPLETADO")


if __name__ == '__main__':
    main()
