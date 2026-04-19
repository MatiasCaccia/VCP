#!/usr/bin/env bash
# Crea el entorno virtual e instala todas las dependencias.
# Uso: bash setup_env.sh
set -e

VENV_DIR="$(dirname "$0")/venv"

echo "=== Creando entorno virtual en $VENV_DIR ==="
python3 -m venv "$VENV_DIR"

echo "=== Activando entorno ==="
source "$VENV_DIR/bin/activate"

echo "=== Actualizando pip ==="
pip install --upgrade pip

echo "=== Instalando PyTorch (CPU) ==="
# Para GPU con CUDA 12.1, reemplazar con:
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

echo "=== Instalando resto de dependencias ==="
pip install mediapipe opencv-python scikit-learn numpy matplotlib seaborn tqdm

echo ""
echo "✓ Entorno listo."
echo ""
echo "Para activar el entorno:"
echo "  source venv/bin/activate"
echo ""
echo "Para correr el pipeline completo:"
echo "  source venv/bin/activate && python main.py"
