#!/bin/bash
# setup.sh — one-shot setup for Aggie local training environment
# =============================================================
# Sets up Python venv, installs PyTorch with CUDA 12.4, installs
# all training dependencies. Optimized for Linux + dual RTX 4090.
#
# Usage:
#   bash setup.sh
#
# After this runs:
#   source .venv/bin/activate
#   cd training
#   python scripts/prepare_disease_data.py    # downloads PlantVillage
#   python scripts/train_disease.py --stage head --epochs 5
# =============================================================

set -e

echo ""
echo "================================================================"
echo "  Aggie · Local Training Environment Setup"
echo "================================================================"
echo ""

# Check Python version
PYTHON=python3
if ! command -v $PYTHON &> /dev/null; then
    echo "❌ Python 3 not found. Install Python 3.10+"
    exit 1
fi

PY_VERSION=$($PYTHON --version 2>&1 | awk '{print $2}')
echo "✓ Python: $PY_VERSION"

# Check NVIDIA driver
if command -v nvidia-smi &> /dev/null; then
    echo "✓ NVIDIA driver detected:"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -2 | sed 's/^/    /'
else
    echo "⚠️  nvidia-smi not found — training will be CPU-only (very slow)"
fi

# Create venv if missing
if [ ! -d ".venv" ]; then
    echo ""
    echo "[1/4] Creating virtual environment .venv/…"
    $PYTHON -m venv .venv
fi
source .venv/bin/activate
echo "✓ Activated $(which python)"

# Upgrade pip
echo ""
echo "[2/4] Upgrading pip…"
pip install -q --upgrade pip wheel setuptools

# Install PyTorch with CUDA 12.4
echo ""
echo "[3/4] Installing PyTorch with CUDA 12.4 support…"
echo "      (large download, ~3 GB)"
pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Verify CUDA
echo ""
echo "      Testing CUDA…"
python -c "
import torch
print(f'      torch={torch.__version__}, cuda={torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'      Devices: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'        [{i}] {torch.cuda.get_device_name(i)}')
"

# Install training requirements
echo ""
echo "[4/4] Installing training dependencies…"
pip install -q -r training/requirements.txt
pip install -q -r backend/requirements.txt

echo ""
echo "================================================================"
echo "  ✓ Setup complete!"
echo "================================================================"
echo ""
echo "Next steps:"
echo ""
echo "  1. Activate env in future shells:"
echo "       source .venv/bin/activate"
echo ""
echo "  2. Prepare disease dataset (downloads PlantVillage, ~700MB):"
echo "       cd training"
echo "       python scripts/prepare_disease_data.py"
echo ""
echo "  3. Train disease classifier (~20 min on RTX 4090):"
echo "       python scripts/train_disease.py --stage head --epochs 5"
echo "       python scripts/train_disease.py --stage finetune --epochs 15 \\"
echo "         --resume runs/disease_head_best.pt"
echo ""
echo "  4. Or use both 4090s:"
echo "       torchrun --nproc_per_node=2 scripts/train_disease.py --stage finetune"
echo ""
echo "  5. Once trained, copy ONNX to phone:"
echo "       mkdir -p ../models/disease-classifier"
echo "       cp runs/disease_finetune_best.onnx ../models/disease-classifier/disease.onnx"
echo "       cp runs/disease_finetune_best.json ../models/disease-classifier/disease.json"
echo ""
echo "  6. Run backend in another terminal:"
echo "       cd backend && uvicorn main:app --host 0.0.0.0 --port 8000 --reload"
echo ""
echo "  7. Open dashboard: http://localhost:8000/dashboard/"
echo "     Open phone:    http://YOUR-LAPTOP-IP:8000/phone/   (use ngrok for HTTPS)"
echo ""
