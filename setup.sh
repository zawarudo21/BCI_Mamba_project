#!/bin/bash
# Mamba-BCI Environment Setup Script
# This script sets up the conda environment with all dependencies for mamba-ssm

set -e  # Exit on error

echo "=============================================="
echo "Mamba-BCI Environment Setup"
echo "=============================================="

# Check for conda
if ! command -v conda &> /dev/null; then
    echo "ERROR: conda not found. Please install Miniconda or Anaconda first."
    exit 1
fi

# Check for NVIDIA GPU
if ! command -v nvidia-smi &> /dev/null; then
    echo "ERROR: nvidia-smi not found. NVIDIA GPU required for mamba-ssm."
    exit 1
fi

echo ""
echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo ""

# Environment name
ENV_NAME="${1:-mamba-bci}"

echo "Creating conda environment: $ENV_NAME"
echo "=============================================="

# Create environment
conda create -n $ENV_NAME python=3.10.14 -y

# Initialize conda for this script
eval "$(conda shell.bash hook)"
conda activate $ENV_NAME

echo ""
echo "Installing PyTorch 2.3.1 with CUDA 12.1..."
echo "=============================================="
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121

echo ""
echo "Installing CUDA toolkit for compilation..."
echo "=============================================="
conda install -c nvidia cuda-nvcc cuda-toolkit -y

echo ""
echo "Installing causal-conv1d..."
echo "=============================================="
pip install packaging ninja
# Use pre-built wheel for causal-conv1d to avoid CUDA compilation issues
pip install causal-conv1d==1.5.0.post8 --no-build-isolation

echo ""
echo "Installing mamba-ssm..."
echo "=============================================="
# Use pre-built wheel for mamba-ssm to avoid CUDA compilation issues
pip install mamba-ssm==2.2.4 --no-build-isolation

echo ""
echo "Installing remaining dependencies..."
echo "=============================================="
pip install omegaconf editdistance h5py scipy matplotlib pandas einops pyyaml tqdm huggingface-hub

echo ""
echo "=============================================="
echo "Verifying installation..."
echo "=============================================="

python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA device: {torch.cuda.get_device_name(0)}')

from mamba_ssm import Mamba
print('mamba-ssm: OK')

# Quick test
x = torch.randn(2, 64, 16).cuda()
model = Mamba(d_model=16, d_state=16, d_conv=4, expand=2).cuda()
y = model(x)
print(f'Forward pass test: {x.shape} -> {y.shape}')
print('')
print('SUCCESS: Environment setup complete!')
"

echo ""
echo "=============================================="
echo "Setup complete!"
echo ""
echo "To activate the environment, run:"
echo "  conda activate $ENV_NAME"
echo ""
echo "To download data, run:"
echo "  python download_data.py"
echo ""
echo "To verify full project, run:"
echo "  python verify_imports.py"
echo "=============================================="
