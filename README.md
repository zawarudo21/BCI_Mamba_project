# Mamba-BCI: Reproducible Brain-Computer Interface with Mamba

A self-contained, reproducible implementation of Mamba-based neural decoders for brain-to-text applications.

## Quick Start

```bash
# 1. Setup environment (one-time)
chmod +x setup.sh && ./setup.sh
conda activate mamba-bci

# 2. Download data (~12GB) - auto-skips if data exists
python download_data.py
# Or check data without downloading:
python download_data.py --check_only

# 3. Verify installation
python test_mamba_synthetic.py

# 4. Train a model
python train.py --config config.yaml --model mamba

# 5. Evaluate
python test_baseline.py --checkpoint output/checkpoint/best_checkpoint --model mamba --config config.yaml
```

---

## Hardware Requirements

### Verified Working Configuration
- **GPU**: NVIDIA A100-PCIE-40GB
- **CUDA Driver**: 570.86.10
- **CUDA Version**: 12.8 (runtime)
- **CPU**: AMD EPYC (64 cores)
- **RAM**: 32GB+ recommended

### Minimum Requirements
- **GPU**: NVIDIA GPU with Compute Capability >= 8.0 (Ampere or newer)
  - A100, A10, RTX 3090/4090, H100, etc.
- **CUDA**: 12.1+
- **VRAM**: 8GB minimum (16GB+ recommended)
- **Disk**: ~25GB free space

---

## Step 1: Environment Setup

### Option A: Automated Setup (Recommended)
```bash
# Run the setup script
chmod +x setup.sh
./setup.sh

# Activate environment
conda activate mamba-bci
```

### Option B: Manual Setup
```bash
# Create conda environment
conda create -n mamba-bci python=3.10.14 -y
conda activate mamba-bci

# Install PyTorch with CUDA 12.1
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121

# Install CUDA toolkit for compilation
conda install -c nvidia cuda-nvcc cuda-toolkit -y

# Install mamba-ssm dependencies
pip install packaging ninja
# Use pre-built wheels to avoid CUDA compilation issues
pip install causal-conv1d==1.5.0.post8 --no-build-isolation
pip install mamba-ssm==2.2.4 --no-build-isolation

# Install remaining dependencies
pip install omegaconf editdistance h5py scipy matplotlib pandas einops pyyaml tqdm huggingface-hub
```

### Verify Installation
```bash
python test_mamba_synthetic.py
```

Expected output: `ALL TESTS PASSED!`

---

## Step 2: Download Data

```bash
# Check if data already exists
python download_data.py --output_dir ./data --check_only

# Download data (skips if already complete)
python download_data.py --output_dir ./data

# Force re-download even if data exists
python download_data.py --output_dir ./data --force
```

The script automatically checks for existing data before downloading. It will:
- Skip download if all required files are present
- Only download missing files if data is incomplete
- Report which files are found and which are missing

This downloads from Dryad (~12GB total):
- `t15_copyTask_neuralData.zip` - Neural recording data (11GB)
- `t15_copyTask.pkl` - Task labels (58MB)
- `t15_personalUse.pkl` - Metadata (1MB)
- `t15_pretrained_rnn_baseline.zip` - Pretrained baselines (485MB)

**Expected data structure after download:**
```
data/
├── hdf5_data_final/    # 45 session directories
├── t15_copyTask.pkl    # Task labels
└── t15_personalUse.pkl # Metadata
```

---

## Step 3: Training

### Unified Training Script

```bash
python train.py --config config.yaml --model MODEL [OPTIONS]
```

**Arguments:**
| Argument | Description | Default |
|----------|-------------|---------|
| `--config` | Path to YAML config file | Required |
| `--model` | Model type: `mamba`, `mamba_bidirectional`, `mamba_init_state`, `gru` | `mamba` |
| `--output_dir` | Override output directory from config | From config |
| `--checkpoint` | Resume from checkpoint | None |
| `--gpu` | GPU device number | 0 |
| `--seed` | Random seed | From config |
| `--num_batches` | Override training batches | From config |
| `--batch_size` | Override batch size | From config |
| `--no_smoothing` | Disable Gaussian smoothing | False |

### Training Examples

```bash
# Train standard Mamba model
python train.py --config config.yaml --model mamba

# Train bidirectional Mamba
python train.py --config config.yaml --model mamba_bidirectional

# Train GRU baseline
python train.py --config config.yaml --model gru

# Train without Gaussian smoothing
python train.py --config config.yaml --model mamba --no_smoothing

# Train with custom settings
python train.py --config config.yaml --model mamba \
    --output_dir ./my_experiment \
    --num_batches 30000 \
    --batch_size 32
```

---

## Step 4: Evaluation

### Baseline Evaluation

```bash
python test_baseline.py --checkpoint CHECKPOINT --model MODEL [OPTIONS]
```

**Arguments:**
| Argument | Description | Default |
|----------|-------------|---------|
| `--checkpoint` | Path to model checkpoint | Required |
| `--model` | Model type | `mamba` |
| `--config` | Config file (auto-detected from checkpoint dir) | Auto |
| `--output` | Output JSON file | None |
| `--no_smoothing` | Disable Gaussian smoothing | False |
| `--batch_size` | Override batch size | From config |

**Example:**
```bash
python test_baseline.py \
    --checkpoint output/checkpoint/best_checkpoint \
    --model mamba \
    --config config.yaml \
    --output results/baseline_mamba.json
```

**Output metrics:**
- Phoneme Error Rate (PER)
- Latency (mean, std, p50, p95, p99)
- GPU memory usage
- Energy consumption

---

### Quantization Evaluation

```bash
python test_quantization.py --checkpoint CHECKPOINT --model MODEL [OPTIONS]
```

**Additional Arguments:**
| Argument | Description | Default |
|----------|-------------|---------|
| `--precisions` | Precision levels to test | `fp32 fp16 bf16` |

**Example:**
```bash
python test_quantization.py \
    --checkpoint output/checkpoint/best_checkpoint \
    --model mamba \
    --config config.yaml \
    --precisions fp32 fp16 bf16 \
    --output results/quantization_mamba.json
```

---

### Pruning Evaluation

```bash
python test_pruning.py --checkpoint CHECKPOINT --model MODEL [OPTIONS]
```

**Additional Arguments:**
| Argument | Description | Default |
|----------|-------------|---------|
| `--methods` | Pruning methods | `random l1_magnitude global_magnitude l2_structured` |
| `--amounts` | Pruning percentages | `0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9` |

**Example:**
```bash
python test_pruning.py \
    --checkpoint output/checkpoint/best_checkpoint \
    --model mamba \
    --config config.yaml \
    --methods l1_magnitude global_magnitude \
    --amounts 0.1 0.3 0.5 0.7 0.9 \
    --output results/pruning_mamba.json
```

**Available pruning methods:**
| Method | Description |
|--------|-------------|
| `random` | Random unstructured pruning |
| `l1_magnitude` | L1 magnitude-based unstructured pruning |
| `global_magnitude` | Global L1 unstructured pruning |
| `l2_structured` | L2 structured pruning |

---

## Supported Models

| Model | Command | Description |
|-------|---------|-------------|
| Mamba | `--model mamba` | Standard Mamba decoder |
| Mamba Bidirectional | `--model mamba_bidirectional` | Bidirectional Mamba |
| Mamba Init State | `--model mamba_init_state` | Mamba with learnable initial state |
| GRU | `--model gru` | GRU baseline |

---

## Project Structure

```
mamba-bci-reproducible/
├── README.md                   # This file
├── setup.sh                    # Environment setup script
├── download_data.py            # Data download script
├── config.yaml                 # Unified configuration file
│
├── train.py                    # Unified training script
├── test_baseline.py            # Baseline evaluation script
├── test_quantization.py        # Quantization evaluation script
├── test_pruning.py             # Pruning evaluation script
│
├── mamba_model.py              # MambaDecoder model
├── mamba_model_improved.py     # BidirectionalMambaDecoder, MambaDecoderWithInitState
├── rnn_model.py                # GRUDecoder model
├── dataset.py                  # Dataset utilities
├── data_augmentations.py       # Data augmentation functions
├── metrics_tracker.py          # Training metrics
│
├── test_mamba_synthetic.py     # Installation verification
├── verify_imports.py           # Import verification
│
└── data/                       # Downloaded data (after running download_data.py)
    ├── hdf5_data_final/        # Neural data (45 sessions)
    └── *.pkl                   # Labels and metadata
```

### Model Summary

| Model | File | Class | Description |
|-------|------|-------|-------------|
| Mamba | `mamba_model.py` | `MambaDecoder` | Standard Mamba-based decoder |
| Mamba Bidirectional | `mamba_model_improved.py` | `BidirectionalMambaDecoder` | Bidirectional for better context |
| Mamba Init State | `mamba_model_improved.py` | `MambaDecoderWithInitState` | Learnable initial state |
| GRU | `rnn_model.py` | `GRUDecoder` | GRU baseline |

---

## Verified Package Versions

| Package | Version |
|---------|---------|
| Python | 3.10.14 |
| PyTorch | 2.3.1+cu121 |
| mamba-ssm | 2.2.4 |
| causal-conv1d | 1.5.0.post8 |
| triton | 2.3.1 |

---

## Performance Reference

### Memory Usage (MambaDecoder, d_model=512, n_layers=4)

| Batch Size | Peak VRAM |
|------------|-----------|
| 1 | ~51 MB |
| 8 | ~91 MB |
| 32 | ~233 MB |

### Inference Speed
- Forward pass: ~35ms for batch_size=8, seq_len=200
- mamba-ssm is 2-3x faster than pure PyTorch implementations

---

## Troubleshooting

### "No module named 'torch'" during mamba-ssm build
```bash
pip install mamba-ssm==2.2.2 --no-build-isolation
```

### "nvcc not found"
```bash
conda install -c nvidia cuda-nvcc cuda-toolkit -y
```

### "No space left on device"
```bash
rm -rf ~/.cache/pip/*
conda clean --all -y
```

### CUDA version mismatch
```bash
python -c "import torch; print(torch.version.cuda)"  # Should be 12.1
nvcc --version  # Should be 12.x
```

---

## Complete Workflow Example

```bash
# 1. Setup (one-time)
./setup.sh
conda activate mamba-bci

# 2. Download data
python download_data.py

# 3. Verify installation
python test_mamba_synthetic.py

# 4. Train Mamba model
python train.py --config config.yaml --model mamba

# 5. Evaluate baseline performance
python test_baseline.py \
    --checkpoint output/checkpoint/best_checkpoint \
    --model mamba \
    --config config.yaml \
    --output results/baseline.json

# 6. Test quantization
python test_quantization.py \
    --checkpoint output/checkpoint/best_checkpoint \
    --model mamba \
    --config config.yaml \
    --output results/quantization.json

# 7. Test pruning
python test_pruning.py \
    --checkpoint output/checkpoint/best_checkpoint \
    --model mamba \
    --config config.yaml \
    --output results/pruning.json
```

---

*Verified on: NVIDIA A100-PCIE-40GB with CUDA 12.8*
