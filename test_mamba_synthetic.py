#!/usr/bin/env python3
"""
Test script for verifying mamba-ssm installation and MambaDecoder with synthetic data.
This script creates synthetic neural data and runs a forward pass through the model.
"""

import torch
import torch.nn as nn
import numpy as np
import time
import sys
from pathlib import Path

# Get the directory where this script is located and add to path
SCRIPT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR))

def test_basic_mamba():
    """Test basic mamba-ssm import and forward pass."""
    print("=" * 60)
    print("Test 1: Basic mamba-ssm functionality")
    print("=" * 60)

    from mamba_ssm import Mamba

    # Configuration
    batch_size = 4
    seq_len = 128
    d_model = 64

    print(f"Creating Mamba layer: d_model={d_model}, d_state=16, d_conv=4, expand=2")
    model = Mamba(
        d_model=d_model,
        d_state=16,
        d_conv=4,
        expand=2
    ).cuda()

    # Create synthetic input
    x = torch.randn(batch_size, seq_len, d_model).cuda()

    # Forward pass
    with torch.no_grad():
        y = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"PASS: Basic Mamba forward pass successful")
    return True


def test_mamba_decoder():
    """Test the MambaDecoder model with synthetic neural data."""
    print("\n" + "=" * 60)
    print("Test 2: MambaDecoder with synthetic neural data")
    print("=" * 60)

    from mamba_model import MambaDecoder

    # Model configuration (typical BCI settings)
    neural_dim = 256      # Number of neural features (electrodes)
    d_model = 512         # Hidden dimension
    n_days = 5            # Number of recording sessions
    n_classes = 40        # Number of phoneme classes
    n_layers = 4          # Number of Mamba blocks

    print(f"\nModel configuration:")
    print(f"  neural_dim={neural_dim}, d_model={d_model}")
    print(f"  n_days={n_days}, n_classes={n_classes}, n_layers={n_layers}")

    # Create model
    model = MambaDecoder(
        neural_dim=neural_dim,
        d_model=d_model,
        n_days=n_days,
        n_classes=n_classes,
        n_layers=n_layers,
        d_state=16,
        d_conv=4,
        expand=2,
        input_dropout=0.1
    ).cuda()

    # Create synthetic batch
    batch_size = 8
    seq_len = 200  # ~2 seconds at 100Hz

    # Synthetic neural data (simulating electrode recordings)
    x = torch.randn(batch_size, seq_len, neural_dim).cuda()

    # Day indices (which recording session each sample comes from)
    day_idx = torch.randint(0, n_days, (batch_size,)).tolist()

    print(f"\nInput batch:")
    print(f"  x.shape: {x.shape} (batch, seq_len, neural_dim)")
    print(f"  day_idx: {day_idx}")

    # Forward pass
    model.eval()
    with torch.no_grad():
        start_time = time.time()
        logits = model(x, day_idx)
        elapsed = time.time() - start_time

    print(f"\nOutput:")
    print(f"  logits.shape: {logits.shape} (batch, seq_len, n_classes)")
    print(f"  Forward pass time: {elapsed*1000:.2f}ms")

    # Check output validity
    assert logits.shape == (batch_size, seq_len, n_classes), "Output shape mismatch!"
    assert not torch.isnan(logits).any(), "Output contains NaN!"

    print(f"\nPASS: MambaDecoder forward pass successful")
    return True


def test_training_step():
    """Test a single training step with synthetic data."""
    print("\n" + "=" * 60)
    print("Test 3: Training step with synthetic data")
    print("=" * 60)

    from mamba_model import MambaDecoder

    # Model configuration
    neural_dim = 256
    d_model = 512
    n_days = 5
    n_classes = 40
    n_layers = 4

    model = MambaDecoder(
        neural_dim=neural_dim,
        d_model=d_model,
        n_days=n_days,
        n_classes=n_classes,
        n_layers=n_layers,
    ).cuda()

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    # Synthetic batch
    batch_size = 8
    seq_len = 200
    x = torch.randn(batch_size, seq_len, neural_dim).cuda()
    day_idx = torch.randint(0, n_days, (batch_size,)).tolist()

    # Synthetic targets (random phoneme labels)
    targets = torch.randint(0, n_classes, (batch_size, seq_len)).cuda()

    # Training step
    model.train()
    optimizer.zero_grad()

    logits = model(x, day_idx)

    # Reshape for cross-entropy: (batch*seq_len, n_classes) vs (batch*seq_len,)
    loss = criterion(logits.view(-1, n_classes), targets.view(-1))

    loss.backward()
    optimizer.step()

    print(f"Loss: {loss.item():.4f}")
    print(f"PASS: Training step completed successfully")
    return True


def test_memory_usage():
    """Test GPU memory usage with different batch sizes."""
    print("\n" + "=" * 60)
    print("Test 4: GPU memory usage test")
    print("=" * 60)

    from mamba_model import MambaDecoder

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Model configuration
    neural_dim = 256
    d_model = 512
    n_days = 5
    n_classes = 40
    n_layers = 4

    model = MambaDecoder(
        neural_dim=neural_dim,
        d_model=d_model,
        n_days=n_days,
        n_classes=n_classes,
        n_layers=n_layers,
    ).cuda()

    # Test different batch sizes
    for batch_size in [1, 4, 8, 16, 32]:
        torch.cuda.reset_peak_memory_stats()

        seq_len = 200
        x = torch.randn(batch_size, seq_len, neural_dim).cuda()
        day_idx = [0] * batch_size

        with torch.no_grad():
            _ = model(x, day_idx)

        peak_memory = torch.cuda.max_memory_allocated() / 1024**2
        print(f"  Batch size {batch_size:2d}: Peak memory = {peak_memory:.1f} MB")

    print(f"\nPASS: Memory usage test completed")
    return True


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("Mamba-SSM Installation and Model Verification")
    print("=" * 60)

    # Check CUDA
    print(f"\nPyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version: {torch.version.cuda}")

    # Run tests
    tests = [
        ("Basic Mamba", test_basic_mamba),
        ("MambaDecoder", test_mamba_decoder),
        ("Training Step", test_training_step),
        ("Memory Usage", test_memory_usage),
    ]

    results = []
    for name, test_fn in tests:
        try:
            success = test_fn()
            results.append((name, "PASS" if success else "FAIL"))
        except Exception as e:
            print(f"\nFAIL: {name} - {str(e)}")
            results.append((name, f"FAIL: {str(e)}"))

    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    for name, result in results:
        status = "PASS" if result == "PASS" else "FAIL"
        print(f"  [{status}] {name}")

    all_passed = all(r[1] == "PASS" for r in results)
    print("\n" + ("ALL TESTS PASSED!" if all_passed else "SOME TESTS FAILED"))
    return all_passed


if __name__ == "__main__":
    main()
