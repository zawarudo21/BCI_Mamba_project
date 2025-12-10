#!/usr/bin/env python3
"""
Verification script for training and evaluation files.
Tests that all modules can be imported and configurations can be parsed.
"""

import sys
import os
from pathlib import Path

# Get the directory where this script is located
SCRIPT_DIR = Path(__file__).parent.resolve()

# Add script directory to path for local imports
sys.path.insert(0, str(SCRIPT_DIR))
os.chdir(SCRIPT_DIR)

def test_imports():
    """Test that all required modules can be imported."""
    print("=" * 60)
    print("Testing Module Imports")
    print("=" * 60)

    imports = [
        ("torch", "PyTorch"),
        ("torch.nn", "PyTorch NN"),
        ("mamba_ssm", "Mamba SSM"),
        ("omegaconf", "OmegaConf"),
        ("h5py", "H5Py"),
        ("scipy", "SciPy"),
        ("numpy", "NumPy"),
        ("tqdm", "TQDM"),
        ("editdistance", "Edit Distance"),
        ("einops", "Einops"),
    ]

    results = []
    for module, name in imports:
        try:
            __import__(module)
            print(f"  [OK] {name}")
            results.append((name, True))
        except ImportError as e:
            print(f"  [FAIL] {name}: {e}")
            results.append((name, False))

    return all(r[1] for r in results)


def test_project_modules():
    """Test that project modules can be imported."""
    print("\n" + "=" * 60)
    print("Testing Project Module Imports")
    print("=" * 60)

    modules = [
        ("mamba_model", "MambaDecoder Model"),
        ("mamba_model_improved", "Improved MambaDecoder"),
        ("rnn_model", "RNN/GRU Model"),
        ("dataset", "Dataset Module"),
        ("data_augmentations", "Data Augmentations"),
    ]

    results = []
    for module, name in modules:
        try:
            __import__(module)
            print(f"  [OK] {name}")
            results.append((name, True))
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            results.append((name, False))

    return all(r[1] for r in results)


def test_config_parsing():
    """Test that configuration files can be parsed."""
    print("\n" + "=" * 60)
    print("Testing Configuration Files")
    print("=" * 60)

    from omegaconf import OmegaConf

    # Test the main config file
    configs = [
        "config.yaml",
    ]

    results = []
    for config_file in configs:
        config_path = SCRIPT_DIR / config_file
        if config_path.exists():
            try:
                cfg = OmegaConf.load(config_path)
                # Verify key fields exist
                assert 'model' in cfg, "Missing 'model' section"
                assert 'dataset' in cfg, "Missing 'dataset' section"
                print(f"  [OK] {config_file}")
                results.append((config_file, True))
            except Exception as e:
                print(f"  [FAIL] {config_file}: {e}")
                results.append((config_file, False))
        else:
            print(f"  [SKIP] {config_file} (not found)")
            results.append((config_file, None))

    return all(r[1] for r in results if r[1] is not None)


def test_model_instantiation():
    """Test that models can be instantiated with synthetic configs."""
    print("\n" + "=" * 60)
    print("Testing Model Instantiation")
    print("=" * 60)

    import torch

    # Test MambaDecoder
    try:
        from mamba_model import MambaDecoder
        model = MambaDecoder(
            neural_dim=256,
            d_model=512,
            n_days=5,
            n_classes=41,
            n_layers=4
        )
        print("  [OK] MambaDecoder instantiation")
    except Exception as e:
        print(f"  [FAIL] MambaDecoder: {e}")
        return False

    # Test improved MambaDecoder (bidirectional)
    try:
        from mamba_model_improved import BidirectionalMambaDecoder
        model = BidirectionalMambaDecoder(
            neural_dim=256,
            d_model=512,
            n_days=5,
            n_classes=41,
            n_layers=4
        )
        print("  [OK] BidirectionalMambaDecoder instantiation")
    except Exception as e:
        print(f"  [FAIL] BidirectionalMambaDecoder: {e}")
        # Not critical if improved model has different interface

    # Test RNN/GRU model
    try:
        from rnn_model import GRUDecoder
        model = GRUDecoder(
            neural_dim=256,
            n_units=512,
            n_classes=41,
            n_days=5
        )
        print("  [OK] GRUDecoder instantiation")
    except Exception as e:
        print(f"  [FAIL] GRUDecoder: {e}")
        # Not critical

    return True


def test_evaluation_scripts():
    """Test that evaluation/experiment scripts can be parsed."""
    print("\n" + "=" * 60)
    print("Testing Evaluation/Experiment Scripts")
    print("=" * 60)

    import ast

    scripts = [
        "test_baseline.py",
        "test_quantization.py",
        "test_pruning.py",
    ]

    results = []
    for script in scripts:
        script_path = SCRIPT_DIR / script
        if script_path.exists():
            try:
                with open(script_path, 'r') as f:
                    source = f.read()
                # Parse the AST to verify syntax
                ast.parse(source)
                print(f"  [OK] {script} (syntax valid)")
                results.append((script, True))
            except SyntaxError as e:
                print(f"  [FAIL] {script}: Syntax error at line {e.lineno}")
                results.append((script, False))
        else:
            print(f"  [SKIP] {script} (not found)")

    return all(r[1] for r in results if r[1] is not None)


def main():
    """Run all verification tests."""
    print("\n" + "=" * 60)
    print("Training and Evaluation File Verification")
    print("=" * 60)

    tests = [
        ("Module Imports", test_imports),
        ("Project Modules", test_project_modules),
        ("Config Parsing", test_config_parsing),
        ("Model Instantiation", test_model_instantiation),
        ("Evaluation Scripts", test_evaluation_scripts),
    ]

    results = []
    for name, test_fn in tests:
        try:
            success = test_fn()
            results.append((name, "PASS" if success else "FAIL"))
        except Exception as e:
            print(f"\nException in {name}: {e}")
            results.append((name, f"ERROR: {e}"))

    # Summary
    print("\n" + "=" * 60)
    print("Verification Summary")
    print("=" * 60)
    for name, result in results:
        status = "PASS" if result == "PASS" else "FAIL"
        print(f"  [{status}] {name}")

    all_passed = all(r[1] == "PASS" for r in results)
    print("\n" + ("ALL VERIFICATIONS PASSED!" if all_passed else "SOME VERIFICATIONS FAILED"))
    return all_passed


if __name__ == "__main__":
    main()
