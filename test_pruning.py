#!/usr/bin/env python3
"""
Pruning Evaluation Script for Mamba-BCI Models

Tests model performance at different pruning levels using various methods:
- Random pruning (unstructured)
- L1 magnitude pruning (unstructured)
- Global magnitude pruning (unstructured)
- L2 structured pruning

Usage:
    python test_pruning.py --checkpoint path/to/checkpoint --model mamba
    python test_pruning.py --checkpoint path/to/checkpoint --model gru
    python test_pruning.py --checkpoint path/to/checkpoint --model mamba --methods l1_magnitude global_magnitude
    python test_pruning.py --checkpoint path/to/checkpoint --model mamba --amounts 0.1 0.3 0.5 0.7 0.9
"""

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torch.nn.functional as F
import time
import os
import json
import argparse
import numpy as np
from pathlib import Path
from copy import deepcopy

import torchaudio.functional as audio_F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from dataset import BrainToTextDataset
from data_augmentations import gauss_smooth

# Model imports
from mamba_model import MambaDecoder
from mamba_model_improved import (
    MambaDecoderWithInitState,
    BidirectionalMambaDecoder,
)
from rnn_model import GRUDecoder

# Model registry
MODEL_REGISTRY = {
    'mamba': MambaDecoder,
    'mamba_bidirectional': BidirectionalMambaDecoder,
    'mamba_init_state': MambaDecoderWithInitState,
    'gru': GRUDecoder,
}

GPU_POWER_W = 250


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Pruning evaluation for Mamba-BCI models')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--model', type=str, default='mamba',
                        choices=list(MODEL_REGISTRY.keys()),
                        help='Model type')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config YAML')
    parser.add_argument('--output', type=str, default='pruning_results.json',
                        help='Output JSON file for results')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU device number')
    parser.add_argument('--no_smoothing', action='store_true',
                        help='Disable Gaussian smoothing')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Override batch size')
    parser.add_argument('--methods', nargs='+',
                        default=['random', 'l1_magnitude', 'global_magnitude', 'l2_structured'],
                        help='Pruning methods to test')
    parser.add_argument('--amounts', nargs='+', type=float,
                        default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                        help='Pruning amounts to test')
    parser.add_argument('--num_warmup', type=int, default=3,
                        help='Number of warmup iterations')
    parser.add_argument('--gpu_power', type=float, default=GPU_POWER_W,
                        help='GPU power in Watts')
    return parser.parse_args()


# ============================================================================
# Pruning Methods
# ============================================================================

def get_prunable_layers(model):
    """Get layers that can be pruned."""
    layers = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            layers.append((module, 'weight'))
    return layers


def apply_random_pruning(model, amount):
    """Apply random unstructured pruning."""
    layers = get_prunable_layers(model)
    for module, name in layers:
        prune.random_unstructured(module, name=name, amount=amount)
    return model


def apply_l1_pruning(model, amount):
    """Apply L1 magnitude unstructured pruning."""
    layers = get_prunable_layers(model)
    for module, name in layers:
        prune.l1_unstructured(module, name=name, amount=amount)
    return model


def apply_global_pruning(model, amount):
    """Apply global L1 unstructured pruning."""
    layers = get_prunable_layers(model)
    prune.global_unstructured(
        layers,
        pruning_method=prune.L1Unstructured,
        amount=amount,
    )
    return model


def apply_l2_structured_pruning(model, amount):
    """Apply L2 structured pruning."""
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            prune.ln_structured(module, name='weight', amount=amount, n=2, dim=0)
        elif isinstance(module, (nn.Conv1d, nn.Conv2d)):
            prune.ln_structured(module, name='weight', amount=amount, n=2, dim=0)
    return model


def remove_pruning(model):
    """Remove pruning reparametrization to make pruning permanent."""
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            try:
                prune.remove(module, 'weight')
            except ValueError:
                pass
    return model


def calculate_sparsity(model):
    """Calculate the overall sparsity of the model."""
    total_params = 0
    zero_params = 0

    for name, param in model.named_parameters():
        if 'weight' in name:
            total_params += param.numel()
            zero_params += (param == 0).sum().item()

    return zero_params / total_params if total_params > 0 else 0


PRUNING_METHODS = {
    'random': apply_random_pruning,
    'l1_magnitude': apply_l1_pruning,
    'global_magnitude': apply_global_pruning,
    'l2_structured': apply_l2_structured_pruning,
}


# ============================================================================
# Model Loading and Inference
# ============================================================================

def load_model(checkpoint_path, model_type, config, device):
    """Load model from checkpoint."""
    model_args = config['model']
    dataset_args = config['dataset']

    neural_dim = model_args.get('n_input_features', dataset_args.get('neural_dim', 512))
    n_classes = dataset_args.get('n_classes', 41)
    n_days = len(dataset_args.get('sessions', []))

    if model_type == 'gru':
        model = GRUDecoder(
            neural_dim=neural_dim,
            n_units=model_args.get('n_units', model_args.get('d_model', 768)),
            n_days=n_days,
            n_classes=n_classes,
            rnn_dropout=model_args.get('rnn_dropout', 0.0),
            input_dropout=model_args.get('input_dropout', 0.4),
            n_layers=model_args.get('n_layers', 5),
            patch_size=model_args.get('patch_size', 0),
            patch_stride=model_args.get('patch_stride', 0),
        )
    else:
        model_class = MODEL_REGISTRY[model_type]
        model = model_class(
            neural_dim=neural_dim,
            d_model=model_args.get('d_model', 768),
            n_days=n_days,
            n_classes=n_classes,
            n_layers=model_args.get('n_layers', 5),
            d_state=model_args.get('d_state', 16),
            d_conv=model_args.get('d_conv', 4),
            expand=model_args.get('expand', 2),
            input_dropout=model_args.get('input_dropout', 0.4),
            patch_size=model_args.get('patch_size', 0),
            patch_stride=model_args.get('patch_stride', 0),
        )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    return model


def load_validation_data(config, checkpoint_dir):
    """Load validation dataset."""
    import h5py
    dataset_args = config['dataset']
    data_dir = dataset_args['dataset_dir']
    sessions = dataset_args['sessions']

    split_path = Path(checkpoint_dir) / 'train_val_trials.json'
    if split_path.exists():
        with open(split_path, 'r') as f:
            split_data = json.load(f)
        val_trials = split_data['val']
        val_trials = {int(k): v for k, v in val_trials.items()}
    else:
        print(f"Warning: No split file found at {split_path}, creating new split")
        from dataset import train_test_split_indicies
        file_paths = []
        for session in sessions:
            session_dir = os.path.join(data_dir, session)
            train_file = os.path.join(session_dir, 'data_train.hdf5')
            if os.path.isfile(train_file):
                try:
                    with h5py.File(train_file, 'r') as f:
                        _ = len(list(f.keys()))
                    file_paths.append(train_file)
                except Exception:
                    continue
        _, val_trials = train_test_split_indicies(
            file_paths=file_paths,
            test_percentage=dataset_args.get('test_percentage', 0.1),
            seed=dataset_args.get('seed', 1),
        )

    batch_size = dataset_args.get('batch_size', 64)
    dataset = BrainToTextDataset(
        trial_indicies=val_trials,
        n_batches=1,
        split='test',
        batch_size=batch_size,
        days_per_batch=1,
        random_seed=dataset_args.get('seed', 1),
        feature_subset=dataset_args.get('feature_subset'),
    )

    return dataset


def transform_data(batch, transform_args, device, apply_smoothing=True):
    """Apply data transformations."""
    x = batch['input_features'].clone().to(device)

    if apply_smoothing and transform_args.get('smooth_data', True):
        kernel_size = transform_args.get('smooth_kernel_size', 100)
        kernel_std = transform_args.get('smooth_kernel_std', 2)
        x = gauss_smooth(x, device=device, smooth_kernel_std=kernel_std, smooth_kernel_size=kernel_size)

    return x


def run_inference(model, val_loader, device, transform_args, apply_smoothing, num_warmup, gpu_power):
    """Run inference and collect metrics."""
    model.eval()

    latencies = []
    total_edit_distance = 0
    total_seq_length = 0

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.empty_cache()

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            x = transform_data(batch, transform_args, device, apply_smoothing)
            targets = batch['seq_class_ids'].to(device)
            target_lengths = batch['phone_seq_lens'].to(device)
            day_idxs = batch['day_indicies'].tolist()

            # Warmup
            if batch_idx < num_warmup:
                _ = model(x, day_idxs)
                torch.cuda.synchronize()
                continue

            # Timed inference
            torch.cuda.synchronize()
            start_time = time.perf_counter()

            logits = model(x, day_idxs)

            torch.cuda.synchronize()
            end_time = time.perf_counter()

            latency_ms = (end_time - start_time) * 1000
            latencies.append(latency_ms)

            # Compute PER
            logits_f32 = logits.float()
            for i in range(x.shape[0]):
                pred = torch.argmax(logits_f32[i], dim=-1)
                pred_decoded = torch.unique_consecutive(pred)
                pred_decoded = pred_decoded[pred_decoded != 0]

                target_len = target_lengths[i].item()
                target_seq = targets[i, :target_len]

                edit_dist = audio_F.edit_distance(pred_decoded.tolist(), target_seq.tolist())
                total_edit_distance += edit_dist
                total_seq_length += target_len

    latencies = np.array(latencies)
    memory_allocated = torch.cuda.max_memory_allocated(device) / 1024**2
    memory_reserved = torch.cuda.max_memory_reserved(device) / 1024**2

    avg_latency_s = np.mean(latencies) / 1000
    energy_per_batch = gpu_power * avg_latency_s

    sparsity = calculate_sparsity(model)

    results = {
        'latency_mean_ms': float(np.mean(latencies)),
        'latency_std_ms': float(np.std(latencies)),
        'latency_min_ms': float(np.min(latencies)),
        'latency_max_ms': float(np.max(latencies)),
        'memory_allocated_mb': float(memory_allocated),
        'memory_reserved_mb': float(memory_reserved),
        'num_batches': len(latencies),
        'per': float(total_edit_distance / total_seq_length) if total_seq_length > 0 else 0,
        'energy_per_batch_j': float(energy_per_batch),
        'sparsity': float(sparsity),
    }

    return results


def main():
    """Main entry point."""
    args = parse_args()

    # Setup device
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
        print(f"Using GPU: {torch.cuda.get_device_name(device)}")

    # Load config
    checkpoint_dir = Path(args.checkpoint).parent
    config_path = args.config or (checkpoint_dir / 'args.yaml')

    if not Path(config_path).exists():
        print(f"Error: Config file not found at {config_path}")
        return

    config = OmegaConf.load(config_path)
    config = OmegaConf.to_container(config, resolve=True)

    # Load validation data
    dataset = load_validation_data(config, checkpoint_dir)
    batch_size = args.batch_size or config['dataset'].get('batch_size', 64)

    val_loader = DataLoader(
        dataset,
        batch_size=1,  # Dataset already returns batches
        shuffle=False,
        num_workers=config['dataset'].get('num_dataloader_workers', 4),
        pin_memory=True,
        collate_fn=lambda x: x[0],  # Unwrap single batch
    )

    print(f"Model: {args.model}")
    print(f"Validation batches: {len(dataset)}")
    print(f"Batch size: {batch_size}")
    print(f"Pruning methods: {args.methods}")
    print(f"Pruning amounts: {args.amounts}")

    transform_args = config['dataset'].get('data_transforms', {})
    apply_smoothing = not args.no_smoothing

    all_results = {
        'experiment': 'pruning',
        'model_type': args.model,
        'checkpoint': str(args.checkpoint),
        'smoothing': apply_smoothing,
        'gpu': torch.cuda.get_device_name(device) if torch.cuda.is_available() else 'cpu',
        'methods': args.methods,
        'amounts': args.amounts,
        'results': {}
    }

    # Run baseline (no pruning)
    print(f"\n{'='*60}")
    print("Running baseline (no pruning)")
    print('='*60)

    model = load_model(args.checkpoint, args.model, config, device)
    baseline_results = run_inference(
        model, val_loader, device, transform_args,
        apply_smoothing, args.num_warmup, args.gpu_power
    )
    all_results['baseline'] = baseline_results

    print(f"PER: {baseline_results['per']:.4f}")
    print(f"Latency (mean): {baseline_results['latency_mean_ms']:.2f} ms")
    print(f"Sparsity: {baseline_results['sparsity']:.4f}")

    del model
    torch.cuda.empty_cache()

    # Test each pruning method
    for method in args.methods:
        if method not in PRUNING_METHODS:
            print(f"Warning: Unknown pruning method '{method}', skipping")
            continue

        all_results['results'][method] = {}
        prune_fn = PRUNING_METHODS[method]

        print(f"\n{'='*60}")
        print(f"Testing pruning method: {method}")
        print('='*60)

        for amount in args.amounts:
            print(f"\n  Pruning amount: {amount*100:.0f}%")

            # Reload model for each test
            model = load_model(args.checkpoint, args.model, config, device)

            try:
                # Apply pruning
                model = prune_fn(model, amount)

                # Run inference
                results = run_inference(
                    model, val_loader, device, transform_args,
                    apply_smoothing, args.num_warmup, args.gpu_power
                )
                results['pruning_amount'] = amount

                all_results['results'][method][f'{int(amount*100)}%'] = results

                print(f"    PER: {results['per']:.4f}")
                print(f"    Latency: {results['latency_mean_ms']:.2f} ms")
                print(f"    Sparsity: {results['sparsity']:.4f}")

            except Exception as e:
                print(f"    Error: {e}")
                all_results['results'][method][f'{int(amount*100)}%'] = {'error': str(e)}

            # Cleanup
            del model
            torch.cuda.empty_cache()

    # Summary table
    print(f"\n{'='*60}")
    print("Summary (PER at different pruning levels)")
    print('='*60)

    # Header
    header = f"{'Method':<20}"
    for amount in args.amounts:
        header += f"{int(amount*100)}%{'':<8}"
    print(header)
    print('-' * len(header))

    # Rows
    for method in args.methods:
        if method in all_results['results']:
            row = f"{method:<20}"
            for amount in args.amounts:
                key = f'{int(amount*100)}%'
                if key in all_results['results'][method]:
                    result = all_results['results'][method][key]
                    if 'error' not in result:
                        row += f"{result['per']:<12.4f}"
                    else:
                        row += f"{'ERROR':<12}"
                else:
                    row += f"{'-':<12}"
            print(row)

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {args.output}")


if __name__ == '__main__':
    main()
