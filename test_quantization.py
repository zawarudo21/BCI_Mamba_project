#!/usr/bin/env python3
"""
Quantization Evaluation Script for Mamba-BCI Models

Tests model performance at different precision levels:
- FP32 (baseline)
- FP16 (half precision)
- BF16 (bfloat16)

Usage:
    python test_quantization.py --checkpoint path/to/checkpoint --model mamba
    python test_quantization.py --checkpoint path/to/checkpoint --model gru
    python test_quantization.py --checkpoint path/to/checkpoint --model mamba_bidirectional
    python test_quantization.py --checkpoint path/to/checkpoint --model mamba --precisions fp32 fp16
"""

import torch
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

# Precision options
PRECISION_MAP = {
    'fp32': torch.float32,
    'fp16': torch.float16,
    'bf16': torch.bfloat16,
}

GPU_POWER_W = 250


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Quantization evaluation for Mamba-BCI models')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--model', type=str, default='mamba',
                        choices=list(MODEL_REGISTRY.keys()),
                        help='Model type')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config YAML')
    parser.add_argument('--output', type=str, default='quantization_results.json',
                        help='Output JSON file for results')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU device number')
    parser.add_argument('--no_smoothing', action='store_true',
                        help='Disable Gaussian smoothing')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Override batch size')
    parser.add_argument('--precisions', nargs='+', default=['fp32', 'fp16', 'bf16'],
                        choices=list(PRECISION_MAP.keys()),
                        help='Precision levels to test')
    parser.add_argument('--num_warmup', type=int, default=3,
                        help='Number of warmup iterations')
    parser.add_argument('--gpu_power', type=float, default=GPU_POWER_W,
                        help='GPU power in Watts')
    return parser.parse_args()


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


def run_quantized_inference(model, val_loader, device, transform_args, apply_smoothing,
                            precision, num_warmup, gpu_power):
    """Run inference with specified precision."""
    dtype = PRECISION_MAP[precision]

    # Convert model to target precision
    if precision != 'fp32':
        model = model.to(dtype)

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

            # Convert input to target precision
            if precision != 'fp32':
                x = x.to(dtype)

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

            # Compute PER (always in fp32)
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

    # Convert model back to fp32
    if precision != 'fp32':
        model = model.float()

    latencies = np.array(latencies)
    memory_allocated = torch.cuda.max_memory_allocated(device) / 1024**2
    memory_reserved = torch.cuda.max_memory_reserved(device) / 1024**2

    avg_latency_s = np.mean(latencies) / 1000
    energy_per_batch = gpu_power * avg_latency_s

    results = {
        'precision': precision,
        'latency_mean_ms': float(np.mean(latencies)),
        'latency_std_ms': float(np.std(latencies)),
        'latency_min_ms': float(np.min(latencies)),
        'latency_max_ms': float(np.max(latencies)),
        'memory_allocated_mb': float(memory_allocated),
        'memory_reserved_mb': float(memory_reserved),
        'num_batches': len(latencies),
        'per': float(total_edit_distance / total_seq_length) if total_seq_length > 0 else 0,
        'energy_per_batch_j': float(energy_per_batch),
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
    print(f"Precisions to test: {args.precisions}")

    transform_args = config['dataset'].get('data_transforms', {})
    apply_smoothing = not args.no_smoothing

    all_results = {
        'experiment': 'quantization',
        'model_type': args.model,
        'checkpoint': str(args.checkpoint),
        'smoothing': apply_smoothing,
        'gpu': torch.cuda.get_device_name(device) if torch.cuda.is_available() else 'cpu',
        'results': {}
    }

    for precision in args.precisions:
        print(f"\n{'='*60}")
        print(f"Testing precision: {precision}")
        print('='*60)

        # Reload model for each precision to ensure clean state
        model = load_model(args.checkpoint, args.model, config, device)

        try:
            results = run_quantized_inference(
                model, val_loader, device, transform_args,
                apply_smoothing, precision, args.num_warmup, args.gpu_power
            )

            all_results['results'][precision] = results

            print(f"PER: {results['per']:.4f}")
            print(f"Latency (mean): {results['latency_mean_ms']:.2f} ms")
            print(f"Memory (allocated): {results['memory_allocated_mb']:.1f} MB")
            print(f"Energy per batch: {results['energy_per_batch_j']:.4f} J")

        except Exception as e:
            print(f"Error testing {precision}: {e}")
            all_results['results'][precision] = {'error': str(e)}

        # Cleanup
        del model
        torch.cuda.empty_cache()

    # Summary table
    print(f"\n{'='*60}")
    print("Summary")
    print('='*60)
    print(f"{'Precision':<10} {'PER':<10} {'Latency (ms)':<15} {'Memory (MB)':<15}")
    print('-'*50)

    for precision, results in all_results['results'].items():
        if 'error' not in results:
            print(f"{precision:<10} {results['per']:<10.4f} {results['latency_mean_ms']:<15.2f} {results['memory_allocated_mb']:<15.1f}")

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {args.output}")


if __name__ == '__main__':
    main()
