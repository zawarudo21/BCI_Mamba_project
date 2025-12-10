"""
Metrics Tracker for BCI Brain-to-Text Models
Tracks: WER, Inference Latency, Model Size, Energy per Inference
"""
import torch
import time
import os
import json
import numpy as np
from pathlib import Path


class MetricsTracker:
    """Track and log efficiency metrics for model comparison"""

    def __init__(self, model, output_dir, device='cuda'):
        self.model = model
        self.output_dir = Path(output_dir)
        self.device = device
        self.metrics = {
            'model_size_mb': 0,
            'model_parameters': 0,
            'trainable_parameters': 0,
            'inference_latency_ms': [],
            'gpu_memory_mb': [],
            'energy_estimate_j': [],
            'training_time_hours': 0,
            'validation_per': [],
            'validation_loss': [],
        }

        # Calculate model size
        self._calculate_model_size()

    def _calculate_model_size(self):
        """Calculate model size in MB and parameter count"""
        param_count = sum(p.numel() for p in self.model.parameters())
        trainable_count = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        # Calculate size in bytes (assuming float32 = 4 bytes)
        size_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())
        size_mb = size_bytes / (1024 ** 2)

        self.metrics['model_size_mb'] = size_mb
        self.metrics['model_parameters'] = param_count
        self.metrics['trainable_parameters'] = trainable_count

    def measure_inference_latency(self, sample_input, warmup_runs=10, measure_runs=100):
        """
        Measure inference latency in milliseconds

        Args:
            sample_input: (features, day_indices) tuple
            warmup_runs: number of warmup iterations
            measure_runs: number of measurement iterations
        """
        self.model.eval()
        features, day_idx = sample_input

        with torch.no_grad():
            # Warmup
            for _ in range(warmup_runs):
                _ = self.model(features, day_idx)

            # Synchronize for accurate timing
            if self.device == 'cuda':
                torch.cuda.synchronize()

            # Measure
            latencies = []
            for _ in range(measure_runs):
                start = time.perf_counter()
                _ = self.model(features, day_idx)

                if self.device == 'cuda':
                    torch.cuda.synchronize()

                end = time.perf_counter()
                latencies.append((end - start) * 1000)  # Convert to ms

        avg_latency = np.mean(latencies)
        std_latency = np.std(latencies)

        self.metrics['inference_latency_ms'].append({
            'mean': avg_latency,
            'std': std_latency,
            'min': np.min(latencies),
            'max': np.max(latencies)
        })

        return avg_latency, std_latency

    def measure_gpu_memory(self):
        """Measure current GPU memory usage in MB"""
        if self.device == 'cuda' and torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / (1024 ** 2)
            reserved = torch.cuda.memory_reserved() / (1024 ** 2)

            self.metrics['gpu_memory_mb'].append({
                'allocated': allocated,
                'reserved': reserved,
                'timestamp': time.time()
            })

            return allocated, reserved
        return 0, 0

    def estimate_energy(self, latency_ms, gpu_power_watts=300):
        """
        Estimate energy consumption per inference

        Args:
            latency_ms: inference latency in milliseconds
            gpu_power_watts: GPU power consumption (default: 300W for A100)

        Returns:
            energy in Joules
        """
        # Energy (J) = Power (W) × Time (s)
        energy_j = gpu_power_watts * (latency_ms / 1000)

        self.metrics['energy_estimate_j'].append({
            'energy_j': energy_j,
            'latency_ms': latency_ms,
            'power_w': gpu_power_watts
        })

        return energy_j

    def log_validation_metrics(self, per, loss):
        """Log validation PER and loss"""
        self.metrics['validation_per'].append(per)
        self.metrics['validation_loss'].append(loss)

    def set_training_time(self, hours):
        """Set total training time in hours"""
        self.metrics['training_time_hours'] = hours

    def save_metrics(self, filename='metrics.json'):
        """Save metrics to JSON file"""
        output_path = self.output_dir / filename
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Convert numpy types to Python types for JSON serialization
        metrics_serializable = self._make_serializable(self.metrics)

        with open(output_path, 'w') as f:
            json.dump(metrics_serializable, f, indent=2)

        print(f"Metrics saved to: {output_path}")

    def _make_serializable(self, obj):
        """Convert numpy types to Python types"""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj

    def print_summary(self):
        """Print a summary of all metrics"""
        print("\n" + "="*60)
        print("MODEL METRICS SUMMARY")
        print("="*60)
        print(f"Model Size: {self.metrics['model_size_mb']:.2f} MB")
        print(f"Total Parameters: {self.metrics['model_parameters']:,}")
        print(f"Trainable Parameters: {self.metrics['trainable_parameters']:,}")

        if self.metrics['inference_latency_ms']:
            latest_latency = self.metrics['inference_latency_ms'][-1]
            print(f"\nInference Latency: {latest_latency['mean']:.2f} ± {latest_latency['std']:.2f} ms")

        if self.metrics['energy_estimate_j']:
            latest_energy = self.metrics['energy_estimate_j'][-1]
            print(f"Energy per Inference: {latest_energy['energy_j']:.4f} J")

        if self.metrics['gpu_memory_mb']:
            latest_mem = self.metrics['gpu_memory_mb'][-1]
            print(f"\nGPU Memory: {latest_mem['allocated']:.2f} MB (allocated)")

        if self.metrics['validation_per']:
            best_per = min(self.metrics['validation_per'])
            print(f"\nBest Validation PER: {best_per:.4f}")

        if self.metrics['training_time_hours'] > 0:
            print(f"Training Time: {self.metrics['training_time_hours']:.2f} hours")

        print("="*60 + "\n")
