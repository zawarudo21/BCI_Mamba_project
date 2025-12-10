#!/usr/bin/env python3
"""
Unified Training Script for Mamba-BCI Models

Supports training:
- MambaDecoder (standard)
- BidirectionalMambaDecoder
- MambaDecoderWithInitState
- GRUDecoder (baseline)

Usage:
    python train.py --config config.yaml --model mamba
    python train.py --config config.yaml --model mamba_bidirectional
    python train.py --config config.yaml --model gru
    python train.py --config config.yaml --model mamba --output_dir ./my_output
"""

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR
import torch.nn.functional as F
import random
import time
import os
import numpy as np
import math
import pathlib
import logging
import sys
import json
import argparse

from dataset import BrainToTextDataset, train_test_split_indicies
from data_augmentations import gauss_smooth

import torchaudio.functional as audio_F
from omegaconf import OmegaConf

torch.set_float32_matmul_precision('high')
torch.backends.cudnn.deterministic = True

# Model imports
from mamba_model import MambaDecoder
from mamba_model_improved import (
    MambaDecoderWithInitState,
    BidirectionalMambaDecoder,
)
from rnn_model import GRUDecoder
from metrics_tracker import MetricsTracker

# Model registry
MODEL_REGISTRY = {
    'mamba': MambaDecoder,
    'mamba_bidirectional': BidirectionalMambaDecoder,
    'mamba_init_state': MambaDecoderWithInitState,
    'gru': GRUDecoder,
}


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train Mamba-BCI models')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to config YAML file')
    parser.add_argument('--model', type=str, default='mamba',
                        choices=list(MODEL_REGISTRY.keys()),
                        help='Model type to train')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Override output directory from config')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU device number')
    parser.add_argument('--seed', type=int, default=None,
                        help='Override random seed')
    parser.add_argument('--num_batches', type=int, default=None,
                        help='Override number of training batches')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Override batch size')
    parser.add_argument('--no_smoothing', action='store_true',
                        help='Disable Gaussian smoothing on input data')
    return parser.parse_args()


class UnifiedTrainer:
    """Unified trainer for all Mamba-BCI models."""

    def __init__(self, args, model_type):
        self.args = args
        self.model_type = model_type
        self.logger = None
        self.device = None
        self.model = None
        self.optimizer = None
        self.learning_rate_scheduler = None
        self.ctc_loss = None

        self.best_val_PER = torch.inf
        self.best_val_loss = torch.inf

        self.train_dataset = None
        self.val_dataset = None
        self.train_loader = None
        self.val_loader = None

        self.transform_args = self.args['dataset']['data_transforms']
        self.metrics_tracker = None

        # Setup
        self._setup_directories()
        self._setup_logging()
        self._setup_device()
        self._setup_seed()
        self._setup_model()
        self._setup_data()
        self._setup_optimizer()
        self._setup_loss()
        self._setup_metrics()

    def _setup_directories(self):
        """Create output and checkpoint directories."""
        if self.args['mode'] == 'train':
            os.makedirs(self.args['output_dir'], exist_ok=True)
        if self.args.get('save_best_checkpoint') or self.args.get('save_final_model'):
            os.makedirs(self.args['checkpoint_dir'], exist_ok=True)

    def _setup_logging(self):
        """Setup logging to file and stdout."""
        self.logger = logging.getLogger(__name__)
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
        self.logger.setLevel(logging.INFO)
        formatter = logging.Formatter(fmt='%(asctime)s: %(message)s')

        if self.args['mode'] == 'train':
            fh = logging.FileHandler(str(pathlib.Path(self.args['output_dir'], 'training_log')))
            fh.setFormatter(formatter)
            self.logger.addHandler(fh)

        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(formatter)
        self.logger.addHandler(sh)

        self.logger.info(f"Model type: {self.model_type}")
        self.logger.info(f"Output directory: {self.args['output_dir']}")

    def _setup_device(self):
        """Configure GPU device."""
        if torch.cuda.is_available():
            gpu_num = self.args.get('gpu_number', 0)
            try:
                gpu_num = int(gpu_num)
            except ValueError:
                gpu_num = 0

            max_gpu = torch.cuda.device_count() - 1
            if gpu_num > max_gpu:
                gpu_num = 0

            self.device = torch.device(f"cuda:{gpu_num}")
            torch.cuda.set_device(self.device)
            self.logger.info(f"Using GPU: {torch.cuda.get_device_name(self.device)}")
        else:
            self.device = torch.device("cpu")
            self.logger.warning("CUDA not available, using CPU")

    def _setup_seed(self):
        """Set random seeds for reproducibility."""
        seed = self.args.get('seed', 42)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.logger.info(f"Random seed: {seed}")

    def _setup_model(self):
        """Initialize the model based on model_type."""
        model_args = self.args['model']
        dataset_args = self.args['dataset']

        neural_dim = model_args.get('n_input_features', dataset_args.get('neural_dim', 512))
        n_classes = dataset_args.get('n_classes', 41)
        n_days = len(dataset_args.get('sessions', []))

        self.logger.info(f"Initializing {self.model_type} model...")

        if self.model_type == 'gru':
            self.model = GRUDecoder(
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
            # Mamba-based models
            model_class = MODEL_REGISTRY[self.model_type]
            self.model = model_class(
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

        self.model = self.model.to(self.device)

        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(f"Total parameters: {total_params:,}")
        self.logger.info(f"Trainable parameters: {trainable_params:,}")

        # Load checkpoint if specified
        if self.args.get('init_from_checkpoint') and self.args.get('init_checkpoint_path'):
            self._load_checkpoint(self.args['init_checkpoint_path'])

    def _load_checkpoint(self, checkpoint_path):
        """Load model from checkpoint."""
        self.logger.info(f"Loading checkpoint from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.logger.info("Checkpoint loaded successfully")

    def _setup_data(self):
        """Setup training and validation datasets."""
        dataset_args = self.args['dataset']

        # Get train/val split
        split_path = pathlib.Path(self.args['output_dir'], 'train_val_trials.json')

        if self.args.get('use_existing_split') and self.args.get('existing_split_path'):
            existing_path = self.args['existing_split_path']
            if os.path.exists(existing_path):
                with open(existing_path, 'r') as f:
                    split_data = json.load(f)
                train_trials = split_data['train']
                val_trials = split_data['val']
                self.logger.info(f"Loaded existing split from {existing_path}")
            else:
                train_trials, val_trials = self._create_split(dataset_args)
        else:
            train_trials, val_trials = self._create_split(dataset_args)

        # Save split
        with open(split_path, 'w') as f:
            json.dump({'train': train_trials, 'val': val_trials}, f)

        # Create datasets
        n_training_batches = self.args.get('num_training_batches', 60000)
        batch_size = dataset_args.get('batch_size', 64)
        days_per_batch = dataset_args.get('days_per_batch', 4)
        must_include_days = dataset_args.get('must_include_days')
        feature_subset = dataset_args.get('feature_subset')

        self.train_dataset = BrainToTextDataset(
            trial_indicies=train_trials,
            n_batches=n_training_batches,
            split='train',
            batch_size=batch_size,
            days_per_batch=days_per_batch,
            random_seed=dataset_args.get('seed', 1),
            must_include_days=must_include_days,
            feature_subset=feature_subset,
        )

        self.val_dataset = BrainToTextDataset(
            trial_indicies=val_trials,
            n_batches=1,  # Will be recalculated in __init__ for test split
            split='test',
            batch_size=batch_size,
            days_per_batch=1,
            random_seed=dataset_args.get('seed', 1),
            feature_subset=feature_subset,
        )

        # Create dataloaders - batch_size=1 because BrainToTextDataset already returns batches
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=1,
            shuffle=dataset_args.get('loader_shuffle', False),
            num_workers=dataset_args.get('num_dataloader_workers', 4),
            pin_memory=True,
            collate_fn=lambda x: x[0],  # Unwrap the single batch
        )

        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=dataset_args.get('num_dataloader_workers', 4),
            pin_memory=True,
            collate_fn=lambda x: x[0],  # Unwrap the single batch
        )

        self.logger.info(f"Training batches: {len(self.train_dataset)}")
        self.logger.info(f"Validation batches: {len(self.val_dataset)}")

    def _create_split(self, dataset_args):
        """Create train/val split."""
        import h5py
        # Build file paths from dataset_dir and sessions
        data_dir = dataset_args['dataset_dir']
        sessions = dataset_args['sessions']
        file_paths = []
        skipped = []
        for session in sessions:
            # Look for data_train.hdf5 file in session directory
            session_dir = os.path.join(data_dir, session)
            train_file = os.path.join(session_dir, 'data_train.hdf5')
            if os.path.isfile(train_file):
                # Verify the file is valid before adding
                try:
                    with h5py.File(train_file, 'r') as f:
                        _ = len(list(f.keys()))
                    file_paths.append(train_file)
                except Exception as e:
                    self.logger.warning(f"Skipping corrupted file {train_file}: {e}")
                    skipped.append(session)
            else:
                # Fallback: look for any hdf5 file
                if os.path.isdir(session_dir):
                    for fname in os.listdir(session_dir):
                        if fname.endswith('.hdf5') or fname.endswith('.h5'):
                            fpath = os.path.join(session_dir, fname)
                            try:
                                with h5py.File(fpath, 'r') as f:
                                    _ = len(list(f.keys()))
                                file_paths.append(fpath)
                            except Exception as e:
                                self.logger.warning(f"Skipping corrupted file {fpath}: {e}")
                                skipped.append(session)
                            break

        self.logger.info(f"Found {len(file_paths)} valid data files from {len(sessions)} sessions")
        if skipped:
            self.logger.warning(f"Skipped {len(skipped)} corrupted sessions: {skipped}")

        train_trials, val_trials = train_test_split_indicies(
            file_paths=file_paths,
            test_percentage=dataset_args.get('test_percentage', 0.1),
            seed=dataset_args.get('seed', 1),
            bad_trials_dict=dataset_args.get('bad_trials_dict'),
        )
        return train_trials, val_trials

    def _setup_optimizer(self):
        """Setup optimizer and learning rate scheduler."""
        # Separate parameters for day layers and main model
        day_params = []
        main_params = []

        for name, param in self.model.named_parameters():
            if 'day_' in name:
                day_params.append(param)
            else:
                main_params.append(param)

        self.optimizer = torch.optim.AdamW([
            {'params': main_params, 'lr': self.args.get('lr_max', 0.005),
             'weight_decay': self.args.get('weight_decay', 0.001)},
            {'params': day_params, 'lr': self.args.get('lr_max_day', 0.005),
             'weight_decay': self.args.get('weight_decay_day', 0.0)},
        ], betas=(self.args.get('beta0', 0.9), self.args.get('beta1', 0.999)),
           eps=self.args.get('epsilon', 0.1))

        # Cosine LR scheduler
        self.learning_rate_scheduler = self._create_cosine_scheduler()

    def _create_cosine_scheduler(self):
        """Create cosine learning rate scheduler with warmup."""
        warmup_steps = self.args.get('lr_warmup_steps', 1000)
        decay_steps = self.args.get('lr_decay_steps', 60000)
        lr_max = self.args.get('lr_max', 0.005)
        lr_min = self.args.get('lr_min', 0.0001)

        def lr_lambda(step):
            if step < warmup_steps:
                return step / warmup_steps
            elif step < decay_steps:
                progress = (step - warmup_steps) / (decay_steps - warmup_steps)
                return lr_min / lr_max + (1 - lr_min / lr_max) * 0.5 * (1 + math.cos(math.pi * progress))
            else:
                return lr_min / lr_max

        return LambdaLR(self.optimizer, lr_lambda)

    def _setup_loss(self):
        """Setup CTC loss function."""
        self.ctc_loss = torch.nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)

    def _setup_metrics(self):
        """Setup metrics tracker."""
        self.metrics_tracker = MetricsTracker(
            model=self.model,
            output_dir=self.args['output_dir'],
            device=self.device
        )

    def transform_data(self, batch):
        """Apply data augmentations to batch."""
        x = batch['input_features'].clone().to(self.device)

        # Gaussian smoothing
        if self.transform_args.get('smooth_data', True):
            kernel_size = self.transform_args.get('smooth_kernel_size', 100)
            kernel_std = self.transform_args.get('smooth_kernel_std', 2)
            x = gauss_smooth(x, device=self.device, smooth_kernel_std=kernel_std, smooth_kernel_size=kernel_size)

        # White noise
        if self.transform_args.get('white_noise_std', 0) > 0:
            noise = torch.randn_like(x) * self.transform_args['white_noise_std']
            x = x + noise

        # Constant offset
        if self.transform_args.get('constant_offset_std', 0) > 0:
            offset = torch.randn(x.shape[0], 1, x.shape[2]) * self.transform_args['constant_offset_std']
            x = x + offset.to(x.device)

        return x

    def train(self):
        """Main training loop."""
        self.logger.info("Starting training...")

        num_batches = self.args.get('num_training_batches', 60000)
        batches_per_log = self.args.get('batches_per_train_log', 200)
        batches_per_val = self.args.get('batches_per_val_step', 2000)

        use_amp = self.args.get('use_amp', True)
        scaler = torch.cuda.amp.GradScaler() if use_amp else None

        self.model.train()
        train_iter = iter(self.train_loader)
        running_loss = 0.0
        batch_count = 0
        val_loss = None
        val_per = None
        best_per = float('inf')

        for batch_idx in range(1, num_batches + 1):
            # Get next batch (cycle through data)
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(self.train_loader)
                batch = next(train_iter)

            # Transform data (already moves to device internally)
            x = self.transform_data(batch)
            targets = batch['seq_class_ids'].to(self.device)
            target_lengths = batch['phone_seq_lens'].to(self.device)
            day_idxs = batch['day_indicies'].tolist()

            # Forward pass
            self.optimizer.zero_grad()

            if use_amp:
                with torch.cuda.amp.autocast():
                    logits = self.model(x, day_idxs)
                    log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
                    input_lengths = torch.full((x.shape[0],), logits.shape[1], dtype=torch.long, device=self.device)
                    loss = self.ctc_loss(log_probs, targets, input_lengths, target_lengths)

                scaler.scale(loss).backward()
                scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.get('grad_norm_clip_value', 10))
                scaler.step(self.optimizer)
                scaler.update()
            else:
                logits = self.model(x, day_idxs)
                log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
                input_lengths = torch.full((x.shape[0],), logits.shape[1], dtype=torch.long, device=self.device)
                loss = self.ctc_loss(log_probs, targets, input_lengths, target_lengths)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.get('grad_norm_clip_value', 10))
                self.optimizer.step()

            self.learning_rate_scheduler.step()

            running_loss += loss.item()
            batch_count += 1

            # Logging
            if batch_idx % batches_per_log == 0:
                avg_loss = running_loss / batch_count
                lr = self.optimizer.param_groups[0]['lr']
                self.logger.info(f"Batch {batch_idx}/{num_batches} | Loss: {avg_loss:.4f} | LR: {lr:.6f}")
                running_loss = 0.0
                batch_count = 0

            # Validation
            if batch_idx % batches_per_val == 0:
                val_loss, val_per = self.validation()
                self.logger.info(f"Validation | Loss: {val_loss:.4f} | PER: {val_per:.4f}")

                # Save best checkpoint
                if self.args.get('save_best_checkpoint') and val_per < self.best_val_PER:
                    self.best_val_PER = val_per
                    self._save_checkpoint(
                        pathlib.Path(self.args['checkpoint_dir'], 'best_checkpoint'),
                        batch_idx, val_loss, val_per
                    )
                    self.logger.info(f"New best PER: {val_per:.4f}")

                self.model.train()

        # Save final model
        if self.args.get('save_final_model'):
            # Run final validation if not already done
            if val_loss is None:
                val_loss, val_per = self.validation()
            self._save_checkpoint(
                pathlib.Path(self.args['checkpoint_dir'], 'final_checkpoint'),
                num_batches, val_loss, val_per
            )
            self.logger.info("Saved final model")

        self.logger.info("Training complete!")

    def validation(self):
        """Run validation and compute metrics."""
        self.model.eval()
        total_loss = 0.0
        total_edit_distance = 0
        total_seq_length = 0
        num_batches = 0

        with torch.no_grad():
            for batch in self.val_loader:
                x = self.transform_data(batch)
                targets = batch['seq_class_ids'].to(self.device)
                target_lengths = batch['phone_seq_lens'].to(self.device)
                day_idxs = batch['day_indicies'].tolist()

                logits = self.model(x, day_idxs)
                log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
                input_lengths = torch.full((x.shape[0],), logits.shape[1], dtype=torch.long, device=self.device)

                loss = self.ctc_loss(log_probs, targets, input_lengths, target_lengths)
                total_loss += loss.item()
                num_batches += 1

                # Compute PER (Phoneme Error Rate)
                for i in range(x.shape[0]):
                    pred = torch.argmax(logits[i], dim=-1)
                    # Remove consecutive duplicates and blanks
                    pred_decoded = torch.unique_consecutive(pred)
                    pred_decoded = pred_decoded[pred_decoded != 0]  # Remove blanks

                    target_len = target_lengths[i].item()
                    target_seq = targets[i, :target_len]

                    edit_dist = audio_F.edit_distance(pred_decoded.tolist(), target_seq.tolist())
                    total_edit_distance += edit_dist
                    total_seq_length += target_len

        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        per = total_edit_distance / total_seq_length if total_seq_length > 0 else 0

        return avg_loss, per

    def _save_checkpoint(self, path, batch_idx, val_loss, val_per):
        """Save model checkpoint."""
        torch.save({
            'batch_idx': batch_idx,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'val_per': val_per,
            'model_type': self.model_type,
        }, path)

        # Save args
        args_path = pathlib.Path(self.args['checkpoint_dir'], 'args.yaml')
        OmegaConf.save(self.args, args_path)


def main():
    """Main entry point."""
    args = parse_args()

    # Load config
    config = OmegaConf.load(args.config)
    config = OmegaConf.to_container(config, resolve=True)

    # Apply command line overrides
    if args.output_dir:
        config['output_dir'] = args.output_dir
        config['checkpoint_dir'] = os.path.join(args.output_dir, 'checkpoint')

    if args.checkpoint:
        config['init_from_checkpoint'] = True
        config['init_checkpoint_path'] = args.checkpoint

    if args.gpu is not None:
        config['gpu_number'] = args.gpu

    if args.seed is not None:
        config['seed'] = args.seed

    if args.num_batches is not None:
        config['num_training_batches'] = args.num_batches

    if args.batch_size is not None:
        config['dataset']['batch_size'] = args.batch_size

    if args.no_smoothing:
        config['dataset']['data_transforms']['smooth_data'] = False

    config['mode'] = 'train'

    # Create trainer and run
    trainer = UnifiedTrainer(config, args.model)
    trainer.train()


if __name__ == '__main__':
    main()
