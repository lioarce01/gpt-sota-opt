"""
Main trainer for GPT model.

This module implements the training loop with support for:
- Mixed precision training (BF16/FP16)
- Gradient accumulation
- Gradient checkpointing
- Learning rate scheduling
- Checkpointing and resumption
- Logging and evaluation
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any
import os
from pathlib import Path

from utils.logging import Logger, AverageMeter, Timer, format_time
from utils.checkpoint import save_checkpoint, load_checkpoint, find_latest_checkpoint
from .optimizer import configure_optimizers, get_lr
from .scheduler import get_cosine_schedule_with_warmup


class Trainer:
    """
    Trainer for GPT model.
    
    Handles the complete training loop including optimization, evaluation,
    checkpointing, and logging.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader],
        config: Dict[str, Any],
        device: str = "cuda",
        resume_from: Optional[str] = None,
    ):
        """
        Initialize trainer.
        
        Args:
            model: GPT model to train
            train_dataloader: Training data loader
            val_dataloader: Validation data loader (optional)
            config: Training configuration dictionary
            device: Device to train on
            resume_from: Optional checkpoint path to resume from
        """
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.config = config
        self.device = device
        
        # Move model to device
        self.model.to(device)
        
        # Enable gradient checkpointing if specified
        if config.get('gradient_checkpointing', False):
            print("Enabling gradient checkpointing...")
            self.model.enable_gradient_checkpointing()
        
        # Configure optimizer
        self.optimizer = configure_optimizers(
            model=self.model,
            learning_rate=config['learning_rate'],
            weight_decay=config['weight_decay'],
            betas=(config.get('beta1', 0.9), config.get('beta2', 0.95)),
            device_type=device,
        )
        
        # Configure learning rate scheduler
        self.scheduler = get_cosine_schedule_with_warmup(
            optimizer=self.optimizer,
            num_warmup_steps=config['warmup_steps'],
            num_training_steps=config.get('lr_decay_steps', config['max_steps']),
            min_lr_ratio=config.get('min_lr', 3e-5) / config['learning_rate'],
        )
        
        # Mixed precision training
        self.use_amp = config.get('use_amp', True)
        self.amp_dtype = getattr(torch, config.get('amp_dtype', 'bfloat16'))
        self.scaler = torch.amp.GradScaler('cuda',enabled=(self.amp_dtype == torch.float16))
        
        # Training state
        self.current_step = 0
        self.best_val_loss = float('inf')
        
        # Gradient accumulation
        self.gradient_accumulation_steps = config.get('gradient_accumulation_steps', 1)
        
        # Logging
        self.logger = Logger(
            use_wandb=config.get('use_wandb', True),
            wandb_project=config.get('wandb_project', 'gpt-training'),
            wandb_run_name=config.get('wandb_run_name'),
            config={
                'model_config': config.get('model_config'),
                'training_config': config,
            },
        )
        
        # Directories
        self.output_dir = config.get('output_dir', 'output')
        self.checkpoint_dir = config.get('checkpoint_dir', 'checkpoints')
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Resume from checkpoint if specified
        if resume_from:
            self._resume_from_checkpoint(resume_from)
        elif resume_from is None:
            # Try to find latest checkpoint
            latest = find_latest_checkpoint(self.checkpoint_dir)
            if latest:
                print(f"Found existing checkpoint: {latest}")
                response = input("Resume from this checkpoint? (y/n): ")
                if response.lower() == 'y':
                    self._resume_from_checkpoint(latest)
    
    def _resume_from_checkpoint(self, checkpoint_path: str):
        """Resume training from checkpoint."""
        checkpoint_info = load_checkpoint(
            checkpoint_path,
            self.model,
            self.optimizer,
            self.scheduler,
            self.device,
        )
        
        self.current_step = checkpoint_info['step']
        self.best_val_loss = checkpoint_info.get('loss', float('inf'))
        
        print(f"Resumed from step {self.current_step}")
    
    def train(self):
        """Main training loop."""
        print("="*70)
        print("Starting training...")
        print("="*70)
        print(f"Device: {self.device}")
        print(f"Model parameters: {self.model.count_parameters():,}")
        print(f"Training steps: {self.config['max_steps']:,}")
        print(f"Batch size: {self.config['batch_size']}")
        print(f"Gradient accumulation: {self.gradient_accumulation_steps}")
        print(f"Effective batch size: {self.config['batch_size'] * self.gradient_accumulation_steps}")
        print(f"Mixed precision: {self.use_amp} ({self.amp_dtype})")
        print("="*70)
        print()
        
        self.model.train()
        
        # Metrics
        loss_meter = AverageMeter()
        timer = Timer()
        
        # Training loop
        train_iter = iter(self.train_dataloader)
        
        while self.current_step < self.config['max_steps']:
            # Get batch
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(self.train_dataloader)
                batch = next(train_iter)
            
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass with mixed precision
            with torch.cuda.amp.autocast(dtype=self.amp_dtype, enabled=self.use_amp):
                logits, loss = self.model(input_ids, labels=labels)
                loss = loss / self.gradient_accumulation_steps
            
            # Backward pass
            if self.use_amp and self.amp_dtype == torch.float16:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Update weights after gradient accumulation
            if (self.current_step + 1) % self.gradient_accumulation_steps == 0:
                # Gradient clipping
                if self.config.get('grad_clip', 0) > 0:
                    if self.use_amp and self.amp_dtype == torch.float16:
                        self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config['grad_clip'],
                    )
                
                # Optimizer step
                if self.use_amp and self.amp_dtype == torch.float16:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
            
            # Update metrics
            loss_meter.update(loss.item() * self.gradient_accumulation_steps)
            
            # Logging
            if (self.current_step + 1) % self.config.get('log_interval', 10) == 0:
                # Calculate tokens per second
                elapsed = timer.lap()
                tokens_per_batch = input_ids.numel()
                tokens_per_sec = tokens_per_batch / elapsed if elapsed > 0 else 0
                
                metrics = {
                    'train/loss': loss_meter.avg,
                    'train/lr': get_lr(self.optimizer),
                    'train/tokens_per_sec': tokens_per_sec,
                    'train/step': self.current_step + 1,
                }
                
                self.logger.log(metrics, step=self.current_step + 1)
                loss_meter.reset()
            
            # Evaluation
            if (self.current_step + 1) % self.config.get('eval_interval', 1000) == 0:
                val_loss = self.evaluate()
                self.model.train()
                
                # Save best model
                is_best = val_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss
                    # Save best model immediately
                    print(f"New best model! Validation loss: {val_loss:.4f}")
                    self._save_checkpoint(is_best=True)
                
                # Log validation metrics
                self.logger.log({
                    'val/loss': val_loss,
                    'val/perplexity': torch.exp(torch.tensor(val_loss)).item(),
                    'val/best_loss': self.best_val_loss,
                }, step=self.current_step + 1)
            
            # Note: Intermediate checkpoints disabled. Only best_model.pt and latest_model.pt are saved.
            # If (self.current_step + 1) % self.config.get('save_interval', 5000) == 0:
            #     self._save_checkpoint(is_best=False)
            
            self.current_step += 1
        
        # Final checkpoint
        print("\nTraining complete!")
        self._save_checkpoint(is_best=False)
        
        # Final evaluation
        if self.val_dataloader:
            final_val_loss = self.evaluate()
            print(f"Final validation loss: {final_val_loss:.4f}")
        
        self.logger.finish()
    
    @torch.no_grad()
    def evaluate(self) -> float:
        """
        Evaluate model on validation set.
        
        Returns:
            Average validation loss
        """
        if self.val_dataloader is None:
            return float('inf')
        
        print("\nEvaluating...")
        self.model.eval()
        
        loss_meter = AverageMeter()
        eval_steps = self.config.get('eval_steps', 100)
        
        val_iter = iter(self.val_dataloader)
        for _ in range(min(eval_steps, len(self.val_dataloader))):
            try:
                batch = next(val_iter)
            except StopIteration:
                break
            
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            with torch.cuda.amp.autocast(dtype=self.amp_dtype, enabled=self.use_amp):
                logits, loss = self.model(input_ids, labels=labels)
            
            loss_meter.update(loss.item())
        
        avg_loss = loss_meter.avg
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        
        print(f"Validation loss: {avg_loss:.4f}, Perplexity: {perplexity:.2f}")
        
        return avg_loss
    
    def _save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint."""
        config_dict = {
            'model_config': self.config.get('model_config'),
            'training_config': self.config,
        }
        
        save_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            step=self.current_step,
            loss=self.best_val_loss,
            config=config_dict,
            checkpoint_dir=self.checkpoint_dir,
            is_best=is_best,
        )


if __name__ == "__main__":
    print("Trainer module - use train.py to start training")

