"""
Main training script for GPT model.

Usage:
    python train.py --model_config medium --training_config standard
    python train.py --resume checkpoints/latest_model.pt
"""

import argparse
import torch
import random
import numpy as np

from model.transformer import GPTModel, GPTConfig
from config.model_config import get_model_config, CONFIGS as MODEL_CONFIGS
from config.training_config import get_training_config, CONFIGS as TRAINING_CONFIGS
from data.dataset import ConversationalDataset, get_dataloader
from data.tokenizer import get_tokenizer
from training.trainer import Trainer


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Train GPT model")
    
    # Model configuration
    parser.add_argument(
        "--model_config",
        type=str,
        default="medium",
        choices=list(MODEL_CONFIGS.keys()),
        help="Model configuration name"
    )
    
    # Training configuration
    parser.add_argument(
        "--training_config",
        type=str,
        default="standard",
        choices=list(TRAINING_CONFIGS.keys()),
        help="Training configuration name"
    )
    
    # Override options
    parser.add_argument("--batch_size", type=int, help="Override batch size")
    parser.add_argument("--learning_rate", type=float, help="Override learning rate")
    parser.add_argument("--max_steps", type=int, help="Override max training steps")
    parser.add_argument("--eval_interval", type=int, help="Override eval interval")
    
    # Data options
    parser.add_argument("--dataset", type=str, help="Override dataset name")
    parser.add_argument("--num_samples", type=int, help="Limit number of samples (for testing)")
    
    # Checkpointing
    parser.add_argument("--resume", type=str, help="Resume from checkpoint")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Checkpoint directory")
    
    # Device
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to train on"
    )
    
    # Misc
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no_wandb", action="store_true", help="Disable Weights & Biases logging")
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Get configurations
    model_config = get_model_config(args.model_config)
    training_config = get_training_config(args.training_config)
    
    # Apply overrides
    if args.batch_size:
        training_config.batch_size = args.batch_size
    if args.learning_rate:
        training_config.learning_rate = args.learning_rate
    if args.max_steps:
        training_config.max_steps = args.max_steps
    if args.eval_interval:
        training_config.eval_interval = args.eval_interval
    if args.dataset:
        training_config.dataset_name = args.dataset
    if args.no_wandb:
        training_config.use_wandb = False
    if args.checkpoint_dir:
        training_config.checkpoint_dir = args.checkpoint_dir
    
    training_config.device = args.device
    training_config.seed = args.seed
    
    # Print configurations
    print("="*70)
    print("GPT TRAINING")
    print("="*70)
    from config.model_config import print_model_info
    from config.training_config import print_training_info
    print_model_info(model_config)
    print()
    print_training_info(training_config)
    print()
    
    # Create model
    print("Creating model...")
    gpt_config = GPTConfig(
        vocab_size=model_config.vocab_size,
        max_seq_len=model_config.max_seq_len,
        dim=model_config.dim,
        n_layers=model_config.n_layers,
        n_heads=model_config.n_heads,
        n_kv_heads=model_config.n_kv_heads,
        hidden_dim=model_config.hidden_dim,
        dropout=model_config.dropout,
        bias=model_config.bias,
        rope_base=model_config.rope_base,
        norm_eps=model_config.norm_eps,
        tie_embeddings=model_config.tie_embeddings,
    )
    
    model = GPTModel(gpt_config)
    print(f"Model created with {model.count_parameters():,} parameters")
    
    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = get_tokenizer()
    
    # Load datasets
    print("\nLoading datasets...")
    train_dataset = ConversationalDataset(
        dataset_name=training_config.dataset_name,
        split=training_config.train_split,
        max_seq_len=model_config.max_seq_len,
        tokenizer=tokenizer,
        num_samples=args.num_samples,
    )
    
    # Create validation dataset (smaller split)
    val_dataset = ConversationalDataset(
        dataset_name=training_config.dataset_name,
        split=training_config.val_split if hasattr(training_config, 'val_split') else training_config.train_split,
        max_seq_len=model_config.max_seq_len,
        tokenizer=tokenizer,
        num_samples=min(args.num_samples // 10, 100) if args.num_samples else 500,
    )
    
    # Create dataloaders
    # Use num_workers=0 on Windows to avoid multiprocessing issues
    import platform
    num_workers = 0 if platform.system() == "Windows" else training_config.num_workers
    
    train_dataloader = get_dataloader(
        train_dataset,
        batch_size=training_config.batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    
    val_dataloader = get_dataloader(
        val_dataset,
        batch_size=training_config.batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    
    print(f"Training dataset: {len(train_dataset)} sequences")
    print(f"Validation dataset: {len(val_dataset)} sequences")
    
    # Create trainer
    print("\nInitializing trainer...")
    
    config_dict = {
        'model_config': model_config.to_dict(),
        'batch_size': training_config.batch_size,
        'gradient_accumulation_steps': training_config.gradient_accumulation_steps,
        'max_steps': training_config.max_steps,
        'learning_rate': training_config.learning_rate,
        'weight_decay': training_config.weight_decay,
        'beta1': training_config.beta1,
        'beta2': training_config.beta2,
        'grad_clip': training_config.grad_clip,
        'warmup_steps': training_config.warmup_steps,
        'lr_decay_steps': training_config.lr_decay_steps,
        'min_lr': training_config.min_lr,
        'use_amp': training_config.use_amp,
        'amp_dtype': training_config.amp_dtype,
        'gradient_checkpointing': training_config.gradient_checkpointing,
        'eval_interval': training_config.eval_interval,
        'save_interval': training_config.save_interval,
        'log_interval': training_config.log_interval,
        'eval_steps': training_config.eval_steps,
        'use_wandb': training_config.use_wandb,
        'wandb_project': training_config.wandb_project,
        'wandb_run_name': training_config.wandb_run_name,
        'output_dir': training_config.output_dir,
        'checkpoint_dir': training_config.checkpoint_dir,
    }
    
    trainer = Trainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config_dict,
        device=args.device,
        resume_from=args.resume,
    )
    
    # Start training
    print("\n" + "="*70)
    input("Press Enter to start training (Ctrl+C to cancel)...")
    print("="*70 + "\n")
    
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        print("Saving checkpoint...")
        trainer._save_checkpoint(is_best=False)
        print("Checkpoint saved!")
    
    print("\nDone!")


if __name__ == "__main__":
    main()

