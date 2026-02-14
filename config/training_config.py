"""
Training configurations and hyperparameters.

This file contains configurations for training the GPT model with different
hardware setups and objectives.
"""

from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class TrainingConfig:
    """
    Configuration for training the GPT model.
    """
    # Data
    dataset_name: str = "OpenAssistant/oasst1"
    train_split: str = "train"
    val_split: str = "validation"
    num_workers: int = 4
    
    # Training
    batch_size: int = 8
    gradient_accumulation_steps: int = 16  # Effective batch size = batch_size * grad_accum
    max_steps: int = 100000
    eval_interval: int = 1000
    save_interval: int = 5000
    log_interval: int = 10
    
    # Optimization
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    
    # Learning rate schedule
    warmup_steps: int = 2000
    lr_decay_steps: Optional[int] = None  # None = use max_steps
    min_lr: float = 3e-5  # 10% of max lr
    
    # Mixed precision
    use_amp: bool = True  # Automatic Mixed Precision
    amp_dtype: str = "bfloat16"  # "bfloat16" or "float16"
    
    # Memory optimization
    gradient_checkpointing: bool = True
    
    # Regularization
    dropout: float = 0.0  # Model dropout (usually 0.0)
    
    # Paths
    output_dir: str = "output"
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    
    # Logging
    use_wandb: bool = True
    wandb_project: str = "modern-gpt"
    wandb_run_name: Optional[str] = None
    
    # Evaluation
    eval_steps: int = 100  # Number of eval batches
    
    # Generation samples during training
    sample_every: int = 1000
    sample_prompts: list = None
    
    # Misc
    seed: int = 42
    device: str = "cuda"
    compile_model: bool = False  # torch.compile (experimental)
    
    def __post_init__(self):
        if self.lr_decay_steps is None:
            self.lr_decay_steps = self.max_steps
        
        if self.sample_prompts is None:
            self.sample_prompts = [
                "Hello, how are you?",
                "What is the capital of France?",
                "Tell me a joke.",
            ]
    
    @property
    def effective_batch_size(self):
        """Calculate effective batch size."""
        return self.batch_size * self.gradient_accumulation_steps
    
    def to_dict(self):
        """Convert config to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, config_dict):
        """Create config from dictionary."""
        return cls(**config_dict)


# Pre-defined training configurations

# Quick test config (for debugging)
TEST_CONFIG = TrainingConfig(
    batch_size=2,
    gradient_accumulation_steps=2,
    max_steps=100,
    eval_interval=50,
    save_interval=50,
    log_interval=5,
    warmup_steps=10,
    use_wandb=False,
    gradient_checkpointing=False,
)

# Development config (fast iteration)
DEV_CONFIG = TrainingConfig(
    batch_size=4,
    gradient_accumulation_steps=8,
    max_steps=10000,
    eval_interval=500,
    save_interval=1000,
    log_interval=10,
    warmup_steps=500,
    use_wandb=True,
    gradient_checkpointing=True,
)

# Standard config for RTX 5070 12GB (recommended)
STANDARD_CONFIG = TrainingConfig(
    batch_size=8,
    gradient_accumulation_steps=16,  # Effective batch size: 128
    max_steps=100000,
    eval_interval=1000,
    save_interval=5000,
    log_interval=10,
    learning_rate=3e-4,
    warmup_steps=2000,
    use_amp=True,
    amp_dtype="bfloat16",
    gradient_checkpointing=True,
    use_wandb=True,
)

# High throughput config (maximize GPU usage)
HIGH_THROUGHPUT_CONFIG = TrainingConfig(
    batch_size=12,
    gradient_accumulation_steps=12,  # Effective batch size: 144
    max_steps=100000,
    eval_interval=1000,
    save_interval=5000,
    log_interval=10,
    learning_rate=3e-4,
    warmup_steps=2000,
    use_amp=True,
    amp_dtype="bfloat16",
    gradient_checkpointing=True,
    use_wandb=True,
)

# Long training config (for production models)
LONG_CONFIG = TrainingConfig(
    batch_size=8,
    gradient_accumulation_steps=32,  # Effective batch size: 256
    max_steps=500000,
    eval_interval=2000,
    save_interval=10000,
    log_interval=20,
    learning_rate=3e-4,
    warmup_steps=5000,
    use_amp=True,
    amp_dtype="bfloat16",
    gradient_checkpointing=True,
    use_wandb=True,
)

# Large model on 12GB VRAM (use with --model_config large)
# Small batch + high gradient accumulation to fit 350M params
LARGE_12GB_CONFIG = TrainingConfig(
    batch_size=2,
    gradient_accumulation_steps=32,  # Effective batch size: 64
    max_steps=100000,
    eval_interval=1000,
    save_interval=5000,
    log_interval=10,
    learning_rate=3e-4,
    warmup_steps=2000,
    use_amp=True,
    amp_dtype="bfloat16",
    gradient_checkpointing=True,
    use_wandb=True,
)

CONFIGS = {
    "test": TEST_CONFIG,
    "dev": DEV_CONFIG,
    "standard": STANDARD_CONFIG,
    "high_throughput": HIGH_THROUGHPUT_CONFIG,
    "long": LONG_CONFIG,
    "large_12gb": LARGE_12GB_CONFIG,
}


def get_training_config(name: str = "standard") -> TrainingConfig:
    """
    Get a pre-defined training configuration by name.
    
    Args:
        name: Name of the configuration
    
    Returns:
        TrainingConfig instance
    """
    if name not in CONFIGS:
        raise ValueError(
            f"Unknown config name: {name}. "
            f"Available configs: {list(CONFIGS.keys())}"
        )
    return CONFIGS[name]


def print_training_info(config: TrainingConfig):
    """
    Print information about a training configuration.
    
    Args:
        config: TrainingConfig instance
    """
    print("Training Configuration:")
    print("="*60)
    print(f"  Dataset: {config.dataset_name}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Gradient accumulation: {config.gradient_accumulation_steps}")
    print(f"  Effective batch size: {config.effective_batch_size}")
    print(f"  Max steps: {config.max_steps:,}")
    print(f"\n  Learning rate: {config.learning_rate}")
    print(f"  Warmup steps: {config.warmup_steps:,}")
    print(f"  Weight decay: {config.weight_decay}")
    print(f"  Gradient clipping: {config.grad_clip}")
    print(f"\n  Mixed precision: {config.use_amp} ({config.amp_dtype})")
    print(f"  Gradient checkpointing: {config.gradient_checkpointing}")
    print(f"\n  Evaluation interval: {config.eval_interval:,}")
    print(f"  Save interval: {config.save_interval:,}")
    print(f"  Log interval: {config.log_interval}")
    print(f"\n  Weights & Biases: {config.use_wandb}")
    if config.use_wandb:
        print(f"  Project: {config.wandb_project}")
    print("="*60)
    
    # Estimate training time
    # Rough estimate: ~2000-3000 tokens/sec on RTX 5070
    tokens_per_step = config.effective_batch_size * 2048  # Assuming max_seq_len=2048
    total_tokens = tokens_per_step * config.max_steps
    
    # Conservative estimate: 2000 tokens/sec
    time_seconds = total_tokens / 2000
    time_hours = time_seconds / 3600
    time_days = time_hours / 24
    
    print(f"\nEstimated Training:")
    print(f"  Total tokens: {total_tokens:,} ({total_tokens/1e9:.2f}B)")
    print(f"  Estimated time (RTX 5070): {time_hours:.1f} hours ({time_days:.1f} days)")
    print(f"  Tokens per step: {tokens_per_step:,}")


if __name__ == "__main__":
    # Print all available configs
    for name, config in CONFIGS.items():
        print(f"\n{'='*60}")
        print(f"{name.upper()} Training Config")
        print('='*60)
        print_training_info(config)
        print()

