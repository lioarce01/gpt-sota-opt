"""
Learning rate scheduler for GPT training.

This module implements a cosine learning rate schedule with linear warmup,
as commonly used in modern LLM training.
"""

import math
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def get_cosine_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.1,
    num_cycles: float = 0.5,
) -> LambdaLR:
    """
    Create a learning rate scheduler with linear warmup and cosine decay.
    
    The learning rate schedule:
    1. Linear warmup from 0 to max_lr over num_warmup_steps
    2. Cosine decay from max_lr to min_lr over remaining steps
    
    Args:
        optimizer: Optimizer to schedule
        num_warmup_steps: Number of warmup steps
        num_training_steps: Total number of training steps
        min_lr_ratio: Minimum learning rate as ratio of max lr (default: 0.1)
        num_cycles: Number of cosine cycles (default: 0.5 for standard cosine)
    
    Returns:
        LambdaLR scheduler
    """
    
    def lr_lambda(current_step: int) -> float:
        """
        Calculate learning rate multiplier for current step.
        
        Args:
            current_step: Current training step
        
        Returns:
            Learning rate multiplier (0 to 1)
        """
        # Linear warmup
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        
        # Cosine decay
        progress = float(current_step - num_warmup_steps) / \
                  float(max(1, num_training_steps - num_warmup_steps))
        
        # Clamp progress to [0, 1]
        progress = max(0.0, min(1.0, progress))
        
        # Cosine annealing
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * num_cycles * progress))
        
        # Scale between min_lr_ratio and 1.0
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay
    
    return LambdaLR(optimizer, lr_lambda)


def get_constant_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
) -> LambdaLR:
    """
    Create a learning rate scheduler with linear warmup and constant rate.
    
    Args:
        optimizer: Optimizer to schedule
        num_warmup_steps: Number of warmup steps
    
    Returns:
        LambdaLR scheduler
    """
    
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return 1.0
    
    return LambdaLR(optimizer, lr_lambda)


def get_linear_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.0,
) -> LambdaLR:
    """
    Create a learning rate scheduler with linear warmup and linear decay.
    
    Args:
        optimizer: Optimizer to schedule
        num_warmup_steps: Number of warmup steps
        num_training_steps: Total number of training steps
        min_lr_ratio: Minimum learning rate as ratio of max lr
    
    Returns:
        LambdaLR scheduler
    """
    
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        
        progress = float(current_step - num_warmup_steps) / \
                  float(max(1, num_training_steps - num_warmup_steps))
        progress = max(0.0, min(1.0, progress))
        
        return min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - progress)
    
    return LambdaLR(optimizer, lr_lambda)


def test_scheduler():
    """Test learning rate schedulers."""
    print("Testing learning rate schedulers...")
    print("="*60)
    
    import torch
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    
    # Create dummy model and optimizer
    model = torch.nn.Linear(10, 10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    
    # Test cosine schedule
    warmup_steps = 100
    total_steps = 1000
    
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
        min_lr_ratio=0.1,
    )
    
    # Record learning rates
    lrs = []
    for step in range(total_steps):
        lrs.append(optimizer.param_groups[0]['lr'])
        optimizer.step()
        scheduler.step()
    
    print(f"✓ Cosine scheduler test completed")
    print(f"  Initial LR: {lrs[0]:.6f}")
    print(f"  LR at warmup end: {lrs[warmup_steps]:.6f}")
    print(f"  Final LR: {lrs[-1]:.6f}")
    print(f"  Min LR ratio: {lrs[-1]/lrs[warmup_steps]:.3f}")
    
    # Verify warmup
    assert lrs[0] < lrs[warmup_steps], "LR should increase during warmup"
    assert lrs[warmup_steps] > lrs[-1], "LR should decrease after warmup"
    
    # Test constant schedule
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = get_constant_schedule_with_warmup(optimizer, warmup_steps)
    
    lrs_constant = []
    for step in range(total_steps):
        lrs_constant.append(optimizer.param_groups[0]['lr'])
        optimizer.step()
        scheduler.step()
    
    print(f"\n✓ Constant scheduler test completed")
    print(f"  LR at warmup end: {lrs_constant[warmup_steps]:.6f}")
    print(f"  Final LR: {lrs_constant[-1]:.6f}")
    
    # Verify constant after warmup
    assert abs(lrs_constant[warmup_steps] - lrs_constant[-1]) < 1e-9, \
        "LR should be constant after warmup"
    
    # Test linear schedule
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        warmup_steps,
        total_steps,
        min_lr_ratio=0.1,
    )
    
    lrs_linear = []
    for step in range(total_steps):
        lrs_linear.append(optimizer.param_groups[0]['lr'])
        optimizer.step()
        scheduler.step()
    
    print(f"\n✓ Linear scheduler test completed")
    print(f"  Final LR: {lrs_linear[-1]:.6f}")
    
    # Plot all schedules
    try:
        plt.figure(figsize=(12, 6))
        plt.plot(lrs, label='Cosine')
        plt.plot(lrs_constant, label='Constant')
        plt.plot(lrs_linear, label='Linear')
        plt.axvline(x=warmup_steps, color='r', linestyle='--', label='Warmup End')
        plt.xlabel('Step')
        plt.ylabel('Learning Rate')
        plt.title('Learning Rate Schedules')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('lr_schedules.png', dpi=150, bbox_inches='tight')
        print(f"\n✓ Saved learning rate plot to lr_schedules.png")
    except Exception as e:
        print(f"\nWarning: Could not plot schedules: {e}")
    
    print("\n✅ All scheduler tests passed!")


if __name__ == "__main__":
    test_scheduler()

