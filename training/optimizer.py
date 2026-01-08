"""
Optimizer configuration for GPT model.

This module provides utilities for configuring the AdamW optimizer with
proper weight decay settings for different parameter groups.
"""

import torch
from torch import nn
from typing import List, Dict, Any


def configure_optimizers(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
    betas: tuple = (0.9, 0.95),
    eps: float = 1e-8,
    device_type: str = "cuda",
) -> torch.optim.Optimizer:
    """
    Configure AdamW optimizer with proper weight decay.
    
    Following GPT-3 paper, we apply weight decay only to:
    - Weight matrices in linear layers
    
    We do NOT apply weight decay to:
    - Biases
    - Normalization layer parameters (RMSNorm weights)
    - Embeddings
    
    Args:
        model: Model to optimize
        learning_rate: Learning rate
        weight_decay: Weight decay coefficient
        betas: Adam betas (default: (0.9, 0.95) as per GPT-3)
        eps: Adam epsilon
        device_type: Device type for fused AdamW
    
    Returns:
        Configured optimizer
    """
    # Separate parameters into two groups: decay and no_decay
    decay_params = []
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        # No weight decay for:
        # 1. Biases
        # 2. Normalization layers (RMSNorm)
        # 3. Embeddings
        if param.ndim < 2 or 'norm' in name or 'emb' in name or 'bias' in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    
    # Create parameter groups
    optim_groups = [
        {
            'params': decay_params,
            'weight_decay': weight_decay,
        },
        {
            'params': no_decay_params,
            'weight_decay': 0.0,
        },
    ]
    
    # Print param counts
    num_decay_params = sum(p.numel() for p in decay_params)
    num_no_decay_params = sum(p.numel() for p in no_decay_params)
    
    print(f"Optimizer parameter groups:")
    print(f"  With weight decay: {len(decay_params)} tensors, {num_decay_params:,} parameters")
    print(f"  Without weight decay: {len(no_decay_params)} tensors, {num_no_decay_params:,} parameters")
    
    # Use fused AdamW if available (faster on CUDA)
    use_fused = device_type == "cuda" and 'fused' in torch.optim.AdamW.__init__.__code__.co_varnames
    
    if use_fused:
        print("Using fused AdamW optimizer")
        optimizer = torch.optim.AdamW(
            optim_groups,
            lr=learning_rate,
            betas=betas,
            eps=eps,
            fused=True,
        )
    else:
        optimizer = torch.optim.AdamW(
            optim_groups,
            lr=learning_rate,
            betas=betas,
            eps=eps,
        )
    
    return optimizer


def get_lr(optimizer: torch.optim.Optimizer) -> float:
    """
    Get current learning rate from optimizer.
    
    Args:
        optimizer: Optimizer instance
    
    Returns:
        Current learning rate
    """
    for param_group in optimizer.param_groups:
        return param_group['lr']
    return 0.0


def test_optimizer():
    """Test optimizer configuration."""
    print("Testing optimizer configuration...")
    print("="*60)
    
    from model.transformer import GPTModel, GPTConfig
    
    # Create small model
    config = GPTConfig(
        vocab_size=512,
        max_seq_len=128,
        dim=256,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
    )
    
    model = GPTModel(config)
    
    # Configure optimizer
    optimizer = configure_optimizers(
        model=model,
        learning_rate=3e-4,
        weight_decay=0.1,
        device_type="cpu",
    )
    
    print(f"\n✓ Optimizer created")
    print(f"Learning rate: {get_lr(optimizer)}")
    
    # Test parameter groups
    assert len(optimizer.param_groups) == 2
    print(f"✓ Two parameter groups created")
    
    # Verify weight decay settings
    assert optimizer.param_groups[0]['weight_decay'] == 0.1
    assert optimizer.param_groups[1]['weight_decay'] == 0.0
    print(f"✓ Weight decay correctly configured")
    
    # Test optimizer step
    input_ids = torch.randint(0, 512, (2, 32))
    labels = input_ids.clone()
    
    logits, loss = model(input_ids, labels=labels)
    loss.backward()
    
    optimizer.step()
    optimizer.zero_grad()
    
    print(f"✓ Optimizer step successful")
    
    print("\n✅ All optimizer tests passed!")


if __name__ == "__main__":
    test_optimizer()

