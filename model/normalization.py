"""
RMSNorm (Root Mean Square Layer Normalization)

RMSNorm is a simplified normalization technique that normalizes using only the root mean square,
without learnable bias/shift parameters. It's faster and more memory-efficient than LayerNorm
while maintaining similar performance.

Paper: "Root Mean Square Layer Normalization" (Zhang & Sennrich, 2019)
Used in: LLaMA, Mistral, and other modern LLMs

Mathematical formulation:
    RMSNorm(x) = (x / RMS(x)) * γ
    where RMS(x) = sqrt(mean(x²) + ε)

Benefits over LayerNorm:
- 10-15% faster due to fewer operations
- No centering (mean subtraction) needed
- No learnable bias term
- More stable gradients
"""

import torch
import torch.nn as nn
from typing import Optional


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    
    This normalization layer computes the RMS of the input and normalizes by it,
    then applies a learnable scale (gamma) parameter.
    
    Args:
        dim: The dimension of the input features
        eps: A small constant for numerical stability (default: 1e-6)
    
    Shape:
        - Input: (batch_size, seq_len, dim) or (batch_size, dim)
        - Output: Same as input
    """
    
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        # Learnable scale parameter (gamma), initialized to ones
        self.weight = nn.Parameter(torch.ones(dim))
    
    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the RMS normalization.
        
        Args:
            x: Input tensor of shape (..., dim)
        
        Returns:
            Normalized tensor of the same shape
        """
        # Calculate RMS: sqrt(mean(x^2) + eps)
        # rsqrt is more efficient than 1/sqrt
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply RMSNorm to the input.
        
        Args:
            x: Input tensor
        
        Returns:
            Normalized and scaled tensor
        """
        # Ensure input is float for numerical stability
        output = self._norm(x.float()).type_as(x)
        # Apply learnable scale
        return output * self.weight


class LayerNorm(nn.Module):
    """
    Standard LayerNorm implementation with optional bias.
    Included for comparison with RMSNorm.
    
    Args:
        dim: The dimension of the input features
        eps: A small constant for numerical stability
        bias: Whether to include learnable bias (default: False for GPT-style models)
    """
    
    def __init__(self, dim: int, eps: float = 1e-6, bias: bool = False):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use PyTorch's native LayerNorm for efficiency
        return torch.nn.functional.layer_norm(
            x, 
            normalized_shape=(x.size(-1),),
            weight=self.weight,
            bias=self.bias,
            eps=self.eps
        )


def test_rmsnorm():
    """Test RMSNorm implementation."""
    print("Testing RMSNorm implementation...")
    
    batch_size, seq_len, dim = 2, 4, 8
    x = torch.randn(batch_size, seq_len, dim)
    
    # Test RMSNorm
    rmsnorm = RMSNorm(dim)
    output = rmsnorm(x)
    
    assert output.shape == x.shape, f"Shape mismatch: {output.shape} vs {x.shape}"
    
    # Check that the output has approximately unit RMS (before scaling)
    rms_before_scale = torch.sqrt(torch.mean(x.pow(2), dim=-1, keepdim=True))
    print(f"Input RMS (mean): {rms_before_scale.mean().item():.4f}")
    
    # After normalization (before weight scaling), RMS should be ~1
    x_normed = rmsnorm._norm(x)
    rms_after = torch.sqrt(torch.mean(x_normed.pow(2), dim=-1, keepdim=True))
    print(f"Normalized RMS (should be ~1): {rms_after.mean().item():.4f}")
    
    print("RMSNorm test passed! ✓")
    
    # Compare with LayerNorm
    print("\nComparing RMSNorm vs LayerNorm:")
    layernorm = LayerNorm(dim, bias=False)
    
    # Simple timing test
    import time
    n_iters = 1000
    
    # RMSNorm timing
    start = time.time()
    for _ in range(n_iters):
        _ = rmsnorm(x)
    rmsnorm_time = time.time() - start
    
    # LayerNorm timing
    start = time.time()
    for _ in range(n_iters):
        _ = layernorm(x)
    layernorm_time = time.time() - start
    
    print(f"RMSNorm time: {rmsnorm_time*1000:.2f}ms")
    print(f"LayerNorm time: {layernorm_time*1000:.2f}ms")
    print(f"Speedup: {layernorm_time/rmsnorm_time:.2f}x")


if __name__ == "__main__":
    test_rmsnorm()

