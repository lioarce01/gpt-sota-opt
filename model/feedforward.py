"""
SwiGLU Feed-Forward Network

SwiGLU is a variant of the Gated Linear Unit (GLU) that uses the Swish (SiLU) activation.
It consistently outperforms standard GELU and other activations in transformer models.

Paper: "GLU Variants Improve Transformer" (Shazeer, 2020)
Used in: LLaMA, PaLM, and many modern LLMs

Key insight: Gating mechanisms (element-wise multiplication) allow the network to 
control information flow more dynamically than standard activations.

Mathematical formulation:
    SwiGLU(x) = (Swish(W1·x) ⊙ W2·x) · W3
    where Swish(x) = x · sigmoid(x) (also called SiLU in PyTorch)
    ⊙ denotes element-wise multiplication

Standard FFN has hidden_dim = 4 * d_model
SwiGLU typically uses hidden_dim = (8/3) * d_model to maintain similar parameter count
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class SwiGLUFeedForward(nn.Module):
    """
    SwiGLU Feed-Forward Network.
    
    This implements a gated feed-forward network with SwiGLU activation.
    The architecture consists of:
    1. Two parallel linear projections to the hidden dimension
    2. Apply Swish activation to one and multiply with the other (gating)
    3. Project back to the model dimension
    
    Args:
        dim: Model dimension (d_model)
        hidden_dim: Hidden dimension (typically ~2.67 * dim for SwiGLU)
                   If None, defaults to (8/3) * dim rounded to nearest multiple of 256
        multiple_of: Round hidden_dim to nearest multiple of this value for efficiency
        dropout: Dropout probability (default: 0.0)
    
    Shape:
        - Input: (batch_size, seq_len, dim)
        - Output: (batch_size, seq_len, dim)
    """
    
    def __init__(
        self,
        dim: int,
        hidden_dim: Optional[int] = None,
        multiple_of: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        # Calculate hidden dimension if not provided
        if hidden_dim is None:
            # Standard SwiGLU uses 8/3 multiplier
            # This maintains similar parameter count to 4x with standard FFN
            hidden_dim = int(8 * dim / 3)
            # Round to nearest multiple for hardware efficiency
            hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        
        self.dim = dim
        self.hidden_dim = hidden_dim
        
        # Gate projection: projects to hidden_dim and applies SwiGLU
        # We need two projections: one for the gate (w1) and one for the value (w2)
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(dim, hidden_dim, bias=False)
        
        # Output projection
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)
        
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of SwiGLU FFN.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, dim)
        
        Returns:
            Output tensor of shape (batch_size, seq_len, dim)
        """
        # Apply SwiGLU: SiLU(W1·x) ⊙ (W2·x)
        # SiLU is also known as Swish: x * sigmoid(x)
        gate = F.silu(self.w1(x))  # (batch, seq_len, hidden_dim)
        value = self.w2(x)          # (batch, seq_len, hidden_dim)
        hidden = gate * value        # Element-wise multiplication (gating)
        
        # Project back to model dimension
        output = self.w3(hidden)     # (batch, seq_len, dim)
        
        if self.dropout is not None:
            output = self.dropout(output)
        
        return output


class StandardFFN(nn.Module):
    """
    Standard Feed-Forward Network for comparison.
    
    Uses GELU activation and 4x hidden dimension expansion.
    This is the FFN used in the original Transformer and GPT-2.
    
    Args:
        dim: Model dimension
        hidden_dim: Hidden dimension (typically 4 * dim)
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        if hidden_dim is None:
            hidden_dim = 4 * dim
        
        self.fc1 = nn.Linear(dim, hidden_dim, bias=False)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard FFN forward pass: GELU(W1·x)·W2"""
        x = self.fc1(x)
        x = F.gelu(x, approximate="tanh")  # Use tanh approximation for speed
        x = self.fc2(x)
        
        if self.dropout is not None:
            x = self.dropout(x)
        
        return x


def count_parameters(model: nn.Module) -> int:
    """Count the number of parameters in a model."""
    return sum(p.numel() for p in model.parameters())


def test_swiglu():
    """Test SwiGLU implementation and compare with standard FFN."""
    print("Testing SwiGLU Feed-Forward Network...")
    
    batch_size, seq_len, dim = 2, 10, 768
    x = torch.randn(batch_size, seq_len, dim)
    
    # Test SwiGLU
    swiglu = SwiGLUFeedForward(dim)
    output = swiglu(x)
    
    assert output.shape == x.shape, f"Shape mismatch: {output.shape} vs {x.shape}"
    print(f"✓ SwiGLU shape test passed: {output.shape}")
    
    # Check hidden dimension calculation
    expected_hidden = 256 * ((int(8 * dim / 3) + 255) // 256)
    assert swiglu.hidden_dim == expected_hidden, \
        f"Hidden dim mismatch: {swiglu.hidden_dim} vs {expected_hidden}"
    print(f"✓ Hidden dimension: {swiglu.hidden_dim} (correctly rounded to multiple of 256)")
    
    # Count parameters
    swiglu_params = count_parameters(swiglu)
    print(f"✓ SwiGLU parameters: {swiglu_params:,}")
    
    # Compare with standard FFN
    print("\n" + "="*60)
    print("Comparing SwiGLU vs Standard FFN:")
    print("="*60)
    
    # Standard FFN with 4x expansion
    standard_ffn = StandardFFN(dim)
    standard_params = count_parameters(standard_ffn)
    
    print(f"SwiGLU hidden dim:  {swiglu.hidden_dim} ({swiglu.hidden_dim/dim:.2f}x)")
    print(f"Standard FFN hidden dim: {4*dim} (4.00x)")
    print(f"\nSwiGLU parameters:  {swiglu_params:,}")
    print(f"Standard parameters: {standard_params:,}")
    print(f"Parameter ratio: {swiglu_params/standard_params:.3f}x")
    
    # Test forward pass
    swiglu_out = swiglu(x)
    standard_out = standard_ffn(x)
    
    print(f"\nSwiGLU output norm:  {swiglu_out.norm().item():.4f}")
    print(f"Standard output norm: {standard_out.norm().item():.4f}")
    
    # Test with custom hidden dimension
    print("\n" + "="*60)
    print("Testing with custom hidden dimension:")
    custom_swiglu = SwiGLUFeedForward(dim, hidden_dim=1024)
    custom_out = custom_swiglu(x)
    assert custom_out.shape == x.shape
    print(f"✓ Custom hidden_dim=1024: output shape {custom_out.shape}")
    
    # Test with dropout
    print("\nTesting with dropout:")
    swiglu_dropout = SwiGLUFeedForward(dim, dropout=0.1)
    swiglu_dropout.eval()  # Test in eval mode
    out_eval = swiglu_dropout(x)
    swiglu_dropout.train()  # Test in train mode
    out_train = swiglu_dropout(x)
    print(f"✓ Dropout test passed")
    
    print("\n✅ All SwiGLU tests passed!")
    
    # Visual comparison of activations
    print("\n" + "="*60)
    print("Activation function comparison:")
    print("="*60)
    test_input = torch.linspace(-3, 3, 100)
    
    gelu_out = F.gelu(test_input)
    silu_out = F.silu(test_input)
    relu_out = F.relu(test_input)
    
    print(f"At x=0.0:")
    print(f"  GELU: {F.gelu(torch.tensor([0.0])).item():.4f}")
    print(f"  SiLU: {F.silu(torch.tensor([0.0])).item():.4f}")
    print(f"  ReLU: {F.relu(torch.tensor([0.0])).item():.4f}")
    
    print(f"\nAt x=1.0:")
    print(f"  GELU: {F.gelu(torch.tensor([1.0])).item():.4f}")
    print(f"  SiLU: {F.silu(torch.tensor([1.0])).item():.4f}")
    print(f"  ReLU: {F.relu(torch.tensor([1.0])).item():.4f}")


if __name__ == "__main__":
    test_swiglu()

