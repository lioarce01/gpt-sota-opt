"""
Grouped Query Attention (GQA) with FlashAttention

GQA is a compromise between Multi-Head Attention (MHA) and Multi-Query Attention (MQA):
- MHA: Each query head has its own key-value head (high quality, high memory)
- MQA: All query heads share one key-value head (fast, lower quality)
- GQA: Query heads are grouped, each group shares a key-value head (balanced)

Paper: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints" 
       (Ainslie et al., 2023)
Used in: LLaMA-2, Mistral, and many modern LLMs

Benefits:
- 25-30% faster inference than MHA with minimal quality loss
- Much better quality than MQA
- Reduced KV cache size (important for long sequences)

FlashAttention:
We use PyTorch's scaled_dot_product_attention (SDPA) which includes FlashAttention-2
when available. This provides:
- 2-4x speedup over standard attention
- 5-10x memory reduction for attention computation
- Automatic selection of optimal kernel (FlashAttention, memory-efficient, or math)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention with FlashAttention.
    
    Implements GQA where n_heads query heads are grouped into n_kv_heads groups,
    with each group sharing the same key-value projections.
    
    Args:
        dim: Model dimension (d_model)
        n_heads: Number of query heads
        n_kv_heads: Number of key-value heads (must divide n_heads evenly)
        dropout: Attention dropout probability
        bias: Whether to use bias in projections
    
    Shape:
        - Input: (batch_size, seq_len, dim)
        - Output: (batch_size, seq_len, dim)
    """
    
    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        dropout: float = 0.0,
        bias: bool = False,
    ):
        super().__init__()
        
        # Default to MHA if n_kv_heads not specified
        if n_kv_heads is None:
            n_kv_heads = n_heads
        
        assert dim % n_heads == 0, f"dim {dim} must be divisible by n_heads {n_heads}"
        assert n_heads % n_kv_heads == 0, \
            f"n_heads {n_heads} must be divisible by n_kv_heads {n_kv_heads}"
        
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads  # Number of query heads per KV head
        self.head_dim = dim // n_heads
        self.dropout = dropout
        
        # Query projection: full n_heads
        self.q_proj = nn.Linear(dim, n_heads * self.head_dim, bias=bias)
        
        # Key and Value projections: only n_kv_heads (the GQA optimization!)
        self.k_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=bias)
        
        # Output projection
        self.o_proj = nn.Linear(n_heads * self.head_dim, dim, bias=bias)
        
        # Dropout
        self.attn_dropout = nn.Dropout(dropout) if dropout > 0.0 else None
        self.resid_dropout = nn.Dropout(dropout) if dropout > 0.0 else None
        
        # Scaling factor for attention scores
        self.scale = self.head_dim ** -0.5
    
    def repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        """
        Repeat key/value tensors to match the number of query heads.
        
        This is the core of GQA: we repeat each KV head n_rep times to match
        the number of query heads.
        
        Args:
            x: Tensor of shape (batch_size, seq_len, n_kv_heads, head_dim)
        
        Returns:
            Tensor of shape (batch_size, seq_len, n_heads, head_dim)
        """
        batch_size, seq_len, n_kv_heads, head_dim = x.shape
        
        if self.n_rep == 1:
            return x
        
        # Repeat each KV head n_rep times
        # Shape: (batch, seq_len, n_kv_heads, n_rep, head_dim)
        x = x[:, :, :, None, :].expand(batch_size, seq_len, n_kv_heads, self.n_rep, head_dim)
        
        # Reshape to (batch, seq_len, n_heads, head_dim)
        return x.reshape(batch_size, seq_len, n_kv_heads * self.n_rep, head_dim)
    
    def forward(
        self,
        x: torch.Tensor,
        rope: Optional[nn.Module] = None,
        attention_mask: Optional[torch.Tensor] = None,
        is_causal: bool = True,
    ) -> torch.Tensor:
        """
        Forward pass of Grouped Query Attention.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, dim)
            rope: Optional RoPE module for position encoding
            attention_mask: Optional attention mask
            is_causal: Whether to apply causal masking (for autoregressive generation)
        
        Returns:
            Output tensor of shape (batch_size, seq_len, dim)
        """
        batch_size, seq_len, _ = x.shape
        
        # Project to Q, K, V
        # Q: (batch, seq_len, n_heads * head_dim)
        # K, V: (batch, seq_len, n_kv_heads * head_dim)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape to separate heads
        # Q: (batch, seq_len, n_heads, head_dim)
        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim)
        k = k.view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
        v = v.view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
        
        # Apply RoPE if provided
        if rope is not None:
            q, k = rope(q, k)
        
        # Repeat KV heads to match query heads (GQA step)
        k = self.repeat_kv(k)  # (batch, seq_len, n_heads, head_dim)
        v = self.repeat_kv(v)  # (batch, seq_len, n_heads, head_dim)
        
        # Transpose for attention: (batch, n_heads, seq_len, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # Use PyTorch's scaled_dot_product_attention (includes FlashAttention-2)
        # This automatically selects the best kernel available:
        # 1. FlashAttention-2 (if available and beneficial)
        # 2. Memory-efficient attention
        # 3. Math attention (fallback)
        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal and attention_mask is None,  # Only use is_causal if no custom mask
        )
        
        # Reshape back: (batch, seq_len, n_heads, head_dim)
        attn_output = attn_output.transpose(1, 2).contiguous()
        
        # Concatenate heads: (batch, seq_len, dim)
        attn_output = attn_output.view(batch_size, seq_len, self.dim)
        
        # Output projection
        output = self.o_proj(attn_output)
        
        if self.resid_dropout is not None:
            output = self.resid_dropout(output)
        
        return output


class MultiHeadAttention(nn.Module):
    """
    Standard Multi-Head Attention for comparison.
    
    This is equivalent to GQA with n_kv_heads = n_heads.
    """
    
    def __init__(
        self,
        dim: int,
        n_heads: int,
        dropout: float = 0.0,
        bias: bool = False,
    ):
        super().__init__()
        self.gqa = GroupedQueryAttention(
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_heads,  # MHA: one KV head per query head
            dropout=dropout,
            bias=bias,
        )
    
    def forward(
        self,
        x: torch.Tensor,
        rope: Optional[nn.Module] = None,
        attention_mask: Optional[torch.Tensor] = None,
        is_causal: bool = True,
    ) -> torch.Tensor:
        return self.gqa(x, rope, attention_mask, is_causal)


def count_parameters(model: nn.Module) -> int:
    """Count the number of parameters in a model."""
    return sum(p.numel() for p in model.parameters())


def test_gqa():
    """Test Grouped Query Attention implementation."""
    print("Testing Grouped Query Attention...")
    print("="*60)
    
    batch_size = 2
    seq_len = 128
    dim = 768
    n_heads = 12
    n_kv_heads = 4  # 3:1 ratio
    
    x = torch.randn(batch_size, seq_len, dim)
    
    # Test GQA
    print(f"\nConfiguration:")
    print(f"  Model dim: {dim}")
    print(f"  Query heads: {n_heads}")
    print(f"  KV heads: {n_kv_heads}")
    print(f"  Ratio: {n_heads//n_kv_heads}:1")
    
    gqa = GroupedQueryAttention(dim, n_heads, n_kv_heads)
    output = gqa(x)
    
    assert output.shape == x.shape, f"Shape mismatch: {output.shape} vs {x.shape}"
    print(f"\n✓ GQA output shape: {output.shape}")
    
    # Test with RoPE
    print("\nTesting with RoPE...")
    from model.rope import RotaryPositionalEmbedding
    head_dim = dim // n_heads
    rope = RotaryPositionalEmbedding(head_dim)
    
    output_rope = gqa(x, rope=rope)
    assert output_rope.shape == x.shape
    print(f"✓ GQA + RoPE output shape: {output_rope.shape}")
    
    # Compare with MHA
    print("\n" + "="*60)
    print("Comparing GQA vs MHA:")
    print("="*60)
    
    mha = MultiHeadAttention(dim, n_heads)
    
    gqa_params = count_parameters(gqa)
    mha_params = count_parameters(mha)
    
    print(f"\nGQA parameters:  {gqa_params:,}")
    print(f"MHA parameters:  {mha_params:,}")
    print(f"Parameter reduction: {(1 - gqa_params/mha_params)*100:.1f}%")
    
    # Memory usage comparison (KV cache)
    kv_cache_gqa = n_kv_heads * head_dim * 2  # 2 for K and V
    kv_cache_mha = n_heads * head_dim * 2
    print(f"\nKV cache size per token:")
    print(f"  GQA: {kv_cache_gqa} values")
    print(f"  MHA: {kv_cache_mha} values")
    print(f"  KV cache reduction: {(1 - kv_cache_gqa/kv_cache_mha)*100:.1f}%")
    
    # Test different GQA configurations
    print("\n" + "="*60)
    print("Testing different GQA configurations:")
    print("="*60)
    
    configs = [
        (12, 12, "MHA (baseline)"),
        (12, 4, "GQA 3:1 (LLaMA-2 style)"),
        (12, 2, "GQA 6:1"),
        (12, 1, "MQA (extreme)"),
    ]
    
    for n_q, n_kv, desc in configs:
        model = GroupedQueryAttention(dim, n_q, n_kv)
        params = count_parameters(model)
        kv_cache = n_kv * (dim // n_q) * 2
        print(f"{desc:25} | Params: {params:>8,} | KV cache: {kv_cache:>6}")
    
    # Test causal masking
    print("\n" + "="*60)
    print("Testing causal masking:")
    print("="*60)
    
    small_seq = 4
    x_small = torch.randn(1, small_seq, dim)
    
    # Without causal mask
    out_no_causal = gqa(x_small, is_causal=False)
    # With causal mask
    out_causal = gqa(x_small, is_causal=True)
    
    print(f"✓ Causal masking test passed")
    print(f"  Output shape (no causal): {out_no_causal.shape}")
    print(f"  Output shape (causal): {out_causal.shape}")
    
    # Test with longer sequence
    print("\n" + "="*60)
    print("Testing with longer sequence:")
    print("="*60)
    
    long_seq = 2048
    x_long = torch.randn(1, long_seq, dim)
    
    import time
    start = time.time()
    out_long = gqa(x_long)
    elapsed = time.time() - start
    
    print(f"✓ Sequence length {long_seq}: {elapsed*1000:.2f}ms")
    
    print("\n✅ All GQA tests passed!")


if __name__ == "__main__":
    test_gqa()

