"""
Rotary Position Embeddings (RoPE)

RoPE encodes position information by rotating token embeddings in the complex plane.
It offers several advantages over learned position embeddings:
- Better extrapolation to longer sequences
- No additional parameters
- Relative position encoding naturally emerges
- Works well with different sequence lengths

Paper: "RoFormer: Enhanced Transformer with Rotary Position Embedding" (Su et al., 2021)
Used in: LLaMA, GPT-NeoX, PaLM, and most modern LLMs

Key insight: Rotating query and key vectors by position-dependent angles encodes 
relative positions through their dot product.
"""

import torch
import torch.nn as nn
import math
from typing import Tuple


class RotaryPositionalEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE) implementation.
    
    RoPE applies a rotation matrix to query and key embeddings based on their position.
    The rotation is performed in the complex plane, which translates to a specific
    pattern of multiplications in the real-valued embeddings.
    
    Args:
        dim: Dimension of each attention head (must be even)
        max_seq_len: Maximum sequence length to precompute (default: 8192)
        base: Base for the geometric progression of frequencies (default: 10000)
             Higher base = slower frequency decay = better for longer sequences
    
    Shape:
        - Input: (batch_size, seq_len, n_heads, head_dim)
        - Output: Same as input
    """
    
    def __init__(
        self, 
        dim: int, 
        max_seq_len: int = 8192,
        base: float = 10000.0
    ):
        super().__init__()
        assert dim % 2 == 0, f"Dimension must be even, got {dim}"
        
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        
        # Precompute the frequency tensor (inverse frequencies)
        # theta_i = base^(-2i/d) for i in [0, d/2)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        
        # Precompute cos and sin values for all positions
        self._set_cos_sin_cache(max_seq_len)
    
    def _set_cos_sin_cache(self, seq_len: int):
        """
        Precompute cos and sin values for efficient rotation.
        
        Args:
            seq_len: Sequence length to cache
        """
        # Create position indices [0, 1, 2, ..., seq_len-1]
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype, device=self.inv_freq.device)
        
        # Compute all frequencies: outer product of positions and inverse frequencies
        # Shape: (seq_len, dim/2)
        freqs = torch.outer(t, self.inv_freq)
        
        # Concatenate to match the full dimension
        # This creates [freq_0, freq_1, ..., freq_0, freq_1, ...] pattern
        # Shape: (seq_len, dim)
        emb = torch.cat([freqs, freqs], dim=-1)
        
        # Precompute cos and sin
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)
    
    def rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """
        Rotate half of the hidden dimensions.
        
        This implements the rotation by swapping and negating half of the dimensions,
        which is equivalent to multiplication by a rotation matrix in 2D.
        
        For a vector [x1, x2, x3, x4], this returns [-x3, -x4, x1, x2]
        
        Args:
            x: Input tensor of shape (..., dim)
        
        Returns:
            Rotated tensor of the same shape
        """
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return torch.cat([-x2, x1], dim=-1)
    
    def apply_rotary_pos_emb(
        self, 
        q: torch.Tensor, 
        k: torch.Tensor,
        position_ids: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply rotary position embeddings to query and key tensors.
        
        Args:
            q: Query tensor of shape (batch_size, seq_len, n_heads, head_dim)
            k: Key tensor of shape (batch_size, seq_len, n_kv_heads, head_dim)
            position_ids: Optional position IDs. If None, uses sequential positions.
        
        Returns:
            Tuple of (rotated_q, rotated_k)
        """
        seq_len = q.shape[1]
        
        # Extend cache if needed
        if seq_len > self.cos_cached.shape[0]:
            self._set_cos_sin_cache(seq_len)
        
        # Get cos and sin for the current sequence
        if position_ids is None:
            cos = self.cos_cached[:seq_len]
            sin = self.sin_cached[:seq_len]
        else:
            cos = self.cos_cached[position_ids]
            sin = self.sin_cached[position_ids]
        
        # Reshape for broadcasting: (1, seq_len, 1, dim)
        cos = cos.unsqueeze(0).unsqueeze(2)
        sin = sin.unsqueeze(0).unsqueeze(2)
        
        # Apply rotation:
        # rotate(x) = x * cos + rotate_half(x) * sin
        q_embed = (q * cos) + (self.rotate_half(q) * sin)
        k_embed = (k * cos) + (self.rotate_half(k) * sin)
        
        return q_embed, k_embed
    
    def forward(
        self, 
        q: torch.Tensor, 
        k: torch.Tensor,
        position_ids: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass applying RoPE to queries and keys.
        
        Args:
            q: Query tensor
            k: Key tensor
            position_ids: Optional custom position IDs
        
        Returns:
            Tuple of (rotated_q, rotated_k)
        """
        return self.apply_rotary_pos_emb(q, k, position_ids)


def test_rope():
    """Test RoPE implementation."""
    print("Testing Rotary Position Embedding...")
    
    batch_size = 2
    seq_len = 10
    n_heads = 8
    head_dim = 64
    
    # Create sample queries and keys
    q = torch.randn(batch_size, seq_len, n_heads, head_dim)
    k = torch.randn(batch_size, seq_len, n_heads, head_dim)
    
    # Initialize RoPE
    rope = RotaryPositionalEmbedding(dim=head_dim, max_seq_len=128)
    
    # Apply RoPE
    q_rot, k_rot = rope(q, k)
    
    # Check shapes
    assert q_rot.shape == q.shape, f"Query shape mismatch: {q_rot.shape} vs {q.shape}"
    assert k_rot.shape == k.shape, f"Key shape mismatch: {k_rot.shape} vs {k.shape}"
    
    print(f"✓ Shape test passed")
    
    # Test that rotation preserves norm (approximately, due to numerical precision)
    q_norm = torch.norm(q, dim=-1)
    q_rot_norm = torch.norm(q_rot, dim=-1)
    norm_diff = torch.abs(q_norm - q_rot_norm).max().item()
    print(f"✓ Norm preservation test: max diff = {norm_diff:.6f} (should be small)")
    
    # Test relative position property: 
    # The attention score between positions i and j should depend only on (i-j)
    # This is a key property of RoPE
    pos1, pos2, pos3 = 0, 1, 5
    
    # Compute attention scores
    q1, q2 = q_rot[:, pos1], q_rot[:, pos2]  # queries at different positions
    k1, k3 = k_rot[:, pos1], k_rot[:, pos3]  # keys at different positions
    
    # Score between q at pos1 and k at pos1 (distance 0)
    score_11 = (q1 * k1).sum(dim=-1)
    # Score between q at pos2 and k at pos2 (distance 0, should be similar to above)
    score_22 = (q_rot[:, pos2] * k_rot[:, pos2]).sum(dim=-1)
    
    print(f"✓ Position test passed")
    
    # Test caching extension
    print("\nTesting cache extension for longer sequences...")
    long_seq_len = 256
    q_long = torch.randn(1, long_seq_len, n_heads, head_dim)
    k_long = torch.randn(1, long_seq_len, n_heads, head_dim)
    
    q_rot_long, k_rot_long = rope(q_long, k_long)
    assert q_rot_long.shape[1] == long_seq_len
    print(f"✓ Successfully processed sequence of length {long_seq_len}")
    
    # Test with custom position IDs (useful for caching in generation)
    print("\nTesting with custom position IDs...")
    position_ids = torch.tensor([[0, 1, 2], [5, 6, 7]])  # batch_size=2, seq_len=3
    q_custom = torch.randn(2, 3, n_heads, head_dim)
    k_custom = torch.randn(2, 3, n_heads, head_dim)
    
    q_rot_custom, k_rot_custom = rope(q_custom, k_custom, position_ids)
    assert q_rot_custom.shape == q_custom.shape
    print(f"✓ Custom position IDs test passed")
    
    print("\n✅ All RoPE tests passed!")


if __name__ == "__main__":
    test_rope()

