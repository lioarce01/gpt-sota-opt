"""
Modern GPT Transformer Model

This implementation combines state-of-the-art techniques from 2025-2026:
- Grouped Query Attention (GQA) for efficient inference
- FlashAttention-2 for fast attention computation
- RMSNorm for efficient normalization
- SwiGLU for better feed-forward performance
- RoPE for superior position encoding
- Pre-normalization for training stability

Architecture follows the modern LLM design pattern seen in LLaMA, Mistral, etc.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple
from dataclasses import dataclass

from .attention import GroupedQueryAttention
from .feedforward import SwiGLUFeedForward
from .normalization import RMSNorm
from .rope import RotaryPositionalEmbedding


@dataclass
class GPTConfig:
    """
    Configuration for GPT model.
    
    Args:
        vocab_size: Size of vocabulary
        max_seq_len: Maximum sequence length
        dim: Model dimension (d_model)
        n_layers: Number of transformer layers
        n_heads: Number of attention heads
        n_kv_heads: Number of key-value heads for GQA (None = same as n_heads for MHA)
        hidden_dim: FFN hidden dimension (None = auto-calculated for SwiGLU)
        dropout: Dropout probability
        bias: Whether to use bias in linear layers
        rope_base: Base for RoPE frequency computation
        norm_eps: Epsilon for normalization layers
        tie_embeddings: Whether to tie input and output embeddings
    """
    # Model architecture
    vocab_size: int = 50304  # Padded to be divisible by 64 for efficiency
    max_seq_len: int = 2048
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: Optional[int] = 4  # GQA: 3:1 ratio
    hidden_dim: Optional[int] = None  # Auto-calculated for SwiGLU
    
    # Regularization
    dropout: float = 0.0  # Usually 0.0 for modern LLMs, use during training if needed
    
    # Other settings
    bias: bool = False  # Modern LLMs typically don't use bias
    rope_base: float = 10000.0
    norm_eps: float = 1e-6
    tie_embeddings: bool = True  # Tie input and output embeddings
    
    def __post_init__(self):
        # Ensure dimensions are compatible
        assert self.dim % self.n_heads == 0, \
            f"dim {self.dim} must be divisible by n_heads {self.n_heads}"
        if self.n_kv_heads is not None:
            assert self.n_heads % self.n_kv_heads == 0, \
                f"n_heads {self.n_heads} must be divisible by n_kv_heads {self.n_kv_heads}"


class TransformerBlock(nn.Module):
    """
    A single transformer block with pre-normalization.
    
    Structure:
        x = x + Attention(RMSNorm(x))
        x = x + FFN(RMSNorm(x))
    
    Pre-normalization (norm before attention/FFN) is more stable than post-normalization
    and is used in all modern LLMs.
    """
    
    def __init__(self, config: GPTConfig):
        super().__init__()
        
        # Pre-attention normalization
        self.attn_norm = RMSNorm(config.dim, eps=config.norm_eps)
        
        # Attention layer
        self.attn = GroupedQueryAttention(
            dim=config.dim,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            dropout=config.dropout,
            bias=config.bias,
        )
        
        # Pre-FFN normalization
        self.ffn_norm = RMSNorm(config.dim, eps=config.norm_eps)
        
        # Feed-forward network
        self.ffn = SwiGLUFeedForward(
            dim=config.dim,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
        )
    
    def forward(
        self,
        x: torch.Tensor,
        rope: Optional[RotaryPositionalEmbedding] = None,
        attention_mask: Optional[torch.Tensor] = None,
        is_causal: bool = True,
    ) -> torch.Tensor:
        """
        Forward pass of transformer block.
        
        Args:
            x: Input tensor (batch_size, seq_len, dim)
            rope: RoPE module for position encoding
            attention_mask: Optional attention mask
            is_causal: Whether to use causal masking
        
        Returns:
            Output tensor (batch_size, seq_len, dim)
        """
        # Attention block with residual connection
        x = x + self.attn(self.attn_norm(x), rope, attention_mask, is_causal)
        
        # FFN block with residual connection
        x = x + self.ffn(self.ffn_norm(x))
        
        return x


class GPTModel(nn.Module):
    """
    Modern GPT model with state-of-the-art optimizations.
    
    This implementation includes:
    - Grouped Query Attention for efficient inference
    - FlashAttention-2 for fast attention
    - RMSNorm for efficient normalization
    - SwiGLU activation in FFN
    - RoPE position embeddings
    - Pre-normalization architecture
    - Optional embedding tying
    """
    
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        
        # Token embeddings
        self.token_emb = nn.Embedding(config.vocab_size, config.dim)
        
        # RoPE for position encoding (no learned position embeddings!)
        head_dim = config.dim // config.n_heads
        self.rope = RotaryPositionalEmbedding(
            dim=head_dim,
            max_seq_len=config.max_seq_len,
            base=config.rope_base,
        )
        
        # Transformer blocks
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])
        
        # Final normalization
        self.norm = RMSNorm(config.dim, eps=config.norm_eps)
        
        # Output projection (language modeling head)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        
        # Tie input and output embeddings if specified
        if config.tie_embeddings:
            self.lm_head.weight = self.token_emb.weight
        
        # Dropout (usually not used, but included for flexibility)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0 else None
        
        # Initialize weights
        self.apply(self._init_weights)
        
        # Apply special scaled init to residual projections (GPT-2 style)
        for name, param in self.named_parameters():
            if name.endswith('o_proj.weight') or name.endswith('w3.weight'):
                nn.init.normal_(param, mean=0.0, std=0.02 / (2 * config.n_layers) ** 0.5)
    
    def _init_weights(self, module: nn.Module):
        """Initialize model weights following GPT-2 initialization."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def enable_gradient_checkpointing(self):
        """Enable gradient checkpointing to save memory during training."""
        self.gradient_checkpointing = True
    
    def disable_gradient_checkpointing(self):
        """Disable gradient checkpointing."""
        self.gradient_checkpointing = False
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_loss: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass of GPT model.
        
        Args:
            input_ids: Input token IDs (batch_size, seq_len)
            attention_mask: Optional attention mask
            labels: Optional labels for language modeling loss (batch_size, seq_len)
            return_loss: Whether to compute and return loss
        
        Returns:
            Tuple of (logits, loss)
            - logits: (batch_size, seq_len, vocab_size)
            - loss: scalar tensor if labels provided and return_loss=True, else None
        """
        batch_size, seq_len = input_ids.shape
        
        # Token embeddings
        x = self.token_emb(input_ids)  # (batch, seq_len, dim)
        
        if self.dropout is not None:
            x = self.dropout(x)
        
        # Pass through transformer blocks
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                # Use gradient checkpointing to save memory
                x = torch.utils.checkpoint.checkpoint(
                    layer,
                    x,
                    self.rope,
                    attention_mask,
                    True,  # is_causal
                    use_reentrant=False
                )
            else:
                x = layer(
                    x,
                    rope=self.rope,
                    attention_mask=attention_mask,
                    is_causal=True,
                )
        
        # Final normalization
        x = self.norm(x)
        
        # Compute logits
        logits = self.lm_head(x)  # (batch, seq_len, vocab_size)
        
        # Compute loss if labels provided
        loss = None
        if labels is not None and return_loss:
            # Shift logits and labels for next-token prediction
            # logits: predict token at position i from tokens 0..i-1
            # labels: target token at position i
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            # Flatten for cross-entropy
            loss = nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,  # Ignore padding tokens
            )
        
        return logits, loss
    
    def count_parameters(self, non_embedding: bool = True) -> int:
        """
        Count the number of parameters in the model.
        
        Args:
            non_embedding: If True, exclude embedding parameters
        
        Returns:
            Number of parameters
        """
        n_params = sum(p.numel() for p in self.parameters())
        
        if non_embedding:
            n_params -= self.token_emb.weight.numel()
            # If embeddings are tied, don't double-count
            if not self.config.tie_embeddings:
                n_params -= self.lm_head.weight.numel()
        
        return n_params
    
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        stop_token: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Generate tokens autoregressively.
        
        Args:
            input_ids: Input token IDs (batch_size, seq_len)
            max_new_tokens: Maximum number of new tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: Keep only top k tokens with highest probability
            top_p: Keep tokens with cumulative probability >= top_p (nucleus sampling)
            stop_token: Token ID to stop generation
        
        Returns:
            Generated token IDs (batch_size, seq_len + max_new_tokens)
        """
        for _ in range(max_new_tokens):
            # Crop to max sequence length
            input_ids_crop = input_ids if input_ids.size(1) <= self.config.max_seq_len \
                            else input_ids[:, -self.config.max_seq_len:]
            
            # Forward pass
            logits, _ = self.forward(input_ids_crop, return_loss=False)
            
            # Get logits for the last token
            logits = logits[:, -1, :]  # (batch_size, vocab_size)
            
            # Apply temperature
            logits = logits / temperature
            
            # Apply top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            
            # Apply top-p (nucleus) filtering
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(
                    nn.functional.softmax(sorted_logits, dim=-1), dim=-1
                )
                
                # Remove tokens with cumulative probability above top_p
                sorted_indices_to_remove = cumulative_probs > top_p
                # Keep at least one token
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                # Scatter to original indexing
                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                logits[indices_to_remove] = -float('Inf')
            
            # Sample from the distribution
            probs = nn.functional.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to sequence
            input_ids = torch.cat([input_ids, next_token], dim=1)
            
            # Stop if stop token is generated
            if stop_token is not None and (next_token == stop_token).any():
                break
        
        return input_ids


def test_model():
    """Test the GPT model."""
    print("Testing GPT Model...")
    print("="*60)
    
    # Small config for testing
    config = GPTConfig(
        vocab_size=512,
        max_seq_len=128,
        dim=256,
        n_layers=4,
        n_heads=8,
        n_kv_heads=4,
    )
    
    print("Configuration:")
    print(f"  Layers: {config.n_layers}")
    print(f"  Dimension: {config.dim}")
    print(f"  Heads: {config.n_heads} query, {config.n_kv_heads} KV")
    print(f"  Vocab size: {config.vocab_size}")
    print(f"  Max seq len: {config.max_seq_len}")
    
    model = GPTModel(config)
    
    # Count parameters
    total_params = model.count_parameters(non_embedding=False)
    non_emb_params = model.count_parameters(non_embedding=True)
    print(f"\nParameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Non-embedding: {non_emb_params:,}")
    
    # Test forward pass
    batch_size = 2
    seq_len = 32
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    
    print(f"\nTesting forward pass...")
    print(f"  Input shape: {input_ids.shape}")
    
    logits, _ = model(input_ids, return_loss=False)
    print(f"  Output shape: {logits.shape}")
    assert logits.shape == (batch_size, seq_len, config.vocab_size)
    print(f"✓ Forward pass successful")
    
    # Test with loss
    print(f"\nTesting with loss...")
    labels = input_ids.clone()
    logits, loss = model(input_ids, labels=labels)
    print(f"  Loss: {loss.item():.4f}")
    assert loss is not None
    print(f"✓ Loss computation successful")
    
    # Test generation
    print(f"\nTesting generation...")
    prompt = torch.randint(0, config.vocab_size, (1, 10))
    generated = model.generate(prompt, max_new_tokens=20, temperature=0.8)
    print(f"  Prompt length: {prompt.shape[1]}")
    print(f"  Generated length: {generated.shape[1]}")
    assert generated.shape[1] == prompt.shape[1] + 20
    print(f"✓ Generation successful")
    
    print("\n✅ All model tests passed!")
    
    # Test full-size config (125M params)
    print("\n" + "="*60)
    print("Full model configuration (125M params):")
    print("="*60)
    
    full_config = GPTConfig(
        vocab_size=50304,
        max_seq_len=2048,
        dim=768,
        n_layers=12,
        n_heads=12,
        n_kv_heads=4,
    )
    
    full_model = GPTModel(full_config)
    total = full_model.count_parameters(non_embedding=False)
    non_emb = full_model.count_parameters(non_embedding=True)
    
    print(f"Total parameters: {total:,}")
    print(f"Non-embedding parameters: {non_emb:,}")
    print(f"Embedding parameters: {total - non_emb:,}")


if __name__ == "__main__":
    test_model()

