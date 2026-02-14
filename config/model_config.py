"""
Model configurations for different sizes.

This file contains pre-defined configurations for different model sizes,
from tiny models for testing to medium-sized models for serious training.
"""

from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class ModelConfig:
    """
    Configuration for GPT model architecture.
    """
    # Model architecture
    vocab_size: int = 50304  # GPT-2 tokenizer with padding
    max_seq_len: int = 2048
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: Optional[int] = 4  # GQA ratio
    hidden_dim: Optional[int] = None  # Auto-calculated for SwiGLU
    
    # Regularization
    dropout: float = 0.0
    
    # Other settings
    bias: bool = False
    rope_base: float = 10000.0
    norm_eps: float = 1e-6
    tie_embeddings: bool = True
    
    def to_dict(self):
        """Convert config to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, config_dict):
        """Create config from dictionary."""
        return cls(**config_dict)


# Pre-defined model configurations

# Tiny model for quick testing (~10M params)
TINY_CONFIG = ModelConfig(
    vocab_size=50304,
    max_seq_len=512,
    dim=256,
    n_layers=4,
    n_heads=8,
    n_kv_heads=4,
    dropout=0.0,
)

# Small model (~50M params)
SMALL_CONFIG = ModelConfig(
    vocab_size=50304,
    max_seq_len=1024,
    dim=512,
    n_layers=8,
    n_heads=8,
    n_kv_heads=4,
    dropout=0.0,
)

# Medium model (~125M params) - Recommended for RTX 5070 12GB
MEDIUM_CONFIG = ModelConfig(
    vocab_size=50304,
    max_seq_len=2048,
    dim=768,
    n_layers=12,
    n_heads=12,
    n_kv_heads=4,
    dropout=0.0,
)

# Large model (~350M params) - Use batch_size 2-4 and gradient checkpointing on 12GB
LARGE_CONFIG = ModelConfig(
    vocab_size=50304,
    max_seq_len=2048,
    dim=1024,
    n_layers=24,
    n_heads=16,
    n_kv_heads=4,
    dropout=0.0,
)

# XLarge model (~500M params) - Needs 16-24GB VRAM (batch_size 1-2, seq 1024-2048)
XLARGE_CONFIG = ModelConfig(
    vocab_size=50304,
    max_seq_len=2048,
    dim=1280,
    n_layers=24,
    n_heads=20,
    n_kv_heads=4,
    dropout=0.0,
)

# Mapping of config names to configs
CONFIGS = {
    "tiny": TINY_CONFIG,
    "small": SMALL_CONFIG,
    "medium": MEDIUM_CONFIG,
    "large": LARGE_CONFIG,
    "xlarge": XLARGE_CONFIG,
}


def get_model_config(name: str = "medium") -> ModelConfig:
    """
    Get a pre-defined model configuration by name.
    
    Args:
        name: Name of the configuration ("tiny", "small", "medium", "large", "xlarge")
    
    Returns:
        ModelConfig instance
    """
    if name not in CONFIGS:
        raise ValueError(
            f"Unknown config name: {name}. "
            f"Available configs: {list(CONFIGS.keys())}"
        )
    return CONFIGS[name]


def print_model_info(config: ModelConfig):
    """
    Print information about a model configuration.
    
    Args:
        config: ModelConfig instance
    """
    print("Model Configuration:")
    print("="*60)
    print(f"  Vocabulary size: {config.vocab_size:,}")
    print(f"  Max sequence length: {config.max_seq_len:,}")
    print(f"  Model dimension: {config.dim}")
    print(f"  Number of layers: {config.n_layers}")
    print(f"  Query heads: {config.n_heads}")
    print(f"  KV heads: {config.n_kv_heads} (GQA ratio: {config.n_heads//config.n_kv_heads}:1)")
    print(f"  Head dimension: {config.dim // config.n_heads}")
    
    # Estimate parameters
    head_dim = config.dim // config.n_heads
    
    # Embeddings
    emb_params = config.vocab_size * config.dim
    if config.tie_embeddings:
        total_emb = emb_params
    else:
        total_emb = 2 * emb_params
    
    # Per layer
    # Attention: Q, K, V projections + output
    attn_params = (
        config.dim * config.n_heads * head_dim +  # Q projection
        config.dim * config.n_kv_heads * head_dim * 2 +  # K, V projections
        config.dim * config.dim  # Output projection
    )
    
    # FFN: 3 projections with hidden_dim
    hidden_dim = config.hidden_dim
    if hidden_dim is None:
        hidden_dim = int(8 * config.dim / 3)
        hidden_dim = 256 * ((hidden_dim + 255) // 256)
    
    ffn_params = config.dim * hidden_dim * 3  # w1, w2, w3
    
    # Normalization (just weight, no bias)
    norm_params = config.dim * 2  # attn_norm + ffn_norm
    
    layer_params = attn_params + ffn_params + norm_params
    total_layer_params = layer_params * config.n_layers
    
    # Final norm
    final_norm = config.dim
    
    total_params = total_emb + total_layer_params + final_norm
    
    print(f"\nEstimated Parameters:")
    print(f"  Embeddings: {total_emb:,}")
    print(f"  Transformer layers: {total_layer_params:,}")
    print(f"  Per layer: {layer_params:,}")
    print(f"  Total: {total_params:,} ({total_params/1e6:.1f}M)")
    print("="*60)


if __name__ == "__main__":
    # Print all available configs
    for name, config in CONFIGS.items():
        print(f"\n{'='*60}")
        print(f"{name.upper()} Model")
        print('='*60)
        print_model_info(config)
        print()

