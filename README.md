# Modern GPT Architecture (2025-2026)

A production-ready GPT implementation with state-of-the-art optimizations: GQA, FlashAttention-2, RMSNorm, SwiGLU, and RoPE.

## Key Features

- **Grouped Query Attention (GQA)**: 25-30% faster inference, 66% smaller KV cache
- **FlashAttention-2**: 2-4x faster attention via PyTorch SDPA
- **RMSNorm**: 10-15% faster than LayerNorm
- **SwiGLU**: Better feed-forward performance
- **RoPE**: Superior position encoding
- **Mixed Precision**: BF16/FP16 training support
- **Gradient Checkpointing**: Train on 12GB VRAM

## Model Sizes

| Size | Parameters | Layers | VRAM (training) | Notes |
|------|-----------|--------|-----------------|--------|
| Tiny | ~10M | 4 | 2GB | Quick tests |
| Small | ~50M | 8 | 4GB | 2-3 hrs |
| Medium | ~125M | 12 | 10GB | Best for 12GB (standard config) |
| Large | ~350M | 24 | 12GB* | Use `large_12gb` training config |
| XLarge | ~500M | 24 | 16-24GB | Needs more VRAM or batch_size=1 |

\* Large on 12GB: use `--training_config large_12gb` (batch_size 2, gradient checkpointing).

## Quick Start

### Installation

```bash
# Install PyTorch with CUDA 12.8 for RTX 5070
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

# Install dependencies
pip install transformers datasets accelerate wandb numpy tqdm pyyaml
```

### Training

```bash
# Fast training (2-3 hours, good quality)
python train.py --model_config small --training_config dev --max_steps 2000 --no_wandb

# Production training (12-24 hours, excellent quality)
python train.py --model_config medium --training_config standard

# Quick test (30 minutes)
python train.py --model_config tiny --training_config test --num_samples 100 --no_wandb

# Bigger model: 350M params on 12GB VRAM
python train.py --model_config large --training_config large_12gb --no_wandb

# 500M params (needs 16-24GB VRAM; reduce batch_size if OOM)
python train.py --model_config xlarge --training_config large_12gb --batch_size 1 --no_wandb
```

### Generation

```bash
# Interactive chat
python generate.py --checkpoint checkpoints/best_model.pt --interactive

# Single prompt
python generate.py --checkpoint checkpoints/best_model.pt --prompt "Hello!"
```

## Architecture

```
Input → Token Embeddings
    ↓
[Transformer Block x N]
│  RMSNorm
│  → GQA + RoPE + FlashAttention
│  → Residual
│  RMSNorm  
│  → SwiGLU FFN
│  → Residual
    ↓
Final RMSNorm → LM Head → Output
```

## Why These Optimizations?

**GQA (3:1 ratio)**: Shares KV heads among query heads. Faster than Multi-Head Attention with minimal quality loss.

**FlashAttention-2**: Memory-efficient attention via tiling. Enables longer sequences with less memory.

**RMSNorm**: Simpler normalization without centering. Faster and more stable than LayerNorm.

**SwiGLU**: Gated activation (Swish + GLU). Consistently outperforms GELU in transformers.

**RoPE**: Rotary position embeddings. Better extrapolation to longer sequences than learned positions.

## Dataset

**OpenAssistant Conversations (OASST1)**
- 88K+ human conversations
- High-quality assistant responses
- Formatted with `<|user|>` and `<|assistant|>` tokens

## Configuration

### Model Configs (`config/model_config.py`)

```python
from config.model_config import get_model_config

config = get_model_config("medium")  # tiny, small, medium, large
```

### Training Configs (`config/training_config.py`)

```python
from config.training_config import get_training_config

config = get_training_config("standard")  # test, dev, standard, high_throughput
```

## Expected Performance

**Training (RTX 5070 12GB)**
- Throughput: 6,000-7,000 tokens/sec
- Batch size: 8 (effective: 128 with gradient accumulation)
- Memory: 9-10GB VRAM with BF16

**Inference**
- Single sequence: 30-50 tokens/sec
- Batch (8): 10-15 tokens/sec per sequence

## Testing Components

```bash
python -m model.transformer    # Test model
python -m model.attention      # Test GQA
python -m data.dataset         # Test dataset
```

## Project Structure

```
gpt/
├── model/           # Architecture (GQA, RoPE, RMSNorm, SwiGLU)
├── training/        # Training loop, optimizer, scheduler
├── data/            # Dataset & tokenizer
├── inference/       # Generation & chat
├── config/          # Model & training configs
├── utils/           # Logging & checkpoints
├── train.py         # Training entry point
└── generate.py      # Generation entry point
```

## Training Tips

**For fast results (1-2 hours)**:
```bash
python train.py --model_config small --max_steps 2000
```

**For best quality (12-24 hours)**:
```bash
python train.py --model_config medium --max_steps 20000
```

**If you have VRAM issues**:
- Reduce batch size: `--batch_size 4`
- Use smaller model: `--model_config small`
- Gradient checkpointing is enabled by default

## References

- **GQA**: Ainslie et al., 2023 - Training Generalized Multi-Query Transformer Models
- **FlashAttention-2**: Dao, 2023
- **RoPE**: Su et al., 2021 - RoFormer
- **RMSNorm**: Zhang & Sennrich, 2019
- **SwiGLU**: Shazeer, 2020 - GLU Variants Improve Transformer
- **LLaMA**: Touvron et al., 2023 - Architecture inspiration

## Educational Features

Every module includes:
- Detailed docstrings with theory
- Mathematical formulations
- Paper references
- Inline comments
- Shape annotations

## Next Steps

1. **Train**: Start with small model (2-3 hours)
2. **Generate**: Test the trained model
3. **Experiment**: Try different configs
4. **Scale**: Use same code for larger models

## Additional Documentation

- `SETUP.md` - Detailed installation and troubleshooting
- `PROJECT_SUMMARY.md` - Complete implementation overview
- Inline code documentation in all modules

## Requirements

- Python 3.12+
- NVIDIA GPU with 12GB+ VRAM (RTX 5070, RTX 3060, etc.)
- CUDA 12.8+ driver (version 570+)
- 32GB RAM recommended

---

**Built for education and research** | Modern architecture with clean, documented code
