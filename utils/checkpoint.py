"""
Checkpoint utilities for saving and loading model state.

This module provides functions for saving and loading model checkpoints,
including model state, optimizer state, and training progress.
"""

import torch
import os
from pathlib import Path
from typing import Dict, Any, Optional


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    step: int,
    loss: float,
    config: Dict[str, Any],
    checkpoint_dir: str,
    filename: Optional[str] = None,
    is_best: bool = False,
) -> str:
    """
    Save model checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer state
        scheduler: Learning rate scheduler state
        step: Current training step
        loss: Current loss value
        config: Model and training configuration
        checkpoint_dir: Directory to save checkpoint
        filename: Optional checkpoint filename
        is_best: Whether this is the best model so far
    
    Returns:
        Path to saved checkpoint
    """
    # Create checkpoint directory if it doesn't exist
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Prepare checkpoint dict
    checkpoint = {
        "step": step,
        "loss": loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "model_config": config.get("model_config"),
        "training_config": config.get("training_config"),
    }
    
    # Save as best model if specified
    if is_best:
        best_path = os.path.join(checkpoint_dir, "best_model.pt")
        torch.save(checkpoint, best_path)
        print(f"Saved best model to {best_path}")
        checkpoint_path = best_path
    
    # Always save as latest model (for easy resumption)
    latest_path = os.path.join(checkpoint_dir, "latest_model.pt")
    torch.save(checkpoint, latest_path)
    if not is_best:
        print(f"Saved checkpoint to {latest_path}")
    
    return latest_path if not is_best else checkpoint_path


def load_checkpoint(
    checkpoint_path: str,
    model,
    optimizer = None,
    scheduler = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Load model checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load weights into
        optimizer: Optional optimizer to load state into
        scheduler: Optional scheduler to load state into
        device: Device to load checkpoint on
    
    Returns:
        Dictionary containing checkpoint info (step, loss, etc.)
    """
    print(f"Loading checkpoint from {checkpoint_path}...")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Load model state
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded model weights from step {checkpoint['step']}")
    
    # Load optimizer state if provided
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print("Loaded optimizer state")
    
    # Load scheduler state if provided
    if scheduler is not None and "scheduler_state_dict" in checkpoint and \
       checkpoint["scheduler_state_dict"] is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        print("Loaded scheduler state")
    
    # Return checkpoint info
    return {
        "step": checkpoint.get("step", 0),
        "loss": checkpoint.get("loss", float('inf')),
        "model_config": checkpoint.get("model_config"),
        "training_config": checkpoint.get("training_config"),
    }


def find_latest_checkpoint(checkpoint_dir: str) -> Optional[str]:
    """
    Find the latest checkpoint in a directory.
    
    Args:
        checkpoint_dir: Directory containing checkpoints
    
    Returns:
        Path to latest checkpoint, or None if no checkpoints found
    """
    latest_path = os.path.join(checkpoint_dir, "latest_model.pt")
    
    if os.path.exists(latest_path):
        return latest_path
    
    # If no latest_model.pt, find the checkpoint with highest step number
    checkpoint_dir_path = Path(checkpoint_dir)
    if not checkpoint_dir_path.exists():
        return None
    
    checkpoints = list(checkpoint_dir_path.glob("checkpoint_step_*.pt"))
    
    if not checkpoints:
        return None
    
    # Extract step numbers and find max
    def get_step(path):
        try:
            return int(path.stem.split("_")[-1])
        except:
            return -1
    
    latest = max(checkpoints, key=get_step)
    return str(latest)


def cleanup_old_checkpoints(
    checkpoint_dir: str,
    keep_last_n: int = 5,
    keep_best: bool = True,
):
    """
    Remove old checkpoints, keeping only the most recent ones.
    
    Args:
        checkpoint_dir: Directory containing checkpoints
        keep_last_n: Number of recent checkpoints to keep
        keep_best: Whether to keep the best_model.pt file
    """
    checkpoint_dir_path = Path(checkpoint_dir)
    
    if not checkpoint_dir_path.exists():
        return
    
    # Find all step checkpoints
    checkpoints = list(checkpoint_dir_path.glob("checkpoint_step_*.pt"))
    
    if len(checkpoints) <= keep_last_n:
        return  # Nothing to cleanup
    
    # Sort by modification time (newest first)
    checkpoints.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    
    # Remove old checkpoints
    for checkpoint in checkpoints[keep_last_n:]:
        checkpoint.unlink()
        print(f"Removed old checkpoint: {checkpoint.name}")


def test_checkpoint():
    """Test checkpoint saving and loading."""
    print("Testing checkpoint utilities...")
    print("="*60)
    
    from model.transformer import GPTModel, GPTConfig
    import tempfile
    
    # Create a small model
    config = GPTConfig(
        vocab_size=512,
        max_seq_len=128,
        dim=256,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
    )
    
    model = GPTModel(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    # Create temporary directory for checkpoints
    with tempfile.TemporaryDirectory() as tmpdir:
        print(f"Using temporary directory: {tmpdir}")
        
        # Save checkpoint
        config_dict = {
            "model_config": config.__dict__,
            "training_config": {"lr": 1e-4},
        }
        
        checkpoint_path = save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=None,
            step=100,
            loss=1.234,
            config=config_dict,
            checkpoint_dir=tmpdir,
        )
        
        assert os.path.exists(checkpoint_path)
        print(f"✓ Checkpoint saved")
        
        # Create new model and load checkpoint
        model2 = GPTModel(config)
        optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-4)
        
        checkpoint_info = load_checkpoint(
            checkpoint_path,
            model2,
            optimizer2,
            device="cpu",
        )
        
        assert checkpoint_info["step"] == 100
        assert abs(checkpoint_info["loss"] - 1.234) < 1e-6
        print(f"✓ Checkpoint loaded")
        
        # Verify model weights match
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            assert torch.allclose(p1, p2)
        print(f"✓ Model weights match")
        
        # Test finding latest checkpoint
        latest = find_latest_checkpoint(tmpdir)
        assert latest is not None
        print(f"✓ Found latest checkpoint: {os.path.basename(latest)}")
    
    print("\n✅ All checkpoint tests passed!")


if __name__ == "__main__":
    test_checkpoint()

