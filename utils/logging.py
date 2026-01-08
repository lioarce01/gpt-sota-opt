"""
Logging utilities for training.

This module provides logging functionality including Weights & Biases
integration and console logging.
"""

import os
import sys
from typing import Dict, Any, Optional
import time


class Logger:
    """
    Logger for training metrics.
    
    Supports console logging and Weights & Biases integration.
    """
    
    def __init__(
        self,
        use_wandb: bool = True,
        wandb_project: Optional[str] = None,
        wandb_run_name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize logger.
        
        Args:
            use_wandb: Whether to use Weights & Biases
            wandb_project: W&B project name
            wandb_run_name: W&B run name
            config: Configuration dict to log
        """
        self.use_wandb = use_wandb
        self.wandb_run = None
        
        if use_wandb:
            try:
                import wandb
                self.wandb = wandb
                
                # Initialize W&B
                self.wandb_run = wandb.init(
                    project=wandb_project or "gpt-training",
                    name=wandb_run_name,
                    config=config,
                )
                
                print(f"Initialized Weights & Biases: {wandb_project}/{wandb_run_name}")
            except ImportError:
                print("Warning: wandb not installed. Install with: pip install wandb")
                self.use_wandb = False
            except Exception as e:
                print(f"Warning: Failed to initialize wandb: {e}")
                self.use_wandb = False
    
    def log(self, metrics: Dict[str, Any], step: Optional[int] = None):
        """
        Log metrics.
        
        Args:
            metrics: Dictionary of metrics to log
            step: Optional step number
        """
        # Console logging
        log_str = f"Step {step}: " if step is not None else ""
        log_str += ", ".join([f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" 
                              for k, v in metrics.items()])
        print(log_str)
        
        # W&B logging
        if self.use_wandb and self.wandb_run is not None:
            self.wandb.log(metrics, step=step)
    
    def log_model(self, model_path: str):
        """
        Log model artifact to W&B.
        
        Args:
            model_path: Path to model checkpoint
        """
        if self.use_wandb and self.wandb_run is not None:
            try:
                artifact = self.wandb.Artifact(
                    name=f"model-{self.wandb_run.id}",
                    type="model",
                )
                artifact.add_file(model_path)
                self.wandb.log_artifact(artifact)
            except Exception as e:
                print(f"Warning: Failed to log model to W&B: {e}")
    
    def finish(self):
        """Finish logging and cleanup."""
        if self.use_wandb and self.wandb_run is not None:
            self.wandb.finish()


def setup_logger(
    use_wandb: bool = True,
    wandb_project: str = "gpt-training",
    wandb_run_name: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Logger:
    """
    Setup logger with default settings.
    
    Args:
        use_wandb: Whether to use Weights & Biases
        wandb_project: W&B project name
        wandb_run_name: W&B run name
        config: Configuration to log
    
    Returns:
        Logger instance
    """
    return Logger(
        use_wandb=use_wandb,
        wandb_project=wandb_project,
        wandb_run_name=wandb_run_name,
        config=config,
    )


class AverageMeter:
    """
    Computes and stores the average and current value.
    
    Useful for tracking metrics over time.
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all statistics."""
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        """
        Update meter with new value.
        
        Args:
            val: New value
            n: Number of samples (for batch averaging)
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0


class Timer:
    """Simple timer for tracking elapsed time."""
    
    def __init__(self):
        self.start_time = time.time()
        self.last_time = self.start_time
    
    def reset(self):
        """Reset timer."""
        self.start_time = time.time()
        self.last_time = self.start_time
    
    def elapsed(self) -> float:
        """Get elapsed time since start."""
        return time.time() - self.start_time
    
    def lap(self) -> float:
        """Get elapsed time since last lap and reset lap timer."""
        current_time = time.time()
        elapsed = current_time - self.last_time
        self.last_time = current_time
        return elapsed


def format_time(seconds: float) -> str:
    """
    Format seconds into human-readable string.
    
    Args:
        seconds: Time in seconds
    
    Returns:
        Formatted string (e.g., "1h 23m 45s")
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


if __name__ == "__main__":
    # Test logger
    print("Testing logger...")
    
    logger = setup_logger(use_wandb=False)
    
    # Test logging
    logger.log({"loss": 1.234, "lr": 0.001}, step=0)
    logger.log({"loss": 0.987, "lr": 0.0009}, step=1)
    
    # Test average meter
    meter = AverageMeter()
    for i in range(10):
        meter.update(i * 0.1)
    
    print(f"Average: {meter.avg:.4f}")
    
    # Test timer
    timer = Timer()
    time.sleep(0.1)
    print(f"Elapsed: {format_time(timer.elapsed())}")
    
    logger.finish()
    print("✅ Logger tests passed!")

