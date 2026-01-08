"""
Text generation utilities for the GPT model.

This module provides functions for generating text using the trained model,
including various sampling strategies (greedy, top-k, top-p, temperature).
"""

import torch
import torch.nn as nn
from typing import Optional, List, Union
from dataclasses import dataclass


@dataclass
class GenerationConfig:
    """
    Configuration for text generation.
    
    Args:
        max_new_tokens: Maximum number of tokens to generate
        temperature: Sampling temperature (higher = more random)
        top_k: Keep only top k tokens with highest probability
        top_p: Keep tokens with cumulative probability >= top_p (nucleus sampling)
        do_sample: Whether to use sampling (True) or greedy decoding (False)
        repetition_penalty: Penalty for repeating tokens (1.0 = no penalty)
        num_beams: Number of beams for beam search (1 = no beam search)
    """
    max_new_tokens: int = 100
    temperature: float = 0.8
    top_k: Optional[int] = 50
    top_p: Optional[float] = 0.95
    do_sample: bool = True
    repetition_penalty: float = 1.0
    num_beams: int = 1
    

class TextGenerator:
    """
    Text generator for GPT models.
    
    This class provides high-level generation methods with various
    sampling strategies.
    """
    
    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        device: str = "cuda",
    ):
        """
        Initialize text generator.
        
        Args:
            model: GPT model
            tokenizer: Tokenizer instance
            device: Device to run generation on
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        
        # Move model to device and set to eval mode
        self.model.to(device)
        self.model.eval()
    
    @torch.no_grad()
    def generate(
        self,
        prompt: Union[str, List[str]],
        config: Optional[GenerationConfig] = None,
        stop_strings: Optional[List[str]] = None,
    ) -> Union[str, List[str]]:
        """
        Generate text from a prompt.
        
        Args:
            prompt: Input prompt (string or list of strings)
            config: Generation configuration
            stop_strings: Optional list of strings to stop generation
        
        Returns:
            Generated text (string or list of strings)
        """
        if config is None:
            config = GenerationConfig()
        
        # Handle single prompt
        is_single = isinstance(prompt, str)
        if is_single:
            prompt = [prompt]
        
        # Tokenize prompts
        encoded = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.model.config.max_seq_len - config.max_new_tokens,
        )
        
        input_ids = encoded["input_ids"].to(self.device)
        
        # Generate
        output_ids = self._generate_tokens(input_ids, config)
        
        # Decode
        generated_texts = []
        for i, output in enumerate(output_ids):
            # Remove prompt tokens
            prompt_len = input_ids[i].ne(self.tokenizer.pad_token_id).sum().item()
            generated = output[prompt_len:]
            
            # Decode
            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            
            # Apply stop strings
            if stop_strings:
                for stop_str in stop_strings:
                    if stop_str in text:
                        text = text[:text.index(stop_str)]
            
            generated_texts.append(text)
        
        return generated_texts[0] if is_single else generated_texts
    
    def _generate_tokens(
        self,
        input_ids: torch.Tensor,
        config: GenerationConfig,
    ) -> torch.Tensor:
        """
        Generate tokens using the model.
        
        Args:
            input_ids: Input token IDs (batch_size, seq_len)
            config: Generation configuration
        
        Returns:
            Generated token IDs (batch_size, seq_len + max_new_tokens)
        """
        batch_size = input_ids.shape[0]
        
        # Track which sequences are finished
        unfinished = torch.ones(batch_size, dtype=torch.bool, device=self.device)
        
        for _ in range(config.max_new_tokens):
            # Stop if all sequences are finished
            if not unfinished.any():
                break
            
            # Crop to max sequence length
            input_ids_crop = input_ids if input_ids.size(1) <= self.model.config.max_seq_len \
                            else input_ids[:, -self.model.config.max_seq_len:]
            
            # Forward pass
            logits, _ = self.model(input_ids_crop, return_loss=False)
            
            # Get logits for the last token
            logits = logits[:, -1, :]  # (batch_size, vocab_size)
            
            # Apply repetition penalty
            if config.repetition_penalty != 1.0:
                logits = self._apply_repetition_penalty(
                    logits, input_ids, config.repetition_penalty
                )
            
            # Sample next token
            if config.do_sample:
                next_token = self._sample_token(logits, config)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            
            # Update unfinished sequences
            # Mark as finished if EOS token is generated
            next_token = next_token * unfinished.unsqueeze(-1)
            next_token = next_token + (self.tokenizer.eos_token_id * ~unfinished).unsqueeze(-1)
            unfinished = unfinished & (next_token.squeeze(-1) != self.tokenizer.eos_token_id)
            
            # Append to sequence
            input_ids = torch.cat([input_ids, next_token], dim=1)
        
        return input_ids
    
    def _sample_token(
        self,
        logits: torch.Tensor,
        config: GenerationConfig,
    ) -> torch.Tensor:
        """
        Sample next token from logits.
        
        Args:
            logits: Logits from model (batch_size, vocab_size)
            config: Generation configuration
        
        Returns:
            Sampled token IDs (batch_size, 1)
        """
        # Apply temperature
        logits = logits / config.temperature
        
        # Apply top-k filtering
        if config.top_k is not None and config.top_k > 0:
            indices_to_remove = logits < torch.topk(logits, config.top_k)[0][..., -1, None]
            logits = logits.masked_fill(indices_to_remove, -float('Inf'))
        
        # Apply top-p (nucleus) filtering
        if config.top_p is not None and config.top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(
                torch.softmax(sorted_logits, dim=-1), dim=-1
            )
            
            # Remove tokens with cumulative probability above top_p
            sorted_indices_to_remove = cumulative_probs > config.top_p
            # Keep at least one token
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            
            # Scatter to original indexing
            indices_to_remove = sorted_indices_to_remove.scatter(
                1, sorted_indices, sorted_indices_to_remove
            )
            logits = logits.masked_fill(indices_to_remove, -float('Inf'))
        
        # Sample from the distribution
        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        
        return next_token
    
    def _apply_repetition_penalty(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        penalty: float,
    ) -> torch.Tensor:
        """
        Apply repetition penalty to logits.
        
        Args:
            logits: Logits from model (batch_size, vocab_size)
            input_ids: Input token IDs (batch_size, seq_len)
            penalty: Repetition penalty (> 1.0 = less repetition)
        
        Returns:
            Modified logits
        """
        # For each token in input, reduce its logit
        for i in range(input_ids.shape[0]):
            for token_id in set(input_ids[i].tolist()):
                # If logit > 0, divide by penalty; if < 0, multiply by penalty
                if logits[i, token_id] > 0:
                    logits[i, token_id] /= penalty
                else:
                    logits[i, token_id] *= penalty
        
        return logits
    
    def generate_conversation(
        self,
        history: List[dict],
        user_message: str,
        config: Optional[GenerationConfig] = None,
    ) -> str:
        """
        Generate a response in a conversation.
        
        Args:
            history: List of message dicts with 'role' and 'content' keys
            user_message: New user message
            config: Generation configuration
        
        Returns:
            Assistant's response
        """
        from data.tokenizer import format_conversation, SPECIAL_TOKENS
        
        # Add user message to history
        messages = history + [{"role": "user", "content": user_message}]
        
        # Format conversation
        prompt = format_conversation(messages, self.tokenizer)
        
        # Add assistant token to prompt generation
        prompt += SPECIAL_TOKENS["assistant_token"]
        
        # Generate response
        if config is None:
            config = GenerationConfig()
        
        # Stop at end of text or user token
        stop_strings = [
            self.tokenizer.eos_token,
            SPECIAL_TOKENS["user_token"],
        ]
        
        response = self.generate(prompt, config, stop_strings=stop_strings)
        
        return response.strip()


def test_generator():
    """Test text generation (requires a trained model)."""
    print("Testing text generator...")
    print("="*60)
    
    from model.transformer import GPTModel, GPTConfig
    from data.tokenizer import get_tokenizer
    
    # Create small model for testing
    config = GPTConfig(
        vocab_size=50304,
        max_seq_len=128,
        dim=256,
        n_layers=4,
        n_heads=8,
        n_kv_heads=4,
    )
    
    model = GPTModel(config)
    tokenizer = get_tokenizer()
    
    print("Created model and tokenizer")
    print(f"Model parameters: {model.count_parameters():,}")
    
    # Create generator
    generator = TextGenerator(model, tokenizer, device="cpu")
    
    # Test generation (will be random since model is untrained)
    print("\nTesting generation (untrained model, outputs will be random)...")
    
    gen_config = GenerationConfig(
        max_new_tokens=20,
        temperature=0.8,
        top_k=50,
        do_sample=True,
    )
    
    prompt = "Hello, how are you?"
    print(f"Prompt: {prompt}")
    
    generated = generator.generate(prompt, gen_config)
    print(f"Generated: {generated}")
    
    # Test batch generation
    print("\nTesting batch generation...")
    prompts = [
        "What is AI?",
        "Tell me a joke.",
    ]
    
    generated_batch = generator.generate(prompts, gen_config)
    for prompt, gen in zip(prompts, generated_batch):
        print(f"Prompt: {prompt}")
        print(f"Generated: {gen}")
        print()
    
    print("✅ Generator tests completed!")
    print("Note: Outputs are random because model is untrained.")


if __name__ == "__main__":
    test_generator()

