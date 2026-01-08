"""
Text generation script for GPT model.

Usage:
    python generate.py --checkpoint checkpoints/best_model.pt --prompt "Hello, how are you?"
    python generate.py --checkpoint checkpoints/best_model.pt --interactive
"""

import argparse
import torch

from model.transformer import GPTModel, GPTConfig
from data.tokenizer import get_tokenizer
from inference.generator import TextGenerator, GenerationConfig
from inference.chat import ChatInterface


def main():
    parser = argparse.ArgumentParser(description="Generate text with GPT model")
    
    # Model
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    
    # Generation mode
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start interactive chat mode"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        help="Text prompt for generation"
    )
    
    # Generation parameters
    parser.add_argument("--max_tokens", type=int, default=200, help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=50, help="Top-k sampling")
    parser.add_argument("--top_p", type=float, default=0.95, help="Top-p (nucleus) sampling")
    parser.add_argument("--no_sample", action="store_true", help="Use greedy decoding instead of sampling")
    
    # Device
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run on"
    )
    
    args = parser.parse_args()
    
    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    
    # Create model
    model_config_dict = checkpoint.get('model_config')
    if model_config_dict is None:
        print("Error: Checkpoint does not contain model config")
        return
    
    gpt_config = GPTConfig(**model_config_dict)
    model = GPTModel(gpt_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Model loaded successfully!")
    print(f"Parameters: {model.count_parameters():,}")
    print(f"Training step: {checkpoint.get('step', 'unknown')}")
    
    # Load tokenizer
    tokenizer = get_tokenizer()
    
    # Create generation config
    gen_config = GenerationConfig(
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k if not args.no_sample else None,
        top_p=args.top_p if not args.no_sample else None,
        do_sample=not args.no_sample,
    )
    
    # Interactive chat mode
    if args.interactive:
        print("\nStarting interactive chat mode...")
        chat = ChatInterface(
            model=model,
            tokenizer=tokenizer,
            device=args.device,
            generation_config=gen_config,
        )
        chat.run()
    
    # Single prompt generation
    elif args.prompt:
        print("\n" + "="*70)
        print("PROMPT:")
        print(args.prompt)
        print("\n" + "="*70)
        print("GENERATED:")
        
        generator = TextGenerator(model, tokenizer, args.device)
        generated = generator.generate(args.prompt, gen_config)
        
        print(generated)
        print("="*70)
    
    else:
        print("\nError: Please specify either --interactive or --prompt")
        print("Examples:")
        print("  python generate.py --checkpoint checkpoints/best_model.pt --interactive")
        print("  python generate.py --checkpoint checkpoints/best_model.pt --prompt 'Hello!'")


if __name__ == "__main__":
    main()

