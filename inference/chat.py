"""
Interactive chat interface for the GPT model.

This module provides a command-line chat interface for interacting with
the trained model in a conversational manner.
"""

import torch
from typing import List, Dict, Optional
import sys

from .generator import TextGenerator, GenerationConfig
from data.tokenizer import get_tokenizer


class ChatInterface:
    """
    Interactive chat interface for GPT model.
    
    This class provides a command-line interface for chatting with the model,
    maintaining conversation history and supporting various commands.
    """
    
    def __init__(
        self,
        model,
        tokenizer = None,
        device: str = "cuda",
        generation_config: Optional[GenerationConfig] = None,
    ):
        """
        Initialize chat interface.
        
        Args:
            model: Trained GPT model
            tokenizer: Tokenizer instance
            device: Device to run inference on
            generation_config: Configuration for text generation
        """
        self.tokenizer = tokenizer or get_tokenizer()
        self.generator = TextGenerator(model, self.tokenizer, device)
        
        if generation_config is None:
            generation_config = GenerationConfig(
                max_new_tokens=200,
                temperature=0.8,
                top_k=50,
                top_p=0.95,
                do_sample=True,
            )
        self.generation_config = generation_config
        
        self.history: List[Dict[str, str]] = []
        self.system_prompt = None
    
    def set_system_prompt(self, prompt: str):
        """Set a system prompt for the conversation."""
        self.system_prompt = prompt
        print(f"System prompt set: {prompt}")
    
    def clear_history(self):
        """Clear conversation history."""
        self.history = []
        print("Conversation history cleared.")
    
    def chat(self, user_message: str) -> str:
        """
        Send a message and get a response.
        
        Args:
            user_message: User's message
        
        Returns:
            Assistant's response
        """
        # Generate response
        response = self.generator.generate_conversation(
            self.history,
            user_message,
            self.generation_config,
        )
        
        # Update history
        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": response})
        
        return response
    
    def run(self):
        """
        Run the interactive chat interface.
        
        This starts a command-line loop where the user can chat with the model.
        """
        print("="*70)
        print("GPT Chat Interface")
        print("="*70)
        print("\nCommands:")
        print("  /clear  - Clear conversation history")
        print("  /temp <value>  - Set temperature (e.g., /temp 0.7)")
        print("  /tokens <value>  - Set max new tokens (e.g., /tokens 150)")
        print("  /history  - Show conversation history")
        print("  /quit or /exit  - Exit chat")
        print("\nStart chatting! (Press Ctrl+C or type /quit to exit)")
        print("="*70)
        print()
        
        try:
            while True:
                # Get user input
                user_input = input("You: ").strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.startswith("/"):
                    if self._handle_command(user_input):
                        continue
                    else:
                        break
                
                # Generate response
                print("Assistant: ", end="", flush=True)
                response = self.chat(user_input)
                print(response)
                print()
        
        except KeyboardInterrupt:
            print("\n\nChat ended.")
        except Exception as e:
            print(f"\nError: {e}")
            import traceback
            traceback.print_exc()
    
    def _handle_command(self, command: str) -> bool:
        """
        Handle chat commands.
        
        Args:
            command: Command string
        
        Returns:
            True to continue chat, False to exit
        """
        parts = command.split()
        cmd = parts[0].lower()
        
        if cmd in ["/quit", "/exit"]:
            print("Goodbye!")
            return False
        
        elif cmd == "/clear":
            self.clear_history()
        
        elif cmd == "/temp":
            if len(parts) != 2:
                print("Usage: /temp <value>")
            else:
                try:
                    temp = float(parts[1])
                    self.generation_config.temperature = temp
                    print(f"Temperature set to {temp}")
                except ValueError:
                    print("Invalid temperature value")
        
        elif cmd == "/tokens":
            if len(parts) != 2:
                print("Usage: /tokens <value>")
            else:
                try:
                    tokens = int(parts[1])
                    self.generation_config.max_new_tokens = tokens
                    print(f"Max new tokens set to {tokens}")
                except ValueError:
                    print("Invalid token value")
        
        elif cmd == "/history":
            self._print_history()
        
        elif cmd == "/help":
            print("\nCommands:")
            print("  /clear  - Clear conversation history")
            print("  /temp <value>  - Set temperature")
            print("  /tokens <value>  - Set max new tokens")
            print("  /history  - Show conversation history")
            print("  /help  - Show this help message")
            print("  /quit or /exit  - Exit chat")
        
        else:
            print(f"Unknown command: {cmd}")
            print("Type /help for available commands")
        
        print()
        return True
    
    def _print_history(self):
        """Print conversation history."""
        if not self.history:
            print("No conversation history.")
            return
        
        print("\nConversation History:")
        print("-" * 70)
        for i, msg in enumerate(self.history):
            role = msg["role"].capitalize()
            content = msg["content"]
            print(f"{i+1}. {role}: {content}")
            print()
        print("-" * 70)


def main():
    """Main function to run chat interface."""
    import argparse
    from pathlib import Path
    
    parser = argparse.ArgumentParser(description="Chat with GPT model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run on (cuda/cpu)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=200,
        help="Maximum new tokens to generate"
    )
    
    args = parser.parse_args()
    
    # Load model
    print(f"Loading model from {args.checkpoint}...")
    
    try:
        from utils.checkpoint import load_checkpoint
        from model.transformer import GPTModel
        
        checkpoint = torch.load(args.checkpoint, map_location=args.device)
        
        # Create model
        model_config = checkpoint.get("model_config")
        if model_config is None:
            print("Error: Checkpoint does not contain model config")
            return
        
        from config.model_config import ModelConfig
        from model.transformer import GPTConfig
        
        # Convert to GPTConfig
        gpt_config = GPTConfig(**model_config)
        model = GPTModel(gpt_config)
        
        # Load state dict
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        
        print(f"Model loaded successfully!")
        print(f"Parameters: {model.count_parameters():,}")
        
    except Exception as e:
        print(f"Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Create generation config
    gen_config = GenerationConfig(
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=50,
        top_p=0.95,
        do_sample=True,
    )
    
    # Create and run chat interface
    tokenizer = get_tokenizer()
    chat = ChatInterface(
        model=model,
        tokenizer=tokenizer,
        device=args.device,
        generation_config=gen_config,
    )
    
    chat.run()


if __name__ == "__main__":
    main()

