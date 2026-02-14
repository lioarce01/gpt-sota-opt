"""
Tokenizer utilities for the GPT model.

We use the GPT-2 tokenizer from HuggingFace, which has a vocabulary size of 50257.
We pad it to 50304 (divisible by 64) for efficiency on modern GPUs.
"""

from transformers import GPT2TokenizerFast
from typing import Dict, List


# Special tokens for conversation formatting
SPECIAL_TOKENS = {
    "bos_token": "<|endoftext|>",
    "eos_token": "<|endoftext|>",
    "pad_token": "<|pad|>",
    "user_token": "<|user|>",
    "assistant_token": "<|assistant|>",
}


def get_tokenizer(cache_dir: str = None) -> GPT2TokenizerFast:
    """
    Get the GPT-2 tokenizer with special tokens added.
    
    Args:
        cache_dir: Optional cache directory for tokenizer files
    
    Returns:
        GPT2TokenizerFast with special tokens
    """
    tokenizer = GPT2TokenizerFast.from_pretrained(
        "gpt2",
        cache_dir=cache_dir,
    )
    
    # Add special tokens
    special_tokens_dict = {
        "pad_token": SPECIAL_TOKENS["pad_token"],
        "additional_special_tokens": [
            SPECIAL_TOKENS["user_token"],
            SPECIAL_TOKENS["assistant_token"],
        ],
    }
    
    num_added = tokenizer.add_special_tokens(special_tokens_dict)
    
    # Vocab size should now be 50257 (GPT-2) + 3 (pad, user, assistant) = 50260
    # We pad to 50304 for efficiency (divisible by 64)
    target_vocab_size = 50304
    current_vocab_size = len(tokenizer)
    
    if current_vocab_size < target_vocab_size:
        # Add padding tokens to reach target vocab size
        num_pad_tokens = target_vocab_size - current_vocab_size
        new_tokens = [f"<|pad{i}|>" for i in range(num_pad_tokens)]
        tokenizer.add_tokens(new_tokens)
    
    assert len(tokenizer) == target_vocab_size, \
        f"Tokenizer vocab size is {len(tokenizer)}, expected {target_vocab_size}"
    
    # GPT-2 default is 1024. Set high so encoding long conversations (e.g. 10k+ tokens) doesn't warn.
    # Dataset packing still truncates to the model's max_seq_len when building sequences.
    tokenizer.model_max_length = 1_000_000
    
    return tokenizer


def format_conversation(
    messages: List[Dict[str, str]],
    tokenizer: GPT2TokenizerFast,
) -> str:
    """
    Format a conversation into a single string with special tokens.
    
    Format:
        <|user|>Hello!<|endoftext|><|assistant|>Hi there!<|endoftext|>
    
    Args:
        messages: List of message dicts with 'role' and 'content' keys
        tokenizer: Tokenizer instance
    
    Returns:
        Formatted conversation string
    """
    formatted_parts = []
    
    for message in messages:
        role = message["role"]
        content = message["content"]
        
        if role == "user":
            formatted_parts.append(f"{SPECIAL_TOKENS['user_token']}{content}")
        elif role == "assistant":
            formatted_parts.append(f"{SPECIAL_TOKENS['assistant_token']}{content}")
        else:
            # Skip other roles (system, etc.)
            continue
    
    # Join with EOS token between messages
    conversation = tokenizer.eos_token.join(formatted_parts)
    
    # Add final EOS token
    conversation += tokenizer.eos_token
    
    return conversation


def test_tokenizer():
    """Test tokenizer functionality."""
    print("Testing tokenizer...")
    print("="*60)
    
    tokenizer = get_tokenizer()
    
    print(f"Tokenizer vocabulary size: {len(tokenizer)}")
    print(f"BOS token: '{tokenizer.bos_token}' (ID: {tokenizer.bos_token_id})")
    print(f"EOS token: '{tokenizer.eos_token}' (ID: {tokenizer.eos_token_id})")
    print(f"PAD token: '{tokenizer.pad_token}' (ID: {tokenizer.pad_token_id})")
    
    # Test special tokens
    user_token_id = tokenizer.convert_tokens_to_ids(SPECIAL_TOKENS["user_token"])
    assistant_token_id = tokenizer.convert_tokens_to_ids(SPECIAL_TOKENS["assistant_token"])
    
    print(f"User token: '{SPECIAL_TOKENS['user_token']}' (ID: {user_token_id})")
    print(f"Assistant token: '{SPECIAL_TOKENS['assistant_token']}' (ID: {assistant_token_id})")
    
    # Test conversation formatting
    print("\n" + "="*60)
    print("Testing conversation formatting...")
    
    messages = [
        {"role": "user", "content": "Hello! How are you?"},
        {"role": "assistant", "content": "I'm doing great! How can I help you today?"},
        {"role": "user", "content": "Tell me about AI."},
        {"role": "assistant", "content": "AI is fascinating! It's the field of..."},
    ]
    
    conversation = format_conversation(messages, tokenizer)
    print(f"\nFormatted conversation:")
    print(conversation[:200] + "..." if len(conversation) > 200 else conversation)
    
    # Tokenize
    tokens = tokenizer.encode(conversation)
    print(f"\nNumber of tokens: {len(tokens)}")
    print(f"First 20 tokens: {tokens[:20]}")
    
    # Decode back
    decoded = tokenizer.decode(tokens)
    print(f"\nDecoded (first 100 chars): {decoded[:100]}...")
    
    # Test batch encoding
    print("\n" + "="*60)
    print("Testing batch encoding...")
    
    texts = [
        "Hello world!",
        "This is a longer text that should be tokenized properly.",
        "Short."
    ]
    
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=20,
        return_tensors="pt"
    )
    
    print(f"Batch shape: {encoded['input_ids'].shape}")
    print(f"Attention mask shape: {encoded['attention_mask'].shape}")
    
    print("\n✅ All tokenizer tests passed!")


if __name__ == "__main__":
    test_tokenizer()

