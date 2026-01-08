"""
Dataset loading and preprocessing for conversational data.

This module handles loading the OpenAssistant Conversations (OASST1) dataset
and preprocessing it for training. The dataset is formatted with special tokens
and packed into sequences for efficient training.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from typing import List, Dict, Optional
import random

from .tokenizer import get_tokenizer, format_conversation


class ConversationalDataset(Dataset):
    """
    Dataset for conversational data with sequence packing.
    
    This dataset loads conversations, formats them with special tokens,
    tokenizes them, and packs them into fixed-length sequences for efficient
    training on GPUs.
    
    Args:
        dataset_name: Name of the HuggingFace dataset
        split: Dataset split (train/validation)
        max_seq_len: Maximum sequence length
        tokenizer: Tokenizer instance
        num_samples: Optional limit on number of samples (for testing)
    """
    
    def __init__(
        self,
        dataset_name: str = "OpenAssistant/oasst1",
        split: str = "train",
        max_seq_len: int = 2048,
        tokenizer = None,
        num_samples: Optional[int] = None,
    ):
        self.max_seq_len = max_seq_len
        self.tokenizer = tokenizer or get_tokenizer()
        
        print(f"Loading dataset {dataset_name} ({split} split)...")
        
        # Load dataset
        dataset = load_dataset(dataset_name, split=split)
        
        if num_samples is not None:
            dataset = dataset.select(range(min(num_samples, len(dataset))))
        
        print(f"Loaded {len(dataset)} conversations")
        
        # Process conversations into packed sequences
        print("Processing and packing conversations...")
        self.sequences = self._process_dataset(dataset)
        
        print(f"Created {len(self.sequences)} packed sequences")
    
    def _process_dataset(self, dataset) -> List[torch.Tensor]:
        """
        Process dataset into packed sequences.
        
        This function converts conversations to token sequences and packs them
        efficiently to minimize padding.
        
        Args:
            dataset: HuggingFace dataset
        
        Returns:
            List of token tensors
        """
        # Group messages into conversations
        conversations = self._build_conversations(dataset)
        
        # Tokenize all conversations
        all_tokens = []
        for conv in conversations:
            tokens = self.tokenizer.encode(conv)
            if len(tokens) > 0:
                all_tokens.append(tokens)
        
        # Pack sequences
        packed_sequences = self._pack_sequences(all_tokens)
        
        return packed_sequences
    
    def _build_conversations(self, dataset) -> List[str]:
        """
        Build conversation strings from the OASST1 dataset.
        
        OASST1 is organized as a tree of messages. We need to extract
        conversation threads (paths from root to leaf).
        
        Args:
            dataset: HuggingFace dataset
        
        Returns:
            List of formatted conversation strings
        """
        # Build message index
        messages_by_id = {}
        for item in dataset:
            msg_id = item['message_id']
            messages_by_id[msg_id] = item
        
        # Find all conversation threads (paths from root to leaf)
        conversations = []
        processed = set()
        
        for item in dataset:
            msg_id = item['message_id']
            
            # Skip if already processed as part of another thread
            if msg_id in processed:
                continue
            
            # Build thread from this message back to root
            thread = []
            current_id = msg_id
            
            while current_id is not None:
                if current_id not in messages_by_id:
                    break
                
                msg = messages_by_id[current_id]
                thread.append({
                    'role': msg['role'],
                    'content': msg['text'],
                })
                processed.add(current_id)
                
                # Move to parent
                current_id = msg.get('parent_id')
            
            # Reverse to get chronological order (root to leaf)
            thread.reverse()
            
            # Format and add conversation
            if len(thread) >= 2:  # At least one exchange
                conv_text = format_conversation(thread, self.tokenizer)
                conversations.append(conv_text)
        
        return conversations
    
    def _pack_sequences(self, token_lists: List[List[int]]) -> List[torch.Tensor]:
        """
        Pack multiple conversations into fixed-length sequences.
        
        This implements a simple greedy packing algorithm to minimize
        wasted tokens due to padding.
        
        Args:
            token_lists: List of token lists
        
        Returns:
            List of packed token tensors
        """
        packed = []
        current_sequence = []
        
        # Sort by length (longest first) for better packing
        sorted_tokens = sorted(token_lists, key=len, reverse=True)
        
        for tokens in sorted_tokens:
            # Skip if too long
            if len(tokens) > self.max_seq_len:
                # Truncate to max_seq_len
                tokens = tokens[:self.max_seq_len]
            
            # If adding this would exceed max length, start new sequence
            if len(current_sequence) + len(tokens) > self.max_seq_len:
                if current_sequence:
                    # Pad current sequence and add to packed
                    # Ensure we don't exceed max_seq_len
                    seq_len = len(current_sequence)
                    if seq_len > self.max_seq_len:
                        current_sequence = current_sequence[:self.max_seq_len]
                    else:
                        current_sequence = current_sequence + [self.tokenizer.pad_token_id] * \
                                         (self.max_seq_len - seq_len)
                    packed.append(torch.tensor(current_sequence, dtype=torch.long))
                
                current_sequence = tokens.copy() if isinstance(tokens, list) else list(tokens)
            else:
                # Add to current sequence
                if current_sequence:
                    # Add EOS token between conversations
                    current_sequence.append(self.tokenizer.eos_token_id)
                current_sequence.extend(tokens)
        
        # Add final sequence
        if current_sequence:
            seq_len = len(current_sequence)
            if seq_len > self.max_seq_len:
                current_sequence = current_sequence[:self.max_seq_len]
            else:
                current_sequence = current_sequence + [self.tokenizer.pad_token_id] * \
                                 (self.max_seq_len - seq_len)
            packed.append(torch.tensor(current_sequence, dtype=torch.long))
        
        # Verify all sequences are exactly max_seq_len
        for i, seq in enumerate(packed):
            assert seq.shape[0] == self.max_seq_len, \
                f"Sequence {i} has length {seq.shape[0]}, expected {self.max_seq_len}"
        
        return packed
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single packed sequence.
        
        Returns:
            Dictionary with:
                - input_ids: Token IDs
                - labels: Labels for language modeling (same as input_ids but with padding ignored)
        """
        tokens = self.sequences[idx]
        
        # Create labels (same as input_ids but mask padding)
        labels = tokens.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100  # Ignore padding in loss
        
        return {
            "input_ids": tokens,
            "labels": labels,
        }


def get_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    """
    Create a DataLoader for the dataset.
    
    Args:
        dataset: Dataset instance
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
        pin_memory: Whether to pin memory for faster GPU transfer
    
    Returns:
        DataLoader instance
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def test_dataset():
    """Test dataset loading and preprocessing."""
    print("Testing dataset...")
    print("="*60)
    
    # Test with small number of samples
    tokenizer = get_tokenizer()
    
    print("\nCreating dataset (10 samples for testing)...")
    dataset = ConversationalDataset(
        dataset_name="OpenAssistant/oasst1",
        split="train",
        max_seq_len=512,
        tokenizer=tokenizer,
        num_samples=10,
    )
    
    print(f"\nDataset size: {len(dataset)}")
    
    # Get first sample
    sample = dataset[0]
    print(f"\nSample keys: {sample.keys()}")
    print(f"Input shape: {sample['input_ids'].shape}")
    print(f"Labels shape: {sample['labels'].shape}")
    
    # Check tokens
    input_ids = sample['input_ids']
    labels = sample['labels']
    
    print(f"\nFirst 20 tokens: {input_ids[:20].tolist()}")
    print(f"Number of padding tokens: {(input_ids == tokenizer.pad_token_id).sum().item()}")
    print(f"Number of non-padding tokens: {(input_ids != tokenizer.pad_token_id).sum().item()}")
    
    # Decode sample
    text = tokenizer.decode(input_ids, skip_special_tokens=False)
    print(f"\nDecoded text (first 200 chars):")
    print(text[:200] + "..." if len(text) > 200 else text)
    
    # Test dataloader
    print("\n" + "="*60)
    print("Testing DataLoader...")
    
    dataloader = get_dataloader(
        dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0,  # Use 0 for testing to avoid multiprocessing issues
    )
    
    batch = next(iter(dataloader))
    print(f"Batch input_ids shape: {batch['input_ids'].shape}")
    print(f"Batch labels shape: {batch['labels'].shape}")
    
    print("\n✅ All dataset tests passed!")


if __name__ == "__main__":
    test_dataset()

