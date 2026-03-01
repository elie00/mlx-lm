
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import time
from typing import List, Dict
from .trainer import TrainingArgs, iterate_batches, default_loss, evaluate, grad_checkpoint
from .datasets import CacheDataset

class DPODataset:
    def __init__(self, data: List[Dict], tokenizer):
        self._data = data
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        return self._data[idx]

    def process(self, sample):
        # Format: {"chosen": [...], "rejected": [...]} or {"prompt": ..., "chosen": ..., "rejected": ...}
        # We need to tokenize both chosen and rejected.
        # We assume chat format or completion format.
        
        # Simplification: Assume completion format with 'chosen' and 'rejected' keys
        # or 'prompt' + 'chosen'/'rejected'
        
        def tokenize(text):
            return self.tokenizer.encode(text)

        # Logic to handle prompt + response vs just messages
        # DPO typically needs logprobs of (outcome | prompt).
        # We mask the prompt tokens in the loss usually.
        
        # Let's assume input is {"chosen": "full text", "rejected": "full text"} 
        # OR {"prompt": "...", "chosen": "...", "rejected": "..."}
        
        # Ideally, we follow HuggingFace TRL format:
        # prompt, chosen, rejected
        
        prompt = sample.get("prompt", "")
        chosen = sample["chosen"]
        rejected = sample["rejected"]
        
        if isinstance(chosen, list): # Chat format
             # Apply template
             chosen_text = self.tokenizer.apply_chat_template(chosen, tokenize=False)
             rejected_text = self.tokenizer.apply_chat_template(rejected, tokenize=False)
             prompt_text = self.tokenizer.apply_chat_template(prompt, tokenize=False) if prompt else ""
        else:
             chosen_text = prompt + chosen
             rejected_text = prompt + rejected
             prompt_text = prompt

        chosen_tokens = self.tokenizer.encode(chosen_text) + [self.tokenizer.eos_token_id]
        rejected_tokens = self.tokenizer.encode(rejected_text) + [self.tokenizer.eos_token_id]
        
        # We need prompt length to mask
        prompt_tokens = self.tokenizer.encode(prompt_text)
        prompt_len = len(prompt_tokens)
        
        return (chosen_tokens, rejected_tokens, prompt_len)

def dpo_loss(model, ref_model, batch, beta=0.1):
    # Batch is list of (chosen_tokens, rejected_tokens, prompt_len)
    # We need to pad and batch them.
    # But logic here is per-batch mx.array?
    # No, iterate_batches yields mx.array padded.
    
    # We need custom collator logic or handle it in `train`.
    # Let's assume we receive a batch of indices.
    pass

def train_dpo(
    model,
    ref_model,
    optimizer,
    train_dataset,
    val_dataset,
    args: TrainingArgs = TrainingArgs(),
    beta: float = 0.1
):
    # ... Similar to trainer.train but with DPO loss ...
    pass
