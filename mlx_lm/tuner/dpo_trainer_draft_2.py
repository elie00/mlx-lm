
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import time
from typing import List, Dict, Tuple
from pathlib import Path
from functools import partial

from .trainer import TrainingArgs, evaluate, grad_checkpoint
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
        # We need chosen/rejected pairs.
        # We handle chat templates or direct text.
        
        prompt = sample.get("prompt", "")
        chosen = sample["chosen"]
        rejected = sample["rejected"]
        
        # Check if chat format
        if isinstance(chosen, list): 
             # Apply template to get full text
             chosen_text = self.tokenizer.apply_chat_template(chosen, tokenize=False)
             rejected_text = self.tokenizer.apply_chat_template(rejected, tokenize=False)
             
             # Extract prompt if not explicit, usually prompt is part of messages
             # DPO masking usually means masking everything but the last assistant message.
             # Simplification: use prompt if provided or try to infer from common prefix?
             # For now require explicit separate prompt or use explicit Prompt key.
             
             prompt_text = convert_chat(prompt) if isinstance(prompt, list) else prompt
        else:
             # Completion format
             chosen_text = prompt + chosen
             rejected_text = prompt + rejected
             prompt_text = prompt

        chosen_tokens = self.tokenizer.encode(chosen_text) + [self.tokenizer.eos_token_id]
        rejected_tokens = self.tokenizer.encode(rejected_text) + [self.tokenizer.eos_token_id]
        prompt_tokens = self.tokenizer.encode(prompt_text)
        
        return (chosen_tokens, rejected_tokens, len(prompt_tokens))

def iterate_dpo_batches(dataset, batch_size, max_seq_length, loop=False, comm_group=None):
    # Specialized iterator for DPO triplets
    # Yields: (batch_chosen, batch_rejected, batch_lens)
    
    indices = np.arange(len(dataset))
    while True:
        np.random.shuffle(indices)
        for i in range(0, len(indices), batch_size):
            batch_indices = indices[i:i+batch_size]
            batch = [dataset[j] for j in batch_indices]
            
            # Post-processing: padding
            # batch is list of (chosen_toks, rejected_toks, prompt_len)
            
            # We need to pad chosen and rejected separately
            chosen = [x[0] for x in batch]
            rejected = [x[1] for x in batch]
            prompt_lens = [x[2] for x in batch]
            
            # Pad
            max_l_c = max(len(x) for x in chosen)
            max_l_r = max(len(x) for x in rejected)
            max_l = max(max_l_c, max_l_r)
            max_l = min(max_l, max_seq_length)
            
            batch_c = np.zeros((len(batch), max_l), dtype=np.int32)
            batch_r = np.zeros((len(batch), max_l), dtype=np.int32)
            
            for j in range(len(batch)):
                 c = chosen[j][:max_l]
                 r = rejected[j][:max_l]
                 batch_c[j, :len(c)] = c
                 batch_r[j, :len(r)] = r
                 
            yield mx.array(batch_c), mx.array(batch_r), mx.array(prompt_lens)
        
        if not loop:
            break

def dpo_loss(logits, targets, lengths, prompt_lens, beta=0.1):
    # Calculate logprobs for specific tokens
    # logits: [B, L, V]
    # targets: [B, L]
    
    # Shift targets 
    # Usually: inputs=batch[:, :-1], targets=batch[:, 1:] in AR training.
    # Here logits correspond to input [:-1]. Target is input [1:].
    
    # We need to extract logprobs of the target tokens.
    # mx.gather or take_along_axis equivalent.
    
    # Efficient logprobs extraction:
    # log_softmax(logits) -> gather(targets)
    
    # log_p = gather(log_softmax(logits), targets)
    pass
    
    
# ... (Full implementation requires careful porting of DPO loss logic) ...
# I will output the final file directly.
