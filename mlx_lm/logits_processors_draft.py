
import mlx.core as mx
from outlines.fsm.guide import RegexGuide, JSONGuide
from outlines.fsm.json_schema import build_regex_from_schema

class OutlinesLogitsProcessor:
    def __init__(self, tokenizer, schema_str=None, regex_str=None):
        self.tokenizer = tokenizer
        
        # Outlines components
        if schema_str:
            regex_str = build_regex_from_schema(schema_str)
        
        if regex_str:
            self.guide = RegexGuide(regex_str, tokenizer) 
            self.state = self.guide.get_initial_state()
        else:
            self.guide = None
            
    def __call__(self, tokens, logits):
        if not self.guide:
            return logits

        # Get allowed tokens from outlines guide
        # Outlines expects the full sequence usually or updates state step by step.
        # Here we need to be careful about state management.
        # In mlx-lm, logits processors are called per step.
        
        # We need to map tokens to the format outlines expects.
        # Typically outlines `get_next_instruction` takes state and existing seq.
        
        # Simplified Logic (needs verification with outlines API):
        allowed_tokens = self.guide.get_next_instruction(self.state).allowed_tokens
        
        # Apply mask
        mask = mx.full(logits.shape, -float('inf'))
        mask[allowed_tokens] = 0
        return logits + mask
        
        # Update state for next step (this part is tricky in functional logits processor)
        # We might need to keep state in the processor instance and hope it's not reused strictly across beams without care.
        # For greedy/sampling, it might be fine if we update state here or in a separate callback.
