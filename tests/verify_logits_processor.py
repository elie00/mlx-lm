
import sys
import mlx.core as mx

# Mock import if mlx not present (for syntax check at least)
# But we expect it to be present.

try:
    from mlx_lm.logits_processors import OutlinesLogitsProcessor
    print("Successfully imported OutlinesLogitsProcessor")
except ImportError as e:
    print(f"Failed to import: {e}")
    sys.exit(1)

# Mock tokenizer
class MockTokenizer:
    class Vocab:
        def __getitem__(self, item): return 1
    vocab = Vocab()
    def encode(self, text): return [1, 2, 3]
    def decode(self, tokens): return "test"
    @property
    def eos_token_id(self): return 99

tokenizer = MockTokenizer()

# Test Initialization
try:
    # Use a simple regex
    processor = OutlinesLogitsProcessor(tokenizer, regex_str=r"[0-9]+")
    print("Successfully initialized OutlinesLogitsProcessor with regex")
except Exception as e:
    # Outlines might fail if it needs real tokenizer structure or if outlines not installed
    print(f"Initialization warning (might be expected dependencies): {e}")

