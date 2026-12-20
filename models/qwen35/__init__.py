"""Qwen3.5 text model written out in plain PyTorch, so the architecture can be changed freely.

Where to look:

    config.py            sizes read from the published config.json
    layers.py            small parts: norms, MLP, rotary position embedding
    attention.py         softmax attention (every 4th layer)
    gated_delta_net.py   linear attention (the other 3 of 4 layers)
    model.py             decoder layer, full model, text generation
    mtp.py               optional head that predicts one token further ahead
    loading.py           loads the published weights (bf16 or 4-bit)

Example:

    from models.qwen35 import load_pretrained

    model = load_pretrained("Qwen/Qwen3.5-4B", load_in_4bit=True)
    logits = model(input_ids)
    output_ids = model.generate(input_ids, max_new_tokens=100)
"""

from models.qwen35.config import Qwen35Config
from models.qwen35.loading import load_pretrained
from models.qwen35.model import Cache, Qwen35ForCausalLM

__all__ = ["Cache", "Qwen35Config", "Qwen35ForCausalLM", "load_pretrained"]
