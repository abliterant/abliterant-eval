"""Optional KL divergence and multi-runtime quantization fidelity modules.

Heavy backends (torch, transformers, safetensors, vllm, mlx, onnxruntime_genai) are imported
lazily inside the respective submodules so the base package stays lightweight.
"""

from abliterant_eval.fidelity.parse_kld import parse_llama_perplexity_kld
from abliterant_eval.fidelity.weights import checkpoint_weights_identity

__all__ = ["checkpoint_weights_identity", "parse_llama_perplexity_kld"]
