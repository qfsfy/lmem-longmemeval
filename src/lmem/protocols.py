"""Protocol identifiers shared by the CLI, saved configuration and connection editor."""
from typing import Literal, get_args

LLMProtocol = Literal["mock", "openai", "openai_responses", "anthropic", "gemini", "ollama"]
EmbeddingTier = Literal["none", "openai", "gemini", "ollama", "small", "qwen4b", "qwen8b",
                        "zhipu", "onnx", "onnx_sub", "auto", "fastembed"]

LLM_PROTOCOLS = get_args(LLMProtocol)
EMBED_TIERS = get_args(EmbeddingTier)
API_EMBED_TIERS = ("openai", "gemini", "ollama")
