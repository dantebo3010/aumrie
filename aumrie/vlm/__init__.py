"""OpenAI-compatible VLM client (local llama.cpp / Ollama / vLLM first)."""

from .client import (
    FakeVLMClient,
    OpenAICompatClient,
    VLMClient,
    VLMConfig,
    VLMError,
    VLMReply,
    client_from_env,
    image_to_data_url,
    response_format,
)

__all__ = [
    "FakeVLMClient",
    "OpenAICompatClient",
    "VLMClient",
    "VLMConfig",
    "VLMError",
    "VLMReply",
    "client_from_env",
    "image_to_data_url",
    "response_format",
]
