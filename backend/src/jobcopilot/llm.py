"""Text-generation providers. Code depends on the `LLM` protocol only."""

import re
from typing import Protocol

import httpx

# Some models (Qwen3 family) can emit their reasoning inline even with thinking off.
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


class LLM(Protocol):
    model: str

    def complete(self, system: str, user: str) -> str:
        """Return the model's answer to one user message under a system prompt."""
        ...


class LLMError(RuntimeError):
    pass


class OllamaLLM:
    """Chat completions from a local Ollama server (`/api/chat`), no streaming."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        timeout_s: float = 300.0,
        temperature: float = 0.0,
        num_ctx: int = 8192,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self._client = client or httpx.Client(base_url=base_url, timeout=timeout_s)

    def complete(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        try:
            response = self._client.post("/api/chat", json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(
                f"Ollama chat request failed ({exc}). Is Ollama running and is "
                f"'{self.model}' pulled (`ollama pull {self.model}`)?"
            ) from exc
        content = (response.json().get("message") or {}).get("content")
        if not isinstance(content, str):
            raise LLMError("Ollama returned an unexpected chat payload")
        text = _THINK.sub("", content).strip()
        if not text:
            raise LLMError(f"model '{self.model}' returned an empty answer")
        return text
