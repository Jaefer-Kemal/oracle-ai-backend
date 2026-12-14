"""Text generation through official APIs only.

Order: Google (Gemma by default, via the official Gemini API) first, then OpenRouter
as a backup. Embeddings and reranking are not here; they use Cohere (services.py).
"""
import logging
from typing import Optional

import httpx

import config

logger = logging.getLogger("oracle.llm")


class LLMError(RuntimeError):
    """Raised when every configured provider failed."""


class GoogleProvider:
    name = "google"

    def __init__(self) -> None:
        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(
            api_key=config.GOOGLE_API_KEY,
            http_options=types.HttpOptions(timeout=config.LLM_TIMEOUT_SECONDS * 1000),
        )

    def generate(self, prompt: str, *, max_tokens: int, temperature: float) -> str:
        # Gemma models do not accept a separate system instruction, so the whole
        # instruction set travels inside the prompt. This also works for Gemini models.
        response = self._client.models.generate_content(
            model=config.GOOGLE_MODEL,
            contents=prompt,
            config=self._types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )
        return (response.text or "").strip()


class OpenRouterProvider:
    name = "openrouter"
    url = "https://openrouter.ai/api/v1/chat/completions"

    def generate(self, prompt: str, *, max_tokens: int, temperature: float) -> str:
        response = httpx.post(
            self.url,
            headers={
                "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
                "HTTP-Referer": config.OPENROUTER_SITE_URL,
                "X-Title": "Oracle AI",
            },
            json={
                "model": config.OPENROUTER_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
            timeout=config.LLM_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"OpenRouter returned no choices: {str(data)[:200]}")
        return (choices[0].get("message", {}).get("content") or "").strip()


class LLM:
    def __init__(self) -> None:
        self.providers = []
        if config.GOOGLE_API_KEY:
            self.providers.append(GoogleProvider())
        if config.OPENROUTER_API_KEY:
            self.providers.append(OpenRouterProvider())
        self.last_provider: Optional[str] = None

    @property
    def configured(self) -> bool:
        return bool(self.providers)

    def generate(self, prompt: str, *, max_tokens: int = 700, temperature: float = 0.3) -> str:
        errors = []
        for provider in self.providers:
            try:
                text = provider.generate(prompt, max_tokens=max_tokens, temperature=temperature)
                if text:
                    self.last_provider = provider.name
                    return text
                errors.append(f"{provider.name}: empty response")
            except Exception as exc:  # network errors, quota errors, bad responses
                logger.warning("LLM provider %s failed: %s", provider.name, exc)
                errors.append(f"{provider.name}: {type(exc).__name__}")
        raise LLMError("; ".join(errors) or "No LLM provider configured")
