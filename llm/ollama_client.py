"""Evidence-constrained local Ollama client."""

from __future__ import annotations

import json
from urllib.parse import urlparse
import urllib.request

from commodity_rag.config import AppSettings
from commodity_rag.utils.logger import logger


LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class OllamaClient:
    """Call a local Ollama endpoint.

    This client deliberately accepts only localhost URLs. It is an offline local
    model runner, not a hosted API integration.
    """

    def __init__(self, config: AppSettings) -> None:
        self.config = config

    def query(self, prompt: str, system_prompt: str | None = None) -> str | None:
        if not self.config.llm.enabled:
            return None

        parsed = urlparse(self.config.llm.api_url)
        if parsed.hostname not in LOCAL_HOSTS:
            logger.warning("Refusing non-local Ollama URL: %s", self.config.llm.api_url)
            return None

        url = f"{self.config.llm.api_url.rstrip('/')}/chat/completions"
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.config.llm.model_name,
            "messages": messages,
            "temperature": 0.1,
            "stream": False,
        }
        try:
            request = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=self.config.llm.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
            return str(data["choices"][0]["message"]["content"]).strip()
        except Exception as exc:
            logger.warning(
                "Local Ollama query failed (%s, model=%s): %s. Falling back to deterministic synthesis.",
                self.config.llm.api_url,
                self.config.llm.model_name,
                exc,
            )
            return None
