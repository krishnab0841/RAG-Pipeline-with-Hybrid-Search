"""
Ollama LLM client.

Provides an abstraction over the Ollama REST API so the RAG pipeline
doesn't need to know the details of the LLM backend. The model name
is fully configurable via environment variables.
"""

from typing import Optional
import httpx

from app.core.config import settings
from app.core.logging import get_logger
from app.core.exceptions import LLMError

logger = get_logger(__name__)


class OllamaClient:
    """HTTP client for the Ollama LLM API."""

    def __init__(self):
        self._base_url = settings.ollama_base_url
        self._model = settings.ollama_model
        self._timeout = 120.0  # LLM generation can be slow

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> str:
        """
        Generate a response from the Ollama LLM.

        Args:
            prompt: The user prompt (with context).
            system_prompt: Optional system-level instructions.
            temperature: Sampling temperature (low = more deterministic).
            max_tokens: Maximum tokens in the response.

        Returns:
            The generated text response.
        """
        try:
            payload = {
                "model": self._model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                },
            }

            if system_prompt:
                payload["system"] = system_prompt

            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    f"{self._base_url}/api/generate",
                    json=payload,
                )

                if response.status_code != 200:
                    error_text = response.text[:500]
                    raise LLMError(
                        f"Ollama returned status {response.status_code}: {error_text}"
                    )

                data = response.json()
                generated_text = data.get("response", "").strip()

                if not generated_text:
                    raise LLMError("Ollama returned an empty response")

                logger.info(
                    f"LLM generation complete: "
                    f"model={self._model}, "
                    f"tokens={data.get('eval_count', 'N/A')}, "
                    f"duration={data.get('total_duration', 0) / 1e9:.1f}s"
                )

                return generated_text

        except LLMError:
            raise
        except httpx.ConnectError:
            raise LLMError(
                f"Cannot connect to Ollama at {self._base_url}. "
                "Is Ollama running? Start it with: ollama serve"
            )
        except httpx.TimeoutException:
            raise LLMError(
                f"Ollama request timed out after {self._timeout}s. "
                "The model may be loading or the hardware is too slow."
            )
        except Exception as e:
            raise LLMError(f"Ollama generation failed: {e}")

    async def is_available(self) -> bool:
        """Check if Ollama is reachable and the model is available."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self._base_url}/api/tags")
                if resp.status_code == 200:
                    models = [m["name"] for m in resp.json().get("models", [])]
                    return any(self._model in m for m in models)
            return False
        except Exception:
            return False


# Module-level singleton
ollama_client = OllamaClient()
