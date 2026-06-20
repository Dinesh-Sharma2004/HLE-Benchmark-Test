import os
import time
import asyncio
import random
import logging
from typing import Dict, Any, Optional
import httpx
from eval_framework.providers.base import BaseProvider
from eval_framework.schemas.response import ModelResponse, TokenUsage

logger = logging.getLogger("eval_framework")

# Cost in USD per 1,000,000 tokens
PRICING_MAP = {
    "google/gemini-2.5-flash": {"input": 0.075, "output": 0.3},
    "openai/gpt-oss-120b": {"input": 2.0, "output": 8.0},
    "qwen/qwen3-next-80b-a3b-instruct": {"input": 0.4, "output": 0.4},
    "meta-llama/llama-3.3-70b-instruct": {"input": 0.12, "output": 0.4},
    "nvidia/nemotron-nano-9b-v2": {"input": 0.07, "output": 0.07},
    "liquid/lfm-2.5-1.2b-thinking": {"input": 0.15, "output": 0.6},

}

DEFAULT_PRICING = {"input": 0.5, "output": 1.5}

class OpenRouterProvider(BaseProvider):
    def __init__(self, api_key: Optional[str] = None, retries: int = 5):
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        self.retries = retries
        self.url = "https://openrouter.ai/api/v1/chat/completions"

    async def generate(self, model: str, prompt: str, temperature: float = 0.0, max_tokens: int = 1024) -> ModelResponse:
        if not self.api_key:
            raise ValueError("OpenRouter API key is missing. Set the OPENROUTER_API_KEY environment variable.")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/cais/hle",
            "X-Title": "LLM Evaluation Framework"
        }

        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        base_delay = 1.0
        async with httpx.AsyncClient(timeout=60.0) as client:
            for attempt in range(self.retries):
                start_time = time.time()
                try:
                    response = await client.post(self.url, headers=headers, json=payload)
                    latency_ms = (time.time() - start_time) * 1000.0

                    if response.status_code == 200:
                        data = response.json()
                        choices = data.get("choices", [])
                        if not choices:
                            raise ValueError("OpenRouter response has no choices.")

                        prediction = choices[0].get("message", {}).get("content", "") or ""

                        usage_data = data.get("usage", {})
                        
                        prompt_tokens = usage_data.get("prompt_tokens", 0)
                        completion_tokens = usage_data.get("completion_tokens", 0)
                        total_tokens = usage_data.get("total_tokens", prompt_tokens + completion_tokens)

                        token_usage = TokenUsage(
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            total_tokens=total_tokens
                        )

                        # Cost calculation
                        if model.endswith(":free"):
                            pricing = {"input": 0.0, "output": 0.0}
                        else:
                            base_model = model.replace(":free", "")
                            pricing = PRICING_MAP.get(base_model, DEFAULT_PRICING)
                            
                        cost_usd = (
                            (prompt_tokens / 1_000_000.0) * pricing["input"] +
                            (completion_tokens / 1_000_000.0) * pricing["output"]
                        )


                        return ModelResponse(
                            prediction=prediction,
                            token_usage=token_usage,
                            latency_ms=latency_ms,
                            cost_usd=cost_usd
                        )

                    elif response.status_code == 429:
                        retry_after = response.headers.get("Retry-After")
                        if retry_after:
                            try:
                                wait_time = float(retry_after)
                            except ValueError:
                                wait_time = base_delay * (2 ** attempt) + random.uniform(0, 1)
                        else:
                            wait_time = base_delay * (2 ** attempt) + random.uniform(0, 1)

                        logger.warning(
                            f"Rate limited (429) for model {model}. Retrying after {wait_time:.2f}s (Attempt {attempt+1}/{self.retries})."
                        )
                        await asyncio.sleep(wait_time)

                    elif response.status_code >= 500:
                        wait_time = base_delay * (2 ** attempt) + random.uniform(0, 1)
                        logger.warning(
                            f"Server error ({response.status_code}) for model {model}. Retrying after {wait_time:.2f}s (Attempt {attempt+1}/{self.retries})."
                        )
                        await asyncio.sleep(wait_time)

                    else:
                        # Non-retryable HTTP error
                        raise httpx.HTTPStatusError(
                            f"HTTP Error {response.status_code}: {response.text}",
                            request=response.request,
                            response=response
                        )

                except httpx.RequestError as exc:
                    wait_time = base_delay * (2 ** attempt) + random.uniform(0, 1)
                    logger.warning(
                        f"Request exception for model {model}: {exc}. Retrying after {wait_time:.2f}s (Attempt {attempt+1}/{self.retries})."
                    )
                    if attempt == self.retries - 1:
                        raise exc
                    await asyncio.sleep(wait_time)

            raise Exception(f"Failed to get response from OpenRouter after {self.retries} attempts.")
