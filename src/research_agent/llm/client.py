from typing import Any

from openai import AsyncOpenAI, OpenAIError

from research_agent.config.settings import settings


class LLMClient:
    def __init__(
        self, model: str | None = None, base_url: str | None = None, api_key: str | None = None
    ):
        self.model = model or settings.LLM_MODEL
        self.client = AsyncOpenAI(
            api_key=api_key or settings.LLM_API_KEY or "dummy",
            base_url=base_url or settings.LLM_BASE_URL or "https://api.openai.com/v1",
        )

    async def complete_json(
        self,
        messages: list[dict[str, str]],
        response_schema: dict[str, Any],
        max_tokens: int = 2048,
        temperature: float = 0.3,
        retries: int = 3,
    ) -> dict[str, Any]:
        import asyncio

        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[m for m in messages],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {"name": "response", "schema": response_schema},
                    },
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                content = response.choices[0].message.content
                if content is None:
                    raise ValueError("LLM returned empty content")
                return __import__("json").loads(content)
            except OpenAIError as exc:
                last_error = exc
                if attempt < retries:
                    await asyncio.sleep(2**attempt)
        raise RuntimeError(f"LLM call failed after {retries} attempts") from last_error

    async def complete_text(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.5,
        retries: int = 3,
    ) -> str:
        import asyncio

        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[m for m in messages],
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                return response.choices[0].message.content or ""
            except OpenAIError as exc:
                last_error = exc
                if attempt < retries:
                    await asyncio.sleep(2**attempt)
        raise RuntimeError(f"LLM call failed after {retries} attempts") from last_error
