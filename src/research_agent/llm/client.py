from typing import Any

from openai import AsyncOpenAI, OpenAIError

from research_agent.config.settings import settings


class LLMClient:
    # Request-level timeout so a slow/unresponsive provider fails fast
    # instead of hanging the whole pipeline (and dropping the UI proxy).
    REQUEST_TIMEOUT = 60.0

    def __init__(
        self, model: str | None = None, base_url: str | None = None, api_key: str | None = None
    ):
        self.model = model or settings.LLM_MODEL
        self.client = AsyncOpenAI(
            api_key=api_key or settings.LLM_API_KEY or "dummy",
            base_url=base_url or settings.LLM_BASE_URL or "https://api.openai.com/v1",
            timeout=self.REQUEST_TIMEOUT,
        )

    async def complete_json(
        self,
        messages: list[dict[str, str]],
        response_schema: dict[str, Any],
        max_tokens: int = 2048,
        temperature: float = 0.3,
        retries: int = 3,
    ) -> dict[str, Any]:
        """Request structured JSON, degrading gracefully across providers.

        Strategy chain (first success wins):
        1. Strict ``json_schema`` response format (best: guaranteed schema).
        2. Loose ``json_object`` mode + ``json.loads`` (for models without
           schema support, e.g. smaller Qwen/distill models on Groq).
        3. Plain completion + extract the first ``{...}`` block and parse it.
        """
        import asyncio

        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                return await self._complete_json_schema(
                    messages, response_schema, max_tokens, temperature
                )
            except (OpenAIError, ValueError) as exc:
                last_error = exc
                try:
                    return await self._complete_json_object(messages, max_tokens, temperature)
                except (OpenAIError, ValueError) as inner:
                    last_error = inner
                if attempt < retries:
                    await asyncio.sleep(2**attempt)
        try:
            return await self._complete_json_raw(messages, max_tokens, temperature)
        except (OpenAIError, ValueError) as exc:
            last_error = exc
        raise RuntimeError(
            f"LLM call failed after {retries} attempts (model={self.model})"
        ) from last_error

    async def _complete_json_schema(
        self,
        messages: list[dict[str, str]],
        response_schema: dict[str, Any],
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        import json

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[m for m in messages],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": response_schema},
            },
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=self.REQUEST_TIMEOUT,
        )
        content = response.choices[0].message.content
        if content is None:
            raise ValueError("LLM returned empty content")
        return json.loads(content)

    async def _complete_json_object(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        import json

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[m for m in messages],
            response_format={"type": "json_object"},
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=self.REQUEST_TIMEOUT,
        )
        content = response.choices[0].message.content
        if content is None:
            raise ValueError("LLM returned empty content")
        return json.loads(content)

    async def _complete_json_raw(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        import json

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[m for m in messages],
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=self.REQUEST_TIMEOUT,
        )
        content = response.choices[0].message.content or ""
        start = content.find("{")
        end = content.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("LLM returned no JSON object")
        return json.loads(content[start : end + 1])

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
                    timeout=self.REQUEST_TIMEOUT,
                )
                return response.choices[0].message.content or ""
            except OpenAIError as exc:
                last_error = exc
                if attempt < retries:
                    await asyncio.sleep(2**attempt)
        raise RuntimeError(f"LLM call failed after {retries} attempts") from last_error
