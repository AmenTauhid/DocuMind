"""LLM client factory — returns a configured ChatAnthropic instance."""

from langchain_anthropic import ChatAnthropic

from src.config import settings


def get_llm(
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> ChatAnthropic:
    """Create a ChatAnthropic LLM client with sensible defaults from config."""
    return ChatAnthropic(
        model=settings.llm_model,
        api_key=settings.anthropic_api_key,
        temperature=temperature if temperature is not None else settings.llm_temperature,
        max_tokens=max_tokens if max_tokens is not None else settings.llm_max_tokens,
    )
