import asyncio
import inspect

import pytest

from aier.ai import Model, get_model
from aier.ai.providers import OpenAICompletionsModel

OFFICIAL_BASE_URL = "https://api.openai.com/v1"


def test_model_contract_is_minimal_abstract_base() -> None:
    assert inspect.isabstract(Model)
    assert not hasattr(Model, "_convert_tools")
    assert "stream_invoke" in Model.__abstractmethods__
    assert "close" in Model.__abstractmethods__
    assert "model_name" in Model.__abstractmethods__
    assert "provider" in Model.__abstractmethods__


def test_defaults_to_openai_completions_provider_and_official_base_url() -> None:
    model = get_model("gpt-4o", "key")

    assert isinstance(model, OpenAICompletionsModel)
    assert model.model_name == "gpt-4o"
    assert model.provider == "openai-completions"
    assert str(model.client.base_url).rstrip("/") == OFFICIAL_BASE_URL
    asyncio.run(model.close())


def test_openai_alias_is_supported() -> None:
    model = get_model("gpt-4o", "key", provider="openai")

    assert isinstance(model, OpenAICompletionsModel)
    assert model.provider == "openai-completions"
    asyncio.run(model.close())


def test_empty_base_url_falls_back_to_official() -> None:
    model = get_model("gpt-4o", "key", base_url="")

    assert isinstance(model, OpenAICompletionsModel)
    # 空字符串会被 SDK 原样保留，必须转成 None 才能回退到官方地址
    assert str(model.client.base_url).rstrip("/") == OFFICIAL_BASE_URL
    asyncio.run(model.close())


def test_explicit_base_url_is_kept() -> None:
    model = get_model("gpt-4o", "key", base_url="https://example.test/v1")

    assert isinstance(model, OpenAICompletionsModel)
    assert str(model.client.base_url).rstrip("/") == "https://example.test/v1"
    asyncio.run(model.close())


def test_model_name_is_required() -> None:
    with pytest.raises(ValueError, match="model_name"):
        get_model("", "key")


def test_unsupported_provider_is_rejected() -> None:
    with pytest.raises(ValueError, match="Provider"):
        get_model("gpt-4o", "key", provider="anthropic")


def test_model_properties_are_read_only() -> None:
    model = get_model("gpt-4o", "key")
    try:
        with pytest.raises(AttributeError):
            model.model_name = "other"  # type: ignore[misc]
        with pytest.raises(AttributeError):
            model.provider = "other"  # type: ignore[misc]
    finally:
        asyncio.run(model.close())


def test_model_async_context_manager_closes_client() -> None:
    async def scenario() -> bool:
        async with get_model("gpt-4o", "key") as model:
            client = model.client
        return client.is_closed()

    assert asyncio.run(scenario()) is True
