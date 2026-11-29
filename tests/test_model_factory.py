import asyncio

import pytest

from aier.ai import get_model
from aier.ai.providers import OpenAIModel

OFFICIAL_BASE_URL = "https://api.openai.com/v1"


def test_defaults_to_official_base_url() -> None:
    model = get_model("gpt-4o", "key")

    assert isinstance(model, OpenAIModel)
    assert model.model_name == "gpt-4o"
    assert str(model.client.base_url).rstrip("/") == OFFICIAL_BASE_URL
    asyncio.run(model.close())


def test_empty_base_url_falls_back_to_official() -> None:
    model = get_model("gpt-4o", "key", base_url="")

    assert isinstance(model, OpenAIModel)
    # 空字符串会被 SDK 原样保留，必须转成 None 才能回退到官方地址
    assert str(model.client.base_url).rstrip("/") == OFFICIAL_BASE_URL
    asyncio.run(model.close())


def test_model_name_is_required() -> None:
    with pytest.raises(ValueError, match="model_name"):
        get_model("", "key")


def test_unsupported_format_is_rejected() -> None:
    with pytest.raises(ValueError, match="不支持的 API 格式"):
        get_model("gpt-4o", "key", format="anthropic")
