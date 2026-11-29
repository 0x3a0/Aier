from collections.abc import Callable

from .providers import LLMModel, OpenAIModel

#: 各 provider 的构造函数签名。用 Callable 而非 type[LLMModel]，
#: 因为抽象基类本身不可实例化，type[LLMModel] 无法表达「可调用」。
type ProviderFactory = Callable[[str, str, str | None], LLMModel]

_API_PROVIDERS_: dict[str, ProviderFactory] = {
    "openai": OpenAIModel,
}


def get_model(
    model_name: str,
    api_key: str,
    *,
    base_url: str | None = None,
    format: str = "openai",
) -> LLMModel:
    """创建模型实例；网络调用通过异步 stream_invoke 发起。

    `model_name` 与 `api_key` 是必填项，其余参数有可用默认值：`base_url` 缺省走官方地址，
    `format` 缺省为 openai。框架不读取环境变量，配置由调用方提供。
    """
    if not model_name:
        raise ValueError("model_name 不可为空：请指定要使用的模型名")

    api_factory = _API_PROVIDERS_.get(format)
    if api_factory is None:
        supported = "、".join(_API_PROVIDERS_)
        raise ValueError(f"不支持的 API 格式：{format}；当前支持：{supported}")

    return api_factory(model_name, api_key, base_url or None)
