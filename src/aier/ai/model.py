from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable
from types import TracebackType
from typing import Self

from .types import AssistantMessageEvent, Context, ModelOptions


class Model(ABC):
    """所有 Provider 的模型运行句柄的抽象基类。"""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """绑定的模型标识。"""

    @property
    @abstractmethod
    def provider(self) -> str:
        """所属 Provider 的规范名称。"""

    @abstractmethod
    def stream_invoke(
        self, context: Context, options: ModelOptions | None = None
    ) -> AsyncGenerator[AssistantMessageEvent]:
        """返回异步事件流；提前停止时调用方应显式关闭流。"""

    @abstractmethod
    async def close(self) -> None:
        """关闭由模型自行创建的底层客户端。"""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close()


#: 各 Provider 的构造函数签名：模型名、密钥、可选的接口地址。
type ProviderFactory = Callable[[str, str, str | None], Model]


def get_model(
    model_name: str,
    api_key: str,
    *,
    base_url: str | None = None,
    provider: str = "openai-completions",
) -> Model:
    """创建模型实例；网络调用通过异步 stream_invoke 发起。

    `model_name` 与 `api_key` 是必填项，其余参数有可用默认值：`base_url` 缺省走官方地址，
    `provider` 缺省为 openai-completions（支持 `openai` 简短别名）。
    框架不读取环境变量，配置由调用方提供。
    """
    if not model_name:
        raise ValueError("model_name 不可为空：请指定要使用的模型名")

    factories = _provider_factories()
    factory = factories.get(provider)
    if factory is None:
        supported = "、".join(factories)
        raise ValueError(f"不支持的 Provider：{provider}；当前支持：{supported}")

    return factory(model_name, api_key, base_url or None)


def _provider_factories() -> dict[str, ProviderFactory]:
    # 延迟导入，避免契约定义与具体 Provider 实现形成循环依赖。
    from .providers import OpenAICompletionsModel

    return {
        "openai-completions": OpenAICompletionsModel,
        "openai": OpenAICompletionsModel,
    }
