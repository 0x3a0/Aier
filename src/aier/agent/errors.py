from ..ai.types import AssistantMessage


class MaxIterationsError(RuntimeError):
    """达到迭代上限时模型仍在请求工具。

    不补发 `run_end`：被截断的运行不能伪装成正常结束。
    """

    def __init__(self, iterations: int, last_message: AssistantMessage | None = None) -> None:
        super().__init__(f"超过最大迭代次数 {iterations}，模型仍在请求工具")
        self.iterations = iterations
        self.last_message = last_message
