from types import SimpleNamespace
from typing import Any


class FakeCompletions:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = iter(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        snapshot = dict(kwargs)
        snapshot["messages"] = list(kwargs["messages"])
        self.calls.append(snapshot)
        return next(self._responses)


class FakeChat:
    def __init__(self, completions: FakeCompletions) -> None:
        self._completions = completions

    @property
    def completions(self) -> FakeCompletions:
        return self._completions


class FakeClient:
    def __init__(self, responses: list[Any]) -> None:
        self.completions = FakeCompletions(responses)
        self._chat = FakeChat(self.completions)

    @property
    def chat(self) -> FakeChat:
        return self._chat


def make_tool_response(
    *,
    tool_name: str,
    arguments_json: str,
    tool_call_id: str = "call_1",
    prompt_tokens: int = 10,
    completion_tokens: int = 4,
) -> Any:
    tool_call = SimpleNamespace(
        id=tool_call_id,
        function=SimpleNamespace(name=tool_name, arguments=arguments_json),
    )
    message = SimpleNamespace(content=None, tool_calls=[tool_call])
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
    )


def make_text_response(
    content: str | None,
    *,
    prompt_tokens: int = 20,
    completion_tokens: int = 6,
) -> Any:
    message = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
    )
