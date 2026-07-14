import json
from collections.abc import Callable
from typing import Any

from agentic_rag_deepseek.tools import grep, list_files, read_file

ToolFunction = Callable[..., Any]

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "列出知识库内匹配 glob 模式的文件，用于发现候选文档。",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "glob 模式，例如 '*.md' 或 '**/*.md'。",
                        "default": "*.md",
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": (
                "在所有 Markdown 文档中逐行搜索不区分大小写的正则表达式，"
                "返回文件名、行号和匹配文本。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "正则表达式或普通关键词。",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "最多返回多少条匹配结果。",
                        "default": 30,
                        "minimum": 1,
                        "maximum": 100,
                    },
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "读取知识库内一个文件的指定连续行范围。通常先 grep，再读取匹配行附近上下文。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "相对于知识库根目录的文件路径。",
                    },
                    "offset": {
                        "type": "integer",
                        "description": "开始行号，从 1 开始。",
                        "default": 1,
                        "minimum": 1,
                    },
                    "limit": {
                        "type": "integer",
                        "description": "最多读取的行数，不能超过 200。",
                        "default": 200,
                        "minimum": 1,
                        "maximum": 200,
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_REGISTRY: dict[str, ToolFunction] = {
    "list_files": list_files,
    "grep": grep,
    "read_file": read_file,
}


def execute_tool(tool_name: str, arguments_json: str) -> str:
    """Execute a requested tool and convert recoverable errors to strings."""

    tool_function = TOOL_REGISTRY.get(tool_name)
    if tool_function is None:
        return f"Error: unknown tool {tool_name!r}."

    try:
        arguments = json.loads(arguments_json)
    except json.JSONDecodeError as exc:
        return f"Error: invalid JSON arguments: {exc.msg}."

    if not isinstance(arguments, dict):
        return "Error: tool arguments must be a JSON object."

    try:
        result = tool_function(**arguments)
    except (
        FileNotFoundError,
        IsADirectoryError,
        NotADirectoryError,
        TypeError,
        UnicodeDecodeError,
        ValueError,
    ) as exc:
        return f"Error: {type(exc).__name__}: {exc}"

    if isinstance(result, str):
        return result
    return json.dumps(result, ensure_ascii=False)
