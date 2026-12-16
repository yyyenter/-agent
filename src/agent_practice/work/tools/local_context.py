"""保存本次 EXEC 的资料快照，仅允许分页读取该快照，不访问任意路径。"""

import hashlib
import json
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from agent_practice.work.context import redacted_arguments


CONTEXT_TOOL_NAME = "read_local_context"
RESULT_TOOL_NAME = "read_tool_result"
CONTEXT_ROOT = Path(__file__).resolve().parents[2] / "runtime" / "execution-context"


class ContextRead(BaseModel):
    """通用 JSON Pointer 和字符分页；不枚举旅游业务字段。"""

    model_config = ConfigDict(extra="forbid", strict=True)
    pointer: str = Field(default="", pattern=r"^(?:/(?:[^~/]|~[01])*)*$")
    offset: int = Field(default=0, ge=0)
    max_chars: int = Field(default=4000, ge=1, le=6000)


def context_tool_definition():
    """本地工具由 EXEC 调度，不注册到 MCP 或业务调用计划。"""
    return {"name": CONTEXT_TOOL_NAME,
            "description": "按已给目录直接读取当前任务资料。pointer为空可查看目录，无需先查目录；本轮只发读取工具。",
            "parameters": ContextRead.model_json_schema()}


class ToolResultRead(ContextRead):
    """仅按当前执行器已持有的调用 ID 读取；不接受文件路径。"""

    source_call_id: str = Field(min_length=1)


def result_tool_definition():
    return {"name": RESULT_TOOL_NAME,
            "description": "已有工具返回被摘录时，按source_call_id和JSON Pointer读取本轮或历史完整结果，避免重复MCP查询。",
            "parameters": ToolResultRead.model_json_schema()}


def _page(value, query):
    """JSON Pointer精确寻址和字符分页，供快照与工具原值共用。"""
    if query.pointer:
        for part in query.pointer[1:].split("/"):
            key = part.replace("~1", "/").replace("~0", "~")
            if isinstance(value, list):
                if not key.isascii() or not key.isdecimal() or (len(key) > 1 and key.startswith("0")):
                    raise KeyError(key)
                value = value[int(key)]
            elif isinstance(value, dict):
                value = value[key]
            else:
                raise KeyError(key)
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    if query.offset > len(text):
        return {"error_code": "context_offset_out_of_range"}
    end = min(query.offset + query.max_chars, len(text))
    return {"pointer": query.pointer, "offset": query.offset, "content": text[query.offset:end],
            "total_chars": len(text), "truncated": end < len(text),
            "next_offset": end if end < len(text) else None}


def read_tool_result(arguments, records):
    """只读传入记录的data；原值保持完整，读取失败不能冒充资料不存在。"""
    try:
        query = ToolResultRead.model_validate(arguments)
        matches = [r for r in records if r.get("call_id") == query.source_call_id]
        if not matches:
            return {"error_code": "unknown_tool_result"}
        if any(r.get("data") != matches[0].get("data") for r in matches):
            return {"error_code": "conflicting_tool_result"}
        record = matches[-1]
        if record.get("error_code") or record.get("data") is None:
            return {"error_code": "tool_result_unavailable"}
        return {"source_call_id": query.source_call_id, **_page(redacted_arguments(record["data"]), query)}
    except (ValueError, KeyError, IndexError, TypeError):
        return {"error_code": "invalid_tool_result_request"}


class LocalContext:
    """每次 EXEC 独立、只读的脱敏快照；模型只能选择内部字段，不能选择文件。"""

    def __init__(self, payload):
        CONTEXT_ROOT.mkdir(parents=True, exist_ok=True)
        self.path = CONTEXT_ROOT / f"{uuid4().hex}.json"
        raw = json.dumps(redacted_arguments(payload), ensure_ascii=False, indent=2, allow_nan=False)
        self.path.write_text(raw, encoding="utf-8")
        self.digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        self.manifest = {"ref": self.path.name, "sha256": self.digest,
                         "sections": ["/" + key.replace("~", "~0").replace("/", "~1") for key in payload]}

    def read(self, arguments):
        """返回原文片段和续读位置；引用缺失、参数错误或快照变化时明确报错。"""
        try:
            query = ContextRead.model_validate(arguments)
            raw = self.path.read_text(encoding="utf-8")
            if hashlib.sha256(raw.encode("utf-8")).hexdigest() != self.digest:
                return {"error_code": "context_snapshot_changed"}
            value = json.loads(raw) if query.pointer else self.manifest
            return {"ref": self.path.name, "sha256": self.digest, **_page(value, query)}
        except (ValueError, KeyError, IndexError, TypeError):
            return {"error_code": "invalid_context_request", "available": self.manifest}
        except OSError:
            return {"error_code": "context_file_unavailable"}
