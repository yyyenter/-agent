"""校验并执行带参数引用的 MCP 调用计划。"""

import asyncio
import json
import re
from collections.abc import Callable
from ipaddress import ip_address
from graphlib import CycleError, TopologicalSorter
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, JsonValue


class ArgumentBinding(BaseModel):
    """从上游工具结果读取一项下游参数。"""

    model_config = ConfigDict(extra="forbid")

    argument: str = Field(min_length=1)
    source_call_id: str = Field(min_length=1)
    pointer: str = Field(
        pattern=r"^(?:/(?:[^~/]|~[01])*)*$",
        description="上游结果中的 JSON Pointer，例如 /results/0/url",
    )


class PlannedCall(BaseModel):
    """计划中的工具调用及其参数来源。"""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    tool: str = Field(min_length=1, description="本次模型请求中的 MCP 工具别名")
    arguments: dict[str, JsonValue] = Field(default_factory=dict, max_length=16)
    bindings: list[ArgumentBinding] = Field(default_factory=list, max_length=8)


class ToolPlan(BaseModel):
    """一轮模型请求提交的有限工具调用集合。"""

    model_config = ConfigDict(extra="forbid")

    calls: list[PlannedCall] = Field(min_length=1, max_length=8)


TOOL_PLAN_NAME = "run_mcp_tool_plan"
_TAVILY_SEARCH = {"tavily_search", "tavily-search"}
TAVILY_EXTRACT_TOOLS = {"tavily_extract", "tavily-extract"}
_GEOCODE_TOOL = "maps_geo"
_DRIVING_TOOL = "maps_direction_driving"
_PLACE_SEARCH_TOOL = "maps_text_search"

# 仅重试明确允许重复提交的查询。发现的其他工具依然可以调用一次。
RETRYABLE_QUERY_TOOLS = {
    f"amap__{name}" for name in {
        _PLACE_SEARCH_TOOL, _GEOCODE_TOOL, _DRIVING_TOOL, "maps_weather", "maps_search_detail",
        "maps_poi_detail", "maps_direction_walking", "maps_direction_bicycling",
        "maps_direction_cycling", "maps_direction_transit_integrated", "maps_direction_transit",
    }
} | {f"tavily__{name}" for name in _TAVILY_SEARCH | TAVILY_EXTRACT_TOOLS}


def tool_plan_definition(tools):
    """把本次会话里存在的已知关系交给模型，并声明调用计划的格式。"""
    aliases: dict[str, list[str]] = {}
    for alias, tool in sorted(tools.items()):
        aliases.setdefault(tool.name, []).append(alias)

    def names(native_names):
        """查询指定原生名称在当前会话中的别名。"""
        return ", ".join(alias for name in sorted(native_names) for alias in aliases.get(name, []))

    hints = []
    geo = names({_GEOCODE_TOOL})
    drive = names({_DRIVING_TOOL})
    search = names(_TAVILY_SEARCH)
    extract = names(TAVILY_EXTRACT_TOOLS)
    places = names({_PLACE_SEARCH_TOOL})
    if geo and drive:
        hints.append(f"{geo} 的已确认坐标可填入 {drive} 的 origin 或 destination。常见结果路径 /results/0/location 或 /geocodes/0/location。")
    if search and extract:
        hints.append(f"{search} 的 /results/0/url 可绑定到 {extract} 的 urls，程序会转换为列表。")
    if places and search:
        hints.append(f"{places} 的具体景点名称（如 /pois/0/name）可绑定到 {search} 的 query。")
    return {
        "name": TOOL_PLAN_NAME,
        "description": "提交一组 MCP 调用。参数缺失且可从指定前序调用获得时，用 bindings 引用实际输出。" + "".join(hints),
        "parameters": ToolPlan.model_json_schema(),
    }


def _structured_result(data):
    """拆开旧工具返回的单条文本信封，得到可按路径读取的数据。"""
    if not isinstance(data, dict) or set(data) != {"content"}:
        return data
    items = data["content"]
    if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
        return data
    item = items[0]
    text = item.get("text")
    return json.loads(text) if item.get("type") == "text" and isinstance(text, str) else data


def _resolve_pointer(data, pointer: str):
    """按 JSON Pointer 从上游结果中读取指定字段。"""
    if not pointer:
        return data
    if not pointer.startswith("/"):
        raise ValueError("JSON Pointer 必须以 / 开头")
    for token in pointer[1:].split("/"):
        key = token.replace("~1", "/").replace("~0", "~")
        if isinstance(data, list) and key.isascii() and key.isdecimal():
            data = data[int(key)]
        elif isinstance(data, dict):
            data = data[key]
        else:
            raise ValueError("结果路径无法解析")
    return data


def is_public_web_url(value: object) -> bool:
    """检查提取工具的 URL 形态，拒绝本地名称及非全局 IP 字面量。"""
    if not isinstance(value, str) or any(c.isspace() or c == "\\" for c in value):
        return False
    try:
        parsed = urlsplit(value)
        host = (parsed.hostname or "").rstrip(".").lower()
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"} or not host or parsed.username is not None or parsed.password is not None:
        return False
    if host.endswith((".localhost", ".local", ".internal", ".test", ".invalid", ".onion")):
        return False
    try:
        return ip_address(host).is_global
    except ValueError:
        # 排除非完整域名及替代形式的 IPv4 字面量。
        return "." in host and not re.fullmatch(r"(?:0x[0-9a-f]+|[0-9]+)(?:\.(?:0x[0-9a-f]+|[0-9]+))*", host)


def _allowed_binding(source: str, target: str, binding: ArgumentBinding) -> bool:
    """校验工具配对、目标参数和允许读取的上游路径。"""
    pointer = binding.pointer
    if source in _TAVILY_SEARCH and target in TAVILY_EXTRACT_TOOLS and binding.argument == "urls":
        return re.fullmatch(r"/results/[0-9]+/url", pointer) is not None
    if source == _GEOCODE_TOOL and target == _DRIVING_TOOL and binding.argument in {"origin", "destination"}:
        return re.fullmatch(r"(?:/result)?/(?:results|geocodes)/0/location", pointer) is not None
    if source == _PLACE_SEARCH_TOOL and target in _TAVILY_SEARCH and binding.argument == "query":
        return re.fullmatch(r"(?:/result)?/(?:pois|items)/[0-9]+/name", pointer) is not None
    return False


def _binding_value(argument: str, value, source_data):
    """为已批准的绑定校验实际结果，并转换成目标参数的类型。"""
    if argument == "urls":
        if not is_public_web_url(value):
            raise ValueError("搜索结果没有可提取的 HTTP URL")
        return [value]
    if argument in {"origin", "destination"}:
        payload = source_data.get("result", source_data) if isinstance(source_data, dict) else {}
        candidates = payload.get("geocodes", payload.get("results")) if isinstance(payload, dict) else None
        if isinstance(candidates, list) and len(candidates) > 1:
            raise ValueError("地理编码返回多个候选，需确认地点后再规划路线")
        if not isinstance(value, str):
            raise ValueError("地理编码结果不是坐标字符串")
        longitude, latitude = map(float, value.split(","))
        if not (-180 <= longitude <= 180 and -90 <= latitude <= 90):
            raise ValueError("地理编码结果超出坐标范围")
    if argument == "query" and (not isinstance(value, str) or not value.strip()):
        raise ValueError("景点检索结果没有可用的名称")
    if value is None:
        raise ValueError("结果字段为空")
    return value


async def execute_tool_plan(
    plan: ToolPlan, tools, invoke, *, parent_call_id: str, on_result: Callable[[dict], None] | None = None,
):
    """先校验依赖图，再并发执行。每条调用结束时通知调用方保存结果。"""
    calls = {call.call_id: call for call in plan.calls}
    if len(calls) != len(plan.calls):
        raise ValueError("计划中有重复调用 ID")
    graph = TopologicalSorter()
    for call in plan.calls:
        if call.tool not in tools:
            raise ValueError(f"计划包含未发现的工具 {call.tool}")
        arguments = set(call.arguments)
        for binding in call.bindings:
            if binding.argument in arguments:
                raise ValueError(f"参数 {binding.argument} 被重复赋值")
            if binding.source_call_id not in calls:
                raise ValueError(f"未知的上游调用 {binding.source_call_id}")
            upstream_tool = calls[binding.source_call_id].tool
            if upstream_tool not in tools or not _allowed_binding(
                tools[upstream_tool].name, tools[call.tool].name, binding
            ):
                raise ValueError("未批准的工具参数绑定")
            arguments.add(binding.argument)
        graph.add(call.call_id, *(binding.source_call_id for binding in call.bindings))
    try:
        graph.prepare()
    except CycleError as exc:
        raise ValueError("计划中存在循环依赖") from exc

    records = {}

    async def run(call: PlannedCall):
        """从已完成调用绑定参数，执行当前调用或记录依赖失败。"""
        call_id = f"{parent_call_id}/{call.call_id}"
        arguments = dict(call.arguments)
        try:
            for binding in call.bindings:
                upstream = records[binding.source_call_id]
                if upstream["error_code"] is not None:
                    raise ValueError(f"上游调用 {binding.source_call_id} 失败")
                source_data = _structured_result(upstream["data"])
                value = _resolve_pointer(source_data, binding.pointer)
                arguments[binding.argument] = _binding_value(binding.argument, value, source_data)
        except (ValueError, KeyError, IndexError, OverflowError):
            record = {
                "call_id": call_id,
                "tool": call.tool,
                "arguments": arguments,
                "data": None,
                "error_code": "tool_dependency_failed",
                "attempt_count": 0,
            }
        else:
            record = await invoke({"id": call_id, "name": call.tool, "args": arguments})
        if on_result is not None:
            on_result(record)
        return record

    while graph.is_active():
        ready = graph.get_ready()
        batch = await asyncio.gather(*(run(calls[call_id]) for call_id in ready))
        records.update(zip(ready, batch))
        graph.done(*ready)
    return list(records.values())
