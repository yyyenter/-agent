"""用已连接的高德 MCP 会话执行驾车路线子图。"""

from __future__ import annotations

import asyncio
import json
from typing import TypedDict

import httpx
from jsonschema import SchemaError, ValidationError, validate
from langgraph.graph import END, START, StateGraph
from mcp import ClientSessionGroup, types
from mcp.shared.exceptions import MCPError
from agent_practice.work.config import optional_timeout
from agent_practice.work.tools.MCP import wait_for_tool_slot

_ROUTE_TOOL_TIMEOUT = optional_timeout("PRACTICE_ROUTE_TOOL_TIMEOUT")


class GeocodeResult(TypedDict):
    """单个起点或终点的坐标解析结果。"""

    location: str | None
    error: str | None


class RouteState(TypedDict, total=False):
    """并行路线示例的输入、中间坐标及最终路线。"""

    origin: str
    destination: str
    city: str
    origin_lookup: GeocodeResult
    destination_lookup: GeocodeResult
    route: dict | None
    route_error: str | None


def _coordinate(value: object) -> str | None:
    """验证经纬度字符串并转换为工具可接受的坐标。"""
    if not isinstance(value, str):
        return None
    try:
        longitude, latitude = (float(part) for part in value.split(","))
    except ValueError:
        return None
    if -180 <= longitude <= 180 and -90 <= latitude <= 90:
        return f"{longitude},{latitude}"
    return None


def _amap_payload(result: types.CallToolResult) -> dict:
    """读取高德响应的 JSON 资料，识别 MCP 和业务错误。"""
    texts = [item.text for item in result.content if isinstance(item, types.TextContent)]
    if result.is_error:
        raise ValueError(texts[0] if texts else "高德 MCP 工具报告执行失败")

    payload = result.structured_content
    if payload is None and len(texts) == 1:
        payload = json.loads(texts[0])
    if isinstance(payload, dict):
        payload = payload.get("result", payload)
    if not isinstance(payload, dict):
        raise ValueError("高德 MCP 未返回可读取的 JSON 对象")
    if payload.get("status") in ("0", 0):
        raise ValueError(str(payload.get("info") or "高德接口报告查询失败"))
    return payload


def build_route_graph(group: ClientSessionGroup):
    """用已发现的工具构建路线调度图，由两个分支分别写入坐标。"""

    async def call_amap(tool_name: str, arguments: dict) -> dict:
        """按原生工具名查找别名、校验参数，默认等待完成，可显式配置时限。"""
        matches = [(name, tool) for name, tool in group.tools.items() if tool.name == tool_name]
        if len(matches) != 1:
            raise ValueError(f"无法从当前 MCP 会话唯一定位工具 {tool_name}")
        registered_name, tool = matches[0]
        try:
            validate(arguments, tool.input_schema)
        except ValidationError as exc:
            raise ValueError(f"{tool_name} 参数不符合工具契约：{exc.message}") from exc
        except SchemaError as exc:
            raise ValueError(f"{tool_name} 参数契约无效") from exc
        try:
            await wait_for_tool_slot(registered_name)
            result = await asyncio.wait_for(group.call_tool(registered_name, arguments), timeout=_ROUTE_TOOL_TIMEOUT)
        except httpx.TimeoutException as exc:
            raise asyncio.TimeoutError from exc
        except httpx.HTTPError as exc:
            raise ValueError(f"{tool_name} 请求失败（{type(exc).__name__}）") from exc
        return _amap_payload(result)

    async def resolve_location(address: str, city: str | None) -> GeocodeResult:
        """复用已知坐标，或通过地理编码取得唯一候选坐标。"""
        location = _coordinate(address)
        if location is not None:
            return {"location": location, "error": None}
        try:
            arguments = {"address": address}
            if city:
                arguments["city"] = city
            payload = await call_amap("maps_geo", arguments)
            candidates = payload.get("geocodes", payload.get("results"))
            if not isinstance(candidates, list):
                raise ValueError("地理编码结果缺少候选地点列表")
            locations = {
                location
                for candidate in candidates
                if isinstance(candidate, dict)
                if (location := _coordinate(candidate.get("location"))) is not None
            }
            if not locations:
                raise ValueError("未查到有效坐标，请补充地点全名或地址")
            if len(locations) > 1:
                raise ValueError("查到多个候选坐标，请补充更具体的地址")
            return {"location": locations.pop(), "error": None}
        except (ValueError, MCPError) as exc:
            return {"location": None, "error": str(exc)}
        except asyncio.TimeoutError:
            return {"location": None, "error": "地理编码查询超时"}

    async def search_origin(state: RouteState) -> RouteState:
        """解析起点并更新起点分支的结果。"""
        return {"origin_lookup": await resolve_location(state["origin"], state.get("city"))}

    async def search_destination(state: RouteState) -> RouteState:
        """解析终点并更新终点分支的结果。"""
        return {"destination_lookup": await resolve_location(state["destination"], state.get("city"))}

    async def plan_route(state: RouteState) -> RouteState:
        """使用两个分支给出的坐标查询驾车路线。"""
        origin = state["origin_lookup"]["location"]
        destination = state["destination_lookup"]["location"]
        if origin is None or destination is None:
            return {"route": None, "route_error": "起点或终点坐标不可用"}
        try:
            payload = await call_amap(
                "maps_direction_driving", {"origin": origin, "destination": destination}
            )
            route = payload.get("route", payload)
            if not isinstance(route, dict) or not route.get("paths"):
                raise ValueError("高德未返回可用的驾车路线")
            return {"route": route, "route_error": None}
        except (ValueError, MCPError) as exc:
            return {"route": None, "route_error": str(exc)}
        except asyncio.TimeoutError:
            return {"route": None, "route_error": "驾车路线查询超时"}

    builder = StateGraph(RouteState)
    builder.add_node("search_origin", search_origin)
    builder.add_node("search_destination", search_destination)
    builder.add_node("plan_route", plan_route)
    builder.add_edge(START, "search_origin")
    builder.add_edge(START, "search_destination")
    builder.add_edge(["search_origin", "search_destination"], "plan_route")
    builder.add_edge("plan_route", END)
    return builder.compile()


async def plan_driving_route(
    group: ClientSessionGroup, origin: str, destination: str, *, city: str | None = None
) -> RouteState:
    """输入地点名称、地址或高德坐标，在现有会话内完成路线查询。"""
    origin, destination = origin.strip(), destination.strip()
    if not origin or not destination:
        raise ValueError("起点和终点不能为空")
    state: RouteState = {"origin": origin, "destination": destination}
    if city:
        state["city"] = city.strip()
    graph = build_route_graph(group)
    return await graph.ainvoke(state)
