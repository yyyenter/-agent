"""在给定预算内收集单个资料任务的工具结果，交给 REPLAN 核验。"""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import logging
import os
import re
from datetime import datetime, timezone
from time import monotonic
from urllib.parse import quote, quote_plus
from uuid import uuid4
from sys import maxsize

import httpx2
from jsonschema import validators
from jsonschema.exceptions import ValidationError
from langchain_core.messages import ToolMessage
from langchain_core.runnables.config import ensure_config, get_async_callback_manager_for_config
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command
from mcp import types
from mcp.shared.exceptions import MCPError
from referencing import Registry

from agent_practice.work.api import call_structured_llm, call_tools_llm
from agent_practice.work.execution_context import (
    RequestLimitReached, closing_model_calls, current_execution,
)
from agent_practice.contracts.errors import ModelQuotaExceededError
from agent_practice.work.config import (
    CREDENTIAL_ENV_VARS, EXECUTE_MAX_CALLS as _MAX_CALLS,
    EXECUTE_MAX_CONCURRENCY as _MAX_CONCURRENCY, EXECUTE_MAX_ROUNDS as _MAX_ROUNDS,
    EXECUTE_SUMMARY_CHARS, EXECUTE_TIMEOUT as _NODE_TIMEOUT, load_prompt,
    build_mcp_params,
)
from agent_practice.work.context import (
    build_context, tool_record_for_model,
)
from agent_practice.work.PLAN_API.PLAN_contrast import (
    ExecuteInput, ExecuteOutput, ExecuteQuestionDecision, TaskAttempt, UserQuestion,
)
from agent_practice.work.tools.MCP import MCP_READ_TIMEOUT, open_tool_group, wait_for_tool_slot
from agent_practice.work.tools.local_context import (
    LocalContext, CONTEXT_TOOL_NAME, RESULT_TOOL_NAME, context_tool_definition,
    result_tool_definition, read_tool_result,
)
from agent_practice.work.tools.tool_plan import (
    RETRYABLE_QUERY_TOOLS, TAVILY_EXTRACT_TOOLS, TOOL_PLAN_NAME, ToolPlan, execute_tool_plan,
    is_public_web_url, tool_plan_definition,
)

_TRANSIENT_TOOL_ERRORS = {"tool_timeout", "tool_connection_failed"}
_CACHEABLE_TOOLS = {f"amap__{name}" for name in (
    "maps_text_search", "maps_geo", "maps_regeocode", "maps_search_detail", "maps_poi_detail",
)} | {f"tavily__{name}" for name in ("tavily_search", "tavily-search", "tavily_extract", "tavily-extract")}
_ROUTE_CACHE_TOOLS = {f"amap__{name}" for name in (
    "maps_direction_driving", "maps_direction_walking", "maps_direction_transit_integrated", "maps_distance",
)}
_CACHEABLE_TOOLS |= _ROUTE_CACHE_TOOLS
# 本地规划快照的复用窗口，非实时路况承诺；超过窗口必须重新查询。
_ROUTE_CACHE_SECONDS = 600
_PLACE_CACHE_SECONDS = 3600
_LOGGER = logging.getLogger(__name__)
_CALL_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
_QUESTION_FIELDS = {
    "travel_date", "hotel_address", "origin", "destination", "walking_tolerance",
    "mobility_needs", "reservation", "time_slot", "transport_mode", "budget",
}
_ERROR_TEXT = {
    "tool_not_allowed": "工具不在本次会话发现的清单中。",
    "invalid_tool_arguments": "参数不符合工具的输入 Schema 或访问规则。",
    "invalid_tool_schema": "工具的输入约束不可安全验证。",
    "duplicate_tool_call": "本次节点已提交过相同请求；可使用已返回资料或调整查询。",
    "tool_timeout": "MCP 查询超时。",
    "tool_connection_failed": "MCP 服务无法连接。",
    "tool_cancelled": "节点结束时工具重试仍在进行，已取消等待。",
    "mcp_error": "MCP 协议调用失败。",
    "tool_error": "提供方报告查询失败。",
    "invalid_tool_result": "提供方未返回可用资料。",
    "tool_call_failed": "工具调用失败。",
    "invalid_tool_plan": "调用计划包含不受支持的工具、参数绑定或依赖关系。",
    "tool_dependency_failed": "所需的上游资料不可用。",
    "request_tool_budget": "本次请求的实际工具调用次数已达到配置上限。",
    "request_model_budget": "本次请求的模型逻辑调用次数已达到配置上限。",
    "request_http_budget": "本次请求的模型HTTP尝试次数已达到配置上限。",
}


class _CollectionState(MessagesState, total=False):
    """工具循环内部消息、最终回复及执行错误。"""

    error: str | None
    result_text: str


def _redact(value, pattern):
    """替换 JSON 键和值中的凭据，保持其余数据结构。"""
    if pattern is None:
        return value
    if isinstance(value, dict):
        return {_redact(key, pattern): _redact(item, pattern) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item, pattern) for item in value]
    if isinstance(value, str):
        return pattern.sub("[REDACTED]", value)
    return value


def _record(call, *, pattern, data=None, error=None, started=None, attempt_count=0, prior_errors=(),
            prior_failure_details=()):
    """构造一条可序列化的调用记录，保留重试次数和错误。"""
    args = _redact(call["args"], pattern)
    try:
        json.dumps(args, allow_nan=False)
    except (TypeError, ValueError):
        args = {}
    details = data.get("error_details") if error and isinstance(data, dict) else None
    if error:
        details = details or {"source": "executor", "message": _ERROR_TEXT.get(error, error),
                              "reason_known": error in _ERROR_TEXT and error != "tool_error"}
        details = _redact(details, pattern)
        data = None
    return {
        "call_id": call["id"], "tool": call["name"],
        "arguments": args, "data": data, "error_code": error,
        "duration_ms": round((monotonic() - started) * 1000) if started is not None else 0,
        "attempt_count": attempt_count,
        "attempt_errors": [*prior_errors, error] if error and attempt_count else list(prior_errors),
        "error_details": details,
        "attempt_failure_details": [*prior_failure_details, {"attempt": attempt_count, **details}]
            if error and attempt_count else list(prior_failure_details),
        "observed_at": datetime.now(timezone.utc).isoformat(),
    }


def _model_record(record, focus, pattern):
    """补充错误说明并复用模型上下文的记录投影。"""
    view = tool_record_for_model(_redact(record, pattern), focus=focus, include_call_details=True)
    view["error_message"] = (record.get("error_details") or {}).get("message") or _ERROR_TEXT.get(record["error_code"])
    return view


def _reusable(record):
    """只复用成功、具有可信观测时间且未过期的同参数结果。"""
    if record.get("tool") not in _CACHEABLE_TOOLS or record.get("error_code") or record.get("data") is None:
        return False
    try:
        observed = datetime.fromisoformat(record["observed_at"])
        age = (datetime.now(timezone.utc) - observed).total_seconds()
        lifetime = _ROUTE_CACHE_SECONDS if record["tool"] in _ROUTE_CACHE_TOOLS else _PLACE_CACHE_SECONDS
        return 0 <= age <= lifetime
    except (KeyError, TypeError, ValueError):
        return False


def _known_results(inputs):
    """同一任务原始历史和依赖均可寻址；摘要不升级为事实，失败结果不伪装成功。"""
    candidates = [*inputs.previous_results]
    for attempt in inputs.dependency_results.values():
        candidates.extend((attempt.result_data or {}).get("tool_results", []))
    for attempt in inputs.context_data.get("history", []):
        if isinstance(attempt, dict):
            candidates.extend((attempt.get("result_data") or {}).get("tool_results", []))
    return list({r["call_id"]: deepcopy(r) for r in candidates if isinstance(r, dict)
                 and r.get("call_id") and not r.get("error_code") and r.get("data") is not None}.values())


def _routing_sections(task, preferences, text, records, reads, status, error):
    """路由只提出问题，完整证据由REPLAN核验；不再次展开全部读取与工具数据。"""
    selected, used = [], 0
    for record in reversed(records):
        row = {key: record.get(key) for key in ("call_id", "tool", "error_code")}
        size = len(json.dumps(row, ensure_ascii=False))
        if used + size > 4000:
            break
        selected.append(row)
        used += size
    return {"验收条件": task.acceptance_criteria, "已确认的用户偏好或信息": preferences,
            "执行模型最终回复": text, "执行状态": status, "执行错误码": error,
            "工具调用索引": list(reversed(selected)), "索引未展开条数": len(records) - len(selected),
            "读取统计": {"次数": len(reads), "失败次数": sum(bool(r.get("result", {}).get("error_code")) for r in reads)},
            "可追问字段": sorted(_QUESTION_FIELDS),
            "资料边界": "索引不是完整工具结果。仅依据已展示资料提出候选问题；不把未展示当成不存在。完整事实仍由REPLAN核验。"}


async def _call_tool_once(group, name, args, pattern):
    """为每次实际 MCP 尝试发出标准回调，再保留原有解析、脱敏与错误处理。

    无观测回调时不连接任何额外服务。有回调时，返回保留未压缩的已脱敏资料；
    失败重试各有自己的 run_id，外层 ToolNode 调度不计作物理请求。
    """
    manager = get_async_callback_manager_for_config(ensure_config())
    manager.add_metadata({"evaluation_mcp_attempt": True})
    tool = group.tools.get(name)
    observed = await manager.on_tool_start(
        {"name": name, "description": getattr(tool, "description", "") or "",
         "parameters": getattr(tool, "input_schema", {})},
        json.dumps(_redact(args, pattern), ensure_ascii=False),
        inputs={"evaluation_mcp_attempt": True, "arguments": _redact(args, pattern),
                "tool_definition": {"type": "function", "function": {
                    "name": name, "description": getattr(tool, "description", "") or "",
                    "parameters": getattr(tool, "input_schema", {})}}},
    )
    try:
        data, error = await _request_tool_once(group, name, args, pattern)
    except BaseException as exc:
        await observed.on_tool_error(exc)
        raise
    details = data.get("error_details") if error and isinstance(data, dict) else None
    await observed.on_tool_end({"data": None if error else data, "error_code": error, "error_details": details})
    return data, error


def _tool_failure(code, pattern, *, source, response=None, exception=None):
    """保留脱敏错误原文、提供方错误码和异常类型；缺少原因时明确标记未知。"""
    envelope = response.get("result", response) if isinstance(response, dict) else response
    fields = envelope if isinstance(envelope, dict) else {}
    nested = fields.get("error")
    nested = nested if isinstance(nested, dict) else {}
    message = (nested.get("message") or fields.get("info") or fields.get("message")
               or fields.get("detail") or fields.get("error_description") or fields.get("error") or fields.get("text"))
    if message is None and isinstance(envelope, (str, list)):
        message = envelope
    if exception is not None:
        message = str(exception) or type(exception).__name__
    code_in_text = re.search(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b", str(message or ""))
    details = {"source": source, "reason_known": bool(message),
               "message": str(message) if message else "提供方未返回具体失败原因",
               "provider_code": nested.get("code") or fields.get("infocode") or fields.get("code")
                   or (code_in_text.group() if code_in_text else None),
               "provider_response": response}
    if exception is not None:
        details.update(exception_type=type(exception).__name__,
                       http_status=getattr(getattr(exception, "response", None), "status_code", None),
                       protocol_code=getattr(exception, "code", None))
    return {"error_details": _redact(details, pattern)}, code


async def _request_tool_once(group, name, args, pattern):
    """调用一次MCP并保留错误原因；失败data仅携带诊断信封，由_record拆分保存。"""
    try:
        await wait_for_tool_slot(name)
        result = await group.call_tool(name, args)
        payload = result.structured_content
        if payload is None:
            blocks = [item.text for item in result.content if isinstance(item, types.TextContent)]
            if not blocks:
                return _tool_failure("tool_error" if result.is_error else "invalid_tool_result", pattern,
                                     source="mcp_result", response={"is_error": result.is_error, "content": []})
            raw = "\n".join(blocks)
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                payload = {"text": raw}
        if result.is_error:
            return _tool_failure("tool_error", pattern, source="provider_tool", response=payload)
        if payload is None:
            return _tool_failure("invalid_tool_result", pattern, source="provider_response")
        envelopes = [payload, payload.get("result")] if isinstance(payload, dict) else [payload]
        if any(isinstance(item, dict) and (
            item.get("error") or str(item.get("status")) in {"0", "False"} or item.get("success") is False
        ) for item in envelopes):
            return _tool_failure("tool_error", pattern, source="provider_business", response=payload)
        data = _redact(payload if isinstance(payload, dict) else {"value": payload}, pattern)
        json.dumps(data, ensure_ascii=False, allow_nan=False)
        return data, None
    except (asyncio.TimeoutError, httpx2.TimeoutException) as exc:
        return _tool_failure("tool_timeout", pattern, source="transport", exception=exc)
    except httpx2.NetworkError as exc:
        return _tool_failure("tool_connection_failed", pattern, source="transport", exception=exc)
    except httpx2.HTTPStatusError as exc:
        return _tool_failure("tool_call_failed", pattern, source="http_status", exception=exc,
                             response=exc.response.text)
    except MCPError as exc:
        code = "tool_timeout" if exc.code in {types.REQUEST_TIMEOUT, 408, 504} else "mcp_error"
        return _tool_failure(code, pattern, source="mcp_protocol", exception=exc)
    except Exception as exc:
        return _tool_failure("tool_call_failed", pattern, source="client", exception=exc)


async def _run_tool(group, call, semaphore, submitted, reserve_retry, save_record, pattern):
    """校验并实际执行一项 MCP 工具调用，返回该调用的记录。

    group 是已连接的会话组。call 提供调用 ID、工具名和最终参数，
    依赖计划中的参数在进入这里前已完成绑定。
    semaphore 限制并发，submitted 按工具名和参数拦截重复请求。
    reserve_retry 检查剩余时间和次数，允许时再通过 _call_tool_once 重试一次。
    save_record 在重试前保存首次失败记录，供节点超时后保留。
    pattern 用于脱敏参数和响应。

    返回一条包含结果、错误码和尝试次数的记录。校验或去重拦截时，
    尝试次数为 0。重试成功时仍保留首次失败的错误码。
    """
    name, args = call["name"], call["args"]
    tool = group.tools.get(name)
    if tool is None:
        return _record(call, pattern=pattern, error="tool_not_allowed")

    try:
        validator = validators.validator_for(tool.input_schema)
        validator.check_schema(tool.input_schema)
        validator(tool.input_schema, registry=Registry()).validate(args)
        if tool.name in TAVILY_EXTRACT_TOOLS:
            urls = args.get("urls")
            if not isinstance(urls, list) or not urls or not all(is_public_web_url(url) for url in urls):
                return _record(call, pattern=pattern, error="invalid_tool_arguments")
        fingerprint = (name, json.dumps(args, sort_keys=True, ensure_ascii=False, allow_nan=False))
    except (ValidationError, TypeError, ValueError) as exc:
        data, error = _tool_failure("invalid_tool_arguments", pattern, source="argument_validation", exception=exc)
        return _record(call, pattern=pattern, data=data, error=error)
    except Exception as exc:
        data, error = _tool_failure("invalid_tool_schema", pattern, source="schema_validation", exception=exc)
        return _record(call, pattern=pattern, data=data, error=error)
    context = current_execution()
    cacheable = name in _CACHEABLE_TOOLS
    if context and cacheable:
        future = context.inflight.get(fingerprint)
        if future is not None:
            await asyncio.shield(future)
        cached = context.cache.get(fingerprint)
        if cached is not None and _reusable(cached):
            context.cache_hits += 1
            result = _record(call, pattern=pattern, data=deepcopy(cached["data"]), attempt_count=0)
            result.update(cache_hit=True, source_call_id=cached["call_id"], observed_at=cached["observed_at"])
            context.remember(result)
            return result
    # 没有请求上下文时保留旧的节点内去重；失败查询允许按既有重试策略处理。
    if fingerprint in submitted and not (context and cacheable):
        return _record(call, pattern=pattern, error="duplicate_tool_call")
    submitted.add(fingerprint)
    pending = asyncio.get_running_loop().create_future() if context and cacheable else None
    if pending is not None:
        context.inflight[fingerprint] = pending

    try:
        return await _execute_reserved_tool(group, call, semaphore, reserve_retry, save_record, pattern,
                                            context, fingerprint, pending)
    finally:
        if pending is not None:
            context.inflight.pop(fingerprint, None)
            if not pending.done():
                pending.set_result(None)


async def _execute_reserved_tool(group, call, semaphore, reserve_retry, save_record, pattern,
                                 context, fingerprint, pending):
    """实际发送、有限重试并缓存完整成功结果；失败不取消其他独立分支。"""
    name, args = call["name"], call["args"]
    first = None
    try:
        async with semaphore:
            if context:
                context.reserve_tool()
            started = monotonic()
            data, error = await _call_tool_once(group, name, args, pattern)
        first = _record(call, pattern=pattern, data=data, error=error, started=started, attempt_count=1)
        save_record(first)
        result = first
        if name in RETRYABLE_QUERY_TOOLS and error in _TRANSIENT_TOOL_ERRORS and reserve_retry():
            async with semaphore:
                if context:
                    context.reserve_tool()
                try:
                    data, error = await _call_tool_once(group, name, args, pattern)
                except asyncio.CancelledError:
                    save_record(_record(call, pattern=pattern, error="tool_cancelled", started=started,
                                        attempt_count=2, prior_errors=first["attempt_errors"],
                                        prior_failure_details=first["attempt_failure_details"]))
                    raise
            result = _record(call, pattern=pattern, data=data, error=error, started=started,
                             attempt_count=2, prior_errors=first["attempt_errors"],
                             prior_failure_details=first["attempt_failure_details"])
        if context:
            context.remember(result)
            if pending is not None and result["error_code"] is None:
                context.cache[fingerprint] = deepcopy(result)
        return result
    except RequestLimitReached as exc:
        if first is not None:
            first["stop_reason"] = str(exc)
            return first
        return _record(call, pattern=pattern, error=str(exc))


async def _run_model_tool(group, call, semaphore, submitted, completed, reserve_retry, focus, pattern):
    """处理模型发出的一条工具调用，为该调用生成一条 ToolMessage。

    call 是模型发出的原始调用，group 是已连接的 MCP 会话组。
    普通调用直接交给 _run_tool。工具计划交给 execute_tool_plan，
    按依赖顺序解析参数，逐项通过 _run_tool 发出实际请求。
    semaphore、submitted 和 reserve_retry 由 EXECUTE 共享，
    分别控制并发、重复提交和重试预算。pattern 用于脱敏，
    focus 用于从较长的结果中提取与当前任务有关的片段。

    completed 按实际调用 ID 保存记录。工具计划的子记录还会关联
    模型原始调用的 ID，供节点超时后保留已取得的结果。
    返回的 ToolMessage 使用模型原始调用的 ID，在一条消息内回传
    这次普通调用或工具计划的结果。
    """
    planned = call["name"] == TOOL_PLAN_NAME and bool(group.tools)

    def remember(record):
        """记录已经结束的子调用，供超时后保留已完成成果。"""
        if planned:
            record["parent_call_id"] = call["id"]
        if record["error_code"] == "tool_dependency_failed":
            record["arguments"] = _redact(record["arguments"], pattern)
        completed[record["call_id"]] = record
        context = current_execution()
        if context:
            context.remember(record)

    async def invoke(tool_call):
        """为单个实际工具调用附上本轮共享的并发和预算状态。"""
        return await _run_tool(group, tool_call, semaphore, submitted, reserve_retry, remember, pattern)

    if planned:
        try:
            plan = ToolPlan.model_validate(call["args"])
            records = await execute_tool_plan(
                plan, group.tools, invoke, parent_call_id=uuid4().hex, on_result=remember,
            )
        except ValueError as exc:
            data, error = _tool_failure("invalid_tool_plan", pattern, source="tool_plan_validation", exception=exc)
            records = [_record(call, pattern=pattern, data=data, error=error)]
    else:
        records = [await invoke(call)]
    # Rebuild in dependency order after a full plan, keeping only its final records.
    completed.clear()
    completed.update((record["call_id"], record) for record in records)
    view = [_model_record(record, focus, pattern) for record in records]
    return ToolMessage(
        content=json.dumps(view[0] if call["name"] != TOOL_PLAN_NAME else {"tool_results": view}, ensure_ascii=False),
        tool_call_id=call["id"], name=call["name"],
        status="error" if any(record["error_code"] for record in records) else "success",
    )


async def _run_collection_graph(group, messages, records, deadline, focus, pattern, local_context=None,
                                context_reads=None) -> _CollectionState:
    """用 LangGraph 循环调度模型和工具，累积调用结果。"""
    model_tools = [
        {"name": name, "description": f"MCP 工具 {name}", "parameters": tool.input_schema}
        for name, tool in sorted(group.tools.items())
    ]
    if model_tools:
        model_tools.append(tool_plan_definition(group.tools))
    if local_context is not None:
        model_tools.extend([context_tool_definition(), result_tool_definition()])

    semaphore = asyncio.Semaphore(_MAX_CONCURRENCY)
    submitted, ids = set(), set()
    rounds = 0
    pending = {}
    context_pending = False
    pending_read_tools = {CONTEXT_TOOL_NAME}
    context_reads = [] if context_reads is None else context_reads

    def reserve_retry():
        """为一次可重试查询预留时间和调用次数。"""
        return deadline is None or deadline - monotonic() >= (MCP_READ_TIMEOUT or 0)

    def save_batch():
        """将已经结束的调用提交到节点结果，再清空本轮记录。"""
        batch = [record for completed in pending.values() for record in completed.values()]
        records.extend(batch)
        pending.clear()
        return batch

    async def run_model(state: _CollectionState) -> Command:
        """校验模型给出的调用计划，并决定结束或转入工具节点。"""
        nonlocal rounds
        save_batch()
        available = [tool for tool in model_tools if tool["name"] in pending_read_tools] if context_pending else model_tools
        reply = await call_tools_llm(state["messages"], available)
        calls = reply.tool_calls
        if reply.invalid_tool_calls:
            return Command(goto=END, update={"error": "invalid_model_tool_calls"})
        if not calls:
            if context_pending:
                return Command(goto=END, update={"error": "context_unresolved"})
            result_text = _redact(str(reply.text), pattern)[:EXECUTE_SUMMARY_CHARS].strip()
            error = next((record["error_code"] for record in records if record["error_code"]), None)
            return Command(goto=END, update={
                "result_text": result_text,
                "error": error or (None if result_text else "empty_execution_result"),
            })
        if _MAX_ROUNDS and rounds >= _MAX_ROUNDS:
            return Command(goto=END, update={"error": "tool_round_limit"})
        if any(not isinstance(call.get("id"), str) or not _CALL_ID.fullmatch(call["id"])
               or not isinstance(call.get("name"), str) or not _CALL_ID.fullmatch(call["name"])
               or not isinstance(call.get("args"), dict) for call in calls):
            return Command(goto=END, update={"error": "invalid_model_tool_calls"})
        batch_ids = {call["id"] for call in calls}
        if len(batch_ids) != len(calls) or not ids.isdisjoint(batch_ids):
            return Command(goto=END, update={"error": "invalid_model_tool_calls"})
        rounds += 1
        ids.update(batch_ids)
        pending.update((call["id"], {}) for call in calls)
        return Command(goto="tools", update={"messages": [reply]})

    async def dispatch_tool(request, _execute):
        """将 LangGraph 的工具请求交给 MCP 调度器。"""
        call = request.tool_call
        return await _run_model_tool(
            group, call, semaphore, submitted, pending[call["id"]], reserve_retry, focus, pattern,
        )

    workflow = StateGraph(_CollectionState)
    workflow.add_node("model", run_model, destinations=("tools", END))
    # ToolNode schedules each ToolCall. The dispatch hook executes it through
    # the live MCP registry and records partial results before the batch ends.
    tool_node = ToolNode([], awrap_tool_call=dispatch_tool, handle_tool_errors=False)

    async def run_batches(state):
        """将同轮普通调用及 DAG 计划分组调度，完整返回每个原调用的 ToolMessage。"""
        nonlocal context_pending, pending_read_tools
        reply = state["messages"][-1]
        messages_out, batch, cost = [], [], 0
        reads = [call for call in reply.tool_calls if call["name"] in {CONTEXT_TOOL_NAME, RESULT_TOOL_NAME}]
        if reads or context_pending:
            # 在启动任何并发任务之前拦截整批，不能先查询业务再补上下文。
            context_pending = True
            succeeded = bool(reads)
            failed_read_tools = set()
            for call in reply.tool_calls:
                if call["name"] in {CONTEXT_TOOL_NAME, RESULT_TOOL_NAME}:
                    if call["name"] == RESULT_TOOL_NAME:
                        data = read_tool_result(call["args"], records)
                    else:
                        data = local_context.read(call["args"]) if local_context is not None else {
                            "error_code": "context_file_unavailable"}
                    succeeded = succeeded and not data.get("error_code")
                    if data.get("error_code"):
                        failed_read_tools.add(call["name"])
                    context_reads.append({"tool_call_id": call["id"], "tool": call["name"], "arguments": call["args"], "result": data})
                else:
                    data = {"error_code": "deferred_for_context",
                            "message": "本轮业务调用未执行；先补齐上下文，再重新生成调用参数。"}
                messages_out.append(ToolMessage(content=json.dumps(data, ensure_ascii=False),
                                                tool_call_id=call["id"], name=call["name"]))
            context_pending = not succeeded
            pending_read_tools = failed_read_tools or pending_read_tools
            return {"messages": messages_out}
        for call in reply.tool_calls:
            children = call["args"].get("calls")
            size = max(1, len(children)) if call["name"] == TOOL_PLAN_NAME and isinstance(children, list) else 1
            if batch and cost + size > _MAX_CALLS:
                result = await tool_node.ainvoke(batch)
                messages_out.extend(result if isinstance(result, list) else result["messages"])
                batch, cost = [], 0
            batch.append({**call, "type": "tool_call"})
            cost += size
        if batch:
            result = await tool_node.ainvoke(batch)
            messages_out.extend(result if isinstance(result, list) else result["messages"])
        return {"messages": messages_out}

    workflow.add_node("tools", run_batches)
    workflow.add_edge(START, "model")
    workflow.add_edge("tools", "model")
    try:
        result = await workflow.compile().ainvoke(
            {"messages": messages}, config={"recursion_limit": 2 * _MAX_ROUNDS + 4 if _MAX_ROUNDS else maxsize},
        )
        result["context_reads"] = context_reads
        return result
    finally:
        save_batch()


async def aexecutor_node(inputs: ExecuteInput) -> ExecuteOutput:
    """收集当前任务的资料，必要时提出一个待 REPLAN 审核的问题。"""
    task = inputs.task
    secrets = {os.getenv(name, "") for name in CREDENTIAL_ENV_VARS}
    secrets.update(value.strip() for value in tuple(secrets))
    variants = {form for value in secrets if value for form in (value, quote(value, safe=""), quote_plus(value))}
    pattern = re.compile("|".join(map(re.escape, sorted(variants, key=len, reverse=True)))) if variants else None
    focus = "\n".join([task.goal, *task.acceptance_criteria])
    initial_records = _known_results(inputs)
    inherited_ids = {r["call_id"] for r in initial_records}
    context = current_execution()
    if context:
        for record in initial_records:
            context.remember(record)
            if _reusable(record):
                key = context.fingerprint(record["tool"], record["arguments"])
                cached = context.cache.get(key, {})
                if not _reusable(cached) or datetime.fromisoformat(record["observed_at"]) > datetime.fromisoformat(cached["observed_at"]):
                    context.cache[key] = deepcopy(record)
    artifact_index = {}
    for key, value in inputs.dependency_results.items():
        base = "/dependency_results/" + key.replace("~", "~0").replace("/", "~1")
        artifact_index[key] = {"verification": value.verification, "summary_pointer": base + "/result_data/summary",
                               "verified_facts_pointer": base + "/verified_facts",
                               "tool_results_pointer": base + "/result_data/tool_results"}
    local_context = LocalContext({
        "context": inputs.context_data,
        "task": task.model_dump(mode="json"),
        "confirmed_preferences": inputs.confirmed_preferences,
        "dependency_results": {key: item.model_dump(mode="json") for key, item in inputs.dependency_results.items()},
        "previous_results": inputs.previous_results,
        "artifact_index": artifact_index,
    })
    task_sections = {
        "验收条件": task.acceptance_criteria,
        "已确认的用户偏好或信息": inputs.confirmed_preferences,
        "本地完整资料入口": local_context.manifest,
        "依赖产物索引": artifact_index,
        "资料读取说明": "目录已提供，无需先读空pointer。原始请求/context/request；依赖按索引直读summary或verified_facts。"
                          "摘要不是已核验原值；工具完整结果用read_tool_result按source_call_id和pointer读取，包括本轮新结果。",
    }
    messages = build_context(
        instruction=load_prompt("execute.md"),
        user_request=task.goal, sections=task_sections,
    )
    # 模型可能直接使用已有查询结束，不再发工具；原来源仍须交给 REPLAN 核验。
    records = initial_records
    result_text = ""
    context_reads = []
    phase = "mcp_setup_failed"
    if _NODE_TIMEOUT < 0:
        raise ValueError("EXECUTE时限不得为负数；0表示禁用")
    deadline = monotonic() + _NODE_TIMEOUT if _NODE_TIMEOUT else None

    async def collect():
        """在同一超时预算内建立 MCP 会话、执行工具图并关闭会话。"""
        nonlocal phase, result_text, context_reads
        async with open_tool_group(build_mcp_params()) as group:
            phase = "tool_model_failed"
            result = await _run_collection_graph(group, messages, records, deadline, focus, pattern,
                                                  local_context, context_reads)
            result_text = result.get("result_text", "")
            context_reads = result.get("context_reads", [])
            return result.get("error")

    try:
        error = await asyncio.wait_for(collect(), timeout=max(0, deadline - monotonic()) if deadline is not None else None)
    except asyncio.TimeoutError:
        error = "execute_timeout"
    except RequestLimitReached as exc:
        error = str(exc)
    except ModelQuotaExceededError:
        raise
    except Exception as exc:
        _LOGGER.warning("EXECUTE %s (%s)", phase, type(exc).__name__)
        error = phase

    # 原始结果交接给历史与缓存；压缩只发生在发送模型的视图中。
    stored_records = records

    result_data = {"tool_results": stored_records,
                   "current_call_ids": [r["call_id"] for r in stored_records if r.get("call_id") not in inherited_ids]}
    result_data["context_ref"] = local_context.manifest
    result_data["context_reads"] = context_reads
    if result_text:
        result_data["summary"] = result_text

    useful = any(record.get("error_code") is None and record.get("data") is not None for record in records)
    attempt = TaskAttempt(task_id=task.task_id, execution_status=("partial" if useful else "failed") if error else "ok",
                          result_data=result_data, error_code=error)

    question = None
    remaining = deadline - monotonic() if deadline is not None else None
    if (remaining is None or remaining > 0) and error not in {"execute_timeout", "mcp_setup_failed", "tool_model_failed"}:
        try:
            routing_messages = build_context(
                instruction=load_prompt("execute_route.md"),
                user_request=task.goal, sections=_routing_sections(task, inputs.confirmed_preferences,
                    result_text, stored_records, context_reads, attempt.execution_status, attempt.error_code),
            )
            with closing_model_calls():
                routing = await asyncio.wait_for(
                    call_structured_llm(routing_messages, ExecuteQuestionDecision), timeout=remaining)
            proposed = routing.question
            if proposed is None or proposed.field not in _QUESTION_FIELDS or proposed.field in inputs.confirmed_preferences:
                return ExecuteOutput(attempt=attempt)
            call_id = proposed.evidence_call_id
            if call_id is None or any(record["call_id"] == call_id for record in records):
                question = UserQuestion(question_id=uuid4().hex, field=proposed.field,
                                        text=_redact(proposed.text, pattern), task_id=task.task_id,
                                        evidence_call_id=call_id)
        except ModelQuotaExceededError:
            raise
        except Exception as exc:
            _LOGGER.warning("执行后追问判断失败，交给编排层：%s", type(exc).__name__)
    return ExecuteOutput(attempt=attempt, question=question)
