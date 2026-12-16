"""离线核验模型次数限制可关闭，以及工具失败原因能跨记录、重试和上下文保存。

依赖：真实执行上下文、EXEC解析器、现有离线夹具；提供方响应使用固定样本。
产出：诊断字段与脱敏回归。下游：开发者排错和Trace评估，不代表真实接口成绩。
"""

import asyncio
import re
from types import SimpleNamespace

import pytest
import httpx2
from mcp import types

from agent_practice.runtime.run_live_evaluation import AgentCallBudget
from agent_practice.work.context import tool_record_for_model
from agent_practice.work.execution_context import ExecutionContext, execution_scope
from agent_practice.work.PLAN_API import Executor_node as executor, replan_node as replan
from agent_practice.work.PLAN_API.PLAN_contrast import REPLANINPUT, TaskAttempt
from test_execution_recovery import tool_runtime, tool_call, task
from test_travelbench_adapters import offline_only


def test_zero_model_limits_count_without_stopping():
    """关闭模型限制后跨过原24/36次上限仍计数，工具限制保持独立。"""
    context = ExecutionContext(model_limit=0, http_limit=0)

    async def exercise():
        """模拟五百次逻辑与HTTP计数，不调用真实模型。"""
        for _ in range(500):
            context.reserve_model()
            await context.before_model_http(None)

    asyncio.run(exercise())
    assert context.model_calls == context.http_attempts == 500 and context.stop_reason is None
    for key in ("model_limit", "http_limit"):
        with pytest.raises(ValueError):
            ExecutionContext(**{key: -1})


def test_unlimited_limits_allow_replan_correction():
    """关闭配额时仍允许纠正无效核验引用，不能按0减1误判无额度。"""
    inputs = REPLANINPUT(system_prompt="核验已有证据", attempt=TaskAttempt(task_id="county", execution_status="ok"),
                         remaining_plan=[task()])
    with execution_scope(ExecutionContext(model_limit=0, http_limit=0)) as context:
        context.model_calls = context.http_attempts = 1000
        assert replan._can_correct(inputs)


def test_live_evaluation_counter_has_no_default_cap():
    """真实评估包装器默认只记数，不能在业务限制关闭后另用36次截断。"""
    budget = AgentCallBudget()

    async def invoke(model, messages):
        """在离线边界计一次HTTP尝试。"""
        await budget.before_http(SimpleNamespace(method="POST", url=SimpleNamespace(host="offline.invalid")))
        return "ok"

    api = SimpleNamespace(_invoke_model=invoke, _build_llm=lambda client: client)

    async def exercise():
        """跨过旧的外层36次上限。"""
        with budget.attach(api):
            for _ in range(40):
                assert await api._invoke_model(None, []) == "ok"

    asyncio.run(exercise())
    assert budget.snapshot()["logical_calls"] == budget.snapshot()["http_attempts"] == 40
    assert budget.stop_reason is None


@pytest.mark.parametrize("payload, is_error, message, provider_code", [
    ({"status": "0", "infocode": "10004", "info": "ACCESS_TOO_FREQUENT", "key": "offline-secret"}, False, "ACCESS_TOO_FREQUENT", "10004"),
    ({"text": "API 调用失败：CUQPS_HAS_EXCEEDED_THE_LIMIT"}, True, "API 调用失败：CUQPS_HAS_EXCEEDED_THE_LIMIT", "CUQPS_HAS_EXCEEDED_THE_LIMIT"),
    ({"result": {"success": False, "error": {"code": "NO_POI", "message": "地点不存在"}}}, False, "地点不存在", "NO_POI"),
    ({"text": "工具执行失败 offline-secret"}, True, "工具执行失败 [REDACTED]", None),
])
def test_provider_error_is_preserved_and_redacted(payload, is_error, message, provider_code):
    """业务错误和MCP错误都保留原由与原文，并在记录前脱敏。"""
    async def query(name, args):
        """返回固定提供方负载。"""
        return types.CallToolResult(content=[], structured_content=payload, is_error=is_error)

    pattern = re.compile("offline-secret")
    data, error = asyncio.run(executor._request_tool_once(SimpleNamespace(call_tool=query), "tool", {}, pattern))
    record = executor._record(tool_call(1), pattern=pattern, data=data, error=error, attempt_count=1)
    details = record["error_details"]
    assert details["message"] == message and details["provider_code"] == provider_code
    assert details["reason_known"] and record["data"] is None
    assert "offline-secret" not in str(record)
    assert record["attempt_failure_details"][0]["message"] == message
    assert tool_record_for_model(record)["error_details"] == details


def test_empty_provider_error_is_explicitly_unknown():
    """提供方没有给出原因时必须标记未知，不能编造成限流或额度问题。"""
    async def query(name, args):
        """模拟没有错误正文的失败。"""
        return types.CallToolResult(content=[], is_error=True)

    data, error = asyncio.run(executor._request_tool_once(SimpleNamespace(call_tool=query), "tool", {}, None))
    assert error == "tool_error" and data["error_details"]["reason_known"] is False


def test_http_failure_keeps_status_and_redacted_reason():
    """HTTP错误保留状态和正文，并去掉地址中的实际凭据。"""
    async def query(name, args):
        """模拟提供方HTTP错误，不发送请求。"""
        response = httpx2.Response(429, text="too many offline-secret",
                                  request=httpx2.Request("POST", "https://offline.invalid/?key=offline-secret"))
        response.raise_for_status()

    data, error = asyncio.run(executor._request_tool_once(SimpleNamespace(call_tool=query), "tool", {}, re.compile("offline-secret")))
    assert error == "tool_call_failed"
    assert data["error_details"]["http_status"] == 429
    assert "offline-secret" not in str(data) and "too many" in data["error_details"]["provider_response"]


def test_retry_success_retains_first_failure_reason(monkeypatch, tool_runtime):
    """第二次成功不抹掉首次失败原因，最终记录仍能展示整个重试过程。"""
    seen = []

    async def query(group, name, args, pattern):
        """先返回连接错误详情，再返回成功资料。"""
        seen.append(name)
        if len(seen) == 1:
            return executor._tool_failure("tool_connection_failed", pattern, source="transport",
                                          exception=ConnectionError("连接被对端关闭"))
        return {"district": "测试县"}, None

    monkeypatch.setattr(executor, "_call_tool_once", query)
    result = asyncio.run(executor._run_tool(tool_runtime[0], tool_call(1), asyncio.Semaphore(3), set(),
                                           lambda: True, lambda record: None, None))
    assert result["error_code"] is None and result["attempt_count"] == 2
    assert result["error_details"] is None
    assert result["attempt_failure_details"][0]["message"] == "连接被对端关闭"
    assert result["attempt_failure_details"][0]["exception_type"] == "ConnectionError"


def test_trace_span_exposes_provider_error_reason():
    """通过真实DeepEval采集和转换验证错误原因出现在标准span字段中。"""
    from langgraph.graph import START, END, StateGraph
    from agent_practice.evaluation_layer.eval.adapters.deepeval import DeepEvalRecording
    recording = DeepEvalRecording("offline-tool-failure", "查询地点")

    async def query(name, args):
        """提供固定限流响应，无实际网络。"""
        return types.CallToolResult(content=[], is_error=True,
            structured_content={"text": "API 调用失败：CUQPS_HAS_EXCEEDED_THE_LIMIT"})

    group = SimpleNamespace(call_tool=query, tools={"tool": SimpleNamespace(description="地点查询", input_schema={})})

    async def node(state):
        """运行真实工具观测包装。"""
        await executor._call_tool_once(group, "tool", {}, None)
        return {"done": True}

    graph = StateGraph(dict)
    graph.add_node("executor_node", node)
    graph.add_edge(START, "executor_node")
    graph.add_edge("executor_node", END)
    try:
        callback = recording.start()
        asyncio.run(graph.compile().ainvoke({}, config={"callbacks": [callback]}))
        trace = recording.snapshot()
    finally:
        recording.close()
    span = next(s for s in trace["spans"] if s["kind"] == "tool")
    assert span["status"] == "error"
    assert "CUQPS_HAS_EXCEEDED_THE_LIMIT" in span["error"]["message"]
    assert span["error"]["details"]["provider_code"] == "CUQPS_HAS_EXCEEDED_THE_LIMIT"


def test_argument_validation_keeps_specific_missing_field():
    """调用前的参数错误也提供具体字段原因，而非只保留通用错误码。"""
    group = SimpleNamespace(tools={"amap__maps_text_search": SimpleNamespace(
        name="maps_text_search", input_schema={"type": "object", "required": ["city"]})})
    result = asyncio.run(executor._run_tool(group, tool_call(1), asyncio.Semaphore(3), set(),
                                           lambda: True, lambda record: None, None))
    assert result["attempt_count"] == 0 and result["error_code"] == "invalid_tool_arguments"
    assert "city" in result["error_details"]["message"]
    assert result["error_details"]["source"] == "argument_validation"
