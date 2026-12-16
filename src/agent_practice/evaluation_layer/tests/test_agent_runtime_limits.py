"""离线检查评估调用预算，并复现业务图失败后反复重规划的路径。

依赖：真实 LangGraph、业务适配器和固定节点输出；不加载配置凭据或访问网络。
产出：预算保护及循环风险证据，不代表用户那次 61 次调用的已证实原因。
"""

import asyncio
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest
from langgraph.errors import GraphRecursionError

from agent_practice.runtime.run_live_evaluation import AgentCallBudget, AgentCallBudgetExceeded
from agent_practice.work.PLAN_API import graph as city_graph
from agent_practice.work.PLAN_API.PLAN_contrast import (
    CityRequest, CityState, ComposeOutput, ExecuteOutput, PlanOutput, REPLANOUTPUT,
    Replan_requirements, ResearchTask, TaskAttempt,
)
from test_travelbench_adapters import offline_only


def test_logical_budget_stops_before_extra_model_call_and_restores_api():
    """超过预算不能再进入原模型方法，且评估退出后恢复原始方法。"""
    received = []

    async def original(model, messages):
        """计数固定替身的实际进入次数，不产生模型请求。"""
        received.append(messages)
        return "response"

    def build(client):
        """模拟现有客户端构造函数，供检查钩子恢复。"""
        return client

    api = SimpleNamespace(_invoke_model=original, _build_llm=build)
    budget = AgentCallBudget(max_calls=2)

    async def exercise():
        """在同一个异步任务里跨过限制，验证第三次在调用前停止。"""
        with budget.attach(api):
            assert await api._invoke_model(None, ["one"]) == "response"
            assert await api._invoke_model(None, ["two"]) == "response"
            with pytest.raises(AgentCallBudgetExceeded):
                await api._invoke_model(None, ["three"])

    asyncio.run(exercise())
    assert received == [["one"], ["two"]]
    assert api._invoke_model is original and api._build_llm is build
    assert budget.snapshot()["logical_calls"] == 2


def test_http_budget_counts_internal_retry_attempts_before_network():
    """同一次逻辑调用的重复 HTTP 尝试也受上限约束，不仅统计模型方法入口。"""
    budget = AgentCallBudget(max_calls=2)

    async def exercise():
        """使用真实 HTTPX 内存传输，第三次请求不得到达传输层。"""
        received = []

        async def reply(request):
            """只记录已实际进入内存传输层的尝试。"""
            received.append(request)
            return httpx.Response(503)

        async with httpx.AsyncClient(transport=httpx.MockTransport(reply),
                event_hooks={"request": [budget.before_http], "response": [budget.after_http]}) as client:
            await client.post("https://offline.invalid/v1/chat/completions")
            await client.post("https://offline.invalid/v1/chat/completions")
            with pytest.raises(AgentCallBudgetExceeded):
                await client.post("https://offline.invalid/v1/chat/completions")
        assert len(received) == 2

    asyncio.run(exercise())
    assert budget.snapshot()["http_attempts"] == 2
    assert budget.stop_reason == "agent_http_attempt_budget"
    assert [item["status_code"] for item in budget.http_attempts] == [503, 503]


def test_real_openai_sdk_retries_are_seen_and_capped():
    """真实 OpenAI SDK 的一次调用会因 503 重试，HTTP 钩子须逐次记录并拦住超额请求。"""
    from openai import APIConnectionError, AsyncOpenAI
    budget = AgentCallBudget(max_calls=2)
    received = []

    async def reply(request):
        """固定返回可重试状态，网络传输仍完全在内存中。"""
        received.append(request)
        return httpx.Response(503, json={"error": {"message": "offline unavailable", "type": "server_error"}})

    async def exercise():
        """SDK 可尝试三次，但第三次在 HTTP 传输之前即被预算拦截。"""
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply),
                event_hooks={"request": [budget.before_http], "response": [budget.after_http]}) as transport:
            async with AsyncOpenAI(api_key="offline", base_url="https://offline.invalid/v1",
                                   max_retries=2, http_client=transport) as client:
                with pytest.raises(APIConnectionError):
                    await client.chat.completions.create(model="offline", messages=[{"role": "user", "content": "test"}])

    asyncio.run(exercise())
    assert len(received) == 2 and budget.snapshot()["http_attempts"] == 2
    assert budget.stop_reason == "agent_http_attempt_budget"


@pytest.mark.parametrize("rejected", [False, True])
def test_real_business_graph_replanning_is_bounded_only_by_graph_limit(rejected):
    """复现当前控制流：失败持续返回 PLAN 时不会自行终止，由测试图步数上限拦住。

    替换的只是节点业务输出，实际状态适配和条件边仍来自项目图；不模拟计费次数。
    成功对照应只经过一遍 PLAN、EXECUTE、REPLAN、COMPOSE。
    """
    entries = []
    task = ResearchTask(task_id="county", goal="核实景区所属县", acceptance_criteria=["返回县名和来源"])

    async def plan(inputs):
        """每轮保留同一项待核实任务。"""
        entries.append("plan")
        return PlanOutput(decision="ready", tasks=[task])

    async def execute(inputs):
        """注入持续查询失败，或提供成功对照，均不连接 MCP。"""
        entries.append("execute")
        return ExecuteOutput(attempt=TaskAttempt(task_id=task.task_id,
            execution_status="failed" if rejected else "ok",
            error_code="mcp_setup_failed" if rejected else None))

    async def replan(inputs):
        """失败时持续要求重规划；成功时交付，不做模型请求。"""
        entries.append("replan")
        return REPLANOUTPUT(attempt=inputs.attempt.model_copy(update={"verification": "rejected" if rejected else "passed"}),
            next_action="plan" if rejected else "compose", remaining_plan=[task] if rejected else [],
            requirements=Replan_requirements(Issues="查询仍失败") if rejected else None)

    async def compose(inputs):
        """返回固定的离线交付结果。"""
        entries.append("compose")
        return ComposeOutput(status="completed", text="离线成功对照")

    config = {"configurable": {"thread_id": uuid4().hex}, "recursion_limit": 18}
    initial = CityState(request=CityRequest(user_id="offline-budget", text="核实景区所属县")).model_dump(mode="json")
    with patch.object(city_graph, "aplan_node", plan), patch.object(city_graph, "aexecutor_node", execute), \
         patch.object(city_graph, "areplan_node", replan), patch.object(city_graph, "acompose_node", compose):
        if rejected:
            with pytest.raises(GraphRecursionError):
                asyncio.run(city_graph.graph.ainvoke(initial, config=config))
            assert Counter(entries) == {"plan": 6, "execute": 6, "replan": 6}
        else:
            result = asyncio.run(city_graph.graph.ainvoke(initial, config=config))
            assert result["status"] == "completed"
            assert entries == ["plan", "execute", "replan", "compose"]
