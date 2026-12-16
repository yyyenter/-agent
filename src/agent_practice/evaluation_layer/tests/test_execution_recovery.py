"""离线验证真实执行节点的分批、成果保留、缓存及请求上限。

依赖：pytest、真实 LangGraph 和业务节点，MCP 与模型使用固定替身。
产出：可复现的工程行为回归，不代表真实模型的任务准确率或裁判准确率。
"""

import asyncio
from contextlib import asynccontextmanager
import json
from types import SimpleNamespace
from uuid import uuid4

from langchain_core.messages import AIMessage
import pytest

from agent_practice.work import api
from agent_practice.work.execution_context import ExecutionContext, RequestLimitReached, execution_scope
from agent_practice.work.PLAN_API import Executor_node as executor
from agent_practice.work.PLAN_API import graph as city_graph
from agent_practice.work.PLAN_API import replan_node as replan
from agent_practice.work.PLAN_API.PLAN_contrast import (
    CityRequest, CityState, ComposeOutput, ExecuteInput, ExecuteOutput, ExecuteRoutingDecision,
    PlanOutput, REPLANINPUT, REPLANOUTPUT, ReplanModelDecision, Replan_requirements, ResearchTask, TaskAttempt, VerifiedFact,
)
from test_travelbench_adapters import offline_only


def task():
    """提供最小可核验任务，不依赖真实地图事实。"""
    return ResearchTask(task_id="county", goal="核实导航地点所属县", acceptance_criteria=["取得县名及来源"])


def tool_call(index, name="amap__maps_text_search", **arguments):
    """构造模型发出的标准工具调用，不把它当作已经发生的物理请求。"""
    return {"id": f"call_{index}", "name": name, "args": arguments, "type": "tool_call"}


@pytest.fixture
def tool_runtime(monkeypatch):
    """替换网络边界，保留真实节点循环、ToolNode 和缓存执行路径。"""
    received = []
    group = SimpleNamespace(tools={name: SimpleNamespace(name=native, input_schema={"type": "object"})
        for name, native in [("amap__maps_text_search", "maps_text_search"), ("amap__maps_geo", "maps_geo"),
                             ("amap__maps_regeocode", "maps_regeocode"),
                             ("amap__maps_direction_driving", "maps_direction_driving")]})

    @asynccontextmanager
    async def open_group(parameters):
        """提供本地工具注册表，不建立 MCP 会话。"""
        yield group

    async def query(group, name, arguments, pattern):
        """记录实际进入传输边界的次数，指定 bad 参数时返回固定查询错误。"""
        received.append((name, arguments))
        if arguments.get("address") == "bad":
            return None, "tool_error"
        return {"district": "测试县", "query": arguments}, None

    async def routing(messages, output_type):
        """保留执行结束后判断的调用位置，不改变节点职责。"""
        return ExecuteRoutingDecision(decision="replan", question=None)

    monkeypatch.setattr(executor, "open_tool_group", open_group)
    monkeypatch.setattr(executor, "build_mcp_params", lambda: [])
    monkeypatch.setattr(executor, "_call_tool_once", query)
    monkeypatch.setattr(executor, "call_structured_llm", routing)
    return group, received


def test_same_exec_continues_after_nine_then_four(monkeypatch, tool_runtime):
    """一轮提交九次、下一轮四次，十三次都执行且单批上限不会变成累计失败。"""
    replies = iter([AIMessage(content="", tool_calls=[tool_call(i, keywords=str(i)) for i in range(9)]),
                    AIMessage(content="", tool_calls=[tool_call(i, keywords=str(i)) for i in range(9, 13)]),
                    AIMessage(content="已取得查询资料")])

    async def model(messages, tools):
        """按确定顺序产生两轮查询与最终正文。"""
        return next(replies)

    monkeypatch.setattr(executor, "call_tools_llm", model)
    with execution_scope() as context:
        output = asyncio.run(executor.aexecutor_node(ExecuteInput(task=task())))
        assert context.tool_calls == 13
    assert len(tool_runtime[1]) == 13
    assert output.attempt.execution_status == "ok" and output.attempt.error_code is None
    assert len(output.attempt.result_data["tool_results"]) == 13


def test_failed_dag_branch_keeps_independent_success(monkeypatch, tool_runtime):
    """失败地理查询只阻断依赖路线，独立地点查询保留并得到 partial 交接。"""
    plan = {"calls": [
        {"call_id": "bad", "tool": "amap__maps_geo", "arguments": {"address": "bad"}},
        {"call_id": "good", "tool": "amap__maps_text_search", "arguments": {"keywords": "保留"}},
        {"call_id": "route", "tool": "amap__maps_direction_driving", "arguments": {"destination": "1,2"},
         "bindings": [{"argument": "origin", "source_call_id": "bad", "pointer": "/results/0/location"}]},
    ]}
    replies = iter([AIMessage(content="", tool_calls=[tool_call(1, name="run_mcp_tool_plan", **plan)]),
                    AIMessage(content="已有独立结果，路线缺资料")])

    async def model(messages, tools):
        """提供包含失败依赖和成功独立分支的同一个计划。"""
        return next(replies)

    monkeypatch.setattr(executor, "call_tools_llm", model)
    with execution_scope() as context:
        output = asyncio.run(executor.aexecutor_node(ExecuteInput(task=task())))
        assert len(context.records) == 3
    records = output.attempt.result_data["tool_results"]
    assert output.attempt.execution_status == "partial"
    assert any(r["error_code"] == "tool_dependency_failed" for r in records)
    assert any(r["error_code"] is None and r["data"]["district"] == "测试县" for r in records)
    assert len(tool_runtime[1]) == 2


def test_cross_exec_cache_replay_nineteen_intents_fourteen_queries(monkeypatch, tool_runtime):
    """本次重复形态的确定性回放：十四种参数、十九个意图，只发十四次物理查询。"""
    group, received = tool_runtime

    async def exercise():
        """两次独立 EXEC 调度共享请求上下文，第二轮复用五项成功结果。"""
        with execution_scope() as context:
            for batch in [list(range(9)), list(range(5)) + list(range(9, 14))]:
                submitted = set()
                for index in batch:
                    call = tool_call(uuid4().hex, keywords=str(index))
                    await executor._run_tool(group, call, asyncio.Semaphore(3), submitted,
                                             lambda: True, context.remember, None)
            assert context.tool_calls == 14 and context.cache_hits == 5
            assert sum(r.get("cache_hit", False) for r in context.records.values()) == 5
        with execution_scope() as fresh:
            await executor._run_tool(group, tool_call("new", keywords="0"), asyncio.Semaphore(3), set(),
                                     lambda: True, fresh.remember, None)
            assert fresh.tool_calls == 1 and not fresh.cache_hits

    asyncio.run(exercise())
    assert len(received) == 15


def test_concurrent_same_query_single_flight(monkeypatch, tool_runtime):
    """相同请求同时进入时共享物理查询，不生成 duplicate_tool_call 失败。"""
    group, received = tool_runtime
    original = executor._call_tool_once

    async def delayed_query(*args):
        """主动让出一次事件循环，确保其他请求遇到尚未完成的首次查询。"""
        await asyncio.sleep(0)
        return await original(*args)

    monkeypatch.setattr(executor, "_call_tool_once", delayed_query)

    async def exercise():
        """用真实异步任务同时请求同一组参数。"""
        with execution_scope() as context:
            sem, submitted = asyncio.Semaphore(3), set()
            outputs = await asyncio.gather(*(executor._run_tool(group, tool_call(i, keywords="同一个"),
                sem, submitted, lambda: True, context.remember, None) for i in range(3)))
            assert all(r["error_code"] is None for r in outputs)
            assert context.tool_calls == 1 and context.cache_hits == 2
    asyncio.run(exercise())
    assert len(received) == 1


@pytest.mark.parametrize("passed", [True, False])
def test_partial_attempt_can_be_reviewed_without_losing_raw_results(monkeypatch, passed):
    """采集部分完成后，保留原件与逐字段引用，允许核验通过或明确拒绝。"""
    record = {"call_id": "county-source", "tool": "amap__maps_regeocode", "data": {"district": "测试县"}, "error_code": None}
    attempt = TaskAttempt(task_id="county", execution_status="partial", error_code="tool_round_limit",
                          result_data={"tool_results": [record]})
    fact = VerifiedFact(source_call_id="county-source", path=["district"], value="测试县")

    async def model(messages, output_type):
        """注入核验判断，测试程序交接与引用检查，不声称模型语义正确。"""
        catalog = json.loads(messages[-1].content)["本次任务参考资料"]["evidence_catalog"]["entries"]
        assert output_type is ReplanModelDecision
        return ReplanModelDecision(verification="passed" if passed else "rejected", feedback="有来源的县名",
                                   verified_evidence_ids=[catalog[0]["evidence_id"]], next_action="compose")

    monkeypatch.setattr(replan, "call_structured_llm", model)
    output = asyncio.run(replan.areplan_node(REPLANINPUT(system_prompt="核验", attempt=attempt,
        remaining_plan=[task()], history=[])))
    assert output.attempt.result_data == attempt.result_data
    assert output.attempt.verified_facts == [fact]
    assert output.attempt.verification == ("passed" if passed else "rejected")
    assert bool(output.remaining_plan) is not passed
    with pytest.raises(ValueError):
        replan.validate_verified_facts([fact.model_copy(update={"value": "编造县"})], [record])


def test_request_model_and_http_budget_reserve_closing_calls():
    """普通调用到保留区停止，收尾可以使用配额，超过硬上限仍拒绝。"""
    from agent_practice.work.execution_context import closing_model_calls
    with execution_scope(ExecutionContext(model_limit=5, http_limit=5)) as context:
        context.reserve_model()
        context.reserve_model()
        with pytest.raises(RequestLimitReached):
            context.reserve_model()
        with closing_model_calls():
            for _ in range(3):
                context.reserve_model()
            with pytest.raises(RequestLimitReached):
                context.reserve_model()
    assert context.model_calls == 5


def test_real_graph_stops_replanning_with_shared_request_context(monkeypatch):
    """持续失败的真实图不再依赖高递归上限终止，成果和停止原因可见。"""
    entries = []

    async def plan(inputs):
        """始终返回同一未解决任务。"""
        entries.append("plan")
        return PlanOutput(decision="ready", tasks=[task()])

    async def execute(inputs):
        """注入无法获得资料的情况。"""
        entries.append("execute")
        return ExecuteOutput(attempt=TaskAttempt(task_id="county", execution_status="failed", error_code="tool_error"))

    async def review(inputs):
        """持续请求重规划，由程序上限阻止无限循环。"""
        return REPLANOUTPUT(attempt=inputs.attempt.model_copy(update={"verification": "rejected"}),
                            next_action="plan", remaining_plan=[task()], requirements=Replan_requirements(Issues="缺资料"))

    async def compose(inputs):
        """收尾说明没有资料。"""
        entries.append("compose")
        return ComposeOutput(status="failed", text="资料不足，无法确认")

    for name, value in [("aplan_node", plan), ("aexecutor_node", execute), ("areplan_node", review), ("acompose_node", compose)]:
        monkeypatch.setattr(city_graph, name, value)
    initial = CityState(request=CityRequest(user_id="offline", text="核实县名")).model_dump(mode="json")
    with execution_scope() as context:
        result = asyncio.run(city_graph.graph.ainvoke(initial, config={"configurable": {"thread_id": uuid4().hex}}))
    assert result["status"] == "failed" and context.stop_reason == "request_no_progress"
    assert entries == ["plan", "execute", "plan", "execute", "compose"]


def test_original_large_result_is_not_replaced_by_model_excerpt(monkeypatch, tool_runtime):
    """发送模型时可以压缩，任务历史保存的成功原结果仍完整。"""
    raw = {"body": "完整工具原文" * 5000}

    async def query(group, name, args, pattern):
        """只返回本地大对象，不发送请求。"""
        return raw, None

    replies = iter([AIMessage(content="", tool_calls=[tool_call(1, keywords="地点")]), AIMessage(content="已取得资料")])

    async def model(messages, tools):
        """返回一次查询后结束。"""
        return next(replies)

    monkeypatch.setattr(executor, "_call_tool_once", query)
    monkeypatch.setattr(executor, "call_tools_llm", model)
    with execution_scope():
        output = asyncio.run(executor.aexecutor_node(ExecuteInput(task=task())))
    assert output.attempt.result_data["tool_results"][0]["data"] == raw


def test_existing_result_can_be_handed_off_without_new_tool_call(monkeypatch, tool_runtime):
    """执行模型直接复用资料结束时，原调用 ID 仍出现在交给 REPLAN 的记录中。"""
    record = {"call_id": "prior", "tool": "amap__maps_text_search", "arguments": {"keywords": "地点"},
              "error_code": None, "data": {"district": "测试县"}}

    async def model(messages, tools):
        """模型使用输入资料，直接结束，无新查询。"""
        return AIMessage(content="已有查询足够核验")

    monkeypatch.setattr(executor, "call_tools_llm", model)
    with execution_scope():
        output = asyncio.run(executor.aexecutor_node(ExecuteInput(task=task(), previous_results=[record])))
    assert output.attempt.result_data["tool_results"] == [record]
    assert tool_runtime[1] == []


def test_api_normalizes_budget_stop_wrapped_by_real_sdk():
    """真实 OpenAI SDK 包装 HTTP 钩子异常后，应用仍收到统一预算停止类型。"""
    import httpx
    from openai import AsyncOpenAI
    sent = []

    async def response(request):
        """仅内存返回 503，诱发 SDK 内部重试。"""
        sent.append(request)
        return httpx.Response(503, json={"error": {"message": "offline transient"}})

    async def exercise():
        """工作区最多一条 HTTP，重试在发出之前受阻。"""
        with execution_scope(ExecutionContext(http_limit=4)) as context:
            async with httpx.AsyncClient(transport=httpx.MockTransport(response),
                    event_hooks={"request": [context.before_model_http]}) as transport:
                async with AsyncOpenAI(api_key="offline", base_url="https://offline.invalid/v1",
                                       http_client=transport, max_retries=2) as client:
                    class Model:
                        """将真实 SDK 调用接入业务现有 ainvoke 边界。"""

                        async def ainvoke(self, messages):
                            """只访问内存 HTTP 传输。"""
                            return await client.chat.completions.create(model="offline", messages=messages)

                    with pytest.raises(RequestLimitReached, match="request_http_budget"):
                        await api._invoke_model(Model(), [{"role": "user", "content": "offline"}])
            assert context.http_attempts == 1 and context.model_calls == 1
    asyncio.run(exercise())
    assert len(sent) == 1


def test_city_port_user_isolation_and_fresh_context_on_resume(monkeypatch):
    """两个用户各自等待和恢复，四次消息的上下文与计数互相隔离。"""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt
    from agent_practice.work.PLAN_API.city_port import CityPort
    from agent_practice.work.execution_context import current_execution
    from agent_practice.work.PLAN_API.PLAN_contrast import UserQuestion
    contexts = []

    async def ask(state):
        """真实图中断与恢复，但不用模型与 MCP。"""
        context = current_execution()
        contexts.append(context)
        assert context.model_calls == context.tool_calls == context.cache_hits == 0
        context.reserve_model()
        answer = interrupt(UserQuestion(question_id="question", field="destination", text="去哪？").model_dump(mode="json"))
        return {"status": "completed", "final_output": state.request.user_id + ":" + answer["text"]}

    builder = StateGraph(CityState)
    builder.add_node("ask_user_node", ask)
    builder.add_edge(START, "ask_user_node")
    builder.add_edge("ask_user_node", END)
    monkeypatch.setattr(city_graph, "graph", builder.compile(checkpointer=InMemorySaver()))
    port = CityPort()
    assert port.run(CityRequest(user_id="a", trip_id="t", text="出行")).status == "waiting_user"
    assert port.run(CityRequest(user_id="b", trip_id="t", text="出行")).status == "waiting_user"
    assert port.run(CityRequest(user_id="a", trip_id="t", text="南京")).text == "a:南京"
    assert port.run(CityRequest(user_id="b", trip_id="t", text="上海")).text == "b:上海"
    assert len({id(context) for context in contexts}) == 4


def test_tool_retry_stop_preserves_first_error_and_successful_sibling(monkeypatch, tool_runtime):
    """重试额度耗尽仍保留首次失败，不被零尝试的预算拦截记录覆盖。"""
    group, _ = tool_runtime

    async def query(group, name, args, pattern):
        """制造一个允许重试的超时。"""
        return None, "tool_timeout"

    monkeypatch.setattr(executor, "_call_tool_once", query)

    async def exercise():
        """只有一次工具配额，首次失败后不能实际发出重试。"""
        with execution_scope(ExecutionContext(tool_limit=1)) as context:
            result = await executor._run_tool(group, tool_call(1, keywords="地点"), asyncio.Semaphore(3), set(),
                                               lambda: True, context.remember, None)
            assert result["attempt_count"] == 1 and result["error_code"] == "tool_timeout"
            assert result["attempt_errors"] == ["tool_timeout"]
            assert context.tool_calls == 1 and context.stop_reason == "request_tool_budget"
    asyncio.run(exercise())


@pytest.mark.parametrize("with_facts", [False, True])
def test_city_port_hard_stop_delivers_only_previously_verified_facts(monkeypatch, with_facts):
    """模型硬上限阻止收尾调用时，真实入口从最近 checkpoint 保留已核验事实。"""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from agent_practice.work.PLAN_API.city_port import CityPort
    from agent_practice.work.execution_context import current_execution

    async def seed(state):
        """固定注入一条已完成核验的来源引用，用于验证硬停止后的读取。"""
        facts = [VerifiedFact(source_call_id="source", path=["district"], value="测试县")] if with_facts else []
        current_execution().verified_facts = [fact.model_dump(mode="json") for fact in facts]
        attempt = TaskAttempt(task_id="county", execution_status="partial", error_code="tool_round_limit",
            verification="rejected", verified_facts=facts, result_data={"tool_results": [
                {"call_id": "source", "data": {"district": "测试县"}, "error_code": None}]})
        return {"history": [attempt.model_dump(mode="json")]}

    async def stop(state):
        """模拟调用前已达到硬上限，禁止继续发送任何请求。"""
        context = current_execution()
        raise RequestLimitReached(context.stop("request_model_budget"))

    builder = StateGraph(CityState)
    builder.add_node("replan_node", seed)
    builder.add_node("compose_node", stop)
    builder.add_edge(START, "replan_node")
    builder.add_edge("replan_node", "compose_node")
    builder.add_edge("compose_node", END)
    monkeypatch.setattr(city_graph, "graph", builder.compile(checkpointer=InMemorySaver()))
    result = CityPort().run(CityRequest(user_id="offline", text="所属县在哪"))
    assert result.status == ("partial" if with_facts else "failed")
    assert ("测试县" in result.text) is with_facts
    assert "完整结论" in result.text if with_facts else "暂时无法确认" in result.text
