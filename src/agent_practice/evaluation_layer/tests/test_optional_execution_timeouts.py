"""离线验证任务与网络时限可禁用，正数时限和调用预算仍正常生效。

依赖：真实业务上下文、CityPort、EXEC与既有离线工具夹具。产出：时限语义回归。
下游：取消默认任务、模型及MCP网络时限后的验收；不访问真实模型或工具网络。
"""

import asyncio
from math import isinf
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage

from agent_practice.work import execution_context
from agent_practice.work import api, config
from agent_practice.work.tools import MCP
from agent_practice.work.execution_context import ExecutionContext, RequestLimitReached, current_execution
from agent_practice.work.PLAN_API import Executor_node as executor, graph as city_graph
from agent_practice.work.PLAN_API.city_port import CityPort
from agent_practice.work.PLAN_API.PLAN_contrast import CityRequest, CityState, ExecuteInput
from test_execution_recovery import tool_runtime, task
from test_travelbench_adapters import offline_only


def test_disabled_request_deadline_keeps_call_limits(monkeypatch):
    """时间跨过旧300秒后仍可工作，但模型调用上限不会随时限一起被删除。"""
    now = [0]
    monkeypatch.setattr(execution_context, "monotonic", lambda: now[0])
    context = ExecutionContext(timeout=0, model_limit=4)
    now[0] = 100000
    assert context.remaining_seconds is None
    context.reserve_model()
    with pytest.raises(RequestLimitReached, match="model_budget"):
        context.reserve_model()


def test_positive_request_deadline_still_stops(monkeypatch):
    """显式正数时限保持兼容，负数不能被误认为无时限。"""
    now = [0]
    monkeypatch.setattr(execution_context, "monotonic", lambda: now[0])
    context = ExecutionContext(timeout=2)
    now[0] = 3
    with pytest.raises(RequestLimitReached, match="request_timeout"):
        context.reserve_tool()
    with pytest.raises(ValueError):
        ExecutionContext(timeout=-1)


def test_city_port_passes_no_total_timeout(monkeypatch):
    """完整业务入口在禁用模式下等待图完成，不把0当成立即取消。"""
    monkeypatch.setattr(execution_context.config, "REQUEST_TIMEOUT", 0)

    async def invoke(state, config):
        """在真实业务上下文中返回完成结果，无任何网络。"""
        assert current_execution().remaining_seconds is None
        await asyncio.sleep(0)
        return {**state, "status": "completed", "final_output": "正常完成"}

    monkeypatch.setattr(city_graph, "graph", SimpleNamespace(ainvoke=invoke))
    result = CityPort().run(CityRequest(user_id="offline", text="继续执行"))
    assert result.status == "completed" and result.text == "正常完成"


def test_executor_zero_timeout_includes_post_collection_routing(monkeypatch, tool_runtime):
    """EXEC禁用总时限后，采集与执行后判断都使用None，不能跳过收尾判断。"""
    original_wait = asyncio.wait_for
    seen = []

    async def wait(awaitable, timeout):
        """记录实际传递的时限，仍调用真实事件循环等待。"""
        seen.append(timeout)
        return await original_wait(awaitable, timeout)

    async def model(messages, tools):
        """用已有资料完成采集，保留实际执行器与后续路由逻辑。"""
        return AIMessage(content="资料已查完")

    monkeypatch.setattr(executor, "_NODE_TIMEOUT", 0)
    monkeypatch.setattr(executor, "call_tools_llm", model)
    monkeypatch.setattr(asyncio, "wait_for", wait)
    result = asyncio.run(executor.aexecutor_node(ExecuteInput(task=task())))
    assert result.attempt.error_code is None and seen.count(None) >= 2


def test_explicit_executor_timeout_is_still_respected(monkeypatch, tool_runtime):
    """显式恢复节点时限时，超时仍以真实状态交接，不伪装成功。"""
    async def model(messages, tools):
        """用短等待触发测试中的更短节点时限。"""
        await asyncio.sleep(0.02)
        return AIMessage(content="不应到达")

    monkeypatch.setattr(executor, "_NODE_TIMEOUT", 0.0001)
    monkeypatch.setattr(executor, "call_tools_llm", model)
    result = asyncio.run(executor.aexecutor_node(ExecuteInput(task=task())))
    assert result.attempt.execution_status == "failed" and result.attempt.error_code == "execute_timeout"


@pytest.mark.parametrize("value, expected", [(None, None), ("0", None), ("1.25", 1.25)])
def test_network_timeout_configuration(monkeypatch, value, expected):
    """未配置与0均取消网络时限，显式正数保持可配置。"""
    monkeypatch.delenv("PRACTICE_TEST_TIMEOUT", raising=False)
    if value is not None:
        monkeypatch.setenv("PRACTICE_TEST_TIMEOUT", value)
    assert config.optional_timeout("PRACTICE_TEST_TIMEOUT") == expected


@pytest.mark.parametrize("value", ["-1", "nan", "inf"])
def test_invalid_network_timeout_is_rejected(monkeypatch, value):
    """拒绝不明确的负数和非有限外部配置，避免静默改变等待语义。"""
    monkeypatch.setenv("PRACTICE_TEST_TIMEOUT", value)
    with pytest.raises(ValueError):
        config.optional_timeout("PRACTICE_TEST_TIMEOUT")


@pytest.mark.parametrize("seconds", [None, 1.25])
def test_real_model_clients_use_configured_timeout(monkeypatch, seconds):
    """检查实际LangChain/OpenAI/HTTP客户端，防止None被SDK回退为默认600秒。"""
    monkeypatch.setattr(api, "LLM_TIMEOUT", seconds)
    monkeypatch.setenv("GLM_API_KEY", "offline-key")
    monkeypatch.setenv("GLM_MODEL_NAME", "offline-model")
    monkeypatch.setenv("GLM_API_BASE", "https://offline.invalid/v1")

    async def inspect_clients():
        """只构建并关闭真实客户端，不发出网络请求。"""
        async with httpx.AsyncClient(timeout=seconds) as client:
            model = api._build_llm(client)
            assert client.timeout.read == seconds and client.timeout.write == seconds
            configured = model.root_async_client.timeout
            assert configured is None if seconds is None else configured == seconds

    asyncio.run(inspect_clients())


@pytest.mark.parametrize("seconds", [None, 2.5])
def test_mcp_transport_and_session_have_no_hidden_defaults(monkeypatch, seconds):
    """同时核验传输30/300秒和会话12秒都被配置覆盖，而非只取消其中一层。"""
    import httpx2
    monkeypatch.setattr(config, "MCP_READ_TIMEOUT", seconds)
    monkeypatch.setattr(MCP, "MCP_READ_TIMEOUT", seconds)
    monkeypatch.setenv("AMAP_MAPS_API_KEY", "offline-amap")
    monkeypatch.setenv("TAVILY_API_KEY", "offline-tavily")
    servers = config.build_mcp_params()
    seen = []

    class OfflineGroup:
        """替换MCP传输边界，检查传给真实SDK参数类型的值。"""

        def __init__(self, **kwargs):
            """建立离线工具注册表。"""
            self.tools = {}

        async def __aenter__(self):
            """进入测试会话。"""
            return self

        async def __aexit__(self, *args):
            """退出测试会话，不持有连接。"""

        async def connect_to_server(self, server, session):
            """按实际SDK组装HTTP时限，确认会话读超时没有残留默认值。"""
            timeout = httpx2.Timeout(server.timeout, read=server.sse_read_timeout)
            if seconds is None:
                assert all(isinf(value) for value in timeout.as_dict().values())
            else:
                assert all(value == seconds for value in timeout.as_dict().values())
            assert session.read_timeout_seconds == seconds
            self.tools[str(len(self.tools))] = object()
            seen.append(server)

    monkeypatch.setattr(MCP, "ClientSessionGroup", OfflineGroup)

    async def inspect_sessions():
        """走实际业务会话组入口，覆盖两个提供方。"""
        async with MCP.open_tool_group(servers):
            assert len(seen) == 2

    asyncio.run(inspect_sessions())


def test_tool_retry_with_disabled_network_timeout_and_explicit_node_deadline(monkeypatch, tool_runtime):
    """节点仍有时限、网络不限时时，短暂失败后的重试不发生None比较异常。"""
    from test_execution_recovery import tool_call
    calls = []
    replies = iter([AIMessage(content="", tool_calls=[tool_call(1, keywords="地点")]),
                    AIMessage(content="已有资料")])

    async def query(group, name, arguments, pattern):
        """首次临时失败，随后成功，验证实际重试分支。"""
        calls.append(arguments)
        return (None, "tool_timeout") if len(calls) == 1 else ({"district": "测试县"}, None)

    async def model(messages, tools):
        """固定生成一次查询和结束消息。"""
        return next(replies)

    monkeypatch.setattr(executor, "_NODE_TIMEOUT", 10)
    monkeypatch.setattr(executor, "MCP_READ_TIMEOUT", None)
    monkeypatch.setattr(executor, "_call_tool_once", query)
    monkeypatch.setattr(executor, "call_tools_llm", model)
    result = asyncio.run(executor.aexecutor_node(ExecuteInput(task=task())))
    assert len(calls) == 2 and result.attempt.execution_status == "ok"
