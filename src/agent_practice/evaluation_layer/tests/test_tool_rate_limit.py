"""离线验证高德请求间隔覆盖并发、重试、跨事件循环及路线子图。

依赖：现有MCP入口、EXEC和pytest；使用虚拟时钟及固定工具响应。
产出：限速行为回归。下游：开发者与CI，不代表账号真实配额验证。
"""

import asyncio
from types import SimpleNamespace

import pytest
from mcp import types

from agent_practice.work.tools import MCP, route_plan
from agent_practice.work.PLAN_API import Executor_node as executor
from test_execution_recovery import tool_call
from test_travelbench_adapters import offline_only


@pytest.fixture
def clock(monkeypatch):
    """用可推进的时钟验证发送间隔，不真实等待1.1秒。"""
    state = SimpleNamespace(now=0.0, sleeps=[])
    real_sleep = asyncio.sleep

    async def sleep(seconds):
        """允许其他任务先运行，再推进虚拟时间。"""
        await real_sleep(0)
        state.sleeps.append(seconds)
        state.now += seconds

    monkeypatch.setattr(MCP, "_AMAP_NEXT_ALLOWED", 0.0)
    monkeypatch.setattr(MCP, "AMAP_MIN_INTERVAL", 1.1)
    monkeypatch.setattr(MCP, "monotonic", lambda: state.now)
    monkeypatch.setattr(MCP.asyncio, "sleep", sleep)
    return state


def test_simultaneous_amap_queries_are_spaced(clock):
    """并发请求在等待后重新争取发送时机，不能一起突发。"""
    sent = []

    async def query(index):
        """模拟不同高德接口同时申请发送。"""
        await MCP.wait_for_tool_slot(f"amap__tool_{index}")
        sent.append(clock.now)

    async def exercise():
        """模拟EXEC一批六个并发请求。"""
        await asyncio.gather(*(query(i) for i in range(6)))

    asyncio.run(exercise())
    assert len(sent) == 6
    assert all(b - a >= 1.1 - 1e-8 for a, b in zip(sent, sent[1:]))


def test_limit_is_shared_across_event_loops(clock):
    """不同CityPort请求创建新事件循环也不能重置限速状态。"""
    asyncio.run(MCP.wait_for_tool_slot("amap__maps_search_detail"))
    asyncio.run(MCP.wait_for_tool_slot("amap__maps_search_detail"))
    assert clock.now == pytest.approx(1.1)


def test_other_providers_do_not_wait(clock):
    """Tavily不占用高德发送时机。"""
    asyncio.run(MCP.wait_for_tool_slot("tavily__tavily_search"))
    assert not clock.sleeps and MCP._AMAP_NEXT_ALLOWED == 0


def test_explicit_zero_disables_spacing(monkeypatch, clock):
    """显式0可关闭限速，而非误变成无限等待。"""
    monkeypatch.setattr(MCP, "AMAP_MIN_INTERVAL", 0)
    for _ in range(4):
        asyncio.run(MCP.wait_for_tool_slot("amap__maps_search_detail"))
    assert not clock.sleeps


def test_early_wakeup_rechecks_deadline(monkeypatch, clock):
    """定时器提前唤醒后重新检查，不能直接放行请求。"""
    asyncio.run(MCP.wait_for_tool_slot("amap__maps_geo"))
    waits = []

    async def sleep(seconds):
        """第一次提前返回，第二次才推进至允许时刻。"""
        waits.append(seconds)
        if len(waits) > 1:
            clock.now += seconds

    monkeypatch.setattr(MCP.asyncio, "sleep", sleep)
    asyncio.run(MCP.wait_for_tool_slot("amap__maps_geo"))
    assert len(waits) == 2 and clock.now == pytest.approx(1.1)


def test_cancellation_does_not_reserve_a_future_slot(monkeypatch, clock):
    """取消等待者不会消耗一个未来时隙，也不会阻塞后续请求。"""
    async def exercise():
        """先占用当前时隙，再取消排队请求。"""
        await MCP.wait_for_tool_slot("amap__maps_geo")
        started = asyncio.Event()

        async def sleep(seconds):
            """停在等待中，交由测试发出取消。"""
            started.set()
            await asyncio.Future()

        monkeypatch.setattr(MCP.asyncio, "sleep", sleep)
        waiter = asyncio.create_task(MCP.wait_for_tool_slot("amap__maps_geo"))
        await started.wait()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert MCP._AMAP_NEXT_ALLOWED == pytest.approx(1.1)
        clock.now = 1.1
        await MCP.wait_for_tool_slot("amap__maps_geo")

    asyncio.run(exercise())


def test_actual_tool_retry_passes_through_same_limiter(clock):
    """临时错误后的重试必须同样限速，并保留首次失败原因。"""
    sent = []

    async def query(name, args):
        """第一次模拟断连，第二次成功，不访问网络。"""
        sent.append(clock.now)
        if len(sent) == 1:
            raise asyncio.TimeoutError("测试超时")
        return types.CallToolResult(content=[], structured_content={"name": "测试地点"})

    group = SimpleNamespace(call_tool=query, tools={"amap__maps_text_search": SimpleNamespace(
        name="maps_text_search", description="地点查询", input_schema={"type": "object"})})
    result = asyncio.run(executor._run_tool(group, tool_call(1), asyncio.Semaphore(3), set(),
                                           lambda: True, lambda record: None, None))
    assert result["error_code"] is None and result["attempt_count"] == 2
    assert sent == pytest.approx([0, 1.1])
    assert result["attempt_failure_details"][0]["message"] == "测试超时"


def test_executor_and_route_graph_share_spacing(clock):
    """路线子图不能绕过EXEC已经使用的高德限速状态。"""
    sent = []

    async def query(name, args):
        """提供可供路线子图解析的固定结果。"""
        sent.append(clock.now)
        return types.CallToolResult(content=[], structured_content={"route": {"paths": [{"duration": "60"}]}})

    group = SimpleNamespace(call_tool=query, tools={"amap__driving": SimpleNamespace(
        name="maps_direction_driving", input_schema={"type": "object"})})

    async def exercise():
        """先走EXEC实际调用边界，再走真实路线子图。"""
        await executor._request_tool_once(group, "amap__driving", {}, None)
        result = await route_plan.plan_driving_route(group, "118.8,32.1", "118.7,32.2")
        assert result["route"]["paths"]

    asyncio.run(exercise())
    assert sent == pytest.approx([0, 1.1])
