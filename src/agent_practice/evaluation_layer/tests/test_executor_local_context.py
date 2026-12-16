"""离线验证真实 EXEC 的本地读取、同批门禁、失败锁定与重新决策。"""

import asyncio
import json
from pathlib import Path
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from agent_practice.work.PLAN_API import Executor_node as executor
from agent_practice.work.PLAN_API import graph as city_graph
from agent_practice.work.PLAN_API.PLAN_contrast import CityRequest, CityState, ExecuteInput, ExecuteOutput, TaskAttempt
from agent_practice.work.tools import local_context
from agent_practice.work.tools.local_context import CONTEXT_TOOL_NAME, LocalContext
from test_execution_recovery import task, tool_call, tool_runtime
from test_travelbench_adapters import offline_only


@pytest.fixture(autouse=True)
def isolated_context_root(monkeypatch):
    """临时快照置于项目 runtime，各测试独立，结束后只删除本测试文件。"""
    root = Path(__file__).resolve().parents[2] / "runtime" / "context-tests" / uuid4().hex
    monkeypatch.setattr(local_context, "CONTEXT_ROOT", root)
    yield root
    if root.exists():
        for path in root.glob("*.json"):
            path.unlink()
        root.rmdir()


def test_reader_pages_arbitrary_fields_and_reports_missing():
    store = LocalContext({"new_field": {"nested/key": ["完整资料" * 20]}})
    pointer = "/new_field/nested~1key/0"
    page = store.read({"pointer": pointer, "max_chars": 7})
    assert page["truncated"] and page["next_offset"] == 7
    tail = store.read({"pointer": pointer, "offset": 7})
    assert page["content"] + tail["content"] == "完整资料" * 20
    assert store.read({})["content"] == json.dumps(store.manifest, ensure_ascii=False, indent=2)
    assert store.read({"pointer": "/missing"})["error_code"] == "invalid_context_request"
    assert store.read({"pointer": "/new_field/nested~1key/-1"})["error_code"] == "invalid_context_request"


@pytest.mark.parametrize("arguments", [{"path": "../other.json"}, {"offset": -1},
                                       {"max_chars": 6001}, {"offset": "0"}])
def test_reader_rejects_arbitrary_paths_and_invalid_ranges(arguments):
    store = LocalContext({"request": "本次请求"})
    assert store.read(arguments)["error_code"] == "invalid_context_request"


def test_snapshots_are_isolated_redacted_and_detect_changes(monkeypatch):
    monkeypatch.setenv("GLM_API_KEY", "offline-context-secret")
    first = LocalContext({"request": "位置 A offline-context-secret"})
    second = LocalContext({"request": "位置 B"})
    assert "offline-context-secret" not in first.path.read_text(encoding="utf-8")
    assert "位置 A" in first.read({"pointer": "/request"})["content"]
    assert second.read({"pointer": "/request"})["content"] == "位置 B"
    first.path.write_text("{}", encoding="utf-8")
    assert first.read({"pointer": "/request"})["error_code"] == "context_snapshot_changed"


def test_mixed_batch_defers_all_business_including_dag_then_replans(monkeypatch, tool_runtime):
    calls = 0

    async def model(messages, tools):
        nonlocal calls
        calls += 1
        if calls == 1:
            payload = json.loads(messages[-1].content)["本次任务参考资料"]
            assert "本地完整资料入口" in payload
            assert "118.83596" not in messages[-1].content
            assert any(item["name"] == CONTEXT_TOOL_NAME for item in tools)
            return AIMessage(content="先查清起点", tool_calls=[
                tool_call(1, "amap__maps_geo", address="玄武湖代理起点"),
                tool_call(2, CONTEXT_TOOL_NAME, pointer="/context/request"),
                tool_call(3, "run_mcp_tool_plan", calls=[
                    {"call_id": "child", "tool": "amap__maps_geo", "arguments": {"address": "不应执行"}}]),
            ])
        if calls == 2:
            assert tool_runtime[1] == []
            replies = {item.tool_call_id: json.loads(item.content) for item in messages if isinstance(item, ToolMessage)}
            assert replies["call_1"]["error_code"] == "deferred_for_context"
            assert replies["call_3"]["error_code"] == "deferred_for_context"
            assert "118.83596" in replies["call_2"]["content"]
            # 读取后新建调用，不能恢复读取前的代理起点请求。
            return AIMessage(content="", tool_calls=[tool_call(4, "amap__maps_regeocode", location="118.83596,32.12610")])
        return AIMessage(content="已按用户实际位置查询")

    monkeypatch.setattr(executor, "call_tools_llm", model)
    result = asyncio.run(executor.aexecutor_node(ExecuteInput(
        task=task(), context_data={"request": "经度 118.83596，纬度 32.12610"})))
    assert result.attempt.execution_status == "ok"
    assert len(tool_runtime[1]) == 1
    assert tool_runtime[1][0][1] == {"location": "118.83596,32.12610"}
    assert len(result.attempt.result_data["context_reads"]) == 1
    assert all(record["tool"] != CONTEXT_TOOL_NAME for record in result.attempt.result_data["tool_results"])


def test_failed_read_locks_business_until_valid_read(monkeypatch, tool_runtime):
    calls = 0

    async def model(messages, tools):
        nonlocal calls
        calls += 1
        if calls == 1:
            return AIMessage(content="", tool_calls=[tool_call(1, CONTEXT_TOOL_NAME, pointer="/missing")])
        if calls in (2, 3):
            assert [item["name"] for item in tools] == [CONTEXT_TOOL_NAME]
            assert tool_runtime[1] == []
            if calls == 2:
                return AIMessage(content="", tool_calls=[tool_call(2, "amap__maps_geo", address="不能绕过")])
            return AIMessage(content="", tool_calls=[tool_call(3, CONTEXT_TOOL_NAME, pointer="/context/request")])
        assert len(tools) > 1
        return AIMessage(content="已读取原始请求，交接资料")

    monkeypatch.setattr(executor, "call_tools_llm", model)
    result = asyncio.run(executor.aexecutor_node(ExecuteInput(task=task(), context_data={"request": "实际位置"})))
    assert result.attempt.error_code is None
    assert tool_runtime[1] == []
    assert len(result.attempt.result_data["context_reads"]) == 2


def test_failed_read_cannot_be_reported_as_success(monkeypatch, tool_runtime):
    replies = iter([AIMessage(content="", tool_calls=[tool_call(1, CONTEXT_TOOL_NAME, pointer="/missing")]),
                    AIMessage(content="声称已经完成")])

    async def model(messages, tools):
        return next(replies)

    monkeypatch.setattr(executor, "call_tools_llm", model)
    result = asyncio.run(executor.aexecutor_node(ExecuteInput(task=task())))
    assert result.attempt.error_code == "context_unresolved"
    assert result.attempt.execution_status == "failed"
    assert tool_runtime[1] == []


def test_graph_supplies_original_request_and_history_without_identity(monkeypatch):
    seen = []

    async def execute(inputs):
        seen.append(inputs.context_data)
        return ExecuteOutput(attempt=TaskAttempt(task_id=inputs.task.task_id, execution_status="ok"))

    monkeypatch.setattr(city_graph, "aexecutor_node", execute)
    state = CityState(request=CityRequest(user_id="private-user", text="经度 118.83596，纬度 32.12610"),
                      remaining_plan=[task()])
    asyncio.run(city_graph.executor_graph_node(state))
    assert seen[0]["request"] == state.request.text
    assert seen[0]["remaining_plan"][0]["task_id"] == task().task_id
    assert "private-user" not in json.dumps(seen, ensure_ascii=False)


def test_timeout_retains_successful_local_reads(monkeypatch, tool_runtime):
    calls = 0

    async def model(messages, tools):
        nonlocal calls
        calls += 1
        if calls == 1:
            return AIMessage(content="", tool_calls=[tool_call(1, CONTEXT_TOOL_NAME, pointer="/context/request")])
        raise asyncio.TimeoutError

    monkeypatch.setattr(executor, "call_tools_llm", model)
    result = asyncio.run(executor.aexecutor_node(ExecuteInput(task=task(), context_data={"request": "实际起点"})))
    assert result.attempt.error_code == "execute_timeout"
    assert result.attempt.result_data["context_reads"][0]["result"]["content"] == "实际起点"
    assert tool_runtime[1] == []
