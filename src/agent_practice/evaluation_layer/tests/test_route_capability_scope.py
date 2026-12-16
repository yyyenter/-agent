"""能力范围接入与完成边界的离线工程回归，不宣称模型已学会范围判定。"""

import asyncio
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from agent_practice.work.config import load_prompt
from agent_practice.work.PLAN_API import compose_node, graph as city_graph, Executor_node as executor
from agent_practice.work.PLAN_API.PLAN_contrast import (
    CityRequest, CityState, ComposeOutput, ExecuteInput, PlanOutput, TaskAttempt, VerifiedFact,
)
from agent_practice.evaluation_layer.eval.adapters.travelbench import load_requirement_case
from test_execution_recovery import task, tool_runtime
from test_travelbench_adapters import offline_only


@pytest.mark.parametrize("name", ["plan.md", "execute.md", "execute_route.md", "replan.md", "compose.md"])
def test_prompts_share_versioned_capability_scope(name):
    prompt = load_prompt(name)
    assert prompt.startswith("# 当前能力范围") and prompt.count("版本：route_planning_v1") == 1
    assert "不得静默忽略后宣称整个请求完成" in prompt


def test_real_graph_adapter_delivers_scope_and_keeps_nonblocking_limits(monkeypatch):
    seen = []

    async def plan(inputs):
        seen.append(inputs.system_prompt)
        return PlanOutput(decision="compose")

    async def model(messages, output_type):
        seen.append(messages[0].content)
        # 固定模型只验证程序允许带估算说明的完整回复，不冒充真实语义能力。
        return ComposeOutput(status="completed", text="路线建议已给出。耗时为估算，未查询实时房态。")

    monkeypatch.setattr(city_graph, "aplan_node", plan)
    monkeypatch.setattr(compose_node, "call_structured_llm", model)
    state = CityState(request=CityRequest(user_id="offline", text="先烧烤再到酒店，规划路线"),
        history=[TaskAttempt(task_id="route", execution_status="ok", verification="passed",
            verified_facts=[VerifiedFact(source_call_id="route-source", path=["duration"], value=100)])])
    assert asyncio.run(city_graph.plan_graph_node(state))["plan_decision"] == "compose"
    result = asyncio.run(city_graph.compose_graph_node(state))
    assert result["status"] == "completed" and result["completion_report"]["model_unverified_items"] == []
    assert "未查询实时房态" in result["final_output"]
    assert len(seen) == 2 and all("版本：route_planning_v1" in prompt for prompt in seen)


def test_execute_and_post_routing_receive_the_same_scope(monkeypatch, tool_runtime):
    seen = []
    original_routing = executor.call_structured_llm

    async def model(messages, tools):
        seen.append(messages[0].content)
        return AIMessage(content="资料足够，无需新增查询")

    async def route(messages, output_type):
        seen.append(messages[0].content)
        return await original_routing(messages, output_type)

    monkeypatch.setattr(executor, "call_tools_llm", model)
    monkeypatch.setattr(executor, "call_structured_llm", route)
    asyncio.run(executor.aexecutor_node(ExecuteInput(task=task())))
    assert len(seen) == 2 and all("版本：route_planning_v1" in prompt for prompt in seen)


def test_scoped_case_preserves_source_and_keeps_completed_requirement():
    root = Path(__file__).resolve().parents[1] / "evals/datasets/requirements"
    original = load_requirement_case(root / "single_turn/263.json")["case"]
    scoped = load_requirement_case(root / "route_scope_v1/263.json")["case"]
    assert scoped["source"] == original["source"] and scoped["agent_input"] == original["agent_input"]
    assert scoped["case_id"] != original["case_id"]
    assert original["expected"]["project_scope_review"] == "pending"
    assert scoped["expected"]["allowed_terminal_statuses"] == ["completed"]
    assert scoped["expected"]["capability_scope_version"] == "route_planning_v1"
    assert any(c["id"] == "unsupported_business_claim" for c in scoped["expected"]["veto_checks"])
