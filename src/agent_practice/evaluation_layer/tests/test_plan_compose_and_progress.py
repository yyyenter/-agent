"""离线回归 PLAN 直接汇总及核验进展；不代表真实模型的收敛质量。"""

import asyncio
from uuid import uuid4

import pytest
from langgraph.types import Command
from pydantic import ValidationError

from agent_practice.work.PLAN_API import compose_node, graph as city_graph
from agent_practice.work.PLAN_API.PLAN_contrast import (
    CityRequest, CityState, ComposeOutput, PlanOutput, ResearchTask,
    TaskAttempt, UserQuestion, VerifiedFact,
)
from agent_practice.work.execution_context import ExecutionContext, execution_scope
from test_travelbench_adapters import offline_only


def task():
    """提供尚未完成的具体核验任务。"""
    return ResearchTask(task_id="hotel", goal="核实酒店终点", acceptance_criteria=["终点与酒店一致"])


@pytest.mark.parametrize("extra", [
    {"tasks": [task()]}, {"missing_field": "origin"}, {"question": "从哪里出发？"},
])
def test_compose_decision_cannot_schedule_work_or_ask(extra):
    """直接汇总与新增任务、追问互斥，避免模糊路由。"""
    assert PlanOutput(decision="compose").tasks == []
    with pytest.raises(ValidationError):
        PlanOutput(decision="compose", **extra)


@pytest.mark.parametrize("pending", [False, True])
def test_plan_direct_compose_skips_executor_and_preserves_pending(monkeypatch, pending):
    """真实图直达汇总；未完成任务保留为 partial 的依据。"""
    calls = []
    remaining = [task()] if pending else []

    async def plan(inputs):
        calls.append("plan")
        return PlanOutput(decision="compose")

    async def forbidden(inputs):
        raise AssertionError("直接汇总不应进入 EXEC 或 REPLAN")

    async def compose(inputs):
        calls.append("compose")
        assert inputs.remaining_plan == remaining
        assert inputs.original_plan == [task()]
        return await compose_node.acompose_node(inputs)

    async def model(messages, output_type):
        # 即使模型误报 completed，真实 COMPOSE 也须保留待办并降为 partial。
        return ComposeOutput(status="completed", text="已有资料的汇总")

    monkeypatch.setattr(city_graph, "aplan_node", plan)
    monkeypatch.setattr(city_graph, "aexecutor_node", forbidden)
    monkeypatch.setattr(city_graph, "areplan_node", forbidden)
    monkeypatch.setattr(city_graph, "acompose_node", compose)
    monkeypatch.setattr(compose_node, "call_structured_llm", model)
    history = [TaskAttempt(task_id="prior", execution_status="ok", verification="passed",
        verified_facts=[VerifiedFact(source_call_id="source", path=["name"], value="已核实酒店")])]
    state = CityState(request=CityRequest(user_id="offline", text="已有资料请汇总"),
                      original_plan=[task()], remaining_plan=remaining, history=history)
    with execution_scope():
        result = asyncio.run(city_graph.graph.ainvoke(state.model_dump(mode="json"),
            config={"configurable": {"thread_id": uuid4().hex}}))
    assert calls == ["plan", "compose"]
    assert result["status"] == ("partial" if pending else "completed")
    assert result["remaining_plan"] == [item.model_dump(mode="json") for item in remaining]
    assert len(result["completion_report"]["pending_tasks"]) == len(remaining)


def test_user_answer_can_resume_to_compose_without_new_task(monkeypatch):
    """同一图会话收到最后一个回答后，可直接汇总而不产生新执行任务。"""
    async def plan(inputs):
        if "已确认的信息" not in inputs.request.text:
            return PlanOutput(decision="needs_input", missing_field="time_slot", question="接受等待吗？")
        assert "接受等待" in inputs.request.text
        return PlanOutput(decision="compose")

    async def forbidden(inputs):
        raise AssertionError("回答后不需要再次查询")

    async def compose(inputs):
        assert inputs.confirmed_preferences["time_slot"] == "接受等待"
        return ComposeOutput(status="completed", text="按已确认时间汇总")

    monkeypatch.setattr(city_graph, "aplan_node", plan)
    monkeypatch.setattr(city_graph, "aexecutor_node", forbidden)
    monkeypatch.setattr(city_graph, "acompose_node", compose)
    config = {"configurable": {"thread_id": uuid4().hex}}
    state = CityState(request=CityRequest(user_id="offline", text="确认路线时间"))

    async def exercise():
        with execution_scope():
            waiting = await city_graph.graph.ainvoke(state.model_dump(mode="json"), config=config)
        question = UserQuestion.model_validate(waiting["pending_question"])
        with execution_scope():
            return await city_graph.graph.ainvoke(Command(resume={
                "question_id": question.question_id, "text": "接受等待",
            }), config=config)

    assert asyncio.run(exercise())["status"] == "completed"


def test_new_raw_results_do_not_reset_no_progress():
    """连续取得不同原始结果但没有核验成果时，触发无进展停止。"""
    context = ExecutionContext(no_progress_limit=2)
    for index in range(2):
        context.begin_attempt()
        context.remember({"call_id": str(index), "tool": "offline", "data": {"value": index}, "error_code": None})
        context.finish_attempt(TaskAttempt(task_id="hotel", execution_status="ok", verification="rejected"))
    assert len(context.records) == 2
    assert context.no_progress == 2
    assert context.stop_reason == "request_no_progress"


@pytest.mark.parametrize("kind", ["fact", "task"])
def test_verified_progress_resets_counter_but_repeated_content_does_not(kind):
    """新增核验成果可重置计数，重复事实或换任务 ID 均不能冒充新成果。"""
    context = ExecutionContext(no_progress_limit=3)
    rejected = TaskAttempt(task_id="hotel", execution_status="ok", verification="rejected")
    context.begin_attempt()
    context.finish_attempt(rejected)
    assert context.no_progress == 1
    facts = [VerifiedFact(source_call_id="source", path=["name"], value="已核实酒店")] if kind == "fact" else []
    context.remember({"call_id": "source", "tool": "offline", "data": {"name": "已核实酒店"}})
    progress = rejected.model_copy(update={"verified_facts": facts,
        "verification": "passed" if kind == "task" else "rejected"})
    context.begin_attempt()
    context.finish_attempt(progress, task())
    assert context.no_progress == 0
    context.begin_attempt()
    context.finish_attempt(progress.model_copy(update={"task_id": "renamed"}), task().model_copy(update={"task_id": "renamed"}))
    assert context.no_progress == 1
