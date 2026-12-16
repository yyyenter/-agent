"""复现最后任务通过仍execute的真实故障，验证纠正与整体进展视图。"""

import asyncio
import json

import pytest
from pydantic import ValidationError

from agent_practice.work.PLAN_API import replan_node
from agent_practice.work.PLAN_API.PLAN_contrast import REPLANOUTPUT, Replan_requirements, ResearchTask, TaskAttempt
from test_replan_evidence_recovery import sample_input, decision
from test_travelbench_adapters import offline_only


def test_empty_execute_rejected_at_output_boundary():
    attempt = sample_input().attempt.model_copy(update={"verification": "passed"})
    with pytest.raises(ValidationError, match="核验更新后的待执行任务"):
        REPLANOUTPUT(attempt=attempt, remaining_plan=[], next_action="execute")


@pytest.mark.parametrize("corrected_route", ["plan", "compose"])
def test_last_task_execute_is_corrected_before_dispatch(monkeypatch, corrected_route):
    inputs = sample_input()
    previous = TaskAttempt(task_id="previous", execution_status="ok", verification="passed", feedback="前置地点已核验")
    inputs.history = [previous, previous.model_copy(update={"feedback": "最新核验意见"})]
    calls = []

    async def model(messages, output_type):
        sections = json.loads(messages[-1].content)["本次任务参考资料"]
        calls.append(sections)
        assert sections["history"] == [{"task_id": "previous", "execution_status": "ok",
                                        "verification": "passed", "error_code": None, "feedback": "最新核验意见"}]
        assert sections["routing_state"]["pending_task_ids_if_passed"] == []
        result = decision([])
        if len(calls) == 1:
            return result.model_copy(update={"next_action": "execute"})
        assert sections["verification_correction"]["errors"][0]["code"] == "execute_without_pending_tasks"
        return result.model_copy(update={"next_action": corrected_route,
            "requirements": Replan_requirements(Issues="缺少路线", Supporting_Rationale="只有地点资料", Scope="补查分段路线")
            if corrected_route == "plan" else None})

    monkeypatch.setattr(replan_node, "call_structured_llm", model)
    output = asyncio.run(replan_node.areplan_node(inputs))
    assert len(calls) == 2 and output.next_action == corrected_route
    assert output.remaining_plan == [] and output.attempt.verification == "passed"
    assert output.attempt.verification_errors[0]["recovered"] is True


def test_repeated_empty_execute_safely_preserves_unfinished_work(monkeypatch):
    calls = []

    async def model(messages, output_type):
        calls.append(messages)
        return decision([]).model_copy(update={"next_action": "execute"})

    monkeypatch.setattr(replan_node, "call_structured_llm", model)
    inputs = sample_input()
    output = asyncio.run(replan_node.areplan_node(inputs))
    assert len(calls) == 2 and output.next_action == "compose"
    assert output.remaining_plan == inputs.remaining_plan
    assert output.attempt.verification == "rejected"
    assert all(not issue["recovered"] for issue in output.attempt.verification_errors)


def test_execute_with_following_task_needs_no_correction(monkeypatch):
    inputs = sample_input()
    following = ResearchTask(task_id="route", goal="核实路线", depends_on=["county"], acceptance_criteria=["路线有依据"])
    inputs.remaining_plan.append(following)
    calls = []

    async def model(messages, output_type):
        calls.append(messages)
        return decision([]).model_copy(update={"next_action": "execute"})

    monkeypatch.setattr(replan_node, "call_structured_llm", model)
    output = asyncio.run(replan_node.areplan_node(inputs))
    assert len(calls) == 1 and output.next_action == "execute"
    assert output.remaining_plan == [following]
