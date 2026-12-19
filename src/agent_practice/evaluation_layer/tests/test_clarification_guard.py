import pytest
from agent_practice.work.PLAN_API import graph
from agent_practice.work.PLAN_API.city_port import CityPort
from agent_practice.work.PLAN_API.PLAN_contrast import CityRequest, PlanOutput


@pytest.mark.parametrize("mode,limit,reason", [
    ("field", 2, "clarification_repeat_limit"),
    ("text", 2, "clarification_repeat_limit"),
    ("vary", 5, "clarification_turn_limit"),
])
def test_clarification_across_resumes(monkeypatch, mode, limit, reason):
    calls = []

    async def plan(inputs):
        calls.append(inputs.request.text)
        return PlanOutput(decision="needs_input",
                          missing_field="station" if mode == "field" else f"field{len(calls)}",
                          question="哪个站？" if mode == "text" else f"问题{len(calls)}")

    monkeypatch.setattr(graph, "aplan_node", plan)
    port = CityPort()
    request = CityRequest(user_id="guard", trip_id="test", text="查询路线")
    for _ in range(limit):
        assert port.run(request).status == "waiting_user"
        request = request.model_copy(update={"text": "不知道"})
    result = port.run(request)
    assert result.status == "failed"
    assert result.completion_report["stop_reason"] == reason
    assert result.completion_report["clarification_count"] == limit
    assert len(calls) == limit + 1
    assert port.run(request).status == "waiting_user"
