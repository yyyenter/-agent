"""PLAN保留严格依赖检查，将真实错误输出交回模型纠正一次。"""

import asyncio
from copy import deepcopy
import json

import pytest
from pydantic import ValidationError

from agent_practice.work.PLAN_API import Plan_node
from agent_practice.work.PLAN_API.PLAN_contrast import CityRequest, PlanInput, PlanOutput
from test_plan_history_dependencies import step
from test_travelbench_adapters import offline_only


@pytest.mark.parametrize("repair", [True, False])
def test_unknown_dependency_gets_one_explicit_correction_without_weakening_validator(monkeypatch, repair):
    bad = {"decision": "ready", "tasks": [step("locate_bbq"), step("locate_hotel"),
           step("route", ["Baoji BBQ location results", "Shuting Hotel location results"])],
           "missing_field": None, "question": None}
    good = deepcopy(bad)
    good["tasks"][2]["depends_on"] = ["locate_bbq", "locate_hotel"]
    calls = []

    async def model(messages, output_type, *, validation_context=None):
        sections = json.loads(messages[-1].content)["本次任务参考资料"]
        calls.append(sections)
        if len(calls) == 2:
            assert sections["plan_correction"]["invalid_output"] == bad
            assert "依赖必须引用" in sections["plan_correction"]["errors"][0]["message"]
        return output_type.model_validate(good if repair and len(calls) == 2 else bad, context=validation_context)

    monkeypatch.setattr(Plan_node, "call_structured_llm", model)
    inputs = PlanInput(system_prompt="规划", request=CityRequest(user_id="offline", text="先烧烤再酒店的路线"))
    if repair:
        result = asyncio.run(Plan_node.aplan_node(inputs))
        assert len(result.tasks) == 3 and result.tasks[2].depends_on == ["locate_bbq", "locate_hotel"]
    else:
        with pytest.raises(ValidationError, match="依赖必须引用"):
            asyncio.run(Plan_node.aplan_node(inputs))
    assert len(calls) == 2
