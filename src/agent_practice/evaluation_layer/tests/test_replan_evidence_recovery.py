"""离线验证目录选择、一次纠正、预算停止及真实图安全收尾。

依赖：现有pytest与业务图，模型边界固定替身且禁止网络。产出：两项P0修复回归。
下游：提交前验收；不将固定模型响应当作真实模型准确率。
"""

import asyncio
from copy import deepcopy
import json
from uuid import uuid4

import pytest

from agent_practice.work.execution_context import ExecutionContext, RequestLimitReached, execution_scope
from agent_practice.work.PLAN_API import compose_node, graph as city_graph, replan_node
from agent_practice.work.PLAN_API.evidence_catalog import build_evidence_catalog, resolve_evidence_ids
from agent_practice.work.PLAN_API.PLAN_contrast import (
    CityRequest, CityState, ComposeInput, ExecuteOutput, PlanOutput, REPLANINPUT,
    ReplanModelDecision, ResearchTask, TaskAttempt, VerifiedFact,
)
from test_travelbench_adapters import offline_only


def sample_input():
    """保留原故障中的列表结构和同名数字字典键，不依赖实时旅游资料。"""
    records = [{"call_id": "geo", "tool": "maps_geo", "error_code": None,
                "data": {"results": [{"district": "测试县", "adcode": "130000"}], "0": "字典键零"}},
               {"call_id": "failed", "tool": "maps_geo", "error_code": "timeout", "data": {"district": "不可用县"}}]
    task = ResearchTask(task_id="county", goal="核实所属县", acceptance_criteria=["县名有真实来源"])
    return REPLANINPUT(system_prompt="只选择目录ID", user_request="属于哪个县？",
        attempt=TaskAttempt(task_id="county", execution_status="partial", error_code="tool_round_limit",
                            result_data={"tool_results": records}), remaining_plan=[task], history=[])


def selections(messages):
    """读取节点真正交给模型的目录，测试不预先编造证据ID。"""
    return json.loads(messages[-1].content)["本次任务参考资料"]["evidence_catalog"]["entries"]


def decision(ids, verification="passed"):
    """构造模型专用决策，不能返回任意路径和原值。"""
    return ReplanModelDecision(verification=verification, feedback="核对目录事实", verified_evidence_ids=ids, next_action="compose")


def test_catalog_preserves_typed_paths_and_does_not_mutate_records():
    """数组索引必须由程序还原为整数，数字字典键仍为字符串，失败来源不可选。"""
    inputs = sample_input()
    records = inputs.attempt.result_data["tool_results"]
    original = deepcopy(records)
    catalog, index = build_evidence_catalog(records)
    entry = next(e for e in catalog["entries"] if e["path"] == ["results", 0, "district"])
    facts, errors = resolve_evidence_ids([entry["evidence_id"], "伪造ID"], index)
    assert facts[0].path == ["results", 0, "district"] and facts[0].value == "测试县"
    assert errors[0]["code"] == "unknown_evidence_id"
    assert any(e["path"] == ["0"] for e in catalog["entries"])
    assert not any(e["source_call_id"] == "failed" for e in catalog["entries"])
    facts[0].path.append("人为修改")
    assert resolve_evidence_ids([entry["evidence_id"]], index)[0][0].path == ["results", 0, "district"]
    assert records == original


def test_catalog_budget_ids_and_model_schema():
    """目录有体积限制，来源变化导致ID变化，模型契约没有手写事实入口。"""
    records = sample_input().attempt.result_data["tool_results"]
    first, _ = build_evidence_catalog(records, max_entries=1, max_chars=500)
    second, _ = build_evidence_catalog(records, max_entries=1, max_chars=500)
    assert first == second and len(first["entries"]) == 1 and first["omitted_fields"] > 0
    changed = deepcopy(records)
    changed[0]["call_id"] = "other-request"
    third, _ = build_evidence_catalog(changed, max_entries=1, max_chars=500)
    assert third["entries"][0]["evidence_id"] != first["entries"][0]["evidence_id"]
    assert set(ReplanModelDecision.model_json_schema()["properties"]) == {
        "verification", "feedback", "verified_evidence_ids", "next_action", "requirements", "evidence_requests"}
    assert decision([]).evidence_requests == []


def test_partial_excerpts_are_not_catalogued_as_original_fact_fields():
    """旧摘要视图不能把excerpts的value冒充原工具字段，短占位符也不可引用。"""
    records = [{"call_id": "summary", "error_code": None,
                "data": {"truncated": True, "excerpts": [{"path": "/body", "offset": 0, "value": "片段"}]}},
               {"call_id": "loss", "error_code": None, "data": {"value": "[truncated]"}}]
    catalog, index = build_evidence_catalog(records)
    assert catalog["entries"] == [] and index == {}


def test_one_bad_id_is_corrected_once_with_structured_feedback(monkeypatch):
    """首次错误提供可计算反馈，第二次正确选择恢复原路径且保留原始成果。"""
    inputs = sample_input()
    calls = []

    async def model(messages, output_type):
        """首次同时选择真实及伪造ID，纠正时仅选择真实目录项。"""
        calls.append(messages)
        identity = next(e["evidence_id"] for e in selections(messages) if e["path"] == ["results", 0, "district"])
        assert output_type is ReplanModelDecision
        return decision([identity, "bad"] if len(calls) == 1 else [identity])

    monkeypatch.setattr(replan_node, "call_structured_llm", model)
    output = asyncio.run(replan_node.areplan_node(inputs))
    assert len(calls) == 2 and output.attempt.verification == "passed"
    assert output.attempt.verified_facts[0].path == ["results", 0, "district"]
    assert output.attempt.result_data == inputs.attempt.result_data and output.remaining_plan == []
    feedback = json.loads(calls[1][-1].content)["本次任务参考资料"]["verification_correction"]
    assert feedback["errors"][0]["code"] == "unknown_evidence_id"
    assert output.attempt.verification_errors[0]["recovered"] is True


@pytest.mark.parametrize("with_valid", [True, False])
def test_repeated_bad_selection_safely_delivers_partial_or_failed(monkeypatch, with_valid):
    """两次错误后不再请求模型；有有效事实交付partial，没有事实交付failed。"""
    inputs = sample_input()
    calls = []

    async def model(messages, output_type):
        """持续返回一个错误引用，用真实ID验证其他成果仍可保留。"""
        calls.append(messages)
        good = next(e["evidence_id"] for e in selections(messages) if e["value"] == "测试县")
        return decision([good, "bad"] if with_valid else ["bad"])

    async def forbidden(*args):
        """核验失败的安全收尾应由程序完成，不能再依赖一次模型回答。"""
        raise AssertionError("安全收尾不应请求模型")

    monkeypatch.setattr(replan_node, "call_structured_llm", model)
    monkeypatch.setattr(compose_node, "call_structured_llm", forbidden)
    output = asyncio.run(replan_node.areplan_node(inputs))
    delivered = asyncio.run(compose_node.acompose_node(ComposeInput(system_prompt="安全收尾",
        request=CityRequest(user_id="offline", text="属于哪个县"), history=[output.attempt],
        remaining_plan=output.remaining_plan)))
    assert len(calls) == 2 and output.next_action == "compose" and output.attempt.verification == "rejected"
    assert output.attempt.result_data == inputs.attempt.result_data and output.remaining_plan == inputs.remaining_plan
    assert delivered.status == ("partial" if with_valid else "failed")
    assert "未完成" in delivered.text and (not with_valid or "测试县" in delivered.text)
    assert not any(f.value == "不可用县" for f in output.attempt.verified_facts)


def test_correction_preserves_compose_budget(monkeypatch):
    """剩余模型配额只够收尾时不纠正，防止突破整个请求上限。"""
    calls = []

    async def model(messages, output_type):
        """用一个真实的预算扣减模拟初次模型调用。"""
        calls.append(messages)
        from agent_practice.work.execution_context import current_execution
        current_execution().reserve_model()
        return decision(["bad"])

    monkeypatch.setattr(replan_node, "call_structured_llm", model)
    from agent_practice.work.execution_context import closing_model_calls
    with execution_scope(ExecutionContext(model_limit=2)) as context, closing_model_calls():
        output = asyncio.run(replan_node.areplan_node(sample_input()))
        assert context.model_calls == 1 and len(calls) == 1 and output.next_action == "compose"


def test_budget_exhausted_during_correction_keeps_valid_facts(monkeypatch):
    """纠正请求被全局预算拒绝时，首轮有效事实仍进入安全收尾。"""
    calls = []

    async def model(messages, output_type):
        """只允许第一轮完成，第二轮模拟请求预算拒绝发送。"""
        calls.append(messages)
        if len(calls) == 2:
            raise RequestLimitReached("request_http_budget")
        identity = next(e["evidence_id"] for e in selections(messages) if e["value"] == "测试县")
        return decision([identity, "bad"])

    monkeypatch.setattr(replan_node, "call_structured_llm", model)
    output = asyncio.run(replan_node.areplan_node(sample_input()))
    assert len(calls) == 2 and output.attempt.verified_facts[0].value == "测试县"
    assert output.attempt.verification_errors[-1]["code"] == "verification_budget_exhausted"


def test_real_graph_reaches_safe_delivery_after_invalid_evidence(monkeypatch):
    """保留真实REPLAN/COMPOSE及图路由，验证错误引用不再冒泡终止用户请求。"""
    inputs = sample_input()

    async def plan(value):
        """提供固定任务，隔离模型规划准确率。"""
        return PlanOutput(decision="ready", tasks=inputs.remaining_plan)

    async def execute(value):
        """提供包含成功与失败记录的实际业务交接契约。"""
        return ExecuteOutput(attempt=inputs.attempt)

    async def model(messages, output_type):
        """在真实核验节点始终选择真实县名和一个无效ID。"""
        identity = next(e["evidence_id"] for e in selections(messages) if e["value"] == "测试县")
        return decision([identity, "bad"])

    monkeypatch.setattr(city_graph, "aplan_node", plan)
    monkeypatch.setattr(city_graph, "aexecutor_node", execute)
    monkeypatch.setattr(replan_node, "call_structured_llm", model)
    initial = CityState(request=CityRequest(user_id="offline", text="属于哪个县")).model_dump(mode="json")
    with execution_scope():
        result = asyncio.run(city_graph.graph.ainvoke(initial, config={"configurable": {"thread_id": uuid4().hex}}))
    assert result["status"] == "partial" and "测试县" in result["final_output"]
    assert result["history"][0]["verification"] == "rejected" and result["remaining_plan"]


def test_old_facts_remain_readable_and_missing_path_is_value_error():
    """旧记录不需要新字段；直接校验缺失字典键仍统一反馈为引用错误。"""
    old = TaskAttempt.model_validate({"task_id": "old", "execution_status": "ok"})
    assert old.verification_errors == []
    with pytest.raises(ValueError, match="路径不存在"):
        replan_node.validate_verified_facts([VerifiedFact(source_call_id="geo", path=["missing"], value="假")],
                                          sample_input().attempt.result_data["tool_results"])


@pytest.mark.parametrize("case", ["missing_candidate", "wrong_requirements", "schema_error"])
def test_invalid_decision_fields_are_bounded_and_do_not_escape(monkeypatch, case):
    """错误路由元数据或解析异常同样最多纠正一次，不在最终契约构建时再次崩溃。"""
    from agent_practice.work.PLAN_API.PLAN_contrast import Replan_requirements
    calls = []

    async def model(messages, output_type):
        """注入三种与真实边界有关的无效模型决策。"""
        calls.append(messages)
        if case == "schema_error":
            return output_type.model_validate({"verification": "pending"})
        output = decision([])
        return output.model_copy(update={"next_action": "ask_user"}) if case == "missing_candidate" else output.model_copy(
            update={"requirements": Replan_requirements(Issues="不应随compose返回")})

    monkeypatch.setattr(replan_node, "call_structured_llm", model)
    output = asyncio.run(replan_node.areplan_node(sample_input()))
    assert len(calls) == 2 and output.next_action == "compose" and output.requirements is None
    assert output.attempt.verification == "rejected" and output.attempt.verification_errors


@pytest.mark.parametrize("during_correction", [False, True])
def test_model_unavailable_stops_without_losing_verified_fields(monkeypatch, during_correction):
    """模型初次或纠正时不可用均安全收尾，已取得的事实不会因网络错误丢失。"""
    calls = []

    async def model(messages, output_type):
        """模拟超时，不访问网络也不自动重试。"""
        calls.append(messages)
        if not during_correction or len(calls) == 2:
            raise TimeoutError("offline timeout")
        good = next(e["evidence_id"] for e in selections(messages) if e["value"] == "测试县")
        return decision([good, "bad"])

    monkeypatch.setattr(replan_node, "call_structured_llm", model)
    output = asyncio.run(replan_node.areplan_node(sample_input()))
    assert len(calls) == (2 if during_correction else 1)
    assert output.next_action == "compose" and bool(output.attempt.verified_facts) is during_correction
    assert output.attempt.verification_errors[-1]["code"] == "verification_model_unavailable"
