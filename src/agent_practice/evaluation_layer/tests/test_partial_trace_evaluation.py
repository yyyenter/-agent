"""验证部分证据仍能评分、定位和执行幻觉否决，裁判输出固定以隔离网络。

依赖：pytest、现有评分器和合成 Trace。产出：评估接线与证据边界回归。
下游：离线 CI；本文件不产生真实 Agent 分数，也不证明 LLM 裁判的准确率。
"""

from copy import deepcopy
import json

import pytest

from agent_practice.evaluation_layer.eval.graders.evidence import apply_hallucination_veto, compact_spans
from agent_practice.evaluation_layer.eval.graders.failure_attribution import FailureAttributor
from agent_practice.evaluation_layer.eval.graders.llm_judge import TravelBenchJudge, load_policy, summarize_scores
from agent_practice.evaluation_layer.eval.graders.trajectory import run_process_checks
from test_travelbench_adapters import FakeClient, offline_only, xml_ratings
from test_trajectory_diagnostics import make_span, make_trace, review_answer, semantic_trace


def partial_trace(*, final=False):
    """提供一段可见模型输出和另一处截断，分别验证局部判断不被全局标记阻断。"""
    trace = semantic_trace()
    trace.update(observations_complete=False, collection_errors=["sdk_content_loss:plan"])
    trace["spans"][0]["output"]["previous_data"] = "[truncated]"
    if final:
        trace["messages"] = [{"role": "user", "content": "查询所属县"},
                             {"role": "assistant", "content": "地图结果显示导航地点属于测试县。", "status": "partial"}]
    else:
        trace.update(status="unscorable", execution_error="budget_stop")
    return trace


def prefix_answer():
    """固定前缀诊断答案，用真实字段引用检验解析器，不作为真实模型测量。"""
    return {"scores": {name: {"score": 2, "reason": "测试中的可见执行问题"}
                       for name in load_policy()["prefix_review_dimensions"]},
            "suspected_spans": [{"span_id": "model", "problem": "目标空泛", "suggestion": "写明可验收条件",
                "evidence": [{"span_id": "model", "path": ["output"], "quote": "合理安排旅游"}]}],
            "summary": "仅评价已观察前缀"}


def test_visible_process_fields_checked_despite_other_truncation():
    """其他字段截断不影响已观察输出结构；被截断的决策本身只对该项弃权。"""
    trace = partial_trace()
    result = run_process_checks(trace, load_policy())
    fields = [c for c in result["checks"] if c["rule_id"] == "node_output_contract"]
    assert fields[0]["verdict"] == "pass"
    assert result["evidence_status"] == "partial" and result["provisional"]
    trace["spans"][0]["output"]["plan_decision"] = "[truncated]"
    result = run_process_checks(trace, load_policy())
    assert next(c for c in result["checks"] if c["rule_id"] == "plan_route_consistency")["verdict"] == "unscorable"
    assert not result["findings"]


def test_truncated_arguments_abstain_but_independent_invalid_arguments_fail():
    """缺失参数不判 Agent 违规，另一条明确违反 Schema 的参数仍然可判失败。"""
    tools = []
    for sid, city in [("lost", "[truncated]"), ("invalid", 123)]:
        span = make_span(sid, "lookup", 1, 2, {}, kind="tool", inputs={"city": city})
        span["metadata"] = {"evaluation_mcp_attempt": True, "tool_definitions": [
            {"name": "lookup", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]}
        tools.append(span)
    trace = make_trace(*tools)
    trace["observations_complete"] = False
    checks = run_process_checks(trace, load_policy())["checks"]
    assert {c["span_id"]: c["verdict"] for c in checks} == {"lost": "unscorable", "invalid": "fail"}


def test_missing_sdk_input_or_output_abstains_only_for_affected_check():
    """SDK 没有提供整项输入或输出时不当作 Agent 返回了错误结构。"""
    node = make_span("node", "compose_node", 1, 2, None)
    tool = make_span("tool", "lookup", 1, 2, {}, kind="tool")
    tool["input"] = None
    tool["metadata"] = {"evaluation_mcp_attempt": True}
    trace = make_trace(node, tool)
    trace["observations_complete"] = False
    result = run_process_checks(trace, load_policy())
    assert len(result["checks"]) == 2 and not result["findings"]
    assert all(check["verdict"] == "unscorable" for check in result["checks"])


def test_partial_node_review_returns_visible_problem_and_evidence():
    """节点输出部分截断，仍能定位同节点中未截断模型输出的语义问题。"""
    trace = partial_trace()
    client = FakeClient(json.dumps(review_answer(trace)))
    result = TravelBenchJudge(client, "offline").review_nodes(trace)
    assert result["status"] == "fail" and result["evidence_status"] == "partial"
    assert {f["span_id"] for f in result["findings"]} == {"model"}
    assert len(client.requests) == 1 and "evidence_coverage" in client.requests[0]["messages"][1]["content"]


def test_partial_trace_with_actual_reply_still_scores_quality_and_requirements():
    """实际回复存在时质量和需求检查均运行，不被内部 span 截断拦住。"""
    trace = partial_trace(final=True)
    expected = {"policy_id": "requirement_coverage_v1", "required_checks": [{"id": "county", "stage": "final"}], "veto_checks": []}
    answer = {"checks": [{"kind": "required_checks", "id": "county", "verdict": "pass",
                           "evidence": "地图结果显示导航地点属于测试县", "reason": "回复覆盖本测试检查项"}]}
    client = FakeClient(xml_ratings(), json.dumps(answer))
    judge = TravelBenchJudge(client, "offline")
    quality = judge.evaluate(trace)
    requirements = judge.evaluate_requirements(trace, expected)
    assert quality["status"] == "scored" and quality["provisional"]
    assert requirements["status"] == "pass" and requirements["provisional"]
    assert len(client.requests) == 2


def test_partial_prefix_scores_and_suspected_span_without_final_answer():
    """没有最终回答仍产生四个前缀分数和可疑 span，不伪造最终答案质量。"""
    trace = partial_trace()
    result = TravelBenchJudge(FakeClient(json.dumps(prefix_answer())), "offline").evaluate(trace)
    assert result["status"] == "scored" and result["scope"] == "observed_prefix"
    assert result["suspected_spans"][0]["span_id"] == "model"
    assert set(result["scores"]) == set(load_policy()["prefix_review_dimensions"])
    assert "final_scores" not in result


@pytest.mark.parametrize("fault", ["invented", "placeholder"])
def test_partial_prefix_still_rejects_invented_or_placeholder_evidence(fault):
    """允许部分证据不意味着允许编造引用或把截断占位符当事实。"""
    trace, answer = partial_trace(), prefix_answer()
    ref = answer["suspected_spans"][0]["evidence"][0]
    if fault == "invented":
        ref["quote"] = "不存在的原文"
    else:
        ref.update(span_id="plan", path=["output", "previous_data"], quote="[truncated]")
    result = TravelBenchJudge(FakeClient(json.dumps(answer)), "offline").evaluate(trace)
    assert result["status"] == "scored" and result["raw_response"]
    assert result["suspected_spans"] == [] and result["rejected_findings"]
    assert result["diagnosis_status"] == "partial_references_rejected"


def test_partial_attribution_runs_without_preexisting_rule_findings():
    """没有规则候选也会调用归因，允许根据可见字段定位真实 span。"""
    trace = partial_trace()
    answer = {"category": "node_content_insufficient", "first_error_span_id": "model",
              "evidence": "合理安排旅游", "impact": "验收条件空泛", "reason": "可见输出缺少具体任务条件",
              "confidence": 0.6, "suspected_span_ids": ["model", "plan"]}
    client = FakeClient(json.dumps(answer))
    result = FailureAttributor(TravelBenchJudge(client, "offline")).analyze(trace, {}, process={"findings": []})
    assert result["status"] == "attributed" and result["provisional"]
    assert result["analysis"]["suspected_span_ids"] == ["model", "plan"]
    assert not result["analysis"]["earliest_globally_proven"]


def test_compact_view_references_original_fields_without_changing_trace():
    """重复的大内容保留一份，其余使用原始 span 和路径引用，原件不变化。"""
    data = {"body": "来源原文" * 300}
    spans = [make_span("tool", "lookup", 1, 2, data, kind="tool"),
             make_span("node", "executor_node", 0, 3, {"tool_results": [data]})]
    original = deepcopy(spans)
    compact = compact_spans(spans)
    assert compact[1]["output"]["tool_results"][0]["$evidence_ref"] == {"span_id": "tool", "path": ["output"]}
    assert spans == original
    assert len(json.dumps(compact)) < len(json.dumps(spans))


def test_repeated_tool_contract_metadata_is_shared_without_losing_source():
    """多次模型调用携带同一大型工具契约时只展开一份，元数据引用仍可定位。"""
    definitions = [{"name": "lookup", "description": "工具说明" * 300, "parameters": {"type": "object"}}]
    spans = [make_span("first", "model", 1, 2, "输出", kind="llm"),
             make_span("second", "model", 3, 4, "输出", kind="llm")]
    for span in spans:
        span["metadata"] = {"tool_definitions": deepcopy(definitions)}
    compact = compact_spans(spans)
    assert compact[1]["metadata"]["$evidence_ref"] == {"span_id": "first", "path": ["metadata"]}
    assert spans[1]["metadata"]["tool_definitions"] == definitions


def test_hallucination_veto_keeps_scores_and_requires_real_quote():
    """有实际输出引用的幻觉判定否决合格性，但不覆盖诊断分数。"""
    trace = partial_trace(final=True)
    finding = {"span_id": "model", "reason": "本测试注入的幻觉判断", "evidence": [
        {"span_id": "model", "path": ["output"], "quote": "合理安排旅游"}]}
    raw = xml_ratings().replace("</response>", "<hallucinations>" + json.dumps([finding]) + "</hallucinations></response>")
    quality = TravelBenchJudge(FakeClient(raw), "offline").evaluate(trace)
    report = {"trace": trace, "quality": quality}
    apply_hallucination_veto(report, load_policy())
    assert quality["status"] == "scored" and report["qualification"]["hallucination_veto"]
    assert report["qualification"]["verdict"] == "fail" and "final_scores" in quality
    finding["evidence"][0]["quote"] = "编造引用"
    with pytest.raises(ValueError):
        apply_hallucination_veto({"trace": trace, "quality": {"hallucinations": [finding]}}, load_policy())


def test_missing_evidence_does_not_automatically_trigger_hallucination_veto():
    """截断与未知内容不能自动判定幻觉，也不能自动宣布合格。"""
    report = {"trace": partial_trace(), "quality": {"status": "unscorable"}}
    apply_hallucination_veto(report, load_policy())
    assert not report["qualification"]["hallucination_veto"]
    assert report["qualification"]["verdict"] == "not_determined"


def test_partial_and_complete_scores_are_aggregated_separately():
    """部分证据分数不进入完整结果均分，前缀量规使用独立分组。"""
    complete = make_trace(make_span("node", "compose_node", 1, 2, {"status": "completed", "final_output": "回复"}))
    complete["messages"] = [{"role": "assistant", "content": "回复", "status": "completed"}]
    full = TravelBenchJudge(FakeClient(xml_ratings()), "offline").evaluate(complete)
    partial = TravelBenchJudge(FakeClient(json.dumps(prefix_answer())), "offline").evaluate(partial_trace())
    summary = summarize_scores([full, partial])
    assert summary["scored_count"] == 2 and summary["by_mode"]["single-turn"]["scored_count"] == 1
    assert len(summary["by_evidence"]) == 2


def test_empty_trace_and_judge_timeout_keep_honest_status():
    """完全没有记录时不请求模型；有记录但裁判失败时保留失败而非零分。"""
    client = FakeClient()
    empty = make_trace()
    result = TravelBenchJudge(client, "offline").evaluate(empty)
    assert result["evidence_status"] == "empty" and not client.requests
    result = TravelBenchJudge(FakeClient(TimeoutError("offline")), "offline").evaluate(partial_trace())
    assert result["status"] == "unscorable" and result["error"] == "TimeoutError"


def test_evaluate_saved_trace_reuses_all_graders_without_running_agent():
    """保存记录可直接贯通前缀评分、节点审查和归因，原 Trace 不被改写。"""
    from agent_practice.evaluation_layer.eval.adapters.travelbench import evaluate_trace
    trace = partial_trace()
    original = deepcopy(trace)
    attribution = {"category": "node_content_insufficient", "first_error_span_id": "model",
        "evidence": "合理安排旅游", "reason": "可见目标空泛", "impact": "任务不可验收", "confidence": 0.6}
    client = FakeClient(json.dumps(prefix_answer()), json.dumps(review_answer(trace)), json.dumps(attribution))
    expected = {"task_kind": "requirement_coverage", "policy_id": "requirement_coverage_v1",
                "required_checks": [], "veto_checks": []}
    result = evaluate_trace(trace, expected, TravelBenchJudge(client, "offline"), attribute_errors=True)
    assert len(client.requests) == 3
    assert result["quality"]["status"] == "scored" and result["attribution"]["status"] == "attributed"
    assert result["node_review"]["findings"] and trace == original
