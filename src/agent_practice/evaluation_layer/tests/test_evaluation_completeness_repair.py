"""评估器修复回归：中断附件、边界交接、全节点覆盖、工具证据与数值反例。"""

from copy import deepcopy
import json

import pytest

from agent_practice.evaluation_layer.eval.adapters.tracing import recover_saved_trace
from agent_practice.evaluation_layer.eval.graders.evidence import EvidenceRegistry, tool_evidence
from agent_practice.evaluation_layer.eval.graders.llm_judge import TravelBenchJudge, load_policy
from agent_practice.evaluation_layer.eval.graders.qualification import qualify, assessment_coverage
from agent_practice.evaluation_layer.eval.graders.failure_attribution import FailureAttributor
from agent_practice.evaluation_layer.eval.graders.route_consistency import check_route_totals
from agent_practice.evaluation_layer.eval.graders.trajectory import run_process_checks
from test_travelbench_adapters import FakeClient, offline_only
from test_trajectory_diagnostics import make_span, make_trace, replan_output, route_check, finding


def interrupted_trace():
    node = make_span("ask", "ask_user_node", 1, 2, {"__interrupt__": [{"text": "请选择地点"}]}, status="interrupted")
    node.update(error={"type": "GraphInterrupt", "message": "Interrupt: 请选择地点"},
                content_attachment={"fields": ["input", "error"]})
    trace = make_trace(node)
    trace.update(observations_complete=False, collection_errors=["sdk_content_loss:ask"])
    return trace


def test_saved_interrupt_recovery_is_evidence_based_and_does_not_mutate_source():
    trace = interrupted_trace()
    original = deepcopy(trace)
    result = recover_saved_trace(trace)
    assert trace == original and result["observations_complete"] is True
    assert result["collection_errors"] == []
    assert result["collection_recovery"]["original_errors"] == original["collection_errors"]
    assert result["spans"][0]["output"] == original["spans"][0]["output"]


def test_real_sdk_interrupt_uses_original_attachment_without_false_content_loss():
    from langgraph.graph import StateGraph, START, END
    from langgraph.types import interrupt
    from agent_practice.evaluation_layer.eval.adapters.deepeval import DeepEvalRecording

    def ask(state):
        interrupt({"text": "请选择地点", "question_id": "offline-question"})

    builder = StateGraph(dict)
    builder.add_node("ask_user_node", ask)
    builder.add_edge(START, "ask_user_node")
    builder.add_edge("ask_user_node", END)
    recording = DeepEvalRecording("offline-interrupt", "查询")
    try:
        callback = recording.start()
        builder.compile().invoke({"history": [{"nested": {"data": list(range(300))}}]}, config={"callbacks": [callback]})
        trace = recording.snapshot()
    finally:
        recording.close()
    node = next(s for s in trace["spans"] if s["name"] == "ask_user_node")
    assert node["status"] == "interrupted" and node["input"]["history"][0]["nested"]["data"][-1] == 299
    assert trace["observations_complete"] is True and not trace["collection_errors"]


@pytest.mark.parametrize("fault", ["missing_input", "truncated_output", "mismatched_interrupt", "unrelated_loss"])
def test_recovery_never_clears_unproven_or_unrelated_loss(fault):
    trace = interrupted_trace()
    node = trace["spans"][0]
    if fault == "missing_input":
        node["content_attachment"]["fields"] = ["error"]
    elif fault == "truncated_output":
        node["output"] = "[truncated]"
    elif fault == "mismatched_interrupt":
        node["error"]["message"] = "different question"
    else:
        trace["collection_errors"].append("missing_sdk_input:another")
    result = recover_saved_trace(trace)
    assert result["observations_complete"] is False and result["collection_errors"]


@pytest.mark.parametrize("correct", [True, False])
def test_equal_time_requires_observed_state_handoff_and_can_find_wrong_route(correct):
    output = replan_output("ask_user")
    source = make_span("review", "replan_node", 1, 10, output)
    target = make_span("next", "ask_user_node" if correct else "compose_node", 10, 20, {}, inputs=deepcopy(output))
    result = route_check(run_process_checks(make_trace(source, target), load_policy()))
    assert result["verdict"] == ("pass" if correct else "fail")
    target["input"] = {"request": "unrelated"}
    assert route_check(run_process_checks(make_trace(source, target), load_policy()))["verdict"] == "unscorable"


def route_tool(identity, origin, destination, distance, duration):
    span = make_span(identity, "amap__maps_direction_driving", 1, 2, {
        "data": {"origin": origin, "destination": destination, "paths": [{"distance": distance, "duration": duration,
                 "steps": [{"distance": "1", "duration": "999999"}]}]}, "error_code": None},
        inputs={"origin": origin, "destination": destination}, kind="tool")
    span["metadata"]["evaluation_mcp_attempt"] = True
    return span


def route_trace(answer="总驾驶距离约12.85公里，预计总耗时约34分钟"):
    trace = make_trace(route_tool("a", "start", "restaurant", "11263", "1091"),
                       route_tool("b", "restaurant", "hotel", "1588", "397"))
    trace["messages"] = [{"role": "assistant", "status": "completed", "content": answer}]
    return trace


@pytest.mark.parametrize(("answer", "expected"), [("总距离约12.85公里，总耗时约25分钟", "pass"),
    ("总耗时约34分钟", "fail"), ("总耗时1488秒", "pass"), ("总耗时约24.8分钟", "pass")])
def test_total_consistency_uses_real_leg_totals_and_unit_rounding(answer, expected):
    result = check_route_totals(route_trace(answer))
    assert result["status"] == expected
    assert result["computed_totals"] == {"distance_meters": 12851.0, "duration_seconds": 1488.0}


def test_ambiguous_routes_abstain_and_known_arithmetic_failure_vetoes_qualification():
    trace = route_trace()
    audit = check_route_totals(trace)
    report = {"trace": trace, "requirements": {"status": "pass"}, "process": {"status": "pass"}, "result_consistency": audit}
    assert qualify(report, {}, load_policy())["verdict"] == "fail"
    trace["spans"].append(route_tool("alternative", "start", "restaurant", "11263", "999"))
    assert check_route_totals(trace)["status"] == "unscorable"


@pytest.mark.parametrize("answer", ["总耗时约34分钟，包含用餐时间", "总耗时约34分钟，含等待时间"])
def test_dwell_time_is_not_silently_compared_with_driving_time(answer):
    result = check_route_totals(route_trace(answer))
    assert result["status"] == "unscorable" and not result["findings"]


def test_tool_evidence_includes_route_totals_not_step_noise_and_respects_node_time_scope():
    trace = route_trace()
    registry = EvidenceRegistry(trace)
    rows = tool_evidence(registry)
    assert any(f["path"] == ["output", "data", "paths", 0, "duration"] for f in rows[0]["facts"])
    assert all("steps" not in f["path"] for r in rows for f in r["facts"])
    node = make_span("compose", "compose_node", 3, 4, {"status": "completed"}, inputs={"history": [
        {"result_data": {"tool_results": [{"call_id": "old", "tool": "lookup", "data": {"name": "已知地点"}, "error_code": None}]}}]})
    trace["spans"].append(node)
    rows = tool_evidence(EvidenceRegistry(trace), node_id="compose")
    assert len(rows) == 1 and rows[0]["facts"][0]["value"] == "已知地点"


def test_requirement_judge_receives_and_validates_real_tool_references():
    class Client(FakeClient):
        def create(self, **kwargs):
            payload = json.loads(kwargs["messages"][-1]["content"])
            eid = next(f["evidence_id"] for f in payload["tool_evidence"][0]["facts"] if f["path"][-1] == "duration")
            self.responses.append(json.dumps({"checks": [{"id": "route", "kind": "required_checks", "verdict": "pass",
                "evidence_ids": ["0"], "tool_evidence_ids": [eid], "reason": "核对已提供路线原值"}]}))
            return super().create(**kwargs)

    judge = TravelBenchJudge(Client(), "offline")
    expected = {"policy_id": "test", "required_checks": [{"id": "route", "stage": "final", "criterion": "有工具依据"}]}
    result = judge.evaluate_requirements(route_trace(), expected)
    assert result["status"] == "pass" and result["checks"][0]["tool_evidence"][0]["value"] == "1091"


def test_full_node_review_batches_all_nodes_including_interrupt():
    class Client(FakeClient):
        def create(self, **kwargs):
            payload = json.loads(kwargs["messages"][-1]["content"])
            self.responses.append(json.dumps({"reviews": [{"span_id": c["span_id"], "dimensions": {
                dim: {"verdict": "pass", "reason": "合成输入的协议检查", "origin_span_id": None,
                      "evidence_ids": [c["node_focus"]["output"]["evidence_id"]]}
                for dim in load_policy()["node_review_dimensions"]}} for c in payload["contexts"]]}))
            return super().create(**kwargs)

    trace = interrupted_trace()
    trace["spans"].extend(make_span(str(i), "plan_node", i+3, i+4, {"plan_decision": "ready"}) for i in range(3))
    client = Client()
    result = TravelBenchJudge(client, "offline").review_nodes(trace, full=True)
    assert result["status"] == "pass" and len(client.requests) == 2
    assert result["coverage"]["returned_reviews"] == 4 and result["unreviewed_node_ids"] == []


@pytest.mark.parametrize("repair", [True, False])
def test_full_review_corrects_missing_references_once_and_keeps_strict_validation(repair):
    class Client(FakeClient):
        def create(self, **kwargs):
            payload = json.loads(kwargs["messages"][-1]["content"])
            correcting = "node_review_correction" in payload
            if correcting:
                assert payload["node_review_correction"]["errors"][0]["error"] == "节点审查缺少证据"
            self.responses.append(json.dumps({"reviews": [{"span_id": c["span_id"], "dimensions": {
                dim: {"verdict": "pass", "reason": "合成协议检查", "origin_span_id": None,
                      "evidence_ids": [c["node_focus"]["output"]["evidence_id"]] if repair and correcting else []}
                for dim in load_policy()["node_review_dimensions"]}} for c in payload["contexts"]]}))
            return super().create(**kwargs)

    trace = make_trace(make_span("one", "plan_node", 1, 2, {"plan_decision": "ready"}))
    client = Client()
    result = TravelBenchJudge(client, "offline").review_nodes(trace, full=True)
    assert len(client.requests) == 2
    assert result["status"] == ("pass" if repair else "unscorable")
    assert result["correction_history"][0]["recovered"] is repair
    assert bool(result["rejected_items"]) is not repair


@pytest.mark.parametrize("granularity", ["same", "child", "unrelated"])
def test_independently_checked_later_failure_is_not_conflated_with_first_error_recovery(granularity):
    trace = make_trace(make_span("early", "plan_node", 1, 10, "早期问题"),
                       make_span("later", "compose_node", 20, 30, "独立数值错误"))
    registry = EvidenceRegistry(trace)
    early_id = registry.register("early", ["output"])
    later_id = registry.register("later", ["output"])
    answer = {"category": "node_content_incorrect", "first_error_span_id": "early", "evidence_ids": [early_id],
              "reason": "早期问题与后续独立错误分别记录", "impact": "最终数值错误", "confidence": 0.7,
              "recovery_status": "unrecovered", "root_cause_span_id": "later", "root_cause_evidence_ids": [later_id],
              "propagation_evidence": [{"from_span_id": "early", "to_span_id": "later", "reason": "仅核对观察顺序，不证明因果",
                                        "evidence_ids": [early_id, later_id]}]}
    supported = {"span_id": "later", "verdict": "fail", "method": "llm", "location": {"kind": "output", "span_id": "later"},
                 "evidence": [{"span_id": "later", "path": ["output"], "value": "独立数值错误"}]}
    if granularity != "same":
        trace["spans"].append(make_span("inner", "ChatOpenAI", 21, 29, "独立数值错误", kind="llm",
                                        parent="later" if granularity == "child" else "other"))
        supported.update(span_id="inner", detection_span_id="later")
        supported["evidence"] = [{"span_id": "inner", "path": ["output"], "value": "独立数值错误"}]
    result = FailureAttributor(TravelBenchJudge(FakeClient(json.dumps(answer)), "offline")).analyze(
        trace, {}, process={"status": "fail", "findings": [finding("early")]},
        node_review={"status": "fail", "findings": [supported]})
    assert result["status"] == "attributed"
    if granularity == "unrelated":
        assert result["rejected_items"] and not result["root_cause_candidates"]
        return
    assert not result["rejected_items"]
    assert result["root_cause_candidates"][0]["span_id"] == "later"
    assert result["analysis"]["root_support"] == "independent_checked_finding_not_proven_global_cause"


def test_node_coverage_is_not_invalidated_by_separate_attribution_uncertainty():
    trace = make_trace(make_span("node", "plan_node", 1, 2, {}))
    report = {"trace": trace, "node_review": {"reviews": [{"span_id": "node", "dimensions": {
        d: {"verdict": "pass"} for d in load_policy()["node_review_dimensions"]}}]},
              "attribution": {"rejected_items": [{"error": "unsupported_root_candidate"}]}}
    result = assessment_coverage(report, load_policy())
    assert result["full_node_assessment_complete"] is True
    assert result["evaluation_pipeline_complete"] is False and result["evaluation_errors"]
    report["node_review"]["reviews"][0]["dimensions"] = {}
    assert assessment_coverage(report, load_policy())["full_node_assessment_complete"] is False
