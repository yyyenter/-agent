"""核验程序证据ID、状态分流、内部回读、路线映射及简洁用户模拟器。

依赖：现有离线夹具和真实SDK采集，不联网。产出：已知错误及数据交接的行为回归。
下游：真实裁判和263验收；固定裁判响应不代表语义准确率。
"""

import asyncio
from copy import deepcopy
from functools import partial
import json

import pytest

from agent_practice.evaluation_layer.eval.adapters.travelbench import run_case
from agent_practice.evaluation_layer.eval.adapters.user_simulator import LLMUserSimulator, load_simulator_profile
from agent_practice.evaluation_layer.eval.graders.evidence import EvidenceRegistry
from agent_practice.evaluation_layer.eval.graders.failure_attribution import FailureAttributor
from agent_practice.evaluation_layer.eval.graders.llm_judge import TravelBenchJudge, load_policy, summarize_scores
from agent_practice.evaluation_layer.eval.graders.trajectory import run_process_checks
from agent_practice.evaluation_layer.eval.graders.qualification import qualify
from agent_practice.evaluation_layer.eval.graders.efficiency import efficiency_metrics
from agent_practice.work.context import tool_record_for_model
from agent_practice.work.PLAN_API import replan_node
from agent_practice.work.PLAN_API.evidence_catalog import build_evidence_catalog, route_mappings
from agent_practice.work.PLAN_API.PLAN_contrast import CityResult, ReplanModelDecision
from test_replan_evidence_recovery import sample_input
from test_travelbench_adapters import FakeClient, ScriptedPort, case_files, offline_only, work_dir
from test_trajectory_diagnostics import make_span, make_trace, replan_output


def test_waiting_user_final_checks_are_not_applicable_without_judge_request():
    """正常等待用户时不浪费最终答案裁判调用，也不把追问当最终答案。"""
    trace = make_trace()
    trace.update(status="waiting_user", messages=[{"role": "assistant", "content": "几点出发？", "status": "waiting_user"}])
    expected = {"policy_id": "test", "required_checks": [{"id": "result", "stage": "final"}],
                "veto_checks": [{"id": "conflict", "stage": "final"}]}
    judge = TravelBenchJudge(FakeClient(), "offline")
    result = judge.evaluate_requirements(trace, expected)
    assert result["status"] == "not_applicable" and not judge.client.requests
    assert all(c["reason"] == "no_final_answer" for c in result["checks"])


def test_bad_requirement_id_rejects_only_affected_item():
    """不合法回复ID局部拒绝，已获合法失败证据不能消失。"""
    trace = make_trace()
    trace["messages"] = [{"role": "assistant", "content": "先去酒店再吃饭", "status": "completed"}]
    expected = {"policy_id": "test", "required_checks": [{"id": "a", "stage": "final"}, {"id": "b", "stage": "final"}]}
    response = {"checks": [{"kind": "required_checks", "id": "a", "verdict": "fail", "reason": "顺序错误", "evidence_ids": ["0"]},
                           {"kind": "required_checks", "id": "b", "verdict": "pass", "reason": "无依据", "evidence_ids": ["invented"]}]}
    result = TravelBenchJudge(FakeClient(json.dumps(response)), "offline").evaluate_requirements(trace, expected)
    assert result["status"] == "fail" and result["checks"][0]["evidence_references"][0]["content"] == "先去酒店再吃饭"
    assert result["checks"][1]["verdict"] == "unscorable" and len(result["rejected_items"]) == 1


def test_large_registry_keeps_raw_trace_and_supports_program_id_readback():
    """千步轨迹只发送有限选择，可按原ID读回深字段，原始正文始终保留。"""
    trace = make_trace(*(make_span(str(i), "tool", i, i + 1, {"body": "原始资料" * 3000}, kind="tool") for i in range(1000)))
    before = deepcopy(trace)
    registry = EvidenceRegistry(trace)
    view = registry.view()
    assert len(json.dumps(view, ensure_ascii=False).encode()) <= 21000
    assert view["total_spans"] == 1000 and view["unselected_span_count"] > 0
    source = registry.register("500", ["output"])
    registry.entries(source)
    readback = registry.read([{"evidence_id": source, "offset": 0}])
    entry = readback[0]["entries"][0]
    ref = registry.restore({"evidence_ids": [entry["evidence_id"]]})["evidence"][0]
    assert ref["span_id"] == "500" and ref["path"] == ["output", "body"] and ref["quote"] in trace["spans"][500]["output"]["body"]
    assert trace == before


def test_evaluation_readback_has_one_extra_request_and_preserves_raw_response():
    """回读是明确计费的新调用，最终引用由程序还原，不靠模型手写路径。"""
    trace = make_trace(make_span("model", "model", 1, 2, {"decision": "错误决策"}, kind="llm"))
    registry = EvidenceRegistry(trace)
    anchor = registry.register("model", ["output"])
    evidence_id = registry.entries(anchor)["entries"][0]["evidence_id"]
    client = FakeClient(json.dumps({"evidence_requests": [{"evidence_id": anchor, "offset": 0}]}),
                        json.dumps({"evidence_ids": [evidence_id]}))
    judge = TravelBenchJudge(client, "offline")
    raw, answer = judge.complete_evidence("规则", {"view": registry.view()}, registry)
    assert judge.request_count == 2 and len(registry.requests) == 1
    assert answer["evidence"][0] == {"span_id": "model", "path": ["output", "decision"], "value": "错误决策"}
    assert json.loads(raw) == {"evidence_ids": [evidence_id]}
    assert "readback" in json.loads(client.requests[1]["messages"][1]["content"])


def test_injected_wrong_route_locates_transition_without_global_causal_claim():
    """程序注入ask_user却进入compose的故障，规则和归因位置均指向真实源节点。"""
    trace = make_trace(make_span("r", "replan_node", 1, 10, replan_output("ask_user")),
                       make_span("c", "compose_node", 20, 30, {"status": "completed", "final_output": "未追问"}))
    process = run_process_checks(trace, load_policy())
    assert any(f["rule_id"] == "replan_route_consistency" for f in process["findings"])
    registry = EvidenceRegistry(trace)
    eid = registry.entries(registry.register("r", ["output"]))["entries"][0]["evidence_id"]
    response = {"category": "node_content_incorrect", "first_error_span_id": "r", "evidence_ids": [eid],
                "impact": "追问未执行", "reason": "实际下游错误", "confidence": 0.8, "recovery_status": "unknown",
                "root_cause_span_id": "r", "root_cause_evidence_ids": [eid]}
    result = FailureAttributor(TravelBenchJudge(FakeClient(json.dumps(response)), "offline")).analyze(trace, {}, process=process)
    assert result["status"] == "attributed" and result["earliest_observed_problem"]["span_id"] == "r"
    assert not result["earliest_observed_problem"]["global_first_error_proven"]
    assert result["root_cause_candidates"][0]["status"] == "hypothesis" and result["recovery"]["status"] == "unknown"


def test_catalog_indexes_hidden_fields_and_keeps_current_poi_group_together():
    """大量历史名称不会挤掉当前任务POI的坐标和地址，全量索引不受展示容量限制。"""
    records = [{"call_id": "old", "data": {"pois": [{"name": "旧名称" + str(i), "location": "1,2"} for i in range(80)]}},
               {"call_id": "current", "data": {"pois": [{"id": "poi1", "name": "当前地点", "location": "118.8,32.1", "address": "南京"}]}}]
    catalog, index = build_evidence_catalog(records, max_chars=1500, preferred_call_ids=["current"])
    current = [e for e in catalog["entries"] if e["source_call_id"] == "current"]
    assert {e["path"][-1] for e in current} == {"id", "name", "location", "address"}
    assert len(index) == 164 and len(index) > len(catalog["entries"])


def test_replan_reads_existing_records_before_final_decision(monkeypatch):
    """核验内部回读仍在同一节点，不触发执行器或MCP，旧契约默认空列表。"""
    inputs = sample_input()
    record = inputs.attempt.result_data["tool_results"][0]
    record["arguments"] = {"city": "南京", "key": "sensitive"}
    calls = []

    async def model(messages, output_type):
        """先请求已有调用，再从真实回读目录选字段；模拟器未编造证据ID。"""
        sections = json.loads(messages[-1].content)["本次任务参考资料"]
        calls.append(sections)
        if len(calls) == 1:
            return ReplanModelDecision(verification="rejected", feedback="先回读", next_action="plan",
                                       evidence_requests=[{"source_call_id": record["call_id"]}])
        entry = next(e for e in sections["evidence_readback"]["pages"][0]["entries"] if e["value"] == "测试县")
        return ReplanModelDecision(verification="passed", feedback="证据已充分", next_action="compose", verified_evidence_ids=[entry["evidence_id"]])

    monkeypatch.setattr(replan_node, "call_structured_llm", model)
    result = asyncio.run(replan_node.areplan_node(inputs))
    assert len(calls) == 2 and result.attempt.verification == "passed"
    assert calls[0]["attempt"]["result_data"]["tool_results"][0]["arguments"]["key"] == "[REDACTED]"
    assert result.attempt.verified_facts[0].value == "测试县" and result.attempt.result_data == inputs.attempt.result_data


def test_redacted_parameters_and_amap_one_based_route_mapping(monkeypatch):
    """还原1起始编号与单位，type0不能作为真实耗时；请求参数与返回事实分开。"""
    monkeypatch.setenv("AMAP_MAPS_API_KEY", "offline-secret")
    record = {"call_id": "d", "tool": "amap__maps_distance", "arguments": {"origins": "1,2|3,4", "destination": "5,6", "type": "0", "api_key": "offline-secret"},
              "data": {"results": [{"origin_id": "2", "dest_id": "1", "distance": "728", "duration": "0"}]}}
    view = tool_record_for_model(record)
    mapping = route_mappings([record])[0]
    assert view["arguments"]["api_key"] == "[REDACTED]" and "not_returned_facts" in view["arguments_role"]
    assert mapping["origin"] == "3,4" and mapping["destination"] == "5,6" and mapping["distance_meters"] == "728"
    assert mapping["mode"] == "straight_line" and not mapping["duration_usable"] and mapping["source_path"] == ["results", 0]
    record["arguments"]["type"] = "3"
    record["data"]["results"][0]["duration"] = "120"
    assert route_mappings([record])[0]["duration_usable"]
    record["data"]["results"][0]["origin_id"] = "0"
    assert route_mappings([record])[0]["mapping_status"] == "unresolved_id"


def test_simulator_resumes_same_session_and_does_not_receive_expected(case_files):
    """真实运行适配器收到简洁模拟回答后继续同一会话，画像不含评分标签。"""
    path, fixtures, case = case_files
    profile = load_simulator_profile(path, fixtures)
    assert "expected" not in profile and "policy_id" not in json.dumps(profile)
    client, requests = FakeClient("不清楚具体时间。"), []
    simulator = LLMUserSimulator(client, "offline", profile, policy=load_policy())
    trace = run_case(path, fixtures_root=fixtures, user_reply=simulator,
                     port_factory=partial(ScriptedPort, requests=requests, replies=[CityResult("waiting_user", "几点到？"), CityResult("completed", "路线已给出")]))
    assert trace["status"] == "completed" and len(requests) == 2
    assert requests[0].trip_id == requests[1].trip_id and requests[1].text == "不清楚具体时间。"
    assert trace["user_simulator_accounting"][0]["status"] == "completed"
    assert client.requests[0]["max_tokens"] == 256 and len(simulator.calls[0]["answer"]) <= 80


def test_simulator_overlong_reply_and_deadline_do_not_fabricate_user_answer():
    """过长回复及总截止均显式失败，不截句捏造用户要求或发额外重试请求。"""
    client = FakeClient("内容" * 60)
    simulator = LLMUserSimulator(client, "offline", {}, policy=load_policy())
    with pytest.raises(ValueError, match="too_long"):
        simulator("问题", [])
    assert simulator.calls[0]["status"] == "failed" and len(client.requests) == 1
    expired = LLMUserSimulator(FakeClient(), "offline", {}, policy=load_policy(), deadline_unix=1)
    with pytest.raises(TimeoutError, match="deadline"):
        expired("问题", [])
    assert not expired.client.requests


def test_simulator_failure_is_separate_from_agent_task_failure(case_files):
    """模拟器故障保留Agent的正常追问，不能把评估续轮故障算作Agent失败。"""
    path, fixtures, _ = case_files
    simulator = LLMUserSimulator(FakeClient("内容" * 60), "offline", {}, policy=load_policy())
    trace = run_case(path, fixtures_root=fixtures, user_reply=simulator,
        port_factory=partial(ScriptedPort, replies=[CityResult("waiting_user", "几点出发？")]))
    assert trace["status"] == "waiting_user" and trace["user_simulator_error"]["reason"] == "user_simulator_reply_too_long"
    report = {"trace": trace, "requirements": {"status": "not_applicable"}, "process": {"status": "pass"}}
    result = qualify(report, {"task_kind": "solvable_single_turn"}, load_policy())
    assert result["verdict"] == "unscorable" and result["user_simulator_failed"]


def test_waiting_prefix_scores_question_and_restores_evidence_ids():
    """等待用户时同时审查追问必要性，原响应保留ID，程序报告恢复真实路径。"""
    trace = make_trace(make_span("r", "replan_node", 1, 2, {"next_action": "ask_user"}))
    trace.update(status="waiting_user", messages=[{"role": "assistant", "content": "几点出发？", "status": "waiting_user"}])
    registry = EvidenceRegistry(trace)
    evidence_id = registry.entries(registry.register("r", ["output"]))["entries"][0]["evidence_id"]
    policy = load_policy()
    dimensions = [*policy["prefix_review_dimensions"], *policy["question_review_dimensions"]]
    response = {"scores": {d: {"score": 3, "reason": "仅可见证据"} for d in dimensions},
                "suspected_spans": [{"span_id": "r", "problem": "需核对追问必要性", "evidence_ids": [evidence_id]}]}
    result = TravelBenchJudge(FakeClient(json.dumps(response)), "offline").evaluate(trace)
    assert result["status"] == "scored" and set(result["question_review"]) == set(policy["question_review_dimensions"])
    assert "evidence_ids" in json.loads(result["raw_response"])["suspected_spans"][0]
    assert result["suspected_spans"][0]["evidence"][0]["path"] == ["output", "next_action"]
    assert "final_scores" not in result
    interrupted = deepcopy(trace)
    interrupted.update(status="unscorable", execution_error="interrupted")
    response["scores"] = {k: value for k, value in response["scores"].items() if k in policy["prefix_review_dimensions"]}
    prefix = TravelBenchJudge(FakeClient(json.dumps(response)), "offline").evaluate(interrupted)
    assert len(summarize_scores([result, prefix])["by_evidence"]) == 2


def test_node_review_uses_id_protocol_without_losing_independent_abstentions():
    """节点实际使用新ID协议定位语义空洞，缺乏真值的另外维度保持弃权。"""
    trace = make_trace(make_span("p", "plan_node", 1, 10, {"plan_decision": "ready", "status": "running"}),
                       make_span("m", "ChatOpenAI", 2, 9, "合理安排旅游", kind="llm", parent="p"))
    registry = EvidenceRegistry(trace)
    eid = registry.entries(registry.register("m", ["output"]))["entries"][0]["evidence_id"]
    response = {"reviews": [{"span_id": "p", "dimensions": {
        "sufficiency": {"verdict": "fail", "reason": "空泛而没有任务", "origin_span_id": "m", "evidence_ids": [eid]},
        "correctness": {"verdict": "unscorable", "reason": "没有充分证据", "evidence_ids": []},
        "grounding": {"verdict": "unscorable", "reason": "没有事实真值", "evidence_ids": []}}}]}
    result = TravelBenchJudge(FakeClient(json.dumps(response)), "offline").review_nodes(trace)
    assert result["status"] == "fail" and result["findings"][0]["span_id"] == "m"
    assert not result["rejected_items"] and result["reviews"][0]["dimensions"]["grounding"]["verdict"] == "unscorable"


def test_simulator_records_running_call_before_transport_and_completion():
    """总截止可能发生在模型响应之前，先保存进行中的调用，完成后再更新用量。"""
    snapshots = []
    simulator = LLMUserSimulator(FakeClient("没有明确偏好。"), "offline", {}, policy=load_policy(),
        on_record=lambda records: snapshots.append(deepcopy(records)))
    assert simulator("选哪个？", []) == "没有明确偏好。"
    assert snapshots[0][0]["status"] == "running" and snapshots[-1][0]["status"] == "completed"


def test_resume_checkpoint_is_running_and_contains_simulator_accounting(case_files):
    """模拟答复后恢复Agent时检查点不再误报等待用户，且保留独立模拟器调用。"""
    path, fixtures, _ = case_files
    checkpoints = []
    simulator = LLMUserSimulator(FakeClient("没有明确偏好。"), "offline", {}, policy=load_policy())
    trace = run_case(path, fixtures_root=fixtures, user_reply=simulator, checkpoint=lambda item: checkpoints.append(deepcopy(item)),
        port_factory=partial(ScriptedPort, replies=[CityResult("waiting_user", "选哪个？"), CityResult("completed", "最终方案")]))
    resumed = next(c for c in checkpoints if c.get("messages") and c["messages"][-1].get("source") == "llm_user_simulator")
    assert resumed["status"] == "running" and resumed["user_simulator_accounting"][0]["status"] == "completed"
    assert trace["status"] == "completed"


def test_unfinished_http_call_cannot_claim_complete_usage():
    """即使已结束span都有usage，原子调用尚未完成时整体用量仍是不完整观察值。"""
    span = make_span("m", "model", 1, 2, "已返回", kind="llm")
    span["metadata"] = {"input_token_count": 100, "output_token_count": 20}
    trace = make_trace(span)
    trace["agent_call_accounting"] = {"logical_calls": 2, "http_attempts": 2,
        "calls": [{"status": "completed"}, {"status": "running"}]}
    result = efficiency_metrics(trace)
    assert result["usage"] == {"input_token_count": 100, "output_token_count": 20} and not result["usage_complete"]
