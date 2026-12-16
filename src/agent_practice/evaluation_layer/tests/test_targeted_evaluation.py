"""核验有限证据评估的预算、取证、统计、原始内容和通过边界。

依赖：现有离线夹具、真实 SDK 内存采集。产出：不访问网络的行为回归结果。
下游：正式单条运行前的验收；固定裁判响应不代表真实模型准确率。
"""

from copy import deepcopy
import json

import pytest
from langchain_core.runnables import RunnableLambda

from agent_practice.evaluation_layer.eval.adapters.deepeval import DeepEvalRecording
from agent_practice.evaluation_layer.eval.adapters.user_simulator import LLMUserSimulator
from agent_practice.evaluation_layer.eval.graders.efficiency import efficiency_metrics
from agent_practice.evaluation_layer.eval.graders.evidence import execution_view, terminal_replies
from agent_practice.evaluation_layer.eval.graders.llm_judge import TravelBenchJudge, load_policy
from agent_practice.evaluation_layer.eval.graders.qualification import qualify, summarize_qualifications
from test_travelbench_adapters import FakeClient, offline_only
from test_trajectory_diagnostics import make_span, make_trace


def test_overlapping_spans_and_duplicate_queries_are_counted_without_llm():
    """并发耗时按边界而非相加；参数键顺序不影响重复识别，HTTP重试单独计算。"""
    first = make_span("a", "search", 1, 9, {"city": "南京"}, kind="tool", inputs={"city": "南京", "q": "景点"})
    second = make_span("b", "search", 2, 10, {}, kind="tool", inputs={"q": "景点", "city": "南京"}, status="error")
    for span in (first, second):
        span["metadata"] = {"evaluation_mcp_attempt": True}
    trace = make_trace(first, second)
    trace["agent_call_accounting"] = {"logical_calls": 2, "http_attempts": 3}
    result = efficiency_metrics(trace)
    assert result["duplicate_tool_attempts"] == 1 and result["tool_error_rate"] == 0.5
    assert result["wall_duration_ms"] == 9 / 1e6 and result["model_http_retries"] == 1
    assert result["cost"] is None and not result["usage_complete"]


def test_large_trace_selection_preserves_all_steps_and_originals():
    """大量工具正文不会整体发送，但每步ID仍在概览，原始正文完全不变。"""
    spans = [make_span(str(i), "lookup", i, i + 1, {"body": "地点信息" * 5000}, kind="tool") for i in range(80)]
    trace = make_trace(*spans)
    before = deepcopy(trace)
    view = execution_view(trace, per_span_bytes=430)
    assert {s["span_id"] for s in view} == {str(i) for i in range(80)}
    assert len(json.dumps(view, ensure_ascii=False).encode()) <= 24000
    assert trace == before and any("selection_omitted" in s for s in view)


def test_judge_rejects_oversized_input_before_request_and_tracks_usage():
    """输入预算在发送前生效，不能通过多次调用绕过总预算。"""
    client = FakeClient("OK")
    judge = TravelBenchJudge(client, "offline")
    with pytest.raises(ValueError, match="budget"):
        judge.complete("", "X" * 60000)
    assert not client.requests and judge.request_count == 0
    judge.complete("", "OK")
    judge.policy["judge_limits"]["max_requests"] = 1
    with pytest.raises(ValueError, match="budget"):
        judge.complete("", "OK")
    assert len(client.requests) == 1 and judge.call_records[0]["status"] == "completed"


def test_waiting_question_is_not_final_output():
    """正常追问不能进入最终答案评分。"""
    trace = {"status": "waiting_user", "messages": [{"role": "assistant", "content": "哪天出发？", "status": "waiting_user"}]}
    assert terminal_replies(trace) == []


def test_deep_and_long_content_is_preserved_on_same_sdk_span():
    """超过SDK深度及128项限制的数据仍完整保存，凭据字段在附件前脱敏。"""
    data = {"rows": list(range(140)), "nested": {"a": {"b": {"c": {"d": {"e": {"f": {"g": "末端证据"}}}}}}},
            "api_key": "offline-secret"}
    recording = DeepEvalRecording("deep", "查询", secrets=("offline-secret",))
    try:
        callback = recording.start()
        RunnableLambda(lambda value: data).invoke({"query": "查询"}, config={"callbacks": [callback]})
        trace = recording.snapshot()
    finally:
        recording.close()
    output = trace["spans"][0]["output"]
    assert output["rows"][-1] == 139 and "末端证据" in json.dumps(output, ensure_ascii=False)
    assert output["api_key"] == "[REDACTED]" and "offline-secret" not in json.dumps(trace)
    assert trace["spans"][0]["source"] == "deepeval" and trace["spans"][0]["content_attachment"]


def test_structured_requirements_do_not_call_llm():
    """显式结构化数值规则直接由程序执行，不花模型请求。"""
    trace = make_trace()
    trace.update(status="completed", messages=[{"role": "assistant", "content": '{"minutes":150}', "status": "completed"}])
    expected = {"policy_id": "test", "required_checks": [{"id": "duration", "stage": "final", "criterion": "120到180分钟",
        "assertion": {"kind": "json_number_range", "path": ["minutes"], "minimum": 120, "maximum": 180}}]}
    judge = TravelBenchJudge(FakeClient(), "offline")
    result = judge.evaluate_requirements(trace, expected)
    assert result["status"] == "pass" and result["checks"][0]["method"] == "deterministic"
    assert not judge.client.requests


def test_qualification_and_coverage_keep_unknowns():
    """任务通过不靠质量均分；无法评分不从覆盖率分母消失，已知失败优先。"""
    report = {"trace": {"status": "completed"}, "requirements": {"status": "pass"}, "process": {"status": "unscorable"}}
    policy = load_policy()
    result = qualify(report, {"task_kind": "solvable_single_turn"}, policy)
    assert result["verdict"] == "pass" and result["factual_accuracy"] == "not_evaluated"
    report["requirements"]["status"] = "unscorable"
    assert qualify(report, {}, policy)["verdict"] == "unscorable"
    report["process"]["status"] = "fail"
    assert qualify(report, {}, policy)["verdict"] == "fail"
    summary = summarize_qualifications([{"qualification": result}, {"qualification": {"verdict": "unscorable"}}])
    assert summary["pass_rate"] == 1 and summary["coverage"] == 0.5


def test_user_simulator_keeps_profile_private_and_enforces_budget():
    """模拟用户单独读取画像，返回普通文本；超轮次不偷偷继续请求。"""
    client = FakeClient("我不清楚具体日期。")
    simulator = LLMUserSimulator(client, "glm-4.7-flash", {"budget": 1500}, policy=load_policy(), max_turns=1)
    answer = simulator("哪天？", [{"role": "user", "content": "安排旅行"}])
    assert answer == "我不清楚具体日期。"
    assert "private_profile" in client.requests[0]["messages"][1]["content"]
    assert client.requests[0]["extra_body"]["thinking"]["type"] == "disabled"
    with pytest.raises(ValueError, match="budget"):
        simulator("哪天？", [])
    assert len(client.requests) == 1


def test_fenced_prefix_response_rejects_bad_reference_without_losing_scores():
    """真实模型常返回JSON围栏；假字段路径单独拒绝，不当成可信错误定位。"""
    from agent_practice.evaluation_layer.eval.graders.llm_judge import parse_prefix_response
    span = make_span("node", "replan_node", 1, 2, None, status="error")
    trace = make_trace(span)
    answer = {"scores": {name: {"score": 3, "reason": "仅可见范围"} for name in load_policy()["prefix_review_dimensions"]},
              "suspected_spans": [{"span_id": "node", "problem": "疑点", "evidence": [{"span_id": "node", "path": ["output", "invented"], "quote": "假内容"}]}]}
    result = parse_prefix_response(trace, "```json\n" + json.dumps(answer) + "\n```", load_policy()["prefix_review_dimensions"])
    assert result["status"] == "scored" and result["suspected_spans"] == [] and len(result["rejected_findings"]) == 1
    assert result["diagnosis_status"] == "partial_references_rejected"
    assert result["scores"]["convergence"]["score"] == 3


def test_agent_node_crash_is_task_failure_not_judge_unknown():
    """已知业务节点崩溃且没有交付，任务失败与裁判不可判分开报告。"""
    trace = make_trace(make_span("replan", "replan_node", 1, 2, None, status="error"))
    trace.update(status="unscorable", messages=[])
    report = {"trace": trace, "requirements": {"status": "unscorable"}, "process": {"status": "unscorable"}}
    result = qualify(report, {}, load_policy())
    assert result["verdict"] == "fail" and "agent_execution_exception_without_delivery" in result["reasons"]


def test_saved_prefix_reparse_makes_no_model_request():
    """重解析已保存的同运行响应不发送请求，模型或政策不匹配时拒绝复用。"""
    from agent_practice.evaluation_layer.eval.graders.evidence import evidence_metadata
    trace = make_trace(make_span("replan", "replan_node", 1, 2, None, status="error"))
    judge = TravelBenchJudge(FakeClient(), "offline")
    previous = {"run_id": trace["run_id"], "model": "offline", "policy_sha256": load_policy()["sha256"],
                "limitations": [], "raw_response": json.dumps({"scores": {k: {"score": 3, "reason": "已观察证据"}
                for k in load_policy()["prefix_review_dimensions"]}, "suspected_spans": []})}
    result = judge.recover_prefix_response(trace, previous)
    assert result["status"] == "scored" and result["response_reparsed_without_request"] and not judge.client.requests
    previous["model"] = "another-model"
    with pytest.raises(ValueError, match="mismatch"):
        judge.recover_prefix_response(trace, previous)
