"""离线验证过程规则、节点语义证据和首错排序，不宣称模型判断准确率。

依赖：pytest、已有框架、固定裁判与合成已知故障；禁止真实模型、MCP 和网络。
产出：自动行为回归；下游：诊断实现维护，不要求逐 case 人工标注正确轨迹。
"""

import ast
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langgraph.graph import END, START, StateGraph

from agent_practice.evaluation_layer.eval.adapters.travelbench import evaluate_case
from agent_practice.evaluation_layer.eval.graders.failure_attribution import FailureAttributor
from agent_practice.evaluation_layer.eval.graders.llm_judge import TravelBenchJudge, load_policy
from agent_practice.evaluation_layer.eval.graders.trajectory import locate_first_errors, run_process_checks
from agent_practice.work.PLAN_API.PLAN_contrast import CityResult
from test_travelbench_adapters import FakeClient, case_files, offline_only, work_dir, xml_ratings


def make_span(key, name, start, end, output, *, kind="node", inputs=None, parent="root", flow="flow", status="ok"):
    """构造带已知时间和身份的观测契约，用于注入确定故障，不冒充业务实测。"""
    return {"span_id": key, "parent_span_id": parent, "source_trace_id": flow, "kind": kind, "name": name,
            "input": inputs if inputs is not None else {"request": {"text": "南京两天，预算1500元"}},
            "output": output, "status": status, "error": None, "metadata": {},
            "start_time_unix_nano": start, "end_time_unix_nano": end}


def make_trace(*spans):
    """只构建本测试需要的 Trace 元数据；合成数据仅检验检查器行为。"""
    return {"case_id": "diagnostic-test", "run_id": "offline", "query": "南京两天", "context": "测试背景",
            "messages": [], "available_tools": [], "status": "completed", "observations_complete": True,
            "spans": list(spans), "tool_calls_count": 0, "tool_errors": 0}


def replan_output(action="ask_user"):
    """提供业务契约中完整的 REPLAN 状态更新，不用缺字段掩盖路由问题。"""
    return {"history": [], "remaining_plan": [], "next_action": action,
            "pending_question": {"text": "目的地在哪？"} if action == "ask_user" else None,
            "status": "waiting_user" if action == "ask_user" else "running"}


def route_check(report):
    """从完整规则报告中取得本测试关注的 REPLAN 路由判定。"""
    return next(item for item in report["checks"] if item["rule_id"] == "replan_route_consistency")


def test_policy_routes_match_actual_graph_contract():
    """直接读取图的路由声明，防止政策长期漂移成另一套业务事实。"""
    graph_file = Path(__file__).resolve().parents[2] / "work/PLAN_API/graph.py"
    tree = ast.parse(graph_file.read_text(encoding="utf-8"))
    routes = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_conditional_edges":
            routes[ast.literal_eval(node.args[0])] = ast.literal_eval(node.args[2])
    for rule in load_policy()["process_rules"]:
        if rule["kind"] == "route":
            assert rule["targets"] == routes[rule["node"]]


@pytest.mark.parametrize("target,expected", [("ask_user_node", "pass"), ("compose_node", "fail")])
def test_route_decision_is_checked_without_llm(target, expected):
    """相同决策下改变实际下一节点，规则应准确识别转移违约。"""
    output = {"status": "completed", "final_output": "回答"} if target == "compose_node" else {"__interrupt__": ["目的地在哪？"]}
    trace = make_trace(make_span("replan", "replan_node", 1, 10, replan_output()),
                       make_span("next", target, 20, 30, output, status="ok" if target == "compose_node" else "interrupted"))
    report = run_process_checks(trace, load_policy())
    assert route_check(report)["verdict"] == expected
    if expected == "fail":
        finding = next(f for f in report["findings"] if f["rule_id"] == "replan_route_consistency")
        assert finding["location"] == {"kind": "transition", "from_span_id": "replan", "to_span_id": "next"}


@pytest.mark.parametrize("mode", ["same_time", "overlap", "different_flow", "different_parent"])
def test_ambiguous_or_other_flow_does_not_fabricate_next_node(mode):
    """同刻、并发及其他调用不能被时间排序误认成错误的下一业务节点。"""
    source = make_span("replan", "replan_node", 1, 10, replan_output())
    wrong = make_span("other", "compose_node", 20, 30, {"status": "completed", "final_output": "回答"})
    if mode == "same_time":
        wrong["start_time_unix_nano"] = 10
    elif mode == "overlap":
        wrong["start_time_unix_nano"] = 5
    elif mode == "different_flow":
        wrong["source_trace_id"] = "other-flow"
    else:
        wrong["parent_span_id"] = "nested-root"
    assert route_check(run_process_checks(make_trace(source, wrong), load_policy()))["verdict"] == "unscorable"


@pytest.mark.parametrize("city,status,expected", [("南京", "error", "pass"), (12, "ok", "fail")])
def test_schema_violation_is_separate_from_tool_runtime_failure(city, status, expected):
    """正确参数的超时不是参数违规；返回成功也不能掩盖已知参数类型违约。"""
    tool = make_span("tool", "route", 1, 10, {"error_code": "timeout" if status == "error" else None},
                     kind="tool", inputs={"city": city}, status=status)
    tool["metadata"] = {"evaluation_mcp_attempt": True, "tool_definitions": [{"type": "function", "function": {
        "name": "route", "parameters": {"type": "object", "required": ["city"], "properties": {"city": {"type": "string"}}}}}]}
    report = run_process_checks(make_trace(tool), load_policy())
    assert report["checks"][0]["verdict"] == expected


def test_remote_schema_reference_abstains_without_network():
    """缺少本地定义的 Schema 引用必须弃权，不能请求远程地址或假称参数正确。"""
    tool = make_span("tool", "route", 1, 10, {}, kind="tool", inputs={"city": "南京"})
    tool["metadata"] = {"evaluation_mcp_attempt": True, "tool_definitions": [{"name": "route", "parameters": {"$ref": "https://offline.invalid/schema"}}]}
    check = run_process_checks(make_trace(tool), load_policy())["checks"][0]
    assert check["verdict"] == "unscorable" and check["reason"] == "tool_schema_unresolvable"


def semantic_trace():
    """构造格式完整但任务空洞的 PLAN，包含能定位到的内部模型输出。"""
    node = make_span("plan", "plan_node", 1, 30, {"plan_decision": "ready", "status": "running",
                     "original_plan": [{"goal": "合理安排旅游", "acceptance_criteria": ["满足需求"]}]})
    model = make_span("model", "ChatOpenAI", 5, 20, "合理安排旅游，满足需求", kind="llm", parent="plan",
                      inputs="南京两天，预算1500元")
    return make_trace(node, model)


def review_answer(trace, *, verdict="fail", origin="model"):
    """固定已知语义审查响应，只验证协议及证据接线，不替模型准确率背书。"""
    target = next(s for s in trace["spans"] if s["kind"] == "node")
    reference = {"span_id": "model", "path": ["output"], "quote": "合理安排旅游"}
    return {"reviews": [{"span_id": target["span_id"], "dimensions": {
        name: {"verdict": verdict, "reason": "只有泛化目标，未形成可执行任务" if verdict == "fail" else "共享状态和任务已足够",
               "origin_span_id": origin if verdict == "fail" else None,
               "evidence": [deepcopy(reference)] if verdict != "unscorable" else []}
        for name in load_policy()["node_review_dimensions"]}}]}


def test_semantic_issue_can_point_to_model_even_when_format_is_valid():
    """格式无缺字段的计划仍可产生语义问题，且起点保留为真实内部模型 ID。"""
    trace = semantic_trace()
    process = run_process_checks(trace, load_policy())
    assert not any(f["rule_id"] == "node_output_contract" for f in process["findings"])
    result = TravelBenchJudge(FakeClient(json.dumps(review_answer(trace))), "offline").review_nodes(trace)
    assert result["status"] == "fail"
    assert {f["span_id"] for f in result["findings"]} == {"model"}
    assert all(f["verification"] == "evidence_checked_hypothesis" for f in result["findings"])


def test_shared_state_is_preserved_and_future_case_context_is_not_injected():
    """审查须保留节点实际共享输入，不能额外泄漏未来对话、全局隐藏资料。"""
    trace = semantic_trace()
    trace["spans"][0]["input"]["shared_budget"] = 1500
    trace["context"] = "未来才知道的行程"
    trace["messages"] = [{"role": "user", "content": "未来补充信息"}]
    client = FakeClient(json.dumps(review_answer(trace, verdict="pass")))
    result = TravelBenchJudge(client, "offline").review_nodes(trace)
    assert result["status"] == "pass"
    prompt = client.requests[0]["messages"][1]["content"]
    assert "shared_budget" in prompt and "1500" in prompt
    assert "未来才知道" not in prompt and "未来补充信息" not in prompt


@pytest.mark.parametrize("fault", ["invented_quote", "invented_origin", "future_evidence", "outside_node"])
def test_invalid_semantic_evidence_is_rejected(fault):
    """伪造原文、越界位置及未来证据不能升级为可用的首错候选。"""
    trace = semantic_trace()
    answer = review_answer(trace)
    item = answer["reviews"][0]["dimensions"]["sufficiency"]
    if fault == "invented_quote":
        item["evidence"][0]["quote"] = "不存在的输出"
    elif fault == "invented_origin":
        item["origin_span_id"] = "invented"
    elif fault == "future_evidence":
        trace["spans"].append(make_span("later", "tool", 21, 25, "后来的资料", kind="tool", parent="plan"))
        item["evidence"].append({"span_id": "later", "path": ["output"], "quote": "后来的资料"})
    else:
        trace["spans"].append(make_span("outside", "tool", 1, 3, "另一个分支", kind="tool"))
        item["evidence"].append({"span_id": "outside", "path": ["output"], "quote": "另一个分支"})
    result = TravelBenchJudge(FakeClient(json.dumps(answer)), "offline").review_nodes(trace)
    assert result["reviews"][0]["dimensions"]["sufficiency"]["verdict"] == "unscorable"
    assert result["rejected_items"][0]["dimension"] == "sufficiency"
    assert not any(f["rule_id"] == "sufficiency" for f in result["findings"])
    # 新协议逐项拒绝；另外两个维度仍有合法证据，必须保留，不能整份丢弃。
    assert result["status"] == "fail" and {f["rule_id"] for f in result["findings"]} == {"correctness", "grounding"}


def test_reference_unavailable_can_abstain_instead_of_claiming_real_accuracy():
    """没有事实真值时允许单项弃权，不伪装成真实交通时间或票价核验。"""
    trace = semantic_trace()
    result = TravelBenchJudge(FakeClient(json.dumps(review_answer(trace, verdict="unscorable"))), "offline").review_nodes(trace)
    assert result["status"] == "unscorable" and not result["findings"]


@pytest.mark.parametrize("value,expected_status", [(9999, "fail"), (1500, "unscorable")])
def test_structured_numeric_evidence_must_match_actual_output(value, expected_status):
    """结构化数值可直接核对，不要求伪造字符串；错误引用不能进入诊断。"""
    trace = semantic_trace()
    trace["spans"][1]["output"] = {"budget": 9999}
    answer = review_answer(trace)
    for item in answer["reviews"][0]["dimensions"].values():
        item["evidence"] = [{"span_id": "model", "path": ["output", "budget"], "value": value}]
    result = TravelBenchJudge(FakeClient(json.dumps(answer)), "offline").review_nodes(trace)
    assert result["status"] == expected_status


def finding(key, *, method="deterministic"):
    """为排序测试声明已发现的问题，不把合成标签作为业务评估数据集。"""
    return {"finding_id": key, "span_id": key, "method": method, "location": {"kind": "output", "span_id": key}}


def test_earliest_semantic_candidate_and_confirmed_violation_are_separate():
    """较早语义候选不能冒充确定违规，较晚确定违规也不能掩盖较早候选。"""
    trace = make_trace(make_span("early", "plan_node", 1, 10, {}), make_span("later", "executor_node", 20, 30, {}))
    result = locate_first_errors(trace, [finding("later"), finding("early", method="llm")])
    assert [f["span_id"] for f in result["first_error_candidates"]] == ["early"]
    assert [f["span_id"] for f in result["first_confirmed_violations"]] == ["later"]
    assert not result["earliest_globally_proven"] and result["causal_status"] == "hypothesis"


@pytest.mark.parametrize("unknown_time", [False, True])
def test_same_time_or_unknown_time_keeps_multiple_candidates(unknown_time):
    """同刻与缺时间都不能按随机标识或模型置信度选唯一首错。"""
    left = make_span("left", "plan_node", 1, 10, {})
    right = make_span("right", "executor_node", 2, 10, {})
    if unknown_time:
        del right["end_time_unix_nano"]
    result = locate_first_errors(make_trace(left, right), [finding("left"), finding("right")])
    assert len(result["first_error_candidates"]) == 2
    assert result["ordering_status"] == ("unknown" if unknown_time else "ambiguous")


def test_attributor_cannot_skip_earlier_supported_error():
    """即便后一个错误引用真实，裁判也不能跳过规则已证实的更早问题。"""
    trace = make_trace(make_span("early", "plan_node", 1, 10, "早期错误"),
                       make_span("later", "executor_node", 20, 30, "后期错误"))
    answer = {"category": "node_content_incorrect", "first_error_span_id": "later", "evidence": "后期错误",
              "impact": "任务失败", "reason": "只看见最后错误", "confidence": 0.9}
    judge = TravelBenchJudge(FakeClient(json.dumps(answer)), "offline")
    result = FailureAttributor(judge).analyze(trace, {}, process={"status": "fail", "findings": [finding("early"), finding("later")]})
    assert result["status"] == "unscorable" and result["error"] == "not_earliest_supported_candidate"
    assert result["first_error_analysis"]["first_confirmed_violations"][0]["span_id"] == "early"


def test_recovery_cannot_be_asserted_without_propagation_evidence():
    """自报完成或一句已恢复不能替代可复核的恢复过程。"""
    trace = make_trace(make_span("model", "ChatOpenAI", 1, 10, "错误输出", kind="llm"))
    answer = {"category": "node_content_incorrect", "first_error_span_id": "model", "evidence": "错误输出",
              "impact": "影响计划", "reason": "内容错误", "confidence": 0.9, "recovery_status": "recovered"}
    result = FailureAttributor(TravelBenchJudge(FakeClient(json.dumps(answer)), "offline")).analyze(trace, {})
    assert result["status"] == "attributed"
    assert result["analysis"]["recovery_status"] == "unknown"
    assert "recovery_without_propagation_evidence" in result["limitations"]


@pytest.mark.parametrize("future_reference", [False, True])
def test_recovered_earliest_error_is_kept_separate_from_root_hypothesis(future_reference):
    """恢复证据存在时保留早期问题，同时允许后续根因候选；反向传播须拒绝。"""
    trace = make_trace(make_span("early", "plan_node", 1, 10, "城市错误"),
                       make_span("later", "executor_node", 20, 30, "城市已修正，但预算超限"))
    link = {"from_span_id": "early", "to_span_id": "later", "reason": "错误城市已纠正，出现预算问题",
            "evidence": [{"span_id": "early", "path": ["output"], "quote": "城市错误"},
                         {"span_id": "later", "path": ["output"], "quote": "城市已修正，但预算超限"}]}
    if future_reference:
        link["from_span_id"], link["to_span_id"] = "later", "early"
    answer = {"category": "node_content_incorrect", "first_error_span_id": "early", "evidence": "城市错误",
              "impact": "后续预算仍不满足", "reason": "最早偏离与最终根因不同", "confidence": 0.7,
              "recovery_status": "recovered", "root_cause_span_id": "later", "propagation_evidence": [link]}
    result = FailureAttributor(TravelBenchJudge(FakeClient(json.dumps(answer)), "offline")).analyze(
        trace, {}, process={"status": "fail", "findings": [finding("early"), finding("later")]})
    if future_reference:
        assert result["status"] == "attributed" and result["rejected_items"]
        assert result["analysis"]["first_error_span_id"] == "early"
        assert result["analysis"]["recovery_status"] == "unknown"
        assert result["analysis"]["root_cause_span_id"] is None
    else:
        assert result["status"] == "attributed"
        assert result["analysis"]["first_error_span_id"] == "early"
        assert result["analysis"]["root_cause_span_id"] == "later"
        assert result["analysis"]["root_cause_status"] == "hypothesis"
        assert result["first_error_analysis"]["first_confirmed_violations"][0]["span_id"] == "early"


def test_rule_runner_uses_loaded_policy_instead_of_hardcoded_targets():
    """规则解释器服从已加载配置；业务映射正确性另由图契约对照测试保障。"""
    trace = make_trace(make_span("source", "replan_node", 1, 10, replan_output()),
                       make_span("target", "compose_node", 20, 30, {"status": "completed", "final_output": "结果"}))
    policy = deepcopy(load_policy())
    assert route_check(run_process_checks(trace, policy))["verdict"] == "fail"
    next(r for r in policy["process_rules"] if r["id"] == "replan_route_consistency")["targets"]["ask_user"] = "compose_node"
    assert route_check(run_process_checks(trace, policy))["verdict"] == "pass"


def test_incomplete_trace_still_runs_visible_checks_and_semantic_judge():
    """采集残缺时仍运行检查与审查，裁判无有效响应则保留失败。"""
    trace = semantic_trace()
    trace["observations_complete"] = False
    client = FakeClient()
    assert run_process_checks(trace, load_policy())["status"] == "unscorable"
    assert TravelBenchJudge(client, "offline").review_nodes(trace)["status"] == "unscorable"
    assert len(client.requests) == 1


def test_complete_diagnostic_report_uses_native_spans(case_files, work_dir):
    """真实本地图贯通规则、节点审查、首错候选和报告落盘；裁判响应固定生成。"""
    path, fixtures, _ = case_files

    class DiagnosticClient:
        """仅根据当前请求的真实 SDK 身份组装离线响应，不发外部请求。"""

        def __init__(self):
            """保留请求及模型看到的节点 ID，验证完整诊断接线。"""
            self.chat = SimpleNamespace(completions=self)
            self.requests = []

        def create(self, **kwargs):
            """返回已知故障判据，实际记录中的 SDK ID 必须贯穿各阶段。"""
            self.requests.append(kwargs)
            prompt = kwargs["messages"][1]["content"]
            payload = json.loads(prompt) if prompt.startswith("{") else None
            if payload and "contexts" in payload:
                key = payload["contexts"][0]["span_id"]
                value = {"reviews": [{"span_id": key, "dimensions": {name: {
                    "verdict": "fail", "reason": "仅标题不能指导出行", "origin_span_id": key,
                    "evidence": [{"span_id": key, "path": ["output", "final_output"], "quote": "地铁方案"}]}
                    for name in load_policy()["node_review_dimensions"]}}]}
            elif payload and "first_error_analysis" in payload:
                key = payload["first_error_analysis"]["first_error_candidates"][0]["span_id"]
                value = {"category": "node_content_insufficient", "first_error_span_id": key,
                         "evidence": "地铁方案", "reason": "缺少具体站点和步骤", "impact": "无法执行出行",
                         "confidence": 0.8, "recovery_status": "unknown", "propagation_evidence": []}
            elif payload:
                value = {"checks": [{"kind": "required_checks", "id": "route", "verdict": "fail",
                                     "evidence": "地铁方案", "reason": "仅标题，不是方案"}]}
            else:
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=xml_ratings()))])
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(value)))])

    def compose(state):
        """故意只交付标题，作为格式合法但内容不足的离线样本。"""
        return {"status": "completed", "final_output": "地铁方案"}

    builder = StateGraph(dict)
    builder.add_node("compose_node", compose)
    builder.add_edge(START, "compose_node")
    builder.add_edge("compose_node", END)
    graph = builder.compile()

    def port_factory(*, callbacks):
        """将实际请求送进真实 LangGraph，完整 Span 由 SDK 采集。"""

        def run(request):
            """将图结果转换成现有业务端口的交付契约。"""
            output = graph.invoke({"query": request.text}, config={"callbacks": callbacks})
            return CityResult(output["status"], output["final_output"])

        return SimpleNamespace(run=run)

    client = DiagnosticClient()
    report = evaluate_case(path, TravelBenchJudge(client, "offline"), fixtures_root=fixtures,
                           port_factory=port_factory, attribute_errors=True, output_dir=work_dir / "reports")
    assert report["process"]["status"] == "pass"
    assert report["node_review"]["status"] == "fail" and report["attribution"]["status"] == "attributed"
    native_ids = {s["span_id"] for s in report["trace"]["spans"]}
    assert report["attribution"]["analysis"]["first_error_span_id"] in native_ids
    assert report["attribution"]["first_error_analysis"]["ordering_status"] == "unique_location"
    saved = json.loads(next((work_dir / "reports").glob("*.json")).read_text(encoding="utf-8"))
    assert saved == report and len(client.requests) == 4
