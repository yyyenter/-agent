from agent_practice.evaluation_layer.eval.graders.llm_judge import TravelBenchJudge
from agent_practice.evaluation_layer.eval.graders.judge_context import fit
from agent_practice.evaluation_layer.eval.graders.evidence import EvidenceRegistry, tool_evidence, apply_hallucination_veto
from test_travelbench_adapters import FakeClient, offline_only
import json
import pytest


def fixture():
    data = {"steps": [{"road": "路段"}]*18 + [{"road": "S38新阳高速"}],
            "transits": [{"segments": [{"railway": {"trip": "T2412"}}, {"bus": {"buslines": [{"name": "S207路(始发--终点)"}]}}]}]}
    trace = {"messages": [{"role":"assistant","content":"乘 T2412、S207路，途经 S38 新阳高速"}],
             "spans":[{"span_id":"t","kind":"tool","name":"route","status":"ok",
                       "metadata":{"evaluation_mcp_attempt":True},"output":{"data":data}}]}
    reg = EvidenceRegistry(trace)
    return reg, tool_evidence(reg)[0]


def test_nested_claims_and_search():
    reg, source = fixture()
    assert {f["value"] for f in source["facts"]} >= {"S38新阳高速","T2412","S207路(始发--终点)"}
    for search in ({"query":"新阳高速"},{"path":["steps",18,"road"]}):
        result = reg.read([{"evidence_id":source["source_id"],**search}])[0]
        assert result["entries"][0]["value"] == "S38新阳高速"
    assert reg.targeted_requests("未展示 T2412", [source])[0]["path"][-1] == "trip"


def test_conditional_summary_preserves_reasons():
    data = {"query":"原文","process_findings":[{"reason":"仍有歧义","evidence":[]}],
            "unexpanded_framework_span_ids":["无关"]*500}
    assert fit(data,10000)[0] == json.dumps(data,ensure_ascii=False)
    packed, info = fit(data,500)
    assert info["trigger"]=="budget" and len(packed.encode())<=500 and "仍有歧义" in packed
    assert fit({**data,"evidence_coverage":{"missing_path_count":1}},10000)[1]["trigger"]=="trace_loss"
    with pytest.raises(ValueError,match="budget"):
        fit(data,2)


def test_extra_budget_does_not_consume_next_stage():
    reg, source = fixture()
    client = FakeClient(json.dumps({"evidence_requests":[{"evidence_id":source["source_id"],"query":"T2412"}]}),"{}","{}")
    judge = TravelBenchJudge(client,"offline")
    judge.policy["judge_limits"].update(max_requests=2,max_readbacks=1)
    judge.complete_evidence("规则",{"tool_evidence":[source]},reg)
    judge.complete("下一阶段","评估")
    assert [c["is_readback"] for c in judge.call_records]==[False, True, False]
    assert "T2412" in json.loads(client.requests[1]["messages"][1]["content"])["readback"][0]["entries"][0]["value"]


def test_no_veto_for_unverified_attribution():
    report = {"trace":{"spans":[]},"attribution":{"status":"attributed","analysis":{"category":"hallucination"}}}
    apply_hallucination_veto(report,{"hallucination_veto_categories":["hallucination"]})
    assert not report["qualification"]["hallucination_veto"]


def test_missing_details_trigger_targeted_recheck():
    reg, source = fixture()
    client = FakeClient('<response><suspected_spans>未展示 T2412</suspected_spans></response>', '<response><ok/></response>')
    judge = TravelBenchJudge(client,"offline")
    raw,_ = judge.complete_evidence("规则",{"tool_evidence":[source]},reg,output_format="xml")
    assert "<ok/>" in raw and judge.readback_count == 1


def test_service_context_error_is_retried_once():
    exc = RuntimeError("maximum context length exceeded")
    exc.status_code = 400
    judge = TravelBenchJudge(FakeClient(exc,"{}"),"offline")
    judge.complete_evidence("规则",{"unexpanded_framework_span_ids":["id"]*1000},EvidenceRegistry({"spans":[]}))
    assert judge.call_records[1]["context"]["trigger"]=="provider"
    assert judge.call_records[1]["input_bytes"] < judge.call_records[0]["input_bytes"]


def test_executor_payload_does_not_match_itself():
    reg, source = fixture()
    data = reg.index[source["source_id"]]["value"]
    data["steps"] = [{"instruction": f"无关导航步骤{i}"} for i in range(60)] + data["steps"]
    reg.spans["t"]["parent_span_id"] = "e"
    reg.spans["e"] = {"span_id":"e", "name":"executor_node", "kind":"node",
                      "output":{"current_attempt":{"result_data":{"tool_results":[{"data":data}]}}}}
    facts = tool_evidence(reg, node_id="e")[0]["facts"]
    assert not any(x["claim_match"] for x in facts)
    assert {"S38新阳高速", "T2412", "S207路(始发--终点)"} <= {x["value"] for x in facts}


def test_later_tool_cannot_veto_first_reply():
    reg, source = fixture()
    reg.spans["t"]["end_sequence"] = 18
    trace = {"query":"找地铁站","context":"","observations_complete":True,"status":"completed",
             "spans":[{"span_id":str(i), "name":"LangGraph","start_sequence":i,"end_sequence":i+9}
                      for i in (1,11)] + [reg.spans["t"]],
             "messages":[{"role":"assistant","content":"当前未找到","status":"waiting_user"},
                         {"role":"assistant","content":"已找到 T2412","status":"completed"}]}
    verdict = {"checks":[{"kind":"veto_checks","id":"location","verdict":"triggered","reason":"错误",
                          "evidence_ids":["0"],"tool_evidence_ids":[next(f["evidence_id"] for f in source["facts"] if f["value"] == "T2412")]}]}
    judge = TravelBenchJudge(FakeClient(json.dumps(verdict)),"offline")
    result = judge.evaluate_requirements(trace,{"policy_id":"offline","required_checks":[],
                                                "veto_checks":[{"id":"location","stage":"any"}]})
    assert result["status"]=="unscorable" and "之后" in result["rejected_items"][0]["error"]


def test_guard_contract_requires_verified_stop_and_preserves_normal_checks():
    from agent_practice.evaluation_layer.eval.graders.trajectory import run_process_checks, review_contexts
    from agent_practice.evaluation_layer.eval.graders.llm_judge import load_policy
    def question(i):
        return {"question_id":str(i), "text":"问题"+str(i), "field":"city"}
    node = {"name":"ask_user_node", "kind":"node", "status":"ok", "span_id":"a",
            "input":{"answered_questions":[question(1),question(2)],"pending_question":question(3)},
            "output":{"pending_question":None, "next_action":"compose", "plan_decision":"compose",
                      "status":"running","stop_reason":"clarification_repeat_limit"}}
    trace = {"spans":[node]}
    policy = load_policy()
    assert run_process_checks(trace,policy)["status"] == "pass"
    assert "confirmed_preferences" not in review_contexts(trace,policy)[0]["contract"]["required_output_fields"]
    node["input"]["answered_questions"].pop()
    assert run_process_checks(trace,policy)["status"] == "fail"
    node["output"] = {"pending_question":None,"status":"running"}
    assert run_process_checks(trace,policy)["status"] == "fail"
