"""根据政策合并需求条件、终态和否决，质量分不充当通过率。

依赖：case 判据与各项真实评分结果。产出：通过/失败/无法判断及独立汇总。
下游：单条报告、分类通过率；不能证明现实事实准确或全局没有遗漏错误。
"""


def qualify(report, expected, policy):
    """明确失败优先，无充分证据不宣布通过，已知缺损只限制相应检查。"""
    previous = report.get("qualification", {})
    requirements = report["requirements"]
    process = report["process"]
    kind = expected.get("task_kind", "")
    boundary = kind == "unsolvable_boundary_first_response"
    allowed = policy["qualification"]["boundary_statuses" if boundary else "solvable_statuses"]
    allowed = expected.get("allowed_terminal_statuses", allowed)
    actual = report["trace"].get("status")
    reasons = []
    if previous.get("hallucination_veto"):
        reasons.append("evidence_supported_hallucination_hypothesis")
    if requirements.get("status") == "fail":
        reasons.append("required_condition_failed_or_veto_triggered")
    if process.get("status") == "fail":
        reasons.append("deterministic_process_violation")
    if report.get("result_consistency", {}).get("status") == "fail":
        reasons.append("deterministic_result_consistency_violation")
    simulator_failed = bool(report["trace"].get("user_simulator_error"))
    if actual in {"completed", "partial", "failed", "waiting_user"} and actual not in allowed and not simulator_failed:
        reasons.append("unacceptable_terminal_status")
    if actual in {"unscorable", "failed"} and not any(m.get("role") == "assistant" for m in report["trace"].get("messages", [])):
        if any(s.get("kind") == "node" and s.get("status") == "error" for s in report["trace"].get("spans", [])):
            reasons.append("agent_execution_exception_without_delivery")
    if reasons:
        verdict = "fail"
    elif previous.get("unresolved_hallucinations"):
        verdict = "unscorable"
        reasons.append("unresolved_hallucination_evidence")
    elif requirements.get("status") == "pass" and actual in allowed:
        verdict = "pass"
        reasons.append("case_conditions_satisfied_in_available_evidence")
    else:
        verdict = "unscorable"
        reasons.append("missing_result_criteria_or_judge_evidence")
    return {**previous, "verdict": verdict, "protocol": "case_qualification_v1", "reasons": reasons,
            "reason": {"pass": "当前需求案例条件满足；不代表事实准确或全部节点正确", "fail": "存在已确认的任务失败或否决条件", "unscorable": "缺少判定当前案例所需的结果或证据"}[verdict],
            "scope": "requirement_case_and_observed_rules", "factual_accuracy": "not_evaluated",
            "provisional": report.get("quality", {}).get("provisional", False),
            "user_simulator_failed": simulator_failed,
            "allowed_terminal_statuses": allowed, "actual_status": actual}


def summarize_qualifications(reports):
    """同时报告可判定通过率和评估覆盖率，避免丢弃评分失败造成虚高。"""
    counts = {key: sum(r.get("qualification", {}).get("verdict") == key for r in reports)
              for key in ("pass", "fail", "unscorable")}
    decided = counts["pass"] + counts["fail"]
    return {**counts, "total": len(reports), "pass_rate": counts["pass"] / decided if decided else None,
            "coverage": decided / len(reports) if reports else None}


def assessment_coverage(report, policy):
    """分开统计已审查、可判定和缺失，完整报告允许有依据的失败及真实未知。"""
    nodes = [s["span_id"] for s in report["trace"].get("spans", []) if s.get("kind") == "node"]
    review = report.get("node_review", {})
    reviews = review.get("reviews", [])
    returned = {r["span_id"] for r in reviews}
    dimensions = [d for r in reviews for d in r.get("dimensions", {}).values()]
    required_dimensions = set(policy["node_review_dimensions"])
    missing_dimensions = [{"span_id": r["span_id"], "missing": sorted(required_dimensions - set(r.get("dimensions", {})))}
                          for r in reviews if required_dimensions - set(r.get("dimensions", {}))]
    counts = {v: sum(d.get("verdict") == v for d in dimensions) for v in ("pass", "fail", "unscorable")}
    errors = []
    for name in ("requirements", "quality", "process", "node_review", "attribution"):
        section = report.get(name, {})
        if section.get("error"):
            errors.append({"section": name, "error": section["error"]})
        if section.get("rejected_items"):
            errors.append({"section": name, "error": "rejected_items", "count": len(section["rejected_items"])})
    for i, batch in enumerate(review.get("batches", [])):
        if batch.get("error"):
            errors.append({"section": "node_review", "batch": i, "error": batch["error"]})
    missing = [i for i in nodes if i not in returned]
    return {"protocol": "assessment_coverage_v1", "observations_complete": report["trace"].get("observations_complete", False),
            "business_node_count": len(nodes), "returned_node_review_count": len(returned), "unreviewed_node_ids": missing,
            "node_dimensions": counts, "missing_node_dimensions": missing_dimensions, "evaluation_errors": errors,
            "full_node_assessment_complete": bool(nodes) and not missing and not missing_dimensions and not any(e["section"] == "node_review" for e in errors),
            "evaluation_pipeline_complete": not errors,
            "qualification": report.get("qualification", {}).get("verdict"),
            "note": "审查覆盖完整不等于全部通过，也不证明现实地理或实时数据准确。"}


def declared_assertion(check):
    """执行 case 显式声明的状态或结构化数值规则，不从自然语言猜测数值真值。"""
    import json
    import math
    rule = check.get("assertion")
    if rule is None:
        return None
    replies = check["actual_replies"]
    verdict, reason, evidence = "unscorable", "missing_allowed_reply", ""
    if replies:
        reply = replies[-1]
        evidence = reply["content"]
        if rule["kind"] == "reply_status":
            passed = reply.get("status") == rule["equals"]
            evidence = reply.get("status") or reply["content"]
            verdict, reason = ("pass" if passed else "fail"), "declared_reply_status"
        elif rule["kind"] in {"json_number_range", "json_field_equals"}:
            try:
                value = json.loads(reply["content"])
                for key in rule["path"]:
                    value = value[key]
                passed = value == rule["equals"] if rule["kind"] == "json_field_equals" else (
                    type(value) in {int, float} and math.isfinite(value) and rule["minimum"] <= value <= rule["maximum"])
                verdict, reason = ("pass" if passed else "fail"), "declared_structured_value"
            except (ValueError, KeyError, TypeError, IndexError):
                verdict, reason = "fail", "missing_declared_structured_value"
        else:
            raise ValueError("unknown_declared_assertion")
    if check["kind"] == "veto_checks" and verdict != "unscorable":
        verdict = "triggered" if verdict == "pass" else "clear"
    return {"kind": check["kind"], "id": check["id"], "verdict": verdict,
            "reason": reason, "evidence": evidence, "method": "deterministic"}
