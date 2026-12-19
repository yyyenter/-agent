"""对失败或低分轨迹作证据约束的错误归因，不逐节点评分。

依赖：TravelBenchJudge 的显式模型调用、case 检查项、评分结果与完整 Trace。
产出：根因候选类别、首个相关 span、引用、后果、置信度或无法归因原因。
下游：自动回归和后续节点回归集；不要求人工确认，模型结论仅为待验证假设。
"""

import math

from .trajectory import locate_first_errors, validate_reference, is_descendant
from .evidence import EvidenceRegistry, evidence_metadata, selected_value, tool_evidence

class FailureAttributor:
    """通过已有裁判客户端生成结构化原因假设，并验证引用真实存在。"""

    def __init__(self, judge):
        """复用显式注入的裁判，不创建新的提供方连接或读取密钥。"""
        self.judge = judge

    def analyze(self, trace: dict, evaluation: dict, expected: dict | None = None,
                *, process: dict | None = None, node_review: dict | None = None) -> dict:
        """定位可观察首错，另外给出恢复与最终根因候选，避免二者混为一谈。

        无法证明时允许返回 unknown；即使引用存在，也不代表因果关系已被验证。
        """
        result = {"status": "unscorable", "raw_response": None, "causal_status": "hypothesis",
                  "policy_sha256": self.judge.policy["sha256"], **evidence_metadata(trace)}
        first_errors = None
        if process is not None or node_review is not None:
            findings = [*(process or {}).get("findings", []), *(node_review or {}).get("findings", [])]
            first_errors = locate_first_errors(trace, findings)
            first_errors["coverage"] = {"process_status": (process or {}).get("status", "not_requested"),
                                        "node_review_status": (node_review or {}).get("status", "not_requested")}
            result["first_error_analysis"] = first_errors
        if not trace.get("spans"):
            return {**result, "error": "missing_execution_evidence"}
        system = self.judge.policy["prompts"]["FAILURE_ATTRIBUTION_SYSTEM"]
        categories = self.judge.policy["failure_categories"]
        findings = [*(process or {}).get("findings", []), *(node_review or {}).get("findings", [])]
        detailed = {f["span_id"] for f in findings}
        for part in evaluation.values():
            if isinstance(part, dict):
                detailed.update(f["span_id"] for f in part.get("suspected_spans", []))
        detailed.update((node_review or {}).get("inspected_node_ids", []))
        result["inspected_span_ids"] = sorted(detailed)
        registry = EvidenceRegistry(trace)
        try:
            # 引用以小型目录交接，不把整个嵌套节点输出反复复制给归因模型。
            handoff = []
            for finding in findings:
                item = {k: v for k, v in finding.items() if k != "evidence"}
                item["evidence"] = []
                for ref in finding.get("evidence", []):
                    if ref["path"] == ["name"] and finding.get("method") == "deterministic":
                        # 路由规则引用的下游节点名属于图元数据，不是可回读的输入或输出。
                        if registry.spans[ref["span_id"]]["name"] != ref["value"]:
                            raise ValueError("路由目标与实际节点名不符")
                        item["evidence"].append(ref)
                        continue
                    validate_reference(ref, registry.spans)
                    eid = registry.register(ref["span_id"], ref["path"], quote=ref.get("quote"))
                    registry.presented.add(eid)
                    value = ref.get("quote", ref.get("value"))
                    item["evidence"].append({"span_id": ref["span_id"], "path": ref["path"], "evidence_id": eid,
                        **({"value": value} if not isinstance(value, (list, dict)) and len(str(value)) <= 240 else {})})
                handoff.append(item)
            payload = {
                "categories": categories, "query": trace["query"], "context": trace["context"],
                "messages": trace["messages"],
                "spans": registry.view(detailed_ids=sorted(detailed)),
                "evaluation": selected_value(evaluation, span_id="evaluation", path=[], max_text=300, max_items=5),
                "evidence_coverage": evidence_metadata(trace),
                "process_findings": handoff,
                "first_error_candidates": [f["span_id"] for f in (first_errors or {}).get("first_error_candidates", [])],
                "first_error_analysis": {"first_error_candidates": [{"span_id": f["span_id"], "location": f["location"]}
                                          for f in (first_errors or {}).get("first_error_candidates", [])]},
                "checks": {key: (expected or {}).get(key, []) for key in ("required_checks", "veto_checks")},
            }
            payload["tool_evidence"] = tool_evidence(registry)
            from .route_consistency import check_route_totals
            payload["result_consistency"] = check_route_totals(trace)
            payload["first_error_evidence"] = []
            payload["checked_failure_evidence"] = []
            candidates = list(dict.fromkeys([*payload["first_error_candidates"],
                *(f["span_id"] for f in findings), *(f["detection_span_id"] for f in findings if f.get("detection_span_id"))]))
            for sid in candidates:
                span = registry.spans[sid]
                eid = registry.register(sid, ["output"])
                if eid:
                    registry.presented.add(eid)
                    row = {"span_id": sid, "output_evidence_id": eid, "fields": registry.entries(eid, limit=6),
                           "output": selected_value(span.get("output"), span_id=sid, path=["output"], max_text=1200, max_items=6)}
                    payload["first_error_evidence" if sid in payload["first_error_candidates"] else "checked_failure_evidence"].append(row)
            result["raw_response"], answer = self.judge.complete_evidence(system, payload, registry)
            result["evidence_readbacks"] = registry.requests
            confidence = answer["confidence"]
            if type(confidence) not in {int, float} or not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError("无效置信度")
            if answer["category"] == "unknown":
                if answer["first_error_span_id"] is not None or not answer.get("reason"):
                    raise ValueError("无法归因时不得编造 span")
                return {**result, "analysis": answer, "error": "insufficient_causal_evidence"}
            if answer["category"] not in categories:
                raise ValueError("未知错误类别")
            if first_errors is not None and first_errors["first_error_candidates"] and answer["first_error_span_id"] not in {
                    f["span_id"] for f in first_errors["first_error_candidates"]}:
                return {**result, "error": "not_earliest_supported_candidate"}
            span = next((s for s in trace["spans"] if s["span_id"] == answer["first_error_span_id"]), None)
            quote = answer.get("evidence")
            if span is None or not quote or not answer.get("impact") or not answer.get("reason"):
                raise ValueError("缺少归因定位或证据")
            if "evidence_ids" in answer:
                for ref in quote:
                    validate_reference(ref, registry.spans)
                if not any(ref["span_id"] == span["span_id"] for ref in quote):
                    raise ValueError("归因未引用对应span")
                answer["evidence_references"] = quote
                answer["evidence"] = next((ref.get("quote", ref.get("value")) for ref in quote if ref["span_id"] == span["span_id"]), None)
            elif not isinstance(quote, str) or not _contains_quote({key: span.get(key) for key in ("input", "output", "error")}, quote):
                raise ValueError("归因引用不在指定 span 中")
            recovery = answer.get("recovery_status", "unknown")
            propagation = answer.get("propagation_evidence", [])
            if recovery not in {"recovered", "unrecovered", "unknown"} or not isinstance(propagation, list):
                raise ValueError("恢复或传播字段无效")
            accepted_links, rejected = [], []
            timing_known = True
            for link in propagation:
                try:
                    timing_known = _validate_propagation(trace, [link]) and timing_known
                    accepted_links.append(link)
                except (ValueError, KeyError, TypeError, IndexError) as exc:
                    rejected.append({"item": link, "error": str(exc)})
            propagation = accepted_links
            result["rejected_items"] = rejected
            if rejected:
                recovery = "unknown"
                result["limitations"].append("recovery_chain_has_rejected_links")
            if recovery != "unknown" and not propagation:
                recovery = "unknown"
                result["limitations"].append("recovery_without_propagation_evidence")
            if not timing_known:
                result["limitations"].append("propagation_order_unknown")
                recovery = "unknown"
            root = answer.get("root_cause_span_id")
            if root is not None and root != answer["first_error_span_id"] and rejected and not propagation:
                rejected.append({"root_cause_span_id": root, "error": "root_depends_on_rejected_propagation"})
                root = None
            root_refs = registry.restore({"evidence_ids": answer.get("root_cause_evidence_ids", [])}).get("evidence", [])
            if root is not None and "evidence_ids" in answer:
                try:
                    if not root_refs or not any(ref.get("span_id") == root for ref in root_refs):
                        raise ValueError("根因候选没有对应证据ID")
                    for ref in root_refs:
                        validate_reference(ref, registry.spans)
                except (KeyError, TypeError, ValueError, IndexError) as exc:
                    rejected.append({"root_cause_span_id": root, "error": str(exc)})
                    root = None
            if root is not None:
                if root not in {s["span_id"] for s in trace["spans"]}:
                    rejected.append({"root_cause_span_id": root, "error": "unknown_root_candidate"})
                    root = None
                independent_root = False
                for finding in findings:
                    same_site = finding.get("span_id") == root or (finding.get("detection_span_id") == root
                        and is_descendant(finding.get("span_id"), root, registry.spans))
                    if (root != answer["first_error_span_id"] and same_site
                            and finding.get("verdict") == "fail" and root_refs):
                        refs = finding.get("evidence", [])
                        if refs and any(ref.get("span_id") == finding["span_id"] and ref.get("path", [None])[0] == "output" for ref in refs):
                            for ref in refs:
                                validate_reference(ref, registry.spans)
                            independent_root = True
                if root != answer["first_error_span_id"] and not independent_root and timing_known and propagation and (recovery != "recovered" or not any(
                        root in {link["from_span_id"], link["to_span_id"]} for link in propagation)):
                    rejected.append({"root_cause_span_id": root, "error": "unsupported_root_candidate"})
                    root = None
                if root is not None and independent_root:
                    answer["root_support"] = "independent_checked_finding_not_proven_global_cause"
            answer.update(recovery_status=recovery, propagation_evidence=propagation,
                          root_cause_span_id=root, root_cause_status="hypothesis" if root else "unknown")
            suspected = answer.get("suspected_span_ids", [answer["first_error_span_id"]])
            if not isinstance(suspected, list) or not set(suspected) <= {s["span_id"] for s in trace["spans"]}:
                raise ValueError("可疑 span 列表包含未知 ID")
            answer.update(suspected_span_ids=suspected, earliest_globally_proven=False,
                          confidence_source="judge_self_report")
            result.update(status="attributed", analysis=answer)
            result["earliest_observed_problem"] = {"span_id": answer["first_error_span_id"], "category": answer["category"],
                "evidence": answer.get("evidence_references", answer["evidence"]), "global_first_error_proven": False}
            result["earliest_observed_problem"]["location"] = next((f["location"] for f in (first_errors or {}).get("first_error_candidates", [])
                if f["span_id"] == answer["first_error_span_id"]), {"span_id": answer["first_error_span_id"], "kind": "unconfirmed"})
            result["recovery"] = {"status": recovery, "evidence": propagation, "causal_status": "hypothesis"}
            result["root_cause_candidates"] = [{"span_id": root, "status": "hypothesis", "reason": answer["reason"], "evidence": root_refs}] if root else []
        except Exception as exc:
            result["error"] = type(exc).__name__
            result["error_detail"] = str(exc)[:600]
        return result


def _validate_propagation(trace, propagation):
    """核验传播两端原文与可见时间，不把存在引用或时间先后宣称为因果证明。"""
    spans = {span["span_id"]: span for span in trace["spans"]}
    timing_known = True
    for link in propagation:
        source, target = link["from_span_id"], link["to_span_id"]
        if source == target or source not in spans or target not in spans or not link.get("reason"):
            raise ValueError("传播端点或理由无效")
        seen = {source: [], target: []}
        for ref in link.get("evidence", []):
            if ref["span_id"] not in seen:
                raise ValueError("传播引用越界")
            span = spans[ref["span_id"]]
            validate_reference(ref, spans)
            available = span.get("start_time_unix_nano" if ref["path"][0] == "input" else "end_time_unix_nano")
            if type(available) is not int:
                timing_known = False
                continue
            seen[ref["span_id"]].append(available)
        referenced = {ref["span_id"] for ref in link.get("evidence", [])}
        if referenced != {source, target}:
            raise ValueError("传播缺少双端证据")
        if seen[source] and seen[target] and max(seen[source]) > min(seen[target]):
            raise ValueError("传播缺少双端证据或违反信息可见顺序")
    return timing_known


def _contains_quote(value, quote: str) -> bool:
    """仅在真实值中查找引用，不把字段名、序列化转义或模型自述当证据。"""
    if isinstance(value, str):
        return value not in {"[truncated]", "[unsupported]"} and quote in value
    if isinstance(value, dict):
        return any(_contains_quote(item, quote) for item in value.values())
    if isinstance(value, list):
        return any(_contains_quote(item, quote) for item in value)
    return False
