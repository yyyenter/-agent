"""执行政策中的共用过程规则，并在可观察范围内定位最早问题候选。

依赖：已脱敏 Trace、policies 配置、已有 jsonschema；不调用模型或业务节点。
产出：逐规则判定、可核验违规、节点审查上下文及首错候选。下游：裁判与归因报告。
时间重叠、缺失和并发不强排先后；最早检测位置不等于已证明的最终失败根因。
"""

from __future__ import annotations

from jsonschema import validators
from referencing import Registry
from .evidence import compact_spans, evidence_metadata, has_loss


def resolve_path(value, path):
    """按实际字段路径取值；缺失路径报错，不能猜测或补齐模型的证据。"""
    for key in path:
        if isinstance(value, dict) and isinstance(key, str):
            value = value[key]
        elif isinstance(value, list) and type(key) is int and 0 <= key < len(value):
            value = value[key]
        else:
            raise ValueError("无效证据字段路径")
    return value


def validate_reference(ref, spans):
    """核验字段路径和字符串片段或结构化原值，不将字段名或模型自述当作证据。"""
    path = ref["path"]
    if ref["span_id"] not in spans or not isinstance(path, list) or not path or path[0] not in {"input", "output", "error"}:
        raise ValueError("证据引用越界")
    actual = resolve_path(spans[ref["span_id"]], path)
    if isinstance(actual, str) and actual in {"[truncated]", "[unsupported]"}:
        raise ValueError("截断占位符不能作为实际内容证据")
    if "quote" in ref:
        quote = ref["quote"]
        if not isinstance(quote, str) or not quote or not isinstance(actual, str) or quote not in actual:
            raise ValueError("证据原文不存在")
    elif "value" not in ref or type(ref["value"]) is not type(actual) or ref["value"] != actual:
        raise ValueError("结构化证据值不符")
    return actual


def is_descendant(span_id, ancestor_id, spans):
    """依据 SDK 父子标识判断从属关系，循环或缺失时不补造调用关系。"""
    visited = set()
    while span_id in spans and span_id not in visited:
        if span_id == ancestor_id:
            return True
        visited.add(span_id)
        span_id = spans[span_id].get("parent_span_id")
    return False


def _bounds(span):
    """只使用原始 SDK 时间戳；展示序号和随机 ID 不作为严格先后证据。"""
    start, end = span.get("start_time_unix_nano"), span.get("end_time_unix_nano")
    return (start, end) if type(start) is int and type(end) is int and start <= end else None


def _output_contract(node, policy):
    """在发送追问前被拦截时没有新回答。按输入快照独立复核触发条件，防止伪造停机。"""
    normal = policy["node_contracts"][node["name"]]
    if node["name"] != "ask_user_node" or node.get("status") != "ok":
        return normal
    state, update = node.get("input"), node.get("output")
    if not isinstance(state, dict) or not isinstance(update, dict):
        return normal
    pending, answered = state.get("pending_question"), state.get("answered_questions")
    if not isinstance(pending, dict) or not isinstance(answered, list):
        return normal
    if any(not isinstance(q, dict) or not all(isinstance(q.get(k), str) and q[k].strip()
            for k in ("field", "text", "question_id")) for q in [*answered, pending]):
        return normal
    if len({q["question_id"] for q in [*answered, pending]}) != len(answered) + 1:
        return normal
    count = sum(q["field"].strip().casefold() == pending["field"].strip().casefold()
                or q["text"].strip() == pending["text"].strip() for q in answered)
    reason = ("clarification_repeat_limit" if count >= 2 else
              "clarification_turn_limit" if len(answered) >= 5 else None)
    if (not reason or update.get("stop_reason") != reason or update.get("status") != "running"
            or update.get("plan_decision") != "compose" or update.get("next_action") != "compose"
            or update.get("pending_question") is not None or "confirmed_preferences" in update):
        return normal
    return {"required_output_fields": ["stop_reason", "pending_question", "status", "plan_decision", "next_action"],
            "responsibility": "追问保护已触发，清除待答并交给汇总。本次没有向用户发问，不写入新偏好。"}


def review_contexts(trace, policy):
    """为每个已结束业务节点组装当时输入、输出及内部执行证据，不加入后续节点。

    不向节点审查器额外注入整个 case 的隐藏标签或未来用户回复。
    中断和失败节点不冒充已交付有效输出，由运行故障及整体归因处理。
    """
    spans = {span["span_id"]: span for span in trace.get("spans", [])}
    contexts = []
    for node in spans.values():
        contract = policy["node_contracts"].get(node["name"])
        if not contract or node["kind"] != "node" or node["status"] not in {"ok", "error", "interrupted"}:
            continue
        contract = _output_contract(node, policy)
        inside = [span for span in spans.values() if is_descendant(span["span_id"], node["span_id"], spans)]
        if node["status"] == "interrupted":
            contract = {**contract, "interruption": "正常追问中断，检查输入问题与__interrupt__载荷；不要求普通业务返回，不使用未来用户回复。"}
        contexts.append({"span_id": node["span_id"], "contract": contract, "spans": inside})
    return contexts


def run_process_checks(trace, policy):
    """读取共用规则并执行路由、输出字段和实际工具参数检查，不为每条 case 编路径。

    规则通过只证明检查范围内合规；缺损观测、未知分支和不可判先后均弃权。
    工具执行失败与参数是否合法分开；不把每次工具异常自动归为 Agent 违规。
    """
    result = {"status": "unscorable", "policy_sha256": policy["sha256"], "checks": [], "findings": [],
              **evidence_metadata(trace)}
    spans = trace.get("spans", [])
    business = [s for s in spans if s["kind"] == "node" and s["name"] in policy["node_contracts"]]
    for rule in policy["process_rules"]:
        for span in spans:
            check = None
            if rule["kind"] == "required_fields" and span in business and span["status"] == "ok":
                output = span["output"]
                required = _output_contract(span, policy)["required_output_fields"]
                missing = [key for key in required if not isinstance(output, dict) or key not in output]
                check = {"verdict": "fail" if missing else "pass", "missing_fields": missing,
                         "location": {"kind": "output", "span_id": span["span_id"]},
                         "evidence": [{"span_id": span["span_id"], "path": ["output"], "value": output}]}
                if output is None or (not isinstance(output, dict) and has_loss(output)) or (missing and has_loss(output)):
                    check = {"verdict": "unscorable", "reason": "required_fields_not_observable"}
            elif rule["kind"] == "route" and span["name"] == rule["node"] and span in business and span["status"] == "ok":
                check = _check_route(span, business, rule)
            elif rule["kind"] == "tool_schema" and span.get("metadata", {}).get("evaluation_mcp_attempt"):
                check = _check_tool_schema(span)
            if check is not None:
                check.update(rule_id=rule["id"], span_id=span["span_id"], method="deterministic")
                result["checks"].append(check)
                if check["verdict"] == "fail":
                    result["findings"].append({**check, "finding_id": f"{rule['id']}:{span['span_id']}",
                                               "recovery_status": "unknown"})
    verdicts = {check["verdict"] for check in result["checks"]}
    result["status"] = "fail" if "fail" in verdicts else "unscorable" if "unscorable" in verdicts else "pass" if verdicts else "not_applicable"
    return result


def _check_route(source, business, rule):
    """只检查同一图调用内同父级业务节点的可判定转移；缺证据时不认定走错。"""
    check = {"verdict": "unscorable"}
    try:
        decision = resolve_path(source, ["output", *rule["decision_path"]])
    except (KeyError, ValueError):
        return {**check, "reason": "missing_route_decision"}
    if has_loss(decision):
        return {**check, "reason": "truncated_route_decision"}
    if not isinstance(decision, str) or decision not in rule["targets"]:
        return {**check, "verdict": "fail", "reason": "invalid_route_decision",
                "location": {"kind": "output", "span_id": source["span_id"]},
                "evidence": [{"span_id": source["span_id"], "path": ["output", *rule["decision_path"]], "value": decision}]}
    bounds = _bounds(source)
    if bounds is None or source.get("parent_span_id") is None:
        return {**check, "reason": "missing_flow_identity_or_time"}
    siblings = [s for s in business if s["span_id"] != source["span_id"]
                and s.get("source_trace_id") == source.get("source_trace_id")
                and s.get("parent_span_id") == source["parent_span_id"]]
    if any(_bounds(s) is None for s in siblings):
        return {**check, "reason": "missing_sibling_time"}
    # 任何跨过源节点完成点的兄弟节点都可能属于并发分支，不能线性取下一项。
    if any(_bounds(s)[0] < bounds[1] < _bounds(s)[1] for s in siblings):
        return {**check, "reason": "overlapping_business_branches"}
    following = [s for s in siblings if _bounds(s)[0] >= bounds[1]]
    if not following:
        return {**check, "reason": "missing_next_business_node"}
    first_start = min(_bounds(s)[0] for s in following)
    first = [s for s in following if _bounds(s)[0] == first_start]
    if len(first) != 1:
        return {**check, "reason": "ambiguous_timestamp_order"}
    target = first[0]
    if first_start == bounds[1]:
        # 时间相等本身不证明顺序。额外核对图节点实际交接的完整状态更新。
        output, inputs = source.get("output"), target.get("input")
        if (not isinstance(output, dict) or not isinstance(inputs, dict) or not output
                or not any(k in output and k in inputs for k in ("plan_decision", "next_action"))
                or not all(k in inputs and inputs[k] == v for k, v in output.items())):
            return {**check, "reason": "ambiguous_timestamp_order"}
    if any(_bounds(s)[0] < _bounds(target)[1] and _bounds(s)[1] > first_start for s in following if s is not target):
        return {**check, "reason": "overlapping_next_business_nodes"}
    return {"verdict": "pass" if target["name"] == rule["targets"][decision] else "fail",
            "expected": rule["targets"][decision], "actual": target["name"],
            "location": {"kind": "transition", "from_span_id": source["span_id"], "to_span_id": target["span_id"]},
            "evidence": [{"span_id": source["span_id"], "path": ["output", *rule["decision_path"]], "value": decision},
                         {"span_id": target["span_id"], "path": ["name"], "value": target["name"]}]}


def _check_tool_schema(span):
    """依据实际工具自身契约验证参数，禁止远程解析 Schema 引用。"""
    if span.get("input") is None:
        return {"verdict": "unscorable", "reason": "missing_tool_arguments"}
    if has_loss(span.get("input")):
        return {"verdict": "unscorable", "reason": "truncated_tool_arguments"}
    definitions = span["metadata"].get("tool_definitions", [])
    functions = [definition.get("function", definition) for definition in definitions]
    matched = [f for f in functions if f.get("name") == span["name"]]
    if len(matched) != 1 or "parameters" not in matched[0]:
        return {"verdict": "unscorable", "reason": "missing_unique_tool_schema"}
    try:
        schema = matched[0]["parameters"]
        validator = validators.validator_for(schema)
        validator.check_schema(schema)
        errors = list(validator(schema, registry=Registry()).iter_errors(span["input"]))
    except Exception as exc:
        return {"verdict": "unscorable", "reason": "tool_schema_unresolvable", "error_type": type(exc).__name__}
    return {"verdict": "fail" if errors else "pass",
            "location": {"kind": "input", "span_id": span["span_id"]},
            "violations": [{"path": list(error.absolute_path), "validator": error.validator} for error in errors],
            "evidence": [{"span_id": span["span_id"], "path": ["input"], "value": span["input"]}]}


def validate_node_reviews(answer, contexts, policy, original_spans=None):
    """验证模型审查的覆盖范围、起因位置和原文证据；不把引用存在当作语义已证实。"""
    reviews = answer["reviews"]
    expected = {item["span_id"]: item for item in contexts}
    if not isinstance(reviews, list) or len(reviews) != len(expected) or {r["span_id"] for r in reviews} != set(expected):
        raise ValueError("节点审查缺失、重复或多出")
    findings = []
    for review in reviews:
        context = expected[review["span_id"]]
        spans = {span["span_id"]: (original_spans or {}).get(span["span_id"], span) for span in context["spans"]}
        if set(review["dimensions"]) != set(policy["node_review_dimensions"]):
            raise ValueError("节点审查维度不完整")
        for dimension, item in review["dimensions"].items():
            if item["verdict"] not in {"pass", "fail", "unscorable"} or not isinstance(item.get("reason"), str) or not item["reason"].strip():
                raise ValueError("节点审查判定或理由无效")
            origin = item.get("origin_span_id")
            if item["verdict"] == "fail" and (origin not in spans or spans[origin]["kind"] not in {"node", "llm"}):
                raise ValueError("节点审查编造错误起点")
            evidence = item.get("evidence", [])
            if item["verdict"] != "unscorable" and not evidence:
                raise ValueError("节点审查缺少证据")
            for ref in evidence:
                path = ref["path"]
                validate_reference(ref, spans)
                if item["verdict"] == "fail":
                    source = spans[ref["span_id"]]
                    available = (_bounds(source) or (None, None))[0 if path[0] == "input" else 1]
                    origin_end = (_bounds(spans[origin]) or (None, None))[1]
                    if available is not None and origin_end is not None and available > origin_end:
                        raise ValueError("使用未来或无法确定时序的证据判定早期错误")
            if item["verdict"] == "fail":
                if not any(ref["span_id"] == origin and ref["path"][0] == "output" for ref in evidence):
                    raise ValueError("没有引用错误起点的实际输出")
                findings.append({"finding_id": f"{dimension}:{review['span_id']}", "rule_id": dimension,
                                 "span_id": origin, "detection_span_id": review["span_id"], "verdict": "fail",
                                 "method": "llm", "verification": "evidence_checked_hypothesis",
                                 "hallucination": dimension == "grounding" and item.get("hallucination") is True,
                                 "reason": item["reason"], "evidence": evidence,
                                 "location": {"kind": "output", "span_id": origin}, "recovery_status": "unknown"})
    return findings


def locate_first_errors(trace, findings):
    """定位已检查问题中的最早候选；独立输出规则证实的违规，不声称完成因果证明。

    输入问题与输出问题按各自可见时间定位。重叠、同刻或缺时间保留多个候选，
    不用 SDK 随机 ID、展示序号或模型置信度强行挑一个。恢复状态不在此猜测。
    """
    spans = {span["span_id"]: span for span in trace.get("spans", [])}

    def interval(finding):
        """将问题映射到输入、输出或转移的证据时间区间。"""
        location = finding["location"]
        if location["kind"] == "transition":
            left = _bounds(spans[location["from_span_id"]])
            right = _bounds(spans[location["to_span_id"]])
            return (left[1], right[0]) if left and right else None
        bounds = _bounds(spans[finding["span_id"]])
        if bounds:
            point = bounds[0 if location["kind"] == "input" else 1]
            return point, point
        return None

    def earliest(group):
        """保留没有其他已知问题严格早于它的问题，不把时间先后当作因果关系。"""
        return [f for f in group if not any(g is not f and interval(g) and interval(f)
                 and interval(g)[1] < interval(f)[0] for g in group)]

    confirmed = [f for f in findings if f["method"] == "deterministic"]
    candidates = earliest(findings)
    locations = {str(f["location"]) for f in candidates}
    return {"scope": "observed_rules_and_reviewed_nodes", "causal_status": "hypothesis",
            "earliest_globally_proven": False,
            "ordering_status": "none" if not candidates else "unknown" if any(interval(f) is None for f in candidates)
                               else "unique_location" if len(locations) == 1 else "ambiguous",
            "first_error_candidates": candidates, "first_confirmed_violations": earliest(confirmed)}
