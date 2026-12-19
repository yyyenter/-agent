"""为所有评分器提供可见证据范围和紧凑视图，不改变原始 Trace。

依赖：脱敏 Trace、标准库。产出：完整性元数据、缺损路径和带稳定引用的裁判输入。
下游：过程规则、LLM 评分、节点审查及错误归因；截断本身不代表 Agent 违规。
"""

from copy import deepcopy
import hashlib
import re
import json

LOSS_MARKERS = {"[truncated]", "[unsupported]"}


def terminal_replies(trace):
    """只选择实际终态交付，避免把等待用户的追问当最终答案；兼容无状态旧记录。"""
    if trace.get("status") == "waiting_user":
        return []
    return [m for m in trace.get("messages", []) if m.get("role") == "assistant"
            and m.get("status", trace.get("status")) in {"completed", "partial", "failed"}]


def selected_value(value, *, span_id, path, max_text=900, max_items=8, depth=0):
    """构造有原始路径的有限展示，主动未选择使用独立标记，绝不覆盖存档原文。"""
    ref = {"span_id": span_id, "path": path}
    if isinstance(value, str):
        if len(value) <= max_text:
            return value
        return {"preview": value[:max_text // 2], "preview_end": value[-(max_text // 2):],
                "$evidence_ref": ref, "selection_omitted_chars": len(value) - max_text}
    if isinstance(value, (dict, list)):
        if depth >= 5:
            return {"$evidence_ref": ref, "selection_omitted": "nesting"}
        pairs = list(value.items()) if isinstance(value, dict) else list(enumerate(value))
        if isinstance(value, dict):
            priority = ("text", "request", "next_action", "plan_decision", "status", "final_output", "goal", "acceptance_criteria", "current_attempt", "verification", "verified_facts", "remaining_plan", "tool_calls", "content")
            pairs.sort(key=lambda pair: priority.index(pair[0]) if pair[0] in priority else len(priority))
        chosen = pairs[:max_items]
        result = {key: selected_value(item, span_id=span_id, path=[*path, key], max_text=max_text,
                  max_items=max_items, depth=depth + 1) for key, item in chosen}
        if isinstance(value, list):
            result = list(result.values())
        if len(pairs) > max_items:
            marker = {"$evidence_ref": ref, "selection_omitted_items": len(pairs) - max_items}
            if isinstance(result, list):
                result.append(marker)
            else:
                result["$selection"] = marker
        return result
    return value


def execution_view(trace, *, detailed_ids=(), per_span_bytes=1600, max_view_bytes=24000):
    """保留全部原子/业务步骤骨架，仅展开指定 span；字段原路径用于回读与校验。"""
    output = []
    for span in trace.get("spans", []):
        if span.get("kind") not in {"node", "tool", "llm"}:
            continue
        row = {key: span.get(key) for key in ("span_id", "parent_span_id", "kind", "name", "status", "start_sequence", "end_sequence")}
        detail = span["span_id"] in detailed_ids
        for field in ("input", "output", "error"):
            row[field] = selected_value(span.get(field), span_id=span["span_id"], path=[field],
                                        max_text=900 if detail else 100, max_items=8 if detail else 3)
        if len(json.dumps(row, ensure_ascii=False).encode()) > (6000 if detail else per_span_bytes):
            row = {**{key: row[key] for key in ("span_id", "parent_span_id", "kind", "name", "status", "start_sequence", "end_sequence")},
                   "details": {"$evidence_ref": {"span_id": span["span_id"], "path": []}}, "selection_omitted": "span_size"}
            if span.get("kind") == "node" and isinstance(span.get("output"), dict):
                row["output"] = {key: span["output"][key] for key in ("next_action", "plan_decision", "status") if key in span["output"]}
            if detail:
                for field in ("input", "output"):
                    row[field] = selected_value(span.get(field), span_id=span["span_id"], path=[field], max_text=200, max_items=3)
            if span.get("error") is not None:
                row["error"] = selected_value(span["error"], span_id=span["span_id"], path=["error"], max_text=200, max_items=3)
        output.append(row)
    while max_view_bytes and len(json.dumps(output, ensure_ascii=False).encode()) > max_view_bytes:
        candidates = [r for r in output if any(key in r for key in ("input", "output", "error"))]
        if not candidates:
            # 极长记录只分页展示；原始记录和全量统计不受展示预算影响。
            omitted = []
            while output and len(json.dumps(output, ensure_ascii=False).encode()) > max_view_bytes - 300:
                omitted.append(output.pop()["span_id"])
            output.append({"selection_omitted": "index_page", "omitted_span_count": len(omitted),
                           "next_span_id": omitted[-1] if omitted else None})
            break
        row = max(candidates, key=lambda r: (r["span_id"] not in detailed_ids, len(json.dumps(r, ensure_ascii=False).encode())))
        for field in ("input", "output", "error"):
            row.pop(field, None)
        row["selection_omitted"] = "view_budget"
    return output


class EvidenceRegistry:
    """程序持有原始证据，裁判仅选择稳定ID；有限展示与采集缺损分开。

    依赖：本次脱敏Trace。产出：证据目录、可回读ID及还原的真实引用。
    下游：整体评分、节点审查、归因；不根据裁判文本猜测路径。
    """

    def __init__(self, trace):
        """索引全部原始步骤和字段入口，正文保持引用，避免复制长历史。"""
        self.spans = {s["span_id"]: s for s in trace.get("spans", [])}
        self.claims = " ".join(str(m.get("content", "")) for m in trace.get("messages", []) if m.get("role") == "assistant")
        self.index = {}
        self.requests = []
        self.presented = set()
        for span in self.spans.values():
            for field in ("input", "output", "error"):
                if span.get(field) is not None:
                    self.register(span["span_id"], [field])

    def register(self, span_id, path, *, quote=None):
        """为真实路径或原文片段生成可重复ID，拒绝不存在字段及损失占位符。"""
        from .trajectory import resolve_path
        value = resolve_path(self.spans[span_id], path)
        if isinstance(value, str) and value in LOSS_MARKERS:
            return None
        identity = "je_" + hashlib.sha256(json.dumps([span_id, path, quote], ensure_ascii=False).encode()).hexdigest()[:16]
        self.index[identity] = {"span_id": span_id, "path": list(path),
                                **({"quote": quote} if quote is not None else {"value": value})}
        return identity

    def entries(self, identity, *, offset=0, limit=8, text_offset=0, query="", field_path=None):
        """按字段组分页回读；长字符串返回原文片段，整个对象不重复发给裁判。"""
        from .trajectory import resolve_path
        ref = self.index[identity]
        original = resolve_path(self.spans[ref["span_id"]], ref["path"])
        priority = ("next_action", "plan_decision", "decision", "status", "feedback", "error_code", "question",
                    "summary", "requirements", "text", "goal", "distance", "duration", "origin", "destination", "location")

        def leaves(value, path):
            """优先展示决策和客观字段；数组保持真实下标，标记不作为内容证据。"""
            if isinstance(value, dict):
                for key in sorted(value, key=lambda k: priority.index(k) if k in priority else len(priority)):
                    yield from leaves(value[key], [*path, key])
            elif isinstance(value, list):
                for position, child in enumerate(value):
                    yield from leaves(child, [*path, position])
            elif value is not None and not (isinstance(value, str) and value in LOSS_MARKERS):
                yield path, value

        from itertools import islice
        candidates = leaves(original, ref["path"])
        if query or field_path:
            def matches():
                for path, value in leaves(original, ref["path"]):
                    if field_path and path != ref["path"] + field_path:
                        continue
                    if not query or normalized(query) in normalized(value):
                        yield path, value
            candidates = matches()
        rows = list(islice(candidates, offset, offset + limit + 1))
        entries = []
        self.presented.add(identity)
        for path, value in rows[:limit]:
            if query and isinstance(value, str) and not text_offset:
                start = max(0, value.casefold().find(query.casefold()) - 30)
            else:
                start = text_offset
            quote = value[start:start + 220] if isinstance(value, str) and len(value) > 220 else None
            eid = self.register(ref["span_id"], path, quote=quote)
            entries.append({"evidence_id": eid, "span_id": ref["span_id"], "path": path,
                            **({"quote": quote, "excerpt_only": True,
                                "next_text_offset": start + 220 if start + 220 < len(value) else None}
                               if quote is not None else {"value": value})})
            self.presented.add(eid)
        return {"source_id": identity, "entries": entries,
                "next_offset": offset + limit if len(rows) > limit else None}

    def view(self, *, detailed_ids=(), max_bytes=21000):
        """按业务步骤、异常和首尾原子调用选择证据；全量统计单独由程序提供。"""
        spans = list(self.spans.values())
        nodes = [s for s in spans if s.get("kind") == "node"]
        errors = [s for s in spans if s.get("status") == "error" or s.get("error")]
        atomic = [s for s in spans if s.get("kind") in {"llm", "tool"}]
        detailed_ids = set(detailed_ids)
        wanted = [s for s in spans if s["span_id"] in detailed_ids]
        selected, seen, used = [], set(), 0
        for span in [*wanted, *errors, *nodes, *atomic[-6:], *atomic[:3]]:
            if span["span_id"] in seen:
                continue
            seen.add(span["span_id"])
            row = {k: span.get(k) for k in ("span_id", "parent_span_id", "kind", "name", "status", "start_sequence", "end_sequence")}
            row["fields"] = []
            presented_before = set(self.presented)
            for field in ("output", "error", "input"):
                if span.get(field) is None:
                    continue
                anchor = self.register(span["span_id"], [field])
                if anchor:
                    row["fields"].append(self.entries(anchor, limit=5 if span["span_id"] in detailed_ids else 3))
            size = len(json.dumps(row, ensure_ascii=False).encode())
            if used + size <= max_bytes - 1500:
                selected.append(row)
                used += size
            else:
                self.presented = presented_before
        return {"total_spans": len(spans), "selected_spans": selected,
                "unselected_span_count": len(spans) - len(selected), "selection_is_not_collection_loss": True,
                "readback": "evidence_requests: [{evidence_id: source_id或evidence_id, offset: 叶子分页next_offset或0, text_offset: 长字符串next_text_offset或0}]，至多一次批量回读"}

    def read(self, requests):
        """只回读本目录中已知ID，每轮限四个字段组，未知请求逐项报告。"""
        if not isinstance(requests, list) or len(requests) > 4:
            raise ValueError("invalid_evidence_requests")
        result = []
        for request in requests:
            identity = request.get("evidence_id") if isinstance(request, dict) else request
            offset = request.get("offset", 0) if isinstance(request, dict) else 0
            text_offset = request.get("text_offset", 0) if isinstance(request, dict) else 0
            if (not isinstance(identity, str) or identity not in self.presented or type(offset) is not int or offset < 0
                    or type(text_offset) is not int or text_offset < 0):
                result.append({"evidence_id": identity, "error": "unknown_id_or_offset"})
            else:
                ref = self.index[identity]
                from .trajectory import resolve_path
                original = resolve_path(self.spans[ref["span_id"]], ref["path"])
                if text_offset and (not isinstance(original, str) or text_offset >= len(original)):
                    result.append({"evidence_id": identity, "error": "invalid_text_offset"})
                else:
                    opts = request if isinstance(request, dict) else {}
                    query = opts.get("query", "")
                    field = opts.get("path", [])
                    if not isinstance(query, str) or len(query) > 160 or not isinstance(field, list):
                        result.append({"evidence_id": identity, "error": "invalid_search"})
                        continue
                    result.append(self.entries(identity, offset=offset, limit=8, text_offset=text_offset,
                                               query=query, field_path=field))
        self.requests.extend(requests)
        return result

    def targeted_requests(self, diagnosis, sources):
        """裁判只写疑点却未发请求时，在已授权来源内查找疑点中的具体值。"""
        text = normalized(diagnosis)
        requests, seen = [], set()
        for source in sources:
            eid = source["source_id"]
            if eid not in self.presented:
                continue
            for path, value in claim_facts(self.index[eid]["value"], [], text):
                key = normalized(value)
                if key in seen or key.isdigit() or len(key) < 3:
                    continue
                seen.add(key)
                requests.append({"evidence_id": eid, "path": path})
                if len(requests) == 4:
                    return requests
        return requests

    def restore(self, value):
        """将所选ID还原为原值与真实路径；坏ID局部标记，交给逐项检查器处理。"""
        if isinstance(value, list):
            return [self.restore(item) for item in value]
        if not isinstance(value, dict):
            return value
        result = {key: self.restore(item) for key, item in value.items()}
        if "evidence_ids" in result:
            ids = result["evidence_ids"]
            result["evidence"] = [deepcopy(self.index[i]) if isinstance(i, str) and i in self.presented
                                  else {"invalid_evidence_id": i} for i in ids] if isinstance(ids, list) else []
        return result


def diagnosis_span_ids(trace, findings=(), quality=None, limit=2):
    """结合规则和整体语义发现筛选业务节点，允许无确定性违规时按异常信号审查。"""
    spans = {s["span_id"]: s for s in trace.get("spans", [])}
    ids = [f.get("span_id") for f in findings]
    ids += [f.get("span_id") for f in (quality or {}).get("suspected_spans", [])]
    ids += [s["span_id"] for s in spans.values() if s.get("status") == "error"]
    ids += [s["span_id"] for s in spans.values() if s.get("kind") == "node"]
    selected = []
    for identity in ids:
        seen = set()
        while identity in spans and identity not in seen:
            seen.add(identity)
            span = spans[identity]
            if span.get("kind") == "node":
                if identity not in selected:
                    selected.append(identity)
                break
            identity = span.get("parent_span_id")
        if len(selected) >= limit:
            break
    return selected


def normalized(value):
    return re.sub(r"[\s,，]", "", str(value).casefold())


def claim_facts(data, path, claims):
    """在本地扫描深层原值，选中回复实际引用的名称、编号、数值。匹配只用于检索。"""
    if isinstance(data, dict):
        for key, value in data.items():
            if key != "photo":
                yield from claim_facts(value, [*path, key], claims)
    elif isinstance(data, list):
        for index, value in enumerate(data):
            yield from claim_facts(value, [*path, index], claims)
    elif isinstance(data, (str, int, float)) and not isinstance(data, bool):
        text = normalized(data)
        if not 2 <= len(text) <= 240 or data in LOSS_MARKERS:
            return
        # 班次、线路常带括号中的起终点；保留原值和完整方案下标。
        label = re.split(r"[（(]", text, 1)[0]
        if text.isdigit():
            if re.search(r"(?<![\d.])" + text + r"(?![\d.])", claims):
                yield path, data
        elif len(label) >= 2 and (text in claims or (not label.isdigit() and label in claims)):
            yield path, data


def node_statements(value):
    """工具回包不算节点作出的声明，防止所有原始字段都被当成命中。"""
    if isinstance(value, dict):
        for key, child in value.items():
            if key not in {"tool_results", "context_ref", "history", "execution_stats"}:
                yield from node_statements(child)
    elif isinstance(value, list):
        for child in value:
            yield from node_statements(child)
    elif isinstance(value, str):
        yield value


def route_labels(value, path):
    """在没有终态回答的节点内，按方案保留线路标识，略过逐步指令与经停站列表。"""
    if isinstance(value, dict):
        for key, child in value.items():
            if key in {"road", "trip"} or (key == "name" and "buslines" in path):
                if isinstance(child, str) and child and child not in LOSS_MARKERS:
                    yield [*path, key], child
            elif key in {"paths", "steps", "transits", "segments", "railway", "bus", "buslines"}:
                yield from route_labels(child, [*path, key])
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from route_labels(child, [*path, i])


def tool_evidence(registry, *, node_id=None, max_sources=24, max_fields=24):
    """展开实际工具标量及请求参数，所有值以原Span路径注册；节点审查仅用当时输入。"""
    rows, seen = [], set()
    # 节点评审只从该节点当时的输出定位声明，不能引用未来回复。
    claims = normalized(registry.claims if node_id is None else
                        " ".join(node_statements(registry.spans[node_id].get("output"))))
    priority = ("name", "id", "address", "location", "origin", "destination", "distance", "duration",
                "rating", "open_time", "opentime2", "pois", "paths", "transits")

    def scalars(value, path, depth=0):
        if depth > 5:
            return
        if isinstance(value, dict):
            # 图片和导航逐步指令不参与地点/路线总量核验；原文仍可按ID回读。
            for key in sorted(value, key=lambda k: priority.index(k) if k in priority else len(priority)):
                if key not in {"photo", "steps"}:
                    yield from scalars(value[key], [*path, key], depth + 1)
        elif isinstance(value, list):
            for i, item in enumerate(value[:8]):
                yield from scalars(item, [*path, i], depth + 1)
        elif value is not None and not (isinstance(value, str) and value in LOSS_MARKERS):
            yield path, value

    def add(span_id, path, data, name, arguments, identity):
        if identity in seen or not isinstance(data, (dict, list)):
            return
        seen.add(identity)
        root = registry.register(span_id, path)
        registry.presented.add(root)
        facts = []
        matches = {}
        for field, value in claim_facts(data, path, claims):
            matches.setdefault(str(value), (field, value))
        selected = {tuple(field): value for field, value in matches.values()}
        for field, value in scalars(data, path):
            if value != "":
                selected.setdefault(tuple(field), value)
            if len(selected) >= max_fields:
                break
        if node_id and registry.spans[node_id].get("name") == "executor_node":
            labels = {}
            for field, value in route_labels(data, path):
                labels.setdefault(value, tuple(field))
            for value, field in sorted(labels.items(), key=lambda pair: not any(c.isdigit() for c in pair[0])):
                selected.setdefault(field, value)
        for field, value in list(selected.items())[:max_fields]:
            eid = registry.register(span_id, list(field))
            registry.presented.add(eid)
            facts.append({"evidence_id": eid, "path": list(field), "value": value,
                          "claim_match": str(value) in matches})
        rows.append({"span_id": span_id, "tool": name, "arguments": arguments,
                     "source_id": root, "facts": facts, "view_is_partial": True})

    if node_id is None:
        for s in registry.spans.values():
            if not s.get("metadata", {}).get("evaluation_mcp_attempt") or s.get("status") != "ok":
                continue
            out = s.get("output")
            if isinstance(out, dict) and out.get("error_code") is None:
                add(s["span_id"], ["output", "data"], out.get("data"), s["name"], s.get("input"), s["span_id"])
    else:
        node = registry.spans[node_id]

        def records(value, path):
            if isinstance(value, dict):
                if "call_id" in value and "tool" in value and "data" in value and value.get("error_code") is None:
                    add(node_id, [*path, "data"], value["data"], value["tool"], value.get("arguments"), value["call_id"])
                    return
                for key, child in value.items():
                    records(child, [*path, key])
            elif isinstance(value, list):
                for i, child in enumerate(value):
                    records(child, [*path, i])

        records(node.get("input"), ["input"])
        # EXEC内部新工具也在当前节点的真实后代中，不把后续节点工具带入。
        from .trajectory import is_descendant
        for s in registry.spans.values():
            if (s.get("metadata", {}).get("evaluation_mcp_attempt") and s.get("status") == "ok"
                    and is_descendant(s["span_id"], node_id, registry.spans)):
                out = s.get("output")
                if isinstance(out, dict) and out.get("error_code") is None:
                    add(s["span_id"], ["output", "data"], out.get("data"), s["name"], s.get("input"), s["span_id"])
    if len(rows) > max_sources:
        rows.sort(key=lambda row: -sum(f["claim_match"] for f in row["facts"]))
    return rows[:max_sources]


def has_loss(value):
    """识别可见占位符；不把自然文本里提及截断的句子当成实际丢失。"""
    if isinstance(value, str):
        return value in LOSS_MARKERS
    if isinstance(value, dict):
        return any(has_loss(item) for item in value.values())
    if isinstance(value, list):
        return any(has_loss(item) for item in value)
    return False


def evidence_metadata(trace):
    """报告真实缺损与运行范围；完整性只描述证据，不直接决定评分能否运行。"""
    spans = trace.get("spans", [])
    limitations = list(trace.get("collection_errors", []))
    missing = []

    def visit(value, path):
        """保留损失字段路径，供裁判区分看不到与真实输出缺少内容。"""
        if isinstance(value, str) and value in LOSS_MARKERS:
            missing.append(path)
        elif isinstance(value, dict):
            for key, item in value.items():
                visit(item, [*path, key])
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, [*path, index])

    for span in spans:
        for key in ("input", "output", "error"):
            visit(span.get(key), [span["span_id"], key])
    visible = bool(spans or trace.get("messages"))
    complete = bool(trace.get("observations_complete")) and not missing
    if missing:
        limitations.append(f"content_loss_paths:{len(missing)}")
    if not complete and "partial_execution_evidence" not in limitations:
        limitations.append("partial_execution_evidence")
    interrupted = trace.get("status") in {"running", "unscorable"} or bool(trace.get("execution_error"))
    if interrupted:
        limitations.append("execution_not_finished")
    return {"evidence_status": "empty" if not visible else "complete" if complete else "partial",
            "scope": "observed_prefix" if interrupted else "full_trace" if complete else "observed_portion",
            "provisional": not complete or interrupted, "limitations": list(dict.fromkeys(limitations)),
            "missing_paths": missing[:64], "missing_path_count": len(missing)}


def compact_spans(spans):
    """优先展开原子调用，重复的大块内容改为原 span 字段引用，保留原始 ID 与时间。"""
    seen = {}

    def intern(value, span_id, path):
        """仅去重完全相同的结构，不摘要改写事实，不改变原报告字段。"""
        if isinstance(value, (dict, list)):
            encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
            if len(encoded) > 400:
                digest = hashlib.sha256(encoded.encode()).hexdigest()
                if digest in seen:
                    return {"$evidence_ref": seen[digest]}
                seen[digest] = {"span_id": span_id, "path": path}
            if isinstance(value, dict):
                return {key: intern(item, span_id, [*path, key]) for key, item in value.items()}
            return [intern(item, span_id, [*path, index]) for index, item in enumerate(value)]
        return value

    ordered = sorted(spans, key=lambda span: 0 if span.get("kind") in {"tool", "llm"} else 1)
    output = []
    for source in ordered:
        span = {key: deepcopy(value) for key, value in source.items() if key != "attributes"}
        for key in ("input", "output", "error", "metadata"):
            if key in span:
                span[key] = intern(span[key], span["span_id"], [key])
        output.append(span)
    return output


def apply_hallucination_veto(report, policy):
    """仅对有可核对引用的幻觉判定触发合格性否决，保留原始分数供诊断。"""
    from .trajectory import validate_reference
    spans = {s["span_id"]: s for s in report["trace"].get("spans", [])}
    # 归因只是一条假设，不能凭类别或输出自身再次否决。
    candidates = [*report.get("quality", {}).get("hallucinations", []),
                  *(f for f in report.get("node_review", {}).get("findings", []) if f.get("hallucination") is True)]
    findings, unresolved = [], []
    for finding in candidates:
        refs = finding.get("evidence", [])
        for ref in refs:
            validate_reference(ref, spans)
        if not refs or not any(ref["span_id"] == finding.get("span_id") and ref["path"][0] == "output" for ref in refs):
            unresolved.append(finding)
            continue
        if finding.get("evidence_ids") is not None or finding.get("method") == "llm":
            # 自动裁判需提供独立反证，未展开、仅自引或未确认一律保留为待复核。
            if not any((spans[ref["span_id"]].get("kind") == "tool" and ref["path"][0] == "output"
                        and spans[ref["span_id"]].get("status") == "ok")
                       or ref["path"][0] == "input" and "tool_results" in ref["path"] for ref in refs):
                unresolved.append(finding)
                continue
        findings.append(finding)
    report["qualification"] = {
        "unresolved_hallucinations": unresolved,
        "verdict": "fail" if findings else "not_determined", "hallucination_veto": bool(findings),
        "findings": findings, "verification": "evidence_checked_judge_hypothesis" if findings else "no_supported_veto",
        "reason": "存在有引用的幻觉判定，一票否决；原始分数不覆盖" if findings else "没有检出的幻觉不等于 Agent 已合格",
    }
