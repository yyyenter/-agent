"""按 UTF-8 预算选择可回溯的原文，禁止裁剪序列化后的 JSON。"""

import json
from copy import deepcopy


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _compact(data, level):
    """只收缩重复视图。保留问题、终态、判据、失败理由、命中事实和回读内容。"""
    data["context_summary"] = {"level": level, "partial_view": True}
    data.pop("unexpanded_framework_span_ids", None)
    for group in [data, *data.get("contexts", [])]:
        for key in ("execution_spans", "spans", "evidence"):
            view = group.get(key)
            if not isinstance(view, dict) or "selected_spans" not in view:
                continue
            spans = view["selected_spans"]
            kept = [v for v in spans if v["status"] == "error" or v["kind"] == "node"]
            if level >= 2:
                kept = [v for v in kept if v["status"] == "error" or v["span_id"] == group.get("span_id")]
            view["selected_spans"] = kept[:8]
            view["unselected_span_count"] = view["total_spans"] - len(view["selected_spans"])
        if level >= 2:
            for source in group.get("tool_evidence", []):
                facts = source["facts"]
                source["facts"] = [f for f in facts if f["claim_match"] or
                                   (level == 2 and f["path"][-1] in ("name", "distance", "duration", "location", "city"))]
                source["omitted_count"] = len(facts) - len(source["facts"])
            for field in ("first_error_evidence", "checked_failure_evidence"):
                for row in group.get(field, []):
                    row.pop("output", None)
            for finding in group.get("process_findings", []):
                for ref in finding["evidence"]:
                    ref.pop("value", None)
        if level >= 3:
            for key in ("messages", "user_dialogue"):
                messages = group.get(key, [])
                if len(messages) > 6:
                    group[key] = messages[:2] + messages[-4:]
                    group["omitted_messages"] = len(messages) - 6
            if "replies" in group and len(group["replies"]) > 6:
                ids = list(group["replies"])
                group["replies"] = {i: group["replies"][i] for i in ids[:2]+ids[-4:]}
                for check in group["checks"]:
                    check["actual_reply_ids"] = [i for i in check["actual_reply_ids"] if i in group["replies"]]
            for field in ("first_error_evidence", "checked_failure_evidence"):
                group.pop(field, None)
            for key in ("spans", "execution_spans", "evidence"):
                if isinstance(group.get(key), dict) and "selected_spans" in group[key]:
                    group[key] = {"total_spans": group[key]["total_spans"], "selection_omitted": True}
            group.pop("evaluation", None)
            if "efficiency" in group:
                group["efficiency"] = {k:v for k,v in group["efficiency"].items() if isinstance(v,(int,float))}
            if "node_focus" in group:
                for x in group["node_focus"].values():
                    if len(encode(x)) > 3000 and isinstance(x.get("value"),dict):
                        x["value"] = {k:v for k,v in x["value"].items() if k in
                                      ("status","next_action","final_output","request","plan_decision","stop_reason")}
                        x["selection_omitted"] = True


def fit(payload, budget, *, template=None, force=False):
    """正常请求逐字保留。仅超预算、实际截断或服务端上下文拒绝时做分级摘录。"""
    def render(data, level):
        if not template:
            return encode(data) if level else json.dumps(data, ensure_ascii=False, allow_nan=False)
        fields = dict(template[1])
        fields["CONVERSATION_HISTORY"] = encode(data) if level or "readback" in data else fields["CONVERSATION_HISTORY"]
        if level >= 2:
            tools = json.loads(fields["INTENDED_TOOL"])
            if isinstance(tools, list):
                fields["INTENDED_TOOL"] = encode([t.get("name") for t in tools if isinstance(t, dict)])
        return template[0].format(**fields)

    raw = render(payload, 0)
    size = len(raw.encode())
    coverage = payload.get("evidence_coverage", {})
    loss = bool(coverage.get("missing_path_count"))
    if not force and not loss and (budget is None or size <= budget):
        return raw, {"level": 0, "original_prompt_bytes": size}
    for level in range(1, 4):
        data = deepcopy(payload)
        _compact(data, level)
        prompt = render(data, level)
        if budget is None or len(prompt.encode()) <= budget:
            return prompt, {"level": level, "original_prompt_bytes": size,
                            "trigger": "provider" if force else "trace_loss" if loss else "budget"}
    raise ValueError("judge_essential_evidence_exceeds_budget")
