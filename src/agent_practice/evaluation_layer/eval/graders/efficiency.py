"""以实际状态与原子事件计算效率，不请求模型。

依赖：脱敏 Trace。产出：物理工具、模型逻辑调用、重试、重复意图、耗时和 usage。
下游：整体裁判、报告；未观察到的指标保持未知，不拿嵌套耗时求和当总耗时。
"""

import json
from collections import defaultdict

from .trace_analysis import analyze_trace


def execution_breakdown(trace):
    """补充节点耗时、计划去向及程序侧无效请求；不把重复自动判为无用。

    节点累计时间仅供阶段比较，不能和其内部LLM/工具耗时相加作为总耗时。
    """
    nodes = [s for s in trace.get("spans", []) if s.get("kind") == "node"]
    stages, records, reads = {}, {}, []
    for node in nodes:
        name = node["name"]
        stage = stages.setdefault(name, {"node": name, "invocations": 0, "wall_sum_ms": 0,
                                         "wall_max_ms": None, "span_ids": []})
        stage["invocations"] += 1
        stage["span_ids"].append(node["span_id"])
        duration = node.get("duration_ms")
        if isinstance(duration, (int, float)) and duration >= 0:
            stage["wall_sum_ms"] += duration
            stage["wall_max_ms"] = max(stage["wall_max_ms"] or 0, duration)
        output = node.get("output")
        attempt = output.get("current_attempt") if isinstance(output, dict) else None
        if not isinstance(attempt, dict):
            continue
        data = attempt.get("result_data") or {}
        for record in data.get("tool_results", []):
            if isinstance(record, dict) and record.get("call_id"):
                records[record["call_id"]] = record
        for read in data.get("context_reads", []):
            reads.append({"task_id": attempt.get("task_id"), "tool_call_id": read.get("tool_call_id"),
                          "error_code": (read.get("result") or {}).get("error_code")})
    calls = trace.get("agent_call_accounting", {}).get("calls", [])
    by_stage = defaultdict(lambda: {"calls": 0, "failed_calls": 0, "duration_sum_seconds": 0})
    for call in calls:
        namespace = call.get("checkpoint_ns") or ""
        owner = namespace.split(":", 1)[0] if namespace else call.get("node") or "unknown"
        summary = by_stage[owner]
        summary["calls"] += 1
        summary["failed_calls"] += call.get("status") == "failed"
        summary["duration_sum_seconds"] += call.get("duration_seconds", 0) or 0
    plan_nodes = [s for s in nodes if s["name"] == "plan_node"]
    replan_nodes = [s for s in nodes if s["name"] == "replan_node"]
    decisions = defaultdict(int)
    for node in plan_nodes:
        decisions[(node.get("output") or {}).get("plan_decision", "unknown")] += 1
    rejected = defaultdict(int)
    for record in records.values():
        if record.get("error_code") and record.get("attempt_count") == 0:
            rejected[record["error_code"]] += 1
    requests = trace.get("agent_call_accounting", {}).get("requests", [])
    request_groups = defaultdict(int)
    for request in requests:
        if request.get("logical_call") is not None:
            request_groups[request["logical_call"]] += 1
    return {
        "stage_timings": sorted(stages.values(), key=lambda s: s["wall_sum_ms"], reverse=True),
        "model_calls_by_stage": dict(by_stage),
        "slowest_model_calls": sorted(calls, key=lambda c: c.get("duration_seconds", 0) or 0, reverse=True)[:10],
        "model_call_failures": [c for c in calls if c.get("status") == "failed"],
        "planning": {"plan_invocations": len(plan_nodes), "plan_decisions": dict(decisions),
                     "replan_reviews": len(replan_nodes),
                     "replan_requested_plan": sum((s.get("output") or {}).get("next_action") == "plan" for s in replan_nodes),
                     "user_reply_count": sum(m.get("role") == "user" and m.get("source") == "llm_user_simulator"
                                             for m in trace.get("messages", []))},
        "execution_records": {"unique_record_count": len(records), "preflight_rejections": dict(rejected),
                              "cache_hits": sum(r.get("cache_hit") is True for r in records.values()),
                              "tool_retry_attempts": sum(max(0, (r.get("attempt_count") or 0) - 1) for r in records.values()),
                              "local_context_reads": len(reads),
                              "local_context_read_errors": sum(bool(r["error_code"]) for r in reads)},
        "http_retry_details": {"basis": "per_logical_call" if len(requests) == sum(request_groups.values()) and requests else "unavailable",
                               "extra_attempts": sum(max(0, count - 1) for count in request_groups.values())
                               if len(requests) == sum(request_groups.values()) and requests else None},
    }


def efficiency_metrics(trace):
    """按物理尝试与逻辑调用分别计数，重复查询仅报告事实，不自动判违规。"""
    spans = trace.get("spans", [])
    tools = [s for s in spans if s.get("metadata", {}).get("evaluation_mcp_attempt")]
    models = [s for s in spans if s.get("kind") == "llm"]
    grouped = defaultdict(list)
    for span in tools:
        key = json.dumps([span["name"], span.get("input")], ensure_ascii=False, sort_keys=True)
        grouped[key].append(span)
    duplicates = [{"tool": group[0]["name"], "span_ids": [s["span_id"] for s in group],
                   "additional_attempts": len(group) - 1} for group in grouped.values() if len(group) > 1]
    starts = [s["start_time_unix_nano"] for s in spans if isinstance(s.get("start_time_unix_nano"), int)]
    ends = [s["end_time_unix_nano"] for s in spans if isinstance(s.get("end_time_unix_nano"), int)]
    usage = {field: sum(s.get("metadata", {}).get(field, 0) or 0 for s in models)
             for field in ("input_token_count", "output_token_count")}
    usage_complete = bool(models) and all(all(isinstance(s.get("metadata", {}).get(field), int)
                              for field in usage) for s in models)
    accounting = trace.get("agent_call_accounting", {})
    http = accounting.get("http_attempts")
    logical = accounting.get("logical_calls", len(models))
    usage_complete = (usage_complete and logical == len(models)
                      and (http is None or http == logical)
                      and all(call.get("status") == "completed" for call in accounting.get("calls", []))
                      and trace.get("status") not in {"running", "unscorable"})
    breakdown = execution_breakdown(trace)
    diagnostics = analyze_trace(trace)
    breakdown['execution_records']['local_context_reads'] = diagnostics['context_access']['by_tool'].get('read_local_context', 0)
    breakdown['execution_records']['tool_result_reads'] = diagnostics['context_access']['by_tool'].get('read_tool_result', 0)
    breakdown['execution_records']['local_context_read_errors'] = sum(
        bool(r['error_code']) for r in diagnostics['context_access']['reads'] if r['tool'] == 'read_local_context')
    breakdown['execution_records']['tool_result_read_errors'] = sum(
        bool(r['error_code']) for r in diagnostics['context_access']['reads'] if r['tool'] == 'read_tool_result')
    retries = breakdown["http_retry_details"]["extra_attempts"]
    return {**breakdown, "trace_analysis": diagnostics,
            "basis": "observed_atomic_spans", "provisional": not trace.get("observations_complete", False),
            "tool_attempts": len(tools), "tool_successes": sum(s.get("status") == "ok" for s in tools),
            "tool_errors": sum(s.get("status") == "error" for s in tools),
            "tool_error_rate": sum(s.get("status") == "error" for s in tools) / len(tools) if tools else None,
            "unique_tool_queries": len(grouped), "duplicate_tool_attempts": sum(d["additional_attempts"] for d in duplicates),
            "duplicate_groups": duplicates, "llm_logical_calls": logical,
            "model_http_attempts": http, "model_http_retries": retries if retries is not None else max(0, http - logical) if isinstance(http, int) else None,
            "wall_duration_ms": (max(ends) - min(starts)) / 1e6 if starts and ends else None,
            "usage": usage, "usage_complete": usage_complete,
            "observed_failures": [{"span_id": s["span_id"], "name": s["name"], "evidence": {"span_id": s["span_id"], "path": ["error"], "value": s.get("error")}}
                                  for s in spans if s.get("kind") == "node" and s.get("status") == "error"],
            "cost": None, "cost_status": "unknown_without_provider_pricing"}
