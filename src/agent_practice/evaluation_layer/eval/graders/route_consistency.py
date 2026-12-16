"""独立核对明确单一路线的总量声明；不猜选路、不把工具估算当实测真值。"""

import re
from decimal import Decimal, InvalidOperation

from .evidence import terminal_replies


def _number(value):
    try:
        result = Decimal(str(value))
        return result if result.is_finite() and result >= 0 else None
    except (InvalidOperation, ValueError):
        return None


def check_route_totals(trace):
    """仅在成功路径构成无分叉、无环的唯一链时，对显式总距离/总耗时作单位核对。"""
    result = {"protocol": "route_total_consistency_v1", "status": "not_applicable", "checks": [], "findings": [],
              "scope": "observed_route_estimates_and_explicit_answer_totals", "factual_accuracy": "not_evaluated"}
    replies = terminal_replies(trace)
    if not replies:
        return {**result, "reason": "no_final_answer"}
    edges, modes = {}, set()
    for span in trace.get("spans", []):
        if not span.get("metadata", {}).get("evaluation_mcp_attempt") or span.get("status") != "ok":
            continue
        name = span.get("name", "")
        mode = next((m for m in ("driving", "walking") if "direction_" + m in name), None)
        if mode is None:
            continue
        out, args = span.get("output") or {}, span.get("input") or {}
        data = out.get("data") if isinstance(out, dict) else None
        if not isinstance(data, dict) or out.get("error_code") is not None:
            continue
        paths = data.get("paths")
        if not isinstance(paths, list) or len(paths) != 1:
            return {**result, "status": "unscorable", "reason": "route_alternatives_require_explicit_selection"}
        origin, destination = args.get("origin"), args.get("destination")
        if not isinstance(origin, str) or not isinstance(destination, str):
            return {**result, "status": "unscorable", "reason": "missing_observed_endpoints"}
        if any(data.get(k) not in (None, args[k]) for k in ("origin", "destination")):
            return {**result, "status": "unscorable", "reason": "returned_endpoints_conflict"}
        distance, duration = (_number(paths[0].get(k)) for k in ("distance", "duration"))
        if distance is None or duration is None:
            return {**result, "status": "unscorable", "reason": "missing_numeric_route_totals"}
        identity = (mode, origin, destination)
        edge = {"origin": origin, "destination": destination, "distance": distance, "duration": duration,
                "span_id": span["span_id"]}
        if identity in edges and any(edges[identity][k] != edge[k] for k in ("distance", "duration")):
            return {**result, "status": "unscorable", "reason": "multiple_observations_require_selection"}
        edges[identity] = edge
        modes.add(mode)
    if not edges:
        return {**result, "reason": "no_supported_route_records"}
    if len(modes) != 1:
        return {**result, "status": "unscorable", "reason": "multiple_modes_require_explicit_selection"}
    routes = list(edges.values())
    destinations = {r["destination"] for r in routes}
    starts = [r for r in routes if r["origin"] not in destinations]
    if len(starts) != 1 or len({r["origin"] for r in routes}) != len(routes):
        return {**result, "status": "unscorable", "reason": "route_is_not_a_unique_chain"}
    chain, current = [], starts[0]
    while current and current not in chain:
        chain.append(current)
        current = next((r for r in routes if r["origin"] == current["destination"]), None)
    if current is not None or len(chain) != len(routes):
        return {**result, "status": "unscorable", "reason": "disconnected_or_cyclic_routes"}
    totals = {k: sum((r[k] for r in chain), Decimal(0)) for k in ("distance", "duration")}
    result["computed_totals"] = {"distance_meters": float(totals["distance"]), "duration_seconds": float(totals["duration"])}
    text = replies[-1]["content"]
    # 明确含停留的日程总时间不能与纯路线秒数直接比较。
    duration_scope = text.replace("不包含", "排除").replace("不包括", "排除").replace("不含", "排除")
    includes_stay = bool(re.search(r"(?:包括|包含|含)(?:用餐|停留|等待|游览|排队)", duration_scope))
    # 不解析范围、模糊文字或包含停留的日程时间；只检查显式路线总量声明。
    pattern = re.compile(r"总(?:预计|驾驶|行驶|路线|出行){0,2}(距离|里程|耗时|时长|时间)[^\d\n]{0,12}(\d+(?:\.\d+)?)\s*(公里|千米|米|分钟|小时|秒)")
    for match in pattern.finditer(text):
        label, value, unit = match.groups()
        metric = "distance" if label in {"距离", "里程"} else "duration"
        if metric == "duration" and includes_stay:
            continue
        units = {"公里": 1000, "千米": 1000, "米": 1} if metric == "distance" else {"小时": 3600, "分钟": 60, "秒": 1}
        if unit not in units:
            continue
        claim = Decimal(value) * units[unit]
        if unit == "小时" and re.match(r"\s*\d+\s*分钟", text[match.end():]):
            continue  # 复合时间尚未解析，不将其中小时部分错误判为完整总量。
        decimals = len(value.partition(".")[2])
        tolerance = Decimal("0.5") * (Decimal(10) ** -decimals) * units[unit]
        verdict = "pass" if abs(claim - totals[metric]) <= tolerance else "fail"
        evidence = [{"span_id": r["span_id"], "path": ["output", "data", "paths", 0, metric],
                     "value": next(s for s in trace["spans"] if s["span_id"] == r["span_id"])["output"]["data"]["paths"][0][metric]}
                    for r in chain]
        check = {"rule_id": "final_route_" + metric + "_consistency", "method": "deterministic", "verdict": verdict,
                 "claim": match.group(), "claimed_base_units": float(claim), "expected_base_units": float(totals[metric]),
                 "rounding_tolerance": float(tolerance), "evidence": evidence,
                 "reply_evidence": {"message_index": trace.get("messages", []).index(replies[-1]), "quote": match.group()},
                 "reason": "matches_observed_leg_sum" if verdict == "pass" else "explicit_total_disagrees_with_observed_leg_sum"}
        result["checks"].append(check)
        if verdict == "fail":
            result["findings"].append(check)
    result["status"] = "fail" if result["findings"] else "pass" if result["checks"] else "unscorable"
    if not result["checks"]:
        result["reason"] = "no_supported_explicit_total_claim"
    return result
