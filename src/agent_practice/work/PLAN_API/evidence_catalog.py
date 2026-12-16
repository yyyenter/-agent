"""从成功工具返回建立有限的原值目录，模型不再手写引用路径或事实值。

依赖：原始工具记录、VerifiedFact。产出：可见证据ID目录与程序持有的真实字段映射。
下游：REPLAN选择及纠正；不修改原始数据，历史VerifiedFact仍使用原契约读取。
"""

from copy import deepcopy
import hashlib
import json
import math
import re

from .PLAN_contrast import EvidenceReadRequest, VerifiedFact
from agent_practice.work.context import redacted_arguments


def build_evidence_catalog(records, *, focus="", max_entries=None, max_chars=20000, preferred_call_ids=()):
    """建立全量字段索引，按任务优先选择完整对象组；未展示字段可按调用ID回读。"""
    if max_entries is not None and max_entries < 1 or max_chars < 1:
        raise ValueError("证据目录预算必须为正数")
    terms = set(re.findall(r"[a-z0-9_]{2,}", focus.casefold()))
    for phrase in re.findall(r"[\u4e00-\u9fff]+", focus):
        terms.update(phrase[i:i + 2] for i in range(len(phrase) - 1))
    preferred = {"name", "id", "address", "district", "adcode", "city", "province", "location", "price", "distance", "duration", "opening_hours"}

    def leaves(value, path=()):
        """保留JSON对象键及整数数组下标，不猜测字符串数字代表哪种容器。"""
        if isinstance(value, dict):
            for key, child in value.items():
                yield from leaves(child, (*path, key))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                yield from leaves(child, (*path, index))
        elif value is not None and (type(value) in {bool, int} or type(value) is float and math.isfinite(value)
                                   or isinstance(value, str) and value and value not in {"[truncated]", "[unsupported]"}):
            yield path, value

    def rank(item):
        """按任务词及常用事实字段排序；同分时保持原始遍历次序。"""
        path, value = item
        text = (str(path) + " " + str(value)).casefold()
        return sum(term in text for term in terms), bool(path and path[-1] in preferred)

    unique = {}
    for record in records:
        identity = record.get("call_id")
        data = record.get("data")
        if isinstance(data, dict) and data.get("truncated") is True and "excerpts" in data:
            continue
        if identity and record.get("error_code") is None and record.get("data") is not None:
            if identity in unique and unique[identity]["data"] != record["data"]:
                raise ValueError("同一工具调用ID关联了不同原始结果")
            unique[identity] = record
    groups, index = [], {}
    preferred_call_ids = set(preferred_call_ids)
    for record in unique.values():
        objects = {}
        for path, value in leaves(record["data"]):
            identity = "ev_" + hashlib.sha256(json.dumps([record["call_id"], path, value], ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:20]
            entry = {"evidence_id": identity, "source_call_id": record["call_id"], "path": list(path), "value": value}
            index[identity] = VerifiedFact(source_call_id=record["call_id"], path=list(path), value=deepcopy(value))
            objects.setdefault(path[:-1], []).append(entry)
        for path, entries in objects.items():
            score = max((rank((entry["path"], entry["value"])) for entry in entries), default=(0, False))
            core = any(entry["path"][-1:] in (["location"], ["distance"], ["duration"]) for entry in entries)
            groups.append((record["call_id"] in preferred_call_ids, core, -len(path), score, entries))
    groups.sort(key=lambda item: item[:-1], reverse=True)
    visible, used, visible_groups = [], 2, []
    for *_, entries in groups:
        # 默认整组选择，POI的名称/位置和路线的距离/耗时不能互相挤掉。
        chosen = entries if max_entries is None else entries[:max(0, max_entries - len(visible))]
        size = len(json.dumps(chosen, ensure_ascii=False)) + 2
        if chosen and used + size <= max_chars:
            visible.extend(chosen)
            visible_groups.append({"source_call_id": chosen[0]["source_call_id"], "path": chosen[0]["path"][:-1], "fields": len(chosen)})
            used += size
    sources = [{"source_call_id": record["call_id"], "tool": record.get("tool"),
                "arguments": redacted_arguments(record.get("arguments", {})),
                "arguments_role": "request_parameters_not_external_facts"} for record in unique.values()]
    return {"entries": visible, "groups": visible_groups, "sources": sources,
            "scope": "complete_scalar_index_with_grouped_projection", "available_fields": len(index),
            "omitted_fields": len(index) - len(visible),
            "readback": "evidence_requests填写source_call_id、path、offset、limit；按完整字段组分页，先读已有资料再考虑外部查询"}, index


def read_evidence_page(records, request, *, evidence_index=None, max_chars=8000):
    """按对象子树返回完整字段组，沿用全量索引的ID；超大组明确要求缩小路径。

    offset/limit以同一父路径下的标量字段组为单位，不截断事实原值，不调用外部工具。
    """
    query = EvidenceReadRequest.model_validate(request)
    if max_chars < 1:
        raise ValueError("证据回读预算必须为正数")
    page = {**query.model_dump(mode="json"), "entries": [], "groups": [],
            "total_groups": 0, "truncated": False, "next_offset": None}
    matching = [r for r in records if r.get("call_id") == query.source_call_id]
    if not matching:
        return {**page, "error_code": "unknown_evidence_source"}
    if any(r.get("data") != matching[0].get("data") for r in matching):
        raise ValueError("同一工具调用ID关联了不同原始结果")
    record = matching[-1]
    if record.get("error_code") is not None or record.get("data") is None:
        return {**page, "error_code": "evidence_source_unavailable"}
    value = record["data"]
    for key in query.path:
        if isinstance(value, dict) and type(key) is str and key in value:
            value = value[key]
        elif isinstance(value, list) and type(key) is int and 0 <= key < len(value):
            value = value[key]
        else:
            return {**page, "error_code": "invalid_evidence_path"}
    if evidence_index is None:
        _, evidence_index = build_evidence_catalog(matching)
    groups = {}
    for identity, fact in evidence_index.items():
        if fact.source_call_id != query.source_call_id or fact.path[:len(query.path)] != query.path:
            continue
        groups.setdefault(tuple(fact.path[:-1]), []).append({"evidence_id": identity,
            "source_call_id": fact.source_call_id, "path": list(fact.path), "value": deepcopy(fact.value)})
    groups = list(groups.items())
    page["total_groups"] = len(groups)
    if query.offset > len(groups):
        return {**page, "error_code": "evidence_offset_out_of_range"}
    if not groups:
        return {**page, "error_code": "no_referenceable_fields"}
    for position in range(query.offset, min(len(groups), query.offset + query.limit)):
        path, entries = groups[position]
        candidate = {**page, "entries": [*page["entries"], *entries],
            "groups": [*page["groups"], {"path": list(path), "fields": len(entries)}],
            "truncated": position + 1 < len(groups),
            "next_offset": position + 1 if position + 1 < len(groups) else None}
        if len(json.dumps(candidate, ensure_ascii=False)) > max_chars:
            if page["entries"]:
                break
            # 返回可继续定位的字段路径，而不是把巨大的对象静默丢掉。
            page.update(error_code="evidence_group_too_large", truncated=True, next_offset=query.offset,
                        narrow_paths=[], instruction="缩小path到所需子字段；原值未截断，未展示不代表不存在。")
            for entry in entries:
                paths = [*page["narrow_paths"], entry["path"]]
                if len(json.dumps({**page, "narrow_paths": paths}, ensure_ascii=False)) > max_chars:
                    break
                page["narrow_paths"] = paths
            return page
        page = candidate
    return page


def route_mappings(records):
    """按高德请求顺序和1起始编号还原路段；距离米、耗时秒，输入坐标仅为请求参数。

    依赖：原始arguments及返回data。产出：可追溯的路线关联，不自行推算缺失耗时。
    下游：REPLAN/COMPOSE；type=0的直线距离及duration=0不能当实际行程。
    """
    mappings = []
    for record in records:
        if record.get("error_code") is not None:
            continue
        args, data = record.get("arguments", {}), record.get("data")
        if not isinstance(args, dict) or not isinstance(data, dict):
            continue
        tool = str(record.get("tool", ""))
        if "maps_distance" in tool:
            origins = args.get("origins", "")
            origins = origins.split("|") if isinstance(origins, str) else origins
            mode = {"0": "straight_line", "1": "driving", "3": "walking"}.get(str(args.get("type", "1")), "unknown")
            rows, prefix = data.get("results", []), ["results"]
        elif "maps_direction" in tool:
            origins = [args.get("origin")]
            mode = "transit" if "transit" in tool else "walking" if "walking" in tool else "bicycling" if "bicycling" in tool else "driving"
            prefix = ["transits"] if "transits" in data else ["paths"]
            rows = data.get(prefix[0], [])
        else:
            continue
        for position, row in enumerate(rows if isinstance(rows, list) else []):
            if not isinstance(row, dict):
                continue
            try:
                origin_number = int(row.get("origin_id", None if "maps_distance" in tool else "1"))
                dest_number = int(row.get("dest_id", None if "maps_distance" in tool else "1"))
                valid = (isinstance(origins, list) and 1 <= origin_number <= len(origins) and dest_number == 1
                         and isinstance(origins[origin_number - 1], str) and bool(origins[origin_number - 1])
                         and isinstance(args.get("destination"), str) and bool(args["destination"]))
            except (ValueError, TypeError):
                valid = False
            item = {"source_call_id": record["call_id"], "source_path": [*prefix, position], "mode": mode,
                    "mapping_status": "mapped" if valid else "unresolved_id",
                    "origin": origins[origin_number - 1] if valid else None,
                    "destination": args.get("destination") if valid else None,
                    "endpoint_basis": "observed_request_parameters", "distance_meters": row.get("distance"),
                    "duration_seconds": row.get("duration"), "duration_usable": mode not in {"straight_line", "unknown"} and row.get("duration") is not None,
                    "returned_origin": data.get("origin"), "returned_destination": data.get("destination")}
            mappings.append(item)
    return mappings


def resolve_evidence_ids(identities, index):
    """逐项还原有效事实并返回未知ID，不让单个无效选择抹掉其他成果。"""
    facts, errors, seen = [], [], set()
    for identity in identities:
        if identity not in index:
            errors.append({"code": "unknown_evidence_id", "evidence_id": identity})
        elif identity not in seen:
            seen.add(identity)
            facts.append(index[identity].model_copy(deep=True))
    return facts, errors
