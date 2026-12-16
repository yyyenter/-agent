"""精准证据回读的离线回归：原值、完整对象组、续页和节点路由，不请求provider。"""

import asyncio
from copy import deepcopy
import json

import pytest
from pydantic import ValidationError

from agent_practice.work.PLAN_API import replan_node
from agent_practice.work.PLAN_API.PLAN_contrast import EvidenceReadRequest, ReplanModelDecision
from agent_practice.work.PLAN_API.evidence_catalog import build_evidence_catalog, read_evidence_page
from test_replan_evidence_recovery import sample_input
from test_travelbench_adapters import offline_only


def records():
    return [{"call_id": "places", "data": {"pois": [
        {"id": "a", "name": "甲", "location": "1,2"},
        {"id": "b", "name": "乙", "location": "3,4"}], "0": "数字字符串键"}},
        {"call_id": "other", "data": {"name": "不应返回"}}]


def test_object_selection_preserves_original_paths_ids_and_records():
    source = records()
    original = deepcopy(source)
    _, index = build_evidence_catalog(source)
    page = read_evidence_page(source, {"source_call_id": "places", "path": ["pois", 1]}, evidence_index=index)
    assert {e["value"] for e in page["entries"]} == {"b", "乙", "3,4"}
    assert page["total_groups"] == 1 and page["next_offset"] is None
    for entry in page["entries"]:
        fact = index[entry["evidence_id"]]
        assert fact.path == entry["path"] and fact.value == entry["value"]
    page["entries"][0]["path"].append("改动")
    assert source == original
    assert all("改动" not in fact.path for fact in index.values())


def test_same_source_continues_by_complete_object_groups():
    first = read_evidence_page(records(), {"source_call_id": "places", "path": ["pois"], "limit": 1})
    second = read_evidence_page(records(), {"source_call_id": "places", "path": ["pois"],
                                           "offset": first["next_offset"], "limit": 1})
    assert first["truncated"] and first["next_offset"] == 1
    assert not second["truncated"] and second["next_offset"] is None
    assert {e["path"][-1] for e in first["entries"]} == {"id", "name", "location"}
    assert not {e["evidence_id"] for e in first["entries"]} & {e["evidence_id"] for e in second["entries"]}


@pytest.mark.parametrize("query_data,code", [
    ({"source_call_id": "unknown"}, "unknown_evidence_source"),
    ({"source_call_id": "places", "path": ["pois", "0"]}, "invalid_evidence_path"),
    ({"source_call_id": "places", "path": [0]}, "invalid_evidence_path"),
    ({"source_call_id": "places", "path": ["pois", -1]}, "invalid_evidence_path"),
    ({"source_call_id": "places", "offset": 100}, "evidence_offset_out_of_range"),
])
def test_bad_source_path_and_offset_are_explicit(query_data, code):
    page = read_evidence_page(records(), query_data)
    assert page["error_code"] == code and page["entries"] == []


@pytest.mark.parametrize("extra", [{"offset": -1}, {"limit": 0}, {"limit": 21},
                                  {"path": [True]}, {"path": [0.5]}, {"offset": "1"}])
def test_read_contract_rejects_ambiguous_or_unbounded_parameters(extra):
    with pytest.raises(ValidationError):
        EvidenceReadRequest(source_call_id="places", **extra)


def test_numeric_dictionary_key_is_distinct_from_array_index():
    page = read_evidence_page(records(), {"source_call_id": "places", "path": ["0"]})
    assert page["entries"][0]["value"] == "数字字符串键"


def test_failed_and_excerpt_sources_cannot_become_referenceable_facts():
    source = [{"call_id": "failed", "error_code": "timeout", "data": {"name": "无效"}},
              {"call_id": "excerpt", "data": {"truncated": True, "excerpts": [{"value": "片段"}]}}]
    assert read_evidence_page(source, {"source_call_id": "failed"})["error_code"] == "evidence_source_unavailable"
    assert read_evidence_page(source, {"source_call_id": "excerpt"})["error_code"] == "no_referenceable_fields"


def test_character_budget_keeps_complete_groups_and_reaches_all_pages():
    source = [{"call_id": "large", "data": {"pois": [{"name": str(i), "location": "1,2"} for i in range(12)]}}]
    offset, names = 0, []
    while True:
        page = read_evidence_page(source, {"source_call_id": "large", "path": ["pois"],
                                          "offset": offset, "limit": 20}, max_chars=1000)
        assert len(json.dumps(page, ensure_ascii=False)) <= 1000 and page["entries"]
        names.extend(e["value"] for e in page["entries"] if e["path"][-1] == "name")
        if page["next_offset"] is None:
            break
        assert page["next_offset"] > offset
        offset = page["next_offset"]
    assert names == [str(i) for i in range(12)]


def test_oversize_group_requires_narrow_path_without_silent_loss():
    source = [{"call_id": "big", "data": {"name": "可读", "body": "长" * 2000}}]
    page = read_evidence_page(source, {"source_call_id": "big"}, max_chars=800)
    assert page["error_code"] == "evidence_group_too_large" and page["entries"] == []
    assert ["name"] in page["narrow_paths"] and page["truncated"]
    narrow = read_evidence_page(source, {"source_call_id": "big", "path": ["name"]}, max_chars=800)
    assert narrow["entries"][0]["value"] == "可读"


def test_node_can_read_same_source_two_pages_and_select_prior_page_ids(monkeypatch):
    inputs = sample_input()
    inputs.attempt.result_data["tool_results"] = records()
    calls, chosen = [], []

    async def model(messages, output_type):
        sections = json.loads(messages[-1].content)["本次任务参考资料"]
        calls.append(sections)
        if len(calls) > 1:
            pages = sections["evidence_readback"]["pages"]
            assert len(pages) == 1
            chosen.extend(e["evidence_id"] for e in pages[0]["entries"])
        if len(calls) < 3:
            return ReplanModelDecision(verification="rejected", feedback="继续读已有证据", next_action="plan",
                evidence_requests=[{"source_call_id": "places", "path": ["pois"], "offset": len(calls) - 1, "limit": 1}])
        return ReplanModelDecision(verification="passed", feedback="两页证据齐全", next_action="compose",
                                   verified_evidence_ids=chosen)

    monkeypatch.setattr(replan_node, "call_structured_llm", model)
    output = asyncio.run(replan_node.areplan_node(inputs))
    assert len(calls) == 3 and output.attempt.verification == "passed"
    assert len(output.attempt.verified_facts) == 6 and output.remaining_plan == []
    assert output.attempt.result_data == inputs.attempt.result_data


def test_node_identical_page_with_changed_limit_stops_as_no_progress(monkeypatch):
    calls = []

    async def model(messages, output_type):
        calls.append(messages)
        return ReplanModelDecision(verification="rejected", feedback="重复读取", next_action="plan",
            evidence_requests=[{"source_call_id": "geo", "path": ["results"], "limit": len(calls)}])

    monkeypatch.setattr(replan_node, "call_structured_llm", model)
    output = asyncio.run(replan_node.areplan_node(sample_input()))
    assert len(calls) == 2 and output.next_action == "compose"
    assert output.attempt.verification_errors[-1]["code"] == "evidence_readback_no_progress"


def test_node_can_repair_unknown_source_and_invalid_path_without_external_queries(monkeypatch):
    inputs = sample_input()
    calls = []
    queries = [{"source_call_id": "unknown"}, {"source_call_id": "geo", "path": ["missing"]},
               {"source_call_id": "geo", "path": ["results", 0]}]

    async def model(messages, output_type):
        sections = json.loads(messages[-1].content)["本次任务参考资料"]
        calls.append(sections)
        if len(calls) == 2:
            assert sections["evidence_readback"]["pages"][0]["error_code"] == "unknown_evidence_source"
        if len(calls) == 3:
            assert sections["evidence_readback"]["pages"][0]["error_code"] == "invalid_evidence_path"
        if len(calls) <= len(queries):
            return ReplanModelDecision(verification="rejected", feedback="修正读取位置", next_action="plan",
                                       evidence_requests=[queries[len(calls) - 1]])
        page = sections["evidence_readback"]["pages"][0]
        return ReplanModelDecision(verification="passed", feedback="已核对", next_action="compose",
            verified_evidence_ids=[e["evidence_id"] for e in page["entries"]])

    monkeypatch.setattr(replan_node, "call_structured_llm", model)
    output = asyncio.run(replan_node.areplan_node(inputs))
    assert len(calls) == 4 and output.attempt.verification == "passed"
    assert output.attempt.result_data == inputs.attempt.result_data


def test_conflicting_records_for_one_call_are_rejected():
    with pytest.raises(ValueError, match="不同原始结果"):
        read_evidence_page([{"call_id": "same", "data": {"v": 1}},
                            {"call_id": "same", "data": {"v": 2}}], {"source_call_id": "same"})
