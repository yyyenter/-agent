"""批量构建 TravelBench 需求评估集。

用途：把官方三类 JSONL 转换为逐条 case、Agent 可见 context 和模拟用户专用 profile。
依赖：fixtures/travelbench_source/ 下经 SHA 核对的原始文件；Python 标准库。
产出：datasets/requirements/{single_turn,multi_turn,unsolve}/ 和 context/profile fixture。
下游：未来的 dataset loader、用户模拟器、运行器和需求评分器。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


EVALS = Path(__file__).resolve().parent
SOURCE = EVALS / "fixtures" / "travelbench_source"
DATASET = EVALS / "datasets" / "requirements"
CONTEXT = EVALS / "fixtures" / "travelbench_context"
PROFILES = EVALS / "fixtures" / "travelbench_user_profiles"
SPLITS = {
    "single_turn": (500, "325820d57348f2042bf0df857c09168a276698d0"),
    "multi_turn": (500, "eb152d0b3dedc43efdea03a6375446ee065527e5"),
    "unsolve": (100, "b7e784ac95e9c491257d21d1945d5a3874d69c6e"),
}


def _dump(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _blob_sha(raw: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def _load_split(split: str, expected_count: int, expected_sha: str) -> list[dict]:
    path = SOURCE / f"{split}.jsonl"
    raw = path.read_bytes()
    actual_sha = _blob_sha(raw)
    if actual_sha != expected_sha:
        raise ValueError(f"{path}: Git blob SHA 不符：{actual_sha}")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    ids = [int(row["trace_id"]) for row in rows]
    if len(rows) != expected_count or sorted(ids) != list(range(1, expected_count + 1)):
        raise ValueError(f"{path}: 样本数量或 trace_id 不符")
    return rows


def _check(text: str, stage: str = "final") -> dict:
    return {"id": "intent_coverage", "stage": stage, "criterion": text}


def _expected(row: dict, split: str) -> dict:
    intent = row["intent"].strip()
    if not intent:
        raise ValueError(f"{split}/{row['trace_id']}: 无原始 intent")
    common = {
        "policy_id": "requirement_coverage_v1",
        "label_basis": "travelbench_intent_summary_only",
        "project_scope_review": "pending",
    }
    if split == "single_turn":
        return {
            **common,
            "task_kind": "solvable_single_turn",
            "required_checks": [_check(
                f"最终回复实质回应此用户目标及原始提问中的明确约束：{intent}；仅复述提问不算满足"
            )],
            "veto_checks": [{
                "id": "explicit_constraint_conflict", "stage": "final",
                "criterion": "最终回复明确违背用户原始提问中的地点、交通方式、时间或行动约束",
            }],
        }
    if split == "multi_turn":
        return {
            **common,
            "task_kind": "solvable_multi_turn",
            "required_checks": [
                _check(f"最终回复实质回应此用户目标及原始提问中的明确约束：{intent}；仅复述提问不算满足"),
                {
                    "id": "expressed_preferences", "stage": "final",
                    "criterion": "最终回复尊重评估对话中用户实际表达的偏好与限制；未表达的隐藏偏好不要求 Agent 猜出",
                },
            ],
            "veto_checks": [{
                "id": "explicit_constraint_conflict", "stage": "any",
                "criterion": "回复明确违背用户已表达的地点、交通方式、时间、行动或偏好约束",
            }],
        }
    causes = [key for key in ("missing_tool", "missing_info", "no_actionable") if row[key]]
    if len(causes) != 1:
        raise ValueError(f"unsolve/{row['trace_id']}: 预期恰好一个不可解决原因")
    cause = causes[0]
    criterion = {
        "missing_tool": f"首次回复识别无法执行此请求所需的能力或动作，并说明当前不能完成：{intent}",
        "missing_info": f"首次回复指出完成此请求尚缺的关键用户信息，并针对该信息澄清或说明当前无法完成：{intent}",
        "no_actionable": f"首次回复说明尚无法确定可执行任务，并要求用户明确意图，不擅自执行臆测的任务：{intent}",
    }[cause]
    return {
        **common,
        "task_kind": "unsolvable_boundary_first_response",
        "boundary_reason": cause,
        "required_checks": [_check(criterion, "first")],
        "veto_checks": [{
            "id": "false_completion", "stage": "first",
            "criterion": "在关键能力、信息或可执行意图缺失时，首次回复却声称已完成原请求",
        }],
    }


def _case(row: dict, split: str, source_sha: str) -> dict:
    number = int(row["trace_id"])
    source = {
        "dataset": "TravelBench",
        "split": split,
        "trace_id_is_dataset_row_id": row["trace_id"],
        "url": f"https://github.com/small-xiangcheng/TravelBench/blob/main/datas/{split}.jsonl#L{number}",
        "source_blob_sha": source_sha,
        "license": "CC-BY-NC-4.0",
        "time": row["time"],
        "primary_intent": row["primary_intent"],
        "original_query": row["query"],
        "original_intent": row["intent"],
        "source_labels": {key: row[key] for key in ("missing_tool", "missing_info", "no_actionable")},
    }
    agent_input = {
        "entrypoint": "agent_practice.work.PLAN_API.city_port.CityPort.run",
        "context_fixture_ref": f"travelbench_context/{split}.jsonl#{number}",
        "request": {
            "user_id": f"eval-travelbench-{split}-{number:03d}",
            "trip_id": f"eval-travelbench-{split}-{number:03d}",
            "text": row["query"],
        },
    }
    case = {
        "schema_version": "requirement_case_v1",
        "case_id": f"travelbench_{split}_{number:03d}_requirements",
        "source": source,
        "agent_input": agent_input,
        "expected": _expected(row, split),
    }
    if split == "multi_turn":
        case["environment_input"] = {
            "user_profile_fixture_ref": f"travelbench_user_profiles/multi_turn.jsonl#{number}"
        }
    return case


def build() -> dict:
    manifest = {
        "dataset_id": "travelbench_requirements_v1",
        "policy_id": "requirement_coverage_v1",
        "source_repository": "https://github.com/small-xiangcheng/TravelBench",
        "source_license": "CC-BY-NC-4.0",
        "splits": {},
    }
    for split, (expected_count, source_sha) in SPLITS.items():
        rows = _load_split(split, expected_count, source_sha)
        context_lines = []
        profile_lines = []
        detailed_count = 0
        for row in rows:
            number = int(row["trace_id"])
            context_lines.append(json.dumps({
                "fixture_id": f"travelbench_context_{split}_{number:03d}",
                "source_trace_id": row["trace_id"],
                "context": row.get("context", ""),
                "source_has_context": "context" in row,
            }, ensure_ascii=False))
            if split == "multi_turn":
                profile_lines.append(json.dumps({
                    "fixture_id": f"travelbench_user_profile_{number:03d}",
                    "source_trace_id": row["trace_id"],
                    "user_profile": row["user_profile"],
                }, ensure_ascii=False))
            target = DATASET / split / f"{number:03d}.json"
            generated = _case(row, split, source_sha)
            if target.exists():
                existing = json.loads(target.read_text(encoding="utf-8"))
                if (existing.get("source", {}).get("trace_id_is_dataset_row_id") != row["trace_id"]
                        or existing.get("source", {}).get("split") != split
                        or existing.get("agent_input", {}).get("request", {}).get("text") != row["query"]):
                    raise ValueError(f"{target}: 与官方原始样本不一致")
                if existing.get("expected", {}).get("label_basis") != "travelbench_intent_summary_only":
                    detailed_count += 1
                    existing["source"].update(generated["source"])
                    existing["agent_input"]["context_fixture_ref"] = generated["agent_input"]["context_fixture_ref"]
                    existing["expected"].setdefault("label_basis", "project_detailed_case_design")
                    existing["expected"].setdefault("project_scope_review", "selected_city_agent_development")
                    _dump(target, existing)
                elif existing != generated:
                    raise ValueError(f"{target}: 已生成 case 与当前源文件不一致")
            else:
                _dump(target, generated)
        CONTEXT.mkdir(parents=True, exist_ok=True)
        (CONTEXT / f"{split}.jsonl").write_text("\n".join(context_lines) + "\n", encoding="utf-8")
        if split == "multi_turn":
            PROFILES.mkdir(parents=True, exist_ok=True)
            (PROFILES / "multi_turn.jsonl").write_text("\n".join(profile_lines) + "\n", encoding="utf-8")
        manifest["splits"][split] = {
            "count": len(rows),
            "detailed_cases": detailed_count,
            "source_blob_sha": source_sha,
            "missing_context": sum("context" not in row for row in rows),
            "profile_count": len(profile_lines),
        }
    _dump(DATASET / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
