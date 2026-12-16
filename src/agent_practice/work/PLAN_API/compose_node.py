"""仅根据已核验资料，生成可交付的城市行程或明确的部分结果。"""

import json
from openai import APIError
from agent_practice.contracts.errors import ModelQuotaExceededError
from agent_practice.work.execution_context import RequestLimitReached

from agent_practice.work.api import call_structured_llm
from agent_practice.work.config import CONTEXT_CHARS
from agent_practice.work.context import build_context, tool_results_for_model

from .PLAN_contrast import ComposeInput, ComposeOutput
from .evidence_catalog import route_mappings


async def acompose_node(inputs: ComposeInput) -> ComposeOutput:
    """把通过核验的工具资料交给模型，避免失败记录成为行程事实。"""
    goals = {task.task_id: task.goal for task in inputs.original_plan}
    materials = []
    facts = []
    for attempt in inputs.history:
        facts.extend(fact.model_dump(mode="json") for fact in attempt.verified_facts)
        if attempt.execution_status not in {"ok", "partial"} or attempt.verification != "passed":
            continue
        view = tool_results_for_model(attempt.result_data, focus=inputs.request.text) or {}
        records = view.get("tool_results") if isinstance(view, dict) else None
        successful = [
            record for record in records
            if isinstance(record, dict) and record.get("error_code") is None
            and record.get("data") is not None
        ] if isinstance(records, list) else []
        if successful:
            materials.append({"task_id": attempt.task_id,
                              "goal": goals.get(attempt.task_id),
                              "tool_results": successful})
        elif attempt.evidence:
            materials.append({"task_id": attempt.task_id,
                              "goal": goals.get(attempt.task_id),
                              "evidence": [
                                  {**item.model_dump(mode="json", exclude={"content"}),
                                   "content": item.content[:CONTEXT_CHARS]}
                                  for item in attempt.evidence
                              ]})

    if any(issue.get("recovered") is not True for attempt in inputs.history for issue in attempt.verification_errors):
        missing = [task.goal for task in inputs.remaining_plan] or ["当前任务的核验尚未完成"]
        if facts:
            values = list(dict.fromkeys(str(fact["value"]) if isinstance(fact["value"], str)
                                       else json.dumps(fact["value"], ensure_ascii=False) for fact in facts))
            return ComposeOutput(status="partial", text="已取得的有来源资料：\n- " + "\n- ".join(values)
                + "\n本次资料核验未完成，暂时无法给出完整结论。未核实：" + "；".join(missing), unverified_items=missing)
        return ComposeOutput(status="failed", text="本次资料核验未完成，尚无足够的已核验事实，暂时无法给出可靠结论。")

    if not materials and not facts:
        return ComposeOutput(status="failed", text="没有可核验的旅游资料，暂时无法生成可靠行程。")

    messages = build_context(
        instruction=inputs.system_prompt,
        user_request=inputs.request.text,
        sections={
            "confirmed_preferences": inputs.confirmed_preferences,
            "verified_materials": materials,
            "verified_facts": facts,
            "route_mappings": route_mappings([r for item in inputs.history if item.verification == "passed"
                                               for r in (item.result_data or {}).get("tool_results", [])]),
            "remaining_tasks": [task.model_dump(mode="json") for task in inputs.remaining_plan],
        },
    )
    try:
        output = await call_structured_llm(messages, ComposeOutput)
    except (APIError, ModelQuotaExceededError, RequestLimitReached, TimeoutError) as exc:
        missing = [task.goal for task in inputs.remaining_plan] or ["最终回复尚未生成"]
        text = "模型服务未能完成汇总（" + type(exc).__name__ + "）。已保留核验记录。"
        if facts:
            text += "\n已核验资料：\n" + "\n".join(json.dumps(fact["value"], ensure_ascii=False) for fact in facts)
        return ComposeOutput(status="partial" if facts or materials else "failed", text=text,
                             unverified_items=missing)
    if inputs.remaining_plan and output.status == "completed":
        missing = [task.goal for task in inputs.remaining_plan]
        return ComposeOutput(
            status="partial",
            text=output.text + "\n未核实：" + "；".join(missing),
            unverified_items=missing,
        )
    return output
