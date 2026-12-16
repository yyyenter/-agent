"""PLAN 从当前需求和已核验资料生成待执行任务，或返回一个追问。"""

from pydantic import ValidationError

from agent_practice.work.api import call_structured_llm
from agent_practice.work.context import build_context, tool_results_for_model
from agent_practice.work.execution_context import current_execution

from .PLAN_contrast import PlanInput, PlanOutput
from .history import available_history


async def aplan_node(inputs: PlanInput) -> PlanOutput:
    """组装规划上下文，以 PlanOutput 约束模型的返回。"""
    sections: dict[str, object] = {}
    requirements = inputs.requirements.model_dump(mode="json", exclude_none=True)
    if requirements:
        sections["requirements"] = requirements
    if inputs.remaining_plan:
        sections["remaining_plan"] = [
            task.model_dump(mode="json") for task in inputs.remaining_plan
        ]
    verified_history = []
    eligible = available_history(inputs.history)
    for attempt in eligible.values():
        view = tool_results_for_model(attempt.result_data, focus=inputs.request.text) or {}
        records = view.get("tool_results")
        if not isinstance(records, list):
            records = []
        successful = [
            record for record in records
            if isinstance(record, dict) and "call_id" in record and record.get("error_code") is None
        ]
        if successful:
            verified_history.append({"task_id": attempt.task_id, "tool_results": successful})
        elif attempt.evidence:
            verified_history.append(attempt.model_dump(mode="json", include={"task_id", "evidence"}))
    if verified_history:
        sections["history"] = verified_history
    sections["available_history_task_ids"] = list(eligible)
    context = current_execution()
    if context:
        sections["unverified_queries"] = tool_results_for_model(
            {"tool_results": list(context.records.values())}, focus=inputs.request.text)
        sections["execution_budget"] = context.snapshot()
    for correction in range(2):
        messages = build_context(instruction=inputs.system_prompt, user_request=inputs.request.text, sections=sections)
        try:
            return await call_structured_llm(messages, PlanOutput,
                                             validation_context={"available_history_task_ids": list(eligible)})
        except ValidationError as exc:
            # 只纠正结构/业务契约错误一次，不重试网络错误，不擅自替换任务依赖。
            context = current_execution()
            if correction or (context and context.stop_reason):
                raise
            errors = exc.errors(include_url=False, include_context=False)
            sections["plan_correction"] = {
                "errors": [{"loc": list(error["loc"]), "message": error["msg"]} for error in errors],
                "invalid_output": errors[0].get("input") if errors else None,
                "instruction": "修正上述输出后重新返回完整PlanOutput。depends_on只能逐字引用前置任务task_id或available_history_task_ids，不能填写地点名称、产物描述或自行编造的ID。保持用户目标与必要任务，不通过删除路线任务规避依赖校验。",
            }
