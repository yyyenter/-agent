"""从真实计划和核验记录形成交接清单，不调用模型，也不补造缺失事实。

依赖：已有节点状态。产出：完成任务、待核验条件、反馈、停止原因和保留资料。
下游：COMPOSE、硬停止恢复、评估检查点及最终报告。
"""


def _mapping(value):
    """兼容当前Pydantic契约与旧checkpoint字典。"""
    return value.model_dump(mode="json") if hasattr(value, "model_dump") else dict(value)


def completion_report(original_plan, remaining_plan, history, *, stop_reason=None, retained_results=()):
    """按剩余计划列出尚待整体核验的条件，保留最近反馈而非声称所有条件都没完成。"""
    history = [_mapping(item) for item in history]
    goals = {item["task_id"]: item["goal"] for item in map(_mapping, original_plan)}
    completed = {}
    for item in history:
        if item.get("verification") == "passed":
            completed[item["task_id"]] = {"task_id": item["task_id"], "goal": goals.get(item["task_id"], item["task_id"])}
    pending = []
    for task in map(_mapping, remaining_plan):
        latest = next((item for item in reversed(history) if item["task_id"] == task["task_id"]), {})
        pending.append({"task_id": task["task_id"], "goal": task["goal"],
                        "conditions_awaiting_verification": task.get("acceptance_criteria", []),
                        "latest_feedback": latest.get("feedback") or "尚未完成核验",
                        "execution_error": latest.get("error_code")})
    recorded = {record["call_id"] for item in history for record in (item.get("result_data") or {}).get("tool_results", [])}
    return {"stop_reason": stop_reason, "completed_tasks": list(completed.values()), "pending_tasks": pending,
            "unverified_tool_results": [record for record in retained_results if record["call_id"] not in recorded],
            "limitations": [] if original_plan or remaining_plan else ["计划尚未形成，具体任务缺口无法确定；原始需求保留在Trace中"]}


def missing_text(report):
    """把待核验任务及具体验收条件写成无需模型也能生成的用户可见缺口说明。"""
    lines = []
    if report.get("stop_reason"):
        lines.append("停止原因：" + report["stop_reason"])
    for task in report["pending_tasks"]:
        lines.append("尚未完成：" + task["goal"])
        lines.extend("- 仍待核验：" + condition for condition in task["conditions_awaiting_verification"])
        if task.get("latest_feedback"):
            lines.append("最近核验说明：" + task["latest_feedback"])
    lines.extend("记录限制：" + item for item in report.get("limitations", []))
    return "\n".join(lines)
