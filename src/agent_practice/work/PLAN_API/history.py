"""PLAN和EXEC共用的历史产物选择规则，不读取模型或外部状态。"""


def available_history(history):
    """每个任务只检查最新尝试；后续失败/待核验不能复活更早的通过记录。

    这是程序层可用性检查。是否仍满足当前用户需求，由PLAN判断；不适用时须安排重做。
    """
    latest = {attempt.task_id: attempt for attempt in history}
    return {task_id: attempt for task_id, attempt in latest.items()
            if attempt.execution_status in {"ok", "partial"} and attempt.verification == "passed"}
