"""REPLAN 选择可溯源事实；无效引用最多纠正一次，再保留有效成果收尾。"""

from pydantic import ValidationError
from openai import APIError

from agent_practice.contracts.errors import ModelQuotaExceededError
from agent_practice.work.api import call_structured_llm
from agent_practice.work.config import CONTEXT_CHARS
from agent_practice.work.context import build_context, redacted_arguments
from agent_practice.work.execution_context import RequestLimitReached, current_execution
from .PLAN_contrast import REPLANINPUT, REPLANOUTPUT, ReplanModelDecision
from .evidence_catalog import build_evidence_catalog, read_evidence_page, resolve_evidence_ids, route_mappings


def validate_verified_facts(facts, records):
    """逐字段核对原值，拒绝失败查询、未知调用、错误路径及截断占位符。"""
    index = {record["call_id"]: record for record in records}
    for fact in facts:
        record = index.get(fact.source_call_id)
        if record is None or record.get("error_code") is not None:
            raise ValueError("核验事实必须引用成功的真实工具调用")
        value = record.get("data")
        for key in fact.path:
            if isinstance(value, dict) and isinstance(key, str) and key in value:
                value = value[key]
            elif isinstance(value, list) and type(key) is int and 0 <= key < len(value):
                value = value[key]
            else:
                raise ValueError("核验事实字段路径不存在")
        if value in ("[truncated]", "[unsupported]") or type(value) is not type(fact.value) or value != fact.value:
            raise ValueError("核验事实与工具字段原值不符")
    return facts


def _can_correct(inputs):
    """只在请求未停止且为COMPOSE保留调用与HTTP配额时允许一次纠正。"""
    context = current_execution()
    return not inputs.stop_reason and (context is None or (
        not context.stop_reason and (context.remaining_seconds is None or context.remaining_seconds > 0)
        and (not context.model_limit or context.model_calls < context.model_limit - 1)
        and (not context.http_limit or context.http_attempts < context.http_limit - 1)))


def _rejected_output(inputs, facts, issues):
    """纠正失败时拒绝整项核验，保留真实成果、原计划与问题详情，转安全汇总。"""
    attempt = inputs.attempt.model_copy(update={"verification": "rejected", "verified_facts": facts,
        "feedback": "本次核验未完成；已保留有效事实，剩余要求尚待核实。", "verification_errors": issues})
    return REPLANOUTPUT(attempt=attempt, next_action="compose", remaining_plan=inputs.remaining_plan)


async def areplan_node(inputs: REPLANINPUT) -> REPLANOUTPUT:
    """用本次尝试的证据核验当前任务，再按核验结论更新剩余计划。

    节点通过 attempt.task_id 从剩余计划找到当前任务。发送给模型的
    计划中，当前任务保留验收条件，其他任务提供目标和依赖，供路由判断。
    节点把核验意见写回原尝试，并在通过时移除当前任务。
    """

    attempt = inputs.attempt
    remaining_plan = inputs.remaining_plan
    tasks_id = {task.task_id: task for task in remaining_plan}
    current_task = tasks_id[attempt.task_id]

    # 当前任务的目标和验收条件决定从长工具结果中选取哪些证据。
    focus = "\n".join([current_task.goal, *current_task.acceptance_criteria])
    records = [record for item in [*(inputs.history or []), attempt]
               for record in (item.result_data or {}).get("tool_results", [])]
    historical_ids = {r.get("call_id") for item in inputs.history or [] for r in (item.result_data or {}).get("tool_results", [])}
    current_ids = (attempt.result_data or {}).get("current_call_ids", [r["call_id"] for r in records if r.get("call_id") not in historical_ids])
    dependency_ids = {fact.source_call_id for item in inputs.history or [] if item.task_id in current_task.depends_on for fact in item.verified_facts}
    # 旧依赖记录没有verified_facts时仍按任务来源取证，不把未展示等同于不存在。
    if not dependency_ids:
        dependency_ids = {r["call_id"] for item in inputs.history or [] if item.task_id in current_task.depends_on
                          for r in (item.result_data or {}).get("tool_results", [])}
    catalog, evidence_index = build_evidence_catalog(records, focus=focus, preferred_call_ids={*current_ids, *dependency_ids})
    relevant_ids = {*current_ids, *dependency_ids}
    if not relevant_ids:
        relevant_ids = {r["call_id"] for r in (attempt.result_data or {}).get("tool_results", [])}
    relevant_records = [r for r in {r["call_id"]: r for r in records}.values() if r["call_id"] in relevant_ids]
    catalog["sources"] = [{key: value for key, value in source.items() if key != "arguments"} for source in catalog["sources"]]
    attempt_view = {
        "attempt_id": attempt.attempt_id,
        "task_id": attempt.task_id,
        "execution_status": attempt.execution_status,
        "error_code": attempt.error_code,
        "result_data": {"summary": (attempt.result_data or {}).get("summary"),
                        "tool_results": [{"call_id": r["call_id"], "tool": r.get("tool"),
                            "arguments": redacted_arguments(r.get("arguments", {})), "data_ref": r["call_id"],
                            "error_code": r.get("error_code"), "observed_at": r.get("observed_at")}
                            for r in relevant_records], "unselected_records_available_for_readback": len({r["call_id"] for r in records} - relevant_ids)},
    }
    # 新记录的工具视图已含来源和时间。旧记录仍可从 evidence 读取证据。
    if not (attempt.result_data or {}).get("tool_results") and attempt.evidence:
        attempt_view["evidence"] = [
            {**evidence.model_dump(mode="json", exclude={"content"}), "content": evidence.content[:CONTEXT_CHARS]}
            for evidence in attempt.evidence
        ]
    latest_history = {item.task_id: item for item in inputs.history or []}
    sections = {
        "attempt": attempt_view,
        "remaining_plan": [
            task.model_dump(mode="json", exclude=None if task is current_task else {"acceptance_criteria"})
            for task in remaining_plan
        ],
        "history": [
            {**item.model_dump(mode="json", include={"task_id", "execution_status", "verification", "error_code"}),
             "feedback": item.feedback[:600]}
            for item in latest_history.values()
        ],
        "routing_state": {
            "current_task_id": attempt.task_id,
            "pending_task_ids_if_passed": [task.task_id for task in remaining_plan if task.task_id != attempt.task_id],
            "pending_task_ids_if_rejected": [task.task_id for task in remaining_plan],
        },
        "candidate_question": inputs.candidate_question.model_dump(mode="json") if inputs.candidate_question else None,
        "stop_reason": inputs.stop_reason,
        "evidence_catalog": catalog,
        "route_mappings": route_mappings(relevant_records),
    }
    retained, issues = {}, []
    decision, facts = None, []
    correction, read_pages = 0, set()
    for _ in range(6):
        messages = build_context(instruction=inputs.system_prompt, user_request=inputs.user_request, sections=sections)
        try:
            decision = await call_structured_llm(messages, ReplanModelDecision)
            if decision.evidence_requests:
                # limit变化不能冒充新页；不同路径或offset才代表新的读取位置。
                requested = {(q.source_call_id, tuple(q.path), q.offset): q for q in decision.evidence_requests}
                unread = {key: query for key, query in requested.items() if key not in read_pages}
                if not unread or not _can_correct(inputs):
                    issues.append({"code": "evidence_readback_no_progress",
                                   "source_call_ids": list(dict.fromkeys(q.source_call_id for q in requested.values()))})
                    return _rejected_output(inputs, list(retained.values()), issues)
                read_pages.update(unread)
                sections["evidence_readback"] = {"pages": [
                    read_evidence_page(records, query, evidence_index=evidence_index)
                    for query in unread.values()]}
                sections["readback_instruction"] = "已有查询的内部回读，没有请求MCP。按pages的next_offset续读；超大组按narrow_paths缩小path。只保留最近批次页面，所需证据ID仍可用于最终核验。读取错误不等于事实不存在。"
                continue
            facts, failures = resolve_evidence_ids(decision.verified_evidence_ids, evidence_index)
            validate_verified_facts(facts, records)
            for fact in facts:
                retained[(fact.source_call_id, tuple(fact.path))] = fact
            if decision.verification == "passed" and attempt.execution_status == "failed":
                failures.append({"code": "failed_attempt_cannot_pass"})
            if decision.next_action == "ask_user" and inputs.candidate_question is None:
                failures.append({"code": "missing_candidate_question"})
            if decision.next_action == "plan" and decision.requirements is None:
                failures.append({"code": "missing_replan_requirements"})
            if decision.next_action != "plan" and decision.requirements is not None:
                failures.append({"code": "unexpected_replan_requirements"})
            updated_remaining_plan = [task for task in remaining_plan
                                      if decision.verification != "passed" or task.task_id != attempt.task_id]
            if not inputs.stop_reason and decision.next_action == "execute" and not updated_remaining_plan:
                failures.append({"code": "execute_without_pending_tasks", "pending_task_ids": [],
                                 "instruction": "当前任务通过后已无待办。用户目标仍有缺口则plan并说明最小补规划范围；成果足够才compose。"})
        except RequestLimitReached:
            issues.append({"code": "verification_budget_exhausted", "round": correction})
            return _rejected_output(inputs, list(retained.values()), issues)
        except (APIError, ModelQuotaExceededError, TimeoutError) as exc:
            issues.append({"code": "verification_model_unavailable", "error_type": type(exc).__name__, "round": correction})
            return _rejected_output(inputs, list(retained.values()), issues)
        except (ValidationError, ValueError) as exc:
            failures = [{"code": "invalid_model_decision", "error_type": type(exc).__name__}]
        if not failures:
            break
        issues.extend({**failure, "round": correction, "recovered": False} for failure in failures)
        if correction or not _can_correct(inputs):
            return _rejected_output(inputs, list(retained.values()), issues)
        sections["verification_correction"] = {"errors": failures,
            "valid_evidence_ids": [entry["evidence_id"] for entry in catalog["entries"]],
            "instruction": "针对errors纠正证据引用或路由。仅使用目录ID；按routing_state中核验后的待办选择下一步，空待办不可execute。用户目标未满足时plan并填写requirements，足以交付才compose。有效资料仍然保留。"}
        correction += 1
    else:
        return _rejected_output(inputs, list(retained.values()), [*issues, {"code": "evidence_readback_round_exhausted"}])
    verification = decision.verification
    stopping = bool(inputs.stop_reason)
    return REPLANOUTPUT(
        attempt=attempt.model_copy(update={"verification": verification, "feedback": decision.feedback,
                                          "verified_facts": facts, "verification_errors": [dict(issue, recovered=True) for issue in issues]}),
        next_action="compose" if stopping else decision.next_action,
        remaining_plan=updated_remaining_plan,
        requirements=None if stopping else decision.requirements,
        question=inputs.candidate_question if not stopping and decision.next_action == "ask_user" else None,
    )
