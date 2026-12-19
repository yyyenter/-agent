"""城市业务节点与 LangGraph 状态之间的适配及路由。"""

import json
from typing import Literal
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph, END

from agent_practice.work.config import load_prompt
from agent_practice.work.execution_context import closing_model_calls, current_execution

from .PLAN_contrast import (
    CityState, ComposeInput, ExecuteInput, PlanInput, REPLANINPUT, Replan_requirements,
    TaskAttempt, UserQuestion,
)
from .Plan_node import aplan_node
from .Executor_node import aexecutor_node
from .replan_node import areplan_node
from .ask_user import AskUserInput, ask_user_node
from .compose_node import acompose_node
from .completion import completion_report, missing_text
from .history import available_history


def _confirmed_request_text(state: CityState) -> str:
    """仅为节点输入补充已确认回答，保留 state.request 中的用户原文。"""
    if not state.confirmed_preferences:
        return state.request.text
    return state.request.text + "\n已确认的信息：" + json.dumps(
        state.confirmed_preferences, ensure_ascii=False,
    )


async def plan_graph_node(state: CityState) -> dict:
    """保留规划职责，并在重规划配额结束时交接已有成果给汇总节点。"""
    context = current_execution()
    if context and not context.enter_plan():
        return {"plan_decision": "compose", "stop_reason": context.stop_reason,
                "execution_stats": context.snapshot(), "status": "running"}
    request = state.request.model_copy(update={"text": _confirmed_request_text(state)})
    output = await aplan_node(PlanInput(
        system_prompt=load_prompt("plan.md"),
        request=request,
        requirements=state.requirements,
        remaining_plan=state.remaining_plan,
        history=state.history,
    ))
    if output.decision == "compose":
        # 直接汇总不等于验收通过；保留未完成任务供 COMPOSE 报告缺口。
        return {"plan_decision": "compose", "pending_question": None, "status": "running"}
    if output.decision == "needs_input":
        question = UserQuestion(
            question_id=uuid4().hex,
            field=output.missing_field,
            text=output.question,
        )
        return {"plan_decision": "needs_input", "pending_question": question.model_dump(mode="json"),
                "status": "waiting_user"}
    return {
        "plan_decision": "ready",
        "original_plan": [task.model_dump(mode="json") for task in state.original_plan or output.tasks],
        "remaining_plan": [task.model_dump(mode="json") for task in output.tasks],
        "pending_question": None,
        "requirements": Replan_requirements().model_dump(mode="json"),
        "status": "running",
    }


async def executor_graph_node(state: CityState) -> dict:
    """为当前任务传递依赖和待核验资料，保留共享预算及查询进展。"""
    if not state.remaining_plan:
        raise ValueError("EXECUTE 需要至少一项待执行任务")
    task = state.remaining_plan[0]
    eligible = available_history(state.history)
    dependencies: dict[str, TaskAttempt] = {task_id: eligible[task_id] for task_id in task.depends_on if task_id in eligible}
    context = current_execution()
    if context:
        context.begin_attempt()
    output = await aexecutor_node(ExecuteInput(
        task=task,
        dependency_results=dependencies,
        confirmed_preferences=state.confirmed_preferences,
        previous_results=list(context.records.values()) if context else [],
        context_data={
            "request": state.request.text,
            "original_plan": [item.model_dump(mode="json") for item in state.original_plan],
            "remaining_plan": [item.model_dump(mode="json") for item in state.remaining_plan],
            "history": [item.model_dump(mode="json") for item in state.history],
        },
    ))
    return {"current_attempt": output.attempt.model_dump(mode="json"),
            "candidate_question": output.question.model_dump(mode="json") if output.question else None,
            "next_action": None, "stop_reason": context.stop_reason if context else None,
            "execution_stats": context.snapshot() if context else {}}


async def replan_graph_node(state: CityState) -> dict:
    """核验成果并计算请求进展；达到上限时保留核验结果后转汇总。"""
    if state.current_attempt is None:
        raise ValueError("REPLAN 需要本次待核验尝试")
    context = current_execution()
    with closing_model_calls():
        output = await areplan_node(REPLANINPUT(
            system_prompt=load_prompt("replan.md"),
            attempt=state.current_attempt, remaining_plan=state.remaining_plan,
            history=state.history, candidate_question=state.candidate_question,
            user_request=_confirmed_request_text(state), stop_reason=context.stop_reason if context else state.stop_reason,
        ))
    if context:
        context.finish_attempt(output.attempt, next((task for task in state.remaining_plan
                                                    if task.task_id == output.attempt.task_id), None))
        if context.stop_reason or (output.next_action == "plan" and context.max_replans >= 0 and context.plan_entries > context.max_replans):
            context.stop(context.stop_reason or "request_replan_budget")
            output = output.model_copy(update={"next_action": "compose", "question": None, "requirements": None})
    updates = {
        "history": [attempt.model_dump(mode="json") for attempt in [*state.history, output.attempt]],
        "current_attempt": None,
        "candidate_question": None,
        "remaining_plan": [task.model_dump(mode="json") for task in output.remaining_plan],
        "next_action": output.next_action,
        "requirements": (output.requirements or Replan_requirements()).model_dump(mode="json"),
        "pending_question": output.question.model_dump(mode="json") if output.question else None,
        "status": "waiting_user" if output.next_action == "ask_user" else "running",
        "stop_reason": context.stop_reason if context else state.stop_reason,
        "execution_stats": context.snapshot() if context else {},
    }
    return updates


async def compose_graph_node(state: CityState) -> dict:
    """仅依据已核验资料收尾；请求限制不能将未完成任务伪装成 completed。"""
    if state.stop_reason in {"clarification_repeat_limit", "clarification_turn_limit"} and not state.history:
        reason = state.stop_reason
        report = completion_report(state.original_plan, state.remaining_plan, [], stop_reason=reason)
        report["clarification_count"] = len(state.answered_questions)
        return {"status": "failed", "stop_reason": reason, "completion_report": report,
                "pending_question": None,
                "final_output": "现有信息还不足以完成查询，已停止追问。此前需要确认的信息是："
                                + state.answered_questions[-1].text.rstrip("？?。") + "。"}
    with closing_model_calls():
        output = await acompose_node(ComposeInput(
            system_prompt=load_prompt("compose.md"),
            request=state.request, original_plan=state.original_plan,
            remaining_plan=state.remaining_plan, history=state.history,
            confirmed_preferences=state.confirmed_preferences,
        ))
    context = current_execution()
    reason = state.stop_reason or (context.stop_reason if context else None)
    report = completion_report(state.original_plan, state.remaining_plan, state.history,
                               stop_reason=reason)
    if reason in {"clarification_repeat_limit", "clarification_turn_limit"}:
        report["clarification_count"] = len(state.answered_questions)
        if output.status == "completed":
            output = output.model_copy(update={"status": "partial"})
    report["model_unverified_items"] = output.unverified_items
    text = output.text
    if state.remaining_plan:
        text += "\n\n本次未完成事项：\n" + missing_text(report)
    return {"status": output.status, "final_output": text, "completion_report": report,
            "execution_stats": context.snapshot() if context else {},
            "stop_reason": reason}


def ask_user_graph_node(state: CityState) -> dict:
    """沿用待答问题恢复机制，只把本次真实回答写入对应偏好。"""
    if state.pending_question is None:
        raise ValueError("ASK_USER 需要待回答的问题")
    # PLAN 和 REPLAN 共用此入口。先检查再 interrupt，避免恢复时重复计数。
    pending = state.pending_question
    repeated = sum(
        q.field.strip().casefold() == pending.field.strip().casefold()
        or q.text.strip() == pending.text.strip()
        for q in state.answered_questions
    )
    if repeated >= 2 or len(state.answered_questions) >= 5:
        return {"pending_question": None, "status": "running", "plan_decision": "compose",
                "next_action": "compose", "stop_reason": "clarification_repeat_limit"
                if repeated >= 2 else "clarification_turn_limit"}
    output = ask_user_node(AskUserInput(question=state.pending_question))
    return {
        "answered_questions": [q.model_dump(mode="json") for q in [*state.answered_questions, pending]],
        "confirmed_preferences": {
            **state.confirmed_preferences, output.question.field: output.answer.text,
        },
        "pending_question": None,
        "status": "running",
        "plan_decision": None,
        "next_action": None,
    }


def plan_edge(state: CityState) -> Literal["ready", "needs_input", "compose"]:
    """请求上限触发时绕过新任务执行，其他情况维持原规划分支。"""
    if state.stop_reason:
        return "compose"
    if state.plan_decision is None:
        raise ValueError("PLAN 未写入分支决策")
    return state.plan_decision


def replan_edge(state: CityState) -> Literal["execute", "plan", "ask_user", "compose"]:
    """读取核验节点的实际路由，不另行调用模型。"""
    if state.next_action is None:
        raise ValueError("REPLAN 未写入下一步决策")
    return state.next_action


builder = StateGraph(CityState)
builder.add_node("plan_node", plan_graph_node)
builder.add_node("executor_node", executor_graph_node)
builder.add_node("replan_node", replan_graph_node)
builder.add_node("ask_user_node", ask_user_graph_node)
builder.add_node("compose_node", compose_graph_node)

builder.add_edge(START, "plan_node")
builder.add_conditional_edges("plan_node", plan_edge,
    {"ready": "executor_node", "needs_input": "ask_user_node", "compose": "compose_node"})
builder.add_edge("executor_node", "replan_node")
builder.add_conditional_edges("replan_node", replan_edge, {
    "ask_user": "ask_user_node",
    "execute": "executor_node",
    "plan": "plan_node",
    "compose": "compose_node",
})
builder.add_conditional_edges("ask_user_node", lambda state: "compose_node" if state.stop_reason else "plan_node",
                              ["compose_node", "plan_node"])
builder.add_edge("compose_node", END)

graph = builder.compile(checkpointer=InMemorySaver())
