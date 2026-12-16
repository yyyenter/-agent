"""城市业务入口，运行城市 Agent 图并转换为应用可展示的业务结果。"""
import asyncio
import json
from uuid import uuid4
from sys import maxsize

from langgraph.types import Command
from agent_practice.work.execution_context import RequestLimitReached, execution_scope
from agent_practice.work.config import GRAPH_RECURSION_LIMIT
from .completion import completion_report, missing_text

from .PLAN_contrast import CityRequest, CityResult, CityState, UserQuestion
from .ask_user import UserAnswer


class CityPort:
    """为同步应用服务提供城市规划入口。"""

    def __init__(self, *, callbacks=()):
        """保存可选观测回调；默认空列表保持原调用方式和业务行为。"""
        self._pending: dict[tuple[str, str | None], tuple[str, str]] = {}
        self._callbacks = list(callbacks)

    def run(self, request: CityRequest) -> CityResult:
        """新请求启动图；同一旅程有待答问题时，将文本作为该问题的回答。"""
        from .graph import graph

        key = (request.user_id, request.trip_id)
        pending = self._pending.get(key)
        if pending is None:
            thread_id = uuid4().hex
            graph_input = CityState(request=request).model_dump(mode="json")
        else:
            thread_id, question_id = pending
            graph_input = Command(resume=UserAnswer(
                question_id=question_id, text=request.text,
            ).model_dump(mode="json"))
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": GRAPH_RECURSION_LIMIT or maxsize}
        if self._callbacks:
            config["callbacks"] = self._callbacks
        async def invoke():
            """让初次执行和追问恢复各有独立预算；硬停止后读取最近成果有界收尾。"""
            with execution_scope() as context:
                try:
                    return await asyncio.wait_for(graph.ainvoke(graph_input, config=config),
                                                  timeout=context.remaining_seconds)
                except (asyncio.TimeoutError, RequestLimitReached):
                    context.stop(context.stop_reason or "request_timeout")
                    snapshot = await graph.aget_state(config)
                    saved = dict(snapshot.values or {})
                    saved.setdefault("request", request.model_dump(mode="json"))
                    history = saved.get("history", [])
                    report = completion_report(saved.get("original_plan", []), saved.get("remaining_plan", []), history,
                                               stop_reason=context.stop_reason, retained_results=list(context.records.values()))
                    facts = context.verified_facts or [fact for item in history
                                                     for fact in item.get("verified_facts", [])]
                    if facts:
                        values = [json.dumps(fact["value"], ensure_ascii=False) for fact in facts]
                        text = "已核实的资料：\n" + "\n".join(values) + "\n仍有资料未核实，本次查询已停止，暂不能给出完整结论。"
                    else:
                        text = "本次查询达到执行限制，尚未取得足以核验的结论，暂时无法确认。"
                    text += "\n\n本次未完成事项：\n" + missing_text(report)
                    updates = {"status": "partial" if facts else "failed", "final_output": text, "completion_report": report,
                               "pending_question": None, "stop_reason": context.stop_reason,
                               "execution_stats": context.snapshot()}
                    await graph.aupdate_state(config, updates, as_node="compose_node")
                    return {**saved, **updates}

        result = asyncio.run(invoke())

        interrupted = result.get("__interrupt__")
        if interrupted:
            question = UserQuestion.model_validate(interrupted[0].value)
            self._pending[key] = (thread_id, question.question_id)
            return CityResult(status="waiting_user", text=question.text)

        self._pending.pop(key, None)
        state = CityState.model_validate(result)
        if state.status == "running" or not state.final_output:
            raise ValueError("城市 Agent 未生成可交付结果")
        return CityResult(status=state.status, text=state.final_output, completion_report=state.completion_report)
