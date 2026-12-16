"""管理单次用户消息的执行预算、成功查询缓存和进展，不创建业务节点。

依赖：标准库、现有部署配置。产出：请求内共享的 ExecutionContext。
下游：CityPort、模型客户端、EXEC 调度器及图适配层；退出请求后释放，不跨用户共享。
"""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import json
from time import monotonic

from . import config

_CURRENT = ContextVar("practice_execution_context", default=None)
_CLOSING = ContextVar("practice_closing_model", default=False)


class RequestLimitReached(RuntimeError):
    """在发出额外请求前终止当前工作，允许保留成果并进入有界收尾。"""


def current_execution():
    """返回当前请求上下文；独立节点测试及旧调用方可以没有请求上下文。"""
    return _CURRENT.get()


@contextmanager
def closing_model_calls():
    """只为执行后判断、REPLAN 和 COMPOSE 允许使用预留的三次模型调用。"""
    token = _CLOSING.set(True)
    try:
        yield
    finally:
        _CLOSING.reset(token)


@contextmanager
def execution_scope(context=None):
    """为一条用户消息建立独立上下文，异常或追问中断时也恢复上下文。"""
    context = context or ExecutionContext()
    token = _CURRENT.set(context)
    try:
        yield context
    finally:
        _CURRENT.reset(token)


class ExecutionContext:
    """同一异步请求内共享计数和原始成果；所有预留操作在 await 之前完成。"""

    def __init__(self, *, model_limit=None, http_limit=None, tool_limit=None, timeout=None,
                 max_replans=None, no_progress_limit=None):
        """采用集中配置；测试可注入更小上限，不读取凭据或启动客户端。"""
        self.model_limit = config.REQUEST_MAX_MODEL_CALLS if model_limit is None else model_limit
        self.http_limit = config.REQUEST_MAX_HTTP_ATTEMPTS if http_limit is None else http_limit
        self.tool_limit = config.REQUEST_MAX_TOOL_CALLS if tool_limit is None else tool_limit
        self.timeout = config.REQUEST_TIMEOUT if timeout is None else timeout
        self.max_replans = config.REQUEST_MAX_REPLANS if max_replans is None else max_replans
        self.no_progress_limit = config.REQUEST_NO_PROGRESS_LIMIT if no_progress_limit is None else no_progress_limit
        if min(self.tool_limit, self.no_progress_limit, self.model_limit, self.http_limit, self.timeout) < 0 or self.max_replans < -1:
            raise ValueError("限制不得为负数；0禁用次数和时限限制，重规划-1表示不限次")
        self.started = monotonic()
        self.model_calls = self.http_attempts = self.tool_calls = self.cache_hits = 0
        self.plan_entries = self.no_progress = 0
        self.stop_reason = None
        self.cache = {}
        self.inflight = {}
        self.records = {}
        self.verified_facts = []
        self._facts_seen = set()
        self._completed = set()
        self._progress_before = None

    @property
    def remaining_seconds(self):
        """返回剩余秒数；总时限禁用时为None，可直接传给asyncio.wait_for。"""
        if self.timeout == 0:
            return None
        return max(0, self.timeout - (monotonic() - self.started))

    def stop(self, reason):
        """保留最早停止原因，不让后续收尾错误覆盖原始原因。"""
        self.stop_reason = self.stop_reason or reason
        return self.stop_reason

    def _check_time(self):
        """超时后禁止再向任何提供方发出请求。"""
        if self.remaining_seconds is not None and self.remaining_seconds <= 0:
            raise RequestLimitReached(self.stop("request_timeout"))

    def reserve_model(self):
        """计数模型逻辑调用；0取消次数限制，显式正数保留三次收尾配额。"""
        self._check_time()
        reserve = min(3, max(0, self.model_limit - 1)) if self.model_limit else 0
        limit = self.model_limit if _CLOSING.get() else self.model_limit - reserve
        if (self.model_limit and self.model_calls >= limit) or self.stop_reason and not _CLOSING.get():
            raise RequestLimitReached(self.stop("request_model_budget"))
        self.model_calls += 1

    async def before_model_http(self, request):
        """每次 HTTP 尝试计数，包括客户端内部重试；不记录认证信息。"""
        self._check_time()
        reserve = min(3, max(0, self.http_limit - 1))
        limit = self.http_limit if _CLOSING.get() else self.http_limit - reserve
        if self.http_limit and self.http_attempts >= limit:
            raise RequestLimitReached(self.stop("request_http_budget"))
        self.http_attempts += 1

    def reserve_tool(self):
        """实际 MCP 请求及每次重试均扣一次，缓存读取不调用此方法。"""
        self._check_time()
        if (self.tool_limit and self.tool_calls >= self.tool_limit) or self.stop_reason:
            raise RequestLimitReached(self.stop("request_tool_budget"))
        self.tool_calls += 1

    @staticmethod
    def fingerprint(name, arguments):
        """按工具名和规范化参数生成缓存键，不将凭据写入日志。"""
        return name, json.dumps(arguments, sort_keys=True, ensure_ascii=False, allow_nan=False)

    def remember(self, record):
        """保留完整调用记录用于复用；新增原始结果不等于核验取得进展。"""
        self.records[record["call_id"]] = deepcopy(record)

    def enter_plan(self):
        """第一次 PLAN 不算重规划；后续进入不能通过更换任务 ID 绕过上限。"""
        if self.max_replans >= 0 and self.plan_entries > self.max_replans:
            self.stop("request_replan_budget")
            return False
        self.plan_entries += 1
        return True

    def begin_attempt(self):
        """在 EXEC 前记录内容进展基线，供核验结束后统一计算。"""
        self._progress_before = self._progress_key()

    def _progress_key(self):
        """只以新增已核验事实和已完成任务计进展；原始查询增长不能单独重置计数。"""
        return len(self._facts_seen), len(self._completed)

    def finish_attempt(self, attempt, task=None):
        """核验后更新进展；新增任务 ID 本身不能清除无进展计数。"""
        for fact in attempt.verified_facts:
            value = fact.model_dump(mode="json")
            source = self.records.get(fact.source_call_id, {})
            key = json.dumps([source.get("tool"), fact.path, fact.value], sort_keys=True, ensure_ascii=False)
            self._facts_seen.add(key)
            if value not in self.verified_facts:
                self.verified_facts.append(value)
        if attempt.verification == "passed":
            self._completed.add(json.dumps([task.goal, task.acceptance_criteria], ensure_ascii=False)
                                if task is not None else attempt.task_id)
        if self._progress_before is not None:
            self.no_progress = self.no_progress + 1 if self._progress_key() == self._progress_before else 0
        if self.no_progress_limit and self.no_progress >= self.no_progress_limit:
            self.stop("request_no_progress")

    def snapshot(self):
        """返回不含凭据和原始消息的运行统计，供状态与评估记录使用。"""
        return {"model_calls": self.model_calls, "http_attempts": self.http_attempts,
                "tool_calls": self.tool_calls, "cache_hits": self.cache_hits,
                "replans": max(0, self.plan_entries - 1), "no_progress": self.no_progress,
                "stop_reason": self.stop_reason}
