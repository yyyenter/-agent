"""DeepEval 是唯一事件采集后端；为同一 Span 补充裁剪前的脱敏内容附件。

依赖：已验证的 deepeval 4.3.7 与本地 OpenTelemetry 内存 exporter。
产出：DeepEvalRecording；SDK Span 转换后交给现有评分和归因，不重复采集。
禁止自动加载 .env、遥测和云端上传。同一进程显式串行评估，结束后清理内存。
"""

from __future__ import annotations

from contextvars import ContextVar
import json
import os
import threading
from uuid import uuid4

from .tracing import convert_deepeval_spans, json_value

_EXPORTER = None
_SESSION_LOCK = threading.Lock()
_MODEL_TOOLS = ContextVar("evaluation_model_tools", default=None)
_PENDING_CONTENT = ContextVar("evaluation_raw_content", default=None)
_RAW_CONTENT = {}
_RUN_SPANS = {}


def _initialize_backend():
    """首次使用才初始化 SDK 本地 exporter；已有外部配置时拒绝假称本地隔离。"""
    global _EXPORTER
    for key, value in {
        "DEEPEVAL_DISABLE_DOTENV": "1", "DEEPEVAL_TELEMETRY_OPT_OUT": "1",
        "DEEPEVAL_DISABLE_LEGACY_KEYFILE": "1", "DEEPEVAL_FILE_SYSTEM": "READ_ONLY",
        "CONFIDENT_TRACE_FLUSH": "0",
    }.items():
        os.environ[key] = value
    from deepeval.tracing.otel import setup
    if _EXPORTER is None:
        from opentelemetry.sdk.trace import SpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        class ToolDefinitionsProcessor(SpanProcessor):
            """只为 SDK 打开的模型 Span 补充工具契约，不采集或保存第二份事件。"""

            def on_start(self, span, parent_context=None):
                """消费当前模型调用的实际契约，直接写入同一个原生 OTel Span。"""
                pending = _MODEL_TOOLS.get()
                content = _PENDING_CONTENT.get()
                if content and "input" in content:
                    identity = format(span.context.span_id, "016x")
                    _RUN_SPANS[content.pop("run_id")] = identity
                    _RAW_CONTENT[identity] = {"input": content.pop("input")}
                if pending and span.attributes.get("gen_ai.operation.name") in {"chat", "text_completion"}:
                    tools = pending.pop("definitions", None)
                    if tools is not None:
                        span.set_attribute("confident.span.metadata", json.dumps(
                            {"tool_definitions": tools}, ensure_ascii=False, allow_nan=False))

        if setup._runtime is not None:
            raise RuntimeError("DeepEval 已被外部代码初始化，请使用独立评估进程")
        exporter = InMemorySpanExporter()
        setup.ensure_confident_trace(exporter=exporter)
        if setup._runtime is None:
            raise RuntimeError("DeepEval 本地采集后端未成功初始化")
        setup._runtime.provider.add_span_processor(ToolDefinitionsProcessor())
        _EXPORTER = exporter


def _create_callback(run_id, secrets=()):
    """沿用 SDK 生命周期，补充原始内容；ID、父子关系和时序均由 SDK 提供。"""
    from deepeval.integrations.langchain import CallbackHandler

    class ProjectCallback(CallbackHandler):
        """沿用 SDK 生命周期，将完整内容关联到对应的原生 SDK Span。"""

        def capture_start(self, run_id, value):
            """把脱敏原始内容交给同一 SDK span 的处理器，绕过内容序列化裁剪。"""
            _PENDING_CONTENT.set({"run_id": run_id, "input": json_value(value, secrets)})

        def capture_end(self, run_id, value=None, error=None):
            """补充同一 span 的内容附件，不创建第二条事件或第二套时序。"""
            identity = _RUN_SPANS.get(run_id)
            if identity:
                _RAW_CONTENT[identity]["error" if error else "output"] = json_value(
                    {"type": type(error).__name__, "message": str(error)} if error else value, secrets)

        def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kwargs):
            """在 SDK 有损提取前保留原始节点输入，并沿用其生命周期。"""
            self.capture_start(run_id, inputs)
            super().on_chain_start(serialized, inputs, run_id=run_id, parent_run_id=parent_run_id, **kwargs)

        def on_chain_end(self, outputs, *, run_id, **kwargs):
            """保存完整节点结果；对框架延迟给出的真实输入同时补齐。"""
            identity = _RUN_SPANS.get(run_id)
            if identity and kwargs.get("inputs") is not None:
                _RAW_CONTENT[identity]["input"] = json_value(kwargs["inputs"], secrets)
            self.capture_end(run_id, outputs)
            super().on_chain_end(outputs, run_id=run_id, **kwargs)

        def on_chain_error(self, error, *, run_id, **kwargs):
            """保留异常和中断本身，正常追问中断不伪装为模型输出。"""
            self.capture_end(run_id, error=error)
            super().on_chain_error(error, run_id=run_id, **kwargs)

        def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, **kwargs):
            """保留工具实际结构化参数，无参数对象时保留原始文本。"""
            self.capture_start(run_id, kwargs.get("inputs") if kwargs.get("inputs") is not None else input_str)
            super().on_tool_start(serialized, input_str, run_id=run_id, parent_run_id=parent_run_id, **kwargs)

        def on_tool_end(self, output, *, run_id, **kwargs):
            """保留完整工具返回供原始证据回读。"""
            self.capture_end(run_id, output)
            super().on_tool_end(output, run_id=run_id, **kwargs)

        def on_tool_error(self, error, *, run_id, **kwargs):
            """保留工具异常，避免仅保存后续聚合状态。"""
            self.capture_end(run_id, error=error)
            super().on_tool_error(error, run_id=run_id, **kwargs)

        def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, **kwargs):
            """执行 SDK 标准回调；仅暂存本次实际契约供原生 Span 打开时消费。"""
            self.capture_start(run_id, messages)
            super().on_chat_model_start(serialized, messages, run_id=run_id, parent_run_id=parent_run_id, **kwargs)
            tools = (kwargs.get("invocation_params") or {}).get("tools")
            _MODEL_TOOLS.set({"definitions": json_value(tools)} if tools else None)

        def on_llm_end(self, response, *, run_id, **kwargs):
            """清除当前调用契约，并沿用 SDK 的结束处理。"""
            self.capture_end(run_id, response)
            _MODEL_TOOLS.set(None)
            super().on_llm_end(response, run_id=run_id, **kwargs)

        def on_llm_error(self, error, *, run_id, **kwargs):
            """模型失败时同样清理契约，错误 Span 仍由 SDK 记录。"""
            self.capture_end(run_id, error=error)
            _MODEL_TOOLS.set(None)
            super().on_llm_error(error, run_id=run_id, **kwargs)

    return ProjectCallback(thread_id=run_id, metadata={"evaluation_run_id": run_id})


def finished_deepeval_spans():
    """刷新 SDK 并读取实际导出的 OTel Span；不制造或重建执行事件。"""
    if _EXPORTER is None:
        return ()
    from deepeval.tracing.otel import setup
    setup._runtime.provider.force_flush()
    return _EXPORTER.get_finished_spans()


class DeepEvalRecording:
    """管理一个 case 的 SDK 采集会话；record 仅补充 case 和真实用户对话。

    节点、LLM、工具 Span 全部来自 DeepEval。每次图调用用同一 run_id 关联，
    因而追问恢复可包含多个 SDK trace_id；不同 case 不共享执行证据。
    """

    def __init__(self, case_id: str, query: str, context="", *, secrets=()):
        """准备 case 元数据，尚不启动 SDK，也不假造运行轨迹。"""
        self.secrets = tuple(secrets)
        self._active = False
        self.record = {
            "schema_version": "agent_practice_trace_v1", "recording_backend": "deepeval",
            "run_id": uuid4().hex, "case_id": case_id, "query": query, "context": context,
            "messages": [], "status": "running",
        }

    def start(self):
        """启动唯一采集后端并返回回调；拒绝同进程嵌套或并发 case，避免混入证据。"""
        if self._active or not _SESSION_LOCK.acquire(blocking=False):
            raise RuntimeError("同一评估进程已有活动 case，请串行执行或使用独立进程")
        try:
            _MODEL_TOOLS.set(None)
            _initialize_backend()
            _RAW_CONTENT.clear()
            _RUN_SPANS.clear()
            callback = _create_callback(self.record["run_id"], self.secrets)
            self._active = True
            return callback
        except BaseException:
            _SESSION_LOCK.release()
            raise

    def add_message(self, role: str, content: str, **metadata):
        """保存端口实际接收／交付的用户对话；不据此生成节点或模型 Span。"""
        if role not in {"user", "assistant"}:
            raise ValueError("对话 role 仅接受 user 或 assistant")
        self.record["messages"].append(json_value(
            {"role": role, "content": content, **metadata}, self.secrets))

    def snapshot(self):
        """按 SDK 线程标记筛选当前 case，转换后交给评分器；无执行则没有 Span。"""
        spans = finished_deepeval_spans() if self._active else ()
        run_id = self.record["run_id"]
        trace_ids = {s.context.trace_id for s in spans
                     if s.attributes.get("confident.trace.thread_id") == run_id
                     or format(s.context.span_id, "016x") in _RAW_CONTENT}
        selected = [s for s in spans if s.context.trace_id in trace_ids]
        evidence = convert_deepeval_spans(selected, secrets=self.secrets, content_attachments=_RAW_CONTENT)
        if self._active:
            from deepeval.tracing.otel import setup
            if setup._runtime._langchain_bridge.runs:
                evidence["collection_errors"].append("sdk_spans_still_running")
                evidence["observations_complete"] = False
        return json_value({**self.record, **evidence}, self.secrets)

    def close(self):
        """释放当前会话并清空 SDK 内存；调用方须先获取／保存 snapshot。"""
        if self._active:
            try:
                finished_deepeval_spans()
            finally:
                _EXPORTER.clear()
                _RAW_CONTENT.clear()
                _RUN_SPANS.clear()
                _PENDING_CONTENT.set(None)
                _MODEL_TOOLS.set(None)
                self._active = False
                _SESSION_LOCK.release()
