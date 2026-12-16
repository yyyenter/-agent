"""把 DeepEval 导出的真实 OTel Span 转换为评分契约；不采集第二份事件。

依赖：DeepEval 本地导出的 ReadableSpan；不继承 LangChain 回调，不连接提供方。
产出：保留 SDK 来源、输入输出、关系、时序、错误与工具统计的 JSON。
下游：deepeval.DeepEvalRecording、TravelBenchJudge、错误归因和本地报告。
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from datetime import datetime, timezone

_SECRET_KEY = re.compile(r"^(api[_-]?key|authorization|access[_-]?token|password|secret)$", re.I)


def json_value(value, secrets=()):
    """将契约、消息和异常转为 JSON，并删除明确的凭据字段及调用方指定的密钥。

    不使用未知对象的 repr，避免把客户端配置写入证据。未知类型保留类型名，
    不能据此宣称已采集其内部内容；调用方应传入实际消息或业务契约。
    """
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    if isinstance(value, dict):
        return {str(key): "[REDACTED]" if _SECRET_KEY.fullmatch(str(key))
                else json_value(item, secrets) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item, secrets) for item in value]
    if isinstance(value, str):
        for secret in sorted((s for s in secrets if s), key=len, reverse=True):
            value = value.replace(secret, "[REDACTED]")
        return value
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"unrecorded_type": "non_finite_float"}
    return {"unrecorded_type": type(value).__name__}

def _decode(value):
    """解析 SDK 的 JSON 属性；普通字符串保留原值，不通过猜测重建缺失内容。"""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return value
    return value


def _has_loss(value):
    """识别 SDK 明示的截断与不支持标记，避免把缺失证据当作完整记录。"""
    if isinstance(value, str):
        return value in {"[truncated]", "[unsupported]"}
    if isinstance(value, dict):
        return any(_has_loss(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_loss(item) for item in value)
    return False


def _has_unrecorded(value):
    """识别无法序列化的原始对象，不把类型占位当作完整证据。"""
    if isinstance(value, dict):
        return "unrecorded_type" in value or any(_has_unrecorded(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_unrecorded(item) for item in value)
    return False


def _complete_attachment(inputs, output, error, fields, *, interrupted=False, failed=False):
    """正常中断由原始输入、GraphInterrupt及SDK中断载荷共同证明，不伪造普通返回。"""
    if "input" not in fields or inputs is None or _has_loss(inputs) or _has_unrecorded(inputs):
        return False
    if _has_loss(output) or _has_unrecorded(output):
        return False
    if "output" in fields and output is not None:
        return True
    if failed and "error" in fields and error and not _has_unrecorded(error):
        return True
    questions = output.get("__interrupt__") if isinstance(output, dict) else None
    return bool(interrupted and "error" in fields and isinstance(error, dict)
                and error.get("type") == "GraphInterrupt" and isinstance(questions, list) and questions
                and all(isinstance(q, dict) and q.get("text") and q["text"] in error.get("message", "") for q in questions))


def recover_saved_trace(trace):
    """仅重新核对已存附件的中断完整性；复制Trace，保留原缺损与恢复依据。"""
    from copy import deepcopy
    result = deepcopy(trace)
    errors = list(result.get("collection_errors", []))
    recovered = []
    for span in result.get("spans", []):
        marker = "sdk_content_loss:" + span["span_id"]
        fields = (span.get("content_attachment") or {}).get("fields", [])
        if marker in errors and span.get("status") == "interrupted" and _complete_attachment(
                span.get("input"), span.get("output"), span.get("error"), fields, interrupted=True):
            errors.remove(marker)
            recovered.append({"span_id": span["span_id"], "reason": "original_input_and_graph_interrupt_payload",
                              "original_error": marker})
    if recovered:
        result["collection_recovery"] = {"original_errors": trace.get("collection_errors", []), "recovered": recovered}
        result["collection_errors"] = errors
        result["observations_complete"] = not errors and all(
            not _has_loss(s.get(k)) and not _has_unrecorded(s.get(k))
            for s in result["spans"] for k in ("input", "output", "error"))
    return result


def convert_deepeval_spans(spans, *, secrets=(), content_attachments=None) -> dict:
    """只转换 SDK 已结束的真实 Span；序号由 SDK 原始时间戳排序产生。

    保留原始 trace/span 标识和属性，归因引用使用同一个 SDK span ID。
    SDK 无法提供的内容不补造；工具物理尝试依据发给 SDK 的观测信封识别。
    """
    converted, errors, tools, events, recovered = [], [], [], [], []
    for export_sequence, source in enumerate(spans, 1):
        key = format(source.context.span_id, "016x")
        attrs = {name: json_value(_decode(value), secrets) for name, value in source.attributes.items()}
        operation = attrs.get("gen_ai.operation.name")
        kind = "llm" if operation in {"chat", "text_completion"} else "tool" if operation == "execute_tool" else "node" if source.name.endswith("_node") else "chain"
        inputs = attrs.get("confident.span.input", attrs.get("gen_ai.tool.call.arguments", attrs.get("gen_ai.input.messages")))
        output = attrs.get("confident.span.output", attrs.get("gen_ai.tool.call.result", attrs.get("gen_ai.output.messages")))
        attachment = (content_attachments or {}).get(key, {})
        inputs = attachment.get("input", inputs)
        output = attachment.get("output", output)
        metadata = dict(attrs.get("confident.span.metadata") or {})
        if isinstance(inputs, dict) and inputs.get("evaluation_mcp_attempt") is True:
            metadata["evaluation_mcp_attempt"] = True
            definition = inputs.get("tool_definition")
            if definition:
                metadata["tool_definitions"] = [definition]
            inputs = inputs["arguments"]
        error = None
        for event in source.events:
            if event.name == "exception":
                error = {"type": event.attributes.get("exception.type"),
                         "message": event.attributes.get("exception.message")}
        interrupted = isinstance(output, dict) and "__interrupt__" in output
        failed = source.status.status_code.name == "ERROR" or isinstance(output, dict) and bool(output.get("error_code"))
        if failed and error is None:
            details = (output.get("error_details") or {}) if isinstance(output, dict) else {}
            error = {"type": "tool_error" if kind == "tool" else "execution_error",
                     "message": details.get("message") or (output.get("error_code") if isinstance(output, dict) else source.status.description)}
            if details:
                error.update(code=output.get("error_code"), details=details)
        if attachment.get("error") is not None:
            error = attachment["error"]
        if _has_loss(attrs) or attrs.get("confident.span.content_truncated"):
            if _complete_attachment(inputs, output, error, attachment, interrupted=interrupted, failed=failed):
                recovered.append(key)
            else:
                errors.append(f"sdk_content_loss:{key}")
        if inputs is None:
            errors.append(f"missing_sdk_input:{key}")
        if _has_unrecorded(inputs) or _has_unrecorded(output):
            errors.append(f"unsupported_content_attachment:{key}")
        if output is None and not failed:
            errors.append(f"missing_sdk_output:{key}")
        for definition in metadata.get("tool_definitions", []):
            if definition not in tools:
                tools.append(definition)
        for attr, field in (("gen_ai.usage.input_tokens", "input_token_count"),
                            ("gen_ai.usage.output_tokens", "output_token_count"),
                            ("gen_ai.request.model", "model")):
            if attr in attrs:
                metadata[field] = attrs[attr]
        converted.append({
            "span_id": key, "parent_span_id": format(source.parent.span_id, "016x") if source.parent else None,
            "source_trace_id": format(source.context.trace_id, "032x"), "source": "deepeval",
            "kind": kind, "name": source.name, "input": inputs, "output": output,
            "error": json_value(error, secrets), "status": "interrupted" if interrupted else "error" if failed else "ok",
            "started_at": datetime.fromtimestamp(source.start_time / 1e9, timezone.utc).isoformat(),
            "start_time_unix_nano": source.start_time, "end_time_unix_nano": source.end_time,
            "sdk_export_sequence": export_sequence,
            "duration_ms": round((source.end_time - source.start_time) / 1e6, 3),
            "metadata": metadata, "attributes": attrs,
            "content_attachment": {"fields": list(attachment), "source": "same_sdk_span_pre_serialization"} if attachment else None,
        })
        events.extend(((source.start_time, 0, export_sequence, key), (source.end_time, 1, export_sequence, key)))
    sequence = {(key, phase): index for index, (_, phase, _, key) in enumerate(sorted(events), 1)}
    for span in converted:
        span["start_sequence"] = sequence[(span["span_id"], 0)]
        span["end_sequence"] = sequence[(span["span_id"], 1)]
    converted.sort(key=lambda span: span["start_sequence"])
    attempts = [span for span in converted if span["metadata"].get("evaluation_mcp_attempt")]
    return {"spans": converted, "available_tools": tools, "collection_errors": errors,
            "sdk_content_recovered_span_ids": recovered,
            "sdk_observations_complete": bool(converted) and not recovered and not errors,
            "observations_complete": bool(converted) and not errors,
            "tool_count_basis": "physical_mcp_attempt",
            "tool_calls_count": len(attempts), "tool_errors": sum(s["status"] == "error" for s in attempts)}
