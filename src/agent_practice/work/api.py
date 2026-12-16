"""模型客户端与结构化输出。"""
import os

import httpx
from langchain_openai import ChatOpenAI
from langchain_core.utils.function_calling import convert_to_openai_function
from openai import APIStatusError

from agent_practice.contracts.errors import ModelQuotaExceededError
from agent_practice.work.execution_context import RequestLimitReached, current_execution
from agent_practice.work.config import LLM_KEY_ENV, LLM_MAX_RETRIES, LLM_TEMPERATURE, LLM_TIMEOUT


def _build_llm(http_client: httpx.AsyncClient) -> ChatOpenAI:
    """构造复用本次 HTTP 连接的模型适配器。"""
    context = current_execution()
    if context:
        http_client.event_hooks["request"].append(context.before_model_http)
    return ChatOpenAI(
        model=os.getenv("GLM_MODEL_NAME"),
        temperature=LLM_TEMPERATURE,
        timeout=LLM_TIMEOUT,
        max_retries=LLM_MAX_RETRIES,
        use_responses_api=False,
        api_key=os.getenv(LLM_KEY_ENV),
        base_url=os.getenv("GLM_API_BASE"),
        http_async_client=http_client,
    )


async def _invoke_model(model, messages):
    """将提供方明确的额度耗尽响应转换为应用可识别的错误。"""
    context = current_execution()
    if context:
        context.reserve_model()
    try:
        return await model.ainvoke(messages)
    except APIStatusError as exc:
        if exc.code == "insufficient_quota":
            raise ModelQuotaExceededError("模型服务额度已耗尽") from exc
        raise
    except Exception as exc:
        if context and context.stop_reason:
            raise RequestLimitReached(context.stop_reason) from exc
        raise


async def call_structured_llm(messages, output_type, *, validation_context=None):
    """让模型按指定业务契约返回结构化结果。"""
    # 同步业务入口的每次调用有独立事件循环，HTTP 连接随本次调用关闭。
    async with httpx.AsyncClient(timeout=LLM_TIMEOUT) as http_client:
        llm = _build_llm(http_client)
        # 需要业务上下文时先收原始字典，再在本地传上下文校验。
        # 否则SDK会提前按Pydantic类校验，而它不知道本次哪些历史任务可用。
        schema = convert_to_openai_function(output_type, strict=True) if validation_context is not None else output_type
        structured_llm = llm.with_structured_output(
            schema,
            method="json_schema",
            strict=True,
        )
        output = await _invoke_model(structured_llm, messages)
        return output_type.model_validate(output, context=validation_context) if validation_context is not None else output

async def call_tools_llm(messages, tools):
    """将候选工具注册给模型，并返回文本或工具调用。"""
    async with httpx.AsyncClient(timeout=LLM_TIMEOUT) as http_client:
        llm = _build_llm(http_client)
        model = llm.bind_tools(tools, tool_choice="auto") if tools else llm
        return await _invoke_model(model, messages)
