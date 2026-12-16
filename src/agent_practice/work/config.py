"""集中定义练习区的部署参数，从进程环境读取配置和凭据。"""

from os import getenv
from math import isfinite
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from mcp.client.session_group import ServerParameters, StreamableHttpParameters


def optional_timeout(name: str) -> float | None:
    """读取可选秒数；0或未配置表示不设时限，拒绝负数及非有限配置。"""
    seconds = float(getenv(name, "0"))
    if not isfinite(seconds) or seconds < 0:
        raise ValueError(f"{name} 必须为非负有限秒数；0表示不设时限")
    return seconds or None


PROMPTS_DIR = Path(__file__).with_name("prompts")


def load_prompt(name: str) -> str:
    """各业务节点共用同一能力边界，避免独立提示词悄悄扩大验收范围。"""
    scope = (PROMPTS_DIR / "capability_scope.md").read_text(encoding="utf-8")
    return scope + "\n\n" + (PROMPTS_DIR / name).read_text(encoding="utf-8")


AMAP_KEY_ENV = "AMAP_MAPS_API_KEY"
TAVILY_KEY_ENV = "TAVILY_API_KEY"
LLM_KEY_ENV = "GLM_API_KEY"
CREDENTIAL_ENV_VARS = (AMAP_KEY_ENV, TAVILY_KEY_ENV, LLM_KEY_ENV)

AMAP_MCP_URL = getenv("AMAP_MCP_URL", "https://mcp.amap.com/mcp")
TAVILY_MCP_URL = getenv("TAVILY_MCP_URL", "https://mcp.tavily.com/mcp/")
MCP_READ_TIMEOUT = optional_timeout("PRACTICE_MCP_READ_TIMEOUT")
# 高德工具在同一进程共享发送间隔，跨EXEC和用户请求保持；0可显式禁用。
AMAP_MIN_INTERVAL = float(getenv("PRACTICE_AMAP_MIN_INTERVAL", "1.1"))
if not isfinite(AMAP_MIN_INTERVAL) or AMAP_MIN_INTERVAL < 0:
    raise ValueError("PRACTICE_AMAP_MIN_INTERVAL 必须为非负有限秒数")

LLM_TIMEOUT = optional_timeout("PRACTICE_LLM_TIMEOUT")
LLM_MAX_RETRIES = int(getenv("PRACTICE_LLM_MAX_RETRIES", "2"))
LLM_TEMPERATURE = float(getenv("PRACTICE_LLM_TEMPERATURE", "0.6"))

EXECUTE_MAX_ROUNDS = int(getenv("PRACTICE_EXECUTE_MAX_ROUNDS", "8"))
# 新名称明确表示单批容量；旧环境变量作为兼容别名，不再表示节点累计上限。
EXECUTE_MAX_BATCH_CALLS = int(getenv("PRACTICE_EXECUTE_MAX_BATCH_CALLS", getenv("PRACTICE_EXECUTE_MAX_CALLS", "12")))
EXECUTE_MAX_CALLS = EXECUTE_MAX_BATCH_CALLS
EXECUTE_MAX_CONCURRENCY = int(getenv("PRACTICE_EXECUTE_MAX_CONCURRENCY", "3"))
# 0 表示不按墙钟时间终止节点；调用次数上限仍独立生效。
EXECUTE_TIMEOUT = float(getenv("PRACTICE_EXECUTE_TIMEOUT", "0"))
EXECUTE_SUMMARY_CHARS = int(getenv("PRACTICE_EXECUTE_SUMMARY_CHARS", "4000"))
STORED_RESULT_BYTES = int(getenv("PRACTICE_STORED_RESULT_BYTES", str(12 * 1024)))
CONTEXT_CHARS = int(getenv("PRACTICE_CONTEXT_CHARS", "1800"))
# 0表示只统计、不按模型调用次数或HTTP尝试次数中断；工具和停滞限制独立保留。
REQUEST_MAX_MODEL_CALLS = int(getenv("PRACTICE_REQUEST_MAX_MODEL_CALLS", "0"))
REQUEST_MAX_HTTP_ATTEMPTS = int(getenv("PRACTICE_REQUEST_MAX_HTTP_ATTEMPTS", "0"))
REQUEST_MAX_TOOL_CALLS = int(getenv("PRACTICE_REQUEST_MAX_TOOL_CALLS", "48"))
REQUEST_TIMEOUT = float(getenv("PRACTICE_REQUEST_TIMEOUT", "0"))
REQUEST_MAX_REPLANS = int(getenv("PRACTICE_REQUEST_MAX_REPLANS", "2"))
REQUEST_NO_PROGRESS_LIMIT = int(getenv("PRACTICE_REQUEST_NO_PROGRESS_LIMIT", "2"))
GRAPH_RECURSION_LIMIT = int(getenv("PRACTICE_GRAPH_RECURSION_LIMIT", "25"))


def build_mcp_params() -> list[tuple[str, ServerParameters]]:
    """仅为配置了凭据的 MCP 服务创建 SDK 连接参数。"""
    amap_key = getenv(AMAP_KEY_ENV, "").strip()
    tavily_key = getenv(TAVILY_KEY_ENV, "").strip()
    servers = []
    # 当前MCP SDK的传输参数只接受float；正无穷表示没有有限传输时限。
    transport_timeout = MCP_READ_TIMEOUT if MCP_READ_TIMEOUT is not None else float("inf")
    if amap_key:
        endpoint = urlsplit(AMAP_MCP_URL)
        query = "&".join(filter(None, (endpoint.query, urlencode({"key": amap_key}))))
        url = endpoint._replace(query=query).geturl()
        servers.append(("amap", StreamableHttpParameters(
            url=url, timeout=transport_timeout, sse_read_timeout=transport_timeout,
        )))
    if tavily_key:
        servers.append(("tavily", StreamableHttpParameters(
            url=TAVILY_MCP_URL, headers={"Authorization": f"Bearer {tavily_key}"},
            timeout=transport_timeout, sse_read_timeout=transport_timeout,
        )))
    return servers
