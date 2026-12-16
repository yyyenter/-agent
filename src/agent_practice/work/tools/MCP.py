"""通过 MCP SDK 建立工具会话，并为发现的工具分配本地别名。"""

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from threading import Lock
from time import monotonic

from mcp import ClientSessionGroup, types
from mcp.client.session_group import ClientSessionParameters, ServerParameters

from agent_practice.work.config import AMAP_MIN_INTERVAL, MCP_READ_TIMEOUT, build_mcp_params


_RATE_LOCK = Lock()
_AMAP_NEXT_ALLOWED = 0.0


async def wait_for_tool_slot(name: str) -> None:
    """为高德实际调用保留发送间隔，首次调用和重试共用，其他服务不等待。

    进程内共享时间戳和短临界区，兼容CityPort多事件循环及多用户线程。
    等待后重新检查时刻，避免事件循环阻塞后多个过期定时器一起发送。
    取消等待不会预占未来时隙；该限制不覆盖其他进程使用同一账号的请求。
    """
    global _AMAP_NEXT_ALLOWED
    if not name.startswith("amap__") or AMAP_MIN_INTERVAL == 0:
        return
    while True:
        with _RATE_LOCK:
            now = monotonic()
            delay = _AMAP_NEXT_ALLOWED - now
            if delay <= 0:
                _AMAP_NEXT_ALLOWED = now + AMAP_MIN_INTERVAL
                return
        await asyncio.sleep(delay)


@asynccontextmanager
async def open_tool_group(
    servers: Sequence[tuple[str, ServerParameters]],
) -> AsyncIterator[ClientSessionGroup]:
    """打开短生命周期的会话组，按本地服务名登记工具。"""
    names = [name for name, _ in servers]
    if len(names) != len(set(names)):
        raise ValueError("invalid_mcp_server_configuration")
    owner = ""
    registered_names: dict[str, tuple[str, str]] = {}

    def component_name(name: str, _: types.Implementation) -> str:
        """生成符合模型命名要求的别名，并检测归一化后的冲突。"""
        registered = f"{owner}__{name}".replace(".", "__")
        original = (owner, name)
        if registered_names.setdefault(registered, original) != original:
            raise ValueError(f"mcp_tool_alias_conflict: {registered}")
        return registered

    async with ClientSessionGroup(component_name_hook=component_name) as group:
        for owner, server in servers:
            previous_tool_count = len(group.tools)
            await group.connect_to_server(server, ClientSessionParameters(read_timeout_seconds=MCP_READ_TIMEOUT))
            if len(group.tools) == previous_tool_count:
                raise RuntimeError("mcp_tool_discovery_failed")
        yield group


async def discover_tools(
    servers: Sequence[tuple[str, ServerParameters]],
) -> dict[str, types.Tool]:
    """通过一个会话组发现工具，返回关闭连接后仍可读取的清单。"""
    async with open_tool_group(servers) as group:
        return dict(group.tools)


async def main():
    """命令行入口，用于查看可连接服务的工具清单。"""
    servers = build_mcp_params()

    tools = await discover_tools(servers)

    print(f"共发现 {len(tools)} 个工具")

    for name, tool in tools.items():
        print(f"工具名称：{name}")
        print(f"工具描述：{tool.description}")
        print(f"参数结构：{tool.input_schema}")
        print("-" * 50)


if __name__ == "__main__":
    asyncio.run(main())
