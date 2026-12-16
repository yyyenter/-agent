"""07 可选迁移：先完成普通函数，再接 LangGraph；不调用模型。"""
from typing import TypedDict


class TravelState(TypedDict, total=False):
    """阶段 07 两节点示例的请求状态和回复。"""

    user_id: str
    city: str | None
    days: int | None
    reply: dict


def build_graph(service, tool):
    """返回 compiled StateGraph：prepare 调 service.handle，等待则 END；
    completed 才执行 fetch 调 tool，按第06阶段规则写 reply，然后 END。
    节点名 prepare/fetch；输入用 TravelState，不原地改调用者输入。
    这只练 State/节点/条件边，不代表实现 interrupt/checkpoint 恢复。
    """
    raise NotImplementedError("07：用 LangGraph 迁移现有流程")
