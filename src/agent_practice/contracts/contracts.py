"""应用入口与应用服务之间共享的请求、回复和模式。"""

from dataclasses import dataclass
from enum import Enum

class Mode(str, Enum):
    """用户可选择的业务模式。"""

    city: str = "城市"
    recommend: str = "推荐"
    chat: str = "聊天"

class Replykind(str, Enum):
    """应用层回复的类别。"""

    MESSAGE = "message"
    TRIP_PLAN = "trip_plan"
    DESTINATION_RECOMMENDATION = "destination_recommendation"
    ERROR = "error"

@dataclass
class ApplicationRequest:
    """来自接入层的一次显式操作或普通文本提交。"""

    user_id: str
    chat_id: str | None
    message_id: str | None
    action: str
    mode: Mode | None = None
    text: str = ""

@dataclass
class ApplicationReply:
    """由接入层展示的回复及相关业务标识。"""

    kind: Replykind | None = None
    text: str | None = None
    mode: str | None = None
    trip_id: str | None = None
# 城市业务契约定义在业务模块；保留此导出供现有服务和调用者使用。
from agent_practice.work.PLAN_API.PLAN_contrast import CityRequest, CityResult
