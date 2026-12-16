"""应用服务：接收请求，调用城市规划器，再转换成面向用户的回复。"""
import logging
from agent_practice.work.PLAN_API.city_port import CityPort
from agent_practice.contracts.errors import ModelQuotaExceededError
from agent_practice.contracts.contracts import (
    ApplicationReply,
    ApplicationRequest,
    CityRequest,
    CityResult,
    Mode,
    Replykind,
)

logger = logging.getLogger(__name__)
_CITY_REPLY_KINDS = {
    "completed": Replykind.TRIP_PLAN,
    "partial": Replykind.MESSAGE,
    "waiting_user": Replykind.MESSAGE,
}
_CHOOSE_MODE_TEXT = "请选择规划模式或推荐模式。"
_PLAN_FAILED_TEXT = "本次规划未能完成，请稍后重试。"


class TripService:
    """按用户保存当前模式，分派应用请求。"""

    def __init__(self, city_port: CityPort | None = None):
        """初始化模式状态，允许测试或上层注入城市业务入口。"""
        self.states = {}
        self.city_port = city_port if city_port is not None else CityPort()

    def _run_plan(self, request: ApplicationRequest) -> ApplicationReply:
        """调用城市规划器，校验并转换返回的业务结果。"""
        city_request = CityRequest(user_id=request.user_id, text=request.text)
        try:
            result = self.city_port.run(city_request)
        except ModelQuotaExceededError:
            logger.warning("模型服务额度已耗尽，城市规划未执行完成")
            return ApplicationReply(
                kind=Replykind.ERROR,
                text="当前模型服务额度已耗尽，暂时无法规划。请联系管理员更换有额度的模型或处理服务额度后再试。",
            )
        except Exception:
            logger.exception("城市规划器调用失败")
            return ApplicationReply(kind=Replykind.ERROR, text=_PLAN_FAILED_TEXT)

        if not isinstance(result, CityResult):
            logger.error("城市规划器返回值不符合 CityResult 契约")
            return ApplicationReply(kind=Replykind.ERROR, text="规划结果格式异常，请稍后重试。")
        if result.status == "failed":
            detail = result.text.strip() if isinstance(result.text, str) else ""
            return ApplicationReply(kind=Replykind.ERROR, text=detail or _PLAN_FAILED_TEXT)
        kind = _CITY_REPLY_KINDS.get(result.status) if isinstance(result.status, str) else None
        if kind is None:
            logger.error("城市规划器返回了当前尚不支持的状态：%r", result.status)
            return ApplicationReply(kind=Replykind.ERROR, text="暂时无法处理该规划状态。")
        if not isinstance(result.text, str) or not result.text.strip():
            return ApplicationReply(kind=Replykind.ERROR, text="规划结果为空，请稍后重试。")
        return ApplicationReply(kind=kind, text=result.text, mode=Mode.city.value)

    def _choose_mode(self, request: ApplicationRequest) -> ApplicationReply:
        """校验并保存用户选中的旅游模式。"""
        if request.mode not in (Mode.city, Mode.recommend):
            return ApplicationReply(kind=Replykind.ERROR, text=_CHOOSE_MODE_TEXT)
        self.states[request.user_id] = request.mode
        label = "规划" if request.mode == Mode.city else "推荐"
        return ApplicationReply(
            kind=Replykind.MESSAGE,
            text=f"目前已切换到{label}模式，请输入旅游需求。",
            mode=request.mode.value,
        )

    def _submit(self, request: ApplicationRequest) -> ApplicationReply:
        """依照该用户已选的模式处理旅游文本。"""
        mode = self.states.get(request.user_id)
        if mode is None:
            return ApplicationReply(kind=Replykind.ERROR, text=_CHOOSE_MODE_TEXT)
        if not isinstance(request.text, str) or not request.text.strip():
            return ApplicationReply(kind=Replykind.ERROR, text="请先输入旅游需求。")
        if mode == Mode.city:
            return self._run_plan(request)
        if mode == Mode.recommend:
            return ApplicationReply(
                kind=Replykind.MESSAGE,
                text="当前为推荐模式，推荐业务尚未接入。",
                mode=Mode.recommend.value,
            )
        return ApplicationReply(kind=Replykind.ERROR, text="当前模式暂不支持。")

    def handle(self, request: ApplicationRequest) -> ApplicationReply:
        """分派模式选择或需求提交操作。"""
        if request.action == "choose":
            return self._choose_mode(request)
        if request.action == "submit":
            return self._submit(request)
        return ApplicationReply(kind=Replykind.ERROR, text="暂不支持该操作。")

    def new_trip(self, user_id: str) -> None:
        """只清除该用户的旧状态；不存在也可调用。"""
        raise NotImplementedError("01：实现 new_trip")
