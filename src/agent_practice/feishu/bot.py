"""将飞书菜单与文本事件接入应用服务。"""

import asyncio
import json
import logging
import os
import time

import lark_oapi as lark
import requests
from dotenv import load_dotenv

from agent_practice.contracts.contracts import ApplicationRequest, Mode
from agent_practice.sevices.service import TripService

logger = logging.getLogger(__name__)
_API_BASE = os.getenv("PRACTICE_FEISHU_API_BASE", "https://open.feishu.cn/open-apis").rstrip("/")
_HTTP_TIMEOUT = float(os.getenv("PRACTICE_FEISHU_HTTP_TIMEOUT", "10"))
_TOKEN_REFRESH_MARGIN = float(os.getenv("PRACTICE_FEISHU_TOKEN_REFRESH_MARGIN", "60"))
_MENU_MODES = {"Plan": Mode.city, "recommed": Mode.recommend}
_TEXT_MODES = {
    "规划": Mode.city,
    "规划模式": Mode.city,
    "推荐": Mode.recommend,
    "推荐模式": Mode.recommend,
}
APP_ID = ""
APP_SECRET = ""
_tenant_access_token = ""
_token_expires_at = 0.0

trip_service = TripService()


def get_tenant_access_token() -> str:
    """使用应用凭证获取 token，在配置的提前刷新窗口内更新。"""
    global _tenant_access_token, _token_expires_at
    if _tenant_access_token and time.monotonic() < _token_expires_at:
        return _tenant_access_token

    response = requests.post(
        f"{_API_BASE}/auth/v3/tenant_access_token/internal",
        json={"app_id": APP_ID, "app_secret": APP_SECRET},
        timeout=_HTTP_TIMEOUT,
    )
    response.raise_for_status()
    result = response.json()
    if result.get("code") != 0:
        raise RuntimeError(f"获取凭证失败，飞书错误码：{result.get('code')}")
    _tenant_access_token = result["tenant_access_token"]
    _token_expires_at = time.monotonic() + max(0, result["expire"] - _TOKEN_REFRESH_MARGIN)
    return _tenant_access_token


def send(receive_id: str, text: str, receive_id_type: str = "chat_id") -> None:
    """向会话发送文本；content 字段要求 JSON 字符串。"""
    token = get_tenant_access_token()
    response = requests.post(
        f"{_API_BASE}/im/v1/messages",
        params={"receive_id_type": receive_id_type},
        headers={"Authorization": f"Bearer {token}"},
        json={
            "receive_id": receive_id,
            "msg_type": "text",
            "content": json.dumps({"text": text}, ensure_ascii=False),
        },
        timeout=_HTTP_TIMEOUT,
    )
    response.raise_for_status()
    result = response.json()
    if result.get("code") != 0:
        raise RuntimeError(f"发送消息失败，飞书错误码：{result.get('code')}")
    logger.info("回显发送成功")

def _reply_to_request(request: ApplicationRequest) -> None:
    """分派应用请求，向原会话或触发菜单的用户回复。"""
    try:
        reply = trip_service.handle(request=request)
        if request.chat_id is None:
            send(request.user_id, reply.text, receive_id_type="open_id")
        else:
            send(request.chat_id, reply.text)
    except (requests.RequestException, ValueError, KeyError, TypeError, RuntimeError) as exc:
        logger.error("飞书回复失败，异常类型：%s", type(exc).__name__)


def do_p2_application_bot_menu_v6(data: lark.application.v6.P2ApplicationBotMenuV6) -> None:
    """将飞书菜单选项转换为应用层模式选择请求。"""
    event = data.event
    if event is None or event.operator is None or event.operator.operator_id is None:
        return
    user_id = event.operator.operator_id.open_id
    mode = _MENU_MODES.get(event.event_key)
    if not user_id or mode is None:
        return
    _reply_to_request(ApplicationRequest(
        user_id=user_id, chat_id=None, message_id=None, action="choose", mode=mode,
    ))


def do_p2_im_message_receive_v1(data: lark.im.v1.P2ImMessageReceiveV1) -> None:
    """接收回调只处理用户发来的文本消息。"""
    if data.event is None or data.event.message is None:
        return
    sender = data.event.sender
    if sender is None or sender.sender_type != "user" or sender.sender_id is None:
        return
    message = data.event.message
    if message.message_type != "text":
        return
    try:
        content = json.loads(message.content or "{}")
    except (ValueError, TypeError) as exc:
        logger.error("飞书消息解析失败，异常类型：%s", type(exc).__name__)
        return
    if not isinstance(content, dict):
        logger.warning("忽略格式异常的文本消息")
        return
    text = content.get("text")
    user_id = sender.sender_id.open_id
    if not isinstance(text, str) or not message.chat_id or not user_id:
        logger.warning("文本消息缺少文本、会话 ID 或发送者 ID")
        return
    mode = _TEXT_MODES.get(text.strip())
    _reply_to_request(ApplicationRequest(
        user_id=user_id, chat_id=message.chat_id, message_id=message.message_id,
        action="choose" if mode is not None else "submit", mode=mode, text=text,
    ))


def do_p2_im_message_message_read_v1(
    data: lark.im.v1.P2ImMessageMessageReadV1,
) -> None:
    """已读通知不属于用户输入，本阶段接收后不执行回显。"""
    return


def dispatch_text_message(data: lark.im.v1.P2ImMessageReceiveV1) -> None:
    """已有事件循环时在线程池分派同步业务，避免阻塞飞书接收。"""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        do_p2_im_message_receive_v1(data)
    else:
        loop.run_in_executor(None, do_p2_im_message_receive_v1, data)


event_handler = (
    lark.EventDispatcherHandler.builder("", "")
    .register_p2_im_message_receive_v1(dispatch_text_message)
    .register_p2_im_message_message_read_v1(do_p2_im_message_message_read_v1)
    .register_p2_application_bot_menu_v6(do_p2_application_bot_menu_v6)
    .build()
)


def main() -> None:
    """加载飞书应用配置并启动长连接。"""
    global APP_ID, APP_SECRET
    load_dotenv()
    APP_ID = os.getenv("FEISHU_APP_ID", "")
    APP_SECRET = os.getenv("FEISHU_APP_SECRET", "")
    if not APP_ID or not APP_SECRET:
        raise RuntimeError("请配置 FEISHU_APP_ID 和 FEISHU_APP_SECRET")
    logging.basicConfig(level=logging.INFO)
    client = lark.ws.Client(
        APP_ID, APP_SECRET,
        event_handler=event_handler,
        log_level=lark.LogLevel.DEBUG,
    )
    client.start()


if __name__ == "__main__":
    main()

