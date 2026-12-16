r"""回显接入层的离线验收：不读 .env、不启动长连接、不访问网络。

项目根目录运行：
    .\.venv\Scripts\python.exe -I -B -m unittest discover -s src/agent_practice/feishu -p test_bot.py -v
"""

import asyncio
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
import warnings


_sdk_ws_preloaded = "lark_oapi.ws.client" in sys.modules

spec = importlib.util.spec_from_file_location(
    "practice_feishu_echo_under_test", Path(__file__).with_name("bot.py")
)
bot = importlib.util.module_from_spec(spec)
with (
    patch("dotenv.load_dotenv", side_effect=AssertionError("测试禁止读取 .env")),
    patch("requests.sessions.Session.request", side_effect=AssertionError("测试禁止联网")),
):
    spec.loader.exec_module(bot)


def tearDownModule():
    # SDK 导入时创建了事件循环；仅清理本测试首次导入产生的空闲资源。
    if not _sdk_ws_preloaded:
        sdk_ws = sys.modules.get("lark_oapi.ws.client")
        loop = getattr(sdk_ws, "loop", None)
        if loop is not None and not loop.is_running() and not loop.is_closed():
            loop.close()
            asyncio.set_event_loop(None)


def event_payload(*, event_type="im.message.receive_v1", content=None,
                  message_type="text", sender_type="user", chat_id="oc_test"):
    if event_type == "im.message.message_read_v1":
        event = {"message_id_list": ["om_test"]}
    else:
        event = {
            "sender": {"sender_type": sender_type,
                       "sender_id": {"open_id": "ou_test"}},
            "message": {
                "message_id": "om_test", "chat_id": chat_id,
                "message_type": message_type,
                "content": content if content is not None else json.dumps(
                    {"text": "南京玩三天"}, ensure_ascii=False
                ),
            },
        }
    return {"schema": "2.0", "header": {"event_type": event_type}, "event": event}


def dispatch(payload):
    """经过真实 SDK 的事件路由和反序列化，省略网络与认证环节。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        bot.event_handler.do_without_validation(
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
        )


def response(body, *, http_error=None):
    result = Mock()
    result.json.return_value = body
    if http_error is not None:
        result.raise_for_status.side_effect = http_error
    return result


class EchoAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("dotenv.load_dotenv", side_effect=AssertionError("禁止读 .env")))
        self.enterContext(patch("requests.sessions.Session.request",
                                side_effect=AssertionError("禁止真实网络请求")))
        self.post = self.enterContext(patch.object(
            bot.requests, "post", side_effect=AssertionError("非预期 HTTP 调用")
        ))
        self.enterContext(patch.object(bot, "APP_ID", "test-app"))
        self.enterContext(patch.object(bot, "APP_SECRET", "test-secret"))
        self.enterContext(patch.object(bot, "_tenant_access_token", ""))
        self.enterContext(patch.object(bot, "_token_expires_at", 0.0))

    def test_text_event_reaches_original_chat_with_exact_echo(self):
        with patch.object(bot, "send") as send:
            dispatch(event_payload())
        send.assert_called_once_with("oc_test", "收到：南京玩三天")

    def test_non_user_and_non_text_messages_do_not_echo(self):
        cases = [event_payload(sender_type="app"), event_payload(message_type="image")]
        for payload in cases:
            with self.subTest(event=payload["event"]), patch.object(bot, "send") as send:
                dispatch(payload)
                send.assert_not_called()

    def test_bad_content_or_missing_chat_does_not_echo(self):
        cases = [
            event_payload(content="not-json"), event_payload(content="[]"),
            event_payload(content='{"text":42}'), event_payload(content="{}"),
            event_payload(chat_id=None),
        ]
        for payload in cases:
            with self.subTest(event=payload["event"]), patch.object(bot, "send") as send:
                with patch.object(bot, "logger"):
                    dispatch(payload)
                send.assert_not_called()

    def test_missing_event_message_or_sender_does_not_echo(self):
        for event in (None, {}, {"message": {}}, {"message": {}, "sender": {}}):
            with self.subTest(event=event), patch.object(bot, "send") as send:
                data = bot.lark.im.v1.P2ImMessageReceiveV1({"event": event})
                bot.do_p2_im_message_receive_v1(data)
                send.assert_not_called()

    def test_read_receipt_has_registered_processor_and_sends_nothing(self):
        with patch.object(bot, "send") as send:
            dispatch(event_payload(event_type="im.message.message_read_v1"))
        send.assert_not_called()

    def test_token_is_reused_then_refreshed_before_expiration(self):
        self.post.side_effect = [
            response({"code": 0, "tenant_access_token": "token-a", "expire": 120}),
            response({"code": 0, "tenant_access_token": "token-b", "expire": 120}),
        ]
        with patch.object(bot.time, "monotonic", return_value=100) as now:
            self.assertEqual(bot.get_tenant_access_token(), "token-a")
            now.return_value = 120
            self.assertEqual(bot.get_tenant_access_token(), "token-a")
            self.assertEqual(self.post.call_count, 1)
            now.return_value = 161
            self.assertEqual(bot.get_tenant_access_token(), "token-b")
        self.assertEqual(self.post.call_count, 2)
        self.assertEqual(self.post.call_args.kwargs["json"],
                         {"app_id": "test-app", "app_secret": "test-secret"})

    def test_failed_token_is_not_cached(self):
        self.post.side_effect = None
        self.post.return_value = response({"code": 10003})
        with self.assertRaises(RuntimeError):
            bot.get_tenant_access_token()
        self.assertEqual(bot._tenant_access_token, "")

    def test_send_formats_chat_destination_and_json_string_content(self):
        self.post.side_effect = None
        self.post.return_value = response({"code": 0})
        with patch.object(bot, "get_tenant_access_token", return_value="test-token"):
            bot.send("oc_original", '收到：南京 "三天"\n下一行')
        kwargs = self.post.call_args.kwargs
        self.assertEqual(self.post.call_args.args[0],
                         "https://open.feishu.cn/open-apis/im/v1/messages")
        self.assertEqual(kwargs["params"], {"receive_id_type": "chat_id"})
        self.assertEqual(kwargs["json"]["receive_id"], "oc_original")
        self.assertEqual(kwargs["json"]["msg_type"], "text")
        self.assertIsInstance(kwargs["json"]["content"], str)
        self.assertEqual(json.loads(kwargs["json"]["content"]),
                         {"text": '收到：南京 "三天"\n下一行'})
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-token")
        self.assertGreater(kwargs["timeout"], 0)

    def test_http_and_platform_errors_are_not_reported_as_success(self):
        cases = [
            response({"code": 99991663}),
            response({}, http_error=bot.requests.HTTPError("private-response")),
        ]
        for failed_response in cases:
            with self.subTest(response=failed_response):
                self.post.side_effect = None
                self.post.return_value = failed_response
                with (
                    patch.object(bot, "get_tenant_access_token", return_value="test-token"),
                    patch.object(bot, "logger") as logger,
                    self.assertRaises((RuntimeError, bot.requests.HTTPError)),
                ):
                    bot.send("oc_test", "hello")
                logger.info.assert_not_called()

    def test_send_failure_is_logged_safely_and_next_message_still_works(self):
        with patch.object(bot, "send", side_effect=[
            bot.requests.Timeout("secret-token-in-url"), None
        ]) as send:
            with self.assertLogs(bot.logger, level="ERROR") as logs:
                dispatch(event_payload())
            self.assertNotIn("secret-token-in-url", "\n".join(logs.output))
            dispatch(event_payload())
        self.assertEqual(send.call_count, 2)

    def test_text_event_runs_through_mocked_auth_and_send_http(self):
        self.post.side_effect = [
            response({"code": 0, "tenant_access_token": "test-token", "expire": 7200}),
            response({"code": 0, "data": {"message_id": "om_reply"}}),
        ]
        dispatch(event_payload())
        self.assertEqual(self.post.call_count, 2)
        outgoing = self.post.call_args.kwargs["json"]
        self.assertEqual(outgoing["receive_id"], "oc_test")
        self.assertEqual(json.loads(outgoing["content"])["text"], "收到：南京玩三天")


if __name__ == "__main__":
    unittest.main()


