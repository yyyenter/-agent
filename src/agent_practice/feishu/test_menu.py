"""菜单选择离线验收：不读凭证、不建立长连接、不访问飞书。"""
import asyncio
import contextlib
import json
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import Mock, patch
import warnings


class MenuEventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sdk_preloaded = "lark_oapi.ws.client" in sys.modules
        guards = contextlib.ExitStack()
        cls.addClassCleanup(guards.close)
        guards.enter_context(patch("dotenv.load_dotenv", side_effect=AssertionError("禁止读取 .env")))
        guards.enter_context(patch("requests.sessions.Session.request", side_effect=AssertionError("禁止联网")))
        guards.enter_context(patch.object(sys, "path", [str(Path(__file__).resolve().parents[2]), *sys.path]))
        cls.bot = runpy.run_path(str(Path(__file__).with_name("bot.py")), run_name="practice_menu_test")
        cls.namespace = cls.bot["send"].__globals__
        from agent_practice.contracts.contracts import ApplicationRequest, CityResult, Mode, Replykind
        cls.Request, cls.Result, cls.Mode, cls.Kind = ApplicationRequest, CityResult, Mode, Replykind

    @classmethod
    def tearDownClass(cls):
        if not cls.sdk_preloaded:
            loop = getattr(sys.modules.get("lark_oapi.ws.client"), "loop", None)
            if loop is not None and not loop.is_running() and not loop.is_closed():
                loop.close()
                asyncio.set_event_loop(None)

    def setUp(self):
        self.port = Mock()
        self.port.run.return_value = self.Result(status="completed", text="南京三日行程")
        self.service = self.bot["TripService"](city_port=self.port)
        self.enterContext(patch.dict(self.namespace, {"trip_service": self.service}))
        self.send = Mock()
        self.enterContext(patch.dict(self.namespace, {"send": self.send}))

    def dispatch(self, key, user="ou_a"):
        payload = {
            "schema": "2.0",
            "header": {"event_type": "application.bot.menu_v6", "event_id": "evt_test"},
            "event": {"event_key": key, "operator": {"operator_id": {"open_id": user}}},
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            self.bot["event_handler"].do_without_validation(json.dumps(payload).encode())

    def test_city_menu_saves_mode_and_confirms_to_clicker(self):
        self.dispatch("Plan")
        self.assertEqual(self.service.states["ou_a"], self.Mode.city)
        self.send.assert_called_once_with("ou_a", "目前已切换到规划模式，请输入旅游需求。", receive_id_type="open_id")
        self.port.run.assert_not_called()

    def dispatch_text(self, text, user="ou_a", chat="oc_original"):
        payload = {
            "schema": "2.0", "header": {"event_type": "im.message.receive_v1"},
            "event": {
                "sender": {"sender_type": "user", "sender_id": {"open_id": user}},
                "message": {"message_type": "text", "message_id": "om_test", "chat_id": chat,
                            "content": json.dumps({"text": text})},
            },
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            self.bot["event_handler"].do_without_validation(json.dumps(payload).encode())

    def test_text_mode_commands_choose_without_calling_business(self):
        for text, mode, label in [
            ("规划模式", self.Mode.city, "规划"),
            ("规划", self.Mode.city, "规划"),
            ("推荐模式", self.Mode.recommend, "推荐"),
            ("  推荐\n", self.Mode.recommend, "推荐"),
        ]:
            with self.subTest(text=text):
                self.service.states.clear()
                self.send.reset_mock()
                self.dispatch_text(text)
                self.assertEqual(self.service.states.get("ou_a"), mode)
                self.send.assert_called_once_with(
                    "oc_original", f"目前已切换到{label}模式，请输入旅游需求。",
                )
                self.port.run.assert_not_called()

    def test_unselected_user_can_choose_by_text_then_submit_original_question(self):
        question = "我现在导航的漳河小三峡风景区在磁县还是涉县"
        self.dispatch_text(question)
        self.send.assert_called_once_with("oc_original", "请选择规划模式或推荐模式。")
        self.port.run.assert_not_called()
        self.send.reset_mock()
        self.dispatch_text("规划模式")
        self.send.assert_called_once_with("oc_original", "目前已切换到规划模式，请输入旅游需求。")
        self.port.run.assert_not_called()
        self.send.reset_mock()
        self.dispatch_text(question)
        request = self.port.run.call_args.args[0]
        self.assertEqual((request.user_id, request.text), ("ou_a", question))
        self.send.assert_called_once_with("oc_original", "南京三日行程")

    def test_text_command_can_switch_mode_without_changing_other_users(self):
        self.dispatch("recommed", "ou_a")
        self.dispatch("recommed", "ou_b")
        self.dispatch_text("规划")
        self.assertEqual(self.service.states, {"ou_a": self.Mode.city, "ou_b": self.Mode.recommend})
        self.port.run.assert_not_called()

    def test_mode_words_inside_requirement_preserve_original_text(self):
        self.dispatch("Plan")
        text = "  请帮我规划南京三天，推荐几个景点。\n"
        with patch.object(self.service, "handle", wraps=self.service.handle) as handle:
            self.dispatch_text(text)
        self.assertEqual(handle.call_args.kwargs["request"].text, text)
        self.port.run.assert_called_once()
        self.assertEqual(self.service.states["ou_a"], self.Mode.city)

    def test_recommend_menu_saves_mode_without_running_city(self):
        self.dispatch("recommed")
        self.assertEqual(self.service.states["ou_a"], self.Mode.recommend)
        self.assertEqual(self.send.call_args.kwargs["receive_id_type"], "open_id")
        self.port.run.assert_not_called()

    def test_unknown_menu_does_not_overwrite_mode(self):
        self.dispatch("Plan")
        self.send.reset_mock()
        self.dispatch("unknown")
        self.assertEqual(self.service.states["ou_a"], self.Mode.city)
        self.send.assert_not_called()

    def test_users_have_independent_modes(self):
        self.dispatch("Plan", "ou_a")
        self.dispatch("recommed", "ou_b")
        self.assertEqual(self.service.states, {"ou_a": self.Mode.city, "ou_b": self.Mode.recommend})

    def test_invalid_selection_preserves_previous_mode(self):
        self.dispatch("Plan")
        reply = self.service.handle(self.Request("ou_a", None, None, "choose", mode=None))
        self.assertEqual(reply.kind, self.Kind.ERROR)
        self.assertEqual(self.service.states["ou_a"], self.Mode.city)
        self.port.run.assert_not_called()

    def test_followup_message_uses_saved_mode_and_original_chat(self):
        self.dispatch("Plan")
        self.send.reset_mock()
        payload = {
            "schema": "2.0", "header": {"event_type": "im.message.receive_v1"},
            "event": {
                "sender": {"sender_type": "user", "sender_id": {"open_id": "ou_a"}},
                "message": {"message_type": "text", "message_id": "om_test", "chat_id": "oc_original",
                            "content": json.dumps({"text": "南京玩三天"})},
            },
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            self.bot["event_handler"].do_without_validation(json.dumps(payload).encode())
        request = self.port.run.call_args.args[0]
        self.assertEqual((request.user_id, request.text), ("ou_a", "南京玩三天"))
        self.send.assert_called_once_with("oc_original", "南京三日行程")

    def test_unselected_user_cannot_run_planner(self):
        reply = self.service.handle(self.Request("ou_new", "oc_chat", "om_msg", "submit", text="南京玩三天"))
        self.assertEqual(reply.kind, self.Kind.ERROR)
        self.port.run.assert_not_called()

    def test_unknown_action_never_calls_planner(self):
        self.dispatch("Plan")
        reply = self.service.handle(self.Request("ou_a", None, None, "unknown", text="南京玩三天"))
        self.assertEqual(reply.kind, self.Kind.ERROR)
        self.port.run.assert_not_called()

    def test_blank_submit_never_calls_planner(self):
        self.dispatch("Plan")
        reply = self.service.handle(self.Request("ou_a", None, None, "submit", text="   "))
        self.assertEqual(reply.kind, self.Kind.ERROR)
        self.port.run.assert_not_called()

    def test_recommend_submit_does_not_call_city_planner(self):
        self.dispatch("recommed")
        reply = self.service.handle(self.Request("ou_a", None, None, "submit", text="推荐一个目的地"))
        self.assertEqual(reply.mode, self.Mode.recommend.value)
        self.assertIn("尚未接入", reply.text)
        self.port.run.assert_not_called()

    def test_bad_or_failed_city_results_return_error(self):
        self.dispatch("Plan")
        cases = [object(), self.Result(status="completed", text=""), self.Result(status="failed"), self.Result(status="unknown")]
        with patch("agent_practice.sevices.service.logger"):
            for result in cases:
                with self.subTest(result=result):
                    self.port.run.return_value = result
                    reply = self.service.handle(self.Request("ou_a", None, None, "submit", text="南京玩三天"))
                    self.assertEqual(reply.kind, self.Kind.ERROR)
            self.port.run.side_effect = RuntimeError("private-provider-detail")
            reply = self.service.handle(self.Request("ou_a", None, None, "submit", text="南京玩三天"))
            self.assertEqual(reply.kind, self.Kind.ERROR)
            self.assertNotIn("private-provider-detail", reply.text)

    def test_sender_http_destination_matches_id_type(self):
        response = Mock()
        response.json.return_value = {"code": 0}
        with patch.dict(self.namespace, {"get_tenant_access_token": lambda: "fake-token"}), patch.object(self.bot["requests"], "post", return_value=response) as post:
            for destination, kind in [("ou_a", "open_id"), ("oc_chat", "chat_id")]:
                with self.subTest(kind=kind):
                    self.bot["send"](destination, "确认", receive_id_type=kind)
                    self.assertEqual(post.call_args.kwargs["params"], {"receive_id_type": kind})
                    self.assertEqual(post.call_args.kwargs["json"]["receive_id"], destination)


if __name__ == "__main__":
    unittest.main()
