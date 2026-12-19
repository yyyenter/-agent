"""离线验证迁移后的采集、官方计分、项目判据和归因，不产生 Agent 成绩。

依赖：pytest、真实 LangGraph／LangChain、已安装 DeepEval；裁判响应与 MCP 均固定。
产出：行为回归结果。下游：开发者及离线 CI；禁止加载 .env 和访问外部网络。
"""

import asyncio
import hashlib
import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
import shutil

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph

from agent_practice.evaluation_layer.eval.adapters.deepeval import DeepEvalRecording, finished_deepeval_spans
from agent_practice.evaluation_layer.eval.adapters.travelbench import (
    evaluate_case, load_requirement_case, run_case,
)
from agent_practice.evaluation_layer.eval.graders.failure_attribution import FailureAttributor
from agent_practice.evaluation_layer.eval.graders.llm_judge import (
    DIMENSIONS, TravelBenchJudge, calculate_scores, detect_official_unsolved,
    dimensions_for, load_policy, parse_ratings, summarize_scores,
)
from agent_practice.work.PLAN_API.PLAN_contrast import CityResult


@pytest.fixture(autouse=True)
def offline_only(monkeypatch):
    """在每个测试禁用 dotenv、遥测及真实 HTTP 传输；内存 MockTransport 可用。"""
    for key, value in {
        "DEEPEVAL_DISABLE_DOTENV": "1", "DEEPEVAL_TELEMETRY_OPT_OUT": "1",
        "DEEPEVAL_DISABLE_LEGACY_KEYFILE": "1", "DEEPEVAL_FILE_SYSTEM": "READ_ONLY",
        "CONFIDENT_TRACE_FLUSH": "0",
    }.items():
        monkeypatch.setenv(key, value)
    import dotenv
    import httpx
    import requests

    def forbidden(*args, **kwargs):
        """一旦尝试真实网络或加载 .env，立即使测试失败。"""
        raise AssertionError("离线测试禁止网络和 .env")

    monkeypatch.setattr(dotenv, "load_dotenv", forbidden)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", forbidden)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", forbidden)
    monkeypatch.setattr(requests.Session, "request", forbidden)


class FakeClient:
    """按顺序返回固定裁判输出或异常，保存请求以检查标签隔离。"""

    def __init__(self, *responses):
        """设置无网络响应队列，模拟 OpenAI 客户端的显式调用表面。"""
        self.responses, self.requests = list(responses), []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        """返回下一条响应；未配置的额外调用会直接报错。"""
        self.requests.append(kwargs)
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=value))])


@pytest.fixture
def work_dir():
    """使用项目内 UUID 目录，避开 Windows 沙箱对 pytest 0o700 目录的访问限制。

    清理前验证目标仍是该测试创建的直属 UUID 目录，不删除共享目录。
    """
    root = Path(__file__).resolve().parents[2] / "runtime" / "evaluation-test-artifacts"
    token = uuid4().hex
    folder = root / token
    folder.mkdir(parents=True)
    try:
        yield folder
    finally:
        if folder.resolve().parent != root.resolve() or folder.name != token:
            raise RuntimeError("拒绝清理工作区以外的路径")
        shutil.rmtree(folder)


class ScriptedPort:
    """通过真实 Runnable 回调返回预设结果，验证运行适配而不调用业务模型。"""

    def __init__(self, *, callbacks, replies, requests=None):
        """保存回调与回复脚本；可把实际请求留给测试检查。"""
        self.callbacks, self.replies = callbacks, iter(replies)
        self.requests = requests if requests is not None else []
        self.runnable = RunnableLambda(self.respond)

    def respond(self, request):
        """保留实际可见输入，返回下一轮状态与文本。"""
        self.requests.append(request)
        return next(self.replies)

    def run(self, request):
        """使用框架真实回调发出一条完整执行 span。"""
        return self.runnable.invoke(request, config={"callbacks": self.callbacks})


def xml_ratings(values=("较好", "一般", "优秀")):
    """构造固定裁判输出，分数预期由各测试独立给出。"""
    return "<response>" + "".join(
        f"<{name}><reasoning>已核对实际证据</reasoning><rating>{rating}</rating></{name}>"
        for name, rating in zip(dimensions_for("multi-turn"), values)) + "</response>"


def completed_trace():
    """通过真实 Runnable 和 DeepEval 产生最小执行证据，用于评分器边界测试。"""
    recording = DeepEvalRecording("case-1", "从上海出发", "已知背景")
    try:
        callback = recording.start()
        recording.add_message("user", "从上海出发", turn=1)
        RunnableLambda(lambda value: {"text": "从上海出发，乘地铁到目的地"}).invoke(
            {"text": "从上海出发"}, config={"callbacks": [callback]})
        recording.add_message("assistant", "从上海出发，乘地铁到目的地", turn=1, status="completed")
        recording.record["status"] = "completed"
        return recording.snapshot()
    finally:
        recording.close()


@pytest.fixture
def case_files(work_dir):
    """建立独立的小型 case 与背景，无需把被忽略的大型数据集放入 Git。"""
    fixtures = work_dir / "fixtures"
    fixtures.mkdir()
    (fixtures / "context.jsonl").write_text(json.dumps({
        "source_trace_id": "1", "context": "当前位置上海", "source_has_context": True,
    }, ensure_ascii=False) + "\n", encoding="utf-8")
    case = {
        "schema_version": "requirement_case_v1", "case_id": "offline-1",
        "source": {"split": "single_turn", "time": "2030-01-15 09:00",
                   "source_labels": {"private_label": "不得泄漏的标签"}},
        "agent_input": {"context_fixture_ref": "context.jsonl#1", "request": {"text": "去目的地"}},
        "expected": {"policy_id": "requirement_coverage_v1", "task_kind": "solvable_single_turn",
                     "label_basis": "project_detailed_case_design", "required_checks": [
                         {"id": "route", "stage": "final", "criterion": "给出地铁方案"}], "veto_checks": []},
    }
    path = work_dir / "case.json"
    path.write_text(json.dumps(case, ensure_ascii=False), encoding="utf-8")
    return path, fixtures, case


def test_official_formula_and_meta_weight():
    """独立数值锚点：4、3、5 分，五次调用一次错，元评估四分，最终为 48。"""
    actual = calculate_scores(dict(zip(DIMENSIONS, (4, 3, 5))), 5, 1, 4)
    assert actual["normalized_scores"]["average_score"] == 75
    assert actual["penalized_scores"]["average_score"] == 60
    assert actual["final_scores"]["average_score"] == 48


def test_scripted_revision_replays_visible_context_without_labels(case_files):
    """已完成首轮后仍提交修改，保留资料和对话，不泄漏独立预期。"""
    path, fixtures, case = case_files
    case['agent_input']['scripted_turns'] = ['改成步行，其余条件保留']
    path.write_text(json.dumps(case, ensure_ascii=False), encoding='utf-8')
    requests = []
    trace = run_case(path, fixtures_root=fixtures, port_factory=partial(
        ScriptedPort, replies=[CityResult(status='completed', text='首轮方案'),
                               CityResult(status='completed', text='修改方案')], requests=requests))
    assert len(requests) == 2
    assert '当前位置上海' in requests[1].text
    assert '首轮方案' in requests[1].text
    assert '改成步行' in requests[1].text
    assert '不得泄漏的标签' not in requests[1].text
    assert '给出地铁方案' not in requests[1].text
    assert trace['messages'][-2]['source'] == 'case_scripted_turn'


@pytest.mark.parametrize("calls,errors", [(None, 0), (1, 2), (-1, 0), (True, 0), (1, -1)])
def test_invalid_tool_counts_rejected(calls, errors):
    """工具计数缺失或非法不能得到看似正常的零错误惩罚。"""
    with pytest.raises(ValueError):
        calculate_scores({"planning": 4}, calls, errors)


def test_partial_dimensions_are_not_accepted():
    """阻止官方原实现的缺维度后仍对剩余维度取平均行为。"""
    with pytest.raises(ValueError):
        parse_ratings(xml_ratings(("优秀",)), DIMENSIONS)


def test_duplicate_dimension_rejected():
    """同一维度重复出现时不能任取一项。"""
    text = xml_ratings().replace("</response>", "<presentation><rating>优秀</rating></presentation></response>")
    with pytest.raises(ValueError):
        parse_ratings(text, DIMENSIONS)


def test_judge_failure_is_retained_in_summary():
    """裁判故障保留分母与失败数，不伪装成 Agent 零分或直接丢弃。"""
    client = FakeClient(ConnectionError("offline failure"), xml_ratings())
    judge = TravelBenchJudge(client, "offline-judge")
    failed = judge.evaluate(completed_trace())
    passed = judge.evaluate(completed_trace())
    assert failed["status"] == "unscorable"
    summary = summarize_scores([failed, passed])
    assert summary["total_count"] == 2 and summary["unscorable_count"] == 1
    assert summary["by_mode"]["single-turn"]["final_average_scores_100"]["average_score"] == 75


def test_actual_tools_replace_official_tool_library():
    """裁判只能看到实际工具契约，不能按官方固定工具库误判项目。"""
    trace = completed_trace()
    trace["available_tools"] = [{"name": "project_route", "parameters": {}}]
    client = FakeClient(xml_ratings())
    assert TravelBenchJudge(client, "offline").evaluate(trace)["status"] == "scored"
    prompt = client.requests[0]["messages"][1]["content"]
    assert "project_route" in prompt and '"name": "travel_search_flights"' not in prompt


@pytest.mark.parametrize("name,expected_sha", [
    ("META_JUDGE_PROMPT", "a36da6893971ae1c24e86403d6b5cdc3ab9e1c336ab973c3a842e08278e26479"),
    ("META_JUDGE_SYSTEM_PROMPT", "965f199ffc825eebc72f4caa549df90cfd2cae50b303397c0b6088cf7d6002fd"),
    ("PROMPT_MULTI_TURN_REASONING", "873f2f28fda2bac29c568bff553c2317f9affd33fd0f45878e7a9ec2f26f33c7"),
    ("PROMPT_SINGLE_TURN_REASONING", "a15fc7f9b1c4c5a65738674e9ecb792f32851b3b192aca0686df126e977a9866"),
    ("SYSTEM_PROMPT", "bc429c7de5ea1d552c047985310543ed730579cb444da4746d3d1631579c6e2a"),
])
def test_official_prompt_snapshot_is_preserved(name, expected_sha):
    """固定已从官方源码独立核对的指纹，项目适配不能悄悄改写上游原文。"""
    assert hashlib.sha256(load_policy()["prompts"][name].encode("utf-8")).hexdigest() == expected_sha


def test_project_semantics_reach_quality_and_meta_judge():
    """主裁判和元裁判均须区分内部输出、正常追问中断、实际工具及原样本时间。"""
    trace = completed_trace()
    trace["case_metadata"] = {"reference_time": "2030-01-15 09:00"}
    meta = "<meta_evaluation><reasoning>证据完整</reasoning><rating>较好</rating></meta_evaluation>"
    client = FakeClient(xml_ratings(), meta)
    result = TravelBenchJudge(client, "offline", enable_meta_judge=True).evaluate(trace)
    assert result["status"] == "scored" and len(client.requests) == 2
    for request in client.requests:
        system, user = request["messages"]
        assert "agent_practice_trace_v1" in system["content"]
        assert "GraphInterrupt" in system["content"]
        assert "不是已经向用户交付的最终答案" in system["content"]
        assert "工具契约" in system["content"]
        assert '"reference_time": "2030-01-15 09:00"' in user["content"]
        assert '"user_dialogue"' in user["content"] and '"execution_spans"' in user["content"]
    assert result["rubric_source"]["blob_sha"] == "66b99cd4497860080cb6e85d14892198b5d8c57e"


def test_prompt_fingerprint_includes_system_adaptation():
    """项目语义说明变化时，完整请求指纹必须变化，避免同哈希对应不同评分条件。"""
    trace = completed_trace()
    judge = TravelBenchJudge(FakeClient(xml_ratings(), xml_ratings()), "offline")
    before = judge.evaluate(trace)["prompt_sha256"]
    judge.policy["prompts"]["PROJECT_TRACE_GUIDANCE"] += "\n附加评审规则"
    after = judge.evaluate(trace)["prompt_sha256"]
    assert before != after


def test_multi_turn_meta_score_and_failure_are_distinguished():
    """四维与元评估的计算有独立数值锚点；元评估失败不混入可比分数。"""
    trace = completed_trace()
    trace.update(tool_calls_count=5, tool_errors=1)
    meta = "<meta_evaluation><reasoning>引用完整</reasoning><rating>较好</rating></meta_evaluation>"
    judge = TravelBenchJudge(FakeClient(xml_ratings(("较好", "一般", "优秀", "较好")), meta),
                            "offline", enable_meta_judge=True)
    assert judge.evaluate(trace, "multi-turn")["final_scores"]["average_score"] == 48
    broken = TravelBenchJudge(FakeClient(xml_ratings(), "invalid xml"), "offline", enable_meta_judge=True)
    result = broken.evaluate(trace)
    assert result["status"] == "unscorable" and result["error"] == "meta_judge_unscorable"
    assert result["penalized_scores"]["average_score"] == 60


def test_incomplete_evidence_makes_no_model_request():
    """没有实际执行 Span 时不交给裁判强行打分。"""
    recording = DeepEvalRecording("unfinished", "query")
    client = FakeClient()
    assert TravelBenchJudge(client, "offline").evaluate(recording.snapshot())["status"] == "unscorable"
    assert client.requests == []


def test_context_loaded_but_labels_not_sent_to_agent(case_files):
    """验证真实背景注入和 expected／来源标签隔离。"""
    path, fixtures, _ = case_files
    requests = []
    factory = partial(ScriptedPort, replies=[CityResult("completed", "地铁方案")], requests=requests)
    trace = run_case(path, fixtures_root=fixtures, port_factory=factory)
    assert trace["status"] == "completed" and trace["observations_complete"]
    assert "当前位置上海" in requests[0].text and "2030-01-15" in requests[0].text
    assert "criterion" not in requests[0].text and "不得泄漏的标签" not in requests[0].text


def test_fixture_escape_rejected(case_files):
    """背景引用不得越出 fixtures 读取任意本地文件。"""
    path, fixtures, case = case_files
    case["agent_input"]["context_fixture_ref"] = "../outside.jsonl#1"
    path.write_text(json.dumps(case), encoding="utf-8")
    with pytest.raises(ValueError, match="越出"):
        load_requirement_case(path, fixtures)


def test_missing_multi_turn_simulator_is_not_a_single_turn_score(case_files):
    """没有用户模拟器时不把多轮需求降格成一次回复宣称已评估。"""
    path, fixtures, case = case_files
    case["source"]["split"] = "multi_turn"
    path.write_text(json.dumps(case), encoding="utf-8")
    trace = run_case(path, fixtures_root=fixtures)
    assert trace["status"] == "unscorable" and trace["execution_error"] == "missing_user_simulator"


def test_fixed_follow_up_preserves_session_and_repeated_question(case_files):
    """016 式补充只发一次；之后仍追问是可评估的业务错误，不是假环境错误。"""
    path, fixtures, case = case_files
    case["agent_input"]["follow_up"] = {"maximum_replies": 1, "reply": "我不知道目的地"}
    path.write_text(json.dumps(case), encoding="utf-8")
    requests = []
    factory = partial(ScriptedPort, replies=[CityResult("waiting_user", "目的地在哪？"),
                                           CityResult("waiting_user", "再说下目的地？")], requests=requests)
    trace = run_case(path, fixtures_root=fixtures, port_factory=factory)
    assert len(requests) == 2 and requests[0].trip_id == requests[1].trip_id
    assert requests[1].text == "我不知道目的地"
    assert trace["status"] == "waiting_user" and "execution_error" not in trace


def test_requirement_evidence_and_failure_precedence():
    """已证明的需求失败优先于另一项无法评分；不存在的引用必须拒绝。"""
    expected = {"policy_id": "v1", "required_checks": [
        {"id": "a", "stage": "final", "criterion": "条件 A"},
        {"id": "b", "stage": "final", "criterion": "条件 B"}], "veto_checks": []}
    checks = [{"kind": "required_checks", "id": "a", "verdict": "fail", "evidence": "乘地铁", "reason": "遗漏条件"},
              {"kind": "required_checks", "id": "b", "verdict": "unscorable", "evidence": "", "reason": "证据不足"}]
    client = FakeClient(json.dumps({"checks": checks}))
    assert TravelBenchJudge(client, "offline").evaluate_requirements(completed_trace(), expected)["status"] == "fail"
    checks[0]["evidence"] = "实际不存在的句子"
    invalid = TravelBenchJudge(FakeClient(json.dumps({"checks": checks})), "offline")
    assert invalid.evaluate_requirements(completed_trace(), expected)["status"] == "unscorable"


def test_empty_checklist_does_not_pass_without_evidence():
    """没有检查项不能空集通过，也不应发出无意义裁判请求。"""
    client = FakeClient()
    result = TravelBenchJudge(client, "offline").evaluate_requirements(completed_trace(), {"policy_id": "v1"})
    assert result["status"] == "unscorable" and client.requests == []


def test_secret_redaction_preserves_snapshots_and_missing_tokens():
    """凭据键和指定值均脱敏；输入快照不随原字典变化，不捏造 token 数据。"""
    recording = DeepEvalRecording("redaction", "query", secrets=("test-secret",))
    value = {"api_key": "key", "text": "test-secret", "city": "上海"}
    try:
        callback = recording.start()
        RunnableLambda(lambda value: {"ok": True}).invoke(value, config={"callbacks": [callback]})
        value["city"] = "南京"
        saved = recording.snapshot()["spans"][0]
    finally:
        recording.close()
    assert saved["input"] == {"api_key": "[REDACTED]", "text": "[REDACTED]", "city": "上海"}
    assert "input_token_count" not in saved["metadata"]


def test_official_unsolved_preserves_its_first_message_limitation():
    """保留官方语义并显式暴露局限，不把它称为项目最终边界判定。"""
    assert detect_official_unsolved([{"role": "assistant", "content": "[Unsolved]"}]) == 1
    assert detect_official_unsolved([{"role": "assistant", "content": "", "tool_calls": [{}]},
                                    {"role": "assistant", "content": "[Unsolved]"}]) == 0


def test_attribution_requires_real_span_and_quote():
    """拒绝裁判编造的定位和证据；真实定位也只标记为待验证原因假设。"""
    trace = completed_trace()
    answer = {"category": "answer_omission_or_hallucination", "first_error_span_id": trace["spans"][0]["span_id"],
              "evidence": "乘地铁", "reason": "条件未覆盖", "impact": "最终需求遗漏", "confidence": 0.8}
    valid = FailureAttributor(TravelBenchJudge(FakeClient(json.dumps(answer)), "offline")).analyze(trace, {})
    assert valid["status"] == "attributed" and valid["causal_status"] == "hypothesis"
    answer["first_error_span_id"] = "invented"
    invalid = FailureAttributor(TravelBenchJudge(FakeClient(json.dumps(answer)), "offline")).analyze(trace, {})
    assert invalid["status"] == "unscorable"


def test_report_round_trip(case_files, work_dir):
    """贯通加载、实际回调、需求判定、轨迹计分和完整 JSON 保存。"""
    path, fixtures, _ = case_files
    checks = {"checks": [{"kind": "required_checks", "id": "route", "verdict": "pass",
                          "evidence": "地铁方案", "reason": "满足需求"}]}
    judge = TravelBenchJudge(FakeClient(json.dumps(checks), xml_ratings()), "offline")
    report = evaluate_case(path, judge, fixtures_root=fixtures, output_dir=work_dir / "reports",
                           port_factory=partial(ScriptedPort, replies=[CityResult("completed", "地铁方案")]))
    saved = json.loads(next((work_dir / "reports").glob("*.json")).read_text(encoding="utf-8"))
    assert saved == report and saved["requirements"]["status"] == "pass"
    assert saved["quality"]["final_scores"]["average_score"] == 75
    assert saved["trace"]["recording_backend"] == "deepeval"
    assert all(span["source"] == "deepeval" for span in saved["trace"]["spans"])
    assert saved["quality"]["policy_sha256"] == load_policy()["sha256"]
    prompt = judge.client.requests[1]["messages"][1]["content"]
    assert all(span["span_id"] in prompt for span in saved["trace"]["spans"])


def test_real_openai_sdk_with_in_memory_transport():
    """用真实 OpenAI SDK 验证请求与响应适配，HTTP 在内存完成。"""
    import httpx
    from openai import OpenAI

    def reply(request):
        """提供 OpenAI 兼容的离线响应，不访问任何服务器。"""
        assert json.loads(request.content)["temperature"] == 0
        return httpx.Response(200, json={"id": "offline", "object": "chat.completion", "created": 0,
            "model": "offline", "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": xml_ratings()}}]})

    with httpx.Client(transport=httpx.MockTransport(reply)) as transport:
        with OpenAI(api_key="offline-test-key", base_url="https://offline.invalid/v1", http_client=transport) as client:
            assert TravelBenchJudge(client, "offline").evaluate(completed_trace())["status"] == "scored"


def test_real_graph_model_and_mcp_attempts_are_nested():
    """真实图与模型回调记录每次 MCP 尝试，恢复后的错误仍可查，原始资料不截断。"""
    from agent_practice.work.PLAN_API.Executor_node import _call_tool_once
    recording = DeepEvalRecording("nested", "query", secrets=("secret-value",))
    counter = []

    async def call_tool(name, args):
        """第一次模拟超时，第二次返回超出业务压缩阈值的原始资料。"""
        counter.append(name)
        if len(counter) == 1:
            raise asyncio.TimeoutError()
        return SimpleNamespace(is_error=False, structured_content={"raw": "X" * 16000}, content=[])

    group = SimpleNamespace(call_tool=call_tool, tools={"route": SimpleNamespace(description="路线查询", input_schema={})})
    model = FakeListChatModel(responses=["执行结束"])

    async def node(state):
        """在图节点内实际走通模型与 MCP 观测接口。"""
        await model.ainvoke("内部提示，不是最终用户回答")
        await _call_tool_once(group, "route", {"city": "上海"}, None)
        await _call_tool_once(group, "route", {"city": "上海"}, None)
        return {"answer": "完成"}

    graph = StateGraph(dict)
    graph.add_node("plan_node", node)
    graph.add_edge(START, "plan_node")
    graph.add_edge("plan_node", END)
    try:
        callback = recording.start()
        asyncio.run(graph.compile().ainvoke({}, config={"callbacks": [callback]}))
        recording.record["status"] = "completed"
        trace = recording.snapshot()
    finally:
        recording.close()
    assert trace["observations_complete"], trace["collection_errors"]
    assert trace["tool_calls_count"] == 2 and trace["tool_errors"] == 1
    assert any(span["kind"] == "llm" for span in trace["spans"])
    attempts = [s for s in trace["spans"] if s["metadata"].get("evaluation_mcp_attempt")]
    assert len(attempts[1]["output"]["data"]["raw"]) == 16000
    assert all(s["parent_span_id"] for s in attempts)


def test_actual_city_port_preserves_callbacks_and_interrupt_resume(monkeypatch):
    """真实 CityPort 在两次事件循环中传递回调，并恢复同一旅程的追问状态。"""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import interrupt
    from agent_practice.work.PLAN_API.PLAN_contrast import CityRequest, CityState, UserQuestion
    from agent_practice.work.PLAN_API.city_port import CityPort

    async def ask(state):
        """仅在内存请求一次用户输入，恢复后直接返回交付结果。"""
        answer = interrupt(UserQuestion(question_id="offline-question", field="destination", text="目的地在哪？").model_dump(mode="json"))
        return {"status": "completed", "final_output": answer["text"]}

    builder = StateGraph(CityState)
    builder.add_node("ask_user_node", ask)
    builder.add_edge(START, "ask_user_node")
    builder.add_edge("ask_user_node", END)
    offline_graph = builder.compile(checkpointer=InMemorySaver())
    monkeypatch.setitem(sys.modules, "agent_practice.work.PLAN_API.graph", SimpleNamespace(graph=offline_graph))
    recording = DeepEvalRecording("port-resume", "路线请求")
    try:
        port = CityPort(callbacks=[recording.start()])
        first = port.run(CityRequest(user_id="offline", trip_id="one", text="路线请求"))
        second = port.run(CityRequest(user_id="offline", trip_id="one", text="上海"))
        snapshot = recording.snapshot()
    finally:
        recording.close()
    assert first.status == "waiting_user" and second.status == "completed"
    assert second.text == "上海"
    assert snapshot["observations_complete"], snapshot["collection_errors"]
    assert any(s["status"] == "interrupted" for s in snapshot["spans"])


def test_deepeval_callback_records_real_local_spans():
    """使用真实 DeepEval 4.3.7 记录本地图与模型 span，不挂任何评分指标。"""
    model = FakeListChatModel(responses=["本地回复"])
    from agent_practice.work.PLAN_API.Executor_node import _call_tool_once

    async def call_tool(name, args):
        """在内存中模拟 MCP 的已解析返回。"""
        return SimpleNamespace(is_error=False, structured_content={"city": "上海"}, content=[])

    group = SimpleNamespace(call_tool=call_tool, tools={"route": SimpleNamespace(description="路线查询", input_schema={})})

    async def node(state):
        """让真实图、模型和工具回调仅经过 DeepEval 采集。"""
        output = await model.ainvoke("本地输入")
        await _call_tool_once(group, "route", {"city": "上海"}, None)
        return {"answer": output.content}

    recording = DeepEvalRecording("deepeval-local", "本地输入")
    graph = StateGraph(dict)
    graph.add_node("plan_node", node)
    graph.add_edge(START, "plan_node")
    graph.add_edge("plan_node", END)
    try:
        callback = recording.start()
        output = asyncio.run(graph.compile().ainvoke({}, config={"callbacks": [callback]}))
        snapshot = recording.snapshot()
        spans = finished_deepeval_spans()
        assert snapshot["observations_complete"], snapshot["collection_errors"]
        assert snapshot["tool_calls_count"] == 1
        native_ids = {format(span.context.span_id, "016x") for span in spans}
        assert {span["span_id"] for span in snapshot["spans"]} == native_ids
        assert all(span["source"] == "deepeval" for span in snapshot["spans"])
    finally:
        recording.close()
    assert output["answer"] == "本地回复"
    assert finished_deepeval_spans() == ()
    span = next(span for span in spans if "gen_ai.input.messages" in span.attributes)
    inputs = json.loads(span.attributes["gen_ai.input.messages"])
    outputs = json.loads(span.attributes["gen_ai.output.messages"])
    assert inputs[0]["parts"][0]["content"] == "本地输入"
    assert outputs[0]["parts"][0]["content"] == "本地回复"
    assert any(span.name == "plan_node" for span in spans)
    assert any(span.name == "route" and span.parent is not None for span in spans)


def test_sequential_cases_have_disjoint_sdk_evidence():
    """连续运行不混入上一条 case，且每次关闭后清空 exporter。"""
    first, second = completed_trace(), completed_trace()
    assert first["observations_complete"] and second["observations_complete"]
    assert {s["source_trace_id"] for s in first["spans"]}.isdisjoint(s["source_trace_id"] for s in second["spans"])
    assert finished_deepeval_spans() == ()


@pytest.mark.parametrize("failure", [KeyboardInterrupt, asyncio.CancelledError])
def test_cancelled_case_releases_sdk_session(case_files, failure):
    """取消或键盘中断正常向外传播，后续 case 仍能启动且不继承残留 Span。"""
    path, fixtures, _ = case_files

    def interrupted_run(request):
        """在已开始的真实 Runnable 内取消，检验 SDK 未结束状态能否正确收尾。"""
        raise failure()

    def interrupted_port(*, callbacks):
        """提供会触发框架错误回调的端口，不在初始化时直接中断。"""
        runnable = RunnableLambda(interrupted_run)
        return SimpleNamespace(run=lambda request: runnable.invoke(request, config={"callbacks": callbacks}))

    with pytest.raises(failure):
        run_case(path, fixtures_root=fixtures, port_factory=interrupted_port)
    assert completed_trace()["observations_complete"]


def test_parallel_case_is_rejected_without_releasing_owner():
    """串行限制须明确报错，失败会话不能解锁另一条活动会话。"""
    first, second = DeepEvalRecording("first", "query"), DeepEvalRecording("second", "query")
    try:
        first.start()
        with pytest.raises(RuntimeError, match="已有活动"):
            second.start()
        second.close()
        with pytest.raises(RuntimeError, match="已有活动"):
            second.start()
    finally:
        first.close()
    assert completed_trace()["observations_complete"]


def test_duplicate_policy_blocks_are_rejected(work_dir):
    """规则缺损或重复须在加载时失败，不能静默采用其中一份。"""
    source = Path(__file__).resolve().parents[1] / "evals/policies/travelbench_adapted_v1.md"
    path = work_dir / "policy.md"
    path.write_text(source.read_text(encoding="utf-8") + '\n<!-- policy:SYSTEM_PROMPT -->\n```text\nduplicate\n```', encoding="utf-8")
    with pytest.raises(ValueError, match="缺失、重复"):
        load_policy(path)


def test_advertised_model_tools_are_kept_without_execution():
    """即使模型没有调用工具，实际提供给模型的工具契约仍须进入 SDK 证据。"""
    recording = DeepEvalRecording("advertised-tools", "路线请求")
    tools = [{"type": "function", "function": {"name": "route", "description": "查询路线",
                                              "parameters": {"type": "object", "properties": {}}}}]
    model = FakeListChatModel(responses=["请补充目的地"])
    try:
        callback = recording.start()
        RunnableLambda(lambda value: model.invoke(value, tools=tools)).invoke(
            "路线请求", config={"callbacks": [callback]})
        trace = recording.snapshot()
    finally:
        recording.close()
    assert trace["observations_complete"], trace["collection_errors"]
    assert trace["available_tools"] == tools
    assert trace["tool_calls_count"] == 0
    assert next(s for s in trace["spans"] if s["kind"] == "llm")["metadata"]["tool_definitions"] == tools


def test_sdk_content_loss_is_recovered_before_prefix_review():
    """SDK 本身仍裁剪，但同 span 原始内容附件保留完整正文，评分失败不造分。"""
    recording = DeepEvalRecording("oversized", "query")
    try:
        callback = recording.start()
        RunnableLambda(lambda value: {"raw": "X" * 100000}).invoke(
            {"query": "query"}, config={"callbacks": [callback]})
        recording.record["status"] = "completed"
        trace = recording.snapshot()
    finally:
        recording.close()
    assert trace["observations_complete"] and not trace["sdk_observations_complete"]
    assert trace["sdk_content_recovered_span_ids"]
    assert trace["spans"][0]["output"]["raw"] == "X" * 100000
    client = FakeClient()
    assert TravelBenchJudge(client, "offline").evaluate(trace)["status"] == "unscorable"
    assert len(client.requests) == 1


def test_agent_exception_preserves_native_error_and_releases_session(case_files):
    """执行中故障保留 SDK 错误 Span，后续案例可以继续运行。"""
    path, fixtures, _ = case_files

    def crash(value):
        """在真实 Runnable 内模拟 Agent 运行故障。"""
        raise ValueError("offline execution failed")

    def failing_port(*, callbacks):
        """将标准端口替换为会实际发出框架错误回调的离线实现。"""
        runnable = RunnableLambda(crash)
        return SimpleNamespace(run=lambda request: runnable.invoke(request, config={"callbacks": callbacks}))

    trace = run_case(path, fixtures_root=fixtures, port_factory=failing_port)
    assert trace["status"] == "unscorable" and trace["execution_error"] == "ValueError"
    assert any(span["status"] == "error" and span["error"] for span in trace["spans"])
    assert completed_trace()["observations_complete"]


def test_environment_profile_is_private(case_files):
    from agent_practice.evaluation_layer.eval.adapters.user_simulator import load_simulator_profile

    path, fixtures, case = case_files
    case["environment_input"] = {"user_profile_fixture_ref": "profiles.jsonl#1"}
    path.write_text(json.dumps(case), encoding="utf-8")
    (fixtures / "profiles.jsonl").write_text(json.dumps(
        {"source_trace_id": "1", "user_profile": "模拟器专用信息"}), encoding="utf-8")
    profile = load_simulator_profile(path, fixtures)
    assert profile["private_profile"] == "模拟器专用信息"
    assert "expected" not in profile
    requests = []
    run_case(path, fixtures_root=fixtures, port_factory=partial(
        ScriptedPort, requests=requests, replies=[CityResult("completed", "已处理")]))
    assert "模拟器专用信息" not in requests[0].text


def test_316_synthetic_context_separate_from_original():
    from agent_practice.evaluation_layer.eval.adapters.user_simulator import load_simulator_profile

    root = Path(__file__).resolve().parents[1] / "evals/datasets/requirements"
    original, variant = root / "multi_turn/316.json", root / "synthetic_search/316.json"
    if not original.exists():
        pytest.skip("未安装 TravelBench 数据")
    base, extra = load_requirement_case(original), load_requirement_case(variant)
    assert base["case"]["expected"] == extra["case"]["expected"]
    assert "旅游学校" not in base["context"]
    profile = load_simulator_profile(variant)
    assert profile["private_profile"] and profile["known_context"] == extra["context"]
    requests = []
    trace = run_case(variant, user_reply=lambda *_: "不知道", port_factory=partial(
        ScriptedPort, requests=requests, replies=[CityResult("completed", "已处理")]))
    assert trace["case_id"] == "synthetic_search_316_requirements"
    assert base["context"] in requests[0].text and "旅游学校(地铁站)" in requests[0].text
    assert "常驻城市" not in requests[0].text
    assert extra["case"]["source"]["original_intent"] not in requests[0].text
