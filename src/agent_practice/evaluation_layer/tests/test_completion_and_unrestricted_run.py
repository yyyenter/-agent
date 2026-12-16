"""离线验证缺口交接、不限次执行及独立进程总截止，不产生真实Agent成绩。

依赖：真实业务节点、评估入口、标准库子进程及固定模型/工具替身。
产出：停止后信息保留和30分钟监督机制的短时回归。下游：真实评估前验收。
"""

import asyncio
import json
from types import SimpleNamespace
import sys

from langchain_core.messages import AIMessage

from agent_practice.work.execution_context import ExecutionContext, RequestLimitReached, current_execution
from agent_practice.work.PLAN_API import Executor_node as executor, compose_node, graph as city_graph
from agent_practice.work.PLAN_API.completion import completion_report, missing_text
from agent_practice.work.PLAN_API.city_port import CityPort
from agent_practice.work.PLAN_API.PLAN_contrast import CityRequest, ComposeInput, TaskAttempt, VerifiedFact
from agent_practice.contracts.errors import ModelQuotaExceededError
from agent_practice.runtime.run_bounded_evaluation import supervise
from agent_practice.evaluation_layer.eval.adapters.travelbench import run_case
from agent_practice.evaluation_layer.eval.graders.llm_judge import TravelBenchJudge
from test_execution_recovery import task, tool_call, tool_runtime
from test_travelbench_adapters import offline_only, work_dir, case_files, ScriptedPort, FakeClient


def test_unfinished_report_keeps_actual_feedback_and_orphan_results():
    """待办保留具体验收条件和最近核验反馈，中途工具成果也不丢失。"""
    goal = task()
    attempt = TaskAttempt(task_id=goal.task_id, execution_status="partial", error_code="tool_error",
                          verification="rejected", feedback="还缺官方行政区代码")
    report = completion_report([goal], [goal], [attempt], stop_reason="request_model_budget",
        retained_results=[{"call_id": "unfinished", "tool": "maps_geo", "data": {"district": "测试县"}}])
    assert report["pending_tasks"][0]["latest_feedback"] == "还缺官方行政区代码"
    assert "官方行政区代码" in missing_text(report)
    assert report["unverified_tool_results"][0]["data"]["district"] == "测试县"


def test_stopping_before_plan_reports_unknown_gaps_honestly():
    """尚无计划时也说明记录边界，不输出空白缺口清单冒充任务完成。"""
    report = completion_report([], [], [], stop_reason="request_timeout")
    assert report["limitations"] and "计划尚未形成" in missing_text(report)


def test_unlimited_context_keeps_counts_without_early_stopping():
    """超过原工具次数、重规划和无进展限制后仍运行，仅总时限可停止。"""
    context = ExecutionContext(tool_limit=0, model_limit=0, http_limit=0, max_replans=-1, no_progress_limit=0)
    attempt = TaskAttempt(task_id="county", execution_status="failed", error_code="tool_error")
    for _ in range(100):
        assert context.enter_plan()
        context.reserve_tool()
        context.begin_attempt()
        context.finish_attempt(attempt)
    assert context.tool_calls == 100 and context.no_progress == 100 and context.stop_reason is None


def test_executor_zero_round_limit_reaches_model_completion(monkeypatch, tool_runtime):
    """十四轮工具查询超过原八轮和默认图步数，但不限次模式可正常完成。"""
    from agent_practice.work.PLAN_API.PLAN_contrast import ExecuteInput
    replies = iter([*(AIMessage(content="", tool_calls=[tool_call(i, keywords=str(i))]) for i in range(14)),
                    AIMessage(content="资料已查完")])

    async def model(messages, tools):
        """提供超过旧限制的固定工具决策。"""
        return next(replies)

    monkeypatch.setattr(executor, "_MAX_ROUNDS", 0)
    monkeypatch.setattr(executor, "call_tools_llm", model)
    result = asyncio.run(executor.aexecutor_node(ExecuteInput(task=task())))
    assert result.attempt.execution_status == "ok" and len(tool_runtime[1]) == 14


def test_hard_stop_includes_missing_conditions_in_user_reply(monkeypatch):
    """预算硬停止后不只说资料不足，而是交付剩余任务及未核验条件。"""
    goal = task()

    async def invoke(state, config):
        """模拟调用前达到明确预算。"""
        raise RequestLimitReached(current_execution().stop("request_model_budget"))

    async def snapshot(config):
        """保留最后一次真实计划。"""
        return SimpleNamespace(values={"original_plan": [goal.model_dump()], "remaining_plan": [goal.model_dump()]})

    async def update(*args, **kwargs):
        """接收安全收尾写回，不模拟新的执行结果。"""

    monkeypatch.setattr(city_graph, "graph", SimpleNamespace(ainvoke=invoke, aget_state=snapshot, aupdate_state=update))
    reply = CityPort().run(CityRequest(user_id="offline", text="核实所属县"))
    assert "核实导航地点所属县" in reply.text and "取得县名及来源" in reply.text
    assert reply.completion_report["stop_reason"] == "request_model_budget"


def test_compose_quota_failure_preserves_verified_facts(monkeypatch):
    """真正的模型额度错误也可无模型收尾，已核验资料不会一起失效。"""
    async def unavailable(*args):
        """模拟明确的提供方额度不足。"""
        raise ModelQuotaExceededError("offline quota")

    monkeypatch.setattr(compose_node, "call_structured_llm", unavailable)
    attempt = TaskAttempt(task_id="county", execution_status="ok", verification="passed",
        verified_facts=[VerifiedFact(source_call_id="source", path=["district"], value="测试县")])
    result = asyncio.run(compose_node.acompose_node(ComposeInput(system_prompt="汇总",
        request=CityRequest(user_id="offline", text="所属县"), history=[attempt], remaining_plan=[task()])))
    assert result.status == "partial" and "测试县" in result.text and result.unverified_items


def test_judge_can_disable_request_and_input_budget():
    """本次实验评分可超过四次及旧字节预算，普通评分默认不变。"""
    judge = TravelBenchJudge(FakeClient(*(["ok"] * 6)), "offline")
    judge.policy["judge_limits"].update(max_requests=0, max_input_bytes=0, max_total_input_bytes=0)
    for _ in range(6):
        assert judge.complete("system", "X" * 60000) == "ok"
    assert judge.request_count == 6


def test_run_case_checkpoints_final_trace(case_files):
    """Agent结束后立即交付原始Trace给检查点，不等待所有裁判完成。"""
    case, fixtures, _ = case_files
    saved = []
    trace = run_case(case, fixtures_root=fixtures, max_turns=0, checkpoint=saved.append,
        port_factory=lambda **kwargs: ScriptedPort(replies=[SimpleNamespace(status="completed", text="完成")], **kwargs))
    assert saved and saved[-1]["messages"][-1]["content"] == "完成"
    assert trace["status"] == "completed"


def test_supervisor_deadline_does_not_depend_on_worker_returning(work_dir):
    """工作进程卡住时父进程仍能截止，并保留待办清单。"""
    (work_dir / "completion.json").write_text(json.dumps({"pending_tasks": [{"goal": "仍缺路线时间"}]}), encoding="utf-8")
    result = supervise([sys.executable, "-c", "import time; time.sleep(10)"], work_dir, 0.15)
    assert result["status"] == "total_deadline_reached" and result["elapsed_seconds"] < 5
    saved = json.loads((work_dir / "completion.json").read_text(encoding="utf-8"))
    assert saved["pending_tasks"][0]["goal"] == "仍缺路线时间" and saved["stop_reason"] == "evaluation_total_deadline"


def test_supervisor_success_preserves_redacted_log(work_dir):
    """正常结束不误报超时，日志写盘前先脱敏。"""
    result = supervise([sys.executable, "-c", "print('offline-secret')"], work_dir, 5,
                        redact=lambda text: text.replace("offline-secret", "[REDACTED]"))
    assert result["status"] == "finished"
    assert (work_dir / "console.log").read_text(encoding="utf-8").strip() == "[REDACTED]"


def test_grading_deadline_does_not_overwrite_agent_stop_reason(work_dir):
    """回评截止继承原任务清单，只标记评分停止，不能伪称Agent因时间耗尽停止。"""
    (work_dir / "completion.json").write_text(json.dumps({"stop_reason": None,
        "pending_tasks": [{"goal": "仍缺路线比较"}]}), encoding="utf-8")
    folder = work_dir / "grading"
    folder.mkdir()
    supervise([sys.executable, "-c", "import time; time.sleep(10)", "--review-trace"], folder, 0.1)
    saved = json.loads((folder / "completion.json").read_text(encoding="utf-8"))
    assert saved["stop_reason"] is None and saved["evaluation_stop_reason"] == "evaluation_total_deadline"
    assert saved["pending_tasks"][0]["goal"] == "仍缺路线比较"


def test_running_trace_prefix_keeps_completed_node_evidence():
    """根图还在执行时，检查点已包含完成节点，不能等整个图结束才有Trace。"""
    from langgraph.graph import START, END, StateGraph
    from agent_practice.evaluation_layer.eval.adapters.deepeval import DeepEvalRecording
    recording = DeepEvalRecording("prefix-progress", "测试请求")
    snapshots = []

    async def first(state):
        """生成一份可被检查点回读的真实节点结果。"""
        return {"original_plan": [task().model_dump()], "remaining_plan": [task().model_dump()]}

    async def second(state):
        """在根图尚未结束时读取真实SDK完成节点。"""
        snapshots.append(recording.snapshot())
        return state

    graph = StateGraph(dict)
    graph.add_node("plan_node", first)
    graph.add_node("executor_node", second)
    graph.add_edge(START, "plan_node")
    graph.add_edge("plan_node", "executor_node")
    graph.add_edge("executor_node", END)
    try:
        callback = recording.start()
        asyncio.run(graph.compile().ainvoke({}, config={"callbacks": [callback]}))
    finally:
        recording.close()
    assert any(s["name"] == "plan_node" for s in snapshots[0]["spans"])
    assert snapshots[0]["observations_complete"] is False


def test_unrestricted_long_trace_index_does_not_reject_large_runs():
    """超过旧24KB骨架上限的轨迹在不限预算模式下仍保留所有稳定span引用。"""
    from agent_practice.evaluation_layer.eval.graders.evidence import execution_view
    trace = {"spans": [{"span_id": f"{i:016x}", "parent_span_id": None, "kind": "tool",
                        "name": "amap__maps_search_detail", "status": "ok", "input": {}, "output": {}}
                       for i in range(350)]}
    view = execution_view(trace, per_span_bytes=430, max_view_bytes=0)
    assert len(view) == 350 and {row["span_id"] for row in view} == {s["span_id"] for s in trace["spans"]}


def test_grading_setup_failure_keeps_report_and_continues(monkeypatch, work_dir):
    """评分输入准备阶段失败也如实落盘，不能让一个局部异常抹掉整份报告。"""
    from agent_practice.evaluation_layer.eval.adapters.travelbench import evaluate_trace
    from test_travelbench_adapters import completed_trace
    judge = TravelBenchJudge(FakeClient(), "offline")
    monkeypatch.setattr(judge, "evaluate_requirements", lambda *args: {"status": "unscorable"})

    def broken(*args):
        """复现本次轨迹索引构建阶段的异常。"""
        raise ValueError("execution_index_exceeds_input_budget")

    monkeypatch.setattr(judge, "evaluate", broken)
    expected = {"task_kind": "solvable_single_turn", "required_checks": [], "veto_checks": []}
    report = evaluate_trace(completed_trace(), expected, judge, output_dir=work_dir)
    assert report["quality"]["error"] == "ValueError"
    assert report["quality"]["reason"] == "execution_index_exceeds_input_budget"
    assert json.loads((work_dir / (report["trace"]["run_id"] + ".json")).read_text(encoding="utf-8")) == report
    diagnostics = work_dir / (report['trace']['run_id'] + '.trace-analysis.md')
    assert diagnostics.exists() and '实际精确重复查询' in diagnostics.read_text(encoding='utf-8')
    assert report['efficiency']['trace_analysis']['schema_version'] == 'trace_diagnostics_v1'


def test_atomic_json_recovers_from_temporary_windows_file_lock(monkeypatch, work_dir):
    """短暂文件占用时保留旧文件并重试替换，最终存档不泄露凭据。"""
    from pathlib import Path
    from agent_practice.evaluation_layer.eval.adapters import artifacts
    target = work_dir / "report.json"
    target.write_text('{"old": true}', encoding="utf-8")
    original = Path.replace
    attempts = []

    def replace(path, destination):
        """前两次模拟Windows文件占用，随后执行真实原子替换。"""
        attempts.append(destination)
        if len(attempts) < 3:
            assert json.loads(target.read_text(encoding="utf-8")) == {"old": True}
            raise PermissionError("offline file lock")
        return original(path, destination)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(artifacts, "sleep", lambda seconds: None)
    artifacts.save_json(target, {"value": "offline-secret"}, secrets=("offline-secret",))
    assert len(attempts) == 3 and "offline-secret" not in target.read_text(encoding="utf-8")
