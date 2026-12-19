"""将本地需求 case 适配到 agent_practice，保留真实执行后再交给评分器。

依赖：requirements JSON、context fixture、CityPort 的 callbacks 接口。
产出：含用户对话、节点／LLM／工具 span 的 Trace，以及可选评分和归因报告。
下游：LLM 裁判、本地报告和回归分析。不导入主项目业务，不加载 .env。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from itertools import count
from threading import Event, Thread

from .tracing import json_value
from .deepeval import DeepEvalRecording
from .artifacts import save_json

FIXTURES = Path(__file__).resolve().parents[2] / "evals" / "fixtures"


def load_requirement_case(path, fixtures_root=FIXTURES) -> dict:
    """读取 case 并解引用背景；只允许 fixtures 内的唯一记录，不加载隐藏画像。"""
    raw = Path(path).read_bytes()
    case = json.loads(raw.decode("utf-8-sig"))
    if case.get("schema_version") != "requirement_case_v1":
        raise ValueError("仅支持 requirement_case_v1")
    relative, row_id = case["agent_input"]["context_fixture_ref"].rsplit("#", 1)
    root = Path(fixtures_root).resolve()
    file = (root / relative).resolve()
    if not file.is_relative_to(root):
        raise ValueError("context 引用越出 fixtures")
    rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line.strip()]
    matched = [row for row in rows if str(row["source_trace_id"]) == row_id]
    if len(matched) != 1:
        raise ValueError("context 记录缺失或重复")
    fixture = matched[0]
    if fixture["source_has_context"] and not isinstance(fixture["context"], str):
        raise ValueError("context 必须为文本")
    return {"case": case, "context": fixture["context"] if fixture["source_has_context"] else "",
            "case_sha256": hashlib.sha256(raw).hexdigest(),
            "context_sha256": hashlib.sha256(file.read_bytes()).hexdigest()}


def run_case(path, *, port_factory=None, user_reply=None,
             max_turns=10, fixtures_root=FIXTURES, secrets=(), call_accounting=None, checkpoint=None) -> dict:
    """按 case 运行同一个端口并采集所有轮次；没有模拟器时不冒充完整多轮成绩。

    port_factory 接收 callbacks，测试时注入离线实现；默认延迟使用 CityPort。
    user_reply(question, messages) 仅在等待用户时调用，画像可由其闭包私有持有。
    016 使用 case 给定的一次固定回复，不临时编造或向 Agent 暴露 expected。
    """
    if type(max_turns) is not int or max_turns < 0:
        raise ValueError("max_turns 必须为非负整数，0表示不限轮次")
    prepared = load_requirement_case(path, fixtures_root)
    case, context = prepared["case"], prepared["context"]
    query = case["agent_input"]["request"]["text"]
    recording = DeepEvalRecording(case["case_id"], query, context, secrets=secrets)
    recording.record.update({key: value for key, value in prepared.items() if key != "case" and key != "context"})
    recording.record["case_metadata"] = {
        "split": case["source"]["split"], "policy_id": case["expected"]["policy_id"],
        "label_basis": case["expected"].get("label_basis"),
        "project_scope_review": case["expected"].get("project_scope_review"),
        "capability_scope_version": case["expected"].get("capability_scope_version"),
        "reference_time": case["source"].get("time", ""),
        "input_assembly_version": "context_time_query_v1",
    }
    fixed_reply = case["agent_input"].get("follow_up")
    scripted_turns = list(case["agent_input"].get("scripted_turns", []))
    if case["source"]["split"] == "multi_turn" and user_reply is None:
        recording.record.update(status="unscorable", execution_error="missing_user_simulator")
        trace = recording.snapshot()
        if call_accounting is not None:
            trace["agent_call_accounting"] = call_accounting()
        if user_reply is not None and hasattr(user_reply, "calls"):
            trace["user_simulator_accounting"] = json_value(user_reply.calls, secrets)
        return trace
    if port_factory is None:
        from agent_practice.work.PLAN_API.city_port import CityPort
        port_factory = CityPort
    from agent_practice.work.PLAN_API.PLAN_contrast import CityRequest
    stop_checkpoint = Event()
    checkpoint_thread = None

    def snapshot_state():
        """实时附带Agent和模拟器计数，硬截止的检查点也能区分三类模型调用。"""
        trace = recording.snapshot()
        if call_accounting is not None:
            trace["agent_call_accounting"] = json_value(call_accounting(), secrets)
        if user_reply is not None and hasattr(user_reply, "calls"):
            trace["user_simulator_accounting"] = json_value([dict(item) for item in user_reply.calls], secrets)
        return trace

    def save_checkpoint():
        """定期保存已结束的真实SDK span；采集中的节点明确标记为不完整。"""
        while not stop_checkpoint.wait(10):
            try:
                checkpoint(snapshot_state())
            except Exception as exc:
                recording.record["checkpoint_error"] = type(exc).__name__

    try:
        try:
            callbacks = [recording.start()]
            if checkpoint is not None:
                checkpoint(snapshot_state())
                checkpoint_thread = Thread(target=save_checkpoint, daemon=True)
                checkpoint_thread.start()
            port = port_factory(callbacks=callbacks)
            identity = "eval-" + recording.record["run_id"]
            first_text = "\n\n".join(part for part in (
                "评估参考时间：" + case["source"]["time"] if case["source"].get("time") else "",
                "已知背景：\n" + context if context else "", "用户任务：\n" + query,
            ) if part)
            next_text, visible_text, reply_source = first_text, query, "case_input"
            for turn in range(1, max_turns + 1) if max_turns else count(1):
                recording.add_message("user", visible_text, turn=turn, source=reply_source)
                recording.record["status"] = "running"
                if checkpoint is not None:
                    checkpoint(snapshot_state())
                answer = port.run(CityRequest(user_id=identity, trip_id=identity, text=next_text))
                if answer.status not in {"waiting_user", "completed", "partial", "failed"}:
                    raise ValueError("端口返回未知状态")
                if not isinstance(answer.text, str) or not answer.text.strip():
                    raise ValueError("端口返回空回复")
                recording.add_message("assistant", answer.text, turn=turn, status=answer.status)
                recording.record["status"] = answer.status
                if getattr(answer, "completion_report", None):
                    recording.record["completion_report"] = answer.completion_report
                if answer.status != "waiting_user" and scripted_turns:
                    visible_text = scripted_turns.pop(0)
                    # CityPort closes a graph on terminal output. Replay visible conversation
                    # into the next request so revisions retain their original constraints.
                    dialogue = recording.snapshot()["messages"]
                    next_text = first_text + "\n已有对话：\n" + "\n".join(
                        str(m["role"]) + ": " + str(m["content"]) for m in dialogue
                    ) + "\n用户最新修改：\n" + visible_text
                    reply_source = "case_scripted_turn"
                    continue
                if answer.status != "waiting_user":
                    break
                if fixed_reply and turn <= fixed_reply["maximum_replies"]:
                    next_text = fixed_reply["reply"]
                    reply_source = "case_fixed_reply"
                elif user_reply is not None:
                    try:
                        next_text = user_reply(answer.text, recording.snapshot()["messages"])
                    except Exception as exc:
                        recording.record.update(evaluation_status="user_simulator_failed",
                            user_simulator_error={"error_type": type(exc).__name__,
                                                  "reason": str(exc) if isinstance(exc, ValueError) else "user_reply_unavailable"})
                        break
                    reply_source = "llm_user_simulator" if hasattr(user_reply, "calls") else "injected_user_reply"
                else:
                    break
                if not isinstance(next_text, str) or not next_text.strip():
                    recording.record.update(status="unscorable", execution_error="missing_follow_up")
                    break
                visible_text = next_text
            else:
                recording.record.update(status="unscorable", execution_error="turn_budget_exhausted")
        except Exception as exc:
            recording.record.update(status="unscorable", execution_error=type(exc).__name__)
        trace = snapshot_state()
        if checkpoint is not None:
            checkpoint(trace)
        return trace
    finally:
        stop_checkpoint.set()
        if checkpoint_thread is not None:
            checkpoint_thread.join(timeout=2)
        recording.close()


def evaluate_case(path, judge, *, attribute_errors=False, output_dir=None, **run_options) -> dict:
    """执行、评分并可选归因；可选保存一份完整 JSON，评分不阻断原始证据保存。

    需求覆盖和整条轨迹质量分别报告；通用 unsolve 只评项目边界检查。
    共用过程规则不调用模型；attribute_errors=True 同时启用节点内容审查及归因。
    不擅自设置低分阈值；首错候选与已证实违规分开，不要求人工确认才能运行。
    """
    case = load_requirement_case(path, run_options.get("fixtures_root", FIXTURES))["case"]
    trace = run_case(path, **run_options)
    if output_dir is not None:
        folder = Path(output_dir) / "raw"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "agent-trace.json").write_text(json.dumps(json_value(trace, run_options.get("secrets", ())),
            ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    mode = evaluation_mode(case, trace)
    return evaluate_trace(trace, case["expected"], judge, mode=mode, attribute_errors=attribute_errors,
                          output_dir=output_dir, secrets=run_options.get("secrets", ()))


def evaluation_mode(case, trace):
    """回评与真实执行共用对话量规。"""
    return "multi-turn" if case["source"]["split"] == "multi_turn" or case["agent_input"].get("follow_up") or sum(
        m.get("role") == "user" for m in trace.get("messages", [])) > 1 else "single-turn"


def evaluate_trace(trace, expected, judge, *, mode="single-turn", attribute_errors=False,
                   output_dir=None, secrets=(), saved_prefix=None, full_node_review=False):
    """只评已有脱敏记录，不重跑 Agent；复用同一量规、过程检查和错误归因。

    依赖：真实保存的 Trace、对应 case 判据、显式裁判。产出：新政策下的报告。
    下游：离线回放和获得独立授权后的真实重新评分，原报告不被修改。
    """
    from ..graders.efficiency import efficiency_metrics
    from .tracing import recover_saved_trace
    from ..graders.route_consistency import check_route_totals
    trace = recover_saved_trace(trace)
    from ..graders.diagnostic_report import render_trace_analysis
    report = {"trace": trace, "efficiency": efficiency_metrics(trace), "result_consistency": check_route_totals(trace)}
    if output_dir is not None:
        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        diagnostics = json_value(report['efficiency']['trace_analysis'], secrets)
        (folder / f"{trace['run_id']}.trace-analysis.md").write_text(render_trace_analysis(diagnostics), encoding='utf-8')

    def persist():
        """每个评分阶段落盘，后续异常或截止不抹掉已经返回的成绩。"""
        if output_dir is not None:
            folder = Path(output_dir)
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / f"{trace['run_id']}.json"
            save_json(target, report, secrets=secrets)

    def grade(action, *arguments):
        """单项评分准备异常如实标记无法判断，不阻断其他项目及证据保存。"""
        try:
            return action(*arguments)
        except Exception as exc:
            return {"status": "unscorable", "error": type(exc).__name__, "reason": str(exc)}

    report["requirements"] = grade(judge.evaluate_requirements, trace, expected)
    persist()
    from ..graders.trajectory import run_process_checks
    report["process"] = grade(run_process_checks, trace, judge.policy)
    persist()
    is_boundary = expected["task_kind"] == "unsolvable_boundary_first_response"
    from ..graders.evidence import terminal_replies, diagnosis_span_ids
    has_reply = bool(terminal_replies(trace))
    if saved_prefix is not None:
        if has_reply:
            raise ValueError("不能以旧前缀评分替代最终结果评分")
        report["quality"] = judge.recover_prefix_response(trace, saved_prefix)
    else:
        report["quality"] = {"status": "not_applicable", "reason": "boundary_protocol"} if is_boundary and has_reply else grade(judge.evaluate, trace, mode)
    persist()
    report["attribution"] = {"status": "not_requested"}
    report["node_review"] = {"status": "not_requested"}
    if attribute_errors:
        from ..graders.failure_attribution import FailureAttributor
        node_ids = diagnosis_span_ids(trace, report["process"].get("findings", []), report["quality"],
                                     limit=judge.policy["qualification"]["diagnostic_nodes"])
        report["node_review"] = grade(lambda: judge.review_nodes(trace, full=True) if full_node_review else judge.review_nodes(trace, node_ids))
        persist()
        report["attribution"] = FailureAttributor(judge).analyze(
            trace, {"requirements": report["requirements"], "quality": report["quality"]}, expected,
            process=report["process"], node_review=report["node_review"])
        persist()
    from ..graders.evidence import apply_hallucination_veto
    apply_hallucination_veto(report, judge.policy)
    from ..graders.qualification import qualify, assessment_coverage
    report["qualification"] = qualify(report, expected, judge.policy)
    report["evaluation_coverage"] = assessment_coverage(report, judge.policy)
    report["judge_accounting"] = {"requests": judge.request_count, "input_bytes": judge.input_bytes,
                                   "supplemental_requests": judge.readback_count, "supplemental_bytes": judge.readback_bytes,
                                   "calls": judge.call_records, "limits": judge.policy["judge_limits"]}
    persist()
    return report
