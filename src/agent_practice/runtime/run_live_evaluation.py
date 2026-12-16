"""按用户明确请求真实运行一条需求 case，保存脱敏轨迹、评分和裁判调用。

依赖：现有项目配置、模型/MCP、DeepEval 和评估适配器；只在 main 中读取凭据。
产出：runtime/evaluation-runs/ 下本次独立目录。下游：用户查看实际记录和评分。
不修改配置，不把无法评分伪装成零分；导入本文件不会执行真实请求。
"""

import json
import os
import argparse
from math import isfinite
from urllib.parse import urlsplit
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from time import monotonic, time
from threading import Lock
from unittest.mock import patch
from uuid import uuid4


class AgentCallBudgetExceeded(RuntimeError):
    """仅终止本次评估的额外模型请求，不改变正常运行进程的业务策略。"""


class AgentCallBudget:
    """计数本次 Agent 的逻辑调用及 HTTP 尝试，评分器使用独立客户端不计入。

    HTTP 次数指已放行给传输层的尝试，不等于提供方接受或计费次数。
    仅在 attach 作用域内包装实际客户端，始终调用原模型，不返回模拟答案。
    """

    def __init__(self, max_calls=0, *, save=None):
        """默认只统计；显式正数同时限制逻辑调用和HTTP尝试。save不接收消息正文。"""
        if type(max_calls) is not int or max_calls < 0:
            raise ValueError("max_calls 必须为非负整数；0表示只统计")
        self.limit = max_calls
        self.save = save
        self.calls = []
        self.http_attempts = []
        self.stop_reason = None
        self.current_call = ContextVar("live_evaluation_call", default=None)

    def snapshot(self):
        """返回便于分别核对逻辑调用、真实传输尝试及 SDK 重试的运行数据。"""
        return {"limit": self.limit, "logical_calls": len(self.calls), "http_attempts": len(self.http_attempts),
                "stop_reason": self.stop_reason, "calls": self.calls, "requests": self.http_attempts}

    def _save(self):
        """将当前计数写到本次目录，异常或预算停止也保留此前数据。"""
        if self.save:
            self.save(self.snapshot())

    async def before_http(self, request):
        """实际发送之前计数，达到上限就拒绝放行；不保存凭据、URL 查询或请求正文。"""
        if self.limit and len(self.http_attempts) >= self.limit:
            self.stop_reason = "agent_http_attempt_budget"
            self._save()
            raise AgentCallBudgetExceeded(self.stop_reason)
        self.http_attempts.append({"index": len(self.http_attempts) + 1, "logical_call": self.current_call.get(),
                                   "method": request.method, "host": request.url.host, "status_code": None})
        self._save()

    async def after_http(self, response):
        """记录提供方 HTTP 状态，不记录认证头或响应中的潜在凭据信息。"""
        if self.http_attempts:
            self.http_attempts[-1]["status_code"] = response.status_code
            self._save()

    @contextmanager
    def attach(self, api):
        """包装现有 _invoke_model 与 _build_llm，退出后还原，不修改业务源码或代理。"""
        original_invoke, original_build = api._invoke_model, api._build_llm

        async def invoke(model, messages):
            """记录一次逻辑调用，包含成功或失败；预算耗尽后不再访问模型。"""
            if self.limit and (len(self.calls) >= self.limit or len(self.http_attempts) >= self.limit):
                self.stop_reason = self.stop_reason or "agent_logical_call_budget"
                self._save()
                raise AgentCallBudgetExceeded(self.stop_reason)
            from langgraph.config import get_config
            try:
                metadata = get_config().get("metadata", {})
            except RuntimeError:
                metadata = {}
            item = {"index": len(self.calls) + 1, "status": "running", "node": metadata.get("langgraph_node"),
                    "checkpoint_ns": metadata.get("langgraph_checkpoint_ns")}
            self.calls.append(item)
            token = self.current_call.set(item["index"])
            self._save()
            print(f"Agent model call {item['index']}/{self.limit or 'unlimited'}: {item['node']}", flush=True)
            started = monotonic()
            try:
                output = await original_invoke(model, messages)
                item["status"] = "completed"
                return output
            except BaseException as exc:
                item.update(status="failed", error_type=type(exc).__name__)
                raise
            finally:
                item["duration_seconds"] = round(monotonic() - started, 3)
                self.current_call.reset(token)
                self._save()

        def build(http_client):
            """给当前模型自己的 HTTP 客户端添加钩子，包含 SDK 内部每次重试。"""
            http_client.event_hooks["request"].append(self.before_http)
            http_client.event_hooks["response"].append(self.after_http)
            return original_build(http_client)

        with patch.object(api, "_invoke_model", invoke), patch.object(api, "_build_llm", build):
            yield self


def main():
    """分开读取 Agent 与裁判配置，运行指定需求案例或回评，默认关闭元裁判。"""
    from dotenv import dotenv_values

    parser = argparse.ArgumentParser(description="真实运行指定需求案例，或诊断已保存的轨迹")
    parser.add_argument("--case", type=Path, help="requirements目录内的case路径，默认single_turn/005.json")
    parser.add_argument("--review-prefix", type=Path)
    parser.add_argument("--review-trace", type=Path)
    parser.add_argument("--full-node-review", action="store_true", help="仅历史Trace回评：分批审查所有业务节点")
    parser.add_argument("--reuse-judge-responses-from", type=Path, action="append", help="同一源报告的旧回评目录，可重复指定；仅复用模型和完整输入完全一致的成功返回")
    parser.add_argument("--reuse-prefix-response", action="store_true", help="回评时只重新解析已保存的前缀回答，节省同一评分请求")
    parser.add_argument("--expected-model-host",
                        help="真实运行 Agent 时已核对的模型域名；只回评时不需要")
    parser.add_argument("--expected-judge-host", default="open.bigmodel.cn",
                        help="已核对的裁判域名，默认使用智谱官方接口")
    parser.add_argument("--judge-budget", type=int, default=4)
    parser.add_argument("--judge-timeout", type=float, default=0, help="裁判单次请求超时秒数；默认0表示等待完成")
    parser.add_argument("--unrestricted", action="store_true", help="仅本次关闭执行次数及评分输入预算，裁判仍保留次数上限；可选总截止，不提供则持续运行并由外部监督")
    parser.add_argument("--deadline-unix", type=float)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not 1 <= args.judge_budget <= (40 if args.review_trace else 4) or args.review_prefix and args.review_trace:
        parser.error("真实Agent裁判预算须为1至4，历史Trace回评须为1至40；两种回放模式不能同时使用")
    if args.full_node_review and not args.review_trace:
        parser.error("完整节点审查只用于 --review-trace")
    if args.reuse_judge_responses_from and not args.review_trace:
        parser.error("裁判响应复用只用于 --review-trace")
    if args.reuse_prefix_response and not args.review_trace:
        parser.error("复用前缀回答仅适用于 --review-trace")
    if not isfinite(args.judge_timeout) or args.judge_timeout < 0:
        parser.error("裁判超时必须为非负有限秒数；0表示不设时限")
    judge_timeout = args.judge_timeout or None
    if args.deadline_unix is not None and (not isfinite(args.deadline_unix) or args.deadline_unix <= time()):
        parser.error("指定的总截止时间必须为未来的有限时间；不提供则不设总截止")

    root = Path(__file__).resolve().parents[3]
    datasets_root = root / "src/agent_practice/evaluation_layer/evals/datasets/requirements"
    case_path = (args.case or datasets_root / "single_turn/005.json").resolve()
    if not case_path.is_relative_to(datasets_root.resolve()) or not case_path.is_file():
        raise ValueError("case须是requirements目录中的已有文件")
    settings = dotenv_values(root / ".env", interpolate=False)
    credentials = ("GLM_API_KEY", "AMAP_MAPS_API_KEY", "TAVILY_API_KEY", "EVAL_API_KEY")
    names = (*credentials, "GLM_MODEL_NAME", "GLM_API_BASE", "PRACTICE_REQUEST_TIMEOUT", "PRACTICE_EXECUTE_TIMEOUT",
             "PRACTICE_LLM_TIMEOUT", "PRACTICE_MCP_READ_TIMEOUT", "PRACTICE_ROUTE_TOOL_TIMEOUT",
             "PRACTICE_REQUEST_MAX_MODEL_CALLS", "PRACTICE_REQUEST_MAX_HTTP_ATTEMPTS", "PRACTICE_AMAP_MIN_INTERVAL")
    for name in names:
        value = os.environ.get(name) or settings.get(name)
        if value:
            os.environ[name] = str(value)
    if args.unrestricted:
        for name in ("PRACTICE_REQUEST_MAX_MODEL_CALLS", "PRACTICE_REQUEST_MAX_HTTP_ATTEMPTS",
                     "PRACTICE_REQUEST_MAX_TOOL_CALLS", "PRACTICE_REQUEST_NO_PROGRESS_LIMIT",
                     "PRACTICE_EXECUTE_MAX_ROUNDS", "PRACTICE_GRAPH_RECURSION_LIMIT",
                     "PRACTICE_EXECUTE_TIMEOUT", "PRACTICE_LLM_TIMEOUT", "PRACTICE_MCP_READ_TIMEOUT",
                     "PRACTICE_ROUTE_TOOL_TIMEOUT"):
            os.environ[name] = "0"
        os.environ["PRACTICE_REQUEST_MAX_REPLANS"] = "-1"
        os.environ["PRACTICE_REQUEST_TIMEOUT"] = str(max(0.001, args.deadline_unix - time())) if args.deadline_unix is not None else "0"
    from agent_practice.evaluation_layer.eval.model_config import evaluation_model_settings
    judge_settings = evaluation_model_settings(settings, os.environ)
    judge_host = urlsplit(judge_settings["base_url"]).hostname
    if judge_host != args.expected_judge_host.lower():
        raise ValueError("实际裁判域名与本次指定域名不一致，未发送请求")
    if not (args.review_prefix or args.review_trace):
        missing = [name for name in ("GLM_API_KEY", "GLM_MODEL_NAME", "GLM_API_BASE") if not os.environ.get(name)]
        if missing:
            raise RuntimeError("缺少配置项：" + ",".join(missing))
        if not args.expected_model_host or urlsplit(os.environ["GLM_API_BASE"]).hostname != args.expected_model_host.lower():
            raise ValueError("须提供匹配 Agent 实际地址的 --expected-model-host，未发送请求")
    for name, value in {
        "DEEPEVAL_DISABLE_DOTENV": "1", "DEEPEVAL_TELEMETRY_OPT_OUT": "1",
        "DEEPEVAL_DISABLE_LEGACY_KEYFILE": "1", "DEEPEVAL_FILE_SYSTEM": "READ_ONLY",
        "CONFIDENT_TRACE_FLUSH": "0",
    }.items():
        os.environ[name] = value

    from openai import OpenAI
    from agent_practice.evaluation_layer.eval.adapters.tracing import json_value
    from agent_practice.evaluation_layer.eval.adapters.artifacts import save_json
    from agent_practice.evaluation_layer.eval.adapters.travelbench import evaluate_case, evaluate_trace, load_requirement_case
    from agent_practice.evaluation_layer.eval.adapters.user_simulator import LLMUserSimulator, load_simulator_profile
    from agent_practice.evaluation_layer.eval.graders.llm_judge import TravelBenchJudge

    secrets = tuple(os.environ[name] for name in credentials if os.environ.get(name))
    runtime_root = root / "src/agent_practice/runtime/evaluation-runs"
    if args.review_prefix or args.review_trace:
        source = (args.review_prefix or args.review_trace).resolve()
        if not source.is_relative_to(runtime_root.resolve()) or not source.is_file():
            raise ValueError("前缀报告须位于项目评估运行目录")
        folder = args.output_dir.resolve() if args.output_dir else runtime_root / ("review-" + case_path.stem + "-" + uuid4().hex[:10])
        if not folder.is_relative_to(runtime_root.resolve()) or folder == runtime_root.resolve():
            raise ValueError("输出目录必须位于评估运行目录内")
        folder.mkdir(parents=True, exist_ok=bool(args.output_dir))
        if (folder / source.name).resolve() == source:
            raise ValueError("回评输出不得覆盖原始报告")
    else:
        folder = args.output_dir.resolve() if args.output_dir else runtime_root / ("live-" + case_path.stem + "-" + uuid4().hex[:10])
        if not folder.is_relative_to(runtime_root.resolve()) or folder == runtime_root.resolve():
            raise ValueError("输出目录必须位于评估运行目录内")
        folder.mkdir(parents=True, exist_ok=bool(args.output_dir))
    calls_file = folder / "judge-calls.json"
    calls = json.loads(calls_file.read_text(encoding="utf-8")) if calls_file.exists() else []
    response_cache, reused_responses = [], []
    for cache_source in args.reuse_judge_responses_from or []:
        cache_folder = cache_source.resolve()
        if not cache_folder.is_relative_to(runtime_root.resolve()) or cache_folder == folder:
            raise ValueError("响应缓存须来自项目评估运行目录内的其他回评目录")
        import hashlib
        cache_manifest = json.loads((cache_folder / "execution.json").read_text(encoding="utf-8"))
        if (cache_manifest.get("source_report_sha256") != hashlib.sha256(source.read_bytes()).hexdigest()
                or cache_manifest.get("model_host") != judge_host or cache_manifest.get("judge_model") != judge_settings["model"]):
            raise ValueError("缓存源Trace或裁判配置不一致")
        response_cache.extend({**c, "_cache_folder": str(cache_folder)} for c in
                              json.loads((cache_folder / "judge-calls.json").read_text(encoding="utf-8")))

    save_lock = Lock()

    def save(name, value):
        """只写脱敏 JSON，不输出密钥或未经处理的异常对象。"""
        with save_lock:
            save_json(folder / name, value, secrets=secrets)

    def checkpoint(trace):
        """保存进行中的轨迹及从最后真实状态提取的未完成清单，硬截止也能回读。"""
        from agent_practice.work.PLAN_API.completion import completion_report
        if not trace.get("completion_report"):
            original, remaining, history = [], [], []
            for span in sorted(trace.get("spans", []), key=lambda s: s.get("end_time_unix_nano", 0)):
                if span.get("kind") != "node" or not isinstance(span.get("output"), dict):
                    continue
                output = span["output"]
                original = output.get("original_plan", original)
                remaining = output.get("remaining_plan", remaining)
                history = output.get("history", history)
            trace["completion_report"] = completion_report(original, remaining, history)
        save("trace-prefix.json", trace)
        save("completion.json", trace["completion_report"])

    class RecordingJudge(TravelBenchJudge):
        """执行同一个真实裁判客户端，仅补充请求、响应和耗时的本次运行凭据。"""

        def __init__(self, *parameters, **options):
            """本次实验关闭输入预算；裁判请求次数仍使用显式上限。"""
            super().__init__(*parameters, **options)
            if args.review_trace:
                self.policy["judge_limits"]["max_requests"] = args.judge_budget
                if args.full_node_review:
                    self.max_tokens = 4096
            if args.unrestricted:
                for key in ("max_input_bytes", "max_total_input_bytes"):
                    self.policy["judge_limits"][key] = 0

        def complete(self, system, prompt):
            """先保存本次裁判输入，再真实调用并保存成功响应或错误类型。"""
            for previous in response_cache:
                if (previous.get("status") == "completed" and previous.get("model") == self.model
                        and previous.get("system") == system + self.policy["prompts"]["DATA_BOUNDARY"]
                        and previous.get("prompt") == prompt and isinstance(previous.get("response"), str)):
                    reused_responses.append({"source_folder": previous["_cache_folder"], "source_call_index": previous["index"],
                        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()})
                    save("response-reuse.json", reused_responses)
                    print(f"Reused identical judge response {previous['index']}", flush=True)
                    return previous["response"]
            if self.provider_blocked:
                raise RuntimeError("judge_provider_blocked_after_rate_limit")
            if len(calls) >= args.judge_budget:
                raise RuntimeError("本次运行的裁判请求预算已用尽")
            if args.deadline_unix is not None:
                remaining = args.deadline_unix - time()
                if remaining <= 0:
                    raise TimeoutError("evaluation_total_deadline")
                self.client.timeout = remaining
            item = {"index": len(calls) + 1, "model": self.model, "status": "running",
                    "system": system + self.policy["prompts"]["DATA_BOUNDARY"], "prompt": prompt}
            calls.append(item)
            save("judge-calls.json", calls)
            print(f"Judge request {item['index']} started", flush=True)
            started = monotonic()
            record_count = len(self.call_records)
            try:
                response = super().complete(system, prompt)
                item.update(status="completed", response=response)
                return response
            except Exception as exc:
                item.update(status="failed", error_type=type(exc).__name__)
                raise
            finally:
                item["duration_seconds"] = round(monotonic() - started, 3)
                item["accounting"] = self.call_records[-1] if len(self.call_records) > record_count else None
                save("judge-calls.json", calls)
                print(f"Judge request {item['index']} {item['status']}", flush=True)

    if args.review_prefix or args.review_trace:
        import hashlib
        original = json.loads(source.read_text(encoding="utf-8"))
        trace = original["trace"]
        manifest = {"model_host": judge_host, "judge_model": judge_settings["model"], "judge_budget": args.judge_budget, "agent_requests": 0,
                    "mcp_requests": 0, "source_report_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "judge_timeout_seconds": judge_timeout}
        save("execution.json", manifest)
        with OpenAI(api_key=judge_settings["api_key"], base_url=judge_settings["base_url"],
                    timeout=judge_timeout, max_retries=0) as client:
            judge = RecordingJudge(client, judge_settings["model"])
            if args.review_prefix:
                result = judge.evaluate_prefix(trace)
                save("prefix-review.json", result)
            else:
                case = load_requirement_case(case_path)["case"]
                if case["case_id"] != trace["case_id"]:
                    raise ValueError("case与保存轨迹的case_id不匹配")
                result = evaluate_trace(trace, case["expected"], judge, attribute_errors=True,
                                        saved_prefix=original["quality"] if args.reuse_prefix_response else None,
                                         output_dir=folder, secrets=secrets, full_node_review=args.full_node_review)
                manifest["reused_judge_responses"] = reused_responses
                manifest["new_judge_requests"] = len(calls)
                save("execution.json", manifest)
                save("review.json", {**result, "replay": manifest})
        print(json.dumps({"judge_requests": len(calls), "output": str(folder)}, ensure_ascii=True), flush=True)
        return

    case = case_path
    from agent_practice.work import api, config
    timeout_settings = {"request_seconds": config.REQUEST_TIMEOUT or None,
                        "exec_seconds": config.EXECUTE_TIMEOUT or None,
                        "model_seconds": config.LLM_TIMEOUT,
                        "mcp_session_seconds": config.MCP_READ_TIMEOUT,
                        "mcp_transport_seconds": config.MCP_READ_TIMEOUT,
                        "route_seconds": config.optional_timeout("PRACTICE_ROUTE_TOOL_TIMEOUT"),
                        "judge_seconds": judge_timeout}
    print(f"Live run: {case.name}; model={os.environ['GLM_MODEL_NAME']}; output={folder}", flush=True)
    print("Timeout settings (null means disabled): " + json.dumps(timeout_settings), flush=True)
    save("execution.json", {"case_path": str(case), "model": os.environ["GLM_MODEL_NAME"],
                             "judge_model": judge_settings["model"], "judge_host": judge_host,
                             "execution": "live", "meta_judge": False, "status": "running", "timeouts": timeout_settings,
                             "amap_min_interval_seconds": config.AMAP_MIN_INTERVAL,
                             "unrestricted": args.unrestricted, "deadline_unix": args.deadline_unix})
    started = monotonic()
    budget = AgentCallBudget(max_calls=0, save=lambda value: save("agent-calls.json", value))
    with OpenAI(api_key=judge_settings["api_key"], base_url=judge_settings["base_url"],
                timeout=judge_timeout, max_retries=0) as client:
        judge = RecordingJudge(client, judge_settings["model"], enable_meta_judge=False)
        simulator = LLMUserSimulator(client, judge_settings["model"], load_simulator_profile(case), policy=judge.policy,
                                     max_turns=0 if args.unrestricted else 8, max_chars=80, deadline_unix=args.deadline_unix,
                                     on_record=lambda records: save("user-simulator-calls.json", records))
        with budget.attach(api):
            report = evaluate_case(case, judge, attribute_errors=True, output_dir=folder, secrets=secrets,
                                   call_accounting=budget.snapshot, max_turns=0 if args.unrestricted else 10,
                                   checkpoint=checkpoint, user_reply=simulator)
    report["agent_call_accounting"] = budget.snapshot()
    save(report["trace"]["run_id"] + ".json", report)
    save("execution.json", {"case_path": str(case), "model": os.environ["GLM_MODEL_NAME"], "execution": "live",
                             "judge_model": judge_settings["model"], "judge_host": judge_host,
                             "meta_judge": False, "status": "finished", "elapsed_seconds": round(monotonic() - started, 3),
                             "timeouts": timeout_settings, "amap_min_interval_seconds": config.AMAP_MIN_INTERVAL,
                             "unrestricted": args.unrestricted, "deadline_unix": args.deadline_unix})
    trace = report["trace"]
    summary = {"run_id": trace["run_id"], "case_id": trace["case_id"], "agent_status": trace["status"],
               "observations_complete": trace["observations_complete"], "collection_errors": trace["collection_errors"],
               "span_count": len(trace["spans"]), "tool_calls_count": trace["tool_calls_count"],
               "tool_errors": trace["tool_errors"], "dialogue": trace["messages"],
               "requirements": report["requirements"], "quality": report["quality"],
               "process_status": report["process"]["status"], "node_review_status": report["node_review"]["status"],
               "attribution": report["attribution"], "judge_requests": len(calls)}
    summary.update(efficiency=report["efficiency"], qualification=report["qualification"],
                   judge_accounting=report["judge_accounting"])
    summary["agent_call_accounting"] = budget.snapshot()
    save("summary.json", summary)
    print(json.dumps(json_value({key: summary[key] for key in (
        "run_id", "agent_status", "observations_complete", "span_count", "tool_calls_count", "tool_errors",
        "process_status", "node_review_status", "judge_requests")}, secrets), ensure_ascii=True), flush=True)
    print(f"Report: {folder / (trace['run_id'] + '.json')}", flush=True)


if __name__ == "__main__":
    main()
