"""用独立父进程执行一次真实评估，仅保留用户指定的总时长限制。

依赖：现有评估入口与标准库子进程。产出：运行日志、总截止状态和子进程的Trace。
下游：查看完整结果或截止前缀；杀死超时工作进程前已有原子检查点，不假造最终回答。
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Thread
from time import monotonic, time
from uuid import uuid4
from urllib.parse import quote, quote_plus


def supervise(command, folder, total_seconds, *, redact=lambda value: value):
    """转发并保存脱敏输出；墙钟到期终止子进程，不依赖被测代码或网络自行返回。"""
    started = monotonic()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", bufsize=1)

    def relay():
        """持续转发子进程日志，不将密钥原文写入文件。"""
        with (folder / "console.log").open("w", encoding="utf-8") as output:
            for line in process.stdout:
                safe = redact(line)
                output.write(safe)
                output.flush()
                print(safe, end="", flush=True)

    thread = Thread(target=relay, daemon=True)
    thread.start()
    timed_out = False
    try:
        process.wait(timeout=max(0.001, total_seconds - (monotonic() - started)))
    except subprocess.TimeoutExpired:
        timed_out = True
        process.kill()
        process.wait()
    thread.join(timeout=3)
    result = {"status": "total_deadline_reached" if timed_out else "finished" if process.returncode == 0 else "worker_failed",
              "elapsed_seconds": round(monotonic() - started, 3), "exit_code": process.returncode,
              "total_seconds": total_seconds, "trace_checkpoint": "trace-prefix.json"}
    (folder / "supervisor.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if timed_out:
        completion_path = folder / "completion.json"
        grading_only = "--review-trace" in command or "--review-prefix" in command
        source = completion_path if completion_path.exists() else folder.parent / "completion.json" if grading_only else completion_path
        report = json.loads(source.read_text(encoding="utf-8")) if source.exists() else {
            "completed_tasks": [], "pending_tasks": [], "limitations": ["首次计划或检查点尚未形成，不能推测缺口"]}
        report["evaluation_stop_reason" if grading_only else "stop_reason"] = "evaluation_total_deadline"
        completion_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Supervisor: " + json.dumps(result), flush=True)
    return result


def main():
    """按指定case开启不限次数的独立评估，默认总时长1800秒，保留已有模型和工具配置。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--total-seconds", type=float, default=1800)
    parser.add_argument("--model-host", required=True)
    parser.add_argument("--judge-host", required=True)
    parser.add_argument("--review-trace", type=Path, help="仅评已保存Trace，不运行Agent或MCP")
    args = parser.parse_args()
    if not 0 < args.total_seconds <= 1800:
        parser.error("本次监督运行总时长必须在0到1800秒之间")
    root = Path(__file__).resolve().parents[3]
    folder = Path(__file__).with_name("evaluation-runs") / (("review-" if args.review_trace else "live-") + args.case.stem + "-" + uuid4().hex[:10])
    folder.mkdir(parents=True, exist_ok=False)
    from dotenv import dotenv_values
    settings = dotenv_values(root / ".env", interpolate=False)
    secrets = [value for name in ("GLM_API_KEY", "EVAL_API_KEY", "AMAP_MAPS_API_KEY", "TAVILY_API_KEY")
               for value in (settings.get(name), os.environ.get(name)) if value]
    variants = {encoded for value in secrets for encoded in (value, quote(value, safe=""), quote_plus(value))}
    pattern = re.compile("|".join(map(re.escape, sorted(variants, key=len, reverse=True)))) if variants else None
    command = [sys.executable, "-B", "-u", str(Path(__file__).with_name("run_live_evaluation.py")),
               "--case", str(args.case.resolve()), "--expected-model-host", args.model_host,
               "--expected-judge-host", args.judge_host, "--deadline-unix", str(time() + args.total_seconds),
               "--output-dir", str(folder.resolve())]
    command.extend(["--review-trace", str(args.review_trace.resolve())] if args.review_trace else ["--unrestricted"])
    print("Bounded evaluation output: " + str(folder.resolve()), flush=True)
    supervise(command, folder, args.total_seconds,
              redact=lambda value: pattern.sub("[REDACTED]", value) if pattern else value)


if __name__ == "__main__":
    main()
