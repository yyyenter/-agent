"""区分PLAN/REPLAN、网络重试、程序拦截、缓存和阶段耗时，不调用模型。"""

from agent_practice.evaluation_layer.eval.graders.efficiency import efficiency_metrics


def test_planning_review_and_user_resume_are_not_all_replanning():
    trace = {"spans": [
        {"kind": "node", "name": "plan_node", "span_id": "p1", "duration_ms": 10, "output": {"plan_decision": "ready"}},
        {"kind": "node", "name": "replan_node", "span_id": "r1", "duration_ms": 30, "output": {"next_action": "ask_user"}},
        {"kind": "node", "name": "plan_node", "span_id": "p2", "duration_ms": 20, "output": {"plan_decision": "compose"}},
    ], "messages": [{"role": "user", "source": "llm_user_simulator"}]}
    result = efficiency_metrics(trace)
    assert result["planning"] == {"plan_invocations": 2, "plan_decisions": {"ready": 1, "compose": 1},
        "replan_reviews": 1, "replan_requested_plan": 0, "user_reply_count": 1}
    plan_stage = next(s for s in result["stage_timings"] if s["node"] == "plan_node")
    assert plan_stage["wall_sum_ms"] == 30 and plan_stage["invocations"] == 2


def test_copied_history_does_not_multiply_cache_or_rejection_counts():
    records = [{"call_id": "cached", "cache_hit": True, "attempt_count": 0},
               {"call_id": "blocked", "error_code": "duplicate_tool_call", "attempt_count": 0},
               {"call_id": "retried", "attempt_count": 2}]
    nodes = [{"kind": "node", "name": "executor_node", "span_id": name,
        "output": {"current_attempt": {"result_data": {"tool_results": records}}}} for name in ("a", "b")]
    result = efficiency_metrics({"spans": nodes})["execution_records"]
    assert result["unique_record_count"] == 3 and result["cache_hits"] == 1
    assert result["preflight_rejections"] == {"duplicate_tool_call": 1}
    assert result["tool_retry_attempts"] == 1


def test_exact_http_grouping_finds_retry_even_when_aggregate_counts_match():
    trace = {"agent_call_accounting": {"logical_calls": 2, "http_attempts": 2,
        "calls": [{"index": 1, "node": "model", "checkpoint_ns": "executor_node:x|model:y", "duration_seconds": 4},
                  {"index": 2, "node": "executor_node", "status": "failed", "duration_seconds": 2}],
        "requests": [{"logical_call": 1}, {"logical_call": 1}]}}
    result = efficiency_metrics(trace)
    assert result["http_retry_details"] == {"basis": "per_logical_call", "extra_attempts": 1}
    assert result["model_http_retries"] == 1
    assert result["model_calls_by_stage"]["executor_node"]["calls"] == 2
    assert result["model_calls_by_stage"]["executor_node"]["failed_calls"] == 1
    assert result["slowest_model_calls"][0]["index"] == 1
