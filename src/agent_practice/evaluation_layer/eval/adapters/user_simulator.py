"""使用显式注入的评估模型扮演多轮用户，不负责给 Agent 评分。

依赖：OpenAI 兼容客户端、私有画像、政策提示词。产出：user_reply 所需的用户文本。
下游：run_case 同会话续轮；不把画像或 case 预期整体发送给 Agent，不自动联网建客户端。
"""

import json
from time import monotonic, time


def load_simulator_profile(path, fixtures_root=None):
    """只读取输入背景及可选私有画像；不读取expected、评分或Agent后续工具结果。"""
    from pathlib import Path
    from .travelbench import FIXTURES, load_requirement_case
    root = Path(fixtures_root or FIXTURES).resolve()
    prepared = load_requirement_case(path, root)
    case = prepared["case"]
    profile = {"initial_request": case["agent_input"]["request"]["text"], "known_context": prepared["context"],
               "reference_time": case["source"].get("time", "")}
    reference = case.get("environment_input", {}).get("user_profile_fixture_ref") or case["agent_input"].get("user_profile_fixture_ref")
    if reference:
        relative, row_id = reference.rsplit("#", 1)
        file = (root / relative).resolve()
        if not file.is_relative_to(root):
            raise ValueError("user_profile引用越出fixtures")
        rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line.strip()]
        matched = [row for row in rows if str(row["source_trace_id"]) == row_id]
        if len(matched) != 1 or not isinstance(matched[0].get("user_profile"), str):
            raise ValueError("用户画像记录缺失、重复或格式错误")
        profile["private_profile"] = matched[0]["user_profile"]
    return profile


class LLMUserSimulator:
    """按画像和实际对话回复，具备独立轮数与输入输出限制。"""

    def __init__(self, client, model, profile, *, policy, max_turns=8, max_chars=80, deadline_unix=None, on_record=None):
        """保存显式依赖，与裁判使用同一 EVAL 模型配置但不共享评分上下文。"""
        self.client, self.model, self.profile = client, model, profile
        self.system = policy["prompts"]["USER_SIMULATOR_SYSTEM"]
        self.max_turns, self.calls = max_turns, []
        self.max_chars, self.deadline_unix, self.on_record = max_chars, deadline_unix, on_record
        if type(max_turns) is not int or max_turns < 0 or type(max_chars) is not int or max_chars < 1:
            raise ValueError("模拟器轮次须非负，回复字数须为正整数")

    def __call__(self, question, messages):
        """返回一条用户答复；预算不足或输出异常时明确失败，不编造模拟结果。"""
        dialogue = [{"role": m["role"], "content": m["content"]} for m in messages[-8:] if m.get("role") in {"user", "assistant"}]
        payload = json.dumps({"private_profile": self.profile, "dialogue": dialogue, "question": question,
                              "max_reply_chars": self.max_chars}, ensure_ascii=False)
        if self.max_turns and len(self.calls) >= self.max_turns or len(payload.encode()) > 16000:
            raise ValueError("user_simulator_budget_exceeded")
        remaining = self.deadline_unix - time() if self.deadline_unix else None
        if remaining is not None and remaining <= 0:
            raise TimeoutError("evaluation_total_deadline")
        record = {"status": "running", "model": self.model, "question": question, "input_bytes": len(payload.encode()),
                  "input_tokens": None, "output_tokens": None}
        self.calls.append(record)
        started = monotonic()
        try:
            if self.on_record:
                self.on_record(self.calls)
            client = self.client.with_options(timeout=remaining) if remaining is not None else self.client
            response = client.chat.completions.create(model=self.model, temperature=0, max_tokens=256,
                messages=[{"role": "system", "content": self.system}, {"role": "user", "content": payload}],
                **({"extra_body": {"thinking": {"type": "disabled"}}} if self.model.startswith("glm-4.7") else {}))
            answer = response.choices[0].message.content
            usage = getattr(response, "usage", None)
            record.update(input_tokens=getattr(usage, "prompt_tokens", None), output_tokens=getattr(usage, "completion_tokens", None),
                          finish_reason=getattr(response.choices[0], "finish_reason", None), answer=answer)
            if not isinstance(answer, str) or not answer.strip() or getattr(response.choices[0], "finish_reason", None) == "length":
                raise ValueError("invalid_user_simulator_output")
            if len(answer.strip()) > self.max_chars:
                raise ValueError("user_simulator_reply_too_long")
            record["status"] = "completed"
            return answer.strip()
        except Exception as exc:
            record.update(status="failed", error_type=type(exc).__name__, http_status=getattr(exc, "status_code", None),
                          error=str(exc) if isinstance(exc, ValueError) else None)
            raise
        finally:
            record["duration_seconds"] = round(monotonic() - started, 3)
            if self.on_record:
                self.on_record(self.calls)
