"""迁移 TravelBench 轨迹量规评分，并接入项目需求检查项。

依赖：官方量规、调用方注入的 OpenAI 兼容客户端及实际 Trace。
产出：各维度理由、分数、工具惩罚、元评估或无法评分原因。
下游：报告和错误归因。不创建客户端、不加载密钥、不自动宣布项目合格。
适配差异：使用实际工具契约，拒绝缺失维度／计数，保留全部失败记录。
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from .evidence import (EvidenceRegistry, evidence_metadata, terminal_replies, selected_value, diagnosis_span_ids, tool_evidence)
from .efficiency import efficiency_metrics
from .judge_context import fit


def load_policy(path=None) -> dict:
    """读取 policies 中唯一的规则原文及配置，校验完整性并保存文件指纹。

    Markdown 同时供人阅读和程序执行；命名块保留原始换行，便于核对上游原文。
    """
    path = Path(path) if path is not None else Path(__file__).resolve().parents[2] / "evals/policies/travelbench_adapted_v1.md"
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    configs = re.findall(r"```json\n(.*?)\n```", text, re.DOTALL)
    blocks = re.findall(r"<!-- policy:([A-Z_]+) -->\n```text\n(.*?)\n```", text, re.DOTALL)
    required = {"SYSTEM_PROMPT", "PROMPT_SINGLE_TURN_REASONING", "PROMPT_MULTI_TURN_REASONING",
                "META_JUDGE_SYSTEM_PROMPT", "META_JUDGE_PROMPT", "DATA_BOUNDARY", "PROJECT_TRACE_GUIDANCE",
                "REQUIREMENT_JUDGE_SYSTEM", "FAILURE_ATTRIBUTION_SYSTEM", "NODE_REVIEW_SYSTEM", "PREFIX_REVIEW_SYSTEM", "USER_SIMULATOR_SYSTEM"}
    if len(configs) != 1 or len(blocks) != len(dict(blocks)) or set(dict(blocks)) != required:
        raise ValueError("评分政策配置缺失、重复或包含未知提示词块")
    policy = json.loads(configs[0])
    if set(policy["dimensions"]) != {"single-turn", "multi-turn"} or set(policy["rating_map"].values()) != {1, 2, 3, 4, 5}:
        raise ValueError("评分政策维度或等级配置无效")
    for names in policy["dimensions"].values():
        if not names or len(names) != len(set(names)):
            raise ValueError("评分维度为空或重复")
    rules = policy["process_rules"]
    if not rules or len({r["id"] for r in rules}) != len(rules):
        raise ValueError("过程规则为空或 ID 重复")
    for rule in rules:
        if rule["kind"] not in {"route", "required_fields", "tool_schema"}:
            raise ValueError("不支持的过程规则")
        if rule["kind"] == "route" and (rule["node"] not in policy["node_contracts"]
                or not set(rule["targets"].values()) <= set(policy["node_contracts"])):
            raise ValueError("路由规则引用未知业务节点")
    if not policy["node_review_dimensions"] or len(set(policy["node_review_dimensions"])) != len(policy["node_review_dimensions"]):
        raise ValueError("节点审查维度为空或重复")
    policy.update(prompts=dict(blocks), sha256=hashlib.sha256(raw).hexdigest())
    return policy


POLICY = load_policy()
RATING_MAP = POLICY["rating_map"]
DIMENSIONS = tuple(POLICY["dimensions"]["single-turn"])


def _compact_efficiency(trace):
    """完整诊断留在报告；避免把逐次明细再次发给裁判。"""
    efficiency = efficiency_metrics(trace)
    analysis = efficiency.pop('trace_analysis', {})
    efficiency['diagnostic_summary'] = {
        'model_failures': len(analysis.get('model_failures', [])),
        'route_parameter_variants_needing_review': len(analysis.get('route_parameter_variants', [])),
        'tool_projection_omissions': len(analysis.get('tool_projection_omissions', [])),
        'context_read_model_rounds': analysis.get('context_access', {}).get('model_rounds'),
        'plan_reference_ambiguity_count': None,
    }
    efficiency.pop('slowest_model_calls', None)
    efficiency.pop('model_call_failures', None)
    efficiency['stage_timings'] = [{k: v for k, v in stage.items() if k != 'span_ids'}
                                   for stage in efficiency['stage_timings']]
    return efficiency


def _trace_prompt_fields(trace: dict, registry=None) -> dict:
    """将用户对话、内部 span、实际工具和样本时间明确分区，供质量及元评估共用。"""
    context = {"reference_time": trace.get("case_metadata", {}).get("reference_time"),
               "source_context": trace.get("context", ""), "evidence_coverage": evidence_metadata(trace)}
    efficiency = _compact_efficiency(trace)
    history = {"user_dialogue": trace.get("messages", []), "execution_spans": (registry or EvidenceRegistry(trace)).view(),
               "efficiency": efficiency,
               "unexpanded_framework_span_ids": [s["span_id"] for s in trace.get("spans", []) if s.get("kind") == "chain"]}
    if registry is not None:
        history["tool_evidence"] = tool_evidence(registry)
    from .route_consistency import check_route_totals
    history["result_consistency"] = check_route_totals(trace)
    return {
        "CONTEXT_INFO": json.dumps(context, ensure_ascii=False, allow_nan=False),
        "QUESTION_CONTENT": trace["query"],
        "INTENDED_TOOL": json.dumps(selected_value(trace.get("available_tools", []), span_id="tool_contracts", path=[], max_text=150, max_items=12), ensure_ascii=False, allow_nan=False),
        "CONVERSATION_HISTORY": json.dumps(history, ensure_ascii=False, allow_nan=False),
    }


def _reply_windows(trace, replies):
    """仅在一次图调用对应一条回复且执行区间无重叠时，建立可核验的轮次边界。"""
    if len(replies) < 2:
        return {}
    roots = [v for v in trace.get("spans", []) if v.get("name") == "LangGraph" and not v.get("parent_span_id")]
    if len(roots) != len(replies) or not all(isinstance(v.get("start_sequence"), int)
            and isinstance(v.get("end_sequence"), int) and v["start_sequence"] < v["end_sequence"] for v in roots):
        return {}
    roots.sort(key=lambda v: v["start_sequence"])
    if any(a["end_sequence"] >= b["start_sequence"] for a, b in zip(roots, roots[1:])):
        return {}
    return {str(i): root["end_sequence"] for i, root in enumerate(roots)}


def dimensions_for(mode: str) -> tuple[str, ...]:
    """按官方定义选择三个或四个维度，不把 unsolve 混入质量量规。"""
    if mode not in POLICY["dimensions"]:
        raise ValueError("mode 必须为 single-turn 或 multi-turn")
    return tuple(POLICY["dimensions"][mode])


def parse_ratings(text: str, dimensions: tuple[str, ...], root_tag="response") -> dict:
    """严格解析官方 XML，缺维度、重复项、空理由及未知等级均拒绝评分。"""
    text = text.strip()
    if text.startswith("```xml") and text.endswith("```"):
        text = text[6:-3].strip()
    root = ET.fromstring(text)
    if root.tag != root_tag:
        raise ValueError("裁判 XML 根元素错误")
    parsed = {}
    for dimension in dimensions:
        elements = [root] if dimension == "meta" else root.findall(dimension)
        if len(elements) != 1:
            raise ValueError(f"缺失或重复维度：{dimension}")
        ratings, reasons = elements[0].findall("rating"), elements[0].findall("reasoning")
        if len(ratings) != 1 or len(reasons) != 1:
            raise ValueError(f"缺失或重复评级／理由：{dimension}")
        rating = (ratings[0].text or "").strip()
        reason = "".join(reasons[0].itertext()).strip()
        if rating not in RATING_MAP or not reason:
            raise ValueError(f"无效评级或空理由：{dimension}")
        parsed[dimension] = {"rating": rating, "score": RATING_MAP[rating], "reasoning": reason}
    return parsed


def calculate_scores(ratings: dict, calls: int, errors: int, meta_score=None) -> dict:
    """保留官方等权归一化、工具错误惩罚与元评估权重，同时校验计数。"""
    if type(calls) is not int or type(errors) is not int or not 0 <= errors <= calls:
        raise ValueError("工具计数须为非负整数，errors 不大于 calls")
    if not ratings or any(type(s) is not int or not 1 <= s <= 5 for s in ratings.values()):
        raise ValueError("各维度须有 1～5 的整数分")
    if meta_score is not None and (type(meta_score) is not int or not 1 <= meta_score <= 5):
        raise ValueError("元评估须为 1～5 的整数分")
    error_rate = errors / calls if calls else 0.0
    raw = {**ratings, "average_score": sum(ratings.values()) / len(ratings)}
    normalized = {key: (value - 1) / 4 * 100 for key, value in raw.items()}
    penalized = {key: value * (1 - error_rate) for key, value in normalized.items()}
    final = {key: value * (meta_score / 5 if meta_score is not None else 1)
             for key, value in penalized.items()}
    return {"scores": raw, "normalized_scores": normalized, "tool_error_rate": error_rate,
            "penalized_scores": penalized, "final_scores": final}


def parse_json_response(text):
    """接受完整 JSON 或单个 JSON Markdown 围栏，不修补截断或猜测缺失字段。"""
    text = text.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    return json.loads(text)


def parse_prefix_response(trace, raw, dimensions):
    """独立解析已收到的前缀评分；逐条拒绝假引用，不丢弃合法维度分数。"""
    from .trajectory import validate_reference
    answer = parse_json_response(raw)
    if set(answer["scores"]) != set(dimensions):
        raise ValueError("前缀评分维度不完整")
    for rating in answer["scores"].values():
        if type(rating["score"]) is not int or not 1 <= rating["score"] <= 5 or not rating.get("reason"):
            raise ValueError("前缀分数或理由无效")
    spans = {s["span_id"]: s for s in trace["spans"]}
    accepted, rejected = [], []
    for finding in answer["suspected_spans"]:
        try:
            if finding["span_id"] not in spans or not finding.get("problem") or not finding.get("evidence"):
                raise ValueError("前缀问题缺少位置或证据")
            for ref in finding["evidence"]:
                validate_reference(ref, spans)
            accepted.append(finding)
        except (KeyError, ValueError, TypeError, IndexError) as exc:
            rejected.append({"finding": finding, "error": type(exc).__name__})
    return {"status": "scored", "scores": answer["scores"], "analysis": answer,
            "suspected_spans": accepted, "rejected_findings": rejected,
            "diagnosis_status": "partial_references_rejected" if rejected else "references_validated",
            "score_reliability": "uncalibrated_judge_assessment"}


class TravelBenchJudge:
    """整条轨迹评分器，显式注入客户端；失败保留为 unscorable 而非零分。

    使用官方量规和公式，但属于项目适配协议，不宣称与官方成绩等价。
    """

    def __init__(self, client, model: str, *, enable_meta_judge=False, max_tokens=None):
        """保存配置，不读取环境变量、不在初始化阶段请求模型。"""
        self.client, self.model = client, model
        self.policy = deepcopy(POLICY)
        self.enable_meta_judge = enable_meta_judge
        self.max_tokens = max_tokens if max_tokens is not None else self.policy["judge_limits"]["max_output_tokens"]
        self.request_count = self.input_bytes = 0
        self.call_records = []
        self.provider_blocked = False
        self.is_readback = False
        self.readback_count = self.readback_bytes = 0
        self.context_info = {}

    def complete(self, system: str, prompt: str) -> str:
        """执行一次显式裁判请求；不隐藏重试，不临时改变温度。"""
        from time import monotonic
        system += self.policy["prompts"]["DATA_BOUNDARY"]
        size = len((system + prompt).encode("utf-8"))
        limits = self.policy["judge_limits"]
        if self.provider_blocked:
            raise RuntimeError("judge_provider_blocked_after_rate_limit")
        exhausted = (self.readback_count >= limits["max_readbacks"] if self.is_readback else
                     (limits["max_requests"] and self.request_count - self.readback_count >= limits["max_requests"]) or
                     (limits["max_total_input_bytes"] and self.input_bytes - self.readback_bytes + size > limits["max_total_input_bytes"]))
        if exhausted or (limits["max_input_bytes"] and size > limits["max_input_bytes"]):
            raise ValueError("judge_request_or_input_budget_exceeded")
        if self.is_readback:
            self.readback_count += 1
            self.readback_bytes += size
        self.request_count += 1
        self.input_bytes += size
        record = {"is_readback": self.is_readback, "context": self.context_info, "input_bytes": size, "input_tokens": None, "output_tokens": None, "status": "running",
                  "prompt_sha256": hashlib.sha256((system + "\n" + prompt).encode()).hexdigest()}
        self.call_records.append(record)
        started = monotonic()
        try:
            response = self.client.chat.completions.create(
                model=self.model, temperature=0, max_tokens=self.max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                **({"extra_body": {"thinking": {"type": "disabled"}}} if self.model.startswith("glm-4.7") else {}))
            usage = getattr(response, "usage", None)
            record.update(status="completed", input_tokens=getattr(usage, "prompt_tokens", None),
                          output_tokens=getattr(usage, "completion_tokens", None),
                          finish_reason=getattr(response.choices[0], "finish_reason", None))
            if record["finish_reason"] == "length":
                raise ValueError("judge_output_token_limit")
        except Exception as exc:
            record.update(status="failed", error_type=type(exc).__name__, http_status=getattr(exc, "status_code", None))
            body = getattr(exc, "body", None)
            if isinstance(body, dict):
                error = body.get("error", body)
                if isinstance(error, dict):
                    record["provider_code"] = str(error.get("code", ""))[:80]
                    record["provider_message"] = str(error.get("message", ""))[:300]
            self.provider_blocked = getattr(exc, "status_code", None) == 429
            raise
        finally:
            record["duration_seconds"] = round(monotonic() - started, 3)
        text = response.choices[0].message.content
        if not isinstance(text, str) or not text.strip():
            raise ValueError("裁判返回空内容")
        return text

    def complete_evidence(self, system, payload, registry, *, output_format="json", template=None):
        """分别计费基础评估与补查。常规请求不摘要；补查与上下文重试均受额外预算约束。"""
        limits = self.policy["judge_limits"]
        boundary = self.policy["prompts"]["DATA_BOUNDARY"]
        overhead = len((system + boundary).encode())
        def send(data, extra=False, force=False):
            cap = limits["max_input_bytes"] or None
            if not extra and limits["max_total_input_bytes"]:
                remaining = limits["max_total_input_bytes"] - self.input_bytes + self.readback_bytes
                cap = min(cap, remaining) if cap else remaining
            if force:
                previous = self.call_records[-1]["input_bytes"]
                cap = min(cap or previous, int(previous * 0.8))
            prompt, info = fit(data, None if cap is None else cap - overhead, template=template, force=force)
            registry.last_prompt_hash = hashlib.sha256((system + boundary + "\n" + prompt).encode()).hexdigest()
            self.context_info, self.is_readback = info, extra
            try:
                return self.complete(system, prompt)
            except Exception as exc:
                # 仅当服务端明确拒绝上下文长度时收缩一次；认证、限流或输出超限不重试。
                if (not extra and self.call_records and getattr(exc, "status_code", None) in (400, 413)
                        and re.search(r"context.length|context.window|input.too.long|maximum context|上下文超限",
                                      str(exc) + str(getattr(exc, "body", "")), re.I)):
                    return send(data, extra=True, force=True)
                raise
            finally:
                self.context_info, self.is_readback = {}, False

        raw = send(payload)
        if output_format == "xml" and "<response>" in raw and self.readback_count < limits["max_readbacks"]:
            # 只在明确报告证据缺口，且本地找到相关原值时复查一次。保留初次评分供审计。
            suspect = re.findall(r"<(?:suspected_spans|hallucinations)>(.*?)</", raw, re.S)
            if suspect and re.search(r"未展示|未展开|需要回读|证据不足|缺乏.*?依据|未提供|无法核验", " ".join(suspect)):
                requests = registry.targeted_requests(" ".join(suspect), payload.get("tool_evidence", []))
                if requests:
                    supplement = {"readback": registry.read(requests),
                                  "readback_instruction": "按补查原值复核路线或实体，输出完整最终XML，禁止再次请求回读。"}
                    try:
                        revised = send({**payload, **supplement}, extra=True)
                        if "<response>" in revised:
                            ET.fromstring(revised.strip().removeprefix("```xml").removesuffix("```").strip())
                            raw = revised
                    except (ValueError, ET.ParseError):
                        pass
        for turn in range(2):
            try:
                answer = parse_json_response(raw)
            except ValueError:
                if output_format == "xml":
                    return raw, None
                raise
            if not answer.get("evidence_requests"):
                return raw, registry.restore(answer)
            if turn:
                raise ValueError("evidence_readback_round_exhausted")
            readback = registry.read(answer["evidence_requests"])
            raw = send({**payload, "readback": readback,
                        "readback_instruction": "按原定格式给出最终评估，证据仍不足请弃权，不再回读。"}, extra=True)

    def review_nodes(self, trace: dict, node_ids=None, *, full=False, batch_size=2, correct_invalid=False) -> dict:
        """按共用职责批量审查节点充分性、正确性和证据一致性，校验起点及引用。

        一次显式裁判请求，不遍历调用所有节点模型。没有业务节点不请求模型；
        无事实真值可弃权。请求过大、返回缺损或解析失败均保留为不可判。
        """
        from .trajectory import review_contexts, validate_node_reviews
        result = {"status": "unscorable", "policy_sha256": self.policy["sha256"],
                  "raw_response": None, "reviews": [], "findings": [], **evidence_metadata(trace)}
        contexts = review_contexts(trace, self.policy)
        if full and len(contexts) > batch_size:
            batches = [self.review_nodes(trace, [c["span_id"] for c in contexts[i:i + batch_size]], correct_invalid=True)
                       for i in range(0, len(contexts), batch_size)]
            for key in ("reviews", "findings", "rejected_items", "inspected_node_ids"):
                result[key] = [item for batch in batches for item in batch.get(key, [])]
            result["unreviewed_node_ids"] = [c["span_id"] for c in contexts if c["span_id"] not in result["inspected_node_ids"]]
            statuses = {b["status"] for b in batches}
            result.update(status="fail" if "fail" in statuses else "unscorable" if "unscorable" in statuses else "pass",
                          batches=batches, coverage={"eligible_nodes": len(contexts), "requested_nodes": len(result["inspected_node_ids"]),
                          "returned_reviews": len(result["reviews"]), "mode": "full"})
            return result
        eligible = {c["span_id"] for c in contexts}
        selected = node_ids if node_ids is not None else (list(eligible) if full else [
            i for i in diagnosis_span_ids(trace, limit=len(trace.get("spans", []))) if i in eligible
        ][:self.policy["qualification"]["diagnostic_nodes"]])
        contexts = [item for item in contexts if item["span_id"] in selected]
        original_contexts = contexts
        registry = EvidenceRegistry({"spans": [s for item in contexts for s in item["spans"]]})
        contexts = []
        for item in original_contexts:
            local = EvidenceRegistry({"spans": item["spans"]})
            view = local.view(detailed_ids=[item["span_id"]], max_bytes=7500)
            tools = tool_evidence(local, node_id=item["span_id"])
            node = local.spans[item["span_id"]]
            focus = {}
            for field in ("input", "output"):
                if node.get(field) is not None:
                    eid = local.register(node["span_id"], [field])
                    local.presented.add(eid)
                    focus[field] = {"evidence_id": eid, "value": selected_value(node[field], span_id=node["span_id"],
                        path=[field], max_text=2000, max_items=8)}
            contexts.append({"span_id": item["span_id"], "contract": item["contract"],
                             "node_focus": focus, "tool_evidence": tools, "evidence": view})
            registry.index.update(local.index)
            registry.presented.update(local.presented)
        # 视图使用相同确定性ID，索引由完整当时上下文持有，不引入后续节点。
        result["inspected_node_ids"] = [item["span_id"] for item in contexts]
        result["unreviewed_node_ids"] = [s["span_id"] for s in trace.get("spans", []) if s.get("kind") == "node" and s["span_id"] not in result["inspected_node_ids"]]
        if not contexts:
            return {**result, "status": "not_applicable"}
        system = self.policy["prompts"]["NODE_REVIEW_SYSTEM"]
        prompt = json.dumps({"contexts": contexts, "evidence_coverage": evidence_metadata(trace)}, ensure_ascii=False, allow_nan=False)
        result["prompt_sha256"] = hashlib.sha256(
            (system + self.policy["prompts"]["DATA_BOUNDARY"] + "\n" + prompt).encode("utf-8")).hexdigest()
        def validate(answer):
            accepted, findings, rejected = [], [], []
            indexed = {}
            for review in answer.get("reviews", []):
                indexed.setdefault(review.get("span_id"), []).append(review)
            for context in original_contexts:
                rows = indexed.get(context["span_id"], [])
                review = {"span_id": context["span_id"], "dimensions": {}}
                for dimension in self.policy["node_review_dimensions"]:
                    item = deepcopy(rows[0].get("dimensions", {}).get(dimension, {})) if len(rows) == 1 else {}
                    try:
                        single = {"reviews": [{"span_id": context["span_id"], "dimensions": {dimension: item}}]}
                        policy = {**self.policy, "node_review_dimensions": [dimension]}
                        findings.extend(validate_node_reviews(single, [context], policy, registry.spans))
                    except (ValueError, KeyError, TypeError, IndexError) as exc:
                        rejected.append({"span_id": context["span_id"], "dimension": dimension, "item": item, "error": str(exc)})
                        item = {"verdict": "unscorable", "reason": "invalid_or_missing_item_evidence", "evidence": []}
                    review["dimensions"][dimension] = item
                accepted.append(review)
            return accepted, findings, rejected

        try:
            payload = {"contexts": contexts, "evidence_coverage": evidence_metadata(trace)}
            result["raw_response"], answer = self.complete_evidence(system, payload, registry)
            result["prompt_sha256"] = registry.last_prompt_hash
            result["evidence_readbacks"] = registry.requests
            accepted, findings, rejected = validate(answer)
            if rejected and (full or correct_invalid):
                initial = result["raw_response"]
                errors = [{k: item[k] for k in ("span_id", "dimension", "error")} for item in rejected]
                allowed = {}
                for context in original_contexts:
                    ids = {s["span_id"] for s in context["spans"]}
                    allowed[context["span_id"]] = sorted(i for i in registry.presented
                                                        if registry.index[i]["span_id"] in ids)
                payload["node_review_correction"] = {"errors": errors, "allowed_evidence_ids_by_node": allowed,
                    "previous_response": parse_json_response(initial),
                    "instruction": "仅纠正引用协议，重新输出本批全部节点和三个维度。pass/fail均须有evidence_ids；只选该节点允许ID，不跨context引用。无法核验才unscorable，不为凑齐覆盖编造结论。"}
                result["raw_response"], answer = self.complete_evidence(system, payload, registry)
                accepted, findings, rejected = validate(answer)
                result["correction_history"] = [{"errors": errors, "initial_raw_response": initial, "recovered": not rejected}]
            verdicts = {item["verdict"] for review in accepted for item in review["dimensions"].values()}
            result.update(reviews=accepted, findings=findings, rejected_items=rejected,
                          status="fail" if "fail" in verdicts else "unscorable" if "unscorable" in verdicts else "pass")
        except Exception as exc:
            result["error"] = type(exc).__name__
        return result

    def evaluate(self, trace: dict, mode="single-turn") -> dict:
        """有实际回答时继续评质量；缺少回答时改评可见前缀，缺损明确标记。"""
        if not terminal_replies(trace):
            return self.evaluate_prefix(trace, mode)
        dimensions = dimensions_for(mode)
        prompts = self.policy["prompts"]
        result = {"case_id": trace["case_id"], "run_id": trace["run_id"],
                  "protocol": self.policy["id"], "model": self.model,
                  "rubric_source": self.policy["source"], "policy_sha256": self.policy["sha256"],
                  "prompt_adaptation_version": self.policy["adaptation_version"],
                  "mode": mode, "status": "unscorable", "raw_response": None, **evidence_metadata(trace)}
        result["evidence_protocol"] = self.policy["evidence_protocol"]
        result["evaluation_scope"] = "global_execution_index_with_selected_content"
        registry = EvidenceRegistry(trace)
        fields = _trace_prompt_fields(trace, registry)
        template = prompts["PROMPT_MULTI_TURN_REASONING" if mode == "multi-turn" else "PROMPT_SINGLE_TURN_REASONING"]
        prompt = template.format(**fields)
        system = prompts["SYSTEM_PROMPT"] + prompts["PROJECT_TRACE_GUIDANCE"]
        result["prompt_sha256"] = hashlib.sha256((system + prompts["DATA_BOUNDARY"] + "\n" + prompt).encode("utf-8")).hexdigest()
        try:
            attempts = [s for s in trace.get("spans", []) if s.get("metadata", {}).get("evaluation_mcp_attempt")]
            calls, errors = trace.get("tool_calls_count"), trace.get("tool_errors")
            if calls is None or errors is None:
                calls = len(attempts)
                errors = sum(s.get("status") == "error" for s in attempts)
                result["limitations"].append("tool_counts_from_observed_spans")
                result["provisional"] = True
            calculate_scores({name: 1 for name in dimensions}, calls, errors)
            history = json.loads(fields["CONVERSATION_HISTORY"])
            history["evidence_coverage"] = evidence_metadata(trace)
            result["raw_response"], _ = self.complete_evidence(system, history, registry, output_format="xml",
                                                                template=(template, fields))
            result["prompt_sha256"] = registry.last_prompt_hash
            result["evidence_readbacks"] = registry.requests
            parsed = parse_ratings(result["raw_response"], dimensions)
            self._read_hallucinations(result, trace, registry)
            ratings = {name: item["score"] for name, item in parsed.items()}
            result.update(parsed_result=parsed, tool_calls_count=calls, tool_errors=errors,
                          tool_count_basis=trace.get("tool_count_basis"))
            meta_score = None
            result["meta_judge"] = {"status": "not_requested"}
            if self.enable_meta_judge:
                meta_prompt = prompts["META_JUDGE_PROMPT"].format(
                    **fields,
                    EVALUATION_SCORES=json.dumps(ratings, ensure_ascii=False),
                    EVALUATION_REASONING=json.dumps(parsed, ensure_ascii=False))
                meta = {"status": "unscorable", "raw_response": None}
                meta_system = prompts["META_JUDGE_SYSTEM_PROMPT"] + prompts["PROJECT_TRACE_GUIDANCE"]
                meta["prompt_sha256"] = hashlib.sha256(
                    (meta_system + prompts["DATA_BOUNDARY"] + "\n" + meta_prompt).encode("utf-8")).hexdigest()
                try:
                    meta["raw_response"] = self.complete(meta_system, meta_prompt)
                    meta.update(parse_ratings(meta["raw_response"], ("meta",), "meta_evaluation")["meta"])
                    meta_score = meta["score"]
                    meta["status"] = "scored"
                except Exception as exc:
                    meta["error"] = type(exc).__name__
                result["meta_judge"] = meta
            result.update(calculate_scores(ratings, calls, errors, meta_score))
            if self.enable_meta_judge and result["meta_judge"]["status"] != "scored":
                result["error"] = "meta_judge_unscorable"
                return result
            result["status"] = "scored"
        except Exception as exc:
            result["error"] = type(exc).__name__
        return result

    def evaluate_requirements(self, trace: dict, expected: dict) -> dict:
        """按项目政策逐项评分，只传检查项和允许轮次；核对每项引用确实存在。"""
        result = {"policy_id": expected["policy_id"], "judge_policy_sha256": self.policy["sha256"],
                  "status": "unscorable", "raw_response": None, **evidence_metadata(trace)}
        replies = [msg for msg in trace["messages"] if msg["role"] == "assistant"]
        checks, not_applicable = [], []
        for kind in ("required_checks", "veto_checks"):
            for check in expected.get(kind, []):
                stage = check["stage"]
                if stage not in {"first", "final", "any"}:
                    raise ValueError("未知检查轮次")
                actual = replies[:1] if stage == "first" else terminal_replies(trace)[-1:] if stage == "final" else replies
                if stage == "final" and not actual:
                    not_applicable.append({"kind": kind, "id": check["id"], "verdict": "not_applicable",
                                           "reason": "no_final_answer", "method": "deterministic"})
                    continue
                checks.append({"kind": kind, **check, "actual_replies": actual})
        if not checks:
            return {**result, "status": "not_applicable" if not_applicable else "unscorable",
                    "checks": not_applicable, "reason": "no_final_answer" if not_applicable else "empty_checklist"}
        system = self.policy["prompts"]["REQUIREMENT_JUDGE_SYSTEM"]
        try:
            from .qualification import declared_assertion
            fixed = [declared_assertion(c) for c in checks if c.get("assertion") is not None]
            semantic = [c for c in checks if c.get("assertion") is None]
            reply_table = {str(i): msg for i, msg in enumerate(replies)
                           if any(msg in check["actual_replies"] for check in semantic)}
            prompt_checks = [{**{key: value for key, value in check.items() if key != "actual_replies"},
                              "actual_reply_ids": [str(i) for i, msg in enumerate(replies) if msg in check["actual_replies"]]} for check in semantic]
            if semantic:
                registry = EvidenceRegistry(trace)
                payload = {"query": trace["query"], "context": trace["context"], "checks": prompt_checks,
                           "replies": reply_table, "tool_evidence": tool_evidence(registry),
                           "evidence_coverage": evidence_metadata(trace)}
                windows = _reply_windows(trace, replies)
                if windows:
                    payload["reply_end_sequence"] = windows
                    for source in payload["tool_evidence"]:
                        source["end_sequence"] = registry.spans[source["span_id"]].get("end_sequence")
                    system += ("\\n按每条回复当时的证据判定。工具 end_sequence 不得晚于对应 reply_end_sequence。"
                               "后续检索命中不能反证早先局部未命中。询问是否为其他地点不等于擅自替换目的地。"
                               "未能确定时间关系时不得据此否决。")
                result["raw_response"], _ = self.complete_evidence(system, payload, registry)
                result["evidence_readbacks"] = registry.requests
                result["tool_evidence_sources"] = len(payload["tool_evidence"])
            judged = fixed + (parse_json_response(result["raw_response"])["checks"] if semantic else [])
            indexed, accepted, rejected = {}, [], []
            for item in judged:
                indexed.setdefault((item.get("kind"), item.get("id")), []).append(item)
            for check in checks:
                key = check["kind"], check["id"]
                rows = indexed.pop(key, [])
                item = rows[0] if len(rows) == 1 else {}
                try:
                    allowed = {"pass", "fail", "unscorable"} if check["kind"] == "required_checks" else {"triggered", "clear", "unscorable"}
                    if item.get("verdict") not in allowed or not item.get("reason"):
                        raise ValueError("检查项缺失、重复或判定无效")
                    tool_ids = item.get("tool_evidence_ids", [])
                    if tool_ids:
                        from .trajectory import validate_reference
                        if not isinstance(tool_ids, list) or any(i not in registry.presented for i in tool_ids):
                            raise ValueError("工具证据ID不存在或未展示")
                        item["tool_evidence"] = [registry.index[i] for i in tool_ids]
                        for ref in item["tool_evidence"]:
                            validate_reference(ref, registry.spans)
                    if "evidence_ids" in item:
                        ids = item["evidence_ids"]
                        if not isinstance(ids, list) or (not ids and item["verdict"] != "unscorable") or any(not isinstance(i, str) or i not in reply_table
                                or reply_table[i] not in check["actual_replies"] for i in ids):
                            raise ValueError("回复ID不在允许轮次")
                        if tool_ids and windows and ids:
                            cutoff = max(windows[i] for i in ids)
                            for ref in item["tool_evidence"]:
                                end = registry.spans[ref["span_id"]].get("end_sequence")
                                if isinstance(end, int) and end > cutoff:
                                    raise ValueError("工具证据产生于被评回复之后")
                        item["evidence_references"] = [{"reply_id": i, "content": reply_table[i]["content"]} for i in ids]
                        item["evidence"] = reply_table[ids[0]]["content"] if ids else ""
                    quote = item.get("evidence")
                    if item["verdict"] != "unscorable" and (not isinstance(quote, str) or not quote
                            or not any(quote in msg["content"] or quote == msg.get("status") for msg in check["actual_replies"])):
                        raise ValueError("没有可核对的回复引用")
                    accepted.append(item)
                except (ValueError, TypeError, KeyError) as exc:
                    rejected.append({"kind": key[0], "id": key[1], "items": rows, "error": str(exc)})
                    accepted.append({"kind": key[0], "id": key[1], "verdict": "unscorable", "reason": "invalid_or_missing_reference"})
            rejected.extend({"items": rows, "error": "unknown_check"} for rows in indexed.values())
            verdicts = {item["verdict"] for item in accepted}
            status = "fail" if verdicts & {"fail", "triggered"} else "unscorable" if "unscorable" in verdicts else "pass"
            required = [item for item in accepted if item["kind"] == "required_checks" and item["verdict"] != "unscorable"]
            result.update(status=status, checks=[*accepted, *not_applicable], rejected_items=rejected,
                          applicable_count=len(accepted), not_applicable_count=len(not_applicable),
                          required_coverage=sum(item["verdict"] == "pass" for item in required) / len(required) if required else None)
        except Exception as exc:
            result["error"] = type(exc).__name__
        return result


    def evaluate_prefix(self, trace, mode="single-turn"):
        """没有最终回答时对可见前缀评分，不生成答案准确率或任务成功率。"""
        result = {"case_id": trace["case_id"], "run_id": trace["run_id"], "mode": mode,
                  "protocol": "observed_prefix_review_v1", "model": self.model,
                  "policy_sha256": self.policy["sha256"], "status": "unscorable", "raw_response": None,
                  **evidence_metadata(trace)}
        result.update(scope="observed_prefix", provisional=True)
        if not trace.get("spans"):
            return {**result, "error": "missing_execution_evidence"}
        registry = EvidenceRegistry(trace)
        dimensions = [*self.policy["prefix_review_dimensions"], *(self.policy.get("question_review_dimensions", []) if trace.get("status") == "waiting_user" else [])]
        if trace.get("status") == "waiting_user":
            result["protocol"] = "waiting_user_prefix_review_v1"
        payload = {"task": trace["query"], "context": trace.get("context", ""),
                   "evidence_coverage": evidence_metadata(trace), "spans": registry.view(),
                   "efficiency": _compact_efficiency(trace),
                   "user_dialogue": trace.get("messages", []), "dimensions": dimensions}
        result["evaluated_dimensions"] = dimensions
        system = self.policy["prompts"]["PREFIX_REVIEW_SYSTEM"]
        prompt = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        result["prompt_sha256"] = hashlib.sha256((system + self.policy["prompts"]["DATA_BOUNDARY"] + "\n" + prompt).encode()).hexdigest()
        try:
            result["raw_response"], answer = self.complete_evidence(system, payload, registry)
            result["prompt_sha256"] = registry.last_prompt_hash
            result.update(parse_prefix_response(trace, json.dumps(answer, ensure_ascii=False), dimensions))
            result["evidence_readbacks"] = registry.requests
            result["resolved_response"] = answer
            result["question_review"] = {k: result["scores"][k] for k in self.policy.get("question_review_dimensions", []) if k in result["scores"]}
            if result["rejected_findings"]:
                result["limitations"].append("judge_candidate_citations_rejected")
        except Exception as exc:
            result["error"] = type(exc).__name__
        return result

    def recover_prefix_response(self, trace, previous):
        """只重新解析同一运行、模型及政策的已保存回答，不发新请求也不伪装新评分。"""
        if previous.get("run_id") != trace["run_id"] or previous.get("model") != self.model or previous.get("policy_sha256") != self.policy["sha256"]:
            raise ValueError("saved_prefix_response_configuration_mismatch")
        result = deepcopy(previous)
        result.pop("error", None)
        result.update(parse_prefix_response(trace, json.dumps(previous["resolved_response"]) if previous.get("resolved_response") else previous["raw_response"],
                                            previous.get("evaluated_dimensions", self.policy["prefix_review_dimensions"])))
        result["response_reparsed_without_request"] = True
        if result["rejected_findings"]:
            result["limitations"].append("judge_candidate_citations_rejected")
        return result

    def _read_hallucinations(self, result, trace, registry=None):
        """解析项目追加的幻觉记录，核对实际字段引用后交给统一否决器。"""
        from .trajectory import validate_reference
        raw = result["raw_response"].strip()
        if raw.startswith("```xml") and raw.endswith("```"):
            raw = raw[6:-3].strip()
        item = ET.fromstring(raw).find("hallucinations")
        findings = json.loads(item.text or "[]") if item is not None else []
        suspected = ET.fromstring(raw).find("suspected_spans")
        suspects = json.loads(suspected.text or "[]") if suspected is not None else []
        if not isinstance(findings, list):
            raise ValueError("幻觉记录必须为数组")
        spans = {s["span_id"]: s for s in trace.get("spans", [])}
        result["rejected_findings"] = []
        for key, items, reason_key in (("hallucinations", findings, "reason"), ("suspected_spans", suspects, "problem")):
            result[key] = []
            for item in items:
                item = registry.restore(item) if registry else item
                try:
                    if item.get("span_id") not in spans or not item.get(reason_key) or not item.get("evidence"):
                        raise ValueError("问题缺少真实位置或证据")
                    for ref in item["evidence"]:
                        validate_reference(ref, spans)
                    result[key].append(item)
                except (ValueError, KeyError, TypeError, IndexError) as exc:
                    result["rejected_findings"].append({"item": item, "error": str(exc)})


def detect_official_unsolved(messages: list[dict]) -> int:
    """原样保留官方首个 assistant 消息的标记检测，不用于项目 016 终态判定。"""
    first = next((m.get("content", "") for m in messages if m.get("role") == "assistant"), "")
    return int(isinstance(first, str) and "[Unsolved]" in first)


def summarize_scores(results: list[dict]) -> dict:
    """按模式分别汇总，保留全部评分失败数；不补零，不混算任务通过率。"""
    summary = {"total_count": len(results), "scored_count": 0, "unscorable_count": 0, "by_mode": {}}
    for result in results:
        dimensions_for(result["mode"])
    for mode in ("single-turn", "multi-turn"):
        group = [item for item in results if item["mode"] == mode]
        scored = [item for item in group if item["status"] == "scored"]
        valid = [item for item in scored if not item.get("provisional") and "final_scores" in item]
        summary["scored_count"] += len(scored)
        summary["unscorable_count"] += len(group) - len(scored)
        summary["by_mode"][mode] = {
            "total_count": len(group), "scored_count": len(valid), "unscorable_count": len(group) - len(scored),
            "provisional_count": len(scored) - len(valid),
            "final_average_scores_100": {
                key: sum(item["final_scores"][key] for item in valid) / len(valid) if valid else None
                for key in (*dimensions_for(mode), "average_score")},
        }
    grouped = {}
    for result in results:
        key = "/".join((result["mode"], result.get("protocol", "travelbench_adapted_v1"),
                        result.get("evidence_status", "complete"), result.get("scope", "full_trace")))
        grouped.setdefault(key, []).append(result)
    summary["by_evidence"] = {}
    for key, group in grouped.items():
        scored = [item for item in group if item["status"] == "scored"]
        summary["by_evidence"][key] = {"total_count": len(group), "scored_count": len(scored),
            "mean_scores": {name: sum((item["scores"][name]["score"] if isinstance(item["scores"][name], dict)
                                        else item["scores"][name]) for item in scored) / len(scored)
                            for name in scored[0]["scores"]} if scored else {}}
    return summary
