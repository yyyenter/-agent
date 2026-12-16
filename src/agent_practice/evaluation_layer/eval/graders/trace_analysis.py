"""确定性分析已采集的 span；不访问快照文件、模型、配置或网络。

保留调用位置和缺失信息，重复及参数变体只是诊断证据，不直接扣业务分。
"""

import json
import math
from collections import Counter, defaultdict


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _union_ms(spans):
    intervals = sorted((s['start_time_unix_nano'], s['end_time_unix_nano']) for s in spans
                       if type(s.get('start_time_unix_nano')) is int
                       and type(s.get('end_time_unix_nano')) is int
                       and s['end_time_unix_nano'] >= s['start_time_unix_nano'])
    if not intervals:
        return None
    end, total = intervals[0][0], 0
    for left, right in intervals:
        total += max(0, right - max(left, end))
        end = max(end, right)
    return total / 1e6


def _messages(output):
    if not isinstance(output, dict):
        return []
    update = output.get('update', output)
    return update.get('messages', []) if isinstance(update, dict) else []


def _usage(span):
    output = span.get('output')
    if isinstance(output, dict):
        return (output.get('llm_output') or {}).get('token_usage') or {}
    return {}


def _input_size(ancestors):
    """只计算实际记录消息的字符；不把字符数当 token 或重建截断内容。"""
    for source in ancestors:
        if source.get('kind') != 'chain':
            continue
        value = source.get('input')
        messages = value.get('messages') if isinstance(value, dict) else value
        if not isinstance(messages, list):
            continue
        texts = [m.get('content') for m in messages if isinstance(m, dict) and isinstance(m.get('content'), str)]
        if not texts:
            continue
        sections = {}
        for m in messages:
            if not isinstance(m, dict) or m.get('type', m.get('role')) not in {'human', 'user'}:
                continue
            try:
                payload = json.loads(m.get('content', ''))
            except (TypeError, ValueError):
                continue
            parts = payload.get('本次任务参考资料') if isinstance(payload, dict) else None
            if isinstance(parts, dict):
                sections = {k: len(json.dumps(v, ensure_ascii=False, separators=(',', ':'))) for k, v in parts.items()}
        return {'source_span_id': source.get('span_id'), 'recorded_content_chars': sum(map(len, texts)),
                'section_compact_chars': sections, 'basis': 'recorded_chain_messages_not_wire_bytes'}
    return None


def _read_kind(pointer):
    if not pointer:
        return 'directory'
    if pointer == '/context' or pointer.startswith('/context/request'):
        return 'request_context'
    if pointer.startswith('/dependency_results'):
        return 'dependency'
    return {'/previous_results': 'previous_results', '/task': 'task',
            '/confirmed_preferences': 'confirmed_preferences'}.get(pointer, 'other')


def analyze_trace(trace):
    """返回可定位的明细、覆盖率与候选问题；未采集的原因/耗时返回未知。"""
    spans = trace.get('spans', [])
    by_id = {s['span_id']: s for s in spans if s.get('span_id')}

    def ancestors(span):
        seen = set()
        while span and span.get('span_id') not in seen:
            seen.add(span.get('span_id'))
            yield span
            span = by_id.get(span.get('parent_span_id'))

    def owner(span):
        return next((s for s in ancestors(span) if s.get('kind') == 'node'), {})

    def attempt(node):
        output = node.get('output')
        return (output.get('current_attempt') or {}) if isinstance(output, dict) else {}

    def fingerprint(span):
        return span.get('name'), json.dumps(span.get('input'), sort_keys=True, ensure_ascii=False)

    def ordering(span):
        return span.get('start_time_unix_nano') if type(span.get('start_time_unix_nano')) is int else math.inf

    models = sorted((s for s in spans if s.get('kind') == 'llm'), key=ordering)
    ledger = trace.get('agent_call_accounting', {}).get('calls', [])
    # 只有完整顺序和阶段/状态均吻合时附加账本编号；否则仍用原始 span 计时。
    serial_models = all((models[i].get('end_time_unix_nano') if type(models[i].get('end_time_unix_nano')) is int else math.inf) <= ordering(models[i + 1])
                        for i in range(len(models) - 1))
    ordered_match = bool(models) and serial_models and len(models) == len(ledger) and all(
        ordering(s) != math.inf and (c.get('checkpoint_ns') or c.get('node', '')).split(':')[0] == owner(s).get('name')
        and (c.get('status') == 'failed') == bool(s.get('error')) for s, c in zip(models, ledger))
    model_rows, producers = {}, {}
    for i, s in enumerate(models):
        node = owner(s)
        chain = next((a for a in ancestors(s) if a.get('kind') == 'chain' and a.get('name') == 'model'), {})
        calls = [c for m in _messages(chain.get('output')) for c in m.get('tool_calls', [])]
        u = _usage(s)
        account = ledger[i] if ordered_match else {}
        elapsed = account.get('duration_seconds')
        elapsed_ms = elapsed * 1000 if _number(elapsed) else s.get('duration_ms')
        row = {'span_id': s.get('span_id'), 'node_span_id': node.get('span_id'), 'node': node.get('name'),
               'task_id': attempt(node).get('task_id'), 'logical_call_index': account.get('index'),
               'duration_ms': elapsed_ms if _number(elapsed_ms) else None,
               'timing_basis': 'ordered_ledger' if _number(elapsed) else 'llm_span',
               'phase': 'collection' if chain else 'post_execution_routing' if node.get('name') == 'executor_node' else 'node_model',
               'input_tokens': u.get('prompt_tokens', s.get('metadata', {}).get('input_token_count')),
               'output_tokens': u.get('completion_tokens', s.get('metadata', {}).get('output_token_count')),
               'reasoning_tokens': (u.get('completion_tokens_details') or {}).get('reasoning_tokens'),
               'cached_input_tokens': (u.get('prompt_tokens_details') or {}).get('cached_tokens'),
               'input_size': _input_size(ancestors(s)),
               'status': 'failed' if s.get('error') else 'completed'}
        model_rows[s['span_id']] = row
        for call in calls:
            if call.get('id'):
                producers[call['id']] = row

    nodes = [s for s in spans if s.get('kind') == 'node']
    physical = sorted((s for s in spans if s.get('metadata', {}).get('evaluation_mcp_attempt')), key=ordering)
    records, reads, node_rows = {}, {}, []
    for n in nodes:
        a = attempt(n)
        data = a.get('result_data') or {}
        for index, r in enumerate(data.get('tool_results', [])):
            if isinstance(r, dict) and r.get('call_id') and r['call_id'] not in records:
                records[r['call_id']] = (r, n, index)
        for index, r in enumerate(data.get('context_reads', []) if n.get('name') == 'executor_node' else []):
            key = r.get('tool_call_id') or (n['span_id'], index)
            if key in reads:
                continue
            args, result = r.get('arguments') or {}, r.get('result') or {}
            producer = producers.get(r.get('tool_call_id'), {})
            reads[key] = {'node_span_id': n['span_id'], 'task_id': a.get('task_id'),
                          'tool_call_id': r.get('tool_call_id'), 'arguments': args,
                          'tool': r.get('tool', 'read_local_context'),
                          'kind': 'tool_result' if r.get('tool') == 'read_tool_result' else _read_kind(args.get('pointer', '')),
                          'total_chars': result.get('total_chars'),
                          'truncated': result.get('truncated'), 'next_offset': result.get('next_offset'),
                          'error_code': result.get('error_code'), 'reason_status': 'unlabeled',
                          'producer_span_id': producer.get('span_id'),
                          'producer_call_index': producer.get('logical_call_index'),
                          'producer_duration_ms': producer.get('duration_ms'),
                          'evidence': {'span_id': n['span_id'], 'path': ['output', 'current_attempt', 'result_data', 'context_reads', index]}}
        children = [s for s in spans if owner(s).get('span_id') == n['span_id']]
        owned_models = [r for r in model_rows.values() if r['node_span_id'] == n['span_id']]
        batches = [s for s in children if s.get('kind') == 'chain' and s.get('name') == 'tools']
        tool_spans = [s for s in physical if owner(s).get('span_id') == n['span_id']]
        read_models = {r['producer_span_id'] for r in reads.values() if r['node_span_id'] == n['span_id'] and r['producer_span_id']}
        read_batches = [s for s in batches if any(m.get('name') in {'read_local_context', 'read_tool_result'} for m in _messages(s.get('output')))]
        row = {'node_span_id': n['span_id'], 'node': n.get('name'), 'task_id': a.get('task_id'), 'duration_ms': n.get('duration_ms'),
               'model_calls': len(owned_models), 'model_duration_sum_ms': sum(r['duration_ms'] or 0 for r in owned_models) if owned_models else None,
               'collection_model_calls': sum(r['phase'] == 'collection' for r in owned_models),
               'routing_model_calls': sum(r['phase'] == 'post_execution_routing' for r in owned_models),
               'routing_duration_ms': sum(r['duration_ms'] or 0 for r in owned_models if r['phase'] == 'post_execution_routing') if owned_models else None,
               'physical_tool_calls': len(tool_spans), 'physical_tool_union_ms': _union_ms(tool_spans),
               'tool_batch_union_ms': _union_ms(batches), 'local_context_reads': sum(r['node_span_id'] == n['span_id'] for r in reads.values()),
               'context_read_model_rounds': len(read_models),
               'context_read_model_duration_ms': sum(model_rows[k]['duration_ms'] or 0 for k in read_models) if read_models else None,
               'context_read_batch_union_ms': _union_ms(read_batches),
               'input_token_sum': sum(r['input_tokens'] or 0 for r in owned_models),
               'input_token_max': max((r['input_tokens'] for r in owned_models if _number(r['input_tokens'])), default=None),
               'usage_complete': bool(owned_models) and all(_number(r['input_tokens']) and _number(r['output_tokens']) for r in owned_models)}
        node_rows.append(row)

    grouped = defaultdict(list)
    for s in physical:
        grouped[fingerprint(s)].append(s)
    duplicates = []
    for group in grouped.values():
        for repeat in group[1:]:
            first = group[0]
            duplicates.append({'tool': repeat['name'], 'arguments': repeat.get('input'),
                               'first_span_id': first['span_id'], 'repeat_span_id': repeat['span_id'],
                               'first_task_id': attempt(owner(first)).get('task_id'),
                               'repeat_task_id': attempt(owner(repeat)).get('task_id'),
                               'first_duration_ms': first.get('duration_ms'), 'repeat_duration_ms': repeat.get('duration_ms'),
                               'verdict': 'needs_review', 'refresh_necessity': 'unknown'})
    variants, seen_routes = [], {}
    for s in physical:
        args = s.get('input')
        if not s['name'].endswith('maps_direction_transit_integrated') or not isinstance(args, dict):
            continue
        identity = (s['name'], json.dumps({k: v for k, v in args.items() if k not in {'city', 'cityd'}}, sort_keys=True))
        first = seen_routes.setdefault(identity, s)
        # 已在精确重复中出现的参数不再计入变体，避免两种口径重叠。
        if first is s or fingerprint(s) == fingerprint(first) or grouped[fingerprint(s)][0] is not s:
            continue
        variants.append({'first_span_id': first['span_id'], 'repeat_span_id': s['span_id'],
                         'tool': s['name'], 'first_arguments': first.get('input'), 'arguments': args,
                         'duration_ms': s.get('duration_ms'), 'verdict': 'needs_review',
                         'reason': 'same_route_other_parameters_city_changed_not_proven_equivalent'})
    rejected = []
    for record, node, index in records.values():
        if record.get('error_code') and record.get('attempt_count') == 0:
            producer = producers.get(record.get('parent_call_id') or record.get('call_id'), {})
            rejected.append({'call_id': record['call_id'], 'tool': record.get('tool'), 'arguments': record.get('arguments'),
                             'error_code': record['error_code'], 'attempt_count': 0, 'duration_ms': record.get('duration_ms'),
                             'producer_span_id': producer.get('span_id'), 'producer_call_index': producer.get('logical_call_index'),
                             'producer_duration_ms': producer.get('duration_ms'),
                             'evidence': {'span_id': node['span_id'], 'path': ['output', 'current_attempt', 'result_data', 'tool_results', index]}})
    failures = []
    for s in models:
        if s.get('error'):
            error_parent = next((a for a in ancestors(s) if a is not s and a.get('error')), {})
            failures.append({**model_rows[s['span_id']], 'error': s['error'],
                             'parent_error': error_parent.get('error'), 'parent_span_id': error_parent.get('span_id')})

    # 比较实际送入模型的工具摘录与同一 call_id 的完整结果；无法解析的消息不猜补。
    projection_losses, parsed_messages = [], 0
    for s in spans:
        if s.get('kind') != 'chain' or s.get('name') != 'tools':
            continue
        for message in _messages(s.get('output')):
            try:
                payload = json.loads(message.get('content', ''))
            except (ValueError, TypeError):
                continue
            if not isinstance(payload, dict):
                continue
            parsed_messages += 1
            for view in payload.get('tool_results', [payload]):
                if not isinstance(view, dict) or view.get('call_id') not in records:
                    continue
                record, node, index = records[view['call_id']]
                projected = view.get('data')
                if 'maps_direction_' not in record.get('tool', '') or not isinstance(projected, dict) or projected.get('truncated') is not True:
                    continue
                paths = {e.get('path') for e in projected.get('excerpts', []) if isinstance(e, dict)}
                missing = []
                for path in [('distance',), ('transits', 0, 'duration'), ('paths', 0, 'distance'), ('paths', 0, 'duration')]:
                    raw = record.get('data')
                    try:
                        for key in path:
                            raw = raw[key]
                    except (TypeError, KeyError, IndexError):
                        continue
                    if raw is not None and raw != '' and '/' + '/'.join(map(str, path)) not in paths:
                        missing.append({'path': list(path), 'value': raw})
                if missing:
                    projection_losses.append({'source_call_id': record['call_id'], 'tool': record.get('tool'),
                                              'model_tool_message_span_id': s['span_id'], 'missing_fields': missing,
                                              'source_evidence': {'span_id': node['span_id'], 'path': ['output', 'current_attempt', 'result_data', 'tool_results', index, 'data']},
                                              'verdict': 'observed_view_omission', 'caused_retry': 'unknown'})
    producer_ids = {r['producer_span_id'] for r in reads.values() if r['producer_span_id']}
    return {'schema_version': 'trace_diagnostics_v1', 'basis': 'observed_trace',
            'provisional': not trace.get('observations_complete', False),
            'coverage': {'llm_spans': len(models), 'ledger_alignment': 'ordered_stage_status_match' if ordered_match else 'unavailable',
                         'unowned_llm_spans': sum(r['node_span_id'] is None for r in model_rows.values()),
                         'parsed_tool_messages': parsed_messages,
                         'physical_tools_with_timestamps': sum(ordering(s) != math.inf and type(s.get('end_time_unix_nano')) is int for s in physical)},
            'node_details': node_rows, 'model_calls': list(model_rows.values()), 'model_failures': failures,
            'duplicate_queries': duplicates,
            'duplicate_query_duration_sum_ms': sum(d['repeat_duration_ms'] or 0 for d in duplicates),
            'duplicate_query_union_ms': _union_ms([by_id[d['repeat_span_id']] for d in duplicates]),
            'route_parameter_variants': variants, 'preflight_rejections': rejected,
            'context_access': {'reads': list(reads.values()), 'read_count': len(reads),
                               'by_tool': dict(Counter(r['tool'] for r in reads.values())),
                               'by_kind': dict(Counter(r['kind'] for r in reads.values())),
                               'model_rounds': len(producer_ids),
                               'producer_model_duration_ms': sum(model_rows[k]['duration_ms'] or 0 for k in producer_ids) if producer_ids else None,
                               'unmatched_reads': sum(not r['producer_span_id'] for r in reads.values()),
                               'plan_reference_ambiguity_count': None, 'reason_label_status': 'not_annotated'},
            'tool_projection_omissions': projection_losses,
            'limitations': ['timings_overlap_do_not_add_parent_and_child', 'observed_duration_is_not_guaranteed_savings',
                            'duplicates_and_city_variants_require_business_review', 'read_count_is_not_plan_ambiguity_count',
                            'missing_spans_or_unparsed_messages_limit_negative_claims']}


def main(argv=None):
    """只分析已保存报告/Trace；独立于真实运行和 LLM 裁判入口。"""
    import argparse
    from pathlib import Path
    from ..adapters.artifacts import save_json
    from ..adapters.tracing import json_value
    from .diagnostic_report import render_trace_analysis

    parser = argparse.ArgumentParser(description='离线生成 Trace 诊断，不运行 Agent 或裁判')
    parser.add_argument('source', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.source.resolve() in {(args.output_dir / name).resolve() for name in ('trace-analysis.json', 'trace-analysis.md')}:
        parser.error('诊断输出不能覆盖原始输入；请选择另一个 output-dir')
    document = json.loads(args.source.read_text(encoding='utf-8-sig'))
    trace = document.get('trace', document)
    if not isinstance(trace, dict) or not isinstance(trace.get('spans'), list):
        parser.error('输入必须是已有脱敏评估报告或含 spans 数组的 Trace')
    analysis = analyze_trace(trace)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.output_dir / 'trace-analysis.json', analysis)
    (args.output_dir / 'trace-analysis.md').write_text(render_trace_analysis(json_value(analysis)), encoding='utf-8')
    print(args.output_dir / 'trace-analysis.md')


if __name__ == '__main__':
    main()
