"""确定性诊断的反例回归：并发、共享成本、采集缺失与证据引用。"""

from copy import deepcopy
import json

from agent_practice.evaluation_layer.eval.graders.trace_analysis import analyze_trace
from agent_practice.evaluation_layer.eval.graders.diagnostic_report import render_trace_analysis
from agent_practice.evaluation_layer.eval.graders.llm_judge import _compact_efficiency


def span(key, kind, name, start=0, end=10, parent=None, **fields):
    return {'span_id': key, 'kind': kind, 'name': name, 'parent_span_id': parent,
            'start_time_unix_nano': int(start * 1e9), 'end_time_unix_nano': int(end * 1e9),
            'duration_ms': (end - start) * 1000, **fields}


def node(records=(), reads=()):
    return span('n', 'node', 'executor_node', output={'current_attempt': {'task_id': 'route',
        'result_data': {'tool_results': list(records), 'context_reads': list(reads)}}})


def test_duplicate_network_time_uses_interval_union_and_does_not_decide_business_failure():
    tool = 'amap__maps_direction_driving'
    items = [span(str(i), 'tool', tool, start, end, input={'origin': 'a', 'destination': 'b'},
                  metadata={'evaluation_mcp_attempt': True})
             for i, (start, end) in enumerate([(0, 1), (2, 5), (3, 6)])]
    result = analyze_trace({'spans': items})
    assert len(result['duplicate_queries']) == 2
    assert result['duplicate_query_duration_sum_ms'] == 6000
    assert result['duplicate_query_union_ms'] == 4000
    assert all(d['verdict'] == 'needs_review' for d in result['duplicate_queries'])


def test_reads_and_rejections_share_producer_cost_without_multiplying_it():
    reads = [{'tool_call_id': key, 'arguments': {'pointer': '/dependency_results', 'offset': offset},
              'result': {'total_chars': 9000, 'truncated': True}} for key, offset in [('r1', 0), ('r2', 4000)]]
    records = [{'call_id': key, 'parent_call_id': 'p', 'error_code': 'duplicate_tool_call',
                'duration_ms': 0, 'attempt_count': 0} for key in ['b1', 'b2']]
    chains = [span('c1', 'chain', 'model', 0, 1, 'n', output={'update': {'messages': [
        {'tool_calls': [{'id': 'r1'}, {'id': 'r2'}]}]}}),
        span('c2', 'chain', 'model', 2, 3, 'n', output={'update': {'messages': [{'tool_calls': [{'id': 'p'}]}]}})]
    llms = [span('l1', 'llm', 'ChatOpenAI', 0, 1, 'c1'), span('l2', 'llm', 'ChatOpenAI', 2, 3, 'c2')]
    copied = deepcopy(node(records, reads))
    copied.update(span_id='review', kind='node', name='replan_node')
    result = analyze_trace({'spans': [node(records, reads), *chains, *llms, copied]})
    access = result['context_access']
    assert access['read_count'] == 2 and access['model_rounds'] == 1
    assert access['producer_model_duration_ms'] == 1000
    assert access['plan_reference_ambiguity_count'] is None
    assert len(result['preflight_rejections']) == 2
    assert {r['producer_span_id'] for r in result['preflight_rejections']} == {'l2'}
    assert {r['attempt_count'] for r in result['preflight_rejections']} == {0}


def test_city_variant_candidates_do_not_assume_equal_city_or_overlap_exact_duplicates():
    args = {'origin': 'a', 'destination': 'b', 'city': 'A', 'cityd': 'A'}
    items = [span(str(i), 'tool', 'amap__maps_direction_transit_integrated', i, i + 1,
                  input={**args, 'city': city, 'cityd': city}, metadata={'evaluation_mcp_attempt': True})
             for i, city in enumerate(['A', 'B', 'B', 'A'])]
    result = analyze_trace({'spans': items})
    assert len(result['duplicate_queries']) == 2
    assert len(result['route_parameter_variants']) == 1
    assert result['route_parameter_variants'][0]['verdict'] == 'needs_review'
    assert 'not_proven_equivalent' in result['route_parameter_variants'][0]['reason']


def test_exact_validation_error_is_recovered_from_parent_and_missing_ledger_is_allowed():
    parent = span('c', 'chain', 'RunnableSequence', parent='n',
                  error={'type': 'ValidationError', 'message': "decision=ask_user, question=None"})
    llm = span('l', 'llm', 'ChatOpenAI', 1, 4, 'c', error={'type': 'execution_error', 'message': 'ValidationError'})
    result = analyze_trace({'spans': [node(), parent, llm]})
    failure = result['model_failures'][0]
    assert failure['parent_error'] == parent['error'] and failure['duration_ms'] == 3000
    assert failure['phase'] == 'post_execution_routing'
    assert failure['logical_call_index'] is None
    assert result['coverage']['ledger_alignment'] == 'unavailable'


def test_projection_omission_requires_raw_field_and_exact_call_id():
    tool = 'amap__maps_direction_transit_integrated'
    raw = {'distance': '1200', 'transits': [{'duration': '300'}]}
    record = {'call_id': 'known', 'tool': tool, 'data': raw}
    empty = {'call_id': 'empty', 'tool': tool, 'data': {'distance': None}}
    view = {'call_id': 'known', 'tool': tool, 'data': {'truncated': True,
                                                   'excerpts': [{'path': '/distance', 'value': '1200'}]}}
    messages = [{'content': json.dumps({'tool_results': [view, {**view, 'call_id': 'empty', 'data': {'truncated': True, 'excerpts': []}}]})}, {'content': '{broken'},
                {'content': json.dumps({'tool_results': [{**view, 'call_id': 'unknown'}]})}]
    tools = span('batch', 'chain', 'tools', parent='n', output={'messages': messages})
    result = analyze_trace({'spans': [node([record, empty]), tools]})
    losses = result['tool_projection_omissions']
    assert len(losses) == 1 and losses[0]['source_call_id'] == 'known'
    assert losses[0]['missing_fields'] == [{'path': ['transits', 0, 'duration'], 'value': '300'}]
    assert losses[0]['caused_retry'] == 'unknown'
    assert losses[0]['source_evidence']['span_id'] == 'n'


def test_missing_timestamps_and_cyclic_parent_links_do_not_invent_durations():
    result = analyze_trace({'spans': [
        {'span_id': 'a', 'parent_span_id': 'b', 'kind': 'llm', 'name': 'ChatOpenAI'},
        {'span_id': 'b', 'parent_span_id': 'a', 'kind': 'chain', 'name': 'unknown'},
        {'span_id': 'pending', 'kind': 'llm', 'name': 'ChatOpenAI', 'end_time_unix_nano': None},
        {'span_id': 't1', 'kind': 'tool', 'name': 'x', 'metadata': {'evaluation_mcp_attempt': True}},
        {'span_id': 't2', 'kind': 'tool', 'name': 'x', 'metadata': {'evaluation_mcp_attempt': True}}]})
    assert result['model_calls'][0]['duration_ms'] is None
    assert result['duplicate_query_union_ms'] is None
    assert result['coverage']['unowned_llm_spans'] == 2


def test_markdown_has_diagnostic_tables_and_judge_only_receives_small_summary():
    trace = {'spans': [node()]}
    analysis = analyze_trace(trace)
    text = render_trace_analysis(analysis)
    assert '实际精确重复查询' in text and '读取明细' in text and '模型及输出校验失败' in text
    assert 'PLAN 指代歧义次数：未知' in text
    compact = _compact_efficiency(trace)
    assert 'trace_analysis' not in compact
    assert compact['diagnostic_summary']['plan_reference_ambiguity_count'] is None


def test_parallel_models_do_not_claim_chronological_ledger_alignment():
    models = [span('l1', 'llm', 'ChatOpenAI', 1, 4, 'n'), span('l2', 'llm', 'ChatOpenAI', 2, 5, 'n')]
    ledger = [{'index': i, 'node': 'executor_node', 'status': 'completed', 'duration_seconds': 20} for i in [1, 2]]
    result = analyze_trace({'spans': [node(), *models], 'agent_call_accounting': {'calls': ledger}})
    assert result['coverage']['ledger_alignment'] == 'unavailable'
    assert all(m['duration_ms'] == 3000 and m['logical_call_index'] is None for m in result['model_calls'])


def test_recorded_input_size_is_separate_from_tokens_and_keeps_section_boundaries():
    text = json.dumps({'本次任务参考资料': {'routes': [1, 2], 'summary': 'ok'}})
    chain = span('c', 'chain', 'RunnableSequence', parent='n', input=[{'type': 'human', 'content': text}])
    result = analyze_trace({'spans': [node(), chain, span('l', 'llm', 'ChatOpenAI', parent='c')]})
    row = result['model_calls'][0]
    assert row['input_size']['recorded_content_chars'] == len(text)
    assert row['input_size']['section_compact_chars']['routes'] == len('[1,2]')
    assert row['input_tokens'] is None
