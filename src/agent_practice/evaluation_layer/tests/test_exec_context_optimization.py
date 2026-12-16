"""针对真实返工形态验证投影、结果回读、缓存时效及追问契约；全程离线。"""

import asyncio
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json

from langchain_core.messages import AIMessage, ToolMessage
import pytest

from agent_practice.work.context import tool_data_for_model
from agent_practice.work.execution_context import execution_scope
from agent_practice.work.PLAN_API import Executor_node as executor
from agent_practice.work.PLAN_API.PLAN_contrast import (
    ExecuteInput, ExecuteQuestionDecision, ExecuteQuestionRequest, TaskAttempt,
)
from agent_practice.work.tools.local_context import RESULT_TOOL_NAME, read_tool_result
from test_execution_recovery import task, tool_call, tool_runtime
from test_travelbench_adapters import offline_only


def test_transit_totals_survive_many_matching_stop_names_without_changing_raw_data():
    raw = {'origin': '1,2', 'destination': '3,4', 'distance': '12000', 'transits': [
        {'duration': '2600', 'segments': [{'name': '南京当前位置月苑站', 'steps': [
            {'name': '南京当前位置月苑站' * 15, 'duration': '5', 'distance': '7'} for _ in range(80)]}]}]}
    before = deepcopy(raw)
    view = tool_data_for_model(raw, focus='南京当前位置月苑路线距离时长', max_chars=1800)
    values = {e['path']: e['value'] for e in view['excerpts']}
    assert values['/distance'] == '12000' and values['/transits/0/duration'] == '2600'
    assert raw == before and view['truncated'] is True
    assert len(json.dumps(view, ensure_ascii=False)) <= 1800


def test_result_reader_uses_exact_source_and_json_pointer_and_redacts_keys():
    records = [{'call_id': 'ours', 'data': {'nested/key': ['abcdef'], 'api_key': 'hidden'}}]
    page = read_tool_result({'source_call_id': 'ours', 'pointer': '/nested~1key/0', 'max_chars': 3}, records)
    assert page['content'] == 'abc' and page['next_offset'] == 3
    tail = read_tool_result({'source_call_id': 'ours', 'pointer': '/nested~1key/0', 'offset': 3}, records)
    assert tail['content'] == 'def'
    assert 'hidden' not in read_tool_result({'source_call_id': 'ours'}, records)['content']
    assert read_tool_result({'source_call_id': 'other'}, records)['error_code'] == 'unknown_tool_result'
    assert read_tool_result({'source_call_id': 'ours', 'path': '../other.json'}, records)['error_code'] == 'invalid_tool_result_request'
    assert read_tool_result({'source_call_id': 'ours', 'pointer': '/nested~1key/00'}, records)['error_code'] == 'invalid_tool_result_request'


def test_exec_reads_new_result_and_defers_mixed_business_batch(monkeypatch, tool_runtime):
    raw = {'distance': '1000', 'paths': [{'duration': '100', 'steps': ['细节' * 5000]}]}

    async def query(*args):
        tool_runtime[1].append('actual')
        return raw, None

    turn = 0

    async def model(messages, tools):
        nonlocal turn
        turn += 1
        if turn == 1:
            assert RESULT_TOOL_NAME in {t['name'] for t in tools}
            return AIMessage(content='', tool_calls=[tool_call(1, 'amap__maps_direction_driving', origin='a', destination='b')])
        if turn == 2:
            return AIMessage(content='', tool_calls=[
                tool_call(2, RESULT_TOOL_NAME, source_call_id='call_1', pointer='/paths/0/duration'),
                tool_call(3, 'amap__maps_direction_driving', origin='a', destination='b')])
        replies = {m.tool_call_id: json.loads(m.content) for m in messages if isinstance(m, ToolMessage)}
        assert replies['call_2']['content'] == '100'
        assert replies['call_3']['error_code'] == 'deferred_for_context'
        assert len(tool_runtime[1]) == 1
        return AIMessage(content='已有总量，停止查询')

    monkeypatch.setattr(executor, '_call_tool_once', query)
    monkeypatch.setattr(executor, 'call_tools_llm', model)
    result = asyncio.run(executor.aexecutor_node(ExecuteInput(task=task())))
    assert result.attempt.result_data['tool_results'][0]['data'] == raw
    assert result.attempt.result_data['context_reads'][0]['tool'] == RESULT_TOOL_NAME
    assert result.attempt.execution_status == 'ok'


def test_failed_result_read_keeps_only_result_reader_until_recovered(monkeypatch, tool_runtime):
    seen = 0

    async def model(messages, tools):
        nonlocal seen
        seen += 1
        if seen == 1:
            return AIMessage(content='', tool_calls=[tool_call(1, RESULT_TOOL_NAME, source_call_id='missing')])
        if seen == 2:
            assert [t['name'] for t in tools] == [RESULT_TOOL_NAME]
            return AIMessage(content='', tool_calls=[tool_call(2, RESULT_TOOL_NAME, source_call_id='existing', pointer='/answer')])
        return AIMessage(content='已有依赖结果')

    monkeypatch.setattr(executor, 'call_tools_llm', model)
    result = asyncio.run(executor.aexecutor_node(ExecuteInput(task=task(), previous_results=[
        {'call_id': 'existing', 'tool': 'unknown_readonly', 'data': {'answer': '事实'}, 'error_code': None}])))
    assert len(tool_runtime[1]) == 0
    assert len(result.attempt.result_data['context_reads']) == 2
    assert result.attempt.error_code is None


def test_route_cache_reuses_then_refreshes_expired_result(monkeypatch, tool_runtime):
    group, received = tool_runtime

    async def exercise():
        with execution_scope() as context:
            args = {'origin': 'a', 'destination': 'b'}
            sem, submitted = asyncio.Semaphore(1), set()
            for i in [1, 2]:
                await executor._run_tool(group, tool_call(i, 'amap__maps_direction_driving', **args),
                                         sem, submitted, lambda: True, context.remember, None)
            assert context.tool_calls == 1 and context.cache_hits == 1
            key = context.fingerprint('amap__maps_direction_driving', args)
            context.cache[key]['observed_at'] = (datetime.now(timezone.utc) - timedelta(seconds=601)).isoformat()
            await executor._run_tool(group, tool_call(3, 'amap__maps_direction_driving', **args),
                                     sem, submitted, lambda: True, context.remember, None)
            assert context.tool_calls == 2
    asyncio.run(exercise())
    assert len(received) == 2


def test_fresh_history_reuses_after_user_resume_and_old_history_refreshes(monkeypatch, tool_runtime):
    async def run(age):
        historical = {'call_id': 'old', 'tool': 'amap__maps_direction_driving',
                      'arguments': {'origin': 'a', 'destination': 'b'}, 'data': {'distance': '100'},
                      'error_code': None, 'observed_at': (datetime.now(timezone.utc) - timedelta(seconds=age)).isoformat()}
        replies = iter([AIMessage(content='', tool_calls=[tool_call(1, historical['tool'], **historical['arguments'])]),
                        AIMessage(content='使用可用资料')])

        async def model(*args):
            return next(replies)

        monkeypatch.setattr(executor, 'call_tools_llm', model)
        with execution_scope() as context:
            result = await executor.aexecutor_node(ExecuteInput(task=task(), context_data={'history': [
                {'task_id': 'dependency', 'result_data': {'tool_results': [historical]}}]}))
            assert 'old' not in result.attempt.result_data['current_call_ids']
            return context.tool_calls, context.cache_hits
    assert asyncio.run(run(10)) == (0, 1)
    assert asyncio.run(run(601)) == (1, 0)
    assert len(tool_runtime[1]) == 1


@pytest.mark.parametrize('timestamp', [None, 'bad-date', '2020-01-01T00:00:00', '2099-01-01T00:00:00+00:00'])
def test_unknown_or_future_timestamps_are_not_reused(timestamp):
    assert not executor._reusable({'tool': 'amap__maps_direction_driving', 'observed_at': timestamp, 'data': {'distance': '1'}})


def test_dependency_index_points_directly_to_summary_and_verified_facts(monkeypatch, tool_runtime):
    async def model(messages, tools):
        sections = json.loads(messages[-1].content)['本次任务参考资料']
        index = sections['依赖产物索引']['dep/a']
        assert index['summary_pointer'] == '/dependency_results/dep~1a/result_data/summary'
        assert index['verified_facts_pointer'] == '/dependency_results/dep~1a/verified_facts'
        assert '无需先读空pointer' in sections['资料读取说明']
        return AIMessage(content='可按索引定位资料')
    monkeypatch.setattr(executor, 'call_tools_llm', model)
    asyncio.run(executor.aexecutor_node(ExecuteInput(task=task().model_copy(update={'depends_on': ['dep/a']}), dependency_results={
        'dep/a': TaskAttempt(task_id='dep/a', execution_status='ok', verification='passed', result_data={'summary': '摘要'})})))


def test_question_only_schema_keeps_real_question_without_conflicting_decision(monkeypatch, tool_runtime):
    async def model(*args):
        return AIMessage(content='目的地有重名，需要酒店地址')

    async def routing(messages, output_type):
        assert set(output_type.model_json_schema()['properties']) == {'question'}
        assert output_type.model_validate({'question': None}).question is None
        return ExecuteQuestionDecision(question=ExecuteQuestionRequest(field='hotel_address', text='酒店具体地址是什么？', evidence_call_id=None))
    monkeypatch.setattr(executor, 'call_tools_llm', model)
    monkeypatch.setattr(executor, 'call_structured_llm', routing)
    result = asyncio.run(executor.aexecutor_node(ExecuteInput(task=task())))
    assert result.question.field == 'hotel_address' and result.question.text == '酒店具体地址是什么？'


def test_routing_context_does_not_reinject_read_contents_or_full_tool_data():
    records = [{'call_id': str(i), 'tool': 'maps', 'data': {'body': 'NEVER_REINJECT' * 3000}} for i in range(200)]
    reads = [{'result': {'content': 'NEVER_REINJECT' * 3000}} for _ in range(30)]
    sections = executor._routing_sections(task(), {}, '已找到一个需要确认的取舍', records, reads, 'ok', None)
    text = json.dumps(sections, ensure_ascii=False)
    assert 'NEVER_REINJECT' not in text and len(text) < 7000
    assert sections['验收条件'] == task().acceptance_criteria
    assert sections['索引未展开条数'] > 0
    assert sections['读取统计']['次数'] == 30
