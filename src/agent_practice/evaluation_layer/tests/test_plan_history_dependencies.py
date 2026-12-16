"""历史依赖契约回归：冷校验、可信上下文、真实结构化SDK和EXEC产物交接。"""

import asyncio
from copy import deepcopy
import json

import httpx
from langchain_openai import ChatOpenAI
from pydantic import ValidationError
import pytest

from agent_practice.work import api
from agent_practice.work.PLAN_API import Plan_node as planner, graph as city_graph
from agent_practice.work.PLAN_API.PLAN_contrast import (
    CityRequest, CityState, ExecuteOutput, PlanInput, PlanOutput, ResearchTask, TaskAttempt,
)
from agent_practice.work.PLAN_API.history import available_history
from test_travelbench_adapters import offline_only


def step(identity, dependencies=()):
    return {'task_id': identity, 'goal': f'取得{identity}资料', 'depends_on': list(dependencies),
            'acceptance_criteria': ['有可核验来源']}


def candidate(tasks=None):
    return {'decision': 'ready', 'tasks': tasks if tasks is not None else [step('B'), step('C', ['A', 'B'])],
            'missing_field': None, 'question': None}


def historical(identity='A', **overrides):
    return TaskAttempt(task_id=identity, execution_status='ok', verification='passed', result_data={
        'tool_results': [{'call_id': f'{identity}_source', 'tool': 'offline', 'arguments': {},
                          'data': {'name': identity}, 'error_code': None}]}, **overrides)


def test_history_dependency_requires_trusted_validation_context_and_keeps_id():
    data = candidate()
    with pytest.raises(ValidationError, match='依赖必须引用'):
        PlanOutput.model_validate(data)
    result = PlanOutput.model_validate(data, context={'available_history_task_ids': ['A']})
    assert result.tasks[1].depends_on == ['A', 'B']
    assert [t.task_id for t in result.tasks] == ['B', 'C']
    assert set(result.model_dump()) == {'decision', 'tasks', 'missing_field', 'question'}
    with pytest.raises(ValidationError):
        PlanOutput.model_validate({**data, 'available_history_task_ids': ['A']})


@pytest.mark.parametrize('tasks', [
    [step('C', ['missing'])],
    [step('C', ['C'])],
    [step('C', ['B']), step('B')],
    [step('B', ['C']), step('C', ['B'])],
    [step('B'), step('B')],
    [step('C', ['A', 'A'])],
    [step('C', ['A']), step('A')],  # 历史A不能让本轮重做的A提前完成。
    [step('A', ['A'])],
    [{**step('B'), 'acceptance_criteria': ['  ']}],
])
def test_invalid_dependencies_still_rejected_even_with_available_history(tasks):
    with pytest.raises(ValidationError):
        PlanOutput.model_validate(candidate(tasks), context={'available_history_task_ids': ['A']})


@pytest.mark.parametrize(('status', 'verification'), [('failed', 'passed'), ('ok', 'pending'), ('partial', 'rejected')])
def test_latest_unavailable_attempt_does_not_resurrect_older_pass(status, verification):
    old = historical()
    latest = old.model_copy(update={'execution_status': status, 'verification': verification})
    assert available_history([old, latest]) == {}
    assert available_history([latest, old]) == {'A': old}


def test_latest_passed_partial_can_be_shared_by_planner_and_executor():
    first = historical()
    second = first.model_copy(update={'execution_status': 'partial'})
    assert available_history([first, second])['A'] is second


def test_real_structured_sdk_gets_schema_then_plan_validation_gets_history(monkeypatch):
    requests, raw_outputs = [], []
    body = candidate()
    before = deepcopy(body)

    def handle(request):
        payload = json.loads(request.content)
        schema = payload['response_format']['json_schema']
        assert schema['strict'] is True
        assert set(schema['schema']['required']) == {'decision', 'tasks', 'missing_field', 'question'}
        assert set(schema['schema']['properties']) == {'decision', 'tasks', 'missing_field', 'question'}
        human = json.loads(next(m['content'] for m in payload['messages'] if m['role'] == 'user'))
        assert human['本次任务参考资料']['available_history_task_ids'] == ['A']
        requests.append(payload)
        return httpx.Response(200, json={'id': 'offline', 'object': 'chat.completion', 'created': 0, 'model': 'offline',
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': json.dumps(body)}, 'finish_reason': 'stop'}]})

    original = api._invoke_model

    async def capture(model, messages):
        value = await original(model, messages)
        raw_outputs.append(deepcopy(value))
        return value

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            monkeypatch.setattr(api, '_build_llm', lambda unused: ChatOpenAI(model='offline', api_key='offline',
                base_url='https://offline.invalid/v1', use_responses_api=False, http_async_client=client, max_retries=0))
            monkeypatch.setattr(api, '_invoke_model', capture)
            return await planner.aplan_node(PlanInput(system_prompt='按当前需求规划',
                request=CityRequest(user_id='offline', text='先烧烤后酒店'), history=[historical()]))

    output = asyncio.run(exercise())
    assert isinstance(output, PlanOutput) and output.tasks[1].depends_on == ['A', 'B']
    assert requests and raw_outputs == [before] and body == before


def test_planner_only_passes_latest_available_history_to_context(monkeypatch):
    old = historical()
    latest = old.model_copy(update={'verification': 'rejected'})

    async def model(messages, output_type, *, validation_context):
        payload = json.loads(messages[-1].content)['本次任务参考资料']
        assert payload['available_history_task_ids'] == []
        assert 'history' not in payload
        assert validation_context == {'available_history_task_ids': []}
        return output_type.model_validate(candidate(), context=validation_context)

    monkeypatch.setattr(planner, 'call_structured_llm', model)
    with pytest.raises(ValidationError, match='依赖必须引用'):
        asyncio.run(planner.aplan_node(PlanInput(system_prompt='规划', request=CityRequest(user_id='offline', text='行程'),
                                                history=[old, latest])))


def test_historical_and_new_task_products_arrive_at_exec_without_requery(monkeypatch):
    old_a, new_b = historical(), historical('B')
    seen = []

    async def model(messages, output_type, *, validation_context):
        return output_type.model_validate(candidate(), context=validation_context)

    async def execute(inputs):
        seen.append(inputs)
        return ExecuteOutput(attempt=TaskAttempt(task_id=inputs.task.task_id, execution_status='ok'))

    monkeypatch.setattr(planner, 'call_structured_llm', model)
    monkeypatch.setattr(city_graph, 'aexecutor_node', execute)
    state = CityState(request=CityRequest(user_id='offline', text='继续'), history=[old_a],
                      remaining_plan=[ResearchTask.model_validate(step('B')), ResearchTask.model_validate(step('C', ['A', 'B']))])
    output = asyncio.run(city_graph.plan_graph_node(state))
    assert [t['task_id'] for t in output['remaining_plan']] == ['B', 'C']
    state = state.model_copy(update={'remaining_plan': [ResearchTask.model_validate(t) for t in output['remaining_plan']]})
    asyncio.run(city_graph.executor_graph_node(state))
    assert seen[0].task.task_id == 'B' and seen[0].dependency_results == {}
    state = state.model_copy(update={'remaining_plan': state.remaining_plan[1:], 'history': [old_a, new_b]})
    asyncio.run(city_graph.executor_graph_node(state))
    assert seen[1].task.task_id == 'C' and seen[1].dependency_results == {'A': old_a, 'B': new_b}


def test_executor_refuses_latest_failed_history_before_invoking_model(monkeypatch):
    old = historical()

    async def forbidden(inputs):
        raise AssertionError('不可把失效历史传给EXEC')

    monkeypatch.setattr(city_graph, 'aexecutor_node', forbidden)
    state = CityState(request=CityRequest(user_id='offline', text='继续'),
                      remaining_plan=[ResearchTask.model_validate(step('C', ['A']))],
                      history=[old, old.model_copy(update={'verification': 'rejected'})])
    with pytest.raises(ValidationError, match='依赖产物必须'):
        asyncio.run(city_graph.executor_graph_node(state))
