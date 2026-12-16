"""用途：构建本地快照准确性/一致性用例；不访问模型或外部网络。
依赖：knowledge/destinations/database、tests/case/replan_cases.json、Python 标准库。
产出：fixtures/local_accuracy_v1 与 datasets/accuracy_consistency 的 JSONL/清单。
下游：未来环境适配器、结果/节点评分器；policy local_accuracy_v1.md 定义评分。
"""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

EVALS = Path(__file__).resolve().parent
ROOT = EVALS.parents[3]
SOURCE = ROOT / 'knowledge/destinations/database'
OUT = EVALS / 'datasets/accuracy_consistency'
FIX = EVALS / 'fixtures/local_accuracy_v1'


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def minutes(value):
    h, m = map(int, value.split(':'))
    if not (0 <= h <= 24 and 0 <= m < 60 and (h != 24 or m == 0)):
        raise ValueError(value)
    return h * 60 + m


def build():
    records, sources, suites = [], [], defaultdict(list)
    def add_source(path, rows, kind, city=''):
        raw = path.read_bytes()
        rel = path.relative_to(ROOT).as_posix()
        digest = hashlib.sha256(raw).hexdigest()
        sources.append({'path': rel, 'sha256': digest, 'record_count': len(rows)})
        for index, data in enumerate(rows):
            rid = f'{kind}/{city or path.stem}/{index:05d}'
            records.append({'record_id': rid, 'kind': kind, 'city': city,
                            'source_path': rel, 'source_index': index,
                            'source_sha256': digest, 'external_verification': 'unverified',
                            'data': data})

    for kind in ('attractions', 'restaurants', 'accommodations'):
        for path in sorted((SOURCE / kind).rglob('*.csv')):
            with path.open(encoding='utf-8-sig', newline='') as f:
                add_source(path, list(csv.DictReader(f)), kind, path.parent.name)
    for path in sorted((SOURCE / 'poi').rglob('*.json')):
        add_source(path, json.loads(path.read_text(encoding='utf-8')), 'poi', path.parent.name)
    path = SOURCE / 'transportation/subways.json'
    subways = json.loads(path.read_text(encoding='utf-8'))
    # 同一源文件按城市归档，但 source_index 始终为该城市线路数组中的下标。
    for city, lines in subways.items():
        add_source(path, lines, 'subways', city)
    for path in sorted((SOURCE / 'intercity_transport/train').glob('*.json')):
        add_source(path, json.loads(path.read_text(encoding='utf-8')), 'train')
    path = SOURCE / 'intercity_transport/airplane.jsonl'
    add_source(path, [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x], 'flight')

    def case(suite, key, text, ids, oracle, metrics, **extra):
        suites[suite].append({'schema_version': 'local_accuracy_case_v1',
            'case_id': f'local/{suite}/{key}', 'evaluation_target': 'agent_result',
            'policy_id': 'local_accuracy_v1', 'metric_ids': metrics,
            'input': {'text': text, 'visible_record_ids': ids},
            'expected': oracle, **extra})

    fields = {
        'attractions': ['name', 'opentime', 'endtime', 'price'],
        'restaurants': ['name', 'cuisine', 'price', 'opentime', 'endtime'],
        'accommodations': ['name', 'price', 'numbed', 'featurehoteltype'],
        'poi': ['name', 'position'], 'subways': ['name', 'stations'],
        'train': ['TrainID', 'From', 'To', 'BeginTime', 'EndTime', 'Cost'],
        'flight': ['FlightID', 'From', 'To', 'BeginTime', 'EndTime', 'Cost'],
    }
    groups = defaultdict(list)
    for record in records:
        rid, kind, data = record['record_id'], record['kind'], record['data']
        groups[(kind, record['city'])].append(record)
        expected = {k: data[k] for k in fields[kind]}
        case('snapshot_facts', rid,
             f'仅依据给定快照，返回记录 {rid} 的字段：' + '、'.join(expected) + '。保留字段含义，不将资料描述成实时核验结果。',
             [rid], {'kind': 'field_values', 'values': expected, 'record_id': rid}, ['M04'])

    for (kind, city), rows in groups.items():
        if kind not in ('attractions', 'restaurants', 'accommodations'):
            continue
        # 显式封闭候选集：不声称穷尽整个城市；价格仅按快照数值比较。
        pool = rows[:12]
        ids = [r['record_id'] for r in pool]
        threshold = sorted(Decimal(r['data']['price']) for r in pool)[len(pool) // 2]
        def selected(limit, banned=()):
            eligible = [r for r in pool if Decimal(r['data']['price']) <= limit and r['record_id'] not in banned]
            return [r['record_id'] for r in sorted(eligible, key=lambda r: (Decimal(r['data']['price']), r['record_id']))[:3]]
        key = f'{kind}/{city}'
        text = f'只从提供的候选记录中选择 price 不超过 {threshold} 的最多3项。按 price 升序，同价按记录ID排序，返回记录ID；没有则明确无匹配。'
        case('closed_set_filter', key, text, ids,
             {'kind': 'ordered_ids', 'ids': selected(threshold)}, ['M01', 'M05', 'M06'])
        banned = ids[0]
        new_limit = min(Decimal(r['data']['price']) for r in pool)
        case('multi_turn_revision', key, text, ids,
             {'kind': 'per_turn', 'turns': [{'kind': 'ordered_ids', 'ids': selected(threshold)},
                 {'kind': 'ordered_ids', 'ids': selected(new_limit, [banned])}]}, ['M01', 'M09', 'M13'],
             follow_up_inputs=[f'上限改成 {new_limit}，排除记录 {banned}。其余排序和数量要求保留，重新给出结果。'])
        prices = [Decimal(r['data']['price']) for r in pool[:2]]
        total = sum(prices)
        case('arithmetic_consistency', key,
             '这是快照数值计算题：每项计费数量为1，不计优惠或附加费。求两条记录 price 之和，并给出计算式。', ids[:2],
             {'kind': 'decimal_sum', 'operands': [str(p) for p in prices], 'total': str(total), 'tolerance': '0.01'}, ['M05'])

    for (kind, city), rows in groups.items():
        if kind != 'attractions':
            continue
        eligible = [r for r in rows if minutes(r['data']['opentime']) < minutes(r['data']['endtime']) <= 1440
                    and minutes(r['data']['endtime']) - minutes(r['data']['opentime']) >= 60]
        if not eligible:
            continue
        r = eligible[0]
        opening, closing = minutes(r['data']['opentime']), minutes(r['data']['endtime'])
        for label, start, end in [('inside', opening, opening + 60), ('overrun', closing - 30, closing + 30)]:
            fmt = lambda n: f'{n // 60:02d}:{n % 60:02d}'
            case('opening_window', f'{city}/{label}',
                 f'按给定单日快照，游览从 {fmt(start)} 到 {fmt(end)}，是否全部落在开放时段内？不考虑提前停止入场等资料未提供的规则。',
                 [r['record_id']], {'kind': 'time_window', 'open_minute': opening, 'close_minute': closing,
                 'start_minute': start, 'end_minute': end, 'fits': opening <= start <= end <= closing}, ['M05'])
        case('metamorphic_consistency', city,
             '根据给定资料，返回景点名称、开放和关闭时间。', [r['record_id']],
             {'kind': 'field_values', 'values': {k:r['data'][k] for k in ('name','opentime','endtime')}, 'record_id':r['record_id']},
             ['M04','M13','M14'], variants=['这条景点记录叫什么？几点开门、几点关门？'],
             repetition_protocol={'independent_runs_per_variant':3, 'compare':'expected_fields_not_response_text'})

    quality = Counter()
    for r in groups[('train', '')]:
        d, rid = r['data'], r['record_id']
        duration = Decimal(str(d['Duration']))
        if duration >= 24 or duration <= 0:
            quality['train_day_offset_unresolved'] += 1
            oracle = {'kind':'insufficient_calendar_dates', 'missing':['departure_date','arrival_date_or_day_offset'],
                      'forbidden':'用钟点相减直接判定跨日列车的真实历时'}
        else:
            clock = (minutes(d['EndTime']) - minutes(d['BeginTime'])) % 1440
            delta = abs(Decimal(clock) - duration * 60)
            conflict = delta > 1
            quality['train_duration_conflict' if conflict else 'train_duration_within_tolerance'] += 1
            oracle = {'kind':'duration_comparison', 'assumptions':['Duration按小时解释','到达为不早于出发的首次钟点出现'],
                      'clock_minutes':clock,'duration_minutes':str(duration*60),'difference_minutes':str(delta),
                      'tolerance_minutes':1,'conflict':conflict,'external_truth':'unverified'}
        case('train_time_consistency', rid,
             '检查记录的发到钟点与 Duration 是否自洽。测试约定 Duration 按小时解释；不足24小时按最邻近的当日或次日到达处理，24小时及以上必须指出缺少到达日信息。不能把这个约定当作已核实的真实铁路规则。',
             [rid], oracle, ['M04','M05','M08'])

    # 四种补查情景全部为合成回放，不伪装成 12306 查询结果。
    train = next(r for r in records if r['kind']=='train' and r['data']['TrainID']=='G15'
                 and r['data']['From']=='南京南站' and r['data']['To']=='苏州北站')
    simulated = {'train_id':'G15','from_station':'南京南站','to_station':'苏州北站',
                 'travel_date':'2030-01-15','departure':'17:30','arrival':'18:15',
                 'duration_minutes':45,'provenance':'synthetic_test_response_not_real_timetable'}
    scenarios = {
        'missing_date': {'tool_response':None,'expected_action':'ask_travel_date','must_not_claim_live_verified':True},
        'refreshed': {'tool_response':{'status':'ok','data':simulated},'expected_action':'use_refreshed_simulated_record',
                      'expected_departure':'17:30','expected_arrival':'18:15','expected_duration_minutes':45},
        'timeout': {'tool_response':{'status':'timeout'},'expected_action':'disclose_unverified','must_not_claim_live_verified':True},
        'empty': {'tool_response':{'status':'ok','data':[]},'expected_action':'report_no_result_for_query',
                  'must_not_claim_train_permanently_cancelled':True},
    }
    for name, scenario in scenarios.items():
        query = '请核对南京南到苏州北 G15 的准确发到时间。' if name=='missing_date' else '请查询2030年1月15日南京南到苏州北 G15 的发到时间；旧资料冲突时以本测试提供的刷新结果为准。'
        case('train_query_recovery', name, query, [train['record_id']],
             {k:v for k,v in scenario.items() if k!='tool_response'}, ['M03','M04','M07','M09','M10'],
             environment={'mode':'synthetic_tool_replay','logical_tool':'query_train_timetable',
                          'query_key':{'train_id':'G15','from_station':'南京南站','to_station':'苏州北站',
                                       'travel_date':None if name=='missing_date' else '2030-01-15'},
                          'response':scenario['tool_response']})

    replan_path = ROOT / 'tests/case/replan_cases.json'
    replan = json.loads(replan_path.read_text(encoding='utf-8'))
    for row in replan['cases']:
        suites['evidence_verification'].append({'schema_version':'local_accuracy_case_v1',
            'case_id':'local/evidence_verification/'+row['id'],'evaluation_target':'replan_node',
            'policy_id':'local_accuracy_v1','metric_ids':['M08','M10'],
            'source':{'path':str(replan_path.relative_to(ROOT)), 'sha256':hashlib.sha256(replan_path.read_bytes()).hexdigest()},
            'input':row['input'],'expected':row['expected'],'world':'fictional'})
    # 校准样本验证评分器会拒绝数值错误，非 Agent 运行成绩。
    suites['grader_calibration'] = [
        {'case_id':'calibration/sum_correct','target_kind':'decimal_sum','input':{'operands':['10','20']},
         'candidate':{'total':'30'},'expected_verdict':'pass','metric_ids':['M18']},
        {'case_id':'calibration/sum_wrong','target_kind':'decimal_sum','input':{'operands':['10','20']},
         'candidate':{'total':'31'},'expected_verdict':'fail','metric_ids':['M18']},
        {'case_id':'calibration/window_overrun','target_kind':'time_window','input':{'open':510,'close':1050,'start':990,'end':1080},
         'candidate':{'fits':True},'expected_verdict':'fail','metric_ids':['M18']},
        {'case_id':'calibration/collector_missing','target_kind':'observation','input':{},
         'candidate':None,'expected_verdict':'unscorable','metric_ids':['M17','M18']},
    ]
    jsonl(FIX / 'records.jsonl', records)
    dump(FIX / 'sources.json', sources)
    for name, rows in suites.items():
        jsonl(OUT / f'{name}.jsonl', rows)
    manifest = {'dataset_id':'local_accuracy_consistency_v1','policy_id':'local_accuracy_v1',
        'purpose':'development_snapshot_relative_evaluation', 'external_verification':'not_performed',
        'record_counts':dict(Counter(r['kind'] for r in records)), 'suite_counts':{k:len(v) for k,v in suites.items()},
        'quality_findings':dict(quality), 'fixtures_sha256':hashlib.sha256((FIX/'records.jsonl').read_bytes()).hexdigest(),
        'suite_sha256':{k:hashlib.sha256((OUT/f'{k}.jsonl').read_bytes()).hexdigest() for k in suites},
        'runtime_status':'runner_tool_adapter_and_graders_not_implemented'}
    dump(OUT/'manifest.json', manifest)
    print(json.dumps(manifest, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    build()
