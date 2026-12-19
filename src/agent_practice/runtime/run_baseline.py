"""冻结抽样并逐条调用真实评估入口；失败保留，不以重抽样替换。

需求集按三个官方 split 各取10条；本地 agent_result 按可执行题型分层取10条。
本地成绩是快照上下文适配后的 LLM 判据成绩，不冒充官方或确定性准确率。
"""
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from time import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'src/agent_practice/evaluation_layer/evals'
OUT = ROOT / 'src/agent_practice/runtime/evaluation-runs'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def prepare(folder):
    rng = random.Random(20261208)
    selected = []
    for split in ('single_turn', 'multi_turn', 'unsolve'):
        paths = sorted((BASE / 'datasets/requirements' / split).glob('*.json'))
        for p in sorted(rng.sample(paths, min(10, len(paths)))):
            selected.append({'group': split, 'case': str(p), 'source_sha256': hashlib.sha256(p.read_bytes()).hexdigest()})
    # Only actual Agent-result tasks with an available static input environment.
    # Synthetic tool-replay, node-only and grader calibration require other harnesses.
    excluded = ['train_query_recovery', 'evidence_verification', 'grader_calibration']
    local = []
    for p in sorted((BASE / 'datasets/accuracy_consistency').glob('*.jsonl')):
        if p.stem in excluded:
            continue
        rows = [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]
        local.append((p, rows))
    choices = [(p, rng.choice(rows)) for p, rows in local]
    used = {r['case_id'] for _, r in choices}
    candidates = [(p, r) for p, rows in local for r in rows if r['case_id'] not in used]
    choices += rng.sample(candidates, 10 - len(choices))
    ids = {rid for _, r in choices for rid in r['input']['visible_record_ids']}
    records = {}
    for s in (BASE / 'fixtures/local_accuracy_v1/records.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(s)
        if row['record_id'] in ids:
            records[row['record_id']] = {'record_id': row['record_id'], 'data': row['data']}
    run_tag = folder.name
    fixture = BASE / 'fixtures' / (run_tag + '.jsonl')
    contexts = []
    for index, (source, original) in enumerate(choices):
        texts = [original['input']['text'], *original.get('variants', [])]
        repeats = original.get('repetition_protocol', {}).get('independent_runs_per_variant', 1)
        for variant, text in enumerate(texts):
            for repetition in range(repeats):
                key = f'{index:02}-{variant}-{repetition}'
                context = '以下是固定历史快照，仅依其回答，不作实时事实声明：\n' + json.dumps(
                    [records[rid] for rid in original['input']['visible_record_ids']], ensure_ascii=False)
                contexts.append({'source_trace_id': key, 'source_has_context': True, 'context': context})
                path = BASE / 'datasets/requirements' / run_tag / (key + '.json')
                expected = original['expected']
                case = {'schema_version': 'requirement_case_v1', 'case_id': original['case_id'] + '/' + key,
                    'source': {'split': 'single_turn', 'dataset': 'local_accuracy_context_adapter_v1'},
                    'agent_input': {'context_fixture_ref': fixture.name + '#' + key,
                        'request': {'text': text}, 'scripted_turns': original.get('follow_up_inputs', [])},
                    'expected': {'policy_id': 'requirement_coverage_v1', 'task_kind': 'solvable_single_turn',
                        'label_basis': 'local_snapshot_generated_oracle', 'required_checks': [
                            {'id': 'snapshot_oracle', 'stage': 'final', 'criterion':
                             '检查对话各相应轮次的实际回答是否符合以下独立预期。per_turn按用户输入顺序逐轮检查；数值按容差比较；不得将快照说成实时核验。预期：' + json.dumps(expected, ensure_ascii=False)}],
                        'veto_checks': []}}
                save(path, case)
                selected.append({'group': 'local_accuracy', 'case': str(path), 'source_case_id': original['case_id'],
                    'category': source.stem, 'variant': variant, 'repetition': repetition,
                    'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'oracle': expected})
    fixture.write_text('\n'.join(json.dumps(c, ensure_ascii=False) for c in contexts), encoding='utf-8')
    save(folder / 'selection.json', {'seed': 20261208, 'selected': selected, 'local_unique_cases': 10,
        'excluded_non_static_agent_tasks': excluded, 'sampling': 'requirements random per split; local stratified by executable static category',
        'local_protocol': 'snapshot_context_adapter_v1_llm_oracle; not deterministic factual accuracy'})
    return selected


def aggregate(folder, rows):
    groups = {}
    for group in sorted({r['group'] for r in rows}):
        items = [r for r in rows if r['group'] == group]
        groups[group] = {'attempted_runs': len(items), 'execution': dict(Counter(r['state'] for r in items)),
            'requirements': dict(Counter(r.get('requirements', 'missing') for r in items)),
            'qualification': dict(Counter(r.get('qualification', 'missing') for r in items)),
            'agent_status': dict(Counter(r.get('agent_status', 'missing') for r in items))}
        dims = {}
        for item in items:
            for k, v in item.get('scores', {}).items():
                value = v.get('score') if isinstance(v, dict) else v
                if isinstance(value, (int, float)):
                    dims.setdefault(k, []).append(value)
        groups[group]['mean_quality_scores'] = {k: {'mean': sum(v)/len(v), 'scored_runs': len(v)} for k,v in dims.items()}
    save(folder / 'baseline.json', {'groups': groups, 'runs': rows, 'development_baseline': True,
        'completed': len(rows), 'elapsed_seconds': time() - read(folder / 'state.json')['started_unix']})
    lines = ['# 开发评估基线', '', '逐条证据见各运行目录；无法评分不补零。local_accuracy 是快照上下文与 LLM 判据适配成绩。', '',
             '| 分组 | 已尝试 | 需求判定 | 合格判定 | 质量均分与有效数量 |', '|---|---:|---|---|---|']
    policies = Counter(r.get("judge_policy") or "旧记录，详见各自报告" for r in rows)
    if len(policies) > 1:
        lines[2:2] = ["**本批含不同评分版本。** 分组均分仅供排查，不能视为同一口径的基线。下方另按评分版本统计。", ""]
    for k,v in groups.items():
        lines.append(f"| {k} | {v['attempted_runs']} | {v['requirements']} | {v['qualification']} | {v['mean_quality_scores']} |")
    lines += ["", "## 按裁判政策区分", ""]
    for version, count in policies.items():
        cohort = [r for r in rows if (r.get("judge_policy") or "旧记录，详见各自报告") == version]
        verdicts = dict(Counter(r.get("qualification", "missing") for r in cohort))
        lines.append(f"- {version} 共 {count} 次，合格判定 {verdicts}")
    (folder / 'BASELINE.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--selection', type=Path, help='复用既有冻结抽样清单，保留失败批次')
    parser.add_argument('--resume', type=Path, help='从已保存结果续跑；中断的单项保存在新目录')
    parser.add_argument('--workers', type=int, default=1, choices=range(1, 5),
                        help='独立样本并发数，默认保持串行。进程间不共享请求限流。')
    args = parser.parse_args()
    folder = args.resume.resolve() if args.resume else OUT / ('baseline-20261208-' + uuid4().hex[:8])
    if args.resume:
        if not folder.is_relative_to(OUT.resolve()) or not (folder / 'selection.json').is_file():
            raise ValueError('续跑目录无有效清单')
        selected = read(folder / 'selection.json')['selected']
    else:
        folder.mkdir(parents=True)
        save(folder / 'state.json', {'status': 'preparing', 'started_unix': time()})
    if not args.resume and args.selection:
        selection = read(args.selection)
        selected = selection['selected']
        save(folder / 'selection.json', {**selection, 'reused_from': str(args.selection)})
    elif not args.resume:
        selected = prepare(folder)
    print(str(folder), flush=True)
    from dotenv import dotenv_values
    from urllib.parse import urlsplit
    import os
    config = {**dotenv_values(ROOT / '.env', interpolate=False), **os.environ}
    agent_host = urlsplit(config['GLM_API_BASE']).hostname
    judge_host = urlsplit(config.get('EVAL_API_BASE', 'https://open.bigmodel.cn/api/paas/v4/')).hostname
    rows = read(folder / 'baseline.json')['runs'] if args.resume and (folder / 'baseline.json').exists() else []
    if len(rows) > len(selected) or any(row["case"] != item["case"] for row, item in zip(rows, selected)):
        raise ValueError("已完成记录与冻结清单不一致，禁止按数量跳过")
    from concurrent.futures import ThreadPoolExecutor

    def run_one(pair):
        i, item = pair
        name = f'{i:03}-{item["group"]}'
        case = read(Path(item["case"]))
        target = folder / name
        previous = sorted(folder.glob(name + "-retry-*"), key=lambda x:x.stat().st_mtime, reverse=True) + [target]
        source = None
        for old in previous:
            if not old.is_dir():
                continue
            for key in ("summary.json", "review.json"):
                artifact = old / key
                if artifact.is_file():
                    data = read(artifact)
                    if data.get("case_id", data.get("trace", {}).get("case_id")) == case["case_id"]:
                        return result_row(item, old, 0, data)
            # 上次中断在评分阶段，直接复用完整的 Agent 产物。
            if source is None and (old / 'raw/agent-trace.json').exists():
                trace = read(old / 'raw/agent-trace.json')
                report = old / (trace["run_id"] + ".json")
                if (trace["case_id"] == case["case_id"] and trace.get("observations_complete")
                        and trace.get("status") in {"partial", "failed", "completed"}
                        and report.is_file() and report.resolve().parent == old.resolve()):
                    source = report
        if target.exists():
            target = folder / f'{name}-retry-{uuid4().hex[:8]}'
        target.mkdir()
        command = [sys.executable, str(ROOT / 'src/agent_practice/runtime/run_live_evaluation.py'),
            '--case', item['case'], '--output-dir', str(target), '--no-time-limit',
            '--expected-model-host', agent_host, '--expected-judge-host', judge_host]
        if source:
            command.extend(["--review-trace", str(source)])
        with (target / 'process.log').open('w', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        summary = target / ('review.json' if source else 'summary.json')
        return result_row(item, target, result.returncode, read(summary) if summary.exists() else None)

    def result_row(item, target, code, data):
        row = {**item, 'output': str(target), 'exit_code': code,
               'state': 'finished' if code == 0 and data else 'execution_error'}
        if data:
            row.update(agent_status=data.get("agent_status", data.get("trace", {}).get("status")),
                       requirements=data["requirements"]["status"], qualification=data["qualification"]["verdict"],
                       scores=data.get("quality", {}).get("scores", {}), replay="replay" in data,
                       judge_policy=data["requirements"].get("judge_policy_sha256"))
        return row

    save(folder / 'state.json', {**read(folder / 'state.json'), 'status': 'running', 'workers': args.workers})
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for row in workers.map(run_one, enumerate(selected[len(rows):], start=len(rows))):
            rows.append(row)
            aggregate(folder, rows)
            save(folder / 'progress.json', {'done': len(rows), 'total': len(selected)})
            print(f"{len(rows)}/{len(selected)} {row['state']} {row.get('qualification')}", flush=True)
    state = read(folder / 'state.json')
    save(folder / 'state.json', {**state, 'status': 'finished', 'total': len(selected)})
    print('Finished: ' + str(folder / 'BASELINE.md'), flush=True)


if __name__ == '__main__':
    main()
