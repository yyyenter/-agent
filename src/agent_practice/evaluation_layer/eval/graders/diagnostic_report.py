"""将确定性 Trace 诊断渲染为表格；未知值显式显示，不产生业务判分。"""


def render_trace_analysis(analysis):
    """输入 analyze_trace 返回值；输出 Markdown，调用方负责脱敏和落盘。"""
    lines = ['# Trace 效率与故障诊断', '',
             '由已有 Trace 自动生成；不调用模型，不改变业务成绩。重复与参数变体需要业务复核。',
             '节点包含其内部调用；累计时间、并发区间不可相加为总耗时，也不等于可节省时间。', '']

    def cell(value):
        return ('未知' if value is None else str(value)).replace('|', '\\|').replace('\n', ' ')

    def seconds(value):
        return '未知' if value is None else f'{value / 1000:.3f}'

    def table(title, headers, rows):
        lines.extend([f'## {title}', '', '| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join('---' for _ in headers) + ' |'])
        values = list(rows)
        lines.extend('| ' + ' | '.join(map(cell, row)) + ' |' for row in values)
        if not values:
            lines.append('| ' + ' | '.join(['未观察到记录', *['—'] * (len(headers) - 1)]) + ' |')
        lines.append('')

    table('节点耗时', ['任务 / 节点 span', '节点秒', '模型次数 / 秒', '路由秒', '物理工具次数 / 并发秒', '输入 token 最大值'],
          [[f"{n['task_id'] or n['node']} / {n['node_span_id']}", seconds(n['duration_ms']),
            f"{n['model_calls']} / {seconds(n['model_duration_sum_ms'])}", seconds(n['routing_duration_ms']),
            f"{n['physical_tool_calls']} / {seconds(n['physical_tool_union_ms'])}", n['input_token_max']]
           for n in analysis['node_details']])
    table('模型输入与用量', ['模型 span', '阶段', '模型秒', '输入 token', '输出 / 推理 token', '消息字符 / 分区字符'],
          [[m['span_id'], m['phase'], seconds(m['duration_ms']), m['input_tokens'],
            f"{cell(m['output_tokens'])} / {cell(m['reasoning_tokens'])}",
            f"{(m['input_size'] or {}).get('recorded_content_chars')} / {(m['input_size'] or {}).get('section_compact_chars')}"]
           for m in analysis['model_calls']])
    table('实际精确重复查询', ['工具', '参数', '首次任务', '再次任务', '再次秒', '首次 / 再次 span'],
          [[d['tool'], d['arguments'], d['first_task_id'], d['repeat_task_id'], seconds(d['repeat_duration_ms']),
            f"{d['first_span_id']} / {d['repeat_span_id']}"] for d in analysis['duplicate_queries']])
    table('模型及输出校验失败', ['任务', '阶段', '模型秒', '模型 span', '父 span', '具体错误'],
          [[r['task_id'], r['phase'], seconds(r['duration_ms']), r['span_id'], r['parent_span_id'], r['parent_error'] or r['error']]
           for r in analysis['model_failures']])
    table('发送前拦截', ['调用 ID', '工具 / 参数', '错误', '物理尝试', '发起模型 span / 秒'],
          [[r['call_id'], f"{r['tool']} / {r['arguments']}", r['error_code'], r['attempt_count'],
            f"{r['producer_span_id']} / {seconds(r['producer_duration_ms'])}"] for r in analysis['preflight_rejections']])
    lines.extend(['同一发起模型可能对应多条拦截；表中模型时间不能逐行累加。', ''])
    table('路线参数变化候选（未证明语义等价）', ['工具', '首次参数', '本次参数', '工具秒', '本次 span'],
          [[r['tool'], r['first_arguments'], r['arguments'], seconds(r['duration_ms']), r['repeat_span_id']]
           for r in analysis['route_parameter_variants']])
    access = analysis['context_access']
    lines.extend(['## 本地资料读取', '',
                  f"读取 {access['read_count']} 次；关联模型 {access['model_rounds']} 轮；发起模型累计 {seconds(access['producer_model_duration_ms'])} 秒。",
                  f"分类：{access['by_kind']}。未关联发起模型的读取：{access['unmatched_reads']} 次。",
                  'PLAN 指代歧义次数：未知。读取依赖、目录或原始请求不直接证明计划有歧义。', ''])
    table('读取明细', ['任务', '读取工具', '模型 span', 'pointer', 'offset', '对象总字符', '仍截断', '错误'],
          [[r['task_id'], r['tool'], r['producer_span_id'], r['arguments'].get('pointer', '') or '(根对象)',
            r['arguments'].get('offset', 0), r['total_chars'], r['truncated'], r['error_code']]
           for r in access['reads']])
    table('原始路线总量未进入模型摘录', ['来源调用 ID', '工具', '遗漏字段及原值', '模型工具消息 span'],
          [[r['source_call_id'], r['tool'], r['missing_fields'], r['model_tool_message_span_id']]
           for r in analysis['tool_projection_omissions']])
    lines.extend(['这是实际视图遗漏，不自动证明它导致了后续重查。', '',
                  '## 覆盖与限制', '', f"暂定诊断：{analysis['provisional']}；覆盖：{analysis['coverage']}。",
                  '没有观察到不等于没有发生；缺少 span、时间戳、用量或可解析工具消息时，只能分析已记录部分。',
                  '参数变化和重复查询需结合时效要求复核；观察到的模型耗时不是可直接相加的提速承诺。', ''])
    return '\n'.join(lines)
