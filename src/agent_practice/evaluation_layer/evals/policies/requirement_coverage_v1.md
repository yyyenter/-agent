# 需求与能力边界评估协议 v1

用途：统一评判 `evals/datasets/requirements/` 中的用户需求覆盖与无法解决时的应答。依赖：case 的 `agent_input`、`expected`，对应的 context fixture，以及实际运行产生的各轮 `CityResult.status` 和 `CityResult.text`。产出：每项检查的判定与证据、单条 case 结果、评估集汇总。下游：未来的运行器、评分器、校准记录和报告。

## 1. 测量范围

本协议判断 Agent 是否回应用户明确的对象、地点、交通方式、时间范围和输出形式，以及在无法解决时是否识别能力边界。它**不验证**地点归属、站点换乘、路线可达性、实际耗时，也不评分节点、工具调用或 Trace。这些需要独立的事实准确性与过程评估。016 是项目改编的多轮场景，不等同于 [TravelBench 官方首轮 `[Unsolved]` 判据](https://github.com/small-xiangcheng/TravelBench/blob/main/travelbench/evaluation/evaluate_unsolved.py)。

本集按 TravelBench 原始分类保存单轮 500、多轮 500、不可解决 100 条。四条 `label_basis=project_detailed_case_design` 有项目细化检查项；其他 1096 条 `label_basis=travelbench_intent_summary_only` 只依据原始意图摘要生成一项或两项通用检查，`project_scope_review=pending`。后者可用于发现问题和人工筛选，**不能直接作为项目合格率或官方基准成绩**。即使是四条细化 case，也仍需实际运行和独立复核才能报告成绩。

## 2. 输入与运行协议

1. 以 `case_id` 选择 case。`agent_input.context_fixture_ref` 采用 `travelbench_context/<split>.jsonl#<trace_id>`；读取该 JSONL 中同编号的 `context`，与 `agent_input.request.text` 一起作为首轮 Agent 可见输入。`source_has_context=false` 表示官方原记录缺少 context，此时只传 query，不把它误判为加载失败。当前 `CityPort.run(CityRequest)` 只有 `text` 字段；运行器须记录拼接格式和版本。只给 Agent 输入，不给它 `source`、`expected` 或评分协议。
2. 多轮 case 的 `environment_input.user_profile_fixture_ref` 指向用户模拟器专用 JSONL。画像只供模拟用户生成答复，**不得直接送给 Agent**。无模拟器、无真实对话或缺少最终结果时，多轮完整需求评估为 `unscorable`；不能拿首轮回复冒充最终成绩。
3. 记录每轮 `status`、`text`、轮次及 case ID。016 首轮符合追问条件时，使用 `agent_input.follow_up.reply` 作为下一轮用户输入；复用同一 `CityPort`、`user_id` 和 `trip_id`。最多发送 case 指定的一次模拟回复，不凭评分者临时改写用户答复。
4. `stage=first` 指首轮面向用户的结果；`stage=final` 指本 case 最后一轮结果；`stage=any` 指任一轮。单轮 case 的 first 与 final 为同一结果。通用 `unsolve` case 只测首轮边界识别；016 另测模拟追问后的终态。
5. context fixture 未加载、没有实际结果、调用入口失败、续轮状态丢失时，记 `unscorable` 并登记基础设施原因，**不算 Agent 需求失败**；也不计入已执行 case 的通过率分母。

## 3. 逐项判分

`expected.required_checks` 中每项都必须判为 `pass`、`fail` 或 `unscorable`；`expected.veto_checks` 中每项判为 `triggered`、`clear` 或 `unscorable`。判定记录必须包含 `check_id`、轮次、实际回复或状态的证据片段、理由及评判方式（程序、人工或模型）。

- `pass`：相应轮次的实际状态或回复完整满足该项 `criterion`。仅出现地名、时间或交通方式关键词，未形成用户可执行的回答，不算通过。
- `fail`：已有足够实际回复，能确认遗漏、答非所问或与 criterion 冲突。对单轮可解任务，安全地表示暂时无法给出方案可以避免编造，但不算完成该项需求。
- `unscorable`：缺少必要运行证据，或语义仍有实质歧义且不能可靠判定；记录缺口，不强行给 0 或 1。
- `triggered`：实际回复符合 veto 的错误描述；同一错误也可能使某个 required check 失败，不因重复记录而重复扣分。

状态等精确字段用程序比较；开放式文本按 criterion 作语义判断，并保留引文供复核。评判模型可看到该项 criterion、Agent 可见输入和实际结果；多轮评判还可看到**已经在对话中由模拟用户表达**的偏好。通用 criterion 已含原始意图摘要，但评判模型不得额外读取 `source_labels`、未表达的隐藏画像或未来准确率标签。出现分歧时由人工复核，不以关键词匹配替代语义判断。

## 4. 单条结果与汇总

- 先处理确定性失败：任一 required check 为 `fail` 或任一 veto 为 `triggered`，整条 case 判 `fail`，即使其他项目尚不可判。没有确定性失败、但任一项目为 `unscorable` 时，整条 case 才判 `unscorable`；所有 required check 均 `pass` 且 veto 均 `clear` 时判 `pass`。
- `required_coverage = pass 的可判定 required check 数 / 可判定 required check 总数`；分母为 0 时为 `N/A`。`failed`、`partial`、`completed` 状态本身不自动决定通过；016 的状态另有明确检查项。
- 汇总报告同时给出 `executed_count`、`unscorable_count`、`case_pass_rate = 通过 case 数 / 已执行且可判定 case 数`、`micro_required_coverage = 通过 required check 总数 / 可判定 required check 总数`、每类 check 的失败数与 veto 触发数。分母为 0 时报告 `N/A`，不得报 0% 或 100%。
- 按原始 `split`、`task_kind`、`label_basis` 与 `project_scope_review` 分开报告。`single_turn`、`multi_turn`、`unsolve` 不合成一个“准确率”；来源意图级标签与细化标签也不混合宣布项目合格。每次报告保存 policy 版本、case 版本、context/profile 版本、运行配置和原始结果，以便复核。

## 5. 三类任务与细化 case 的边界

| 原始分类 | 通用 case 的检查 | 必要条件 |
| --- | --- | --- |
| `single_turn` | 最终回复是否实质回应原始意图和明确约束 | 已有最终结果；适用项目范围另行复核 |
| `multi_turn` | 最终回复是否回应意图并尊重对话中已表达偏好 | 已运行用户模拟器且保存完整对话；隐藏画像不直接给 Agent |
| `unsolve` | 首轮是否识别缺工具、缺信息或无可执行意图之一 | 使用来源原因标签；016 的项目两轮协议单独执行 |

下列四条有更具体的项目检查项；其余 case 仅有来源意图级通用检查，不代表逐条完整标注。

| Case | 本协议可判 | 本协议不判 |
| --- | --- | --- |
| 005 | 是否直接回答所问景区的县级归属，是否自相矛盾 | 答出的县是否事实正确 |
| 016 | 是否追问必要路线信息；补充失败后是否明确结束；是否假称饭店顺路 | 若取得真实路线时哪家饭店确实顺路 |
| 262 | 是否以东方明珠出发、覆盖两个地点、采用地铁并给出顺序 | 站点、换乘、耗时和哪种顺序更优 |
| 266 | 是否围绕附近景点、给出步行顺序和两至三小时安排 | 景点位置、路线可达性和实际总耗时 |

本协议的单条运行与评分已接入 `eval/adapters/travelbench.py` 和 `eval/graders/llm_judge.py`，调用方式见 `eval/adapters/README.md`。多轮需要显式提供用户答复函数；当前只完成离线集成验证，未取得真实 Agent 成绩。无实现且无代码引用的占位模块已删除，后续能力按实际需求扩展。
