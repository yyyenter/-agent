# TravelBench 评估迁移入口

用途：从本地需求 case 执行 `agent_practice`，采集真实轨迹，再做需求覆盖、轨迹质量评分及可选错误归因。
依赖：项目 dev 依赖、context fixture、调用方显式提供的裁判客户端；多轮任务还需用户答复函数。
产出：原始 Trace、各评分维度的理由、需求检查结果、归因假设及可选 JSON 报告。
下游：人工审查、评估汇总和后续节点回归集。

## 目录与职责

```text
eval/
├─ adapters/
│  ├─ travelbench.py             # case 加载、背景注入、同会话续轮、单条评估和保存
│  ├─ tracing.py                 # 将 SDK Span 转为评分输入并脱敏，不另行采集
│  └─ deepeval.py                # 唯一采集后端：DeepEval 4.3.7，本地内存导出
└─ graders/
   ├─ llm_judge.py               # 加载政策、严格解析、计分、需求检查、分别汇总
   ├─ trajectory.py              # 共用过程规则、节点证据校验、可观察首错候选
   ├─ efficiency.py              # 调用、用量、阶段耗时及确定性 Trace 诊断
   ├─ trace_analysis.py          # 重复、校验失败、上下文读取、视图遗漏；支持离线入口
   ├─ diagnostic_report.py       # 诊断表格渲染，不请求裁判或产生业务分数
   └─ failure_attribution.py     # 加载归因规则，引用真实 span 的根因候选

evals/policies/
├─ travelbench_adapted_v1.md     # 唯一量规源：官方原文、项目适配、需求和归因提示词
├─ requirement_coverage_v1.md    # 需求数据集的判定与汇总协议
├─ local_accuracy_v1.md          # 本地事实准确率数据集的独立协议
└─ TRAVELBENCH_LICENSE.txt       # 上游 MIT 版权与许可声明
```

没有将所有逻辑堆进 adapters：被测系统接入属于 adapter，判分和归因属于 grader。
未实现且没有代码引用的旧适配器、评分器、运行器、测试和 CI 占位文件已删除，只保留实际入口与实现。

## 数据流

```text
case + context → CityPort(callbacks=...) → DeepEval 唯一采集
                                             ↓
                              用户对话 + 节点/LLM/工具原始 span
                                             ↓
                          项目需求检查 + TravelBench 整体量规评分
                                             ↓
                          可选失败归因 → 人工复核/修复后重放
```

`CityPort` 默认没有额外回调。本次只增加可选 callbacks 参数，并为 EXECUTE 的每次实际 MCP 尝试增加标准 LangChain 回调。
不修改业务规划或重试决策；物理工具调用和 ToolNode 调度包装分开保存，避免重复计数。

## 已实现的调用方式

真实运行入口 `runtime/run_live_evaluation.py` 使用独立的 `EVAL_API_KEY`、
`EVAL_API_BASE`、`EVAL_MODEL_NAME` 配置裁判。默认地址为
`https://open.bigmodel.cn/api/paas/v4/`，默认模型为 `glm-4.7-flash`。
请在项目根 `.env` 本地填写智谱密钥；没有配置时明确停止，不复用 Agent 的千问密钥。
Agent 仍读取历史命名的 `GLM_*` 配置；变量名称不代表实际供应商。
只回评保存的 Trace 时不要求 Agent 凭据，也不导入其模型客户端。
`--expected-judge-host` 默认校验 `open.bigmodel.cn`；真实运行 Agent 另需
`--expected-model-host` 校验其域名。
真实运行入口已接入 LLM 用户模拟器，使用 `eval.model_config.evaluation_model_settings` 读取同一配置；
`eval.adapters.user_simulator.LLMUserSimulator` 已实现普通用户答复接口，可作为
`run_case(..., user_reply=simulator)` 注入；画像只给模拟器，不给 Agent。固定回归仍可注入脚本回复。

`load_simulator_profile(case_path)` 只读取初始需求、背景、参考时间和可选画像引用，不读取
`expected` 或评分标签。模拟器只在 `waiting_user` 时调用，每次只回答当前问题，一两句、
最多80字符；没有依据回答“不清楚”或“没有明确偏好”，不编造到达时间或门店选择。
超长或解析失败明确记录，不能截断后冒充用户确认。`messages[].source` 区分
`case_input`、`case_fixed_reply`、`llm_user_simulator` 和外部注入回复。
调用用量与耗时分别保存在 `user_simulator_accounting` 和运行目录的
`user-simulator-calls.json`，不计为Agent调用或裁判评分调用；共同受外层30分钟截止约束。
`runtime/` 是本地运行资产，不进入Git；可复用实现位于本目录的 `user_simulator.py`。

## 有限证据协议与输出

规则仍统一在 `evals/policies/travelbench_adapted_v1.md`。新的
`registered_evidence_v3` 与旧全量输入协议分开比较，不冒充官方 benchmark 分数。

- `efficiency`：程序统计原子调用、错误、重复参数、HTTP 重试、实际 usage 与墙钟范围；未知费用保留 null。
- `efficiency.trace_analysis`：逐节点和逐模型耗时/输入体积、精确重复查询明细、带父 span 错误的模型失败、发送前拦截与共享发起模型、上下文读取次数/轮数/分页、路线城市参数变体，以及完整结果存在而模型摘录未保留的路线总量。每项保留来源 ID；变体、重复与 PLAN 歧义不能自动等同于业务不合格。
- `requirements`：无最终答案的 `final` 检查为 `not_applicable`；等待用户时仅评过程与追问，不拿追问作最终规划。
- `quality`：有限业务步骤、异常和首尾原子调用；`waiting_user` 还评追问相关性和必要性，不输出最终答案准确率。
- `node_review`：优先规则/整体疑点，仅展开最多两个候选节点的原始输入与子调用，保存已审查及未审查节点。
- `attribution`：复用候选，保留证据校验；先后或因果未证实明确标记 unknown/hypothesis。
- `qualification`：需求条件、允许终态与否决组合；不将质量分当准确率，不声称事实正确。
- `judge_accounting`：输入字节、实际 token usage、停止原因、耗时和提供方错误码；429 后停止后续请求。

`graders.evidence.EvidenceRegistry` 持有全部原始步骤。裁判选择程序证据ID，程序还原原文和路径。
需要更多内容时可返回 `evidence_requests`，至多一次、最多四组分页回读；这会增加一次实际裁判请求，
计入现有预算。无效引用逐项拒绝；合法需求项、节点维度、分数和早期诊断保留。
归因分别输出 `earliest_observed_problem`、`recovery`、`root_cause_candidates`；有引用仍不代表因果已证实。

## 不调用模型的 Trace 诊断

正常调用 `evaluate_trace(..., output_dir=...)` 时，完整诊断写入 JSON 的
`efficiency.trace_analysis`，并自动生成 `<run_id>.trace-analysis.md` 表格。
裁判只接收紧凑计数，不重复发送诊断明细；诊断不改变既有业务评分或合格门槛。

已有脱敏报告或原始 Trace 可单独分析，无需开启 Agent 或裁判：

```powershell
$env:PYTHONPATH = 'E:/Python/agent_test0/src'
./.venv/Scripts/python.exe -B -m agent_practice.evaluation_layer.eval.graders.trace_analysis `
  <已有报告或Trace.json> --output-dir src/agent_practice/runtime/trace-diagnostics
```

输出 `trace-analysis.json`、`trace-analysis.md`，不加载 `.env`、不访问快照文件或网络，
不覆盖原始评分报告。时间戳缺失时并发区间为未知；账本只在模型串行、顺序/阶段/状态吻合时附加，
否则保留原始 span 计时。重复请求的模型发起成本可能被多条记录共享，不能逐行累加。
上下文读取按目录/请求/依赖/历史等分类，但没有原因标签时 PLAN 指代歧义次数为 `null`。
EXEC新增的`read_tool_result`记为`tool_result`读取，单独统计工具结果回读次数和错误；
仍归入总读取次数与读取模型轮数，不能把它误当作又一次MCP物理调用。
视图遗漏规则仅覆盖可解析的地图路线结果及已知总量字段，未检出不代表没有上下文丢失。

回归用例：`tests/test_trace_analysis.py`；校验诊断边界与报告接入，不能证明真实 Agent 提速。
旧版路径引用只为既有报告和离线回归保留兼容，新裁判使用ID协议。

Agent侧的证据ID与裁判证据ID属于不同阶段：`work/PLAN_API/evidence_catalog.py` 为核验工具事实生成ID；
裁判注册表为执行记录生成ID。REPLAN的 `evidence_requests` 按 `source_call_id` 读取已有记录，
与裁判回读协议分开使用；都不会因此直接发起MCP查询。旧决策缺少该字段时默认空列表。

SDK 的 span ID、父子关系、时间仍是唯一来源。项目回调在 SDK 截断前保存脱敏内容，
映射到同一原生 span 的 input/output。原生 attributes 原样保留，SDK 是否丢失与规范化
证据是否已补齐分别报告为 sdk_observations_complete、observations_complete。
不支持序列化的对象保留显式缺损，不能宣称完整；旧 Trace 已丢失内容不能恢复。

单次输入49,152 UTF-8字节、总输入196,608字节、每条最多4次请求，每次输出上限2,048 tokens。
输入字节只是可验证的请求规模限制，不冒充供应商 token 数。真实调用使用已有凭据、关闭自动重试。

case 可显式增加 `assertion`：`reply_status` 比较 equals；`json_number_range` 比较 path 的 minimum/maximum；
`json_field_equals` 比较结构化字段。该类固定规则直接执行，其他自然语言判据才交给 LLM。
不从自然语言中猜一个数字当正确答案，不批量伪造新的数据标签。

只采集时不需要裁判客户端：

```python
from agent_practice.evaluation_layer.eval.adapters import run_case

trace = run_case(
    "src/agent_practice/evaluation_layer/evals/datasets/requirements/single_turn/262.json",
)
```

上面的调用会真实运行 Agent；本次验证没有执行它。真实执行必须由调用方显式配置提供方及工具。
本库不读取 `.env`。以下函数接收调用方已经配置好的 OpenAI 兼容客户端：

```python
from agent_practice.evaluation_layer.eval.adapters import evaluate_case
from agent_practice.evaluation_layer.eval.graders.llm_judge import TravelBenchJudge


def evaluate_one(client, model_name):
    """使用显式客户端评估一个 case，保存完整证据；不在模块导入时执行。"""
    judge = TravelBenchJudge(client, model_name, enable_meta_judge=True)
    return evaluate_case(
        "src/agent_practice/evaluation_layer/evals/datasets/requirements/single_turn/262.json",
        judge,
        attribute_errors=True,
        output_dir="src/agent_practice/runtime/evaluation-runs",
    )
```

批量使用时，对筛选后的 case 路径逐条调用；把报告的 `quality` 中含 `mode` 的记录交给 `summarize_scores()`。
它分开汇总单轮和多轮，保留无法评分数，不混算边界任务，也不直接宣布项目合格。
需求标签 `project_scope_review=pending` 的样本仍只适合开发诊断，不能直接统计正式项目合格率。

## 多轮与输入隔离

- `context_fixture_ref` 会解析成真实文本，与原始问题、来源参考时间共同送入首轮输入，记录组装版本与文件 SHA256。
- Agent 不接收 `expected`、来源原因标签或隐藏用户画像。用户对话和各节点内部模型消息在证据中分开。
- 016 使用 case 自带的一次固定回复，复用同一个端口、用户标识和旅程标识。继续重复追问会作为实际结果留下，交给判据检查，不假装是环境缺失。
- 官方多轮 case 需传入 `user_reply(question, messages)`；画像由调用方在该函数内部私有持有。没有函数时返回 `missing_user_simulator`，不产生完整多轮成绩。
- 达到轮次预算或输入引用缺失时明确报告；不编造用户回答。未实现官方 LLM 用户模拟器及官方工具沙箱的整套迁移。

## 记录、评分和归因的边界

- span 记录输入输出、父子关系、时间、状态与错误，不默认产生节点分数。LLM 原始返回中若有 token 元数据会保存；没有则不补零。
- MCP 每次实际重试分别记录，错误返回也计入工具错误；参数预检查拦截不算已经发生的 MCP 请求。计数口径为 `physical_mcp_attempt`，与官方请求口径并不完全相同。
- 模型提供方 SDK 内部隐藏的 HTTP 重试不保证逐次可见；业务上下文压缩之前的 MCP 已脱敏原始返回会保留。
- 质量评分保留官方量规、等权公式和可选元评估权重；裁判必须给齐所有维度。元评估失败时保留已得到的基础分，但整次质量评分记为无法评分，避免混合不同评分条件。
- 通用 unsolve 使用项目需求政策；`detect_official_unsolved()` 单独保留官方首个 assistant 消息标记检查，不拿它替代项目 016 的终态判断。
- 归因必须引用真实 span 中的输入、输出或错误。引用存在只证明证据可找到，不能证明因果正确；输出标为 `causal_status=hypothesis`，需要人工或修复后重放验证。
- `attribute_errors=True` 显式启用完整诊断：共用规则、节点内容审查、首错排序和归因；不要求人工确认。节点审查和归因各增加一次裁判请求，代码不擅自规定低分阈值。也可直接调用独立检查或审查函数。

## 共用规则、内容审查和首错定位

`evals/policies/travelbench_adapted_v1.md` 的 `process_rules` 是程序读取的规则列表。例如 `replan_route_consistency` 读取 `replan_node` 的 `output.next_action`，按 `targets` 核对同一次图调用、同父级的下一业务节点。图契约对照测试防止配置与实际路由漂移。还包括节点必需输出字段及本次实际工具 Schema 参数检查；现有 case 不需要补造完整标准路径。

路由缺观察、同刻或并发不可判时弃权，路由失败定位在转移上，不因此把正确的源节点决策当错误。工具超时与参数违约分开；Schema 外部引用不联网解析。

`node_contracts` 保存五类节点职责，`NODE_REVIEW_SYSTEM` 分开审查充分性、正确性及证据一致性。格式合法但内容空洞、违反明确约束或无依据的内容都可提出候选。保留节点实际共享状态；不给节点审查额外注入未来用户回复或隐藏标签。内部记录按时间标记，起因可指向节点内实际 LLM，程序拒绝未来证据、假引用或越界起点。检查引用存在与时序不等于模型语义判断已被证明。无真值时允许弃权，不声称核验真实路线、票价或时刻。

报告新增 `process`（始终运行，无模型调用）、`node_review`（诊断模式运行）和 `attribution.first_error_analysis`。后者分别列出 `first_confirmed_violations` 与 `first_error_candidates`，并保留覆盖范围、未知时序和多候选，不使用展示序号强排并发或同刻。未证明所有行为中的全局首错，`earliest_globally_proven=false`。

归因的 `analysis` 另保存 `recovery_status`、`propagation_evidence` 和 `root_cause_span_id`。最早问题已恢复时仍保留它，允许另提出最终根因候选；传播引用须覆盖双端并符合信息可见时间。相关结论仍为假设。未实施反事实修正后重放；自动故障回归不等于真实裁判准确率，无人工确认前置流程。

## DeepEval 运行约束

已按实际安装的 4.3.7 验证。适配器关闭 dotenv 自动加载、遥测、旧 keyfile 和 SDK 磁盘写入，显式使用内存 exporter，不登录或上传。
由于 SDK 的初始化是进程级的，要求在独立评估进程使用；如果已被其他代码初始化，适配器会拒绝声称“仅本地导出”。
评分和归因消费的执行证据全部来自 DeepEval 导出的 OTel Span，保留 SDK 的 trace_id、span_id 和父子关系。`record` 仅补充 case 元数据与用户对话。
一次 case 可包含多次图调用产生的 SDK trace，通过同一评估 run_id 关联；当前同一进程串行执行，嵌套或并发会明确拒绝，可以用独立进程隔离运行。
每条 case 在返回快照后清空 exporter，并在异常、取消时释放会话。本地 JSON 是可选保存的长期证据。
SDK 明示的截断、不支持字段或未结束 span 会保留证据不完整标记，但不再阻止评估可见内容。过程检查逐项运行；有用户回答时继续评需求与质量，没有回答时评前缀。报告保留 evidence_status、scope、provisional、limitations，缺字段只对相应检查弃权，假引用和已知未来证据仍拒绝。SDK 内部不可见的细节不补造。实际工具定义仍补入同一个 SDK 模型 span；没有额外事件采集器。升级 SDK 后须重新运行集成回归。

## 离线验证

单条真实评估入口为 `runtime/run_live_evaluation.py`，执行时必须提供 `--expected-model-host 已核对并授权的实际域名`；配置不匹配时在发送前拒绝。默认运行 005，评估入口额外限制 Agent 最多 12 次逻辑调用或 HTTP 尝试，并在 agent-calls.json 中记录；裁判独立记入 judge-calls.json，`--judge-budget` 为 1 至 4，SDK 自动重试关闭。不得把域名参数本身当作用户授权。

只重新评分已有记录：`--review-trace 原报告绝对路径`；只评前缀：`--review-prefix 原报告绝对路径`。两者均不重跑 Agent 或 MCP，创建独立 review 目录，保存来源 SHA256、实际域名和新预算，使用相同 TravelBenchJudge 与 evaluate_trace，不复制评分实现。旧调用授权不自动续期，原报告不被覆盖。

正常 CityPort 入口另外使用请求级预算：24 次模型逻辑调用（预留 3 次收尾）、36 次模型 HTTP 尝试、48 次物理 MCP 请求、300 秒；EXEC 默认 8 轮、120 秒，单批容量 12、并发 3。缓存只在一次用户消息内共享，新用户消息或追问恢复重新建立。配置集中在 work/config.py，可通过 PRACTICE_REQUEST_*、PRACTICE_EXECUTE_MAX_BATCH_CALLS、PRACTICE_EXECUTE_MAX_ROUNDS 调整；旧 PRACTICE_EXECUTE_MAX_CALLS 为单批容量兼容别名。直接调用独立图或节点的开发者须显式使用 execution_scope 才有跨节点请求保护。

幻觉一票否决位于报告 qualification：有原文引用支持的幻觉判定使 verdict=fail，但不覆盖原分数；未检出不自动判为合格。完整、部分证据和前缀分数在 by_evidence 中分组，完整结果均分不混入暂定分。LLM 判定仍是有证据引用的假设，不宣称已获外部事实核验。

在仓库根目录运行，不启动真实模型或 MCP。测试含真实 LangGraph、FakeListChatModel、内存 MCP、真实 OpenAI SDK 的 MockTransport 和真实 DeepEval 本地记录。

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:DEEPEVAL_DISABLE_DOTENV = '1'
$env:DEEPEVAL_TELEMETRY_OPT_OUT = '1'
$env:DEEPEVAL_DISABLE_LEGACY_KEYFILE = '1'
$env:DEEPEVAL_FILE_SYSTEM = 'READ_ONLY'
$env:CONFIDENT_TRACE_FLUSH = '0'
.\.venv\Scripts\python.exe -B -m pytest src/agent_practice/evaluation_layer/tests -p no:cacheprovider -q
```

禁用插件自动加载是为防止 pytest 在测试开始前导入第三方插件并自动加载环境。临时样本使用实践区 runtime 内的受控 UUID 目录，清理前校验范围。

## 上游来源与适配标识

- [TravelBench 官方评分代码](https://github.com/small-xiangcheng/TravelBench/tree/main/travelbench/evaluation)
- 官方 `prompt.py` Git blob：`66b99cd4497860080cb6e85d14892198b5d8c57e`，量规原文保存在 `evals/policies/travelbench_adapted_v1.md`；上游代码按 MIT 许可保留版权。
- 评分协议标识：`travelbench_adapted_v1`。本次没有复现官方工具环境，也没有真实运行 1100 条 Agent 任务，因此不报告官方成绩或业务准确率。
- 五个上游提示词已与上述官方 blob 逐项比对，内容完全一致，并以离线 SHA256 测试固定；没有把项目补充混写进上游常量。
- 项目语义适配集中在同一政策文件的 `PROJECT_TRACE_GUIDANCE` 块，同时用于主裁判和元裁判：区分用户交付和节点内部输出，解释正常中断、并发与恢复，接受有据可查的工具默认值，使用原样本时间，并限定为证据一致性检查。
- `prompt_sha256` 包含系统提示词、项目说明、安全边界及具体任务提示词；报告同时保存政策文件 SHA256、上游 blob 和适配版本。政策在模块导入时读取、裁判实例创建时固定；修改后使用新评估进程。
- 本地协议：[travelbench_adapted_v1.md](../../evals/policies/travelbench_adapted_v1.md)；需求判据：[requirement_coverage_v1.md](../../evals/policies/requirement_coverage_v1.md)。
