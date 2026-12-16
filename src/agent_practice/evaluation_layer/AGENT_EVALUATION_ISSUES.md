<!--
用途：汇总本轮 Agent 与评估层的问题，作为后续修复入口。
依据：本地 263 运行记录、旧轨迹裁判报告、源码检查与离线回归。
产出：问题优先级、证据边界、修改方向及验收要求。
下游：后续开发、回归测试和真实评估；本文件不新增评分量规。
-->

# Agent 与评估层问题清单

更新日期：2026-12-07。按时间倒序保留运行与修复记录；以最新条目的验证范围为准，历史失败报告不覆盖。

### 2026-12-07 评估层修复及旧Trace完整重评：已完成

- **最终入口**：[完整评估报告](../runtime/evaluation-runs/review-263-complete-final-20261207/review.json)、[精简结果与逐节点理由](../runtime/evaluation-runs/review-263-complete-final-20261207/evaluation-summary.json)、[校验与来源清单](../runtime/evaluation-repair-20261207/verification-manifest.json)。源Agent仍为185523e45c0248cbb0220b0d55224264，本次没有重跑Agent或MCP；原报告与Agent业务源码指纹不变。
- 完整性恢复有原附件依据；22项过程规则全部pass。9/9个业务节点、27/27个审查维度有有效结论：22 pass、5 fail、0 unscorable；遗漏节点/维度及评估程序错误均0。`full_node_assessment_complete=true`、`evaluation_pipeline_complete=true`。
- 需求检查：route_goal通过、route_evidence失败、scope_completion通过，两项否决检查clear。质量评分：规划3/5、总结提取2/5、呈现3/5。**当前案例合格判定fail**，包含程序确认的总时长不一致；不能将质量分当事实准确率或独立测试成绩。
- 三处业务位置被诊断：首次EXEC候选问题把起点写为酒店，首次REPLAN批准了这个矛盾追问；后续路线起点恢复正确。最终COMPOSE仍写34分钟，而1091+397秒仅为24.8分钟，且“最优/无需绕路”的比较依据不足。5个失败维度不等于5个独立代码bug；首错及COMPOSE根因候选为模型诊断，根因仍标hypothesis，不宣称因果已证明。

| 顺序 | 节点 | 充分性 | 正确性 | 依据一致性 |
| --- | --- | --- | --- | --- |
| 1 | PLAN | pass | pass | pass |
| 2 | EXEC：地点调查 | pass | fail | pass |
| 3 | REPLAN：地点核验 | pass | fail | fail |
| 4 | ASK_USER：中断 | pass | pass | pass |
| 5 | ASK_USER：恢复 | pass | pass | pass |
| 6 | PLAN：继续规划 | pass | pass | pass |
| 7 | EXEC：路线 | pass | pass | pass |
| 8 | REPLAN：路线核验 | pass | pass | pass |
| 9 | COMPOSE | pass | fail | fail |

- 修复`tracing._complete_attachment()`与`recover_saved_trace()`：正常追问中断用原始input附件、GraphInterrupt错误与SDK中断载荷交叉核对，恢复有证据支持的完整性判断；不补造普通output，不清除其他缺损。新报告保留`collection_recovery`、原始缺损原因和恢复依据，旧报告字节不改。
- 修复`trajectory._check_route()`：同刻且唯一的后继节点只有在完整状态更新与下一节点实际输入匹配时才确认交接；缺交接证据、并发或其他图调用仍弃权。旧trace四项路由检查现均pass。
- `evaluate_requirements()`接入真实工具证据和一次受限回读；回复ID与工具证据ID分别校验。`tool_evidence()`保留原Span路径与来源，节点审查只使用当时输入中的资料和本节点工具，不引入未来节点证据。
- `review_nodes(full=True)`分批审查全部业务节点，正常ASK_USER中断也有明确审查契约；诊断抽样模式保留。运行脚本增加`--full-node-review`（只允许历史trace回评），历史回评可显式配置更多裁判请求；真实Agent默认预算不改。
- 新增`route_consistency.check_route_totals()`：仅对成功工具记录形成的唯一连续路线核对显式总量、单位与舍入；多候选、多方式、非连续路径和含停留的日程时间不猜测。上一轮总距离pass，总耗时fail（1091+397=1488秒，对比最终34分钟），通过`qualification`参与确定性失败判定。
- 报告增加`result_consistency`和`evaluation_coverage`，分别记录算术结论与节点审查覆盖；覆盖完整不等于全部通过或现实事实准确。
- [确定性回放](../runtime/evaluation-repair-20261207/deterministic-replay.json)：observations_complete恢复为true、原采集错误有恢复证明；9个业务节点均可进入审查。完整离线回归322项通过（44.91秒）；随后含真实SDK中断的18项专项通过。未更改已有测试预期，未重跑Agent或MCP。
- 用户明确授权目标域名后，真实裁判重评及纠错共11次请求（8+2+1），旧回评结果均保留。修复了一批5项引用协议错误：完整审查时提供节点专属合法ID并只允许一次纠正，未放宽引用校验；前后原回复和纠正依据均留存。
- 归因补充首错及已检出失败的直接证据，避免全局视图预算挤掉关键来源；证据选择按Trace顺序确定，避免set遍历造成输入不稳定。恢复状态仅描述首个问题，后续独立错误需有自己的已核验输出证据；业务节点与内部模型调用通过真实父子关系匹配，无关节点仍拒绝。
- 最终一步为**已保存真实裁判回复的确定性重校验**，不是新模型采样：裁判原文未改，绑定源报告及回复SHA256，新增模型调用0。可复现脚本：[revalidate_final_review.py](../runtime/evaluation-repair-20261207/revalidate_final_review.py)。最终完整回归 **329 passed in 39.00s**，project-check18项通过；本次监控已暂停。

### 2026-12-07 修复及真实回归：链路已打通，质量与评估证据仍有缺口

- `areplan_node()`先计算核验后的待办，再检查execute是否存在实际任务；空待办execute通过现有一次纠正反馈`execute_without_pending_tasks`，不擅自判定业务完成。重复错误仍保留原待办与真实成果，安全汇总。
- `REPLANOUTPUT.validate_route()`增加空待办execute的边界校验，保留EXEC空任务保护。模型上下文新增程序计算的`routing_state`，历史改为各任务最新状态与最多600字符核验意见，不重复塞入全部工具结果。
- PLAN与REPLAN提示词说明路线目标覆盖、核验后待办和已完成任务摘要的用法。地点调查结束不等于用户路线目标完成，不通过删除路线任务规避依赖校验。
- 首轮真实回归目录`live-263-monitored-5f5bf65d7d`：PLAN输出路线依赖为`Baoji BBQ location results`、`Shuting Hotel location results`，而非真实task_id，严格校验拒绝；无EXEC和最终回复。原始输出保存在该目录`plan-invalid-output.json`，合格fail，非本次REPLAN故障重现。
- 根据真实失败补充`aplan_node()`一次契约纠正，携带非法输出及错误，要求引用真实前置/历史ID。校验标准不变，第二次仍错继续抛出，不重试网络错误、不由程序猜测替换ID。
- 离线回归305项通过（69.96秒），含新增5项REPLAN和2项PLAN纠正回归；project-check18项通过。用户授权连续修复重跑后共运行两轮，第2轮已自然结束；没有超时终止、没有继续启动第3轮，监控已暂停。
- 第二轮[真实报告](../runtime/evaluation-runs/live-263-monitored-91942115cb/185523e45c0248cbb0220b0d55224264.json)及[自动诊断](../runtime/evaluation-runs/live-263-monitored-91942115cb/185523e45c0248cbb0220b0d55224264.trace-analysis.md)：PLAN→EXEC→REPLAN→ASK_USER→PLAN→EXEC→REPLAN→COMPOSE，最终状态completed、两项任务通过、无待办。首次PLAN实际触发一次纠正；用户模拟器回答“没有明确偏好，按最优方案选择即可”后，第二次PLAN保留已完成地点调查的历史依赖ID，路线EXEC成功读取并执行。空待办execute未重现，但本轮没有触发该错误的纠正分支，其直接回归证据来自离线用例。
- Agent观测677.720秒（约11.30分钟），含评估1035.219秒（约17.25分钟）；20次模型/HTTP请求、HTTP重试0；10次真实工具均成功、精确重复0，缓存命中2。单次路线EXEC模型请求耗时402.078秒，HTTP200，期间没有重复请求；仅凭该记录不能区分服务排队、生成或网络延迟。运行前后业务源码指纹一致。
- **链路跑通不等于答案正确**：[算术核对](../runtime/evaluation-runs/live-263-monitored-91942115cb/route-arithmetic-check.json)确认两段驾车原始耗时1091+397=1488秒（24.8分钟），距离11263+1588=12851米；EXEC总结与分段数值一致，但COMPOSE最终正文总耗时写成34分钟。原始路线数据仍完整，属于最终汇总的数值错误，尚未修复。需要后续将路线聚合计算及最终结果一致性纳入生成与验收。
- **评估层尚不能给出合格结论**：qualification=unscorable，requirements=unscorable；ASK_USER span `878a37b71a50a801`有sdk_content_loss，observations_complete=false；过程路由仍有ambiguous_timestamp_order。需求/节点裁判选取的视图未取得充分路线工具证据，部分项目弃权；不能把这种弃权当作路线工具未调用，也不能把质量评分当作事实准确率。不要覆盖原报告或手工将合格改为pass。

### 2026-12-07 再次真实回归：空待办仍路由EXEC

- [运行结果](../runtime/evaluation-runs/live-263-monitored-73cb02db68/result.md)及 [自动诊断](../runtime/evaluation-runs/live-263-monitored-73cb02db68/44f1eb1f8fb04f56afc1daf4ecc8bf8e.trace-analysis.md)。同案例哈希、同Agent qwen3.7-flash与裁判qwen3.8-flash，源码指纹运行前后相同；无总截止、无人为终止，监控已暂停。
- 两次PLAN均通过，没有依赖校验异常；但输出任务depends_on均为空，没有直接覆盖历史依赖ID分支，不能宣布该分支已真实验证。
- 新阻断点：第二次REPLAN（span b8dffebe69b2b2f1）核验酒店后输出 `remaining_plan=[]`、`next_action=execute`；随后EXEC（span 92d35bcb02a027af）抛 `EXECUTE 需要至少一项待执行任务`。两项地点调查已完成，但没有形成用户要求的路线任务和最终方案。
- 下一优先项：对核验后更新的待办与路由做一致性校验，禁止空待办execute；路线目标未满足时应补规划，不能把内部资料任务清空等同于用户目标完成。当前EXEC空任务检查应保留，不能通过删掉异常掩盖错误路由。
- Agent观测197.304秒，含评分413.078秒；模型/HTTP14次均成功；工具10次成功，重复/缓存/本地读取/结果回读均0。执行后路由分别3.828和6.031秒。任务路径不同，不能当作完整业务提速结果。
- 合格判定fail，原因`agent_execution_exception_without_delivery`；trace.status仍为unscorable。前缀质量有有效评分（4/4/3/2，1至5量表），仅解释已观察片段，不是最终路线准确率。需求覆盖not_applicable；过程与节点审查unscorable，存在转移时间排序歧义。本次采集完整、无collection_errors。

### 2026-12-07 修复：PLAN允许可信历史依赖

- `PlanOutput.validate_decision()`通过Pydantic校验上下文读取程序提供的`available_history_task_ids`。依赖现在允许本轮前置任务或可用历史任务；JSON字段未增加，模型不能自行声明历史任务可用。未提供历史上下文时，仍采用严格的本轮依赖规则。
- `call_structured_llm()`增加可选`validation_context`：有上下文时向模型发送严格JSON Schema并接收原始字典，再在本地执行`output_type.model_validate(..., context=...)`；其他节点保持原调用方式。避免SDK在不知历史的情况下提前拒绝输出，也让原始字典先经过已有调用/追踪边界。
- `history.available_history()`统一选择每个任务的最新尝试，只有执行ok/partial且核验passed才可用；最新失败/待核验记录不会回退到旧通过记录。PLAN的历史上下文、允许ID和EXEC的依赖交接共用此规则。业务适用性仍由PLAN结合当前用户需求判断，不适用时安排重做。
- 本轮重新安排的同名任务不作为旧历史依赖使用，必须等待本轮新结果；自依赖、后置引用、循环、重复ID/依赖和未知ID仍被拒绝。提示词同步允许引用程序列出的历史ID，不删除历史依赖或把已完成任务重新变成待办。
- 新增`tests/test_plan_history_dependencies.py`：18项定向回归通过，包含真实LangChain/OpenAI结构化路径配合内存MockTransport、历史依赖到EXEC的产物交接与反例测试，全程禁止真实网络。
- [离线复核](../runtime/plan-history-dependencies-20261207/replay.json)：把上次失败节点的真实剩余计划作为候选输出，冷校验仍拒绝；提供真实已核验历史A后可通过，保留原依赖ID。不是恢复了当时丢失的模型原始输出，也不是新的真实回归成绩。
- 本次仅修复历史依赖契约衔接；没有放宽未知依赖，也没有增加自动重试或启动真实Agent/裁判。后续仍需独立验证真实模型行为。
- 验证结果：全评估层离线回归 **298 passed in 42.73s**，project-check 18项通过，未改核查快照；没有新的真实模型成绩。

### 2026-12-07 修复后真实回归：PLAN依赖校验中断

- 本次 [运行结果](../runtime/evaluation-runs/live-263-monitored-e316e0e5da/result.md)及 [自动诊断](../runtime/evaluation-runs/live-263-monitored-e316e0e5da/0f38c1d2b99648119412c6f903e8fdf2.trace-analysis.md)已保存。无限总时长运行自行结束，监控已暂停，没有人为终止。
- 当前项目Agent配置实际为qwen3.7-flash，旧运行是qwen3.8-flash；裁判仍为qwen3.8-flash。范围案例与初始计划也不同，不能当受控A/B。
- 业务未完成：首次追问后用户同意16:30后到店，第二次PLAN在模型调用#11发生 `PlanOutput` 依赖校验错误：“依赖必须引用本次计划中排在前面的任务”。现有错误没有完整非法输出JSON，具体错误依赖ID未确认；下一步应先补输出留存与核查计划依赖契约、有限恢复，不能直接放宽验证。
- Agent观察跨度187.032秒，含评分脚本572.672秒；模型/HTTP11次，均HTTP200、HTTP重试0；工具5次成功、精确重复0、城市变体0、重复拦截0；有1次未批准的工具参数绑定被拒绝。仅完成1项资料任务，剩2项，无最终路线。
- 本次执行后路由校验通过，输入2203 token，但仍耗时78.235秒，输出用量7415 token（推理细分未知）。缓存、上下文读取和完整结果回读均0，未覆盖原来的多节点重复路径，不能证明旧重复已解决或整体提速。
- 首轮PLAN把参考时间16:00当作16:00前用餐要求，并把背景导航终点武定门加为必经点，需进一步核对需求解释。
- 合格、质量和节点审查均unscorable；需求覆盖not_applicable。质量裁判额外返回未请求维度导致严格解析失败，原始数值不作为有效分数；ASK_USER中断有1处sdk_content_loss，usage不完整。过程规则pass不等于业务成功。

### 2026-12-07 修复：EXEC结果回读、复用与路由输入

- `context.py::tool_data_for_model()`优先保留浅层distance/duration原值，避免站名和导航指令挤掉路线总量；维持原摘录预算，不替换完整原始结果。
- 新增 `read_tool_result(source_call_id, pointer, offset, max_chars)`，直接读取当前EXEC持有的历史或本轮新结果。按调用ID限定访问、JSON Pointer定位、字符分页并脱敏，不接受文件路径。读取轮仍暂停同轮全部MCP与DAG请求，失败时保持只读门禁；所有读取保存在context_reads并标记工具名。
- EXEC初始输入给出依赖summary/verified_facts直达路径；提示词不再强制先读空目录，不再建议顺序扫描整个依赖大对象。原始任务快照、来源与核验规则均保留。
- 同参数路线结果默认复用10分钟，地点/检索结果复用1小时，依据真实observed_at判断；时间未知、无时区、未来时间、失败或过期结果不复用。仅从当前旅程输入的历史/依赖恢复缓存，不跨用户共享。复用保留原始来源和观测时间，不承诺实时路况，REPLAN仍负责核验适用性。
- 路由模型改用 `ExecuteQuestionDecision`，只输出question对象或null，不再独立生成decision，消除ask_user/null矛盾组合；既有 `ExecuteRoutingDecision`兼容契约保留。候选问题仍由REPLAN审核，本次未合并节点职责。
- 路由输入仅保留任务条件、偏好、执行摘要、有限调用索引与读取计数，不再重复灌入全部读取正文和工具数据。评估层分别统计read_local_context和read_tool_result，保留总读取与模型往返信息。
- 保存旧真实数据的[离线输入对比](../runtime/exec-optimization-20261207/comparison.md)：四次路由Human消息分别由30474/66605/259298/265283字符降至4716/10287/9772/8977字符。14份公交投影同时保留总距离与首方案时长由0份变为14份。不是token计费、实际耗时或模型行为的提速结果。
- 验证：原有相关回归34项通过；全评估层离线回归 **280 passed**；project-check 18项通过。新增测试首轮因夹具未声明依赖而被ExecuteInput正确拒绝，修正夹具的depends_on后通过，未放宽依赖约束。
- 未进行新的真实Agent/MCP/裁判运行。REPLAN整体输入预算、模型推理预算及最终业务质量仍需后续验证；本次不宣称所有性能问题已消除。真实回归仍按用户要求，先获得认可后启动。

### 2026-12-07 更新：逐次 Trace 诊断纳入评估层

- 新增 `eval/graders/trace_analysis.py`，由 `efficiency_metrics()`自动接入。JSON保存 `efficiency.trace_analysis`，`evaluate_trace(..., output_dir=...)`自动导出逐次诊断表；裁判只接收紧凑统计，避免再次扩大输入。
- 包含：逐节点与逐模型耗时、输入 token 和已记录消息分区字符数；精确重复明细及并发区间；失败模型的父 span 完整校验错误；程序拦截与共享发起模型；本地读取路径、分页、轮数和计时；路线城市参数变体候选；原始路线总量与模型摘录的字段遗漏对照。
- 仅用旧263报告离线回放，新入口复现8次精确重复、7次城市参数变体、2次模型校验失败、6次重复拦截、34次读取/27轮模型请求。共定位14份路线工具模型摘录未保留已有总量。结果见 [自动诊断报告](../runtime/trace-diagnostics-20261207/trace-analysis.md)，未改旧报告和成绩。
- 两次失败的父span均明确记载 `decision=ask_user, question=None`，违反 `ExecuteRoutingDecision`，不再只是裁判归因假设。此事实不等于已证实最终 partial 状态的根因。
- 诊断不自动扣业务分：重复是否需要刷新、城市变体是否等价、遗漏是否导致重试均需复核；读取次数不能当作PLAN歧义次数，后者未标注时为null。观察耗时不等于可节省时间。
- 这是评估可观测性完善，未修复Agent的结果投影、缓存、路由契约或上下文导航，尚无新的真实运行或提速成绩。完整使用方式见 [适配层入口](eval/adapters/README.md)。
- 验证：评估层完整离线回归 **267 passed**；`project-check` 18项通过。旧Trace离线入口复现上述诊断，无Agent、MCP或裁判请求。

### 2026-12-07 调整：限定能力范围与调用诊断

- 新增 [共用能力政策](../work/prompts/capability_scope.md)，版本 `route_planning_v1`。支持地点定位、选定交通方式的路线估算与有限候选比较；不主动增加房态、实时房价、预订、候位等任务。用户明确提出范围外需求时仍须说明缺口，不能冒充全部完成。
- PLAN、EXEC、执行后路由、REPLAN、COMPOSE统一通过 `load_prompt()`加载能力政策。`unverified_items`只承载阻塞用户目标的必要缺口；非阻塞性未知或估算限制可在正文说明，允许completed。未通过的必要任务仍由程序保留并阻止虚报完成。
- 保留原263案例与旧结果，新增 [范围版开发案例](evals/datasets/requirements/route_scope_v1/263.json)，仍要求completed并否决无依据的实时商业承诺。监控启动脚本下次显式运行时使用范围版案例，本次未启动新真实回归。
- 已保存轨迹的 [调用分析](../runtime/evaluation-runs/live-263-monitored-8d0f0f6e3c/call-analysis.md)：71次模型调用、71次HTTP响应（均200）、模型和工具自动重试均0；8次额外精确参数相同的物理查询、6次发送前重复拦截、1次无效工具计划、1次缓存命中，分类统计而非一概称为重试或无效。
- PLAN进入3次（ready两次、compose一次），两次后续进入均在用户答复后；REPLAN核验4次、主动要求回PLAN为0次。最慢单次节点为路线估算EXEC约451秒，最慢单次模型调用为REPLAN约141秒。节点耗时不能与内部模型/工具耗时相加。
- `efficiency_metrics()`新增阶段耗时、阶段模型调用、慢调用、模型逻辑失败、PLAN/REPLAN去向、程序侧拦截/缓存/本地读取及按逻辑调用关联的HTTP重试；仅靠统计不能自动证明某次语义调查不必要。旧成绩不变，离线重算结果单独写入call-analysis.json。
- 验证：评估层离线回归 **258 passed**，`project-check` 18项通过；没有新的真实业务分数或提速成绩。

### 2026-12-07 真实回归：无限总时长运行已结束

- 本次目录：`../runtime/evaluation-runs/live-263-monitored-8d0f0f6e3c/`，完整说明见 [运行结果](../runtime/evaluation-runs/live-263-monitored-8d0f0f6e3c/result.md)。用户明确授权服务与数据发送，取消总截止及 Agent 累计次数上限；每约 10 分钟检查，有明确任务进展，未人为终止。
- Agent 观察到的运行跨度约 27.13 分钟，含评估的脚本总耗时 30.60 分钟。71 次模型逻辑调用、71 次 HTTP 尝试，112 条工具调用记录、0 条工具错误；8 条精确参数重复记录需结合缓存解释。不是受控性能对照，不能宣称提速。
- 四项任务均核验通过，使用真实用户起点；EXEC 累计 34 次本地资料读取。两次模拟用户回答后 PLAN 已能直接进入 COMPOSE 并交付路线。未观察到 REPLAN 新分页回读的多轮调用，该分支仍只有离线验证。
- 最终状态为 **partial**：COMPOSE 在待办为空时仍列出房态、预订、候位、实时交通等未核实项。案例仅允许 completed，因此合格判定为 **fail**；需核对必需约束与可选信息的完成语义，不能直接放宽判据或改状态刷分。
- 需求覆盖为 pass；质量原始平均 4.5/5、映射后 87.5/100。两个 ASK_USER 中断 span 的 sdk_content_loss 与一项时间排序歧义使过程总体 unscorable；节点审查 not_applicable。分数为已观察证据上的暂定结果，事实准确率未独立评估。
- 两次执行后路由响应发生 ValidationError。裁判提出路由契约违规假设，但未确认最终根因；另需检查 EXEC 摘要中把未展示公交总量视为不可用的行为，以及轨迹采集缺损。完整证据与新增问题均见运行结果。

### 2026-12-07 修订：REPLAN 精准证据回读

- 将内部 `evidence_requests` 从调用 ID 字符串列表改为 `{source_call_id, path, offset, limit}` 对象列表；路径保留字典键与数组下标的类型，不枚举旅游业务字段。
- 新增 `read_evidence_page()`，沿用完整证据索引和原有证据 ID，按完整字段组分页。默认每页 4 组、最多 20 组，单页字符预算 8000，每轮最多 4 页请求；这是本地工程预算，不是通用标准，也不是整个模型上下文的总预算。
- 同一来源可以读取不同对象或续页；相同来源、路径和 offset 的请求不因更改 limit 而算作新进展。上下文只替换最近批次回读页面，不累计所有页。
- 未知来源、错误路径、不可用来源和超大字段组均返回明确错误。超大组提示缩小子路径，不截断原值冒充完整事实；所有读取仅使用已有资料，不调用 MCP。
- 保留现有核验条件、全量原始结果、事实引用校验和节点轮次／请求预算。此项解决回读粒度问题，实际延迟、准确率和模型主动回读行为仍需另行真实回归，不能将工程回归通过作为提速证据。
- 回归入口：`tests/test_replan_evidence_pages.py`（新增 21 项），并同步更新原有内部回读测试。本次评估层离线回归 **243 passed**，`project-check` 的 18 项受监测源码/规范检查通过；未运行真实 Agent、模型或 MCP。

### 2026-12-07 修订：确认范围与本次修复

- **调查范围扩大不等于已证实的不必要工作。** 旧运行确实要求覆盖 11 家烧烤和 4 家酒店，但用户要求“最优方案”；是否能提前排除候选仍待逐项审查。本次不按候选数量缩减调查，也不修改核验标准。
- **PLAN 原先没有正常的直接汇总决策。** 已增加 `PlanOutput.compose`、图适配分支及提示词规则，用户回答后可无需再生成非空任务。直接汇总保留原有待办，不将未完成任务视为通过；仍由 COMPOSE 判断 completed、partial 或 failed。
- **原始结果增长原先可清零无进展计数。** 现改为新增已核验事实或完成任务才计进展；仍保留原始工具记录用于复用。此规则不等于完整的业务进展判断，未被核验的排除信息也可能有价值，必要时可通过既有配置关闭无进展限制。
- 回归入口：`tests/test_plan_compose_and_progress.py`。本次仅做离线工程验证，不代表真实模型收敛质量已通过，也不能认定上述机制就是旧运行超时的根因。
- 验证结果：评估层离线回归 **222 passed**（含新增 9 项），`project-check` 的 18 项受监测源码/规范检查通过。未运行真实 Agent、模型或 MCP。

**评估器已能返回评分并核对问题 span 的引用，但 Agent 本轮未在 30 分钟内交付最终回复。两者需要分别验收。**

## 一、本轮实际结果

| 项目 | 结果 |
| --- | --- |
| 离线回归 | 最新一轮 202 项通过；不代表 Agent 业务任务成功 |
| 评估器真实验收 | 对已保存的旧 263 Trace 发出 3 次裁判请求，正常返回评分、节点审查与归因 |
| 引用校验 | 拒绝 1 条无效传播引用，保留其他合法结果；恢复状态降为 unknown，最终根因未确认 |
| 新 Agent 263 | 30 分钟总时限到达；35 次模型调用启动，34 次返回；没有最终行程回复 |
| 实际工具调用 | 71 次全部成功；程序未检出精确参数重复，但不能据此认定每次查询都有必要 |
| 任务进度 | Agent 自己核验通过 3 项，剩余门店营业情况及酒店终点一致性核验 1 项 |
| 用户模拟器 | 真实调用 1 次，回复“没有明确偏好，按最优方案即可。”，耗时 3.531 秒，并恢复了同一会话 |
| 新轨迹的 LLM 评分 | 未启动：Agent 用满了本次总时限；没有补造新运行的语义分数 |

## 二、Agent 尚需解决的问题

这部分依据运行记录和源码检查整理，**不是新运行裁判已经确认的最终根因**。

| 优先级 | 问题与证据 | 影响 | 修正方向 |
| --- | --- | --- | --- |
| P0 | **原始位置上下文没有直接交给 EXEC。** 本轮 EXEC 使用玄武湖参考点替代用户当前位置，REPLAN 随后指出起点不符 | 工具查询虽然成功，结果却不满足实际起点要求，增加一轮补查 | 在 EXEC 输入契约中显式传递原始需求、位置及必要背景；当前任务目标另列，避免依赖模型从任务文字猜坐标 |
| P0 | **规划和验收范围偏大。** 后续任务要求覆盖 11 家烧烤和 4 家酒店的候选资料与路线 | 证据需求持续增长，查询和核验成本很高，难及时收敛 | 区分必需约束与可选完善项；分阶段筛选候选，再比较少量可行组合；已确认的地点和事实持续复用 |
| P0 | **已有路线结果仍未形成用户交付。** 酒店、起点相关性和最优组合已由 Agent 核验通过，但截止前仍在 PLAN | 内部取得成果，用户却没有最终回复 | 依据需求满足程度判断是否进入 COMPOSE；有可交付结果但仍有缺口时，允许明确说明限制的 partial 交付；不要仅为可选细节持续重规划 |
| P1 | **REPLAN 核验与回读较慢。** 5 次调用分别约 56.8、141.0、219.8、190.1、137.3 秒；其中一次回读请求包含大量来源 | 内部回读避免了重查 MCP，但模型核验仍占用大量时间 | 回读定位到缺失对象或字段组，保留分页入口；字段存在性、起终点关联、数值加总和排序优先由程序处理，LLM 判断业务取舍 |

P0 表示优先影响正确性或交付；P1 表示后续优化成本和效率。

建议排查的代码范围：

- 原始上下文交接：`work/PLAN_API/PLAN_contrast.py`、`work/PLAN_API/graph.py`、`work/PLAN_API/Executor_node.py`、`work/context.py`。
- 规划范围：`work/PLAN_API/Plan_node.py`、`work/prompts/plan.md`、任务与验收条件契约。
- 业务收尾：`work/PLAN_API/replan_node.py`、`work/PLAN_API/compose_node.py`、图路由及停止结果处理。
- 回读效率：`work/PLAN_API/evidence_catalog.py`、`work/PLAN_API/replan_node.py`。

这些路径相对于 `src/agent_practice/`。本轮没有修改工具计划生成策略和规划范围策略。

## 三、评估层仍需验证或改进的部分

| 问题 | 当前状态 | 后续处理 |
| --- | --- | --- |
| 新 Agent 运行没有拿到语义评分 | 评分流程已实现，但本次总时限被 Agent 执行消耗完 | 对已保存 Trace 单独安排评分步骤和明确请求预算；保留原有时限，不隐式延长本次运行 |
| 不能证明“最终根因定位准确” | 证据 ID、逐项拒绝、最早问题及恢复分析已实现；旧轨迹能返回问题 span，但真实根因准确率尚未验证 | 使用程序注入的已知错误做自动校准，统计定位命中、误报与弃权；离线机制通过不冒充真实语义准确率 |
| 裁判仍有成本和延迟 | 旧轨迹的 3 次请求分别用于评分、局部审查、归因，不是对同一维度重复重试；整次验收约 270 秒 | 常规评分与深入诊断分级，按需启用后两步；客观统计继续由程序完成；模型推理模式和服务端计数影响需独立核实 |
| 需求覆盖不能替代事实准确率 | 当前主要验证需求覆盖、过程规则及证据一致性 | 地点、时间、距离、营业情况和路线优劣，继续使用具备对应事实依据的准确率数据集；不把需求分当现实准确率 |

### 本轮已补齐的记录边界

- 等待用户时，最终答案检查标记为不适用；过程和追问仍可评估。
- 部分 Trace 不再直接阻止评分；采集缺损与主动未展示分别标记。
- 裁判通过程序生成的证据 ID 引用原记录；无效引用局部拒绝，合法评分与发现保留。
- REPLAN 可以看到脱敏请求参数、按请求顺序关联的路线信息，并内部回读已有证据。
- 模拟器回复限制为 80 字，只答当前问题，不向其提供评分标签；模拟器故障单独记录。
- 实测后补齐续轮检查点状态、模拟器调用记录和未结束模型调用的用量完整性标记；这些收尾修订通过离线回归，未另跑整条 Agent。

## 四、建议修复顺序与验收

1. **先修 EXEC 原始上下文交接。** 检查实际模型输入是否含正确用户位置；不可再用其他参考点代替。
2. **再限制规划扩张并完善交付。** 围绕用户必需约束筛选候选，验收满足后收尾；部分交付要明确缺口。
3. **随后优化 REPLAN 和裁判成本。** 缩小每次语义判断的证据范围，按需回读，减少大范围重复核验。
4. **分别复验 Agent 与评估器。** Agent 检查实际回复和任务完成情况；评估器检查评分、引用、弃权和问题定位，仍分别报告。

验收不能只看工具成功率：需要同时查看原始位置是否正确、查询是否必要、事实是否复用、最终是否真正回复用户。

## 五、证据入口

- [新运行未完成事项](../runtime/evaluation-runs/live-263-002f534ecc/completion.json)
- [新运行程序统计与核验记录](../runtime/evaluation-runs/live-263-002f534ecc/offline-postrun-summary.json)
- [实际用户模拟器调用](../runtime/evaluation-runs/live-263-002f534ecc/user-simulator-calls.json)
- [截止后的已观察 Trace 归档](../runtime/evaluation-runs/live-263-002f534ecc/raw/agent-trace.json)
- [旧轨迹真实裁判报告](../runtime/evaluation-runs/review-263-74f0e27953/review.json)
- [旧轨迹评估器验收结果](../runtime/evaluation-runs/review-263-74f0e27953/validation-gate.json)

`runtime/` 是本地运行资产，不进入 Git；以上链接用于本机追溯，其他机器需要另行保留对应脱敏证据。
