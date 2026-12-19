"""城市规划业务契约。

CityRequest/CityResult 是应用服务与城市业务的边界。
PlanInput/PlanOutput 和 ExecuteInput/ExecuteOutput 分别定义节点边界。
CityState 是一次执行的内部状态。
本模块只定义数据和校验，不调用模型、工具，也不实现图或追问恢复。
"""
from dataclasses import dataclass, field as dataclass_field
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StrictInt, StrictStr, ValidationInfo, model_validator


# ============================================================
# 1. 公共校验配置：技术规则，不是业务输入字段
# ============================================================
class Contract(BaseModel):
    """拒绝未知字段；各列表使用独立默认值。修改后须重新校验整个对象。"""

    # Pydantic 类配置：拒绝未知字段，并去除字符串值首尾空白；不是实例业务字段。
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ============================================================
# 2. 应用服务与城市业务的边界：不等同于发给语言模型的内容
# ============================================================
class CityRequest(Contract):
    """一次城市业务调用。trip_id 由应用层提供；首轮无存储时允许为空。

    text 是本轮用户原文。内部计划由规划器生成，不由应用层传入。
    """

    # 应用层提供的用户标识，用于状态隔离；不属于模型规划所需的旅游需求。
    user_id: str = Field(min_length=1)
    # 本轮用户原始文本，必填且非空；不自动包含此前对话。
    text: str = Field(min_length=1)
    # 应用层提供的旅程标识；首轮未接存储时允许为 None。
    trip_id: str | None = Field(default=None, min_length=1)


@dataclass
class CityResult:
    """业务结果；保留普通数据对象，应用服务仍须检查实际返回。

    completed：必要资料已核验，且结果非空。
    partial：已有可用结果，但仍有明确缺口。
    waiting_user：本轮需要用户补充信息；待答状态由工作流负责保存和恢复。
    failed：本次未得到可交付结果。
    """

    # 业务结果状态，含义见类说明；dataclass 的类型注解不执行运行时校验。
    status: Literal["completed", "partial", "waiting_user", "failed"] = "failed"
    # 交付给应用服务的结果、待答问题或失败说明；是否可空取决于业务状态。
    text: str = ""
    completion_report: dict[str, JsonValue] = dataclass_field(default_factory=dict)


# ============================================================
# 3. 共用业务数据：当前候选设计，尚未确认全部字段都有必要
# 当前需求由请求承载；重规划反馈用于表达问题、依据和调整范围。
# Evidence/TaskAttempt 用于程序追踪，是否进入模型输入由上下文组装决定。
# ============================================================
class Replan_requirements(Contract):
    """replan中发现的问题、判断依据、需要调整的目标或范围。"""
    # replan 发现的问题，例如当前路线过于分散；首次规划可为 None。
    Issues: str | None = Field(default=None, min_length=1)
    # 问题的判断依据，例如实际路线查询结果；不能将推测视为已确认需求。
    Supporting_Rationale: str | None = Field(default=None,min_length=1)
    # 接下来需要调整的目标或范围，例如缩短第二天步行距离；无调整时可为 None。
    Scope: str | None = Field(default=None,min_length=1)



class ResearchTask(Contract):
    """资料任务，不是第几天的旅游日程，也不是已确定的工具调用。

    例如：搜索候选景点 → 读取实际景点详情 → 核对路线。
    依赖任务提供的数据由后续执行器读取，不能提前编造地点 ID。
    """

    # 资料任务标识，用于任务依赖、执行记录及问题关联；不能为空。
    task_id: str = Field(min_length=1)
    # 本任务需要取得的资料或完成的分析目标；不能为空。
    goal: str = Field(min_length=1)
    # 前置任务 ID 列表；空列表表示无前置依赖。合法引用由计划级校验检查。
    depends_on: list[str] = Field(default_factory=list)
    # 任务核验通过所需的条件；至少一项，PLAN 输出校验拒绝空白条件。
    acceptance_criteria: list[str] = Field(min_length=1)


class Evidence(Contract):
    """查询所得资料；source 是来源标识，observed_at 是带时区的时间文本。

    保存证据不等于证据已通过业务核验。
    """

    # 资料来源标识，例如 URL 或工具结果标识；具体格式由适配层约定。
    source: str = Field(min_length=1)
    # 资料采集时间，约定使用带时区文本；当前类型仅校验非空，不验证时间格式。
    observed_at: str = Field(min_length=1)
    # 实际取得的资料内容，供核验和后续规划使用；非空不代表内容可信。
    content: str = Field(min_length=1)


class VerifiedFact(Contract):
    """引用真实成功工具结果的原字段；引用校验不等于独立现实核验。"""

    source_call_id: str = Field(min_length=1)
    path: list[str | int] = Field(default_factory=list)
    value: JsonValue


class TaskAttempt(Contract):
    """一次任务尝试，当前允许失败、待核验和核验不通过的记录。"""
    attempt_id: str = Field(default_factory=lambda: uuid4().hex, min_length=1)
    # 任务 ID 与实际尝试编号分离；旧数据缺少编号时仍可读取。
    task_id: str = Field(min_length=1)
    # 执行是否成功返回；ok 不代表已经通过业务核验。
    execution_status: Literal["ok", "partial", "failed"]
    # 历史记录或额外来源提供的证据；新 EXECUTE 的工具资料统一放在 result_data。
    evidence: list[Evidence] = Field(default_factory=list)
    # 核验阶段：pending 待核验、passed 通过、rejected 不通过。
    verification: Literal["pending", "passed", "rejected"] = "pending"
    # 针对本次尝试的核验理由或修正提示；没有反馈时为空字符串。
    feedback: str = ""
    # EXECUTE 交接产物：tool_results 是逐条调用记录，summary 是可选的模型概述。
    # 工具数据在各条记录的 data 内，超预算时保存带来源路径的摘录。旧记录也可使用其他结构。
    result_data: dict[str, JsonValue] | None = None
    # 执行失败的机器可读原因，例如 timeout；核验理由由 feedback 保存。
    error_code: str | None = Field(default=None, min_length=1)
    # REPLAN 对成功工具原字段的核验选择；旧记录缺少时为空。
    verified_facts: list[VerifiedFact] = Field(default_factory=list)
    # 核验纠正的结构化记录；与工具执行错误分开，旧记录缺少时仍可读取。
    verification_errors: list[dict[str, JsonValue]] = Field(default_factory=list)


class UserQuestion(Contract):
    """待答问题；业务执行器生成关联 ID，恢复时据此关联原任务。"""

    # 程序生成的问题唯一标识，用于将用户回答关联到原问题。
    question_id: str = Field(min_length=1)
    # 待确认的需求字段或维度，例如步行偏好；当前只校验非空。
    field: str = Field(min_length=1)
    # 实际向用户展示的问题文本；不能为空。
    text: str = Field(min_length=1)
    # 问题关联的资料任务 ID；整体需求问题可为 None。
    task_id: str | None = Field(default=None, min_length=1)
    # EXECUTE 追问所依据的本次调用（含失败记录）；没有关联调用时为空。
    evidence_call_id: str | None = Field(default=None, min_length=1)


# ============================================================
# 4. PLAN 节点输入输出
# ============================================================
class PlanInput(Contract):
    """PLAN 节点读取的业务输入。

    节点将需求、反馈、剩余任务和已核验证据转换为模型上下文。
    """
    # 应用提供的 PLAN 系统提示词，用于构建 system 消息。
    system_prompt: str = Field(min_length=1)
    # 完整的城市业务请求；组装模型上下文时只读取 text。
    request: CityRequest
    # REPLAN 反馈的问题、依据和调整范围。
    requirements: Replan_requirements = Field(default_factory=Replan_requirements)
    # 尚未通过核验的资料任务，供 PLAN 保留或调整；首次规划默认空列表。
    remaining_plan: list[ResearchTask] = Field(default_factory=list)
    # 任务尝试记录；组装模型消息时只提取执行成功且核验通过的证据。
    history: list[TaskAttempt] = Field(default_factory=list)


class PlanOutput(Contract):
    """校验后的规划决策，也可作为模型结构化输出的 schema。

    ready：至少一项资料任务，无追问。
    needs_input：提出一项信息缺口，无可执行任务；question_id 由执行器生成。
    compose：无需新增执行任务，交给汇总节点判断可交付状态；不代表原任务全部完成。
    无法解析或调用模型异常由调用方处理，不伪造 ready。
    """

    # 规划决策：执行新计划、先追问，或直接交给汇总节点。
    decision: Literal["ready", "needs_input", "compose"]
    # ready 时的剩余资料任务，按依赖顺序排列；其他决策必须为空。
    tasks: list[ResearchTask] = Field(default_factory=list)
    # needs_input 时待确认的需求维度；其他决策必须为 None。
    missing_field: str | None = Field(default=None, min_length=1)
    # needs_input 时向用户提出的问题；其他决策必须为 None，问题 ID 由程序生成。
    question: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_decision(self, info: ValidationInfo) -> "PlanOutput":
        """核对追问与任务的互斥关系，并校验任务顺序和验收条件。"""
        if self.decision == "compose":
            if self.tasks or self.missing_field is not None or self.question is not None:
                raise ValueError("compose 不能携带执行任务或追问")
            return self
        if self.decision == "needs_input":
            if self.tasks or self.missing_field is None or self.question is None:
                raise ValueError("needs_input 必须有缺失字段和问题，且不能携带执行任务")
            return self
        if not self.tasks or self.missing_field is not None or self.question is not None:
            raise ValueError("ready 必须有任务，且不能携带追问")
        # 历史ID只由PLAN调用方通过校验上下文提供，不接收模型自行声明的可用ID。
        # 本轮重做的任务必须等待本轮新结果，不能用同名旧成果绕过顺序/循环检查。
        context = info.context if isinstance(info.context, dict) else {}
        historical_ids = set(context.get("available_history_task_ids", ())) - {task.task_id for task in self.tasks}
        seen: set[str] = set()
        for task in self.tasks:
            if task.task_id in seen:
                raise ValueError("任务 ID 不能重复")
            if len(set(task.depends_on)) != len(task.depends_on):
                raise ValueError("任务依赖不能重复")
            if any(dependency not in seen and dependency not in historical_ids for dependency in task.depends_on):
                raise ValueError("依赖必须引用本轮前置任务或已核验的可用历史任务")
            if any(not criterion.strip() for criterion in task.acceptance_criteria):
                raise ValueError("完成条件不能是空白文本")
            seen.add(task.task_id)
        return self


# ============================================================
# 5. EXECUTE 输入输出
# ============================================================
class ExecuteInput(Contract):
    """编排层选定一个任务，并提供该任务实际依赖的已核验产物。"""

    task: ResearchTask
    # 按直接依赖的 task_id 索引。编排层负责从历史中选取仍适用的记录。
    dependency_results: dict[str, TaskAttempt] = Field(default_factory=dict)
    # 编排层已确认的偏好，按需求维度索引。
    confirmed_preferences: dict[str, JsonValue] = Field(default_factory=dict)
    # 同一请求已有的成功查询，仍需核验，不能直接当作已确认业务事实。
    previous_results: list[dict[str, JsonValue]] = Field(default_factory=list)
    # 请求原文、完整计划和历史等通用资料；只保存到本地快照，模型按需读取。
    context_data: dict[str, JsonValue] = Field(default_factory=dict)


    @model_validator(mode="after")
    def validate_dependency_results(self) -> "ExecuteInput":
        """要求每个直接依赖都有任务 ID 一致且已经核验通过的产物。"""
        if self.dependency_results.keys() != set(self.task.depends_on):
            raise ValueError("依赖产物必须与当前任务的前置任务一一对应")
        for task_id, attempt in self.dependency_results.items():
            if attempt.task_id != task_id:
                raise ValueError(f"依赖产物的任务 ID 与索引不一致：{task_id}")
            if attempt.execution_status not in {"ok", "partial"} or attempt.verification != "passed":
                raise ValueError(f"依赖任务须执行成功并通过核验：{task_id}")
        return self


class ExecuteQuestionRequest(Contract):
    """复核执行结果后提出的用户追问。"""

    field: str = Field(min_length=1, max_length=64, description="待确认的偏好或事实，例如 walking_tolerance 或 hotel_address")
    text: str = Field(min_length=1, max_length=240, description="一条指出具体选择或资料缺口的问题")
    evidence_call_id: str | None = Field(min_length=1, description="关联的工具调用 ID，可引用失败的查询；无关联时为 null")


class ExecuteRoutingDecision(Contract):
    """执行结束后的路由判断，由模型按此结构返回。"""

    decision: Literal["ask_user", "replan"]
    question: ExecuteQuestionRequest | None

    @model_validator(mode="after")
    def validate_question(self) -> "ExecuteRoutingDecision":
        """校验路由决策与追问是否同时出现。"""
        if (self.decision == "ask_user") != (self.question is not None):
            raise ValueError("只有 ask_user 决策必须携带追问")
        return self


class ExecuteQuestionDecision(Contract):
    """模型只输出问题或null，程序据此构造路由，避免互斥字段矛盾。"""

    question: ExecuteQuestionRequest | None


class ExecuteOutput(Contract):
    """一次待核验的执行记录。携带 question 时由编排层转入 ASK_USER。"""

    attempt: TaskAttempt
    question: UserQuestion | None = None

    @model_validator(mode="after")
    def validate_attempt(self) -> "ExecuteOutput":
        """检查核验初始状态、执行错误码与追问的任务关联。"""
        if self.attempt.verification != "pending":
            raise ValueError("EXECUTE 的执行结果必须处于待核验状态")
        if self.attempt.execution_status in {"partial", "failed"} and self.attempt.error_code is None:
            raise ValueError("执行失败必须提供错误码")
        if self.attempt.execution_status == "ok" and self.attempt.error_code is not None:
            raise ValueError("执行成功时不能携带错误码")
        if self.question is not None and self.question.task_id != self.attempt.task_id:
            raise ValueError("EXECUTE 追问必须关联本次任务")
        return self

# ============================================================
# 6. REPLAN 输入输出
# ============================================================
class REPLANINPUT(Contract):
    """REPLAN 的节点输入。
        system_prompt: 调用方提供的核验和路由规则，用作系统消息。
        attempt: EXECUTE 刚产生的本次尝试，尚未通过业务核验。
        remaining_plan: 所有尚未通过核验的任务，包含本次尝试对应的任务。
            当前任务由 attempt.task_id 定位。模型只接收它的验收条件，
            以及各任务的 ID、目标和依赖。
        history: 此前的尝试记录；模型只接收当前任务的执行状态、
            核验结论和错误码，用于判断是否要调整计划。
        candidate_question: EXECUTE 建议提出的问题；None 表示没有候选问题。
            REPLAN 决定是否真正转入 ASK_USER。
        user_request: 有助于核验和判断追问的用户原始需求，无身份字段。
    """
    system_prompt: str = Field(min_length=1)
    attempt: TaskAttempt
    remaining_plan: list[ResearchTask]
    history: list[TaskAttempt]| None = None
    candidate_question: UserQuestion | None = None
    user_request: str = ""
    # 程序给出的请求级停止原因；有值时应完成核验并交付已有成果。
    stop_reason: str | None = None

    @model_validator(mode="after")
    def validate_current_task(self) -> "REPLANINPUT":
        """确保本次待核验尝试可以唯一定位到剩余计划中的任务。"""
        if self.attempt.verification != "pending":
            raise ValueError("REPLAN 输入的本次尝试必须处于待核验状态")
        task_ids = [task.task_id for task in self.remaining_plan]
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("剩余计划中的任务 ID 不能重复")
        if self.attempt.task_id not in task_ids:
            raise ValueError("本次尝试对应的任务必须在剩余计划中")
        if (self.candidate_question is not None
                and self.candidate_question.task_id != self.attempt.task_id):
            raise ValueError("候选问题必须关联本次任务")
        return self

class REPLANOUTPUT(Contract):
    """REPLAN 的核验及路由结果；计划内容的重新生成仍由 PLAN 负责。

        attempt: 已完成业务核验的本次尝试；编排层将其写入历史记录。
        next_action: 下一节点，分别为继续执行、交给 PLAN 调整、
            询问用户或汇总结果。
        remaining_plan: 核验通过时移除当前任务后的剩余计划；
            需要调整时交给 PLAN 处理。
        requirements: 转入 PLAN 时传递问题、判断依据和调整范围；
            其他去向为 None。
        question: 转入 ASK_USER 时真正要向用户展示的问题；
            其他去向为 None。
    """

    attempt: TaskAttempt
    next_action: Literal["execute", "plan", "ask_user", "compose"]
    remaining_plan: list[ResearchTask]
    requirements: Replan_requirements | None = None
    question: UserQuestion | None = None

    @model_validator(mode="after")
    def validate_route(self) -> "REPLANOUTPUT":
        """确保核验已结束，且仅携带下一节点所需的附加数据。"""
        if self.attempt.verification == "pending":
            raise ValueError("REPLAN 输出的本次尝试必须已完成核验")
        if self.next_action == "execute" and not self.remaining_plan:
            raise ValueError("execute 决策必须有核验更新后的待执行任务")
        if (self.next_action == "ask_user") != (self.question is not None):
            raise ValueError("只有 ask_user 决策必须携带追问")
        if (self.next_action == "plan") != (self.requirements is not None):
            raise ValueError("只有 plan 决策必须携带重规划反馈")
        return self


class EvidenceReadRequest(Contract):
    """按原始 JSON 路径读取已有证据；offset/limit 的单位是完整字段组。"""

    source_call_id: str = Field(min_length=1)
    path: list[StrictStr | StrictInt] = Field(default_factory=list, max_length=64)
    offset: int = Field(default=0, ge=0, strict=True)
    limit: int = Field(default=4, ge=1, le=20, strict=True)


class ReplanModelDecision(Contract):
    """模型只选择程序生成的证据ID；业务层负责还原事实和更新原始尝试。"""

    verification: Literal["passed", "rejected"]
    feedback: str = Field(min_length=1)
    verified_evidence_ids: list[str] = Field(default_factory=list)
    next_action: Literal["execute", "plan", "ask_user", "compose"]
    requirements: Replan_requirements | None = None
    evidence_requests: list[EvidenceReadRequest] = Field(default_factory=list, max_length=4,
        description="按source_call_id、原始path及字段组offset/limit分页回读；为空才执行最终路由")


# ============================================================
# 7. COMPOSE 输入输出
# ============================================================
class ComposeInput(Contract):
    """汇总节点读取原始需求、已确认信息和任务记录；模型只接收已核验资料。"""

    system_prompt: str = Field(min_length=1)
    request: CityRequest
    original_plan: list[ResearchTask] = Field(default_factory=list)
    remaining_plan: list[ResearchTask] = Field(default_factory=list)
    history: list[TaskAttempt] = Field(default_factory=list)
    confirmed_preferences: dict[str, JsonValue] = Field(default_factory=dict)


class ComposeOutput(Contract):
    """最终交付；unverified_items仅承载阻碍用户目标完成的必要缺口。

    非阻塞性的能力限制、估算口径或可选信息未知可在正文说明，不自动降为partial。
    """

    status: Literal["completed", "partial", "failed"]
    text: str = Field(min_length=1)
    unverified_items: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_status(self) -> "ComposeOutput":
        """部分交付须说明必要缺口，完整交付不得声称仍有阻塞项。"""
        if self.status == "completed" and self.unverified_items:
            raise ValueError("completed 不能含未核实事项")
        if self.status == "partial" and not self.unverified_items:
            raise ValueError("partial 必须列出未核实事项")
        if any(not item.strip() for item in self.unverified_items):
            raise ValueError("未核实事项不能是空白文本")
        return self

# ============================================================
# 8. 程序执行状态：不应默认把全部字段发送给模型
# 以下更新规则是候选方案，尚需执行流程兑现。
# ============================================================
class CityState(Contract):
    """执行器拥有的状态，节点读取后返回更新，由执行器负责合并。

    original_plan 保存首份计划；重规划更新 remaining_plan，不覆盖原件。
    history 追加尝试记录；任务通过核验后才能移出 remaining_plan。
    pending_question 与 waiting_user 应同时建立、同时清除。
    final_output 仅在结束时写入；这些更新规则需要执行代码兑现。
    可由 LangGraph 适配层读取、更新，不在此绑定框架基类。
    """

    # 程序持有的本轮业务请求，包含身份与旅程信息；不应整对象默认发给模型。
    request: CityRequest
    # 首次接受的资料计划快照；约定后续调整不覆盖，需执行代码保证。
    original_plan: list[ResearchTask] = Field(default_factory=list)
    # 仍需完成的资料任务；约定核验通过后才移除，调整时由 PLAN 更新。
    remaining_plan: list[ResearchTask] = Field(default_factory=list)
    # 完整任务尝试记录，包含失败及未核验记录；供追踪、重试计数和反馈组装。
    history: list[TaskAttempt] = Field(default_factory=list)
    # PLAN 写入的分支决策；条件边从图状态读取，不直接读取节点返回对象。
    plan_decision: Literal["ready", "needs_input", "compose"] | None = None
    # EXECUTE 刚完成、尚待 REPLAN 核验的尝试及其候选追问。
    current_attempt: TaskAttempt | None = None
    candidate_question: UserQuestion | None = None
    # REPLAN 交给 PLAN 的调整依据及下一步路由。
    requirements: Replan_requirements = Field(default_factory=Replan_requirements)
    next_action: Literal["execute", "plan", "ask_user", "compose"] | None = None
    # ASK_USER 已确认的信息；图适配层按节点所需选择性传递。
    confirmed_preferences: dict[str, JsonValue] = Field(default_factory=dict)
    # 随图检查点保存，恢复时每个已回答问题只计一次。
    answered_questions: list[UserQuestion] = Field(default_factory=list)
    # 当前待回答的问题；无待答时为 None，尚无恢复位置字段。
    pending_question: UserQuestion | None = None
    # 本次执行的生命周期状态；与待答问题及最终结果的一致性尚需执行代码保证。
    status: Literal["running", "waiting_user", "completed", "partial", "failed"] = "running"
    # 结束时生成的交付文本；尚未生成时为 None，不保存整个 CityResult。
    final_output: str | None = None
    # 不依赖模型生成的完成与缺口清单，旧checkpoint缺少时保持兼容。
    completion_report: dict[str, JsonValue] = Field(default_factory=dict)
    # 请求级预算快照与停止原因，兼容旧 checkpoint 的缺省字段。
    execution_stats: dict[str, JsonValue] = Field(default_factory=dict)
    stop_reason: str | None = None
