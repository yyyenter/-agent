# 城市旅游规划 Agent

基于 `agent_practice` 的独立工程，使用 LangGraph 编排城市规划、通过高德和 Tavily MCP 查询资料，并以飞书机器人接收用户请求。本版本替换仓库原主项目，旧实现保留在 Git 提交历史中。

## 当前能力与边界

- 城市图包含 PLAN、EXECUTOR、REPLAN、ASK_USER、COMPOSE 五个节点，支持追问、执行预算、证据传递及部分结果输出。
- 飞书接入支持用户主动选择“规划”或“推荐”。**推荐模式目前仅有入口，业务尚未接入**。
- 业务结果区分 `waiting_user`、`completed`、`partial`、`failed`；工具返回成功不等于整个需求完成。
- 有离线回归、轨迹采集和评估脚本；离线测试通过不代表真实模型的规划质量或完整业务验收通过。
- **当前城市图使用内存 checkpoint**，追问索引和用户模式也保存在进程内；重启不能恢复。MySQL 表和 checkpoint 文件属于开发中的独立模块，尚未接入城市主图。
- `work/storage.py`、`work/graph.py` 以及应用服务的 `new_trip()` 仍含学习用 TODO，不属于已完成能力。

## 安装与运行

需要 Python 3.10–3.13、[uv](https://docs.astral.sh/uv/)、飞书应用及模型和 MCP 服务凭据。

```powershell
uv sync
Copy-Item .env.example .env
# 编辑 .env，填入 FEISHU_APP_ID、FEISHU_APP_SECRET、
# GLM_API_KEY、GLM_MODEL_NAME、GLM_API_BASE、AMAP_MAPS_API_KEY、TAVILY_API_KEY。
uv run agent-practice-feishu
```

也可运行 `uv run python -m agent_practice`。入口先读取本机 `.env`，然后加载业务模块；真实请求可能产生服务费用。不要提交 `.env`。

飞书应用需开启机器人能力、长连接事件订阅并订阅 `im.message.receive_v1`；按飞书要求配置消息接收及发送权限，发布应用后验证。

发送 `规划` 选择城市模式，再发送具体需求，例如“北京明天玩一天，从北京站出发”。收到追问后直接补充信息。发送 `推荐` 可以切换到推荐入口，但目前只会提示业务尚未接入。此版不沿用旧主项目的“城市 北京…”命令契约，也不宣称支持同用户 FIFO 或消息去重。

## 离线回归

```powershell
uv sync --group dev
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
$env:DEEPEVAL_DISABLE_DOTENV = "1"
$env:DEEPEVAL_TELEMETRY_OPT_OUT = "1"
uv run pytest -q
```

默认收集飞书和评估层回归测试；评估测试使用固定模型响应及模拟工具。不要把回归数量当作 Agent 成绩。真实评估入口位于 `src/agent_practice/runtime/`，只在显式执行时读取配置并调用服务；请先看各脚本 `--help`。

本次提升的回归结果为 **355 通过、2 项原有失败**，详情及完整复现命令见 [VERIFICATION.md](VERIFICATION.md)。

```powershell
uv run python -m agent_practice.runtime.run_live_evaluation --help
```

评估数据构建器在 `evaluation_layer/evals/`；仓库保留三份离线回归依赖的固定需求样例，其余生成的 datasets 和评估结果不入库。引用数据的来源和许可保存在 fixtures 及 `policies/TRAVELBENCH_LICENSE.txt`，使用前应阅读许可和适配规则。

## 可选 MySQL 开发模块

```powershell
uv sync --extra mysql
```

通过进程环境设置 `DATABASE_URL`，例如 `mysql+pymysql://用户:密码@127.0.0.1:3307/agent_practice`。数据库模块不自动读取 `.env`；密码中的特殊字符需要 URL 编码。开发 Compose 位于 `src/agent_practice/docker/compose.yaml`，要求显式设置 `MYSQL_ROOT_PASSWORD` 和 `MYSQL_PASSWORD`，数据目录不入库。

Alembic 配置位于 `src/agent_practice/alembic.ini`。迁移和 checkpoint 初始化会修改数据库，必须在确认目标库后单独执行；启动机器人不会自动完成这些步骤。checkpoint 模块的 MySQL 连接串适配仍需单独验证，不能据此宣称持久化已经可用。

## 目录与调用链

```text
飞书事件 → feishu/bot.py → sevices/service.py → work/PLAN_API/city_port.py
        → PLAN → EXECUTOR → REPLAN → COMPOSE → 应用回复
             ↘ ASK_USER → PLAN

src/agent_practice/
  contracts/          应用请求、回复和错误契约
  feishu/             飞书长连接、事件适配及离线测试
  sevices/            应用服务（保留原目录名）
  work/PLAN_API/      城市业务状态、图节点与路由
  work/tools/         MCP 调用、本地上下文及路线工具
  work/prompts/       节点提示词和能力边界
  infrastructure/    MySQL 表、连接和 checkpoint 开发模块
  alembic/            数据库迁移源码
  evaluation_layer/  评估适配器、判据、样例及回归测试
  runtime/            可复用评估脚本；运行产物忽略
```

本次提升保留业务源码和相关测试，不携带旧主项目、机器配置、账号凭据、数据库文件、历史评估输出、学习归档 ZIP 和索引缓存。迁移记录见 [MIGRATION.md](MIGRATION.md)。
