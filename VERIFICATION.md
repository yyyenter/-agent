# 本次提升验证

在独立发布副本中创建新虚拟环境，按锁文件安装依赖；未使用原项目虚拟环境执行最终回归。

| 检查 | 结果 |
| --- | --- |
| `uv sync --locked --group dev --extra mysql` | 成功 |
| `uv build --wheel` | 成功 |
| wheel 内入口、提示词、评估脚本检查 | 通过 |
| 启动先加载环境、再调用机器人入口 | 通过（模拟入口，未连接飞书） |
| Python 源码语法检查 | 通过 |
| 发布内容凭据检查 | 未发现当前本机配置的密钥、常见密钥格式或带凭据的工具 URL |
| 最终完整离线回归 | **355 passed，2 failed；另有 23 subtests passed** |

回归环境：Windows、Python 3.12.4，使用本仓库锁文件。其他声明支持的 Python 版本尚未逐一验证。本次未运行真实飞书收发、模型/MCP 查询或数据库迁移。

## 已知原有失败

以下两个测试在原练习目录和发布副本中均复现失败，迁移保留其原断言：

- `feishu/test_bot.py::EchoAcceptanceTests::test_text_event_reaches_original_chat_with_exact_echo`
- `feishu/test_bot.py::EchoAcceptanceTests::test_text_event_runs_through_mocked_auth_and_send_http`

它们仍要求未选模式时“原样回显”，而当前应用服务回复“请选择规划模式或推荐模式”。这次提升不改变业务行为，也不修改测试期望来制造通过结果。测试集目前不全绿，尚需单独更新已失配的旧验收契约。

初次干净副本回归另有两项缺数据失败，已通过保留三份固定需求样例解决；最终回归只剩上述两项原有失败。

## 回归命令

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
$env:DEEPEVAL_DISABLE_DOTENV = "1"
$env:DEEPEVAL_TELEMETRY_OPT_OUT = "1"
$env:DEEPEVAL_DISABLE_LEGACY_KEYFILE = "1"
$env:DEEPEVAL_FILE_SYSTEM = "READ_ONLY"
$env:CONFIDENT_TRACE_FLUSH = "0"
uv run pytest -q -p no:cacheprovider --tb=short
```

禁用自动插件加载用于隔离本机额外 pytest 插件；测试仍完整收集并执行，没有跳过或排除上述失败用例。
