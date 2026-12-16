"""离线核验裁判模型与 Agent 凭据隔离，不连接任何提供方。

依赖：pytest、显式配置映射。产出：默认模型、配置优先级与缺凭据检查结果。
下游：防止评估入口误用千问模型或把千问密钥发往智谱。
"""

import pytest

from agent_practice.evaluation_layer.eval.model_config import evaluation_model_settings


def test_evaluation_uses_own_provider_defaults():
    """只配置评估密钥时选择智谱免费模型，不读取 Agent 的千问配置。"""
    settings = {"EVAL_API_KEY": "offline-eval", "GLM_API_KEY": "offline-agent",
                "GLM_MODEL_NAME": "qwen-offline", "GLM_API_BASE": "https://agent.invalid/v1"}
    assert evaluation_model_settings(settings, {}) == {
        "api_key": "offline-eval", "model": "glm-4.7-flash",
        "base_url": "https://open.bigmodel.cn/api/paas/v4/"}


def test_missing_evaluation_key_never_reuses_agent_key():
    """未提供智谱密钥时停止，防止把被测 Agent 的密钥发送给另一供应商。"""
    with pytest.raises(ValueError, match="EVAL_API_KEY"):
        evaluation_model_settings({"GLM_API_KEY": "offline-agent"}, {})


def test_environment_overrides_only_evaluation_settings():
    """进程中显式评估配置优先于文件值，两份输入映射均保持原样。"""
    settings = {"EVAL_API_KEY": "file-key", "EVAL_MODEL_NAME": "file-model"}
    env = {"EVAL_API_KEY": "process-key", "EVAL_MODEL_NAME": "process-model",
           "EVAL_API_BASE": "https://eval.invalid/v1"}
    assert evaluation_model_settings(settings, env) == {
        "api_key": "process-key", "model": "process-model", "base_url": "https://eval.invalid/v1"}
    assert settings["EVAL_API_KEY"] == "file-key" and env["EVAL_API_KEY"] == "process-key"
