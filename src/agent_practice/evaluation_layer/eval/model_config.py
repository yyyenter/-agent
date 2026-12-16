"""提供裁判及后续用户模拟器共用的模型配置，与被测 Agent 的模型分离。

依赖：调用方显式传入的配置映射。产出：OpenAI 兼容客户端参数与模型名。
下游：评估运行入口、未来的用户模拟器；不读取文件、不创建客户端、不请求模型。
"""


def evaluation_model_settings(settings, environ):
    """优先使用进程配置，默认使用智谱免费模型；不借用 Agent 的千问密钥。"""
    def value(name, default=""):
        """从显式映射取配置，空白值视为未配置。"""
        return str(environ.get(name) or settings.get(name) or default).strip()

    api_key = value("EVAL_API_KEY")
    if not api_key:
        raise ValueError("缺少 EVAL_API_KEY，请在本地配置智谱 API 密钥；不会回退到 Agent 的密钥")
    return {"api_key": api_key,
            "base_url": value("EVAL_API_BASE", "https://open.bigmodel.cn/api/paas/v4/"),
            "model": value("EVAL_MODEL_NAME", "glm-4.7-flash")}
