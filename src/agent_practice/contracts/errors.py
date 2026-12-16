"""模型适配器向应用层暴露的稳定错误，不包含提供方响应正文。"""


class ModelQuotaExceededError(RuntimeError):
    """模型服务额度已耗尽，需要调整配置或处理额度后才能继续。"""
