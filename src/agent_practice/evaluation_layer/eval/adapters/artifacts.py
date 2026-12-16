"""保存脱敏评估JSON，保留原子替换及Windows短暂文件占用恢复。

依赖：标准库与现有JSON脱敏函数。产出：完整JSON文件；失败时旧文件仍可读取。
下游：运行检查点和分阶段评分存档，不调用任何模型或网络。
"""

import json
from pathlib import Path
from time import sleep

from .tracing import json_value


def save_json(path, value, *, secrets=()):
    """先关闭临时文件再原子替换；遇到短暂PermissionError有限退避，持续失败仍抛出。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(json_value(value, secrets), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    for attempt in range(6):
        try:
            temporary.replace(target)
            return
        except PermissionError:
            if attempt == 5:
                raise
            sleep(0.02 * 2 ** attempt)
