"""被测对象适配器入口，不在导入阶段连接模型或初始化 DeepEval。

依赖：tracing 与 travelbench；产出：单条 case 加载、执行与评估的公开函数。
下游：显式评估脚本。不保留未实现的节点／应用适配占位文件。
"""

from .travelbench import evaluate_case, load_requirement_case, run_case

__all__ = ["evaluate_case", "load_requirement_case", "run_case"]
