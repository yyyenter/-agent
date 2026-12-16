# TravelBench 原始数据快照

用途：保存需求评估集的可复现输入来源。依赖：[TravelBench 官方仓库](https://github.com/small-xiangcheng/TravelBench/tree/main/datas)。产出：`single_turn.jsonl`、`multi_turn.jsonl`、`unsolve.jsonl` 三份原始文件。下游：`evals/build_travelbench_requirements.py`；Agent 和评分模型不直接读取本目录。

| 文件 | 条数 | Git blob SHA |
| --- | ---: | --- |
| `single_turn.jsonl` | 500 | `325820d57348f2042bf0df857c09168a276698d0` |
| `multi_turn.jsonl` | 500 | `eb152d0b3dedc43efdea03a6375446ee065527e5` |
| `unsolve.jsonl` | 100 | `b7e784ac95e9c491257d21d1945d5a3874d69c6e` |

以上 SHA 已与官方 GitHub 文件响应核对。原始数据遵循官方仓库说明的 CC BY-NC 4.0 许可。此目录是**样本来源快照**，不是工具结果沙箱，也不是 Agent 可见 context 的直接接口；后者由构建脚本抽取到 `evals/fixtures/travelbench_context/`。
