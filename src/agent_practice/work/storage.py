"""02 SQLite：完整会话 JSON，逐操作连接；路径由调用者提供。"""
from pathlib import Path


class TripRepository:
    """阶段 02 的 SQLite 会话仓库接口。"""

    def __init__(self, path):
        """记录会话数据库路径，由保存操作创建目录和表。"""
        self.path = Path(path)

    def save_many(self, records: list[tuple[str, dict]]) -> None:
        """原子 upsert；任一 user_id 非空字符串验证失败则整批不写入。

        建表 sessions(user_id TEXT PRIMARY KEY, state_json TEXT NOT NULL)。
        SQL 参数化；建立父目录；事务结束后连接关闭。无需连接池。
        """
        raise NotImplementedError("02：实现 save_many")

    def save(self, user_id: str, state: dict) -> None:
        """通过批量接口保存一条会话，复用同一套事务规则。"""
        self.save_many([(user_id, state)])

    def get(self, user_id: str) -> dict | None:
        """查不到返回 None；返回新的反序列化对象。"""
        raise NotImplementedError("02：实现 get")
