"""用户仓储。调用方负责连接和事务的生命周期。"""

from sqlalchemy import Connection, RowMapping, func, insert, select, update

from ..trip_data import users


class UserRepository:
    def __init__(self, conn: Connection) -> None:
        self.conn = conn

    def get_by_id(self, user_id: str) -> RowMapping | None:
        """按用户 ID 查询，用户不存在时返回 None。"""
        stmt = select(users).where(users.c.user_id == user_id)
        return self.conn.execute(stmt).mappings().one_or_none()

    def create(self, user_id: str) -> RowMapping:
        """创建用户并读回数据库生成的时间。重复 ID 将触发主键冲突。"""
        self.conn.execute(insert(users).values(user_id=user_id))
        stmt = select(users).where(users.c.user_id == user_id)
        return self.conn.execute(stmt).mappings().one()

    def update_last_active(self, user_id: str) -> bool:
        """刷新 UTC 活跃时间，返回是否匹配到用户。"""
        stmt = (
            update(users)
            .where(users.c.user_id == user_id)
            .values(last_active_at=func.utc_timestamp())
        )
        return self.conn.execute(stmt).rowcount == 1
