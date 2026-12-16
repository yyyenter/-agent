"""旅游业务表定义。LangGraph 的 checkpoint 表由持久化组件管理。"""
from uuid import uuid4

from sqlalchemy import (
    CHAR, CheckConstraint, Column, DateTime, ForeignKey, ForeignKeyConstraint,
    Index, Integer, MetaData, String, Table, Text, UniqueConstraint, func, text,
)

metadata_obj = MetaData()

# MySQL 8.4，标识符按大小写区分。时间列统一记录 UTC。
_table_options = {
    "mysql_engine": "InnoDB",
    "mysql_charset": "utf8mb4",
    "mysql_collate": "utf8mb4_0900_bin",
}

users = Table(
    "users",
    metadata_obj,
    Column("user_id", String(128), primary_key=True),
    Column("created_at", DateTime, nullable=False, server_default=text("(UTC_TIMESTAMP())")),
    # 用户发来消息时由应用显式刷新。
    Column("last_active_at", DateTime, nullable=False, server_default=text("(UTC_TIMESTAMP())")),
    comment="用户信息表",
    **_table_options,
)

trip_table = Table(
    "trip_info",
    metadata_obj,
    Column("trip_id", CHAR(32), primary_key=True, default=lambda: uuid4().hex),
    Column("user_id", String(128), ForeignKey("users.user_id"), nullable=False),
    # 追问恢复需要定位原图线程和问题，图快照由 checkpointer 保存。
    Column("thread_id", CHAR(32)),
    Column("pending_question_id", String(128)),
    CheckConstraint("pending_question_id IS NULL OR thread_id IS NOT NULL",
                    name="ck_trip_pending_thread"),
    Column("status", String(20), nullable=False, server_default="planning"),
    Column("created_at", DateTime, nullable=False, server_default=text("(UTC_TIMESTAMP())")),
    Column("updated_at", DateTime, nullable=False, server_default=text("(UTC_TIMESTAMP())"),
           onupdate=func.utc_timestamp()),
    CheckConstraint(
        "status IN ('planning', 'waiting_user', 'completed', 'cancelled')",
        name="ck_trip_info_status",
    ),
    # 供活动行程按用户和行程联合引用，确保归属正确。
    UniqueConstraint("user_id", "trip_id", name="uq_trip_info_user_trip"),
    comment="行程信息表",
    **_table_options,
)

active_trips = Table(
    "active_trips",
    metadata_obj,
    Column("user_id", String(128), primary_key=True),
    Column("trip_id", CHAR(32), nullable=False),
    Column("updated_at", DateTime, nullable=False, server_default=text("(UTC_TIMESTAMP())"),
           onupdate=func.utc_timestamp()),
    ForeignKeyConstraint(
        ["user_id", "trip_id"],
        ["trip_info.user_id", "trip_info.trip_id"],
        name="fk_active_trips_user_trip",
    ),
    comment="用户活跃行程表",
    **_table_options,
)

# 一条飞书入站消息对应一次处理请求，重试时复用同一条记录。
requests = Table(
    "requests",
    metadata_obj,
    Column("request_id", CHAR(32), primary_key=True, default=lambda: uuid4().hex),
    Column("message_id", String(128), nullable=False, unique=True, comment="飞书入站消息 ID"),
    Column("trip_id", CHAR(32), ForeignKey("trip_info.trip_id"), nullable=False),
    Column("status", String(20), nullable=False, server_default="queued"),
    Column("retry_count", Integer, nullable=False, server_default="0"),
    Column("created_at", DateTime, nullable=False, server_default=text("(UTC_TIMESTAMP())")),
    Column("updated_at", DateTime, nullable=False, server_default=text("(UTC_TIMESTAMP())"),
           onupdate=func.utc_timestamp()),
    CheckConstraint("status IN ('queued', 'running', 'completed', 'failed')",
                    name="ck_requests_status"),
    CheckConstraint("retry_count >= 0", name="ck_requests_retry_count"),
    UniqueConstraint("trip_id", "request_id", name="uq_requests_trip_request"),
    comment="行程请求及执行状态",
    **_table_options,
)

messages = Table(
    "messages",
    metadata_obj,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("trip_id", CHAR(32), nullable=False),
    Column("request_id", CHAR(32), nullable=False),
    Column("role", String(16), nullable=False),
    Column("content", Text, nullable=False),
    Column("created_at", DateTime, nullable=False, server_default=text("(UTC_TIMESTAMP())")),
    CheckConstraint("role IN ('user', 'assistant')", name="ck_messages_role"),
    ForeignKeyConstraint(
        ["trip_id", "request_id"], ["requests.trip_id", "requests.request_id"],
        name="fk_messages_trip_request",
    ),
    Index("ix_messages_trip_id_id", "trip_id", "id"),
    comment="行程对话记录",
    **_table_options,
)
