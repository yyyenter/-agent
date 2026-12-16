from os import getenv
from sqlalchemy import Engine, create_engine, text


DB_URI = getenv("DATABASE_URL", "")

def build_engine(db_url = DB_URI) -> Engine:
    """根据配置创建 SQLAlchemy Engine。"""
    if not db_url:
        raise ValueError("请通过环境变量 DATABASE_URL 配置数据库连接")
    return create_engine(
        db_url,
        echo=True,
        future=True,
        pool_pre_ping=True,
        pool_recycle=3600,
    )


if __name__ == "__main__":
    engine = build_engine()
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
        conn.commit()
