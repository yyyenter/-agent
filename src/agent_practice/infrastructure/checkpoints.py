from langgraph.checkpoint.mysql.aio import AIOMySQLSaver
from contextlib import asynccontextmanager
import asyncio
from agent_practice.infrastructure.database import DB_URI

async def checkpointer_init(db_URI=DB_URI):
    async with AIOMySQLSaver.from_conn_string(db_URI) as checkpointer:
        await checkpointer.setup()

@asynccontextmanager
async def get_resource(db_URI=DB_URI):
    print("连接数据库checkpointer")
    async with AIOMySQLSaver.from_conn_string(db_URI) as checkpointer:
        yield checkpointer

async def main(db_URI=DB_URI):
    try:
        await checkpointer_init(db_URI)
        async with get_resource(db_URI) as resource:
            print("Successfully connected to the checkpointer.")
    except Exception as e:
        print(f"Error during checkpointer setup: {e}")
        raise

if __name__ == "__main__":
    asyncio.run(main())
