"""Load local configuration before importing components that read the environment."""


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv()
    from agent_practice.feishu.bot import main as run_bot
    run_bot()
