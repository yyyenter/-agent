"""向用户提出已选定的问题，并在图恢复后关联回答。"""

from langgraph.types import interrupt
from pydantic import Field

from .PLAN_contrast import Contract, UserQuestion


class AskUserInput(Contract):
    """PLAN 或 REPLAN 已决定向用户提出的问题。"""

    question: UserQuestion


class UserAnswer(Contract):
    """调用方用 Command(resume=...) 送回的回答。"""

    question_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class AskUserOutput(Contract):
    """恢复后的节点结果；保留原问题以便后续节点理解回答。"""

    question: UserQuestion
    answer: UserAnswer


def ask_user_node(inputs: AskUserInput) -> AskUserOutput:
    """暂停图并展示问题；恢复时只接受与当前问题匹配的回答。"""

    question = inputs.question
    answer = interrupt(question.model_dump(mode="json"), response_schema=UserAnswer)
    if answer.question_id != question.question_id:
        raise ValueError("回答的 question_id 与待答问题不一致")
    return AskUserOutput(question=question, answer=answer)
