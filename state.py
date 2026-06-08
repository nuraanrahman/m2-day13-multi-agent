import operator
from typing import Annotated, TypedDict


class MultiAgentState(TypedDict):
    question: str
    agents_to_call: list[str]       # set by supervisor
    tech_answer: str                # set by tech_agent
    domain_answer: str              # set by domain_agent
    final_answer: str               # set by synthesizer
    agents_used: Annotated[list[str], operator.add]  # merged from parallel branches
