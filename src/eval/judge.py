"""LLM-as-judge for handbook answers: correctness vs. the reference, and groundedness vs. the
excerpts the agent actually saw. Uses a DIFFERENT model from the agent by default, so the
agent isn't grading its own work."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

JUDGE_PROMPT = """You are a strict evaluator of an HR knowledge assistant.

You get: a question, a reference answer written by a human from the source documents, the
excerpts the assistant retrieved, and the assistant's answer.

Judge two things independently:

1. correctness: does the assistant's answer agree with the reference answer?
   - "correct": contains the reference's key facts and nothing that contradicts it
   - "partial": some key facts right, but important ones missing or vague
   - "incorrect": wrong, contradicts the reference, or misses the point
   Extra correct detail is fine. If the reference says the answer is not available, the
   assistant is "correct" only if it says it could not find the answer.

2. grounded: is EVERY factual claim in the assistant's answer supported by the excerpts?
   List each claim that the excerpts do not support (invented names, numbers, policies,
   or wording that changes the meaning). Citation markers like [3] are not claims."""

SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


class Verdict(BaseModel):
    correctness: Literal["correct", "partial", "incorrect"]
    grounded: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    reasoning: str = Field(description="one or two sentences")


def judge_answer(llm, question: str, reference: str, excerpts: str, answer: str) -> Verdict:
    user = (f"Question: {question}\n\nReference answer: {reference}\n\n"
            f"Retrieved excerpts:\n{excerpts or '(none)'}\n\nAssistant answer:\n{answer}")
    return llm.structured(JUDGE_PROMPT, user, Verdict)
