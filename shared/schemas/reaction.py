"""How BEEBO reacts to what it sees. BRAIN decides it; BODY shows it on the eyes."""

from enum import StrEnum

from pydantic import BaseModel, Field


class Expression(StrEnum):
    NEUTRAL = "neutral"
    HAPPY = "happy"
    CURIOUS = "curious"
    SURPRISED = "surprised"
    SLEEPY = "sleepy"
    SAD = "sad"


class Reaction(BaseModel):
    """One expression plus a short human-readable reason (for logs and debugging)."""

    expression: Expression
    reason: str = Field(min_length=1, max_length=120)
