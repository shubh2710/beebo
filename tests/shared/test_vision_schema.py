import pytest
from pydantic import ValidationError

from shared.schemas import Expression, Observation, Reaction, VisionAnalyzeResponse

_OBSERVATION = Observation(description="a desk", objects=[], scene="indoor")
_REACTION = Reaction(expression=Expression.NEUTRAL, reason="All calm.")


def test_observation_strips_text() -> None:
    observation = Observation(description="  a desk  ", objects=[" cup "], scene=" indoor ")
    assert observation.description == "a desk"
    assert observation.objects == ["cup"]
    assert observation.scene == "indoor"


def test_blank_description_rejected() -> None:
    with pytest.raises(ValidationError):
        Observation(description="   ", objects=[], scene="indoor")


def test_success_requires_observation() -> None:
    with pytest.raises(ValidationError):
        VisionAnalyzeResponse(success=True, processing_time_ms=0)


def test_success_requires_reaction() -> None:
    with pytest.raises(ValidationError):
        VisionAnalyzeResponse(success=True, observation=_OBSERVATION, processing_time_ms=0)


def test_failure_cannot_include_reaction() -> None:
    with pytest.raises(ValidationError):
        VisionAnalyzeResponse(
            success=False, reaction=_REACTION, processing_time_ms=0, error="no"
        )


def test_unknown_expression_rejected() -> None:
    with pytest.raises(ValidationError):
        Reaction.model_validate({"expression": "angry", "reason": "x"})


def test_failure_requires_error() -> None:
    with pytest.raises(ValidationError):
        VisionAnalyzeResponse(success=False, processing_time_ms=10)


def test_negative_time_rejected() -> None:
    with pytest.raises(ValidationError):
        VisionAnalyzeResponse(success=False, processing_time_ms=-1, error="no")
