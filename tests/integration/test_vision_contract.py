"""The analyze response BODY trusts is the shared schema, including the reaction."""

from shared.schemas import Expression, Observation, Reaction, VisionAnalyzeResponse


def test_success_payload_shape() -> None:
    body = VisionAnalyzeResponse(
        success=True,
        observation=Observation(
            description="A person is sitting nearby.",
            objects=["person", "chair"],
            scene="indoor",
        ),
        reaction=Reaction(expression=Expression.HAPPY, reason="A person is here."),
        processing_time_ms=1200,
    )
    dumped = body.model_dump(mode="json")
    assert set(dumped) == {"success", "observation", "reaction", "processing_time_ms", "error"}
    assert dumped["observation"]["objects"] == ["person", "chair"]
    assert dumped["reaction"] == {"expression": "happy", "reason": "A person is here."}
    assert dumped["error"] is None
