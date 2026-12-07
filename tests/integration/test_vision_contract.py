"""The analyze response BODY will trust later is the shared schema, with no reaction yet."""

from shared.schemas import Observation, VisionAnalyzeResponse


def test_success_payload_shape() -> None:
    body = VisionAnalyzeResponse(
        success=True,
        observation=Observation(
            description="A person is sitting nearby.",
            objects=["person", "chair"],
            scene="indoor",
        ),
        processing_time_ms=1200,
    )
    dumped = body.model_dump()
    assert set(dumped) == {"success", "observation", "processing_time_ms", "error"}
    assert dumped["observation"]["objects"] == ["person", "chair"]
    assert dumped["error"] is None
    assert "reaction" not in dumped
