"""API tests for POST /api/v1/chat (with and without image, plus memory)."""

from fastapi.testclient import TestClient

from brain.api.vision import get_vision_client
from brain.main import create_app
from brain.personality.memory import ChatExchange
from brain.vision.client import ChatModelOutput
from shared.schemas.chat import ChatResponse
from shared.schemas.vision import Observation

_JPEG = b"\xff\xd8\xff\xd9"


class StubChatVision:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, bytes | None]] = []

    async def analyze(self, image_bytes: bytes) -> Observation:
        return Observation(description="A desk.", objects=["desk"], scene="indoor")

    async def chat(
        self, user_text: str, memory_context: str, image_bytes: bytes | None = None
    ) -> ChatModelOutput:
        self.calls.append((user_text, memory_context, image_bytes))
        return ChatModelOutput(
            reply="नमस्ते! मुझे एक प्यारा कप दिख रहा है।",
            description="A cute cup on a desk." if image_bytes else "",
            objects=["cup"] if image_bytes else [],
            scene="indoor",
        )

    async def summarize(self, existing_summary: str, dropped: list[ChatExchange]) -> str:
        return "Compact summary."


def test_chat_with_image_returns_reply_and_updates_memory() -> None:
    stub = StubChatVision()
    app = create_app()
    app.dependency_overrides[get_vision_client] = lambda: stub

    with TestClient(app) as client:
        r1 = client.post(
            "/api/v1/chat",
            data={"text": "बीबो यह क्या है?"},
            files={"image": ("frame.jpg", _JPEG, "image/jpeg")},
        )
        r2 = client.post("/api/v1/chat", data={"text": "aur batao"})

    assert r1.status_code == 200
    body1 = ChatResponse.model_validate(r1.json())
    assert body1.success is True
    assert body1.reply is not None and "कप" in body1.reply
    assert body1.observation is not None and body1.observation.objects == ["cup"]
    assert r2.status_code == 200
    # Second call receives the first turn + image explanation in memory_context.
    assert "A cute cup on a desk." in stub.calls[1][1]
