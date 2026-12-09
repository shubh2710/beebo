"""API tests for POST /api/v1/chat (with and without image, plus memory)."""

from fastapi.testclient import TestClient

from brain.api.vision import get_vision_client
from brain.main import create_app
from brain.personality.memory import ChatExchange
from brain.skills.loader import SkillSet
from brain.vision.client import ChatModelOutput, TurnResult
from shared.constants import ACTION_CAPTURE_IMAGE
from shared.schemas.chat import ChatResponse
from shared.schemas.vision import Observation

_JPEG = b"\xff\xd8\xff\xd9"


class StubChatVision:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, bytes | None]] = []
        self.turn_calls: list[tuple[str, bool]] = []
        self.memory_seen: list[str] = []

    async def analyze(self, image_bytes: bytes) -> Observation:
        return Observation(description="A desk.", objects=["desk"], scene="indoor")

    async def chat(
        self,
        user_text: str,
        memory_context: str,
        image_bytes: bytes | None = None,
        capabilities: str = "",
    ) -> ChatModelOutput:
        self.calls.append((user_text, memory_context, image_bytes))
        return ChatModelOutput(
            reply="नमस्ते! मुझे एक प्यारा कप दिख रहा है।",
            description="A cute cup on a desk." if image_bytes else "",
            objects=["cup"] if image_bytes else [],
            scene="indoor",
        )

    async def chat_turn(
        self,
        user_text: str,
        memory_context: str,
        skills: SkillSet,
        can_capture: bool,
        can_run_command: bool = False,
        tool_result: str | None = None,
    ) -> TurnResult:
        self.turn_calls.append((user_text, can_capture))
        self.memory_seen.append(memory_context)
        if can_capture and "looking" in user_text:
            return TurnResult(reply=None, requested_action=ACTION_CAPTURE_IMAGE)
        return TurnResult(reply="Hello there!", requested_action=None)

    async def summarize(self, existing_summary: str, dropped: list[ChatExchange]) -> str:
        return "Compact summary."


def test_chat_asks_for_photo_only_when_model_requests_it() -> None:
    stub = StubChatVision()
    app = create_app()
    app.dependency_overrides[get_vision_client] = lambda: stub

    with TestClient(app) as client:
        asked = client.post("/api/v1/chat", data={"text": "what are you looking at"})
        chatted = client.post("/api/v1/chat", data={"text": "hi beebo"})
        refused = client.post(
            "/api/v1/chat", data={"text": "what are you looking at", "allow_capture": "false"}
        )

    assert ChatResponse.model_validate(asked.json()).requested_action == ACTION_CAPTURE_IMAGE
    assert ChatResponse.model_validate(chatted.json()).reply == "Hello there!"
    assert ChatResponse.model_validate(refused.json()).reply == "Hello there!"
    assert stub.turn_calls == [
        ("what are you looking at", True),
        ("hi beebo", True),
        ("what are you looking at", False),
    ]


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
    assert "A cute cup on a desk." in stub.memory_seen[-1]


def test_chat_parses_emotion_tag_and_strips_emojis() -> None:
    class EmotionalStub(StubChatVision):
        async def chat_turn(
            self,
            user_text: str,
            memory_context: str,
            skills: SkillSet,
            can_capture: bool,
            can_run_command: bool = False,
            tool_result: str | None = None,
        ) -> TurnResult:
            return TurnResult(reply="[SURPRISED] अरे वाह! 🎉 तुमने कमाल कर दिया! 😊")

    app = create_app()
    app.dependency_overrides[get_vision_client] = lambda: EmotionalStub()
    with TestClient(app) as client:
        resp = client.post("/api/v1/chat", data={"text": "नमस्ते बीबो"})

    assert resp.status_code == 200
    body = ChatResponse.model_validate(resp.json())
    assert body.reply == "अरे वाह! तुमने कमाल कर दिया!"
    assert body.reaction is not None
    assert body.reaction.expression.value == "surprised"
