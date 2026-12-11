"""Tests for lightweight SQLite + NumPy vector memory, session persistence, and REST API."""

from pathlib import Path

from fastapi.testclient import TestClient

from brain.main import create_app
from brain.memory.vector_store import LightweightVectorMemory
from brain.personality.memory import ConversationMemory
from brain.skills.actions import ActionContext, build_builtin_actions


def test_vector_memory_add_search_dedup_and_persist(tmp_path: Path) -> None:
    db = tmp_path / "mem.db"
    store = LightweightVectorMemory(db)
    item1, created1 = store.add("Owner name is Shubham", category="name")
    assert created1 is True
    assert item1.category == "name"

    # Near-duplicate updates existing item instead of duplicating
    item1b, created1b = store.add("Owner name is Shubham", category="name")
    assert created1b is False
    assert item1b.id == item1.id

    store.add("Meeting with robotics team at 5 PM tomorrow", category="schedule")
    store.add("Shubham prefers chai over coffee", category="preference")
    store.set_session_summary("We talked about robot sensors and motors.")
    assert store.count() == 3

    matches = store.search("what is the owner name?", top_k=2)
    assert matches
    assert "Shubham" in matches[0][0].text
    store.close()

    # Reopen from disk — both memories and session summary must survive restart
    reopened = LightweightVectorMemory(db)
    assert reopened.count() == 3
    assert "robot sensors" in reopened.get_session_summary()
    conv = ConversationMemory(vector_store=reopened)
    assert "robot sensors" in conv.summary
    assert reopened.delete(item1.id) is True
    assert reopened.count() == 2
    reopened.close()


def test_remember_and_recall_actions(tmp_path: Path) -> None:
    store = LightweightVectorMemory(tmp_path / "act.db")
    actions = build_builtin_actions()
    ctx = ActionContext(can_capture=False, vector_memory=store)

    res = actions.run(
        "remember_memory",
        {"fact": "Lab room map: charger is near the window", "category": "map"},
        ctx,
    )
    assert "Saved new memory" in res.result
    assert ctx.saved_memories == ["Lab room map: charger is near the window"]

    recalled = actions.run("recall_memory", {"query": "where is the charger"}, ctx)
    assert "charger" in recalled.result
    store.close()


def test_memory_rest_api(tmp_path: Path) -> None:
    app = create_app()
    app.state.vector_memory = LightweightVectorMemory(tmp_path / "api.db")
    client = TestClient(app)

    post = client.post("/api/v1/memory", json={"text": "Buy SG90 servos", "category": "task"})
    assert post.status_code == 200
    mem_id = post.json()["item"]["id"]

    listing = client.get("/api/v1/memory")
    assert listing.status_code == 200
    assert listing.json()["count"] == 1

    deleted = client.delete(f"/api/v1/memory/{mem_id}")
    assert deleted.status_code == 200
    assert deleted.json()["count"] == 0
    app.state.vector_memory.close()
